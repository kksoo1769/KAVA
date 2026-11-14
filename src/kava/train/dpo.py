"""KLaVA DPO on judged preference pairs.

The policy starts from a stage-2 full checkpoint; only the LM is trained (vision encoder and projector frozen).
The loss is standard DPO on summed response log-probabilities plus an NLL term on the chosen response
(defaults: beta 0.1, NLL weight 1.0, lr 5e-7 with 10% warmup then cosine, 2 epochs, 32 pairs per optimizer step).

    loss(pair) = -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))) + nll_weight * (-pi_c / n_c)

pi and ref are the summed log-probabilities of the response tokens under the policy and the frozen reference. The
reference is the initial policy, so ref is computed in a first pass before training (no second model in memory) and
the DPO term starts at ln 2. The response tokens are the sampled ids followed by [|endofturn|] (no [|endofturn|] for
a truncated rejected sample); the prompt is rendered like a stage-2 training row (row_to_messages + _render with the
row's tool schema and think mode), exactly as it was rendered when the responses were sampled.

Pairs file (--pairs): JSON Lines, one pair per line.
    {"pair_id": str, "prompt": str, "images": [path, ...], "tools": [schema, ...] (optional),
     "think": bool (optional), "prompt_len": int (optional, the token count at sampling time; checked),
     "chosen": {"ids": [token id, ...]}, "rejected": {"ids": [...], "truncated": bool (optional)}}

Checkpoints use the stage-2 full format (language_model.safetensors, marker_embeddings.safetensors, meta.json; the
frozen projector and vision encoder files are copied from the start checkpoint), so the evaluation code loads them
unchanged. meta.json also records the fingerprint of the run and the launch id (KAVA_DPO_LAUNCH_ID).

Restarts: with --save-every N the resumable state (LM weights, AdamW state, scheduler, step, RNG states of every
rank, wandb run id) is written every N optimizer steps to <state-dir>/last (via last.tmp and a rename; done.json is
written last and marks a complete state); --resume continues from the newest complete state. The data order of every
epoch is drawn up front from the seeded Python RNG, exactly as the epoch loop drew it, so a resumed run sees the same
pairs in the same steps; nothing in a training step is random (no dropout in EXAONE-4.0, attention_dropout 0.0), and
a resumed run ends with the same weights as an uninterrupted one (checked on CPU). The reference pass appends each
rank's results to <run-dir>/ref_parts/ as it goes, so a crash during it loses at most the pair in flight. Every
optimizer step is also appended to <run-dir>/train_log.jsonl (rank 0). The resumable state carries a fingerprint
(pairs sha256, init, total steps, seed, global batch, epochs, beta, nll weight, lr, warmup ratio, max length, grad
clip) that must match on --resume.

Time limits and checks:
  --stop-at <epoch seconds>  ends the run at the first step boundary past that time (all ranks agree through an
                             all-reduce): the resumable state and ckpts/fin are written at that step and meta.json
                             records planned_steps, done_steps and stopped_early; a projected end time is logged
                             every 50 steps. It is also checked before the first step of a launch, so --resume with a
                             stop time already past writes the fin from the loaded state without another step.
  --stop-after-step N        writes the state after step N and exits without a fin (a resume check).
  --first-step-longest       puts the global batch of the longest pairs (token proxy) first in epoch 0 (a memory check).
  --timing-out, --no-save    wall times of the reference pass and of every step, without writing ckpts/fin.

Safeguards: a non-finite gradient norm raises ("non-finite gradient at step N") instead of stepping. Every state save
and the fin save are preceded by a free-space check that all ranks take together (all-reduce), so all ranks raise the
same error. The state is also written at the last step; at the end of a run the fin is written first and the state
after it, and after a complete fin at the last step a failed state save only warns. ckpts/fin is written to fin.tmp
and renamed; a crash between the two renames of the fin save is repaired at start (fin.tmp when complete, else
fin.old). A fin is never overwritten by a run that would end with fewer steps: on --resume, a ckpts/fin whose meta
carries the same fingerprint and at least as many done steps as the resume point (or all planned steps) ends the run
at once with exit 0.

usage (repo root):
  PYTHONPATH=src torchrun --nproc_per_node 4 -m kava.train.dpo --init <stage-2 full ckpt> --pairs pairs.jsonl \
      --run-dir runs/klava_dpo [--wandb-project <project> --wandb-entity <entity>]
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from kava.data import vlm as V
from kava.data.tokenizer import load_klava_tokenizer, marker_token_ids
from kava.model_vlm import IGNORE_INDEX, IMAGE_TOKEN_INDEX, MARKER_EMBEDDINGS_FILE, save_marker_embeddings
from kava.vision.siglip2 import build_siglip2_processor, siglip2_preprocess

LOGP_CHUNK = 4096


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="stage-2 full checkpoint (policy start and reference)")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--global-batch", type=int, default=32, help="pairs per optimizer step")
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--min-lr-ratio", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=8192, help="prompt + response text tokens (image slot = 1)")
    ap.add_argument("--max-steps", type=int, default=0, help=">0: stop after this many optimizer steps (smoke)")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261109)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wandb-project", default="")
    ap.add_argument("--wandb-entity", default="")
    ap.add_argument("--wandb-run-name", default="")
    ap.add_argument("--state-dir", default="", help="resumable training state (default <run-dir>/state)")
    ap.add_argument("--save-every", type=int, default=0, help=">0: write the resumable state every N optimizer steps")
    ap.add_argument("--resume", action="store_true", help="continue from the newest complete state in --state-dir")
    ap.add_argument("--no-save", action="store_true", help="do not write ckpts/fin (speed probe)")
    ap.add_argument("--timing-out", default="", help="JSON file with reference-pass and per-step wall times")
    ap.add_argument("--stop-at", type=float, default=0, help="epoch seconds: stop at the first step boundary after it")
    ap.add_argument("--stop-after-step", type=int, default=0, help="write the state after this step and exit (no fin)")
    ap.add_argument("--first-step-longest", action="store_true", help="epoch 0 starts with the longest pairs")
    ap.add_argument("--ref-log-every", type=int, default=100, help="reference-pass progress every N pairs of rank 0")
    return ap.parse_args(argv)


def pair_tokens(p: dict) -> int:
    """Token proxy of a pair (2 sequences; 784 positions per image at most)."""
    n = len(p.get("images") or [])
    pl = int(p.get("prompt_len") or 64)
    rj = p["rejected"]
    return 2 * (pl - n + 784 * n) + len(p["chosen"]["ids"]) + 1 + len(rj["ids"]) + (0 if rj.get("truncated") else 1)


# ---------------------------------------------------------------------------------------------------------- data
def render_prompt(tok, pair: dict) -> list[int]:
    """Prompt ids with one IMAGE_TOKEN_INDEX per image, rendered as they were when the responses were sampled."""
    row = {"conversations": [{"from": "human", "value": pair["prompt"]}]}
    if len(pair["images"]) == 1:
        row["image"] = pair["images"][0]
    else:
        row["image"], row["images"] = pair["images"][0], list(pair["images"])
    if pair.get("tools"):
        row["tools"] = pair["tools"]
    msgs = V.row_to_messages(row, "instruct")
    ids = V._render(tok, msgs, add_generation_prompt=True, enable_thinking=bool(pair.get("think")),
                    tools=V.row_tools(row))
    if ids.count(IMAGE_TOKEN_INDEX) != len(pair["images"]):
        raise ValueError(f"{pair['pair_id']}: {ids.count(IMAGE_TOKEN_INDEX)} image slots for {len(pair['images'])}")
    return ids


def response_ids(sample: dict, eot: int) -> list[int]:
    ids = [int(t) for t in sample["ids"]]
    if eot in ids:
        raise ValueError("sampled ids must stop before [|endofturn|]")
    return ids if sample.get("truncated") else ids + [eot]


class PairData:
    """Prompt ids, response ids and preprocessed images for one pair (built lazily)."""

    def __init__(self, pairs: list[dict], tok, proc, max_len: int):
        self.pairs, self.tok, self.proc, self.max_len = pairs, tok, proc, max_len
        self.eot = tok.convert_tokens_to_ids("[|endofturn|]")

    def __len__(self):
        return len(self.pairs)

    def get(self, i: int) -> dict:
        p = self.pairs[i]
        prompt = render_prompt(self.tok, p)
        if p.get("prompt_len") is not None and int(p["prompt_len"]) != len(prompt):
            raise ValueError(f"{p['pair_id']}: prompt renders to {len(prompt)} tokens, sampled with {p['prompt_len']}")
        rows = []
        for side in ("chosen", "rejected"):
            resp = response_ids(p[side], self.eot)
            if len(prompt) + len(resp) > self.max_len:
                raise ValueError(f"{p['pair_id']}: {side} {len(prompt)}+{len(resp)} tokens > {self.max_len}")
            rows.append((prompt + resp, [IGNORE_INDEX] * len(prompt) + resp))
        bundles = [siglip2_preprocess(path, self.proc) for path in p["images"]]
        pix = {k: torch.stack([b[k] for b in bundles], dim=0)
               for k in ("pixel_values", "pixel_attention_mask", "spatial_shapes")}
        return {"pair_id": p["pair_id"], "rows": rows, "pix": pix, "n_images": len(p["images"])}


# --------------------------------------------------------------------------------------------------------- model
def _token_logp(head, h, t):
    logp = F.log_softmax(head(h).float(), dim=-1)
    return logp.gather(1, t.unsqueeze(1)).squeeze(1)


def response_logps(vlm, item: dict, device, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed log-probabilities (2,) of the chosen and rejected responses and their token counts (2,)."""
    pix = {k: v.to(device) for k, v in item["pix"].items()}
    with torch.no_grad():  # vision encoder and projector are frozen
        emb, mask = vlm.encode_images(**pix)
    n = item["n_images"]
    image_embeds = torch.cat([emb, emb], dim=0)
    image_mask = torch.cat([mask, mask], dim=0) if mask is not None else None
    L = max(len(ids) for ids, _ in item["rows"])
    input_ids = torch.zeros(2, L, dtype=torch.long, device=device)
    labels = torch.full((2, L), IGNORE_INDEX, dtype=torch.long, device=device)
    attn = torch.zeros(2, L, dtype=torch.long, device=device)
    for b, (ids, lab) in enumerate(item["rows"]):
        input_ids[b, :len(ids)] = torch.tensor(ids, device=device)
        labels[b, :len(lab)] = torch.tensor(lab, device=device)
        attn[b, :len(ids)] = 1
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        inputs_embeds, merged_labels, keep = vlm._merge(input_ids, attn, labels, image_embeds, image_mask,
                                                        image_counts=[n, n])
        position_ids = (keep.cumsum(-1) - 1).clamp(min=0)
        hidden = vlm._decoder()(inputs_embeds=inputs_embeds, attention_mask=keep, position_ids=position_ids,
                                use_cache=False).last_hidden_state
        targets = torch.full_like(merged_labels, IGNORE_INDEX)
        targets[:, :-1] = merged_labels[:, 1:]
        sel = targets != IGNORE_INDEX
        h, t = hidden[sel], targets[sel]
        row = sel.nonzero(as_tuple=True)[0]
        head = vlm.language_model.get_output_embeddings()
        parts = []
        for s in range(0, t.numel(), LOGP_CHUNK):
            hs, ts = h[s:s + LOGP_CHUNK], t[s:s + LOGP_CHUNK]
            parts.append(checkpoint(_token_logp, head, hs, ts, use_reentrant=False) if train
                         else _token_logp(head, hs, ts))
    tok_logp = torch.cat(parts)
    sums = torch.zeros(2, dtype=torch.float32, device=device).index_add(0, row, tok_logp)
    counts = torch.bincount(row, minlength=2)
    return sums, counts


# ---------------------------------------------------------------------------------------------------------- main
def dist_info():
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        # rank 0 writes an ~18 GB resumable state while the others wait in a barrier: generous collective timeout
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        return dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    return 0, 1, 0


def all_sum(x: torch.Tensor, world: int) -> torch.Tensor:
    if world > 1:
        dist.all_reduce(x)
    return x


def save_checkpoint(vlm, init_dir: str, out: str, step: int, extra_meta: dict):
    os.makedirs(out, exist_ok=True)
    lm_state = {k: v.detach().to(torch.float32).cpu().clone() for k, v in vlm.language_model.state_dict().items()}
    save_file(lm_state, os.path.join(out, "language_model.safetensors"))
    save_marker_embeddings(os.path.join(out, MARKER_EMBEDDINGS_FILE), vlm.marker_ids, vlm.marker_rows())
    for name in ("projector.safetensors", "vision_encoder.safetensors"):
        if os.path.exists(os.path.join(init_dir, name)):
            shutil.copy2(os.path.join(init_dir, name), os.path.join(out, name))
    meta = json.load(open(os.path.join(init_dir, "meta.json"), encoding="utf-8"))
    meta.update({"step": step, "data_manifest": extra_meta["pairs"], "dpo": extra_meta})
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=4)


def _barrier(world):
    if world > 1:
        dist.barrier()


def _drop(d):
    """Remove a folder; one that cannot be removed (an open file on NFS) is renamed aside, never left in the way."""
    shutil.rmtree(d, ignore_errors=True)
    if os.path.exists(d):
        os.replace(d, f"{d}.stale.{time.time_ns()}")


def space_on_all_ranks(path, need, world, device):
    """True when the file system of path has need bytes free, as seen by every rank (all ranks agree)."""
    os.makedirs(path, exist_ok=True)
    ok = torch.tensor([1.0 if shutil.disk_usage(path).free >= need else 0.0], device=device)
    if world > 1:
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return ok.item() > 0


def state_size(lm) -> int:
    """Bytes of one resumable state: fp32 LM weights + AdamW's two moments (same shapes) + RNG files."""
    return 3 * sum(v.numel() * v.element_size() for v in lm.state_dict().values()) + (64 << 20)


def recover_fin(fin):
    """A crash between 'fin -> fin.old' and 'fin.tmp -> fin' leaves no fin: use fin.tmp when complete (meta.json is
    written last), else fin.old. Returns a note or ''."""
    if os.path.isdir(fin):
        return ""
    for cand in (fin + ".tmp", fin + ".old"):
        if os.path.exists(os.path.join(cand, "meta.json")):
            os.replace(cand, fin)
            return f"ckpts/fin was missing: restored from {os.path.basename(cand)}"
    return ""


def fin_meta(fin):
    try:
        return json.load(open(os.path.join(fin, "meta.json"), encoding="utf-8"))
    except Exception:
        return None


def state_step(d):
    """Step of a complete resumable state folder (done.json is written last), else -1."""
    try:
        return int(json.load(open(os.path.join(d, "done.json")))["step"])
    except Exception:
        return -1


def newest_state(state_dir):
    """The complete state with the highest step among last, last.tmp and last.old (a crash during a save can leave
    any of them), or None."""
    best = None
    for name in ("last", "last.tmp", "last.old"):
        d = os.path.join(state_dir, name)
        if state_step(d) >= 0 and (best is None or state_step(d) > state_step(best)):
            best = d
    return best


def save_state(state_dir, lm, opt, sched, step, wandb_id, rank, world, device, fingerprint=None):
    """Every rank writes its RNG states into last.tmp, then rank 0 writes the model/optimizer state and done.json and
    swaps last.tmp in as last (last.old is removed only after the swap)."""
    tmp, last, old = (os.path.join(state_dir, n) for n in ("last.tmp", "last", "last.old"))
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
    _barrier(world)
    rng = {"torch": torch.get_rng_state(), "python": random.getstate(),
           "cuda": torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None}
    torch.save(rng, os.path.join(tmp, f"rng_rank{rank}.pt"))
    _barrier(world)
    if rank == 0:
        torch.save({"lm": lm.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "wandb_id": wandb_id, "world": world, "fingerprint": fingerprint}, os.path.join(tmp, "state.pt"))
        with open(os.path.join(tmp, "done.json"), "w") as f:
            json.dump({"step": step, "time": time.time(), "fingerprint": fingerprint}, f)
        _drop(old)
        if os.path.isdir(last):
            os.replace(last, old)
        os.replace(tmp, last)
        _drop(old)
    _barrier(world)


def load_state(d, lm, opt, sched, rank, world, device, fingerprint=None):
    """Ranks load one after the other, so host RAM holds at most one copy of the 18 GB state (no mmap: a mapped file
    would stay open, and on CPU the optimizer would keep using its pages)."""
    # the fingerprint (pairs sha256, init, total, seed, global batch, epochs) is checked by every rank from done.json
    # before any rank loads, so all ranks refuse a state of another run together
    fp = json.load(open(os.path.join(d, "done.json"))).get("fingerprint")
    if fingerprint is not None and fp is not None and fp != fingerprint:
        diff = {k: (fp.get(k), fingerprint.get(k)) for k in fingerprint if fp.get(k) != fingerprint.get(k)}
        raise ValueError(f"state {d} belongs to another run (saved vs now): {diff}")
    out = None
    for r in range(world):
        if r == rank:
            st = torch.load(os.path.join(d, "state.pt"), map_location="cpu", weights_only=False)
            lm.load_state_dict(st["lm"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            out = (int(st["step"]), st.get("wandb_id"), int(st.get("world", 0)))
            del st
            gc.collect()
        _barrier(world)
    rp = os.path.join(d, f"rng_rank{rank}.pt")
    if os.path.exists(rp):
        rng = torch.load(rp, map_location="cpu", weights_only=False)
        torch.set_rng_state(rng["torch"])
        random.setstate(rng["python"])
        if rng.get("cuda") is not None and str(device).startswith("cuda"):
            torch.cuda.set_rng_state(rng["cuda"], device)
    return out


def main(argv=None):
    args = parse_args(argv)
    rank, world, local = dist_info()
    device = f"cuda:{local}" if args.device == "cuda" else args.device
    if args.device == "cuda":
        torch.cuda.set_device(local)
    torch.manual_seed(args.seed)
    main_proc = rank == 0
    log = (lambda *a: print(*a, flush=True)) if main_proc else (lambda *a: None)

    from kava.eval.vlm_generate import load_vlm_for_inference
    tok = load_klava_tokenizer()
    vlm, meta = load_vlm_for_inference(args.init, device=device, dtype=torch.float32, verbose=main_proc,
                                       marker_ids=marker_token_ids(tok))
    if meta.get("lm_mode") != "full" or meta.get("lora"):
        raise ValueError(f"DPO starts from a stage-2 full checkpoint; {args.init} has lm_mode={meta.get('lm_mode')}")
    proc = build_siglip2_processor(meta["siglip_model_id"], max_num_patches=int(meta["siglip_num_patches"]))
    vlm.set_trainable(train_lm=True, train_projector=False, train_vision=False)
    lm = vlm.language_model
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    data = PairData(pairs, tok, proc, args.max_len)
    os.makedirs(args.run_dir, exist_ok=True)
    per_rank = args.global_batch // world
    if per_rank * world != args.global_batch:
        raise ValueError(f"--global-batch {args.global_batch} is not a multiple of {world} processes")

    # 1) reference log-probabilities under the initial policy (cached in the run folder for restarts; while the pass
    #    runs, each rank appends its results to ref_parts/rank<r>.jsonl, so a restart skips the pairs already done)
    ref_path = os.path.join(args.run_dir, "ref_logps.jsonl")
    parts_dir = os.path.join(args.run_dir, "ref_parts")
    want_ids = [p["pair_id"] for p in pairs]
    if len(set(want_ids)) != len(want_ids):
        raise ValueError("pair_id values are not unique")

    def read_ref(paths):
        out = {}
        for path in paths:
            if not os.path.exists(path):
                continue
            for l in open(path, encoding="utf-8"):
                try:
                    r = json.loads(l)
                except ValueError:   # a line cut short by a crash
                    continue
                out[r["pair_id"]] = r
        return out
    ref = read_ref([ref_path])
    t_ref, ref_new = 0.0, 0
    if len(ref) != len(pairs) or any(i not in ref for i in want_ids):
        os.makedirs(parts_dir, exist_ok=True)
        _barrier(world)
        done = read_ref(sorted(os.path.join(parts_dir, f) for f in os.listdir(parts_dir)))
        vlm.eval()
        t0, n_mine = time.time(), 0
        with torch.no_grad(), open(os.path.join(parts_dir, f"rank{rank}.jsonl"), "a", encoding="utf-8") as fpart:
            for i in range(rank, len(data), world):
                if pairs[i]["pair_id"] in done:
                    continue
                item = data.get(i)
                s, c = response_logps(vlm, item, device, train=False)
                fpart.write(json.dumps({"pair_id": item["pair_id"], "ref_c": float(s[0]), "ref_r": float(s[1]),
                                        "n_c": int(c[0]), "n_r": int(c[1])}) + "\n")
                fpart.flush()
                n_mine += 1
                if main_proc and n_mine % args.ref_log_every == 0:
                    log(f"[dpo] reference {n_mine * world + len(done)}/{len(data)} {time.time() - t0:.0f}s")
        _barrier(world)
        t_ref, ref_new = time.time() - t0, len(pairs) - len(done)
        allp = read_ref(sorted(os.path.join(parts_dir, f) for f in os.listdir(parts_dir)))
        missing = [i for i in want_ids if i not in allp]
        if missing:   # every rank raises (no rank is left waiting in a barrier)
            raise RuntimeError(f"reference pass: {len(missing)} pairs without a result, e.g. {missing[:3]}")
        if main_proc:
            with open(ref_path + ".tmp", "w", encoding="utf-8") as f:
                for i in want_ids:
                    f.write(json.dumps(allp[i]) + "\n")
            os.replace(ref_path + ".tmp", ref_path)
        _barrier(world)
        ref = read_ref([ref_path])
        log(f"[dpo] reference log-probabilities for {len(ref)} pairs ({ref_new} computed now, "
            f"{len(pairs) - ref_new} from an earlier run) in {t_ref:.0f}s")

    # 2) training
    lm.train()
    vlm.vision_encoder.eval()
    # The forward goes through KLaVA internals (_merge, _decoder), not a DDP-wrapped module, so gradients are summed
    # across processes by hand after each step's pairs (each process holds the full LM).
    params = [p for p in lm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay,
                            fused=args.device == "cuda")
    steps_per_epoch = len(pairs) // args.global_batch
    total = steps_per_epoch * args.epochs if not args.max_steps else min(args.max_steps,
                                                                        steps_per_epoch * args.epochs)
    if total <= 0:
        raise ValueError(f"{len(pairs)} pairs give no optimizer step at --global-batch {args.global_batch}")
    warm = max(1, int(round(total * args.warmup_ratio)))

    def lr_at(step):  # step counts from 0
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    # resumable state (restored before wandb starts, so a resumed run continues the same wandb run)
    state_dir = args.state_dir or os.path.join(args.run_dir, "state")
    with open(args.pairs, "rb") as f:
        pairs_sha = hashlib.sha256(f.read()).hexdigest()
    fingerprint = {"pairs_sha256": pairs_sha, "init": os.path.abspath(args.init), "total": total, "seed": args.seed,
                   "global_batch": args.global_batch, "epochs": args.epochs, "beta": args.beta,
                   "nll_weight": args.nll_weight, "lr": args.lr, "warmup_ratio": args.warmup_ratio,
                   "max_len": args.max_len, "grad_clip": args.grad_clip}

    def save_state_checked(at_step):   # every rank checks the free space first; all raise together
        need = state_size(lm) + (1 << 30)
        if not space_on_all_ranks(state_dir, need, world, device):
            raise RuntimeError(f"[dpo] not enough free space in {state_dir} for the resumable state at step {at_step} "
                               f"({need / 2**30:.1f} GB needed next to the previous state)")
        ts = time.time()
        save_state(state_dir, lm, opt, sched, at_step, wandb_id, rank, world, device, fingerprint)
        log(f"[dpo] state saved at step {at_step} in {time.time() - ts:.0f}s ({state_dir}/last)")
    start, wandb_id = 0, None
    fin = os.path.join(args.run_dir, "ckpts", "fin")
    if main_proc and not args.no_save:
        note = recover_fin(fin)
        if note:
            log(f"[dpo] {note}")
    _barrier(world)
    if args.resume and newest_state(state_dir):
        d = newest_state(state_dir)
        start, wandb_id, w_saved = load_state(d, lm, opt, sched, rank, world, device, fingerprint)
        if w_saved and w_saved != world:
            raise ValueError(f"state {d} was written with {w_saved} processes, this run has {world}")
        log(f"[dpo] resumed from {d} at step {start}")
    elif args.resume:
        log(f"[dpo] --resume: no complete state in {state_dir}; starting at step 0")
    # a fin of this very run (same fingerprint) with at least as many steps as this launch would start from is kept:
    # nothing to do (every rank reads the same meta.json, so all ranks return together)
    fm = fin_meta(fin) if args.resume and not args.no_save else None
    if fm and (fm.get("dpo") or {}).get("fingerprint") == fingerprint:
        done = int((fm.get("dpo") or {}).get("done_steps", fm.get("step", -1)))
        if done >= start or done == total:
            log(f"[dpo] ckpts/fin of this run already has {done} of {total} steps (resume point {start}): kept, "
                f"nothing to train")
            if world > 1:
                dist.barrier()
                dist.destroy_process_group()
            return
    wb = None
    if main_proc and args.wandb_project:
        import wandb
        if not wandb_id:
            wandb_id = wandb.util.generate_id()
        wb = wandb.init(project=args.wandb_project, entity=args.wandb_entity or None, id=wandb_id, resume="allow",
                        name=args.wandb_run_name or os.path.basename(args.run_dir.rstrip("/")), config=vars(args))
    extra = {"pairs": os.path.abspath(args.pairs), "n_pairs": len(pairs), "init": os.path.abspath(args.init),
             "beta": args.beta, "nll_weight": args.nll_weight, "lr": args.lr, "epochs": args.epochs,
             "global_batch": args.global_batch, "warmup_ratio": args.warmup_ratio, "max_len": args.max_len,
             "pairs_sha256": pairs_sha, "seed": args.seed, "planned_steps": total, "fingerprint": fingerprint,
             "launch_id": os.environ.get("KAVA_DPO_LAUNCH_ID", "")}
    log(f"[dpo] {len(pairs)} pairs, {steps_per_epoch} steps/epoch, {total} steps, {world} processes, "
        f"{per_rank} pairs per process per step, beta={args.beta} nll_weight={args.nll_weight} lr={args.lr}")

    # the data order of every epoch, drawn up front exactly as the epoch loop drew it (seeded Python RNG)
    rng = random.Random(args.seed)
    orders = []
    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        orders.append(order)
    if args.first_step_longest:   # the probe: the longest pairs (and so the peak memory) in the first step
        top = sorted(range(len(pairs)), key=lambda i: -pair_tokens(pairs[i]))[:args.global_batch]
        rest = set(top)
        orders[0] = top + [i for i in orders[0] if i not in rest]
        log(f"[dpo] first step: the {len(top)} longest pairs, token proxy {pair_tokens(pairs[top[0]])}-"
            f"{pair_tokens(pairs[top[-1]])}, up to {max(len(pairs[i].get('images') or []) for i in top)} images")
    step, t0 = start, time.time()
    step_times = []
    log_path = os.path.join(args.run_dir, "train_log.jsonl")
    stop_at = int(os.environ.get("KAVA_DPO_TEST_STOP_AT", "0"))   # tests only: exit after this step (a crash)
    ended = ""   # "" = schedule completed, "early" = --stop-at, "partial" = --stop-after-step
    if args.stop_at and start < total:   # a stop time already past: the fin from the loaded state, no new step
        flag = torch.tensor([1.0 if time.time() >= args.stop_at else 0.0], device=device)
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item() > 0:
            ended = "early"
            log(f"[dpo] --stop-at is already past at the start of this launch: the fin from the state at step {start}"
                f" of {total}, no further step")
    for epoch in range(args.epochs):
        if ended:
            break
        order = orders[epoch]
        for s in range(steps_per_epoch):
            if epoch * steps_per_epoch + s < start:
                continue   # done before the restart
            if step >= total:
                break
            batch = order[s * args.global_batch:(s + 1) * args.global_batch][rank * per_rank:(rank + 1) * per_rank]
            acc = torch.zeros(9, device=device)  # loss dpo nll acc margin rew_c rew_r n_c n_r
            for i in batch:
                item = data.get(i)
                r = ref[item["pair_id"]]
                sums, counts = response_logps(vlm, item, device, train=True)
                if int(counts[0]) != r["n_c"] or int(counts[1]) != r["n_r"]:
                    raise RuntimeError(f"{item['pair_id']}: token counts changed since the reference pass")
                rew_c = args.beta * (sums[0] - r["ref_c"])
                rew_r = args.beta * (sums[1] - r["ref_r"])
                dpo = -F.logsigmoid(rew_c - rew_r)
                nll = -sums[0] / counts[0]
                loss = dpo + args.nll_weight * nll
                (loss / args.global_batch).backward()
                acc += torch.stack([loss.detach(), dpo.detach(), nll.detach(), (rew_c > rew_r).float(),
                                    (rew_c - rew_r).detach(), rew_c.detach(), rew_r.detach(),
                                    counts[0].float(), counts[1].float()])
            if world > 1:
                for p in params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad)
            gnorm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            if not torch.isfinite(gnorm):   # the same on every rank (gradients are summed first)
                raise RuntimeError(f"[dpo] non-finite gradient at step {step + 1} (norm {float(gnorm)}): not stepping; "
                                   f"a retry resumes from the last state")
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            acc = all_sum(acc, world) / args.global_batch
            if main_proc:
                step_times.append(time.time())
                rec = dict(zip(["loss", "dpo", "nll_chosen", "reward_acc", "margin", "reward_chosen",
                                "reward_rejected", "len_chosen", "len_rejected"], acc.tolist()))
                rec.update({"grad_norm": float(gnorm), "lr": sched.get_last_lr()[0], "epoch": epoch, "step": step})
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                if step % args.log_every == 0 or step == total:
                    log(f"[dpo] step {step}/{total} loss {rec['loss']:.4f} dpo {rec['dpo']:.4f} "
                        f"nll {rec['nll_chosen']:.4f} acc {rec['reward_acc']:.3f} margin {rec['margin']:.4f} "
                        f"gn {rec['grad_norm']:.3f} lr {rec['lr']:.2e} {time.time() - t0:.0f}s")
                    if wb:
                        wb.log(rec, step=step)
            if main_proc and step % 50 == 0 and len(step_times) >= 2:
                k = min(50, len(step_times) - 1)
                sps = (step_times[-1] - step_times[-1 - k]) / k
                end = time.time() + sps * (total - step)
                log(f"[dpo] projection: step {step}/{total}, {sps:.2f} s/step over the last {k} steps, end at "
                    f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end))}"
                    + (f", stop-at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(args.stop_at))}"
                       if args.stop_at else ""))
            if args.save_every > 0 and step % args.save_every == 0 and step < total:
                save_state_checked(step)   # the last step's state is written after the fin (below)
            if stop_at and step == stop_at:
                raise SystemExit(17)
            if args.stop_at and step < total:
                flag = torch.tensor([1.0 if time.time() >= args.stop_at else 0.0], device=device)
                if world > 1:
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                if flag.item() > 0:
                    ended = "early"
            if args.stop_after_step and step == args.stop_after_step and step < total:
                ended = "partial"
            if ended:
                log(f"[dpo] {'stopped early (--stop-at)' if ended == 'early' else 'stopped after the requested step'} "
                    f"at step {step}/{total}")
                break
    if main_proc and args.timing_out:
        with open(args.timing_out, "w") as f:
            json.dump({"world": world, "n_pairs": len(pairs), "ref_seconds": t_ref, "ref_pairs_computed": ref_new,
                       "train_start": t0, "step_end_times": step_times, "first_step": start + 1,
                       "global_batch": args.global_batch}, f)
    # the end: the fin first (the output that matters), then the resumable state of the last step
    if not args.no_save and ended != "partial":
        extra.update({"done_steps": step, "stopped_early": ended == "early"})
        need = sum(os.path.getsize(os.path.join(args.init, f)) for f in ("projector.safetensors", "vision_encoder.safetensors")
                   if os.path.exists(os.path.join(args.init, f)))
        need += 4 * sum(v.numel() for v in lm.state_dict().values()) + 2**30
        if not space_on_all_ranks(os.path.dirname(fin), need, world, device):
            raise RuntimeError(f"[dpo] not enough free space for ckpts/fin ({need / 2**30:.1f} GB needed) at step {step}; "
                               f"free space and rerun with --resume (it continues from the last saved state)")
        if main_proc:
            _drop(fin + ".tmp")
            save_checkpoint(vlm, args.init, fin + ".tmp", step, extra)
            if os.path.isdir(fin):
                _drop(fin + ".old")
                os.replace(fin, fin + ".old")
            os.replace(fin + ".tmp", fin)
            _drop(fin + ".old")
            log(f"[dpo] saved {fin} at step {step} of {total}" + (" (stopped early)" if ended == "early" else ""))
        if world > 1:
            dist.barrier()
    if (ended and step > start) or (args.save_every > 0 and step == total and step > start):   # nothing new to save otherwise
        if step == total and not args.no_save:
            try:   # the fin of the last step is complete: a state that cannot be written only warns
                save_state_checked(step)
            except Exception as e:   # noqa: BLE001
                log(f"[dpo] warning: the state of the last step was not written ({e}); the fin is complete")
        else:
            save_state_checked(step)
    if main_proc and wb:
        wb.finish()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
