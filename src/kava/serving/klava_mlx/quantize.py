#!/usr/bin/env python3
"""서빙 기본 언어 모델 구성(mix45_g64)을 만드는 명령줄 도구.

mix45_g64 는 민감한 선형층은 5비트, 나머지는 4비트로 양자화한다(그룹 64). 임베딩과 묶인 출력 head 는 bf16 으로 남긴다.
어느 층이 민감한지는 이미지가 들어간 보정 자료로 잰다. 그래서 세 단계로 만든다.

  1. calib-pool    학습 원천 대화에서 보정용 대화를 고르고 KLaVA 템플릿으로 렌더링한다(pool.jsonl, images.txt)
  2. calib-embeds  이미지 자리를 비전 토큰으로 바꿔 보정 조각을 만든다(chunks.npy, visual.safetensors)
  3. mix45         보정 조각으로 층마다 민감도를 재고, 민감한 층 절반 정도를 5비트로 양자화한다

보정 자료는 학습 원천 데이터와 그 이미지가 있어야 만들 수 있다. 만든 결과(<ckpt>/mlx/klava-lm-mix45_g64)는
Hugging Face 에 공개한 가중치에 들어 있으므로, 보통은 이 도구를 돌릴 필요가 없다.

사용(저장소 루트에서):
  .venv/bin/python -m kava.serving.klava_mlx.quantize calib-pool --src <원천 jsonl 폴더> --image-root <원천 이미지 경로 앞부분>
  (images.txt 의 이미지들을 <calib>/images/ 아래 같은 상대 경로로 받아 둔다)
  .venv/bin/python -m kava.serving.klava_mlx.quantize calib-embeds
  .venv/bin/python -m kava.serving.klava_mlx.quantize mix45
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import time
from pathlib import Path

from kava.paths import REPO_ROOT

from . import default_ckpt_dir, mlx_root
from .convert import LM_DIR_NAMES

# 보정 자료를 두는 기본 폴더(runs/ 는 git에 올리지 않는다)
DEFAULT_CALIB = REPO_ROOT / "runs" / "quant_calib"

IMAGE_TOKEN_INDEX = -200  # kava.serving.klava_mlx.model 과 같은 값(이미지 자리)

# ---- 1단계: 보정용 대화 고르기
POOL_SEED = 20261123
POOL_TOTAL = 2112          # 고를 대화 수. 3단계는 이 가운데 앞에서부터 조각을 채울 만큼만 쓴다
POOL_MAX_TOKENS = 1024     # 이미지 자리 없이 렌더링했을 때 이보다 긴 대화는 버린다
# 원천별 비율(행 수 기준): 대화와 추론 풀이가 60%, 이미지 질문이 40%
POOL_SHARES = {
    "ko_text_replay": 0.45,
    "ko_cot_reasoning": 0.15,
    "ko_vcot_reasoning": 0.05,
    "aihub_chart_71706": 0.06,
    "aihub_table_71709": 0.06,
    "aihub_vizqa_71812": 0.06,
    "aihub_korean_gqa_71711": 0.05,
    "gqa": 0.04,
    "aihub_ocr_ke_71730": 0.03,
    "synth_chart_struct_v2": 0.02,
    "synth_table_struct_v2": 0.02,
    "vlmgen_trackc_chart_71706": 0.01,
}

# ---- 2단계: 보정 조각
# 비전 토큰이 이미지 하나에 최대 784개라 512 로 자르면 이미지가 늘 둘로 갈라지므로 1024 로 자른다
CHUNK_LEN = 1024
CHUNKS = 128

# ---- 3단계: 양자화
GROUP_SIZE = 64
LOW_BITS, HIGH_BITS = 4, 5
# mlx-lm 이 토크나이저 설정을 다시 저장하므로, 만든 뒤 bf16 폴더의 파일로 되돌린다(서빙과 같은 토크나이저와 템플릿)
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.jinja",
                   "vocab.json", "merges.txt", "generation_config.json")


def bf16_dir(ckpt: Path) -> Path:
    return mlx_root(ckpt) / LM_DIR_NAMES["bf16"]


# ---------------------------------------------------------------- 1단계
def sample_rows(path: Path, k: int, rng: random.Random) -> list[dict]:
    """큰 파일도 한 줄씩 읽으면서 k개를 고르게 뽑는다(저수지 표집)."""
    keep, n = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            n += 1
            if len(keep) < k:
                keep.append(line)
            else:
                j = rng.randrange(n)
                if j < k:
                    keep[j] = line
    return [json.loads(line) for line in keep]


def render_text(tokenizer, row: dict):
    """이미지 키를 빼고 학습과 같은 방식으로 렌더링한다. 쓸 수 없거나 너무 길면 None."""
    from kava.data.vlm import conversation_messages, last_query_index

    row = {k: v for k, v in row.items() if k not in ("image", "images")}
    messages = conversation_messages(row)
    if not messages or messages[-1]["role"] != "assistant":
        return None
    has_think = any("reasoning_content" in m for m in messages[last_query_index(messages):])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         skip_think=False, enable_thinking=has_think, tools=row.get("tools") or None)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) > POOL_MAX_TOKENS:
        return None
    return text, ids


def render_with_image(tokenizer, row: dict):
    """이미지 자리를 남기고 렌더링한다. 이미지 자리는 서빙처럼 -200 하나로 바꾼다."""
    from kava.data.vlm import conversation_messages, last_query_index

    messages = conversation_messages(row)
    has_think = any("reasoning_content" in m for m in messages[last_query_index(messages):])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         skip_think=False, enable_thinking=has_think, tools=row.get("tools") or None)
    if text.count("<image>") != 1:
        return None
    ids = []
    for i, part in enumerate(text.split("<image>")):
        if i > 0:
            ids.append(IMAGE_TOKEN_INDEX)
        if part:
            ids.extend(tokenizer(part, add_special_tokens=False)["input_ids"])
    return text, ids


def single_image(row: dict) -> str | None:
    """행의 이미지 경로. 이미지가 없거나 여러 장이면 None."""
    image = row.get("image") or row.get("images")
    if isinstance(image, list):
        image = image[0] if len(image) == 1 else None
    return image or None


def cmd_calib_pool(args) -> int:
    """원천 대화에서 보정용 대화를 고른다. 고르는 행은 이미지 자리 없이 렌더링한 길이로 정한다."""
    from kava.data.tokenizer import load_klava_tokenizer

    src, calib, image_root = Path(args.src), Path(args.calib), args.image_root
    tokenizer = load_klava_tokenizer(str(bf16_dir(Path(args.ckpt))))
    rng = random.Random(POOL_SEED)
    pool = []
    for name, share in POOL_SHARES.items():
        want = round(POOL_TOTAL * share)
        kept = []
        for row in sample_rows(src / f"{name}.jsonl", want * 3, rng):
            done = render_text(tokenizer, row)
            image = single_image(row)
            if done and image:
                done = render_with_image(tokenizer, row)
                if done and not image.startswith(image_root):
                    done = None
            if done:
                kept.append({"source": name, "text": done[0], "ids": done[1],
                             "image": image[len(image_root):] if image else None})
            if len(kept) == want:
                break
        print(f"{name}: {len(kept)}/{want}개")
        pool += kept
    rng.shuffle(pool)
    calib.mkdir(parents=True, exist_ok=True)
    with open(calib / "pool.jsonl", "w", encoding="utf-8") as f:
        for row in pool:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    images = sorted({row["image"] for row in pool if row["image"]})
    (calib / "images.txt").write_text("".join(f"{path}\n" for path in images), encoding="utf-8")
    print(f"모두 {len(pool)}개, 이미지 {len(images)}장. 이미지는 {calib / 'images'} 아래 images.txt 의 상대 경로로 둔다")
    return 0


# ---------------------------------------------------------------- 2단계
def cmd_calib_embeds(args) -> int:
    """보정 조각을 만든다.

    대화를 순서대로 이어 붙여 CHUNK_LEN 길이로 자른 앞 CHUNKS 개를 쓴다. 이미지 자리(-200)는 서빙과 같은 비전 토큰으로
    바꾼다. 양자화 도구는 토큰 번호만 받으므로, 비전 토큰마다 어휘 바깥 번호(어휘 수 + 순번)를 주고 그 번호의 임베딩 행을
    visual.safetensors 에 따로 저장한다. 3단계는 보정하는 동안만 임베딩 표 뒤에 이 행들을 붙인다.
    """
    import mlx.core as mx
    import numpy as np

    from .model import load_klava_mlx

    ckpt, calib = Path(args.ckpt), Path(args.calib)
    model = load_klava_mlx(bf16_dir(ckpt), ckpt, dtype=mx.bfloat16)
    vocab = model.lm.model.embed_tokens.weight.shape[0]
    rows = [json.loads(line) for line in (calib / "pool.jsonl").open(encoding="utf-8") if line.strip()]

    need = CHUNK_LEN * CHUNKS
    stream, visual = [], []
    n_visual = used_rows = used_images = missing = 0
    sources = {}
    for row in rows:
        if len(stream) >= need:
            break
        ids = row["ids"]
        if row.get("image"):
            path = calib / "images" / row["image"]
            if not path.exists():
                missing += 1
                continue
            embeds, mask = model.encode_image(model.preprocess(str(path)))
            tokens = model.visual_tokens(embeds, mask)
            mx.eval(tokens)
            visual.append(tokens)
            fake = list(range(vocab + n_visual, vocab + n_visual + tokens.shape[0]))
            n_visual += tokens.shape[0]
            used_images += 1
            k = ids.index(IMAGE_TOKEN_INDEX)
            ids = ids[:k] + fake + ids[k + 1:]
        stream.extend(ids)
        used_rows += 1
        sources[row["source"]] = sources.get(row["source"], 0) + 1

    if len(stream) < need:
        raise SystemExit(f"토큰이 모자란다: {len(stream)} < {need}")
    chunks = np.array(stream[:need], dtype=np.int32).reshape(CHUNKS, CHUNK_LEN)
    np.save(calib / "chunks.npy", chunks)
    mx.save_safetensors(str(calib / "visual.safetensors"), {"rows": mx.concatenate(visual, axis=0).astype(mx.bfloat16)})
    in_chunks = int((chunks >= vocab).sum())
    info = {"chunk_len": CHUNK_LEN, "chunks": CHUNKS, "vocab": vocab, "rows_used": used_rows,
            "images_used": used_images, "images_missing": missing, "visual_tokens_in_chunks": in_chunks,
            "visual_share": round(in_chunks / need, 3), "sources": sources}
    (calib / "chunks_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- 3단계
def hide_embedding(model, visual_rows=None):
    """임베딩을 양자화 대상에서 숨긴다. visual_rows 를 주면 보정 조각의 비전 토큰 행도 붙인다.

    mlx-lm 은 hasattr(층, "to_quantized") 로 양자화할 층을 고르므로, 그 속성을 숨긴 임베딩으로 바꿔 끼운다.
    보정용 임베딩은 어휘 안의 번호는 원래 행을, 어휘 바깥 번호는 비전 토큰 행을 꺼낸다.
    출력 head(as_linear)는 원래 행만 쓰므로 로짓은 원래 어휘 크기 그대로다.
    """
    import mlx.core as mx
    import mlx.nn as nn

    class KeptEmbedding(nn.Embedding):
        @property
        def to_quantized(self):
            raise AttributeError("to_quantized")

    class CalibEmbedding(KeptEmbedding):
        def __call__(self, x):
            return self.table[x]

    emb = model.model.embed_tokens
    kept = (KeptEmbedding if visual_rows is None else CalibEmbedding)(*emb.weight.shape)
    kept.weight = emb.weight
    if visual_rows is not None:
        kept.table = mx.concatenate([emb.weight, visual_rows.astype(emb.weight.dtype)], axis=0)
    model.model.embed_tokens = kept


def restore_embedding(model):
    import mlx.nn as nn

    emb = model.model.embed_tokens
    plain = nn.Embedding(*emb.weight.shape)
    plain.weight = emb.weight
    model.model.embed_tokens = plain


def plain_kl_div_loss(logits_q, logits_p):
    """mlx-lm 의 KL 손실을 일반 연산으로 계산한다(mlx-lm 이 Metal 을 못 쓸 때 쓰는 경로와 같은 식).

    mlx-lm 의 전용 Metal 커널은 스레드 그룹을 1024 로 잡는데, M1 은 이 커널에서 896 까지만 허용해 실패한다.
    """
    import mlx.core as mx
    import mlx.nn as nn

    return nn.losses.kl_div_loss(
        logits_q - mx.logsumexp(logits_q, axis=-1, keepdims=True),
        logits_p - mx.logsumexp(logits_p, axis=-1, keepdims=True),
        axis=-1,
        reduction="none",
    )


def cmd_mix45(args) -> int:
    """민감도 혼합 양자화: 층마다 민감도를 재고, 선형층 약 절반(민감한 쪽)을 5비트로, 나머지를 4비트로 만든다."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_lm.quant import dynamic_quant
    from mlx_lm.quant.dynamic_quant import estimate_sensitivities, estimate_threshold
    from mlx_lm.utils import compute_bits_per_weight, load, quantize_model, save

    ckpt, calib = Path(args.ckpt), Path(args.calib)
    source = bf16_dir(ckpt)
    out = Path(args.out) if args.out else mlx_root(ckpt) / LM_DIR_NAMES["mix45_g64"]
    if out.exists():
        shutil.rmtree(out)
    started = time.time()

    dynamic_quant.kl_div_loss = plain_kl_div_loss
    model, tokenizer, config = load(str(source), return_config=True)
    hide_embedding(model, mx.load(str(calib / "visual.safetensors"))["rows"])
    data = mx.array(np.load(calib / "chunks.npy"))
    # 묶음 크기 기본값 4 는 16GB 맥에서 메모리가 모자라 강제 종료된다. 조각 길이가 모두 같아서
    # 묶음마다 평균한 기울기를 다시 평균하면 묶음 크기와 관계없이 같은 값이므로 1 로 줄인다
    sens = dict(estimate_sensitivities(model, data, LOW_BITS, GROUP_SIZE, HIGH_BITS, GROUP_SIZE, batch_size=1))
    # 비전 토큰 행은 민감도를 잴 때만 필요하다. 평균 비트 계산에 섞이지 않도록 여기서 뗀다
    hide_embedding(model)
    # 목표 평균 비트: 선형층을 모두 4비트로 한 경우와 모두 5비트로 한 경우의 한가운데(선형층 약 절반이 5비트)
    ends = []
    for bits in (LOW_BITS, HIGH_BITS):
        q = copy.deepcopy(model)
        nn.quantize(q, group_size=GROUP_SIZE, bits=bits, class_predicate=lambda p, m: hasattr(m, "to_quantized"))
        ends.append(compute_bits_per_weight(q))
        del q
    target = sum(ends) / 2
    threshold = estimate_threshold(model, sens, target, LOW_BITS, GROUP_SIZE, HIGH_BITS, GROUP_SIZE)

    def predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        return {"bits": HIGH_BITS, "group_size": GROUP_SIZE} if sens[path] > threshold else True

    model, config = quantize_model(model, config, group_size=GROUP_SIZE, bits=LOW_BITS, quant_predicate=predicate)
    restore_embedding(model)
    # mlx-lm 의 save 는 저장하면서 모델의 가중치를 비우므로, 평균 비트는 저장하기 전에 잰다
    bits_per_weight = compute_bits_per_weight(model)
    save(str(out), str(source), model, tokenizer, config)
    for name in TOKENIZER_FILES:
        if (source / name).exists():
            shutil.copy2(source / name, out / name)
    (out / "sensitivities.json").write_text(json.dumps(sens, indent=1), encoding="utf-8")

    calib_info = json.loads((calib / "chunks_info.json").read_text(encoding="utf-8"))
    size = sum(p.stat().st_size for p in out.glob("*.safetensors"))
    info = {"name": "mix45_g64", "bits_per_weight": round(bits_per_weight, 3),
            "target_bpw": round(target, 3), "five_bit_layers": sum(s > threshold for s in sens.values()),
            "layers": len(sens), **{k: calib_info[k] for k in ("chunks", "chunk_len", "images_used", "visual_share")},
            "gib": round(size / 2**30, 3), "seconds": round(time.time() - started, 1)}
    (out / "quant_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- 명령줄
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--ckpt", default=default_ckpt_dir(), help="KLaVA-2 체크포인트 폴더(기본: KLAVA_CKPT 또는 저장소 기본값)")
        sp.add_argument("--calib", default=str(DEFAULT_CALIB), help=f"보정 자료 폴더(기본: {DEFAULT_CALIB})")
        return sp

    pool = common(sub.add_parser("calib-pool", help="학습 원천 대화에서 보정용 대화를 고른다"))
    pool.add_argument("--src", required=True, help="원천 jsonl 들이 있는 폴더(<원천 이름>.jsonl)")
    pool.add_argument("--image-root", required=True,
                      help="원천 행의 이미지 절대 경로 앞부분. 이 부분을 뗀 상대 경로를 images.txt 에 적는다")
    pool.set_defaults(func=cmd_calib_pool)

    common(sub.add_parser("calib-embeds", help="이미지 특징을 붙여 보정 조각을 만든다")).set_defaults(func=cmd_calib_embeds)

    mix = common(sub.add_parser("mix45", help="보정 조각으로 mix45_g64 언어 모델 폴더를 만든다"))
    mix.add_argument("--out", default=None, help="출력 폴더(기본: <ckpt>/mlx/klava-lm-mix45_g64)")
    mix.set_defaults(func=cmd_mix45)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
