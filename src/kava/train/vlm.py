"""정렬과 지시 학습 단계에서 사용하는 VLM 학습 코드."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from datetime import timedelta

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, StateDictType
from torch.utils.data import DataLoader
from accelerate import Accelerator, DistributedDataParallelKwargs, FullyShardedDataParallelPlugin
from accelerate.utils import InitProcessGroupKwargs
from accelerate.utils import set_seed
from safetensors.torch import save_file, load_file

from kava.device import max_memory_allocated_gib, synchronize
from kava.model_vlm import (
    MARKER_EMBEDDINGS_FILE, build_vlm, load_marker_embeddings, mean_marker_rows, save_marker_embeddings,
)
from kava.vision.siglip2 import Siglip2Config
from kava.train.vlm_config import VLMConfig
from kava.train.optim import make_lr_scheduler
from kava.data.tokenizer import KLAVA_MARKER_TOKENS, load_klava_tokenizer, marker_token_ids
from kava.data.vlm import load_manifest, VLMDataset, collate_vlm


_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
TRAINER_STATE_FILE = "trainer_state.pt"

def _str2bool(s):
    return str(s).lower() in ("1", "true", "yes")

def parse_option() -> VLMConfig:
    cfg = VLMConfig()
    parser = argparse.ArgumentParser()
    for field, val in vars(cfg).items():
        if isinstance(val, bool):
            parser.add_argument(f"--{field}", type=_str2bool, default=val)
        else:
            parser.add_argument(f"--{field}", type=type(val), default=val)
    args = parser.parse_args()
    for field in vars(cfg):
        setattr(cfg, field, getattr(args, field))
    return cfg

def build_lora_config(cfg: VLMConfig):
    from peft import LoraConfig
    return LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_list, bias="none", task_type="CAUSAL_LM",
    )

def make_optimizer(vlm, cfg: VLMConfig, fused: bool, train_vision: bool):
    """projector(LoRA, vision encoder) 학습 파라미터로 param group 구성."""
    proj_params = [p for p in vlm.connector.parameters() if p.requires_grad]

    groups = []
    proj_lr = cfg.projector_lr if cfg.stage == 'instruct' else cfg.base_lr
    groups.append({"params": proj_params, "lr": proj_lr})
    if getattr(vlm, "marker_embeds", None) is not None:
        # 표지 행(fp32 사본)만 담는 그룹. weight decay는 그룹에서 0으로 고정하고, lr은 기본적으로 projector와 같다.
        groups.append({"params": [vlm.marker_embeds], "weight_decay": 0.0,
                       "lr": cfg.marker_lr if cfg.marker_lr > 0 else proj_lr})
    if cfg.stage == 'instruct' and cfg.lm_mode != 'frozen':
        if cfg.lora_enabled: # LM LoRA
            lora_params = [p for p in vlm.language_model.parameters() if p.requires_grad]
            groups.append({"params": lora_params, "lr": cfg.lm_lora_lr})
        else:
            lm_params = [p for p in vlm.language_model.parameters() if p.requires_grad]
            groups.append({"params": lm_params, "lr": cfg.lm_lr})
    if train_vision: # vision encoder
        vis_params = [p for p in vlm.vision_encoder.backbone.parameters() if p.requires_grad]
        groups.append({"params": vis_params, "lr": cfg.vision_lr})
    return torch.optim.AdamW(
        groups, betas=(cfg.beta1, cfg.beta2), eps=1e-8,
        weight_decay=cfg.weight_decay, fused=fused
    )

def marker_init_path(cfg: VLMConfig) -> str:
    """instruct 시작점의 표지 행 파일: marker_init, 없으면 projector_init과 같은 디렉터리의 파일."""
    if cfg.marker_init:
        return cfg.marker_init
    if cfg.projector_init:
        return os.path.join(os.path.dirname(cfg.projector_init), MARKER_EMBEDDINGS_FILE)
    return ""

def embedding_keys(vlm) -> list[str]:
    """LM state dict에서 입력 임베딩 가중치를 찾을 키: 입력 임베딩, 그다음 tied lm_head."""
    lm = vlm.language_model
    targets = [m for m in (lm.get_input_embeddings(), lm.get_output_embeddings()) if m is not None]
    names = {id(m): n for n, m in lm.named_modules(remove_duplicate=False)}
    return [f"{names[id(m)]}.weight" for m in targets if id(m) in names]

def marker_meta(vlm) -> dict:
    return {"marker_tokens": list(KLAVA_MARKER_TOKENS), "marker_token_ids": list(vlm.marker_ids),
            "marker_embeddings": MARKER_EMBEDDINGS_FILE}

def _swap_in(tmp: str, final: str):
    """tmp(완성된 체크포인트)를 final 자리로 옮긴다. 옛 final은 final.old로 비켜 두었다가 지운다."""
    if tmp == final:
        return
    old = final + ".old"
    if os.path.isdir(old):
        shutil.rmtree(old)
    if os.path.isdir(final):
        os.rename(final, old)
    os.rename(tmp, final)
    if os.path.isdir(old):
        shutil.rmtree(old)


def save_ckpt(
    accelerator, vlm, cfg: VLMConfig, tag: str, step: int,
    optimizer=None, scheduler=None, epoch: int = 0, wandb_id: str | None = None
):
    accelerator.wait_for_everyone()

    out = os.path.join(cfg.ckpt_dir, tag)
    # "last"는 save_every_steps마다 덮어쓰므로 옆 폴더(last.tmp)에 다 쓴 뒤 바꿔 끼운다. 저장 중에 죽어도 직전
    # 재개 지점이 남는다.
    final = out
    t_save = time.time()
    if os.environ.get("KAVA_CKPT_KEEP_ONE") == "1":
        # 볼륨에 체크포인트 두 개(last와 last.tmp, 또는 last와 fin)를 둘 자리가 없을 때:
        # 저장 전에 이전 last(남은 last.tmp, last.old 포함)와 같은 이름의 폴더를 지우고 제자리에 쓴다. 디스크에는
        # 체크포인트가 하나만 남지만, 저장하는 동안 죽으면 재개할 지점이 없다.
        # 네트워크 볼륨은 지운 자리를 늦게 돌려줄 수 있으므로 KAVA_CKPT_NEED_GB만큼 빌 때까지(최대 20분) 기다린다.
        if accelerator.is_main_process:
            for name in ("last", "last.tmp", "last.old", tag):
                d = os.path.join(cfg.ckpt_dir, name)
                if os.path.isdir(d):
                    # resume.json을 먼저 지운다: 지우다 죽은 폴더가 완성된 체크포인트로 보이지 않게 한다
                    if os.path.exists(os.path.join(d, "resume.json")):
                        os.remove(os.path.join(d, "resume.json"))
                    shutil.rmtree(d)
            need = float(os.environ.get("KAVA_CKPT_NEED_GB", "0")) * 2**30
            os.makedirs(cfg.ckpt_dir, exist_ok=True)
            t_wait = time.time()
            while shutil.disk_usage(cfg.ckpt_dir).free < need and time.time() - t_wait < 1200:
                time.sleep(15)
            free = shutil.disk_usage(cfg.ckpt_dir).free
            if free < need:
                raise RuntimeError(f"[ckpt] {cfg.ckpt_dir}: {free / 2**30:.1f} GiB free after 20 min, "
                                   f"{need / 2**30:.0f} GiB needed for {tag}")
            print(f"[ckpt] keep-one mode: previous checkpoint removed, {free / 2**30:.1f} GiB free "
                  f"(waited {time.time() - t_wait:.0f} s)", flush=True)
        accelerator.wait_for_everyone()
    elif tag == "last":
        out = final + ".tmp"
        if accelerator.is_main_process:
            for d in (out, final + ".old"):
                if os.path.isdir(d):
                    shutil.rmtree(d)
        accelerator.wait_for_everyone()
    os.makedirs(out, exist_ok=True)

    if cfg.lm_mode == "full": # 샤딩 통합
        full_state_dict = accelerator.get_state_dict(vlm)
        unwrapped_full = accelerator.unwrap_model(vlm)
        if accelerator.is_main_process:
            # projector
            proj_state_dict = {
                k[len("connector."):]: v.detach().to(torch.float32).cpu().clone()
                for k, v in full_state_dict.items() if k.startswith("connector.")
            }
            save_file(proj_state_dict, os.path.join(out, "projector.safetensors"))

            # LM
            lm_state_dict = {
                k[len("language_model."):]: v.detach().to(torch.float32).cpu().clone()
                for k, v in full_state_dict.items() if k.startswith("language_model.")
            }
            save_file(lm_state_dict, os.path.join(out, "language_model.safetensors"))

            # 표지 행: full 모드는 LM 입력 임베딩 안에서 학습하므로 통합 state dict에서 뽑는다
            emb_weight = next(lm_state_dict[k] for k in embedding_keys(unwrapped_full) if k in lm_state_dict)
            save_marker_embeddings(os.path.join(out, MARKER_EMBEDDINGS_FILE), unwrapped_full.marker_ids,
                                   emb_weight[unwrapped_full.marker_ids])

            # vision encoder
            if cfg.train_vision:
                vis_state_dict = {
                    k[len("vision_encoder.backbone."):]: v.detach().to(torch.float32).cpu().clone()
                    for k, v in full_state_dict.items() if k.startswith("vision_encoder.backbone.")
                }
                save_file(vis_state_dict, os.path.join(out, "vision_encoder.safetensors"))
            
            meta = {
                "stage": cfg.stage, "exaone_id": cfg.exaone_id,
                "vision_backbone": cfg.vision_backbone,
                # SigLIP-2 재구성용.
                "siglip_model_id": cfg.siglip_model_id, "siglip_num_patches": cfg.siglip_num_patches,
                # LM
                "lm_mode": cfg.lm_mode,
                "lora": cfg.lora_enabled, "lora_r": cfg.lora_r, "lora_alpha": cfg.lora_alpha,
                "lora_targets": cfg.lora_target_list if cfg.lora_enabled else [],
                "img_size": cfg.img_size, "vision_hidden": vlm.vision_encoder.hidden_size,
                "train_vision": cfg.train_vision, "vision_encoder_finetuned": cfg.train_vision,
                "step": step, "data_manifest": cfg.data_manifest,
                **marker_meta(unwrapped_full),
                **({"init_from": cfg.init_from} if cfg.init_from else {}),
            }
            json.dump(meta, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=4)
            
        accelerator.save_state(os.path.join(out, "accel_state")) # optimizer, scheduler, rng 포함
        synchronize(str(accelerator.device))
        accelerator.wait_for_everyone()
        
        if accelerator.is_main_process:
            with open(os.path.join(out, "resume.json"), "w") as f:
                json.dump({"global_step": step, "epoch": epoch, "wandb_id": wandb_id,}, f)
            _swap_in(out, final)
            print(f"[ckpt] saved: {final} (full, step {step}, {time.time() - t_save:.0f} s)", flush=True)
        accelerator.wait_for_everyone()
        return

    if not accelerator.is_main_process: # main process에서만 저장
        return
    unwrapped = accelerator.unwrap_model(vlm)

    # projector(fp32로 저장)
    proj_state_dict = {
        k: v.detach().to(torch.float32).cpu()
        for k, v in unwrapped.connector.state_dict().items()
    }
    save_file(proj_state_dict, os.path.join(out, "projector.safetensors"))

    # 표지 행(모든 모드)
    save_marker_embeddings(os.path.join(out, MARKER_EMBEDDINGS_FILE), unwrapped.marker_ids, unwrapped.marker_rows())

    # LoRA adapter(stage 2)
    if cfg.stage == 'instruct':
        if cfg.lora_enabled:
            unwrapped.language_model.save_pretrained(os.path.join(out, "adapter"))
        
    # Vision encoder
    train_vision = cfg.train_vision and cfg.stage == "instruct"
    if train_vision:
        vis_state_dict = {
            k: v.detach().to(torch.float32).cpu()
            for k, v in unwrapped.vision_encoder.backbone.state_dict().items()
        }
        save_file(vis_state_dict, os.path.join(out, "vision_encoder.safetensors"))

    meta = {
        "stage": cfg.stage, "exaone_id": cfg.exaone_id,
        "vision_backbone": cfg.vision_backbone,
        # SigLIP-2 재구성용.
        "siglip_model_id": cfg.siglip_model_id, "siglip_num_patches": cfg.siglip_num_patches,
        "lm_mode": cfg.lm_mode, "lm_frozen": cfg.lm_mode == 'frozen',
        "lora": cfg.lora_enabled, "lora_r": cfg.lora_r, "lora_alpha": cfg.lora_alpha,
        "lora_targets": cfg.lora_target_list if cfg.lora_enabled else [],
        "img_size": cfg.img_size,
        "vision_hidden": unwrapped.vision_encoder.hidden_size,
        "train_vision": train_vision, "vision_encoder_finetuned": train_vision,
        "step": step, "data_manifest": cfg.data_manifest,
        **marker_meta(unwrapped),
    }
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), ensure_ascii=False, indent=4)
    # 모델 가중치와 별도로 학습 재개에 필요한 상태를 저장한다
    if optimizer is not None and scheduler is not None:
        trainer_state = {
            "global_step": step, "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            "wandb_id": wandb_id,
            # 재개 시 데이터, 스케줄 정합 검증용
            "grad_accum_steps": cfg.grad_accum_steps, "micro_batch_size": cfg.micro_batch_size,
            "num_processes": accelerator.num_processes, "epochs": cfg.epochs,
        }
        torch.save(trainer_state, os.path.join(out, TRAINER_STATE_FILE))
    _swap_in(out, final)
    tags = (
        "projector + markers"
        + (" + adapter" if cfg.lora_enabled else "") + (" + vision" if train_vision else "")
        + (" + trainer_state" if optimizer is not None else "")
    )
    print(f"[ckpt] saved: {out} ({tags})", flush=True)


def load_resume_metadata(cfg: VLMConfig) -> dict:
    """가중치나 optimizer 로딩 전에 재개 모드의 호환성을 확인한다."""
    resume_dir = cfg.resume
    if not os.path.isdir(resume_dir):
        raise FileNotFoundError(f"--resume 경로가 디렉터리가 아닙니다: {resume_dir}")

    meta = {}
    meta_path = os.path.join(resume_dir, "meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    saved_mode = meta.get("lm_mode")
    if saved_mode is None:
        if meta.get("stage") == "align":
            saved_mode = "frozen"
        elif meta.get("stage") == "instruct" and type(meta.get("lora")) is bool:
            saved_mode = "lora" if meta["lora"] else "full"
        else:
            raise ValueError("[Resume] 체크포인트의 LM 모드를 확인할 수 없습니다.")
    if saved_mode != cfg.lm_mode:
        raise ValueError(f"[Resume] 'lm_mode' 불일치: ckpt={saved_mode} vs cfg={cfg.lm_mode}. 동일 설정으로 재개하세요.")
    # 아키텍처 정합 검증
    for key, cur in (("vision_backbone", cfg.vision_backbone), ("stage", cfg.stage),
                     ("lora_r", cfg.lora_r), ("lora_alpha", cfg.lora_alpha)):
        if key in meta and meta[key] != cur:
            raise ValueError(f"[Resume] '{key}' 불일치: ckpt={meta[key]} vs cfg={cur}. 동일 설정으로 재개하세요.")
    return meta


def load_init_from_metadata(cfg: VLMConfig) -> dict:
    """--init_from 체크포인트가 이 학습 설정과 같은 구조의 full 체크포인트인지 가중치를 올리기 전에 확인한다."""
    from kava.ckpt import load_meta
    if cfg.lm_mode != "full":
        raise ValueError(f"--init_from은 full 학습(lm_mode=full)에서만 씁니다: 현재 lm_mode={cfg.lm_mode}")
    meta = load_meta(cfg.init_from)
    if meta.get("lm_mode") != "full" or meta.get("lora"):
        raise ValueError(f"[init_from] full 체크포인트가 아닙니다: lm_mode={meta.get('lm_mode')} lora={meta.get('lora')}")
    for key, cur in (("exaone_id", cfg.exaone_id), ("vision_backbone", cfg.vision_backbone),
                     ("siglip_model_id", cfg.siglip_model_id), ("siglip_num_patches", cfg.siglip_num_patches)):
        if meta.get(key) != cur:
            raise ValueError(f"[init_from] '{key}' 불일치: ckpt={meta.get(key)} vs cfg={cur}")
    for name in ("language_model.safetensors", "projector.safetensors", MARKER_EMBEDDINGS_FILE):
        if not os.path.isfile(os.path.join(cfg.init_from, name)):
            raise FileNotFoundError(f"[init_from] {name}이 없습니다: {cfg.init_from}")
    if ((meta.get("vision_encoder_finetuned") or meta.get("train_vision"))
            and not os.path.isfile(os.path.join(cfg.init_from, "vision_encoder.safetensors"))):
        raise FileNotFoundError(f"[init_from] meta에는 vision 미세조정 기록이 있으나 vision_encoder.safetensors가 없습니다")
    return meta


def init_model_weights(vlm, cfg: VLMConfig, marker_ids: list[int], dtype, is_main: bool) -> dict | None:
    """FSDP로 감싸기 전의 시작 가중치: projector_init, 표지 행, 그리고 init_from이 있으면 그 체크포인트의 전체 가중치.

    init_from은 추론 로드(kava.eval.vlm_generate.load_checkpoint_weights)와 같은 함수로 projector, vision 백본,
    full LM(language_model.safetensors), 표지 행을 차례로 덮어쓴다. 반환: init_from의 meta(없으면 None).
    """
    # Stage 1에서 학습한 projector 로드
    if cfg.projector_init:
        state_dict = {k: v.to(dtype) for k, v in load_file(cfg.projector_init).items()}
        vlm.connector.load_state_dict(state_dict, strict=True)
        if is_main:
            print(f"[VLM] projector_init: {cfg.projector_init} (keys={len(state_dict)})", flush=True)

    # Stage 2에서 사전 학습된 projector를 지정하지 않은 경우 경고 출력
    if cfg.stage == "instruct" and not cfg.projector_init and not cfg.resume and not cfg.init_from and is_main:
        print("[VLM] WARNING: instruct without --projector_init: projector starts RANDOM ", flush=True)

    # 표지 행: align 출력(또는 marker_init)에서 불러오고, 없으면 전체 입력 임베딩의 평균으로 시작한다.
    # full은 LM 입력 임베딩 안에서 lm_lr로 학습하고, 나머지 모드는 fp32 사본만 학습한다.
    marker_source = marker_init_path(cfg)
    if marker_source:
        _, marker_rows = load_marker_embeddings(marker_source, marker_ids)
    else:
        marker_rows = mean_marker_rows(vlm.language_model, len(marker_ids))
    if cfg.lm_mode == "full":
        vlm.apply_marker_rows(marker_ids, marker_rows)
    else:
        vlm.enable_marker_training(marker_ids, marker_rows)
    if is_main:
        print(f"[VLM] marker rows {KLAVA_MARKER_TOKENS}={marker_ids}: "
              f"{marker_source or 'mean of input embeddings'} ({'in LM embedding' if cfg.lm_mode == 'full' else 'fp32 copy'})",
              flush=True)

    if not cfg.init_from:
        return None
    # 끝난 체크포인트의 모든 가중치로 위 시작값을 덮어쓴다(optimizer, scheduler, step은 새로 시작한다)
    from kava.eval.vlm_generate import load_checkpoint_weights
    meta = load_init_from_metadata(cfg)
    loaded = load_checkpoint_weights(vlm, cfg.init_from, meta, marker_ids=marker_ids,
                                     device=str(next(vlm.language_model.parameters()).device))
    if not loaded["full_lm"]:
        raise RuntimeError(f"[init_from] full LM 가중치를 올리지 못했습니다: {loaded}")
    if is_main:
        print(f"[VLM] init_from: {cfg.init_from} (saved step={meta.get('step')}, full LM, "
              f"vision={'fine-tuned' if loaded['ft_vision'] else 'base'}, projector, markers {loaded['marker_ids']}); "
              f"optimizer, scheduler and data position start fresh", flush=True)
    return meta


def load_resume_weights(vlm, cfg: VLMConfig, dtype, is_main: bool) -> dict:
    """resume ckpt 디렉터리에서 학습 대상 가중치(projector, vision, adapter)를 로드."""
    meta = load_resume_metadata(cfg)
    resume_dir = cfg.resume

    # projector
    proj_path = os.path.join(resume_dir, "projector.safetensors")
    if os.path.exists(proj_path):
        vlm.connector.load_state_dict({k: v.to(dtype) for k, v in load_file(proj_path).items()}, strict=True)

    # 표지 행: 새 형식 체크포인트에는 항상 있으므로 없으면 오류다
    _, marker_rows = load_marker_embeddings(os.path.join(resume_dir, MARKER_EMBEDDINGS_FILE), vlm.marker_ids)
    vlm.set_marker_rows(marker_rows)

    # vision backbone(stage 2 train_vision일 때만 저장). 만약 있으면 기존 체크포인트 대신 stage 2의 가중치로 덮어씀
    vision_path = os.path.join(resume_dir, "vision_encoder.safetensors")
    if os.path.exists(vision_path):
        vision_dtype = next(vlm.vision_encoder.backbone.parameters()).dtype
        vlm.vision_encoder.backbone.load_state_dict(
            {k: v.to(vision_dtype) for k, v in load_file(vision_path).items()}, strict=True)
    elif meta.get("vision_encoder_finetuned") or meta.get("train_vision"):
        if is_main:
            raise RuntimeError(
                f"[Resume 경고] meta엔 vision 미세조정 기록이 있으나 {vision_path} 없음: "
                f"vision 백본이 미세조정 이전 상태로 복원됨(진행분 유실 가능)."
            )
        
    # LoRA adapter
    adapter_dir = os.path.join(resume_dir, "adapter")
    if cfg.lora_enabled and os.path.isdir(adapter_dir):
        from peft import load_peft_weights, set_peft_model_state_dict
        adapter_device = str(next(vlm.language_model.parameters()).device)
        incompat = set_peft_model_state_dict(
            vlm.language_model, load_peft_weights(adapter_dir, device=adapter_device))
        miss = list(getattr(incompat, "missing_keys", []) or [])
        lora_missing = [k for k in miss if "lora_" in k]
        if lora_missing:
            raise RuntimeError(
                f"[Resume 경고] adapter LoRA 키 누락 {len(lora_missing)}개(예: {lora_missing[:3]}). "
                f"lora_targets, r, alpha가 ckpt와 다를 수 있음."
            )
    elif cfg.lora_enabled and is_main:
        raise RuntimeError(f"[Resume 경고] adapter 디렉터리 없음: {adapter_dir} (LoRA가 랜덤에서 시작됨)")
    if is_main:
        print(f"[Resume] weights: {resume_dir} (saved step={meta.get('step')})", flush=True)
    return meta


def load_resume_trainer_state(cfg: VLMConfig, optimizer, scheduler, accelerator, is_main: bool):
    """trainer_state.pt에서 optimizer, scheduler, step, RNG를 복원. 반환: (global_step, epoch, wandb_id)."""
    trainer_state_path = os.path.join(cfg.resume, TRAINER_STATE_FILE)
    if not os.path.exists(trainer_state_path):
        if is_main:
            print(
                f"[Resume 경고] {TRAINER_STATE_FILE} 없음: optimizer, step 복원 불가. "
                f"가중치만 이어받고 step 0, 새 optimizer로 시작합니다.",
                flush=True
            )
        return 0, 0, None
    state_dict = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
    # 스케줄, 데이터 정합 검증
    for key, cur in (("grad_accum_steps", cfg.grad_accum_steps), ("num_processes", accelerator.num_processes), ("epochs", cfg.epochs)):
        saved = state_dict.get(key)
        if saved is not None and saved != cur and is_main:
            print(
                f"[Resume 경고] '{key}' 불일치: ckpt={saved} vs 현재={cur}. "
                f"LR 스케줄과 데이터 위치가 원본과 달라질 수 있음.",
                flush=True
            )
    # optimizer, scheulder, RNG 로드
    optimizer.load_state_dict(state_dict["optimizer"])
    scheduler.load_state_dict(state_dict["scheduler"])
    if state_dict.get("torch_rng") is not None:
        torch.set_rng_state(state_dict["torch_rng"])
    if state_dict.get("cuda_rng") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state_dict["cuda_rng"])
        except Exception:
            pass
    return int(state_dict.get("global_step", 0)), int(state_dict.get("epoch", 0)), state_dict.get("wandb_id")


def main():
    cfg = parse_option()
    if cfg.resume:
        load_resume_metadata(cfg)
    if cfg.init_from:
        load_init_from_metadata(cfg) # 모델을 만들기 전에 경로와 구조를 확인한다
    dtype = _DTYPES[cfg.param_dtype]
    # 체크포인트 저장 중 rank 0이 네트워크 볼륨에 수십 GB를 쓰는 동안 다른 rank가 barrier에서 기다리므로, NCCL 기본
    # 대기 한도(10분)를 늘린다.
    fsdp_plugin, kwargs_handlers = None, [InitProcessGroupKwargs(timeout=timedelta(minutes=60))]
    if cfg.lm_mode == "full" and cfg.full_fsdp:
        fsdp_plugin = FullyShardedDataParallelPlugin(
            fsdp_version=2,
            reshard_after_forward=cfg.fsdp_reshard_after_forward, # True: ZeRO-3, False: forward 뒤 파라미터 유지(통신 감소)
            auto_wrap_policy="transformer_based_wrap",
            transformer_cls_names_to_wrap=["Exaone4DecoderLayer"],
            mixed_precision_policy=MixedPrecisionPolicy(
                param_dtype=dtype,
                reduce_dtype=torch.float32
            ),
            state_dict_type=StateDictType.FULL_STATE_DICT,
        )
    else:
        # DDP: gradient를 통신 버킷과 같은 메모리에 두어 fp32 gradient 사본만큼 아낀다(값은 같다)
        kwargs_handlers.append(DistributedDataParallelKwargs(gradient_as_bucket_view=True))
    accelerator = Accelerator(
        kwargs_handlers=kwargs_handlers,
        mixed_precision=(
            "bf16" if cfg.param_dtype == "bfloat16"
            else "fp16" if cfg.param_dtype == "float16" else "no"
        ),
        gradient_accumulation_steps=cfg.grad_accum_steps,
        log_with=("wandb" if cfg.use_wandb else None),
        project_dir=cfg.run_dir,
        fsdp_plugin=fsdp_plugin,
    )
    set_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    is_main = accelerator.is_main_process

    log_fh = None
    if is_main:
        # run_dir(runs/<run_name>) 경로에 산출물 정리
        os.makedirs(cfg.run_dir, exist_ok=True)
        with open(os.path.join(cfg.run_dir, "config.json"), "w") as f: # config 정리
            json.dump({**vars(cfg), "run_dir": cfg.run_dir, "ckpt_dir": cfg.ckpt_dir, "num_processes": accelerator.num_processes},
                f, indent=4, ensure_ascii=False
            )
        log_fh = open(os.path.join(cfg.run_dir, "log.jsonl"), "a", buffering=1) # log
        print(f"[VLM] outputs > {cfg.run_dir}/(config.json, log.jsonl, ckpts/)", flush=True)

    tokenizer = load_klava_tokenizer(cfg.tokenizer_name)
    marker_ids = marker_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    lora_config = build_lora_config(cfg) if cfg.lora_enabled else None
    vlm = build_vlm(
        exaone_id=cfg.exaone_id,
        vision_backbone=cfg.vision_backbone,
        siglip_cfg=Siglip2Config(
            model_id=cfg.siglip_model_id,
            max_num_patches=cfg.siglip_num_patches,
        ),
        lora_config=lora_config,
        lm_master_dtype=torch.float32 if cfg.lm_mode == 'full' else torch.bfloat16,
        vis_master_dtype=torch.float32 if cfg.train_vision else torch.bfloat16,
        con_master_dtype=torch.float32,
        device=str(accelerator.device), attn_implementation=cfg.attn_implementation, verbose=is_main,
    )
    vlm.supervised_logits_only = cfg.supervised_logits_only
    vlm.pack_sequences = cfg.pack_sequences and cfg.supervised_logits_only
    vlm.loss_chunk_tokens = cfg.loss_chunk_tokens
    vlm.adaptive_ac_tokens = cfg.adaptive_ac_tokens if cfg.activation_checkpointing else 0
    vlm.kd_alpha = cfg.kd_alpha
    if cfg.kd_dir and not cfg.supervised_logits_only:
        raise ValueError("kd_dir(교사 증류)는 supervised_logits_only=true가 필요합니다")
    if is_main:
        print(
            f"[VLM] vision backbone=SigLIP-2 NaFlex: id={cfg.siglip_model_id} "
            f"vision_hidden={vlm.vision_encoder.hidden_size} seq_len={cfg.siglip_num_patches}",
            flush=True
        )
        print(f"[VLM] supervised_logits_only={vlm.supervised_logits_only} "
              f"pack_sequences={vlm.pack_sequences and vlm._can_pack()} attn={cfg.attn_implementation} "
              f"loss_chunk_tokens={vlm.loss_chunk_tokens} adaptive_ac_tokens={vlm.adaptive_ac_tokens}", flush=True)

    # 시작 가중치(projector_init, 표지 행, init_from). FSDP로 감싸기(accelerator.prepare) 전에 올린다.
    init_model_weights(vlm, cfg, marker_ids, dtype, is_main)

    # resume: 저장된 ckpt의 학습 가중치로 위 stage 1 init을 덮어써 이어 학습 준비(가중치만, optimizer는 뒤에서)
    resume_meta = load_resume_weights(vlm, cfg, dtype, is_main) if cfg.resume and cfg.lm_mode != "full" else None

    train_vision = cfg.train_vision and cfg.stage == "instruct"
    vlm.set_trainable(
        train_lm=(False if cfg.lm_mode == 'frozen' else None if cfg.lm_mode == 'lora' else True), train_projector=True,
        train_vision=train_vision
    )
    if cfg.activation_checkpointing:
        vlm.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if cfg.lora_enabled:
            vlm.language_model.enable_input_require_grads() # frozen base+adapter에서 grad 전파 보장
        if train_vision:
            vlm.vision_encoder.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    records = load_manifest(cfg.data_manifest)
    ds = VLMDataset(
        records, cfg.tokenizer_name, stage=cfg.stage, img_size=cfg.img_size,
        max_len=cfg.max_len, train_aug=cfg.train_aug,
        add_default_system=cfg.add_default_system,
        vision_backbone=cfg.vision_backbone, siglip_model_id=cfg.siglip_model_id,
        max_num_patches=cfg.siglip_num_patches, kd_dir=cfg.kd_dir,
    )
    if is_main and cfg.kd_dir:
        n_kd = sum(1 for r in records if r.get("kd_key"))
        print(f"[KD] teacher samples {cfg.kd_dir}: {n_kd} rows with kd_key, alpha={cfg.kd_alpha}", flush=True)
    # 셔플 재현성용 generator(각 프로세스에서 동일 seed: resume 시 skip_first_batches가 정확히 사용 부분만 건너뜀).
    data_gen = torch.Generator()
    data_gen.manual_seed(cfg.seed)
    loader = DataLoader(
        ds, batch_size=cfg.micro_batch_size, shuffle=True, num_workers=cfg.num_workers,
        pin_memory=True, drop_last=True, persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=(cfg.prefetch_factor if cfg.num_workers > 0 else None),
        generator=data_gen,
        collate_fn=lambda b: collate_vlm(b, pad_id),
    )

    optimizer = make_optimizer(
        vlm, cfg, train_vision=train_vision,
        fused=(cfg.fused_optimizer and accelerator.device.type == "cuda")
    )

    # model, optimizer, data loader 준비
    vlm, optimizer, loader = accelerator.prepare(vlm, optimizer, loader)
    nproc = accelerator.num_processes
    opt_steps_per_epoch = max(1, math.ceil(len(loader) / cfg.grad_accum_steps))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else cfg.epochs * opt_steps_per_epoch
    warmup = int(cfg.warmup_ratio * total_steps)
    scheduler = make_lr_scheduler(optimizer, warmup * nproc, total_steps * nproc, cfg.min_lr_ratio)
    scheduler = accelerator.prepare(scheduler)

    # resume 지점 계산(optimizer, scheduler, step)
    resume_global_step, start_epoch, resume_skip_micro, resume_wandb_id = 0, 0, 0, None
    if cfg.resume:
        if cfg.lm_mode == "full":
            accelerator.load_state(os.path.join(cfg.resume, "accel_state"))
            resume_json = json.load(open(os.path.join(cfg.resume, "resume.json")))
            resume_global_step = int(resume_json["global_step"])
            resume_wandb_id = resume_json.get("wandb_id")
        else:
            resume_global_step, _saved_epoch, resume_wandb_id = load_resume_trainer_state(
            cfg, optimizer, scheduler, accelerator, is_main)
        start_epoch = resume_global_step // opt_steps_per_epoch
        resume_skip_micro = (resume_global_step % opt_steps_per_epoch) * cfg.grad_accum_steps
        if is_main:
            print(
                f"[Resume] global_step={resume_global_step}: start_epoch={start_epoch} "
                f"skip_micro_batches={resume_skip_micro}",
                flush=True
            )

    wandb_run_id = None
    if cfg.use_wandb:
        wb = {"name": cfg.wandb_run_name or cfg.run_name, "entity": cfg.wandb_entity or None, "dir": cfg.run_dir}
        if resume_wandb_id: # 같은 wandb run에 이어 로깅
            wb["id"] = resume_wandb_id
            wb["resume"] = "allow"
        accelerator.init_trackers(cfg.wandb_project, config=vars(cfg), init_kwargs={"wandb": wb})
        try: # 이후 체크포인트에 저장해 재개 시 run 연속성 유지
            wandb_run_id = accelerator.get_tracker("wandb").run.id
        except Exception:
            wandb_run_id = resume_wandb_id

    trainable = [p for p in vlm.parameters() if p.requires_grad]
    if is_main:
        n_train = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in vlm.parameters())
        global_batch = cfg.micro_batch_size * cfg.grad_accum_steps * nproc
        print(
                f"[VLM-{cfg.stage}] lora={cfg.lora_enabled} trainable={n_train/1e9:.3f}B, "
            f"total={n_total/1e9:.3f}B | #data={len(records):,} | nproc={nproc} | "
            f"global_batch={global_batch} ({cfg.micro_batch_size} micro × {cfg.grad_accum_steps} accum × {nproc} GPUs) | "
            f"opt_steps/epoch={opt_steps_per_epoch} total_steps={total_steps} warmup={warmup}",
            flush=True
        )

    vlm.train()
    # vlm.train()이 vision encoder까지 train()으로 되돌리므로 단계별 freeze을 재적용
    accelerator.unwrap_model(vlm).set_trainable(
        train_lm=(False if cfg.lm_mode == 'frozen' else None if cfg.lm_mode == 'lora' else True),
        train_projector=True, train_vision=train_vision
    )

    global_step = resume_global_step
    t0 = time.perf_counter()
    stop = False
    kd_acc: list[float] = [] # 기록 구간마다 micro batch의 교사 표본 항(없으면 nan)
    epoch = start_epoch # 루프가 한 번도 안 돌 때(완료된 run 재개)의 fin 저장용 기본값
    for epoch in range(start_epoch, cfg.epochs):
        # 처음 실행과 재개 모두 같은 셔플 순서를 사용한다
        data_gen.manual_seed(cfg.seed + epoch)
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch) # accelerate seedable sampler
        epoch_loader = loader
        if epoch == start_epoch and resume_skip_micro > 0:
            # 이미 사용한 micro-batch만 sampler 레벨에서 건너뜀
            epoch_loader = accelerator.skip_first_batches(loader, resume_skip_micro)
            if is_main:
                print(f"[Resume] epoch {epoch}: skip_first_batches({resume_skip_micro})", flush=True)
        for batch in epoch_loader:
            with accelerator.accumulate(vlm):
                out = vlm(
                    batch["input_ids"], batch["attention_mask"],
                    labels=batch["labels"], pixel_values=batch["pixel_values"],
                    pixel_attention_mask=batch.get("pixel_attention_mask"),
                    spatial_shapes=batch.get("spatial_shapes"),
                    image_counts=batch.get("image_counts"),
                    kd_ids=batch.get("kd_ids"), kd_w=batch.get("kd_w"),
                    kd_mask=batch.get("kd_mask"), kd_lab=batch.get("kd_lab"),
                )
                loss = out["loss"]
                if cfg.kd_dir:
                    kd_part = accelerator.unwrap_model(vlm).last_kd_loss
                    kd_acc.append(float("nan") if kd_part is None else float(kd_part))
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(trainable, cfg.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                if global_step % cfg.log_every == 0:
                    loss_g = accelerator.gather(loss.detach()).mean().item()
                    kd_g = None
                    if cfg.kd_dir:
                        # 이 기록 구간의 micro batch에서 교사 표본 항 평균(교사 표본이 없는 micro batch는 뺀다)
                        local = torch.tensor([sum(v for v in kd_acc if v == v), sum(1 for v in kd_acc if v == v)],
                                             device=accelerator.device, dtype=torch.float64)
                        tot = accelerator.reduce(local, reduction="sum")
                        kd_g = float(tot[0] / tot[1]) if float(tot[1]) > 0 else None
                        kd_acc.clear()
                    lr = scheduler.get_last_lr()[0]
                    if is_main:
                        dt = time.perf_counter() - t0
                        print(
                            f"Step {global_step}/{total_steps} Loss {loss_g:.4f} "
                            f"LR {lr:.2e} Grad Norm {float(grad_norm):.3f} "
                            f"{cfg.log_every/dt:.2f} it/s {max_memory_allocated_gib(str(accelerator.device)):.1f} GiB"
                            + (f" KD {kd_g:.4f}" if kd_g is not None else ""),
                            flush=True
                        )
                        rec = {
                            "step": global_step, "loss": loss_g, "lr": lr,
                            "grad_norm": float(grad_norm), "epoch": epoch
                        }
                        if kd_g is not None:
                            rec["kd_soft_ce"] = kd_g
                        if log_fh:
                            log_fh.write(json.dumps(rec) + "\n")
                        if cfg.use_wandb:
                            accelerator.log(rec, step=global_step)
                        t0 = time.perf_counter()
                if cfg.save_every_steps > 0 and global_step % cfg.save_every_steps == 0:
                    save_ckpt(accelerator, vlm, cfg, "last", global_step, # 덮어쓰기
                              optimizer=optimizer, scheduler=scheduler, epoch=epoch, wandb_id=wandb_run_id)
                if cfg.max_steps > 0 and global_step >= cfg.max_steps:
                    stop = True
                    break
        if cfg.save_every_epoch and not stop:
            save_ckpt(accelerator, vlm, cfg, f"epoch_{epoch}", global_step,
                      optimizer=optimizer, scheduler=scheduler, epoch=epoch + 1, wandb_id=wandb_run_id)
        if stop:
            break

    save_ckpt(accelerator, vlm, cfg, "fin", global_step,
              optimizer=optimizer, scheduler=scheduler, epoch=epoch, wandb_id=wandb_run_id)
    if cfg.use_wandb:
        accelerator.end_training()
    if log_fh:
        log_fh.close()


if __name__ == "__main__":
    main()
