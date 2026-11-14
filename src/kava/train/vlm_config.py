"""accelerate + PEFT + FSDP 기반 VLM 학습 하이퍼파라미터"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class VLMConfig:
    # 실험과 모델
    run_root: str = "runs"
    run_name: str = "klava_align"
    stage: str = "align" # 'align' | 'instruct'

    exaone_id: str = "LGAI-EXAONE/EXAONE-4.0-1.2B" # Huggingface ID

    # 'siglip2'만 지원한다. AxisMF 백본은 CUDA 전용 mamba-ssm 커널 의존으로 제거했다.
    vision_backbone: str = "siglip2"

    # SigLIP2 NaFlex 전용
    siglip_model_id: str = "google/siglip2-so400m-patch16-naflex"
    siglip_num_patches: int = 784 # 시각 토큰 시퀀스 최대 길이(운영 체크포인트 기준)

    attn_implementation: str = "flash_attention_2" # 'sdpa' | 'flash_attention_2' (LM용)
    projector_init: str = "" # stage 1 projector.safetensors 경로(미설정: 랜덤)
    # 표지 토큰 임베딩 행 파일(marker_embeddings.safetensors). 비우면 projector_init과 같은 디렉터리의 파일을
    # 쓰고, projector_init도 없으면 전체 입력 임베딩의 평균으로 시작한다.
    marker_init: str = ""

    # LM
    lora_enable: bool = False # True | False
    freeze_lm: bool = False # instruct에서도 EXAONE 가중치를 동결할 때 명시
    lora_r: int | None = 128 # rank
    lora_alpha: int | None = 256 # alpha
    lora_dropout: float | None = 0.05
    lora_targets: str | None = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"

    # vision encoder
    train_vision: bool = False # instruct에서 unfreeze 여부
    vision_lr: float = 2e-6 # vision encoder lr

    # data
    data_manifest: str = os.path.join("data", "vlm", "align_stage1.train.jsonl")
    tokenizer_name: str = "LGAI-EXAONE/EXAONE-4.0-1.2B"
    img_size: int = 384
    max_len: int = 8192 # 텍스트 토큰 기준(이미지 자리는 1토큰). 시각 토큰은 이미지마다 더해진다
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    num_workers: int = 8
    prefetch_factor: int = 6
    add_default_system: bool = False # EXAONE-4.5 규칙: 기본 system 프롬프트를 넣지 않는다
    train_aug: bool = False

    # optimizer와 schedule
    epochs: int = 1
    base_lr: float = 1e-3 # align: projector lr
    projector_lr: float = 2e-5 # instruct: projector LR
    lm_lr: float = 2e-5 # instruct: LM LR (full fine-tuning)
    lm_lora_lr: float = 1e-4 # instruct: LoRA LR
    marker_lr: float = 0.0 # 표지 행 LR(full 제외). 0 이하면 그 단계의 projector LR과 같다
    min_lr_ratio: float = 0.0 # cosine decay to 0
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0
    warmup_ratio: float = 0.03
    max_steps: int = 0 # >0이면 그 스텝에서 조기 종료(스모크, 디버그 용도)
    fused_optimizer: bool = True  

    # resume
    resume: str = "" # 예시) runs/klava_instruct/ckpts/last
    # 끝난 full 체크포인트(meta.json, language_model.safetensors 등)의 모든 가중치로 시작한다. optimizer, scheduler,
    # step, 데이터 위치는 새로 시작한다(--resume과 다르다). 예시) runs/klava_instruct_784_full/ckpts/fin
    init_from: str = ""

    # precision
    param_dtype: str = "bfloat16"
    activation_checkpointing: bool = False

    # 속도 설정. 손실과 gradient는 바뀌지 않는다(KLaVA.forward 참고).
    supervised_logits_only: bool = True # 라벨이 있는 위치에서만 출력층(어휘 102,400)과 교차 엔트로피를 계산
    pack_sequences: bool = True # micro batch의 표본을 패딩 없이 이어 FlashAttention-2 가변 길이로 계산
    loss_chunk_tokens: int = 4096 # 라벨 위치 교차 엔트로피를 이 개수씩 나눠 계산(역전파 때 logits 재계산). 0이면 한 번에
    adaptive_ac_tokens: int = 0 # >0: activation_checkpointing이 켜져 있을 때 micro batch 토큰 수가 이보다 큰 경우에만 LM 층 checkpointing
    # 교사 증류(EXAONE-4.0-32B 무작위 표본 희소 로짓). kd_dir이 비어 있으면 끈다. kd_key가 있는 행의 라벨 위치에서
    # 토큰 손실 = (1 - kd_alpha) * CE(정답) + kd_alpha * CE(교사 표본 분포). 다른 행과 위치는 CE 그대로다.
    kd_dir: str = ""
    kd_alpha: float = 0.5
    full_fsdp: bool = True # full 학습을 FSDP2(ZeRO-3)로. False면 DDP(PCIe만 있는 노드에서 통신이 적다)
    fsdp_reshard_after_forward: bool = True # FSDP2에서 forward 뒤 파라미터를 다시 나눌지(False면 역전파와 재계산 때 다시 모으지 않는다)

    # seed와 logging
    seed: int = 42
    log_every: int = 10
    save_every_epoch: bool = True
    save_every_steps: int = 0 #
    use_wandb: bool = False
    wandb_project: str = ""
    wandb_entity: str = ""
    wandb_run_name: str = ""

    @property
    def lm_mode(self) -> str:
        if self.stage == 'instruct' and self.freeze_lm and self.lora_enable:
            raise ValueError("freeze_lm and lora_enable cannot both be enabled")
        return 'frozen' if self.stage == 'align' or self.freeze_lm else "lora" if self.lora_enabled else "full"
    @property
    def lora_enabled(self) -> bool:
        if self.stage == 'instruct' and self.freeze_lm and self.lora_enable:
            raise ValueError("freeze_lm and lora_enable cannot both be enabled")
        return self.lora_enable and self.stage == "instruct"

    @property
    def run_dir(self) -> str:
        return os.path.join(self.run_root, self.run_name) if self.run_name else self.run_root

    @property
    def ckpt_dir(self) -> str:
        return os.path.join(self.run_dir, "ckpts")

    @property
    def lora_target_list(self) -> list[str]:
        return [t.strip() for t in self.lora_targets.split(",") if t.strip()]
