#!/usr/bin/env bash
set -euo pipefail

ROOT="$(pwd)" # repo root 가정
NPROC="${NPROC:-4}"

RUN_NAME="${RUN_NAME:-klava_dpo}"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs}"
INIT="${INIT:?INIT=<DPO를 시작할 전체 미세조정 체크포인트 폴더(ckpts/fin)>}"
PAIRS="${PAIRS:-$ROOT/data/vlm/dpo_pairs.jsonl}" # 선호 쌍 JSONL (형식은 src/kava/train/dpo.py 머리말)
[ -f "$PAIRS" ] || { echo "[vlm_dpo.sh] pairs not found: $PAIRS" >&2; exit 1; }
[ -f "$INIT/language_model.safetensors" ] || { echo "[vlm_dpo.sh] full checkpoint not found: $INIT" >&2; exit 1; }

BETA="${BETA:-0.1}"
NLL_WEIGHT="${NLL_WEIGHT:-1.0}"
LR="${LR:-5e-7}"
EPOCHS="${EPOCHS:-2}"
GLOBAL_BATCH="${GLOBAL_BATCH:-32}" # optimizer step 하나에 쓰는 선호 쌍 수(전체 GPU 합)
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MAX_LEN="${MAX_LEN:-8192}"
SAVE_EVERY="${SAVE_EVERY:-200}" # 이 step마다 재개용 상태를 저장한다(--resume으로 이어서 학습)

source "$ROOT/.venv/bin/activate"
export UV_NO_SYNC=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" # 긴 쌍에서 메모리 단편화를 줄인다
export PYTHONPATH="$ROOT/src"

WANDB=()
if [ "${USE_WANDB:-true}" = "true" ]; then
  WANDB=(--wandb-project "${WANDB_PROJECT:-kor_chatbot}" --wandb-run-name "$RUN_NAME")
  [ -n "${WANDB_ENTITY:-}" ] && WANDB+=(--wandb-entity "$WANDB_ENTITY")
fi

echo "[vlm_dpo.sh] NPROC=$NPROC init=$INIT pairs=$PAIRS"
python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m kava.train.dpo \
  --init "$INIT" --pairs "$PAIRS" --run-dir "$RUN_ROOT/$RUN_NAME" \
  --beta "$BETA" --nll-weight "$NLL_WEIGHT" --lr "$LR" --epochs "$EPOCHS" \
  --global-batch "$GLOBAL_BATCH" --warmup-ratio "$WARMUP_RATIO" --max-len "$MAX_LEN" \
  --save-every "$SAVE_EVERY" ${WANDB[@]+"${WANDB[@]}"} "$@"
