#!/usr/bin/env bash
# Container-side entrypoint for task9 v3.3 scale-up DDP training on PAI-DLC.
# Defaults are DLC-container paths; all trainer flags can be overridden by
# appending them to this script, e.g.:
#   bash run_task9_v33_scale.sh --steps 20 --batch 8 --perf-source demo --perf-k 3
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ALEX_ROOT="${ALEX_ROOT:-/mnt/data/users/alex}"
DATA="${DATA:-${ALEX_ROOT}/wm_robust_vla_data/jepa_ac/task9_20hz}"
DATA31="${DATA31:-${ALEX_ROOT}/wm_robust_vla_data/jepa_ac/task9_v33_scale}"
WEIGHTS="${WEIGHTS:-${ALEX_ROOT}/wm_robust_vla_weights}"
OUT="${OUT:-${WEIGHTS}/task9_vjepa_value_v33_scale}"
RESUME="${RESUME:-${WEIGHTS}/task9_vjepa_value_v32_raw_scratch/task9_vjepa_value_v32_raw_scratch_seed0_best.pt}"
OFFICIAL="${OFFICIAL:-${WEIGHTS}/vjepa2_ac/vjepa2-ac-vitg.pt}"
PY="${DLC_PYTHON:-/mnt/data/code/repo_0132362_d0896d5e/.venv/bin/python}"
GPUS="${GPUS:-8}"
NAME="${NAME:-task9_vjepa_value_v33_scale_seed0}"
STEPS="${STEPS:-30000}"
BATCH="${BATCH:-48}"
BRANCH_BATCH="${BRANCH_BATCH:-12}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
SAVE_EVERY="${SAVE_EVERY:-2500}"
VAL_PER_L="${VAL_PER_L:-32}"
WARMUP="${WARMUP:-500}"
LR_BASE="${LR_BASE:-5e-6}"
LR_NEW="${LR_NEW:-5e-5}"
SEED="${SEED:-0}"
GPU_METRICS="${GPU_METRICS:-1}"
GC_FREEZE="${GC_FREEZE:-1}"

# If the caller overrides --out-dir (sweeps / smokes), keep logs and GPU
# metrics beside the checkpoints they describe.
_args=("$@")
for ((i=0; i<${#_args[@]}; i++)); do
  if [ "${_args[i]}" = "--out-dir" ] && [ $((i + 1)) -lt ${#_args[@]} ]; then OUT="${_args[i+1]}"; fi
done

[ -x "$PY" ] || { echo "ERROR: DLC_PYTHON not executable: $PY" >&2; exit 1; }
mkdir -p "$OUT"
LOG="${LOG:-${OUT}/dlc_train.log}"

# Utilization / memory record for the train-perf-tuning notebook.
if [ "$GPU_METRICS" = "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  (
    echo "timestamp,index,util_gpu_pct,mem_used_mb,power_w"
    while :; do
      nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
        --format=csv,noheader,nounits 2>/dev/null || true
      sleep 5
    done
  ) > "${OUT}/gpu_metrics.csv" 2>&1 &
  _metrics_pid=$!
  trap 'kill "${_metrics_pid}" 2>/dev/null || true' EXIT
fi

exec > >(tee -a "$LOG") 2>&1
echo "== run_task9_v33_scale $(date '+%F %T %Z') =="
echo "REPO=$REPO"
echo "PY=$PY"
echo "GPUS=$GPUS BATCH=$BATCH BRANCH_BATCH=$BRANCH_BATCH STEPS=$STEPS"
echo "TRAIN_ARGS=$*"
echo "DATA=$DATA"
echo "DATA31=$DATA31"
echo "OUT=$OUT"
echo "RESUME=$RESUME"

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

_gc_args=()
if [ "$GC_FREEZE" = "1" ]; then _gc_args+=(--gc-freeze); fi

"$PY" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="$GPUS" \
  "$REPO/run/train_task9_vjepa_value_v31.py" \
  --raw-action --init-v3 "" --official-ckpt "$OFFICIAL" \
  --data-dir "$DATA" --data31-dir "$DATA31" --resume "$RESUME" \
  --steps "$STEPS" --batch "$BATCH" --eval-every "$EVAL_EVERY" \
  --save-every "$SAVE_EVERY" --val-per-l "$VAL_PER_L" \
  --warmup "$WARMUP" --lr-base "$LR_BASE" --lr-new "$LR_NEW" \
  --use-random --random-prob 0.15 --use-branch --branch-prob 0.35 \
  --branch-batch "$BRANCH_BATCH" \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 2.0 --rank-dev-margin 0.02 \
  --seed "$SEED" --name "$NAME" --out-dir "$OUT" \
  "${_gc_args[@]}" "$@"
