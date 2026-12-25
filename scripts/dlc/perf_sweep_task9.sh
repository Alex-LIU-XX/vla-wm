#!/usr/bin/env bash
# Container-side batch sweep for task9 v3.3 (one DLC node, 8 GPUs).
# Environment knobs:
#   BATCHES="4 8 16 32"  SOURCE=demo  K=6  STEPS=20  BRANCH_BATCH=2
#   OUTROOT=/mnt/data/users/alex/wm_robust_vla_weights/task9_v33_perf_sweep
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BATCHES="${BATCHES:-4 8 16 32}"
SOURCE="${PERF_SOURCE:-demo}"
K="${PERF_K:-6}"
STEPS="${PERF_STEPS:-20}"
BRANCH_BATCH="${BRANCH_BATCH:-2}"
SWEEP_KIND="${SWEEP_KIND:-demo}"   # demo varies --batch; branch varies --branch-batch
OUTROOT="${OUTROOT:-/mnt/data/users/alex/wm_robust_vla_weights/task9_v33_perf_sweep}"
mkdir -p "$OUTROOT"

for bs in $BATCHES; do
  if [ "$SWEEP_KIND" = "branch" ]; then
    out="${OUTROOT}/${SOURCE}_K${K}_branch${bs}"
    train_batch_args=(--batch 4 --branch-batch "$bs")
    tag="branch${bs}"
  else
    out="${OUTROOT}/${SOURCE}_K${K}_bs${bs}"
    train_batch_args=(--batch "$bs" --branch-batch "$BRANCH_BATCH")
    tag="bs${bs}"
  fi
  mkdir -p "$out"
  echo "================ sweep kind=${SWEEP_KIND} source=${SOURCE} K=${K} step_batch=${bs} ================"
  GPU_METRICS=1 bash "$REPO/scripts/dlc/run_task9_v33_scale.sh" \
    --steps "$STEPS" "${train_batch_args[@]}" \
    --perf-source "$SOURCE" --perf-k "$K" \
    --skip-init-eval --eval-every 0 --save-every 0 \
    --name "sweep_${SOURCE}_K${K}_${tag}" --out-dir "$out"
done
echo "================ sweep done ================"
