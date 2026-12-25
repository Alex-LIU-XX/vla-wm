#!/usr/bin/env bash
# Scale-up task9 training: 1,000 branch points + 100 random eps + task9 demos.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/root/workspace/GalaxeaVLA/.venv/bin/python}"
DATA="${DATA:-/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz}"
DATA31="${DATA31:-/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale}"
RUN="${RUN:-task9_vjepa_value_v33_scale_seed0}"
OUT="${OUT:-/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale}"
RESUME="${RESUME:-/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v32_raw_scratch/task9_vjepa_value_v32_raw_scratch_seed0_best.pt}"

# shellcheck disable=SC1091
source /root/workspace/GalaxeaVLA/.env
mkdir -p "$OUT"

cd "$ROOT"
echo "ROOT=$ROOT"
echo "PY=$PY"
echo "DATA=$DATA"
echo "DATA31=$DATA31"
echo "RESUME=$RESUME"
echo "RUN=$RUN OUT=$OUT"

exec "$PY" run/train_task9_vjepa_value_v31.py \
  --raw-action --init-v3 "" \
  --data-dir "$DATA" --data31-dir "$DATA31" \
  --resume "$RESUME" \
  --steps 30000 --batch 16 --eval-every 500 --save-every 2500 --val-per-l 32 \
  --warmup 500 --lr-base 5e-6 --lr-new 5e-5 \
  --use-random --random-prob 0.15 --use-branch --branch-prob 0.35 --branch-batch 4 \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 2.0 --rank-dev-margin 0.02 \
  --seed 0 --name "$RUN" --out-dir "$OUT"
