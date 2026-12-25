#!/usr/bin/env bash
# Offline G0.5 action ranking for the scale-up checkpoints saved every 2.5k steps.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/root/workspace/GalaxeaVLA/.venv/bin/python}"
OUT="${OUT:-/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v33_scale}"
NAME="${NAME:-task9_vjepa_value_v33_scale_seed0}"
RESULTS="${RESULTS:-$ROOT/results/g05_task9_action_scoring}"
STEPS="${STEPS:-$(seq 2500 2500 30000)}"

# shellcheck disable=SC1091
source /root/workspace/GalaxeaVLA/.env
cd "$ROOT"
mkdir -p "$RESULTS"

for step in $STEPS; do
  ckpt="$OUT/${NAME}_step${step}.pt"
  if [ ! -f "$ckpt" ]; then
    echo "skip missing $ckpt"
    continue
  fi
  echo "score step $step"
  "$PY" "$ROOT/tools/score_g05_raw_actions_ckpt.py" \
    --checkpoint "$ckpt" \
    --name "scale_step${step}" \
    --out "$RESULTS/scale_step${step}_scoring.json"
done
