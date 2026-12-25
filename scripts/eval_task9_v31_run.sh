#!/usr/bin/env bash
set -eo pipefail
CKPT="$1"
TAG="$2"
ROOT=/root/workspace/wm_robust_vla
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
OUT="$ROOT/results/task9_value_v31"
mkdir -p "$OUT"
source /root/workspace/GalaxeaVLA/.env
cd "$ROOT"
echo "[eval] $TAG $CKPT $(date)"
"$PY" tools/evaluate_task9_vjepa_value_v31.py --checkpoint "$CKPT" --out "$OUT/eval_${TAG}_all.json" --all
"$PY" tools/eval_task9_action_control_v31.py --checkpoint "$CKPT" --out "$OUT/action_control_${TAG}.json" --per-l 32
"$PY" tools/probe_task9_v31_state.py --checkpoint "$CKPT" --out "$OUT/state_probe_${TAG}.json"
"$PY" tools/diagnose_task9_v31_latent_action.py --checkpoint "$CKPT" --out "$OUT/diagnostic_${TAG}.json"
"$PY" tools/evaluate_task9_v31_branch.py --checkpoint "$CKPT" --out "$OUT/branch_${TAG}.json"
"$PY" tools/evaluate_task9_v31_random.py --checkpoint "$CKPT" --out "$OUT/random_${TAG}.json"
echo "[eval] done $TAG $(date)"
