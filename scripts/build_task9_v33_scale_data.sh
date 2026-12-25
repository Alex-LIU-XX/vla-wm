#!/usr/bin/env bash
# Build the scale-up task9 dataset: 1,000 branch points + 100 random eps.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-/mnt/data/wm_robust_vla_data/jepa_ac/task9_v33_scale}"
DATA="${DATA:-/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz}"
OLD="${OLD:-/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31}"
LIBERO_PY="${LIBERO_PY:-/root/workspace/LIBERO-plus/.venv/bin/python}"
PY="${PY:-/root/workspace/GalaxeaVLA/.venv/bin/python}"
YUHENG_ASSETS_DIR="${YUHENG_ASSETS_DIR:-/tmp/yuheng_assets_4b}"

echo "ROOT=$ROOT"
echo "OUT=$OUT"
echo "DATA=$DATA"

# 1) Raw random trajectories + counterfactual branches (LIBERO-plus venv).
mkdir -p "$OUT/raw"
LIBERO_CONFIG_PATH="$ROOT/configs/libero_plus_config" MUJOCO_GL=egl \
  "$LIBERO_PY" "$ROOT/tools/collect_task9_v31_data.py" \
  --random-eps 100 --random-steps 80 \
  --branch-eps 50 --branch-points 20 \
  --seed 0 --out "$OUT/raw"

# 2) Demo raw actions for the v3.2 raw-action trainer.
cp "$OLD/demo_raw_action_sim.npy" "$OUT/"
cp "$OLD/meta_raw_action.json" "$OUT/"

# 3) state7/action arrays + frozen V-JEPA features (Galaxea venv).
# shellcheck disable=SC1091
source /root/workspace/GalaxeaVLA/.env
"$PY" "$ROOT/tools/prepare_task9_v31_data.py" \
  --raw "$OUT/raw" --out "$OUT" --demo "$DATA"

# 4) Yuheng-4B dense progress for branch/random frames.
YUHENG_ASSETS_DIR="$YUHENG_ASSETS_DIR" \
  "$PY" "$ROOT/tools/label_task9_v31_progress.py" \
  --data-dir "$OUT" --demo-dir "$DATA" --batch 16

echo "done: $OUT"
