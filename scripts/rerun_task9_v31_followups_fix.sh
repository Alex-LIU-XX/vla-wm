#!/usr/bin/env bash
set -eo pipefail
cd /root/workspace/wm_robust_vla
source /root/workspace/GalaxeaVLA/.env
W=/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v31
PY=/root/workspace/GalaxeaVLA/.venv/bin/python
# C2: dev weighted
"$PY" run/train_task9_vjepa_value_v31.py \
  --resume "$W/task9_vjepa_value_v31_cf_seed0_best_branch.pt" \
  --steps 1200 --batch 4 --eval-every 200 --val-per-l 8 \
  --use-random --random-prob 0.1 --use-branch --branch-prob 0.5 --branch-batch 2 \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 2.0 --rank-dev-margin 0.02 \
  --lr-base 5e-6 --lr-new 5e-5 \
  --name task9_vjepa_value_v31_cf_dev_seed0 \
  --out-dir "$W" > logs/train_task9_value_v31_cf_dev_seed0_fix.log 2>&1
# C3: scalar adapter
"$PY" run/train_task9_vjepa_value_v31.py \
  --resume "$W/task9_vjepa_value_v31_cf_dev_seed0_last.pt" \
  --steps 1200 --batch 4 --eval-every 200 --val-per-l 8 \
  --use-random --random-prob 0.1 --use-branch --branch-prob 0.6 --branch-batch 2 \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 2.0 --rank-dev-margin 0.02 \
  --token-adapter --lr-base 5e-6 --lr-new 5e-5 \
  --name task9_vjepa_value_v31_cf_adapter_seed0 \
  --out-dir "$W" > logs/train_task9_value_v31_cf_adapter_seed0_fix.log 2>&1
# C4: channel adapter frozen
"$PY" run/train_task9_vjepa_value_v31.py \
  --resume "$W/task9_vjepa_value_v31_cf_adapter_seed0_last.pt" \
  --steps 800 --batch 4 --eval-every 200 --val-per-l 8 \
  --use-random --random-prob 0.1 --use-branch --branch-prob 0.9 --branch-batch 2 \
  --latent-mean-weight 1.0 --latent-dev-weight 2.5 \
  --rank-dev-weight 3.0 --rank-dev-margin 0.02 \
  --token-adapter --channel-adapter --freeze-except-channel-adapter \
  --lr-base 5e-6 --lr-new 1e-4 \
  --name task9_vjepa_value_v31_cf_channel_seed0 \
  --out-dir "$W" > logs/train_task9_value_v31_cf_channel_seed0_fix.log 2>&1
# C6: centered adapter dev-only
"$PY" run/train_task9_vjepa_value_v31.py \
  --resume "$W/task9_vjepa_value_v31_cf_channel_seed0_last.pt" \
  --steps 600 --batch 4 --eval-every 200 --val-per-l 8 \
  --use-random --random-prob 0.0 --use-branch --branch-prob 1.0 --branch-batch 2 \
  --latent-mean-weight 0.0 --latent-weight 1.0 --rank-weight 0.0 \
  --rank-dev-weight 5.0 --rank-dev-margin 0.02 \
  --token-adapter --channel-adapter --centered-adapter --freeze-except-centered-adapter \
  --lr-base 5e-6 --lr-new 5e-4 \
  --name task9_vjepa_value_v31_cf_centered_dev_seed0 \
  --out-dir "$W" > logs/train_task9_value_v31_cf_centered_dev_seed0_fix.log 2>&1
echo done
