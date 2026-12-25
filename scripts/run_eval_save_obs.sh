#!/usr/bin/env bash
set -uo pipefail
ART=/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__libero_eval_ar_vs_fm_20k__20261222
ROOT=/root/workspace/wm_robust_vla
OUTROOT=$ROOT/results/eval_plus_goal37
CKPT="$1"
OUT="$2"
PORT="$3"
LABEL="$4"
SEL="${5:-$ROOT/configs/eval_sets/selection.json}"
rm -rf "$OUT"; mkdir -p "$OUT/logs"
cp "$OUTROOT/libero_plus_tasks.json" "$OUT/task_manifest.json"
cp "$SEL" "$OUT/selection.json"
source "$ART/config/eval_env.sh"
export LIBERO_CONFIG_PATH="$ROOT/configs/libero_plus_config"
cd /root/workspace/GalaxeaVLA_dlc
python scripts/serve_policy_batched.py --ckpt_path "$CKPT" --host 127.0.0.1 --port "$PORT" --max_batch_size 10 --max_wait_ms 1000 --action_steps 10 eval_embodiment=libero > "$OUT/server.log" 2>&1 &
SPID=$!
cleanup() { kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 1 300); do
  if ss -tlnpH "sport = :$PORT" 2>/dev/null | grep -q "$PORT"; then break; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "[$LABEL] server died"; tail -80 "$OUT/server.log"; exit 1; fi
  sleep 2
done
if ! ss -tlnpH "sport = :$PORT" 2>/dev/null | grep -q "$PORT"; then echo "[$LABEL] server not ready"; tail -80 "$OUT/server.log"; exit 1; fi
source "$ART/config/eval_plus_env.sh"
export LIBERO_CONFIG_PATH="$ROOT/configs/libero_plus_config"
SAVE_FINAL_OBS_DIR="$OUT/final_obs" /root/workspace/LIBERO-plus/.venv/bin/python $ROOT/run/eval_save_final_obs.py \
  --server_uri "ws://127.0.0.1:$PORT" --manifest "$OUTROOT/libero_plus_tasks.json"  \
  --suite libero_goal --selection "$OUT/selection.json" --output_dir "$OUT" \
  --num_parallel 10 --num_steps_wait 10 > "$OUT/logs/libero_goal.log" 2>&1
rc=$?
cleanup; trap - EXIT
echo "[$LABEL] rc=$rc"
exit $rc
