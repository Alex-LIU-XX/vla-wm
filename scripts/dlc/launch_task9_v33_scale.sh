#!/usr/bin/env bash
# Submit one 8-GPU PAI-DLC job for task9 v3.3 DDP training.
#
# Usage (dev machine, from vla-wm):
#   bash scripts/dlc/launch_task9_v33_scale.sh --run-id wm_v33_smoke -- \
#        --steps 20 --batch 4 --perf-source demo --perf-k 3 --skip-init-eval
# Any flags after `--` are appended to run_task9_v33_scale.sh and therefore to
# the trainer (later duplicate flags win).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STARVLA="${STARVLA:-/root/workspace/starvla}"
LAUNCHER="${DLC_LAUNCHER:-$STARVLA/scripts/dlc/launch_train.sh}"
CPFS_USER="${CPFS_USER:-alex}"
GPUS="${GPUS:-8}"
RUN_ID=""
NAME=""
PRIORITY="${PRIORITY:-1}"
RESOURCE_ID="${RESOURCE_ID:-}"
SYNC=1
DRY_RUN=0
TRAIN_ARGS=()
REMOTE_ENVS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) RUN_ID="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --resource-id) RESOURCE_ID="$2"; shift 2 ;;
    --no-sync) SYNC=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --env) REMOTE_ENVS+=("$2"); shift 2 ;;
    --) shift; TRAIN_ARGS+=("$@"); break ;;
    *) TRAIN_ARGS+=("$1"); shift ;;
  esac
done

[ -n "$RUN_ID" ] || RUN_ID="wm_v33_scale_$(date +%m%d_%H%M)"
[ -n "$NAME" ] || NAME="$(printf '%s' "$RUN_ID" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9._-' '-' | cut -c1-40)-$(date +%m%d_%H%M%S)"
CONTAINER_REPO="/mnt/data/users/${CPFS_USER}/vla-wm-code"
CMD="bash ${CONTAINER_REPO}/scripts/dlc/run_task9_v33_scale.sh"
if [ "${#TRAIN_ARGS[@]}" -gt 0 ]; then
  CMD="$CMD $(python3 -c 'import shlex,sys; print(" ".join(shlex.quote(a) for a in sys.argv[1:]))' "${TRAIN_ARGS[@]}")"
fi
if [ "${#REMOTE_ENVS[@]}" -gt 0 ]; then
  CMD="$(python3 -c 'import shlex,sys; print(" ".join(shlex.quote(a) for a in sys.argv[1:]))' "${REMOTE_ENVS[@]}") $CMD"
fi

echo "ROOT=$ROOT"
echo "RUN_ID=$RUN_ID"
echo "NAME=$NAME"
echo "CMD=$CMD"

if [ "$SYNC" = 1 ]; then
  bash "$ROOT/scripts/dlc/sync_code.sh"
fi

ARGS=(--run-id "$RUN_ID" --command "$CMD" --replicas 1 --gpus "$GPUS" --name "$NAME" --priority "$PRIORITY" --mount-shared)
[ -n "$RESOURCE_ID" ] && ARGS+=(--resource-id "$RESOURCE_ID")
[ "$DRY_RUN" = 1 ] && ARGS+=(--dry-run)
exec bash "$LAUNCHER" "${ARGS[@]}"
