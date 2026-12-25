#!/usr/bin/env bash
# Sync the vla-wm code tree to the CPFS root visible from PAI-DLC.
# Dev machine example:  /mnt/all/users/alex/vla-wm-code
# DLC container sees:   /mnt/data/users/alex/vla-wm-code
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CPFS_USER="${CPFS_USER:-alex}"
if [ -n "${CPFS_ROOT:-}" ]; then
  ROOT_MNT="$CPFS_ROOT"
elif [ -d "/mnt/all/users/${CPFS_USER}" ]; then
  ROOT_MNT="/mnt/all"
elif [ -d "/mnt/data/users/${CPFS_USER}" ]; then
  ROOT_MNT="/mnt/data"
else
  echo "ERROR: cannot find a CPFS root with users/${CPFS_USER}" >&2
  exit 1
fi
DEST="${DLC_CODE_DIR:-${ROOT_MNT}/users/${CPFS_USER}/vla-wm-code}"

mkdir -p "$DEST"
if command -v rsync >/dev/null 2>&1; then
  rsync -a --delete \
    --exclude '.git' \
    --exclude 'results' \
    --exclude 'logs' \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude '.venv' \
    --exclude '*.pt' \
    --exclude '*.npy' \
    "$ROOT"/ "$DEST"/
else
  # CPFS dev machines may not have rsync; tar preserves the same excludes.
  # This path does not delete stale files, so keep one job per code snapshot.
  tar -C "$ROOT" \
    --exclude='./.git' --exclude='./results' --exclude='./logs' \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='./.venv' \
    --exclude='*.pt' --exclude='*.npy' \
    -cf - . | tar -C "$DEST" -xf -
fi
{
  echo "synced_at=$(date '+%F %T %Z')"
  echo "source=$ROOT"
  echo "git_head=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null || true)" ]; then
    echo "dirty=1"
  else
    echo "dirty=0"
  fi
} > "$DEST/CODE_VERSION.txt"
echo "synced $ROOT -> $DEST"
echo "container path: /mnt/data/users/${CPFS_USER}/vla-wm-code"
