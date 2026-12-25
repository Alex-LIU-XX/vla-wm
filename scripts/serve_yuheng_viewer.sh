#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8765}"
HOST="${2:-127.0.0.1}"
exec python3 "$ROOT/tools/serve_range.py" \
  --dir "$ROOT/results/yuheng_reward_viewer" \
  --port "$PORT" \
  --host "$HOST"
