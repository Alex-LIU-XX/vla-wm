#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8767}"
HOST="${2:-127.0.0.1}"
echo "Dashboard: http://${HOST}:${PORT}/"
exec python3 "$ROOT/tools/serve_range.py" --dir "$ROOT/results/task9_value_v31_dashboard" --port "$PORT" --host "$HOST"
