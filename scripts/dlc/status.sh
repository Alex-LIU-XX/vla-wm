#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOB="${1:?usage: status.sh <job-id> [--logs N]}"
shift || true
exec uv run --no-project --quiet --with alibabacloud_pai_dlc20201203 \
  python "$ROOT/scripts/dlc/dlc_status.py" "$JOB" "$@"
