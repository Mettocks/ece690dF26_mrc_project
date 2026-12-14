#!/usr/bin/env bash
# Runs on the board: <root>/run_benchmark.sh [models...] [--images N] [--batch-cts N] [-- deploy.client options]
# Every model (default: all in <root>/models) against the HE server in board.env;
# the server is misc/board_deploy/he_server.py on the GPU machine. See board_bench.py.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/board.env"
[[ -x "$ROOT/venv/bin/python" ]] || { echo "run $ROOT/install.sh first" >&2; exit 1; }
export MRC_ROOT="$ROOT" MRC_SERVER_HOST MRC_SERVER_PORT
cd "$ROOT/repo"
exec "$ROOT/venv/bin/python" misc/board_deploy/board/board_bench.py "$@"
