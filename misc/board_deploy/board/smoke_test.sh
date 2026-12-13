#!/usr/bin/env bash
# Runs on the board: <root>/smoke_test.sh [smoke_test.py options...]
# Checks _hemm and OpenFHE locally (keygen, save/load, encrypt, multiply, decrypt).
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../.." && pwd)"
cd "$ROOT/repo"
exec "$ROOT/venv/bin/python" misc/board_deploy/board/smoke_test.py "$@"
