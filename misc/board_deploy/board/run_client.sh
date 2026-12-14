#!/usr/bin/env bash
# Runs on the board: one encrypted inference with deploy/client.py against the HE server.
#
#   <root>/run_client.sh <model> [deploy.client options...]
#   <root>/run_client.sh --list
#
# <model> is a folder under <root>/models (one per export). The server, on the
# GPU machine, must be running with that export's server.pt, and the tunnel on
# the build PC must be up (address in <root>/board.env). Writes the client's
# JSON report and /usr/bin/time -v output to <root>/results/. Extra options go
# to deploy.client, e.g. --batch-cts 64 or --features-only.
# MRC_MEMORY_MAX=1G runs it under a systemd memory cap, as on a 1 GiB budget.

set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../.." && pwd)"
REPO="$ROOT/repo"
# shellcheck disable=SC1091
source "$ROOT/board.env"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0
fi
if [[ "$1" == "--list" ]]; then
    ls "$ROOT/models"; exit 0
fi
name="$1"; shift
model="$ROOT/models/$name"
[[ -f "$model/client/manifest.json" ]] || { echo "no model '$name' in $ROOT/models (have: $(ls "$ROOT/models" | tr '\n' ' '))" >&2; exit 1; }
[[ -x "$ROOT/venv/bin/python" ]] || { echo "run $ROOT/install.sh first" >&2; exit 1; }

mkdir -p "$ROOT/results"
stamp="$name-$(date +%Y%m%d-%H%M%S)"
args=(-m deploy.client --model "$model/client" --images "$model/images.npy"
      --host "$MRC_SERVER_HOST" --port "$MRC_SERVER_PORT" --report "$ROOT/results/$stamp.json")
[[ -f "$model/reference.npz" ]] && args+=(--reference "$model/reference.npz")

cmd=("$ROOT/venv/bin/python" "${args[@]}" "$@")
[[ -x /usr/bin/time ]] && cmd=(/usr/bin/time -v -o "$ROOT/results/$stamp.time.txt" "${cmd[@]}")
if [[ -n "${MRC_MEMORY_MAX:-}" ]]; then
    cmd=(systemd-run --user --scope -q -p "MemoryMax=$MRC_MEMORY_MAX" "${cmd[@]}")
fi

echo "==> $name -> $MRC_SERVER_HOST:$MRC_SERVER_PORT (results/$stamp.*)"
cd "$REPO"
status=0
"${cmd[@]}" || status=$?
if [[ -f "$ROOT/results/$stamp.time.txt" ]]; then
    grep -E 'Maximum resident|Elapsed \(wall' "$ROOT/results/$stamp.time.txt" | sed 's/^\s*/    /'
fi
exit $status
