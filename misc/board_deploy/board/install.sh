#!/usr/bin/env bash
# Runs on the board, in the bundle that mrc_board.sh pushed (<root>/install.sh calls this).
#
#   <root>/install.sh [--full] [--no-test]
#
# Makes <root>/venv (--system-site-packages, from $MRC_PYTHON), installs NumPy
# from the bundled wheel if the venv cannot import it, checks the _hemm build
# matches this Python, and runs the smoke test. --full also runs the C++
# test_he_packer. Safe to run again after every push.

set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../../.." && pwd)"
REPO="$ROOT/repo"
# shellcheck disable=SC1091
source "$ROOT/board.env"

full=0; test=1
for a in "$@"; do
    case "$a" in
        --full) full=1 ;;
        --no-test) test=0 ;;
        *) echo "unknown argument: $a" >&2; exit 2 ;;
    esac
done

log() { printf '==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

built_for="$(grep '^arch=' "$ROOT/build-info.txt" | cut -d= -f2)"
[[ "$(uname -m)" == "$built_for" ]] || die "this bundle was built for $built_for, this machine is $(uname -m)"
[[ -x "$MRC_PYTHON" ]] || die "MRC_PYTHON=$MRC_PYTHON not found; set it in $ROOT/board.env"
log "bundle $(grep -h '^commit=' "$ROOT/repo-info.txt" 2>/dev/null || true); $(grep -h '^openfhe=' "$ROOT/build-info.txt")"

# The module is built for one CPython ABI; say so plainly instead of an ImportError later.
want="$(grep '^python_ext_suffix=' "$ROOT/build-info.txt" | cut -d= -f2)"
have="$("$MRC_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
[[ "$want" == "$have" ]] || die "_hemm was built for $want but $MRC_PYTHON is $have.
Rebuild on the build PC with a BASE_IMAGE whose python3 matches (./mrc_board.sh probe shows both)."

if [[ ! -x "$ROOT/venv/bin/python" ]]; then
    log "creating $ROOT/venv from $MRC_PYTHON (--system-site-packages)"
    "$MRC_PYTHON" -m venv --system-site-packages "$ROOT/venv" \
        || die "could not create the venv. On Ubuntu: sudo apt install python3-venv"
fi
PY="$ROOT/venv/bin/python"

if "$PY" -c 'import numpy' 2>/dev/null; then
    log "NumPy $("$PY" -c 'import numpy; print(numpy.__version__)') already available"
else
    log "installing NumPy from the bundled wheel (offline)"
    "$PY" -m pip install --no-index --find-links "$ROOT/wheels" numpy
fi

# Run the client from anywhere with: source <root>/activate.sh
cat > "$ROOT/activate.sh" <<EOF
# source this: venv + repo on PYTHONPATH + server address
source "$ROOT/venv/bin/activate"
source "$ROOT/board.env"
export PYTHONPATH="$REPO\${PYTHONPATH:+:\$PYTHONPATH}"
export MRC_ROOT="$ROOT"
EOF

if [[ $full -eq 1 ]]; then
    log "C++ self-test (test_he_packer)"
    "$ROOT/native/bin/test_he_packer"
fi
if [[ $test -eq 1 ]]; then
    log "Python smoke test"
    (cd "$REPO" && "$PY" misc/board_deploy/board/smoke_test.py)
fi
mkdir -p "$ROOT/results"
log "installed. Next: $ROOT/run_client.sh <model>   (models: $(ls "$ROOT/models" 2>/dev/null | tr '\n' ' '))"
