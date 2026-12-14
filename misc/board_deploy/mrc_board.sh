#!/usr/bin/env bash
# Build, bundle and push everything the AUP-ZU3 board needs to run deploy/client.py.
# Runs on the x86 build PC. See README.md in this folder.
#
#   ./mrc_board.sh probe                      what the board has (OS, Python, NumPy, memory, disk)
#   ./mrc_board.sh build                      arm64 OpenFHE + _hemm + test_he_packer (Docker buildx + QEMU)
#   ./mrc_board.sh bundle [--export DIR]...   gather repo + native build + exported models into out/mrc_board
#   ./mrc_board.sh selftest                   install and smoke-test the bundle in a clean arm64 container
#   ./mrc_board.sh push [--no-install]        copy the bundle to the board and run its install.sh there
#   ./mrc_board.sh fetch                      copy the board's results/ to out/board-results
#   ./mrc_board.sh all [--export DIR]...      build + bundle + push
#
# Settings: config.env (defaults), config.local.env (yours), or environment variables.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.env
source "$HERE/config.env"
if [[ -f "$HERE/config.local.env" ]]; then
    # shellcheck disable=SC1091
    source "$HERE/config.local.env"
fi
# The repo checkout: REPO_DIR if set, else the git checkout this folder is in.
REPO="${REPO_DIR:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || true)}"
if [[ -z "$REPO" || ! -d "$REPO/src/HEMatMul/bindings" ]]; then
    printf '\033[1;31merror:\033[0m cannot find the repo (looked at "%s").\n' "$REPO" >&2
    printf 'Run this script from misc/board_deploy inside your clone, or set REPO_DIR=/path/to/ece690dF26_mrc_project.\n' >&2
    exit 1
fi
REPO="$(cd "$REPO" && pwd)"
OUT_DIR="${OUT_DIR:-$HERE/out}"
NATIVE_DIR="$OUT_DIR/native-arm64"
BUNDLE_DIR="$OUT_DIR/mrc_board"
read -r -a DOCKER_CMD <<< "$DOCKER"
read -r -a SSH_EXTRA <<< "$BOARD_SSH_OPTS"
BOARD="$BOARD_USER@$BOARD_HOST"

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# One SSH connection for the whole command, so a password is asked for once.
# The socket lives in /tmp under a hash (%C): unix socket paths are limited to ~104 bytes.
ssh_opts() {
    mkdir -p "$OUT_DIR"
    printf '%s\n' -o ControlMaster=auto -o "ControlPath=/tmp/mrc-ssh-%C" -o ControlPersist=120 \
        -o ConnectTimeout=10 "${SSH_EXTRA[@]}"
}
board_ssh() { local o; mapfile -t o < <(ssh_opts); ssh "${o[@]}" "$BOARD" "$@"; }

# ---------------------------------------------------------------------------------
cmd_probe() {
    log "probing $BOARD"
    board_ssh "BOARD_PYTHON='$BOARD_PYTHON' bash -s" <<'EOF'
echo "arch:        $(uname -m)"
echo "os:          $(. /etc/os-release 2>/dev/null; echo "$PRETTY_NAME")"
echo "glibc:       $(ldd --version 2>/dev/null | head -1 | awk '{print $NF}')"
echo "cores:       $(nproc)"
free -m | awk '/^Mem:/ {print "memory:      " $2 " MiB total, " $7 " MiB available"} /^Swap:/ {print "swap:        " $2 " MiB"}'
echo "disk (home): $(df -h "$HOME" | awk 'NR==2 {print $4 " free"}')"
seen=" "
for py in "$BOARD_PYTHON" /usr/local/share/pynq-venv/bin/python3 "$(command -v python3 || true)"; do
    [ -x "$py" ] || continue
    real="$(readlink -f "$py")"; case "$seen" in *" $real "*) continue ;; esac; seen="$seen$real "
    printf 'python:      %s -> ' "$py"
    "$py" -c 'import sys, sysconfig
try:
    import numpy; np = numpy.__version__
except Exception:
    np = "none"
try:
    import venv, ensurepip; v = "yes"
except Exception:
    v = "NO (sudo apt install python3-venv)"
print("%d.%d.%d, ext %s, numpy %s, venv %s" % (sys.version_info[:3] + (sysconfig.get_config_var("EXT_SUFFIX"), np, v)))'
done
echo "rsync:       $(command -v rsync || echo 'not installed (tar is used instead)')"
EOF
    if [[ -f "$NATIVE_DIR/build-info.txt" ]]; then
        log "current build ($NATIVE_DIR/build-info.txt):"
        sed 's/^/    /' "$NATIVE_DIR/build-info.txt"
    fi
    echo "The build's python and glibc must match the board's (set BASE_IMAGE if they don't)."
}

# ---------------------------------------------------------------------------------
ensure_emulation() {
    local want arch
    case "${PLATFORM#linux/}" in
        arm64) want=aarch64 ;;
        amd64) want=x86_64 ;;
        *) want="${PLATFORM#linux/}" ;;
    esac
    arch="$("${DOCKER_CMD[@]}" run --rm --platform "$PLATFORM" "$BASE_IMAGE" uname -m 2>/dev/null || true)"
    if [[ "$arch" != "$want" ]]; then
        log "registering QEMU for ${PLATFORM#linux/} (tonistiigi/binfmt); lasts until the next reboot"
        "${DOCKER_CMD[@]}" run --privileged --rm tonistiigi/binfmt --install "${PLATFORM#linux/}" >/dev/null
        arch="$("${DOCKER_CMD[@]}" run --rm --platform "$PLATFORM" "$BASE_IMAGE" uname -m 2>/dev/null || true)"
        [[ "$arch" == "$want" ]] || die "$PLATFORM containers still do not run. On some hosts binfmt_misc must be mounted first:
    sudo mount -t binfmt_misc binfmt_misc /proc/sys/fs/binfmt_misc
or install it from your distro: sudo apt install qemu-user-static binfmt-support"
    fi
}

cmd_build() {
    "${DOCKER_CMD[@]}" buildx version >/dev/null 2>&1 || die "docker buildx is missing (install docker-buildx-plugin)"
    ensure_emulation
    log "building OpenFHE $OPENFHE_VERSION + _hemm for $PLATFORM on $BASE_IMAGE"
    log "repo: $REPO. The first build compiles OpenFHE under QEMU (about 20 min on 4 cores); later builds reuse the cache"
    local tmp="$OUT_DIR/.native-tmp" ca="$OUT_DIR/.extra-ca" extra=() v
    rm -rf "$tmp" "$ca"; mkdir -p "$OUT_DIR" "$ca"
    if [[ -n "$EXTRA_CA_CERT" ]]; then
        [[ -f "$EXTRA_CA_CERT" ]] || die "EXTRA_CA_CERT=$EXTRA_CA_CERT not found"
        cp "$EXTRA_CA_CERT" "$ca/extra.crt"
    fi
    # Proxy settings of this shell, if any, go to the build (not into the artifacts).
    for v in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
        if [[ -n "${!v:-}" ]]; then extra+=(--build-arg "$v=${!v}"); fi
    done
    if [[ -n "$BUILD_NETWORK" ]]; then extra+=(--network "$BUILD_NETWORK"); fi
    "${DOCKER_CMD[@]}" buildx build \
        --platform "$PLATFORM" \
        --target artifacts \
        --build-context "hemm_src=$REPO/src/HEMatMul" \
        --build-context "extra_ca=$ca" \
        --build-arg "BASE_IMAGE=$BASE_IMAGE" \
        --build-arg "OPENFHE_VERSION=$OPENFHE_VERSION" \
        --build-arg "PYBIND11_SPEC=$PYBIND11_SPEC" \
        --build-arg "NUMPY_SPEC=$NUMPY_SPEC" \
        --build-arg "EXTRA_CXX_FLAGS=$EXTRA_CXX_FLAGS" \
        --build-arg "JOBS=$JOBS" \
        --output "type=local,dest=$tmp" \
        "${extra[@]}" \
        -f "$HERE/Dockerfile" "$HERE"
    rm -rf "$NATIVE_DIR"; mv "$tmp" "$NATIVE_DIR"
    log "native build in $NATIVE_DIR:"
    sed 's/^/    /' "$NATIVE_DIR/build-info.txt"
}

# ---------------------------------------------------------------------------------
cmd_bundle() {
    local exports=() a
    read -r -a exports <<< "$EXPORTS"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --export) [[ $# -ge 2 ]] || die "--export needs a folder"; exports+=("$2"); shift 2 ;;
            *) die "bundle: unknown argument $1" ;;
        esac
    done
    [[ -f "$NATIVE_DIR/build-info.txt" ]] || die "no native build in $NATIVE_DIR; run: $0 build"
    [[ -f "$REPO/deploy/client.py" ]] || die "$REPO has no deploy/client.py. Check out the branch with the NumPy client (PR 9) first."
    [[ ${#exports[@]} -gt 0 ]] || warn "no --export given: the bundle has no models (you can add them with another bundle + push)"

    log "bundling into $BUNDLE_DIR"
    rm -rf "$BUNDLE_DIR"
    mkdir -p "$BUNDLE_DIR/repo" "$BUNDLE_DIR/models"

    # The repo: only what the board client imports, tracked or new (not ignored) files,
    # without build products or any x86 _hemm.
    (cd "$REPO" && git ls-files -z --cached --others --exclude-standard -- \
            deploy src benchmark misc/board_deploy README.MD \
        | grep -zvE '(__pycache__/|\.so$|\.pyc$|^misc/board_deploy/out/|^misc/board_deploy/config\.local\.env$)' \
        | while IFS= read -r -d '' f; do if [[ -e "$f" ]]; then printf '%s\0' "$f"; fi; done \
        | tar --null -T - -cf -) | tar -xf - -C "$BUNDLE_DIR/repo"
    (cd "$REPO" && echo "commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (with uncommitted changes)')" \
        && echo "branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)") > "$BUNDLE_DIR/repo-info.txt"

    # Native build.
    cp -a "$NATIVE_DIR/native" "$BUNDLE_DIR/native"
    cp -a "$NATIVE_DIR/wheels" "$BUNDLE_DIR/wheels"
    cp "$NATIVE_DIR"/hemm/_hemm*.so "$BUNDLE_DIR/repo/src/HEMatMul/"
    cp "$NATIVE_DIR/build-info.txt" "$BUNDLE_DIR/"

    # Exported models: the client folder, images, labels and reference. Not server.pt
    # (that stays with the server) or the torch .pt files.
    for a in "${exports[@]}"; do
        [[ -f "$a/client/manifest.json" ]] || die "$a is not a deploy.export_client folder (no client/manifest.json)"
        local name; name="$(basename "$(cd "$a" && pwd)")"
        mkdir -p "$BUNDLE_DIR/models/$name"
        cp -a "$a/client" "$BUNDLE_DIR/models/$name/"
        for f in images.npy labels.npy reference.npz export.json; do
            if [[ -f "$a/$f" ]]; then cp "$a/$f" "$BUNDLE_DIR/models/$name/"; fi
        done
        if [[ -f "$a/server.pt" ]]; then
            sha256sum "$a/server.pt" | awk '{print $1 "  server.pt"}' > "$BUNDLE_DIR/models/$name/server.pt.sha256"
        fi
        log "  model $name ($(du -sh "$BUNDLE_DIR/models/$name" | cut -f1)); the server must load $a/server.pt"
    done

    # Settings the board scripts read, and entry points at the top of the bundle.
    cat > "$BUNDLE_DIR/board.env" <<EOF
# Written by mrc_board.sh bundle on $(date -u +%Y-%m-%dT%H:%MZ). Edit here or re-bundle.
MRC_SERVER_HOST="\${MRC_SERVER_HOST:-$SERVER_HOST}"
MRC_SERVER_PORT="\${MRC_SERVER_PORT:-$SERVER_PORT}"
MRC_PYTHON="\${MRC_PYTHON:-$BOARD_PYTHON}"
EOF
    for s in install.sh run_client.sh run_benchmark.sh smoke_test.sh; do
        printf '#!/usr/bin/env bash\nexec "$(dirname "$(readlink -f "$0")")/repo/misc/board_deploy/board/%s" "$@"\n' "$s" \
            > "$BUNDLE_DIR/$s"
        chmod +x "$BUNDLE_DIR/$s"
    done
    (cd "$BUNDLE_DIR" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
    log "bundle ready: $BUNDLE_DIR ($(du -sh "$BUNDLE_DIR" | cut -f1))"
}

# ---------------------------------------------------------------------------------
cmd_selftest() {
    [[ -f "$BUNDLE_DIR/install.sh" ]] || die "no bundle; run: $0 bundle"
    ensure_emulation
    log "installing the bundle in a clean $PLATFORM $BASE_IMAGE container (no NumPy, as a worst case)"
    "${DOCKER_CMD[@]}" run --rm --platform "$PLATFORM" -v "$BUNDLE_DIR:/bundle:ro" "$BASE_IMAGE" bash -euc '
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-venv >/dev/null
        cp -a /bundle /root/mrc_board
        MRC_PYTHON=/usr/bin/python3 /root/mrc_board/install.sh --full'
    log "selftest passed"
}

# ---------------------------------------------------------------------------------
cmd_push() {
    local install=1
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --no-install) install=0; shift ;;
            *) die "push: unknown argument $1" ;;
        esac
    done
    [[ -f "$BUNDLE_DIR/install.sh" ]] || die "no bundle; run: $0 bundle"
    local o; mapfile -t o < <(ssh_opts)
    log "pushing $BUNDLE_DIR to $BOARD:$BOARD_DIR"
    board_ssh "mkdir -p '$BOARD_DIR'"
    # venv/ and results/ on the board are kept; everything else mirrors the bundle.
    if command -v rsync >/dev/null && board_ssh "command -v rsync" >/dev/null 2>&1; then
        rsync -a --delete --info=stats1 --exclude /venv/ --exclude /results/ \
            -e "ssh $(printf '%q ' "${o[@]}")" "$BUNDLE_DIR/" "$BOARD:$BOARD_DIR/"
    else
        warn "rsync missing on one side: sending the whole bundle with tar"
        board_ssh "cd '$BOARD_DIR' && find . -mindepth 1 -maxdepth 1 ! -name venv ! -name results -exec rm -rf {} +"
        tar -C "$BUNDLE_DIR" -czf - . | board_ssh "tar -C '$BOARD_DIR' -xzf -"
    fi
    if [[ $install -eq 1 ]]; then
        log "running install.sh on the board"
        board_ssh "'$BOARD_DIR/install.sh'"
    fi
    log "done. On the board:  $BOARD_DIR/run_client.sh <model>   (models: $(ls "$BUNDLE_DIR/models" | tr '\n' ' '))"
}

# ---------------------------------------------------------------------------------
cmd_fetch() {
    local o dest="$OUT_DIR/board-results"; mapfile -t o < <(ssh_opts)
    mkdir -p "$dest"
    log "copying $BOARD:$BOARD_DIR/results/ to $dest"
    if command -v rsync >/dev/null && board_ssh "command -v rsync" >/dev/null 2>&1; then
        rsync -a --info=stats1 -e "ssh $(printf '%q ' "${o[@]}")" "$BOARD:$BOARD_DIR/results/" "$dest/"
    else
        board_ssh "tar -C '$BOARD_DIR/results' -czf - ." | tar -C "$dest" -xzf -
    fi
    ls "$dest"
}

# ---------------------------------------------------------------------------------
usage() { sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

cmd="${1:-}"; [[ $# -gt 0 ]] && shift
case "$cmd" in
    probe)    cmd_probe "$@" ;;
    build)    cmd_build "$@" ;;
    bundle)   cmd_bundle "$@" ;;
    selftest) cmd_selftest "$@" ;;
    push)     cmd_push "$@" ;;
    fetch)    cmd_fetch "$@" ;;
    all)      cmd_build; cmd_bundle "$@"; cmd_push ;;
    -h|--help|help|"") usage ;;
    *) usage; die "unknown command: $cmd" ;;
esac
