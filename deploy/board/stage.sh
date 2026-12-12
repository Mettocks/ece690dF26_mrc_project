#!/usr/bin/env bash
# Collect what the board needs to run deploy/client.py into one folder.
#
#   deploy/board/stage.sh <dest> <_hemm .so for aarch64> [<export dir> ...]
#
# Copies only the torch-free Python files (src/protocol, src/network, the HE
# client and package code, deploy/, benchmark/memory.py), the given _hemm
# module, and the client/ folder plus images.npy and reference.npz of each
# export. Then: rsync -a <dest>/ xilinx@<board>:~/mrc/
set -euo pipefail
if [ $# -lt 2 ]; then
    sed -n '2,10p' "$0"; exit 2
fi
dest=$1; hemm=$2; shift 2
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$dest"
cd "$repo"
files=(
    src/__init__.py
    src/HEMatMul/__init__.py src/HEMatMul/he_common.py src/HEMatMul/client/hemm_client.py
    src/HEMatMul/packing/__init__.py src/HEMatMul/packing/packing.py
    src/protocol/__init__.py src/protocol/messages.py src/protocol/plan.py src/protocol/session.py
    src/network/__init__.py src/network/client.py src/network/config.py
    src/network/connection.py src/network/server.py
    deploy/__init__.py deploy/client.py deploy/numpy_ops.py deploy/model_format.py
    benchmark/__init__.py benchmark/memory.py
)
for f in "${files[@]}"; do
    mkdir -p "$dest/$(dirname "$f")"
    cp "$f" "$dest/$f"
done
cp "$hemm" "$dest/src/HEMatMul/"
for export in "$@"; do
    name=$(basename "$export")
    mkdir -p "$dest/models/$name"
    cp -r "$export/client" "$dest/models/$name/"
    cp "$export/images.npy" "$export/reference.npz" "$dest/models/$name/"
done
echo "staged in $dest ($(du -sh "$dest" | cut -f1))"
