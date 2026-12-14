"""Torch-free checks that the native build works on this machine (board or build PC).

Run from the repo root (board: <root>/repo), with the venv active:

    python misc/board_deploy/board/smoke_test.py                 # all local checks

Local checks: _hemm imports and finds OpenFHE; a key pair is made at the
benchmark's parameters (N = 16384, 128-bit); the context and public key go
through save/load (what the server does with the client's keys); and a small
X W is encrypted, multiplied by a "server" built from the loaded files,
decrypted and compared with NumPy. It does not touch the HE server: a bare
connection counts as a client to benchmark/bench_server.py, which then exits.

Cross-machine check (board encrypts, a different build multiplies, board
decrypts). This catches an OpenFHE version or build mismatch between the board
and the GPU server before a long run does:

    board$ python .../smoke_test.py encrypt  /tmp/xchk     # writes keys + X package
    (copy /tmp/xchk to the server, with the repo and its _hemm there)
    gpu$   python .../smoke_test.py multiply /tmp/xchk
    (copy it back)
    board$ python .../smoke_test.py decrypt  /tmp/xchk

Exit status 0 means every check passed.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

M, N_COLS, K = 37, 9, 5  # small im2col-shaped product: X is m x n, W is n x k
SEED = 690


def matrices(t: int):
    rng = np.random.default_rng(SEED)
    X = rng.integers(-60, 61, size=(M, N_COLS), dtype=np.int64)
    W = rng.integers(-60, 61, size=(N_COLS, K), dtype=np.int64)
    Y = (X @ W) % t
    Y = np.where(Y > t // 2, Y - t, Y)  # centered, as decrypt returns it
    return X, W, Y


def step(name: str):
    print(f"  {name} ...", end="", flush=True)
    return time.perf_counter()


def done(t0: float, extra: str = ""):
    print(f" ok ({time.perf_counter() - t0:.1f} s){(' ' + extra) if extra else ''}", flush=True)


def native_info():
    t0 = step("import _hemm")
    from src.HEMatMul.he_common import require_native
    native = require_native()
    done(t0, Path(native.__file__).name)
    return native


def check_local(args) -> None:
    import tempfile

    from src.HEMatMul.client.hemm_client import HEMMClient
    from src.HEMatMul.he_common import HEParams
    from src.HEMatMul.server.hemm_server import HEMMServer

    native_info()
    params = HEParams(ring_dim=args.ring_dim, security=args.security)
    t0 = step(f"context + keygen (N = {params.ring_dim}, {params.security})")
    client = HEMMClient(params)
    done(t0, f"t = {client.plain_modulus}, {len(client.moduli)} limbs")

    X, W, Y = matrices(client.plain_modulus)
    with tempfile.TemporaryDirectory() as tmp:
        t0 = step("save/load context + public key")
        client.export_public(tmp)
        server = HEMMServer.from_public(tmp)
        done(t0)
        t0 = step(f"encrypt X ({M} x {N_COLS})")
        x_pkg = client.encrypt(X)
        done(t0, f"{x_pkg.num_objects} ciphertexts")
        t0 = step(f"server X W (k = {K})")
        server.store_weights("w", W)
        y_pkg = server.multiply("w", x_pkg)
        done(t0)
        t0 = step("decrypt + compare")
        got = client.decrypt(y_pkg)
        if not np.array_equal(got, Y):
            print(" MISMATCH")
            raise SystemExit("decrypted X W differs from NumPy")
        done(t0)


def cross(args) -> None:
    from src.HEMatMul.client.hemm_client import HEMMClient
    from src.HEMatMul.he_common import HEParams
    from src.HEMatMul.packing.packing import load_package
    from src.HEMatMul.server.hemm_server import HEMMServer

    folder = Path(args.folder)
    native_info()
    if args.command == "encrypt":
        folder.mkdir(parents=True, exist_ok=True)
        t0 = step("keygen + encrypt")
        client = HEMMClient(HEParams(ring_dim=args.ring_dim, security=args.security))
        client.save(folder / "keys")
        X, W, _ = matrices(client.plain_modulus)
        client.encrypt(X, path=folder / "x.pkg")
        np.save(folder / "w.npy", W)
        (folder / "origin.json").write_text(json.dumps(
            {"encrypt": f"{platform.machine()} {platform.node()}"}) + "\n")
        done(t0, f"-> {folder}; now run 'multiply {folder}' on the other machine")
    elif args.command == "multiply":
        t0 = step("load public keys + multiply")
        server = HEMMServer.from_public(folder / "keys")
        server.store_weights("w", np.load(folder / "w.npy"))
        server.multiply("w", folder / "x.pkg", path=folder / "y.pkg")
        info = json.loads((folder / "origin.json").read_text())
        info["multiply"] = f"{platform.machine()} {platform.node()}"
        (folder / "origin.json").write_text(json.dumps(info) + "\n")
        done(t0, f"-> {folder / 'y.pkg'}; now run 'decrypt {folder}' where it was encrypted")
    else:
        t0 = step("decrypt + compare")
        client = HEMMClient.load(folder / "keys")
        _, _, Y = matrices(client.plain_modulus)
        got = client.decrypt(load_package(folder / "y.pkg"))
        if not np.array_equal(got, Y):
            print(" MISMATCH")
            raise SystemExit("cross-machine X W differs from NumPy: the two OpenFHE builds disagree")
        done(t0, json.dumps(json.loads((folder / "origin.json").read_text())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="local", choices=("local", "encrypt", "multiply", "decrypt"))
    parser.add_argument("folder", nargs="?", help="exchange folder for encrypt/multiply/decrypt")
    parser.add_argument("--ring-dim", type=int, default=16384)
    parser.add_argument("--security", default="128_classic", help='"none" only with a small --ring-dim')
    args = parser.parse_args()

    print(f"smoke test on {platform.machine()} / Python {platform.python_version()} / NumPy {np.__version__}")
    if args.command == "local":
        check_local(args)
    else:
        if not args.folder:
            parser.error(f"{args.command} needs a folder")
        cross(args)
    print("all checks passed")


if __name__ == "__main__":
    main()
