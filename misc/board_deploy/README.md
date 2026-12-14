# board_deploy: build on the x86 PC, run on the AUP-ZU3

Tooling to build everything native the board needs on the x86 build PC, gather it with the repo and the exported models into one folder, and copy it to the board over the USB link. The board then runs `deploy/client.py` (the NumPy client, no PyTorch) against the HE server on zzgpu.

```text
GPU machine (zzgpu)            build PC (x86)                           board (PYNQ, 192.168.3.1)
deploy.export_client  ──copy──▶ mrc_board.sh build / bundle / push ──USB──▶ <BOARD_DIR>/run_client.sh
server with server.pt ◀────── SSH tunnel at 192.168.3.100:50690 ◀────────── (client connects here)
```

What the board needs, and where it comes from:

| piece | built by | notes |
|---|---|---|
| OpenFHE C++ shared libs + libgomp | `build` (arm64 Docker) | v1.6.1 by default, same as the server |
| `_hemm` (the repo's packer + pybind11 module) | `build` | for the board's CPython (3.10 on PYNQ 3.x) |
| `test_he_packer` | `build` | the C++ self-test, optional on the board |
| NumPy wheel | `build` | installed only if the board's venv can't import NumPy |
| repo (`deploy/`, `src/`, `benchmark/`) | `bundle` | from your working tree; needs the NumPy client from PR 9 |
| model exports (`client/`, `images.npy`, `labels.npy`, `reference.npz`) | `deploy.export_client` on the GPU machine | passed to `bundle --export` |

`openfhe-python` is **not** needed: the board client goes through `_hemm` only (see `deploy/README.md`).

## Requirements on the build PC

- Docker with buildx (Docker Desktop, or `docker-ce` + `docker-buildx-plugin`). If your user isn't in the `docker` group, set `DOCKER="sudo docker"`.
- QEMU arm64 emulation. `build` registers it for you with `tonistiigi/binfmt` if arm64 containers don't run yet (this lasts until reboot).
- `ssh` to the board, and `rsync` (optional; tar is used otherwise). Copy your key once so you aren't asked for the password (`xilinx` on PYNQ) every time: `ssh-copy-id xilinx@192.168.3.1`.

## Steps

All commands run from this folder on the build PC: `cd misc/board_deploy`. Running it through a symlink works too: the repo is found with `git rev-parse` (or set `REPO_DIR`).

**0. Check the board.**

```sh
./mrc_board.sh probe
```

This prints the board's arch, Ubuntu release, glibc, Python and NumPy versions, free memory and disk. The `python` line for `BOARD_PYTHON` (default `/usr/bin/python3`) must have the same `ext` as the build (`cpython-310-aarch64-linux-gnu` with the default `ubuntu:22.04`). If it doesn't, set `BASE_IMAGE` to the Ubuntu release the board runs and rebuild.

**1. Build (once, then again only when `src/HEMatMul` or a version changes).**

```sh
./mrc_board.sh build
```

The first run compiles OpenFHE under QEMU, which takes about 20 minutes on 4 cores (see "Timing" below). Docker caches each stage, so later runs rebuild only `_hemm` when the packer sources change. The result goes in `out/native-arm64/`, with `build-info.txt` listing the versions.

**2. Export the models on the GPU machine and copy them to the build PC.**

```sh
# on zzgpu, in the repo, once per model
python -m deploy.export_client --checkpoint <model.pt> --data-root <cifar-100> --images 4 --out runs/deploy/chan_sens_heavy
```

Then copy each `runs/deploy/<name>` folder to the build PC (e.g. `scp -r zzgpu:repo/runs/deploy/chan_sens_heavy exports/`). Only `client/`, `images.npy`, `labels.npy` and `reference.npz` go to the board. `server.pt` stays on zzgpu, and **the server must load the `server.pt` from the same export**. The bundle writes its checksum to `models/<name>/server.pt.sha256` so you can check.

**3. Bundle.**

```sh
./mrc_board.sh bundle --export exports/chan_sens_heavy --export exports/hepex_v1
```

This writes `out/mrc_board/`:

```text
mrc_board/
  install.sh  run_client.sh  run_benchmark.sh  smoke_test.sh   entry points (see below)
  board.env                                  server address + board Python, editable on the board
  build-info.txt  repo-info.txt  MANIFEST.sha256
  native/lib/      libOPENFHE*.so, libgomp.so.1
  native/bin/      test_he_packer
  wheels/          numpy (fallback)
  repo/            deploy/ src/ benchmark/ misc/board_deploy/, with the arm64 _hemm in src/HEMatMul/
  models/<name>/   client/ images.npy labels.npy reference.npz
```

`_hemm` and the OpenFHE libraries find each other through relative RPATHs, so nothing needs `LD_LIBRARY_PATH` or `sudo`. The repo files are whatever is in your working tree (tracked plus new, not ignored), so check out the branch you want to run first. `repo-info.txt` records the commit.

**4. (Optional) Test the bundle without the board.**

```sh
./mrc_board.sh selftest
```

This runs `install.sh --full` in a clean arm64 `BASE_IMAGE` container with no NumPy. That covers the offline NumPy install, the C++ self-test and the Python smoke test (keygen at N = 16384, save/load of the context and public key, encrypt, multiply, decrypt). It's slow under QEMU but catches a broken bundle before it reaches the board.

**5. Push and install.**

```sh
./mrc_board.sh push
```

This copies the bundle to `BOARD_DIR` (default `/home/xilinx/mrc_board`) and runs `install.sh` there. That creates `venv/` with `--system-site-packages` from `BOARD_PYTHON`, installs NumPy from the wheel only if it's missing, and runs the smoke test. Pushing again updates only what changed (with rsync). `venv/` and `results/` on the board are kept.

`./mrc_board.sh all --export ...` does build, bundle and push in one go.

**6. Run on the board.**

Start the server on zzgpu with the export's `server.pt` and bring up the tunnel on the build PC:

```sh
# on zzgpu, in the repo. One inference = one image, so --inferences is the number of images
# the client will send (4 with --images 4 above). The server exits after that many.
python -m benchmark.bench_server --bundle runs/deploy/chan_sens_heavy/server.pt --inferences 4 \
    --host 127.0.0.1 --port 50690 --port-file /tmp/he_port --report /tmp/server.json -v
```

`scripts/start_server.py` can't load an export's `server.pt` (it reads only the benchmark's encoded format), so use `bench_server` as above and restart it for each run.

Then on the board:

```sh
~/mrc_board/run_client.sh chan_sens_heavy   # extra options go to deploy.client, e.g. --batch-cts 64
```

Nothing here probes the server port on its own, on purpose: `bench_server` counts any connection as a client, so a bare connect makes it fail and exit.

`run_client.sh` passes `--reference` when the export has one, so it exits with status 1 if the decrypted features differ from the torch path. It writes the client's JSON report and the `/usr/bin/time -v` output (peak RSS) to `~/mrc_board/results/`. Set `MRC_MEMORY_MAX=1G` to run it under a systemd memory cap. To run `deploy.client` by hand: `source ~/mrc_board/activate.sh && cd ~/mrc_board/repo && python -m deploy.client ...`.

Bring results back with `./mrc_board.sh fetch` (to `out/board-results/`).

**7. Benchmark every model (the board's `run_benchmark`).**

`he_server.py` serves every export on one port until you stop it, choosing the model each client asks for, so the board can run all of them back to back:

```sh
# zzgpu, repo root. A fresh --report-dir per benchmark run.
python misc/board_deploy/he_server.py --exports-root <folder with the export dirs> \
    --report-dir runs/board_server/$(date +%Y%m%d-%H%M%S)

# board (tunnel up as in step 6)
~/mrc_board/run_benchmark.sh                                   # every model, all exported images
~/mrc_board/run_benchmark.sh vgg16_chanprun_heavy --images 1   # some models, fewer images
```

Each model runs in its own client process (so peak memory is per model), under `/usr/bin/time -v`, with `--reference` checking the features against torch. The output goes to `~/mrc_board/results/bench-<timestamp>/`: per-model `client.json`, `client.log` and `time.txt`, plus `summary.csv`, `summary.json` and `layers.csv`. The column names match `benchmark/run_benchmark.py` where the quantity is the same, such as `client_encode_encrypt_s`, `end_to_end_s`, `upload_mib`, `client_peak_rss_mib`, `he_matches_plaintext_int` and `he_top1`. `client_wait_s` is the part of each layer spent neither encrypting nor decrypting: sending, the server and receiving.

To add the server's times (`server_encode_weights_s`, `server_multiply_s`, `server_s`, `transfer_other_s`), bring both sides to the build PC and summarize again:

```sh
./mrc_board.sh fetch
scp -r zzgpu:<repo>/runs/board_server/<that run> out/server-reports
python3 board/board_bench.py summarize out/board-results/bench-<timestamp> --server-reports out/server-reports
```

`scripts/benchmark_results.ipynb` reads a summarized board run as is. Set `RUN_DIRS` to the run folder, `BASELINE` to your dense model's folder name, and a separate `OUT_DIR`. Summarize with `--server-reports` first, because the latency and memory figures need the server columns. `method` (the notebook's colors) is guessed from the model name and checkpoint path (chan, hepex, hunter, baseline, uniform); fix any with `--method vgg2_40_uniform=chan_struct`. For runs made before this version, add `--models-dir <export folder>` so it can find each model's plan and `export.json`. `input_package_bytes` and `result_package_bytes` in `layers.csv` are the bytes each layer sent and received, which is the packages plus a few small protocol frames.

Server reports are matched to the board's images by model and order. That's why each run needs its own `--report-dir`. If the counts don't match, the server columns are left out for that model and a warning names it.

## Settings

`config.env` holds the defaults. Put your own values in `config.local.env` (gitignored, sourced after it) or set them as environment variables.

| variable | default | |
|---|---|---|
| `BOARD_HOST`, `BOARD_USER`, `BOARD_DIR` | `192.168.3.1`, `xilinx`, `/home/xilinx/mrc_board` | |
| `BOARD_SSH_OPTS` | | e.g. `-i ~/.ssh/id_board` |
| `BOARD_PYTHON` | `/usr/bin/python3` | Python the venv is made from |
| `SERVER_HOST`, `SERVER_PORT` | `192.168.3.100`, `50690` | as the board sees the server; written to `board.env` |
| `BASE_IMAGE` | `ubuntu:22.04` | must match the board's Ubuntu (glibc + Python ABI) |
| `OPENFHE_VERSION` | `v1.6.1` | must match the server's OpenFHE |
| `EXTRA_CXX_FLAGS` | (empty) | `-mcpu=cortex-a53` tunes for the board's cores |
| `NUMPY_SPEC`, `PYBIND11_SPEC` | `numpy<2`, `pybind11>=2.11` | |
| `JOBS` | `0` (all cores) | parallel compile jobs in the build |
| `DOCKER` | `docker` | `sudo docker` if needed |
| `EXPORTS` | | export folders, as an alternative to `--export` |

## Checking the board against the server's build

The server loads the board's serialized context and public key, so the two OpenFHE builds must agree. `smoke_test.py` has a three-step check that uses files instead of the network:

```sh
board$ cd ~/mrc_board/repo && ../venv/bin/python misc/board_deploy/board/smoke_test.py encrypt /tmp/xchk
build$ scp -r xilinx@192.168.3.1:/tmp/xchk . && scp -r xchk zzgpu:/tmp/
gpu$   python misc/board_deploy/board/smoke_test.py multiply /tmp/xchk      # in the repo, with its x86 _hemm
build$ scp -r zzgpu:/tmp/xchk . && scp -r xchk xilinx@192.168.3.1:/tmp/
board$ ../venv/bin/python misc/board_deploy/board/smoke_test.py decrypt /tmp/xchk
```

## Timing and troubleshooting

- **Build time.** On a 4-core x86 machine the first arm64 build took about 20 minutes: 13 for OpenFHE under QEMU (about 7 times its native 2 minutes) and 4 for `_hemm`. A machine with more cores is proportionally faster (`JOBS` defaults to all of them). Docker caches each stage, so a rebuild after a packer change redoes only the `_hemm` step.
- **`exec format error` during `build`.** arm64 emulation isn't registered. `build` tries `tonistiigi/binfmt` itself. If that fails, run `sudo mount -t binfmt_misc binfmt_misc /proc/sys/fs/binfmt_misc` and try again, or install `qemu-user-static binfmt-support`.
- **`_hemm was built for ... but ... is ...`** from `install.sh`. The board's Python differs from the build's. Set `BASE_IMAGE` (or `BOARD_PYTHON`) to match, then build, bundle and push again.
- **The venv can't be created.** Install `python3-venv` on the board (`sudo apt install python3-venv`; this needs internet on the board, or copy the `.deb`).
- **PYNQ's own venv.** PYNQ 3.x keeps its packages in `/usr/local/share/pynq-venv`. A venv made from `/usr/bin/python3` doesn't see them, which is fine: the client needs only NumPy, and the bundle brings a wheel. To use PYNQ's NumPy instead, set `BOARD_PYTHON=/usr/local/share/pynq-venv/bin/python3` if `probe` shows the same `ext`.
- **The client can't connect** (`Connection refused`). The server must be running on zzgpu and the SSH tunnel up on the build PC, listening on `192.168.3.100` and not only on `127.0.0.1` (for `ssh -L`, use `-L 192.168.3.100:50690:localhost:50690`, or `GatewayPorts`).
