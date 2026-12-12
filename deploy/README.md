# deploy: torch-free encrypted-inference client for the AUP-ZU3

`deploy/client.py` is the client to run on the board. It does what `benchmark/bench_client.py` does, over the same protocol and against the same server, but with NumPy in place of PyTorch. It also runs the classifier, so it prints a class rather than stopping at the features. The benchmark client is unchanged and stays the tool for benchmarking.

On the board it needs only Python 3, NumPy and the project's compiled `_hemm` module (C++ on OpenFHE v1.6.1). It does not use `openfhe-python`.

| file | runs on | what it does |
|---|---|---|
| `export_client.py` | GPU machine (torch) | encodes a checkpoint exactly as the benchmark does and writes the client folder, `server.pt` and the sample images |
| `client.py` | board (NumPy) | quantize, im2col of the kept columns, encrypt, stream, decrypt, then bias / ReLU / max-pool / requantize, then avgpool + classifier |
| `numpy_ops.py` | board | the plaintext steps, matching `src.model.quantize` bit for bit |
| `model_format.py` | both | the client folder: `manifest.json` plus `.npy` files |
| `compare.py` | dev machine | runs the torch and NumPy clients on one export and compares their outputs and peak RSS |
| `board/Dockerfile.arm64` | x86 + Docker | cross-builds OpenFHE and `_hemm` for aarch64 |
| `board/stage.sh` | dev machine | collects the files the board needs into one folder |

## 1. Export (GPU machine)

```sh
python -m deploy.export_client --checkpoint models/pruned/chan_struct/cifar100_per_layer_v1/sens_heavy/model.pt \
    --name chan_sens_heavy --data-root /path/to/cifar-100 --images 4 --out runs/deploy/chan_sens_heavy
```

Any checkpoint `load_any` reads works: baseline, chan_struct, HE-PEx, hunter. The encoding is `benchmark.prepare.prepare`, so the calibration, quantization, zero-row removal and plan are the same as in the benchmark. The output folder holds:

- `client/` is the folder to copy to the board. It has the input scale, bias, requantization multipliers and shifts, pooling, the kept columns of X' (this is where HE-PEx's row removal shows up), the plan, and the avgpool + classifier weights. It has no conv weights.
- `server.pt` is for the server (`benchmark/bench_server.py` or `scripts/start_server.py`). **The server must load the `server.pt` from the same export**, because the client's kept columns and scales must match its W'.
- `images.npy` and `labels.npy` are the sample test images, already normalized.
- `reference.npz` holds the torch path's outputs for those images: `features` (what HE must reproduce exactly), `logits` and `logits_fp32`.
- `client.pt` and `images.pt` are the same encoding in the benchmark client's format, for `compare.py`.

`--classifier-dtype float16|int8` shrinks the classifier files (458 MiB in float32 for VGG16 with 100 classes, 229 MiB in float16, 114 MiB in int8). It does not change peak memory much (see below), so keep float32 unless SD-card space matters.

## 2. Run

Start the server on the GPU machine with the export's `server.pt`, then run on the board:

```sh
python -m deploy.client --model models/chan_sens_heavy/client --images models/chan_sens_heavy/images.npy \
    --host <server ip> --port 50690 --reference models/chan_sens_heavy/reference.npz --report client.json
```

`--images` also takes uint8 `[B, H, W, 3]` frames that are already resized and cropped, which are normalized with the export's mean and std. That's the hook for camera input. `--batch-cts` (128 by default) sets the streamed part size, as in the benchmark. `--features-only` skips the classifier. With `--reference`, the client exits with status 1 if the decrypted features differ from the torch path.

## Parity and memory (measured here)

`tests/test_deploy.py` checks each NumPy op against its torch counterpart (im2col, max-pool including ceil_mode and dilation, requantize, centered mod, adaptive avgpool). It checks an export end to end in plaintext, and runs two encrypted inferences (whole and streamed) against the benchmark server. The integer features are identical. The logits match within float32 rounding.

Full size, on an x86 container with 4 cores: a randomly initialized VGG16 (100 classes, 64 px, 33,435 input ciphertexts, the same shapes as `baseline_fp32`), N = 16384, `--batch-cts 128`, one image, each client against its own server (`python -m deploy.compare --export ...`):

| client | RSS after imports | peak during HE layers | overall peak | features exact |
|---|---|---|---|---|
| torch (`bench_client`) | 515 MiB | 609 MiB | 609 MiB | yes |
| NumPy (`deploy.client`), float32 classifier included | 35 MiB | 122 MiB | 122 MiB | yes |

That is 487 MiB (80%) less, even though the NumPy client also runs the classifier and the torch one stops at the features. The NumPy logits differ from the torch path's by at most 1.1e-7. Encryption time is the same (about 270 s for this model on 4 x86 cores), since both clients spend it in `_hemm`.

The classifier reads its weights memory-mapped, 256 rows at a time, and releases each block's pages after use, so its peak stays under the HE layers' peak. Run on its own, it peaks at 79 MiB with float32 weights, 67 MiB with float16 and 61 MiB with int8 (29 MiB before it starts). Logit error is 1e-7 for float32, 5e-5 for float16 and 2e-3 for int8, and argmax matches in all three. Without the release, the mapped float32 classifier pushed the peak to 501 MiB.

The board will differ in two ways. Encryption will be several times slower on the A53s. The allocator and OpenMP overheads may also differ slightly. Measure there the same way (step 5 below).

## Board setup (PYNQ image)

1. **Check the image.** On the board, run `lsb_release -rs`, `python3 --version` and `free -m`. PYNQ reserves a CMA region for the FPGA out of the 4 GB, so `free` shows what's actually left.
2. **Cross-build OpenFHE and `_hemm` for arm64** on the x86 machine. Compiling on the A53s takes hours and can run out of RAM. Set `UBUNTU` to the board's release, so the container's Python minor version matches the board's:

   ```sh
   docker run --privileged --rm tonistiigi/binfmt --install arm64     # once
   docker buildx build --platform linux/arm64 -f deploy/board/Dockerfile.arm64 \
       --build-arg UBUNTU=22.04 --output type=local,dest=build/arm64 .
   ```

   This writes `build/arm64/opt/openfhe/lib/` and `build/arm64/hemm/_hemm.cpython-3XX-aarch64-linux-gnu.so`. `_hemm` has an rpath to `/opt/openfhe/lib`, so copy the libraries to that same path on the board (`sudo rsync -a build/arm64/opt/openfhe/ xilinx@board:/opt/openfhe/`, or set `LD_LIBRARY_PATH`). If you have to build on the board instead, add a swapfile and use `-j2`.
3. **Stage the files** and copy them across:

   ```sh
   deploy/board/stage.sh build/board build/arm64/hemm/_hemm*.so runs/deploy/chan_sens_heavy runs/deploy/baseline_fp32
   rsync -a build/board/ xilinx@<board>:~/mrc/
   ```

   This copies only the torch-free sources (`src/protocol`, `src/network`, the HE client and package code, `deploy/`, `benchmark/memory.py`), the module, and each export's `client/`, `images.npy` and `reference.npz`.
4. **Use a venv on top of PYNQ's Python**, so PYNQ's own environment stays intact: `python3 -m venv --system-site-packages ~/mrc-venv`. PYNQ already ships NumPy. If it doesn't, `pip install numpy` in the venv, which has aarch64 wheels.
5. **Measure it the same way:**

   ```sh
   cd ~/mrc
   /usr/bin/time -v ~/mrc-venv/bin/python -m deploy.client --model models/chan_sens_heavy/client ... 2> time.txt
   grep "Maximum resident" time.txt
   systemd-run --user --scope -p MemoryMax=1G ~/mrc-venv/bin/python -m deploy.client ...   # enforce the cap
   ```

   Set `OMP_NUM_THREADS=4` to use all four A53 cores for encryption.

`board/Dockerfile.arm64` has not been run yet: there was no Docker daemon or arm64 emulation where it was written. Treat it as a starting point. The x86 build of the same steps (OpenFHE v1.6.1 and then the `_hemm` CMake project) was done and tested.
