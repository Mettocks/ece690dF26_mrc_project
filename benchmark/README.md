# benchmark: end-to-end encrypted inference of the baseline and pruned models

`run_benchmark.py` runs one full encrypted VGG16 inference per test image for each model, using the project's own pipeline end to end, and reports:

- **client encode + encrypt latency**, split into im2col, BFV batch encoding, encryption and packing,
- **server latency**, split into weight-plaintext encoding and the OpenFHE ct x pt products,
- **client peak memory** (peak RSS of the client process, overall and per layer),
- the ciphertexts and bytes sent each way, and a check that the decrypted result equals the plaintext integer model exactly.

## Models

The checkpoints are too large for git, so they are read from a local `models/` directory at the repo root, which is git-ignored (`/models/` in `.gitignore`). `models.py` lists the five models and their paths inside it:

| name | path under `models/` | kind |
|---|---|---|
| `baseline_fp32` | `vgg16-cifar100-fp32-pretrained/best.pt` | dense baseline |
| `chan_sens_light` | `pruned/chan_struct/cifar100_per_layer_v1/sens_light/model.pt` | `ChanStructPruner` |
| `chan_sens_medium` | `pruned/chan_struct/cifar100_per_layer_v1/sens_medium/model.pt` | `ChanStructPruner` |
| `chan_sens_heavy` | `pruned/chan_struct/cifar100_per_layer_v1/sens_heavy/model.pt` | `ChanStructPruner` |
| `hepex_r0.5_rows0.25` | `pruned/hepex/vgg16-cifar-100-hepex-sweep/hepex_r0.5_rows0.25.pt` | `PrunePermutePackPruner` |

Use `--models-root` (or `MODELS_ROOT`) to read them from somewhere else. If the root or any selected checkpoint is missing, the run stops before doing anything and lists what is missing. `--models NAME ...` runs a subset.

## Running

Needs the compiled `_hemm` module (see `src/HEMatMul/README.md`) and CIFAR-100 in torchvision's layout (`<root>/cifar-100-python/`). From the repo root:

```sh
python -m benchmark.run_benchmark --data-root /path/to/cifar-100              # all five, 1 image each
python -m benchmark.run_benchmark --data-root ... --models chan_sens_heavy --images 5
python -m benchmark.run_benchmark --data fake --image-size 64                 # quick pipeline check
python -m benchmark.run_benchmark --data-root ... --client-threads 4          # closer to the ZU3's 4 A53 cores
```

Images: calibration uses `--calib-samples` (256) CIFAR-100 training images and the benchmark uses `--images` test images, picked with the same seeded generator as `scripts/he_encode_model.ipynb`. The input size comes from the checkpoint's config (224 by default); `--image-size` overrides it. Camera input will come later from a separate `capture` folder.

Results go to `runs/benchmark/<timestamp>/` (git-ignored), or `--out`:

- `summary.csv` / `summary.json`: one row per model, with times averaged per image
- `layers.csv`: one row per model, image and conv layer
- `<model>/client.json`, `server.json`, `plan.json`, `client.log`, `server.log`: the raw reports

The table printed at the end flags any model whose client peak is above `--memory-budget-mib` (1024 by default, the AUP-ZU3 client target).

## What runs where

For each model, `run_benchmark.py`:

1. **Prepares** it (`prepare.py`): `load_any` reads the checkpoint, `calibrate` + `quantize_model` encode it for BFV (int8, t = `bfv_plain_modulus(30)`, as in `he_encode_model.ipynb`), and `plan_from_model` builds the `ComputationPlan`.
   Rows of W' that are all zero after quantization are dropped on both sides. The client does not encrypt the matching columns of X' and the server drops the rows. This is what turns HE-PEx's row removal into fewer client ciphertexts, and it matches `he_cost`'s `input_cts`. `--keep-zero-rows` turns it off.
2. **Starts the server** in its own process (`bench_server.py`): `scripts/start_server.py`'s `InferenceServer` and `HEMMServer` (OpenFHE), with a wrapper that times every weight encoding and product. As in `start_server.py`, each layer's weights are encoded when its input arrives and are freed afterwards. `--preencode` encodes them all at the handshake instead.
3. **Runs the client** in another process (`bench_client.py`). For every conv layer it streams X' to the server in parts of about `--batch-cts` ciphertexts (128 by default; 0 sends each layer as one package). For each part it builds only that part's im2col columns, encrypts them with `HEMMClient.encrypt_timed` (which is `encrypt` plus native timings for encoding, encryption and packing), and sends them with `ClientSession.run_layer_streamed`. After the last part it decrypts the result and does bias, ReLU, pooling and requantization with `quantize.finish_layer`. The client never loads conv weights or the classifier.
4. **Checks** the decrypted features against `run_features_int` (they must be identical) and classifies them with the model's own classifier, which runs outside the client process.

### Reading the memory numbers

- `client_peak_rss_mib` is the client process's peak RSS (VmHWM). `client_peak_layer` names the layer where it happened. `layers.csv` has a per-layer peak, because VmHWM is reset between layers through `/proc/self/clear_refs`.
- `client_rss_bare_mib` is the interpreter before PyTorch and OpenFHE are imported. `client_rss_after_imports_mib` is after the imports, and the x86 CUDA PyTorch wheel alone adds about 500 MB there. `client_peak_above_imports_mib` is what the HE work itself adds. That last figure is the one to compare against the board budget if the board client doesn't carry full PyTorch.
- The largest HE term is one streamed part, about `--batch-cts` ciphertexts (128 by default, at least one column) of 2 x L x N x 8 bytes, which is 512 KiB each at N = 16384 and L = 2. So a part is about 64 MiB by default, whatever the layer. `largest_part_mib` reports it, and `largest_layer_input_mib` reports what the whole layer would have been. The packer copies each ciphertext into the package as soon as it is encrypted, so the OpenFHE ciphertexts and the package are never all in memory at once. Lower `--batch-cts` to trade a little throughput for memory.

### Server memory

The server broadcasts every weight over a whole plaintext (`src/HEMatMul/README.md`), so one layer can need tens of GiB. For the dense VGG16 at 224 px, `features.7` alone needs 36 GiB. The benchmark server therefore encodes at most `--server-weight-gib` (2 GiB by default) of a layer's plaintexts at a time. It multiplies one block of W' rows by the matching input columns, frees the block, and adds the block results limbwise mod q, which is what OpenFHE's EvalAdd does. The result is word for word the same as one full multiply. `scripts/start_server.py --max-weight-gib` does the same. Its default is still 0, which encodes the whole layer.

The server still holds one whole layer's input package at a time (the streamed parts are reassembled), up to about 2.3 GiB for the baseline. Budget roughly that plus `--server-weight-gib` plus the client.
