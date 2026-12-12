ipynbs and other scripts to actually execute pruning, training, etc.

Run the notebooks with the repo's `.venv` kernel. Start Jupyter from `scripts/` (or anywhere: `script_utils` puts the repo root on the import path).

- `vgg16_train_baseline.ipynb`: trains the fp32 VGG16 baseline on CIFAR-100 at 224×224 (by default fine-tuned from ImageNet weights; `PRETRAINED = 0` for from scratch). Holds out 5,000 training images to pick the best epoch and reports the official test set once at the end. Writes `runs/vgg16-cifar100-fp32-<pretrained|scratch>/best.pt`, which `he_encode_model.ipynb` loads as its `CHECKPOINT`. Settings can be overridden with `TRAIN_*` environment variables; `RESUME = 1` continues from `last.pt`.
- `chan_prune.ipynb`: channel-structured pruning (`ChanStructPruner`). Sweeps pruning ratios, fine-tunes, and saves each pruned VGG16. The baseline is any `.pt` given as `MODEL_PATH` (default: the CIFAR-100 `best.pt` from `vgg16_train_baseline.ipynb`; `None` for torchvision's ImageNet VGG16). Data defaults to CIFAR-100, fine-tuning on the 45k training images and validating on the same 5k hold-out the baseline was trained around.
- `hunter_prune.ipynb`: Hunter (Cai et al., AsiaCCS 2022) HE-friendly structured pruning with `HunterPruner`, adapted to the im2col packer: *internal* structures are rows of W' (client input ciphertexts), *external* structures are output groups of `copies` filters (result ciphertexts), *weight diagonals* are tiles (one plaintext, one ct x pt multiplication). Prunes the three in that order, progressively (`STEPS` stages per phase with a short fine-tune between them), then fine-tunes with the masks fixed. Shows the counts phase by phase without data, compares with channel pruning at the same row ratio, then runs a resumable sweep like `chan_prune.ipynb` with the ciphertext counts added to every row. The baseline is `MODEL_PATH`, a run directory or `.pt` file (default `models/vgg16-cifar100-fp32-pretrained/best.pt`). Results go to `models/pruned/hunter/<RUN_NAME>/` (or `$PRUNED_RUNS_DIR/hunter/<RUN_NAME>/`).
- `benchmark_results.ipynb`: figures and comparison tables for `benchmark/run_benchmark.py` results. Merges every `runs/result_runs/<timestamp>/` (or the folders in `RUN_DIRS`), so models benchmarked in separate runs end up in one table, and compares each with `baseline_fp32`: input / result ciphertext and ct x pt reductions, latency breakdown, client peak memory against the 1 GiB budget (imports vs HE work), per-layer peaks and ciphertext counts, what sets the client peak, and accuracy trade-offs. Top-1 is joined from the pruning runs' `results.json` (falling back to the values in the saved notebook outputs). Figures and CSVs go to `runs/result_runs/figures/`. Needs only pandas and matplotlib.
- `start_server.py`: the HE inference server. Loads an integer-encoded model (`encoded.pt` from `misc/he_encode_model.ipynb`), listens, and answers every client: takes the client's BFV settings and public key from HELLO, checks its PLAN against the model (t, layer names, matmul shapes), then encodes each conv layer's weights and returns `X' W'` for every LAYER_INPUT. `--once` exits after one inference; `--preencode` encodes all layers up front and keeps them for later clients with the same keys (much more memory).

      python scripts/start_server.py --model misc/runs/vgg16-he-int/encoded.pt --host 0.0.0.0
      python scripts/start_server.py --model misc/runs/vgg16-he-int/encoded.pt --once

  The client must use the model's plaintext modulus (`HEParams(plain_modulus=...)`, printed at startup) and send its keys with `Hello.from_client(client, key_dir)`. Bias, ReLU, pooling and requantization stay on the client. Needs the compiled `_hemm` module (see `src/HEMatMul/README.md`).
- `script_utils.py`: helpers shared by every pruning notebook:
  - data loaders: CIFAR-100 (seeded train / hold-out split), HF ImageNet streaming, a local ImageFolder, or fake data for dry runs
  - a resumable `run_sweep` (`extra_metrics=` adds columns to each row, e.g. HE counts)
  - `RunLog` (results.json/csv)
  - im2col size statistics

To add a notebook for another pruner, copy `chan_prune.ipynb` and change `METHOD`, the pruner class, `EXPERIMENTS` and `configure(pruner, spec)`.

## Outputs

Pruned models and results go to `runs/pruned/<method>/<run name>/` at the repo root. That folder is git-ignored by `/runs/`. To store them elsewhere, set `PRUNED_RUNS_DIR=/some/dir` before starting Jupyter.

    <run name>/results.json, results.csv   settings, baseline and one row per experiment
    <run name>/<experiment>/model.pt       load with src.pruning.checkpoint.load_pruned

ImageNet from Hugging Face needs `huggingface-cli login` with access to `ILSVRC/imagenet-1k`.
## Notebooks
- `hepex_prune.ipynb`: HE-PEx (prune, permute, pack, expand) on VGG16 with `PrunePermutePackPruner`, tiles matched to the im2col packer in `src/HEMatMul`. Prints client input ciphertexts, ct x pt multiplications and result ciphertexts after every step, compares against channel pruning at the same client-ciphertext budget, and evaluates and fine-tunes on CIFAR-100 (`DATA_SOURCE = "cifar100"`, the same hold-out as `chan_prune.ipynb`; `"none"` for counts only, `"imagenet_hf"` for an ImageNet model). The baseline is `MODEL_PATH`, a run directory or `.pt` file (default `runs/vgg16-cifar100-fp32-pretrained`). Results go to `runs/vgg16-hepex-cifar100/`.
