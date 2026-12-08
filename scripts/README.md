ipynbs and other scripts to actually execute pruning, training, etc.

Run the notebooks with the repo's `.venv` kernel. Start Jupyter from `scripts/` (or anywhere: `script_utils` puts the repo root on the import path).

- `chan_prune.ipynb`: channel-structured pruning (`ChanStructPruner`). Sweeps pruning ratios, fine-tunes, and saves each pruned VGG16.
- `start_server.py`: the HE inference server. Loads an integer-encoded model (`encoded.pt` from `misc/he_encode_model.ipynb`), listens, and answers every client: takes the client's BFV settings and public key from HELLO, checks its PLAN against the model (t, layer names, matmul shapes), then encodes each conv layer's weights and returns `X' W'` for every LAYER_INPUT. `--once` exits after one inference; `--preencode` encodes all layers up front and keeps them for later clients with the same keys (much more memory).

      python scripts/start_server.py --model misc/runs/vgg16-he-int/encoded.pt --host 0.0.0.0
      python scripts/start_server.py --model misc/runs/vgg16-he-int/encoded.pt --once

  The client must use the model's plaintext modulus (`HEParams(plain_modulus=...)`, printed at startup) and send its keys with `Hello.from_client(client, key_dir)`. Bias, ReLU, pooling and requantization stay on the client. Needs the compiled `_hemm` module (see `src/HEMatMul/README.md`).
- `script_utils.py`: helpers shared by every pruning notebook:
  - data loaders: HF ImageNet streaming, a local ImageFolder, or fake data for dry runs
  - a resumable `run_sweep`
  - `RunLog` (results.json/csv)
  - im2col size statistics

To add a notebook for another pruner, copy `chan_prune.ipynb` and change `METHOD`, the pruner class, `EXPERIMENTS` and `configure(pruner, spec)`.

## Outputs

Pruned models and results go to `runs/pruned/<method>/<run name>/` at the repo root. That folder is git-ignored by `/runs/`. To store them elsewhere, set `PRUNED_RUNS_DIR=/some/dir` before starting Jupyter.

    <run name>/results.json, results.csv   settings, baseline and one row per experiment
    <run name>/<experiment>/model.pt       load with src.pruning.checkpoint.load_pruned

ImageNet from Hugging Face needs `huggingface-cli login` with access to `ILSVRC/imagenet-1k`.
