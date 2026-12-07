ipynbs and other scripts to actually execute pruning, training, etc.

Run the notebooks with the repo's `.venv` kernel. Start Jupyter from `scripts/` (or anywhere: `script_utils` puts the repo root on the import path).

- `chan_prune.ipynb`: channel-structured pruning (`ChanStructPruner`). Sweeps pruning ratios, fine-tunes, and saves each pruned VGG16.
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
