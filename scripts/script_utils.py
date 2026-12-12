"""Shared helpers for the pruning notebooks in scripts/.

Importing this module puts the repository root on sys.path, so notebooks
started from scripts/ can ``import src...``.

Outputs go under ``<repo>/runs/pruned/<method>/<run name>/`` (``/runs/`` is
git-ignored). Set the PRUNED_RUNS_DIR environment variable to put them
somewhere else, such as a larger disk. A run directory holds:

    results.json / results.csv   settings, baseline and one row per experiment
    <experiment>/model.pt        pruned (and fine-tuned) model, see src.pruning.checkpoint

Every notebook follows the same pattern: build data loaders, evaluate the
baseline once, then call ``run_sweep`` with a dict of experiment specs and a
``configure(pruner, spec)`` function that applies one spec to a fresh pruner.
"""

import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader, IterableDataset, TensorDataset  # noqa: E402

from src.model.im2col import matrix_shape  # noqa: E402
from src.model.model import DEFAULT_WEIGHTS, conv_layers  # noqa: E402
from src.pruning.checkpoint import save_pruned  # noqa: E402

RUNS_ROOT = Path(os.environ.get("PRUNED_RUNS_DIR", REPO_ROOT / "models" / "pruned"))


# ---- Environment --------------------------------------------------------------

def pick_device(prefer: str | None = None) -> torch.device:
    if prefer is not None:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---- Data ---------------------------------------------------------------------

@dataclass
class DataConfig:
    """Where images come from and how many to use.

    source:
        "imagenet_hf"      stream ILSVRC/imagenet-1k from Hugging Face (needs a
                           logged-in HF token with access to the dataset)
        "imagenet_folder"  local ImageFolder tree with train/ and val/ under root
        "cifar100"         torchvision CIFAR-100 under root (cifar-100-python/),
                           upscaled to image_size. Validation is a seeded hold-out
                           of the training split (the first `holdout` images of
                           randperm(50000, seed=split_seed)), the same split
                           scripts/vgg16_train_baseline.ipynb trains around, so
                           fine-tuning never sees validation images and the
                           official test set stays untouched.
        "fake"             random tensors; only for checking the pipeline runs
    Sample limits of None use the whole split (50,000 ImageNet validation
    images; the 45,000 / 5,000 CIFAR-100 train / hold-out images).
    """
    source: str = "imagenet_hf"
    root: str | None = None
    dataset_id: str = "ILSVRC/imagenet-1k"
    train_samples: int | None = 10_000
    val_samples: int | None = 5_000
    batch_size: int = 16
    workers: int = 0
    shuffle_buffer: int = 1_000
    seed: int = 0
    image_size: int = 224
    holdout: int = 5_000      # cifar100: size of the validation hold-out
    split_seed: int = 0       # cifar100: seed of the train / hold-out split
    num_classes: int = 1000   # fake: label range


class _Collator:
    """Turn HF image/label records into an (images, labels) batch."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, records):
        labels = torch.tensor([int(r["label"]) for r in records], dtype=torch.long)
        if (labels < 0).any():
            raise ValueError("Unlabeled records (test split?) cannot be used")
        images = torch.stack([self.transform(r["image"].convert("RGB")) for r in records])
        return images, labels


def _cifar_transforms(image_size: int):
    """Upscale CIFAR the way vgg16_train_baseline.ipynb and he_encode_model.ipynb do."""
    from torchvision import transforms

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    resize = round(image_size * 256 / 224)
    train = transforms.Compose([
        transforms.Resize(resize), transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    val = transforms.Compose([
        transforms.Resize(resize), transforms.CenterCrop(image_size),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    return train, val


def _transforms(image_size: int):
    from torchvision import transforms

    val = DEFAULT_WEIGHTS.transforms()  # Resize 256 / center crop 224 / normalize.
    if image_size != val.crop_size[0]:
        raise ValueError("Use the pretrained weights' crop size")
    train = transforms.Compose([
        transforms.RandomResizedCrop(image_size), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(val.mean, val.std),
    ])
    return train, val


def build_loaders(cfg: DataConfig, need_train: bool = True):
    """Return (train_loader or None, val_loader). Never touches a test split."""
    train_tf, val_tf = (_cifar_transforms if cfg.source == "cifar100" else _transforms)(cfg.image_size)
    collate_train = collate_val = None

    if cfg.source == "fake":
        g = torch.Generator().manual_seed(cfg.seed)
        n_train, n_val = cfg.train_samples or 32, cfg.val_samples or 32
        shape = (3, cfg.image_size, cfg.image_size)
        train = TensorDataset(torch.randn(n_train, *shape, generator=g),
                              torch.randint(0, cfg.num_classes, (n_train,), generator=g))
        val = TensorDataset(torch.randn(n_val, *shape, generator=g),
                            torch.randint(0, cfg.num_classes, (n_val,), generator=g))
    elif cfg.source == "imagenet_hf":
        from datasets import load_dataset

        def split(name, limit):
            stream = load_dataset(cfg.dataset_id, split=name, streaming=True)
            if limit is not None:  # A fixed, seeded subset spread across classes.
                stream = stream.shuffle(seed=cfg.seed, buffer_size=cfg.shuffle_buffer).take(limit)
            return stream

        val = split("validation", cfg.val_samples)
        train = split("train", cfg.train_samples) if need_train else None
        collate_train, collate_val = _Collator(train_tf), _Collator(val_tf)
    elif cfg.source == "imagenet_folder":
        from torchvision import datasets

        root = Path(cfg.root or "")
        for name in ("train", "val"):
            if not (root / name).is_dir():
                raise ValueError(f"Missing {root / name}: expected one directory per class")
        val = datasets.ImageFolder(root / "val", transform=val_tf)
        train = datasets.ImageFolder(root / "train", transform=train_tf) if need_train else None
        g = torch.Generator().manual_seed(cfg.seed)
        if cfg.val_samples is not None:
            val = torch.utils.data.Subset(val, torch.randperm(len(val), generator=g)[:cfg.val_samples].tolist())
        if train is not None and cfg.train_samples is not None:
            train = torch.utils.data.Subset(
                train, torch.randperm(len(train), generator=g)[:cfg.train_samples].tolist())
    elif cfg.source == "cifar100":
        from torchvision import datasets

        root = Path(cfg.root or "")
        if not (root / "cifar-100-python").is_dir():
            raise ValueError(f"Missing {root / 'cifar-100-python'}: set root to the CIFAR-100 folder")
        perm = torch.randperm(50_000, generator=torch.Generator().manual_seed(cfg.split_seed)).tolist()
        val_idx, train_idx = perm[:cfg.holdout], perm[cfg.holdout:]
        g = torch.Generator().manual_seed(cfg.seed)
        if cfg.val_samples is not None:
            val_idx = [val_idx[i] for i in torch.randperm(len(val_idx), generator=g)[:cfg.val_samples]]
        if cfg.train_samples is not None:
            train_idx = [train_idx[i] for i in torch.randperm(len(train_idx), generator=g)[:cfg.train_samples]]
        val = torch.utils.data.Subset(datasets.CIFAR100(root, train=True, transform=val_tf), val_idx)
        train = (torch.utils.data.Subset(datasets.CIFAR100(root, train=True, transform=train_tf), train_idx)
                 if need_train else None)
    else:
        raise ValueError(f"Unknown data source {cfg.source!r}")

    def loader(data, collate, shuffle):
        if data is None:
            return None
        return DataLoader(
            data, batch_size=cfg.batch_size, collate_fn=collate,
            shuffle=shuffle and not isinstance(data, IterableDataset),
            num_workers=cfg.workers, pin_memory=torch.cuda.is_available(),
            persistent_workers=cfg.workers > 0,
            generator=torch.Generator().manual_seed(cfg.seed),
        )

    return loader(train, collate_train, True), loader(val, collate_val, False)


# ---- Model statistics -----------------------------------------------------------

def im2col_summary(model, input_shape=(1, 3, 224, 224)) -> list[dict]:
    """Per-conv im2col product sizes X'[M,K] @ W'[K,C] for one input image."""
    rows = []
    for name, conv, in_shape, _ in conv_layers(model, input_shape):
        m, k, c = matrix_shape(conv, in_shape)
        rows.append({"layer": name, "in_channels": conv.in_channels,
                     "out_channels": conv.out_channels, "M": m, "K": k, "C": c})
    return rows


def model_stats(model, input_shape=(1, 3, 224, 224)) -> dict:
    layers = im2col_summary(model, input_shape)
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "conv_channels": [r["out_channels"] for r in layers],
            "im2col_K_total": sum(r["K"] for r in layers),
            "im2col_weight_elements": sum(r["K"] * r["C"] for r in layers)}


# ---- Run bookkeeping --------------------------------------------------------------

@dataclass
class FinetuneConfig:
    epochs: int = 1           # 0 evaluates pruning without recovery training.
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 1e-4
    accumulation_steps: int = 4   # Optimizer batch = batch_size * accumulation_steps.


@dataclass
class RunLog:
    """results.json / results.csv for one run directory; reruns skip finished experiments."""
    method: str
    name: str
    settings: dict = field(default_factory=dict)
    baseline: dict | None = None
    rows: list = field(default_factory=list)

    @property
    def dir(self) -> Path:
        return RUNS_ROOT / self.method / self.name

    @classmethod
    def open(cls, method: str, name: str, settings: dict) -> "RunLog":
        """Open (or start) a run. Refuses to mix results made with other settings."""
        log = cls(method, name, settings)
        path = log.dir / "results.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["settings"] != json.loads(json.dumps(settings)):
                raise ValueError(f"{log.dir} was made with different settings; "
                                 "use a new run name or delete that directory")
            log.baseline, log.rows = saved["baseline"], saved["rows"]
        return log

    def done(self, experiment: str) -> bool:
        return any(r["experiment"] == experiment for r in self.rows) and \
            (self.dir / experiment / "model.pt").exists()

    def add(self, row: dict):
        self.rows = [r for r in self.rows if r["experiment"] != row["experiment"]] + [row]
        self.save()

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "results.json").write_text(json.dumps(
            {"settings": self.settings, "baseline": self.baseline, "rows": self.rows},
            indent=2) + "\n")
        flat = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))}
                for r in ([{"experiment": "baseline", **self.baseline}] if self.baseline else [])
                + self.rows]
        if flat:
            fields = list(dict.fromkeys(k for r in flat for k in r))
            with (self.dir / "results.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(flat)

    def table(self):
        """Results as a pandas DataFrame (baseline first) for display."""
        import pandas as pd

        cols = ["experiment", "parameters", "im2col_K_total", "pruned_top1",
                "top1", "top5", "loss", "top1_change_pp", "minutes"]
        rows = ([{"experiment": "baseline", **self.baseline}] if self.baseline else []) + self.rows
        frame = pd.DataFrame(rows)
        return frame[[c for c in cols if c in frame.columns]]


def evaluate_baseline(log: RunLog, pruner, val_loader, input_shape=(1, 3, 224, 224),
                      progress: bool = True):
    """Evaluate the pruner's unpruned model once per run (cached in results.json)."""
    if log.baseline is None:
        metrics = pruner.evaluate(val_loader, pruner.model, progress=progress)
        log.baseline = {**metrics, **model_stats(pruner.model, input_shape), "top1_change_pp": 0.0}
        log.save()
    return log.baseline


def run_sweep(log: RunLog, experiments: dict, make_pruner, configure, train_loader, val_loader,
              finetune: FinetuneConfig, arch: str = "vgg16", seed: int = 0,
              input_shape=(1, 3, 224, 224), progress: bool = True, extra_metrics=None):
    """Prune, evaluate, fine-tune, evaluate and save each experiment.

    experiments: {name: spec} where spec is a JSON-able dict.
    make_pruner(): a fresh pruner wrapping the (unchanged) baseline model.
    configure(pruner, spec): apply one spec, e.g. set the pruning ratios.
    extra_metrics(pruner, model) -> dict: optional extra columns for each row
    (e.g. HE ciphertext counts), computed after fine-tuning; also saved in the
    checkpoint's metadata.
    Finished experiments (row in results.json and model.pt on disk) are skipped,
    so an interrupted sweep can be resumed by running the cell again.
    """
    if log.baseline is None:
        raise RuntimeError("Call evaluate_baseline first")
    for name, spec in experiments.items():
        if log.done(name):
            print(f"[{name}] already done, skipping")
            continue
        print(f"[{name}] {spec}", flush=True)
        start = time.time()
        seed_everything(seed)
        pruner = make_pruner()
        configure(pruner, spec)
        model = pruner.prune()
        pruned = pruner.evaluate(val_loader, progress=progress)
        print(f"[{name}] after pruning: top1={pruned['top1']:.2f}%", flush=True)
        history, final = [], pruned
        if finetune.epochs and train_loader is not None:
            history = pruner.finetune(
                train_loader, epochs=finetune.epochs, lr=finetune.lr, momentum=finetune.momentum,
                weight_decay=finetune.weight_decay, accumulation_steps=finetune.accumulation_steps,
                val_loader=val_loader, progress=progress)
            final = history[-1]["val"]
            print(f"[{name}] after fine-tuning: top1={final['top1']:.2f}%", flush=True)

        ratios = pruner.get_pruning_ratios() if hasattr(pruner, "get_pruning_ratios") else None
        row = {"experiment": name, "spec": spec, "ratios": ratios,
               **final, **model_stats(model, input_shape),
               "pruned_top1": pruned["top1"], "pruned_top5": pruned["top5"],
               "pruned_loss": pruned["loss"],
               "top1_change_pp": final["top1"] - log.baseline["top1"],
               "history": history}
        extra = extra_metrics(pruner, model) if extra_metrics is not None else {}
        row.update(extra)
        row["minutes"] = round((time.time() - start) / 60, 2)
        save_pruned(log.dir / name / "model.pt", model, arch=arch,
                    pruner=type(pruner).__name__, spec=spec, ratios=ratios,
                    finetune=asdict(finetune), metrics=final, pruned_metrics=pruned, **extra)
        log.add(row)
        print(f"[{name}] saved to {log.dir / name / 'model.pt'} "
              f"({row['minutes']} min)", flush=True)
        del pruner, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return log
