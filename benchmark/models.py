"""The models the benchmark runs, and where to find them under a models root.

The checkpoints are too large for git, so they live in a local ``models/``
directory (git-ignored) with this layout:

    models/
    ├── vgg16-cifar100-fp32-pretrained/best.pt          baseline (training checkpoint)
    └── pruned/
        ├── chan_struct/cifar100_per_layer_v1/
        │   └── sens_{light,medium,heavy}/model.pt       ChanStructPruner (compacted)
        └── hepex/vgg16-cifar-100-hepex-sweep/
            └── hepex_r0.5_rows0.25.pt                   PrunePermutePackPruner (masked)
        └── hunter/cifar100_v1/
            └── {rows_10,rows_25,rows_40,joint_25_10_50}/model.pt   HunterPruner

Point the benchmark somewhere else with ``--models-root`` or the
``MODELS_ROOT`` environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_ROOT = REPO_ROOT / "models"


@dataclass(frozen=True)
class ModelEntry:
    name: str          # short label used in results
    path: str          # checkpoint, relative to the models root
    method: str        # "dense", "chan_struct", "hepex" or "hunter"
    description: str


MODELS = (
    ModelEntry("baseline_fp32", "vgg16-cifar100-fp32-pretrained/best.pt", "dense",
               "VGG16 CIFAR-100 fp32 baseline (ImageNet-pretrained, fine-tuned)"),
    ModelEntry("chan_sens_light", "pruned/chan_struct/cifar100_per_layer_v1/sens_light/model.pt",
               "chan_struct", "channel-structured pruning, light per-layer sensitivity setting"),
    ModelEntry("chan_sens_medium", "pruned/chan_struct/cifar100_per_layer_v1/sens_medium/model.pt",
               "chan_struct", "channel-structured pruning, medium per-layer sensitivity setting"),
    ModelEntry("chan_sens_heavy", "pruned/chan_struct/cifar100_per_layer_v1/sens_heavy/model.pt",
               "chan_struct", "channel-structured pruning, heavy per-layer sensitivity setting"),
    ModelEntry("hepex_r0.5_rows0.25",
               "pruned/hepex/vgg16-cifar-100-hepex-sweep/hepex_r0.5_rows0.25.pt",
               "hepex", "HE-PEx (prune, permute, pack, expand), ratio 0.5, row ratio 0.25"),
    ModelEntry("hunter_rows_10", "pruned/hunter/cifar100_v1/rows_10/model.pt",
               "hunter", "Hunter pruning, 0.10 internal (row) pruning per conv layer, first layer skipped"),
    ModelEntry("hunter_rows_25", "pruned/hunter/cifar100_v1/rows_25/model.pt",
               "hunter", "Hunter pruning, 0.25 internal (row) pruning per conv layer, first layer skipped"),
    ModelEntry("hunter_rows_40", "pruned/hunter/cifar100_v1/rows_40/model.pt",
               "hunter", "Hunter pruning, 0.40 internal (row) pruning per conv layer, first layer skipped"),
    ModelEntry("hunter_joint_25_10_50", "pruned/hunter/cifar100_v1/joint_25_10_50/model.pt",
               "hunter", "Hunter pruning, 0.25 internal + 0.10 external + 0.50 diagonal, first layer skipped"),
)


class ModelsNotFound(FileNotFoundError):
    pass


def models_root(path=None) -> Path:
    """--models-root, else $MODELS_ROOT, else <repo>/models."""
    return Path(path or os.environ.get("MODELS_ROOT") or DEFAULT_MODELS_ROOT).expanduser()


def select(names=None) -> list[ModelEntry]:
    """The registry entries to run (all of them by default), in registry order."""
    if not names:
        return list(MODELS)
    known = {m.name: m for m in MODELS}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown model(s) {unknown}; choose from {list(known)}")
    return [m for m in MODELS if m.name in names]


def resolve(entries, root) -> dict[str, Path]:
    """Map each entry to its checkpoint path; raise ModelsNotFound listing every missing file."""
    root = Path(root)
    if not root.is_dir():
        raise ModelsNotFound(
            f"models root {root} does not exist. The checkpoints are not in git: copy your "
            f"models/ directory to {DEFAULT_MODELS_ROOT}, or pass --models-root / set MODELS_ROOT.")
    paths = {e.name: root / e.path for e in entries}
    missing = [f"  {name}: {path}" for name, path in paths.items() if not path.is_file()]
    if missing:
        raise ModelsNotFound(f"missing checkpoint(s) under {root}:\n" + "\n".join(missing) +
                             "\n(run with --models NAME ... to benchmark only the ones you have)")
    return paths
