"""Export a checkpoint for the torch-free deployment client (run on the GPU machine, with torch).

    python -m deploy.export_client --checkpoint models/pruned/.../model.pt \
        --data-root /path/to/cifar-100 --images 4 --out runs/deploy/chan_sens_heavy

Takes any checkpoint the benchmark takes (baseline, chan_struct, HE-PEx,
anything src.pruning.checkpoint.load_any reads) and encodes it exactly as the
benchmark does (benchmark.prepare.prepare: calibrate, quantize, drop all-zero
rows of W', build the plan). It writes:

    <out>/client/        the deployment client's model (deploy/model_format.py):
                         quantization scales, requantization multipliers, the
                         bias, the kept columns of X' (pruning), the plan, and
                         the fp32 avgpool + classifier. No conv weights.
                         Copy this folder to the board.
    <out>/server.pt      the server bundle (benchmark.bench_server / start_server)
                         with the matching compacted W'. The server must use this
                         file: client and server come from the same encoding.
    <out>/images.npy     the sample images, normalized float32 [B, 3, H, W]
    <out>/labels.npy     their labels (-1 for --data fake)
    <out>/reference.npz  the torch path's outputs for those images: "features"
                         (src.model.quantize.run_features_int, what HE must give
                         exactly), "logits" (the model's classifier on those
                         features) and "logits_fp32" (the plain fp32 model).
                         deploy.client --reference checks against it on the board.
    <out>/client.pt, images.pt
                         the same encoding for benchmark/bench_client.py, so
                         deploy/compare.py can run both clients side by side.

--classifier-dtype float16 or int8 shrinks the classifier (VGG16's first FC
layer alone is 25088 x 4096, 392 MiB in float32) at a small cost in logit
accuracy; float32 matches the torch logits to rounding.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from benchmark.prepare import MEAN, STD, checkpoint_image_size, load_images, load_model, prepare  # noqa: E402
from deploy.model_format import save_client_model  # noqa: E402
from src.model.quantize import run_features_int  # noqa: E402


def _np(v):
    return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v


def client_layers(client_bundle: dict) -> list[dict]:
    """The benchmark's client bundle layers with tensors turned into NumPy arrays."""
    layers = []
    for layer in client_bundle["layers"]:
        entry = {k: _np(v) for k, v in layer.items()}
        for key in ("bias_q", "kept_rows", "requant_multiplier", "requant_shift"):
            if entry.get(key) is not None:
                entry[key] = entry[key].astype(np.int64)
        if entry.get("output_scale") is not None:
            entry["output_scale"] = entry["output_scale"].astype(np.float32)
        layers.append(entry)
    return layers


def quantize_rows_int8(weight: np.ndarray):
    """Symmetric per-output-row int8: weight ~ w_q * scale[:, None]."""
    scale = np.abs(weight).max(axis=1) / 127
    scale[scale == 0] = 1
    w_q = np.clip(np.round(weight / scale[:, None]), -127, 127).astype(np.int8)
    return w_q, scale.astype(np.float32)


def export_head(model: nn.Module, dtype: str = "float32") -> dict:
    """model.avgpool + model.classifier as NumPy ops (Linear, ReLU; Dropout is a no-op in eval)."""
    pool = getattr(model, "avgpool", None)
    if isinstance(pool, nn.AdaptiveAvgPool2d):
        avgpool = pool.output_size
    elif pool is None or isinstance(pool, nn.Identity):
        avgpool = None
    else:
        raise NotImplementedError(f"avgpool {type(pool).__name__} is not supported")
    modules = list(model.classifier) if isinstance(model.classifier, nn.Sequential) else [model.classifier]
    ops = []
    for module in modules:
        if isinstance(module, nn.Linear):
            w = module.weight.detach().cpu().float().numpy()
            b = None if module.bias is None else module.bias.detach().cpu().float().numpy()
            if dtype == "float32":
                ops.append({"op": "linear", "weight": w, "bias": b})
            elif dtype == "float16":
                ops.append({"op": "linear", "weight": w.astype(np.float16), "bias": b})
            elif dtype == "int8":
                w_q, scale = quantize_rows_int8(w)
                ops.append({"op": "linear", "weight": w_q, "bias": b, "row_scale": scale})
            else:
                raise ValueError(f"unknown classifier dtype {dtype!r}")
        elif isinstance(module, nn.ReLU):
            ops.append({"op": "relu"})
        elif isinstance(module, (nn.Dropout, nn.Identity)):
            continue
        else:
            raise NotImplementedError(f"classifier module {type(module).__name__} is not supported")
    return {"avgpool": None if avgpool is None else tuple(_pair(avgpool)), "classifier": ops}


def _pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


@torch.no_grad()
def reference_outputs(prep: dict, x: torch.Tensor) -> dict:
    model = prep["model"].cpu().eval()
    features = run_features_int(prep["encoded"], x, simulate_he=True)
    logits = model.classifier(torch.flatten(model.avgpool(features.float()), 1))
    return {"features": features.numpy(), "logits": logits.numpy(),
            "logits_fp32": model(x).numpy()}


def export(checkpoint, out, *, name=None, data="cifar100", data_root=None, images=4,
           calib_samples=256, image_size=0, ring_dim=16384, t_bits=30, keep_zero_rows=False,
           classifier_dtype="float32", device="cpu", seed=0) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = name or Path(checkpoint).stem
    _, _, config = load_model(checkpoint)
    size = image_size or checkpoint_image_size(config)
    calib, x, labels, data_desc = load_images(data, data_root, size, calib_samples, images, seed)
    prep = prepare(name, checkpoint, calib, size, ring_dim, t_bits,
                   skip_zero_rows=not keep_zero_rows, device=device)
    model = prep["model"].cpu().eval()

    metadata = {"name": name, "checkpoint": str(checkpoint), "arch": prep["arch"],
                "ring_dim": ring_dim, "t_bits": t_bits, "keep_zero_rows": keep_zero_rows,
                "classifier_dtype": classifier_dtype, "data": data_desc,
                "counts": prep["counts"], "fits_plain_modulus": prep["fits_plain_modulus"]}
    save_client_model(out / "client", plain_modulus=prep["plain_modulus"],
                      plan=prep["client_bundle"]["plan"],
                      layers=client_layers(prep["client_bundle"]),
                      head=export_head(model, classifier_dtype),
                      image={"size": size, "mean": MEAN, "std": STD}, metadata=metadata)
    torch.save(prep["server_bundle"], out / "server.pt")
    torch.save(prep["client_bundle"], out / "client.pt")
    torch.save(x, out / "images.pt")
    np.save(out / "images.npy", x.numpy().astype(np.float32))
    np.save(out / "labels.npy", labels.numpy().astype(np.int64))
    np.savez(out / "reference.npz", labels=labels.numpy(), **reference_outputs(prep, x))
    (out / "export.json").write_text(json.dumps(metadata, indent=2, default=str))
    return {"prep": prep, "images": x, "labels": labels, "out": out}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", help="label for the model (default: checkpoint file stem)")
    parser.add_argument("--data", choices=("cifar100", "fake"), default="cifar100")
    parser.add_argument("--data-root", help="folder holding cifar-100-python/")
    parser.add_argument("--images", type=int, default=4, help="sample test images to export")
    parser.add_argument("--calib-samples", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=0, help="0: from the checkpoint config")
    parser.add_argument("--ring-dim", type=int, default=16384)
    parser.add_argument("--t-bits", type=int, default=30)
    parser.add_argument("--keep-zero-rows", action="store_true")
    parser.add_argument("--classifier-dtype", choices=("float32", "float16", "int8"),
                        default="float32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="device for calibration only")
    args = parser.parse_args(argv)
    result = export(args.checkpoint, args.out, name=args.name, data=args.data,
                    data_root=args.data_root, images=args.images, calib_samples=args.calib_samples,
                    image_size=args.image_size, ring_dim=args.ring_dim, t_bits=args.t_bits,
                    keep_zero_rows=args.keep_zero_rows, classifier_dtype=args.classifier_dtype,
                    device=args.device)
    prep = result["prep"]
    head_bytes = sum(f.stat().st_size for f in (Path(args.out) / "client" / "head").glob("*.npy"))
    print(f"exported {prep['name']}: {prep['image_size']}px, t = {prep['plain_modulus']}, "
          f"{prep['counts']['plan_input_cts']:,} input ciphertexts per image, "
          f"classifier {head_bytes / 2**20:.0f} MiB ({args.classifier_dtype}) -> {args.out}")
    if not prep["fits_plain_modulus"]:
        print("warning: the guaranteed accumulator bound exceeds t/2; results may wrap")
    return 0


if __name__ == "__main__":
    sys.exit(main())
