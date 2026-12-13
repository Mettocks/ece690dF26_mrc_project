"""Input sources for the demo notebook: each returns one image ready for the client.

A source is a function ``source(spec, **options) -> DemoInput``. ``spec`` is
the export's image settings (``{"size", "mean", "std"}`` from the client
folder's manifest), so the source knows the model's input size and
normalization. Register new sources in SOURCES; the notebook's dropdown is
built from it. The camera source is the stub to fill in later: grab a frame
as uint8 HWC and hand it to ``from_frame``.

NumPy only (Pillow is used for decoding and resizing when it is installed).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CIFAR100_CLASSES = (
    "apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus "
    "butterfly camel can castle caterpillar cattle chair chimpanzee clock cloud cockroach couch "
    "crab crocodile cup dinosaur dolphin elephant flatfish forest fox girl hamster house kangaroo "
    "keyboard lamp lawn_mower leopard lion lizard lobster man maple_tree motorcycle mountain mouse "
    "mushroom oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree plain plate poppy "
    "porcupine possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper "
    "snail snake spider squirrel streetcar sunflower sweet_pepper table tank telephone television "
    "tiger tractor train trout tulip turtle wardrobe whale willow_tree wolf woman worm").split()


def class_name(index: int, num_classes: int | None = None) -> str:
    if (num_classes in (None, 100)) and 0 <= index < 100:
        return CIFAR100_CLASSES[index]
    return f"class {index}"


@dataclass
class DemoInput:
    tensor: np.ndarray            # normalized float32 [1, 3, H, W], what the client encrypts
    display: np.ndarray           # uint8 [h, w, 3], what the notebook shows
    description: str = ""
    label: int | None = None      # ground-truth class, when known
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Preprocessing (the benchmark's eval transform: Resize(size*256/224), CenterCrop(size))
# ---------------------------------------------------------------------------

def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
    try:
        from PIL import Image
        return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
    except ImportError:          # plain NumPy bilinear
        H, W = img.shape[:2]
        ys = np.clip((np.arange(h) + 0.5) * H / h - 0.5, 0, H - 1)
        xs = np.clip((np.arange(w) + 0.5) * W / w - 0.5, 0, W - 1)
        y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
        y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
        fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
        f = img.astype(np.float32)
        top = f[y0][:, x0] * (1 - fx) + f[y0][:, x1] * fx
        bot = f[y1][:, x0] * (1 - fx) + f[y1][:, x1] * fx
        return np.clip(top * (1 - fy) + bot * fy + 0.5, 0, 255).astype(np.uint8)


def preprocess(frame: np.ndarray, size: int) -> np.ndarray:
    """uint8 HWC of any size -> uint8 HWC size x size (short side resize, center crop)."""
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=2)
    frame = frame[..., :3]
    H, W = frame.shape[:2]
    short = round(size * 256 / 224)
    if H <= W:
        h, w = short, max(short, round(W * short / H))
    else:
        h, w = max(short, round(H * short / W)), short
    frame = _resize(np.ascontiguousarray(frame, dtype=np.uint8), h, w)
    top, left = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(frame[top:top + size, left:left + size])


def normalize(frame_u8: np.ndarray, spec: dict) -> np.ndarray:
    x = frame_u8.astype(np.float32) / np.float32(255)
    x = (x - np.asarray(spec["mean"], np.float32)) / np.asarray(spec["std"], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def denormalize(x: np.ndarray, spec: dict) -> np.ndarray:
    """normalized [1, 3, H, W] or [3, H, W] -> uint8 HWC for display."""
    x = np.asarray(x, np.float32).reshape(-1, *x.shape[-3:])[0].transpose(1, 2, 0)
    x = x * np.asarray(spec["std"], np.float32) + np.asarray(spec["mean"], np.float32)
    return np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)


def from_frame(frame: np.ndarray, spec: dict, description: str = "", label=None) -> DemoInput:
    """Any uint8 HWC frame (file, camera, ...) -> DemoInput. Shows the original frame."""
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=2)
    frame = np.ascontiguousarray(frame[..., :3].astype(np.uint8))
    crop = preprocess(frame, int(spec["size"]))
    return DemoInput(normalize(crop, spec), frame, description, label)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def random_source(spec: dict, seed: int | None = None, **_) -> DemoInput:
    """Uniform random pixels at the model's input size."""
    rng = np.random.default_rng(seed)
    size = int(spec["size"])
    frame = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    return DemoInput(normalize(frame, spec), frame,
                     f"random noise {size}x{size}" + (f" (seed {seed})" if seed is not None else ""))


def export_sample_source(spec: dict, export_dir=None, index: int = 0, **_) -> DemoInput:
    """One of the test images deploy/export_client.py saved next to the client folder."""
    export_dir = Path(export_dir)
    images = np.load(export_dir / "images.npy", mmap_mode="r", allow_pickle=False)
    index = int(index) % len(images)
    x = np.array(images[index:index + 1], dtype=np.float32)
    label = None
    if (export_dir / "labels.npy").exists():
        label = int(np.load(export_dir / "labels.npy")[index])
        label = None if label < 0 else label
    return DemoInput(x, denormalize(x, spec), f"export sample {index} of {len(images)}", label)


def _cifar_meta_names(path: Path):
    meta = path.parent / "meta"
    if meta.exists():
        with open(meta, "rb") as f:
            m = pickle.load(f, encoding="latin1")
        return m.get("fine_label_names")
    return None


def file_source(spec: dict, path=None, index: int = 0, **_) -> DemoInput:
    """An image file, a .npy, or one image out of a CIFAR-100 python batch.

    - .png / .jpg / ... : decoded with Pillow
    - .npy : uint8 [H, W, 3] (or [N, H, W, 3], use index), or normalized float32
      [1, 3, H, W] at the model's size (used as is)
    - CIFAR-100 python files (``cifar-100-python/test`` or ``train``): image
      ``index``, with its label
    """
    if not path:
        raise ValueError("set the image path")
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
        if a.dtype != np.uint8:
            a = a.astype(np.float32).reshape(-1, *a.shape[-3:])
            x = a[int(index) % len(a)][None]
            return DemoInput(x, denormalize(x, spec), f"{path.name}[{index}]")
        if a.ndim == 4:
            a = a[int(index) % len(a)]
        return from_frame(a, spec, f"{path.name}")
    if path.suffix == "" and path.name in ("test", "train"):   # CIFAR python pickle
        with open(path, "rb") as f:
            batch = pickle.load(f, encoding="latin1")
        data = batch["data"]
        index = int(index) % len(data)
        frame = np.asarray(data[index], np.uint8).reshape(3, 32, 32).transpose(1, 2, 0)
        label = int(batch.get("fine_labels", batch.get("labels"))[index])
        names = _cifar_meta_names(path)
        desc = f"CIFAR-100 {path.name} #{index}"
        inp = from_frame(frame, spec, desc, label)
        if names:
            inp.extra["label_name"] = names[label]
        return inp
    from PIL import Image
    frame = np.asarray(Image.open(path).convert("RGB"))
    return from_frame(frame, spec, path.name)


def camera_source(spec: dict, **_) -> DemoInput:
    """Placeholder: capture a frame and return from_frame(frame, spec, "camera")."""
    raise NotImplementedError("camera capture is not wired up yet: grab a uint8 HWC frame "
                              "(e.g. cv2.VideoCapture(0).read()) and return from_frame(frame, spec)")


SOURCES = {
    "Random noise": random_source,
    "Export sample (images.npy)": export_sample_source,
    "Image file / CIFAR-100": file_source,
    "Camera (not yet)": camera_source,
}


# ---------------------------------------------------------------------------
# Display helper: uint8 HWC -> PNG bytes without Pillow
# ---------------------------------------------------------------------------

def to_png(img: np.ndarray, min_side: int = 256) -> bytes:
    """PNG bytes for ipywidgets.Image. Small images are scaled up (nearest) to min_side."""
    import struct
    import zlib
    img = np.ascontiguousarray(np.asarray(img, np.uint8)[..., :3])
    k = max(1, -(-min_side // min(img.shape[:2])))
    if k > 1:
        img = img.repeat(k, axis=0).repeat(k, axis=1)
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
