"""AtomVision STEM source: a real, published, labeled image dataset.

Second data source behind the same producer seam as instrument/spectra.py.
Instead of generated 1-D spectra, it emits 2-D STEM micrographs from the NIST
AtomVision dataset (Choudhary et al., figshare article 16788268, CC BY 4.0).

The images are *simulated* STEM (made with AtomVision's STEMConv from JARVIS-DFT
2-D structures), not instrument captures. The label is the 2-D Bravais lattice
class (0-4) of each structure, computed by the dataset authors. Same honesty
framing as the spectra: synthetic-but-labeled source, real pipeline.

On-disk layout of stem_2d_image.zip (unzipped):
    train_folder/<label>/<id>.jpg     6,862 images
    test_folder/<label>/<id>.jpg      2,288 images   (authors' stratified split)

Each JPEG is a 640x480 matplotlib figure: the 256x256 simulated image is drawn
inside a white margin with no axes. `load_image` crops to that area, converts to
grayscale, resizes, and scales to [-1, 1] so int8 quantization at the edge uses
the full signed range.

Each window holds images of one class from one split, so a window maps to one
run whose manifest carries {label, split}. Packets are one image each, shuffled
within a bounded span to exercise the edge reorder step.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from edge.reduce import RawPacket
    from producer.producer import _shuffle_bounded
except ModuleNotFoundError:  # pragma: no cover
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.reduce import RawPacket
    from producer.producer import _shuffle_bounded

NUM_CLASSES = 5
SPLITS = {"train": "train_folder", "test": "test_folder"}

# Image area inside the saved 640x480 figure, measured on the dataset
# (non-white bbox rows 17-447, cols 104-535), inset a few pixels to drop the
# anti-aliased border. 424x424 square.
CROP_BOX = (108, 20, 532, 444)  # (left, top, right, bottom) for PIL

SOURCE_INFO = {
    "name": "AtomVision STEM 2-D images (stem_2d_image.zip)",
    "url": "https://figshare.com/articles/figure/AtomVision_data/16788268",
    "license": "CC BY 4.0",
    "nature": "simulated STEM images, labeled by 2-D Bravais lattice (5 classes)",
}


def load_image(path: str | Path, size: int = 64) -> np.ndarray:
    """One micrograph -> float32 (size, size) in [-1, 1]."""
    with Image.open(path) as im:
        im = im.convert("L").crop(CROP_BOX).resize((size, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
    return a / 127.5 - 1.0


def list_images(root: str | Path, split: str,
                limit_per_class: int | None = None) -> dict[int, list[Path]]:
    """{label: [paths]} for one split, sorted for reproducibility."""
    base = Path(root) / SPLITS[split]
    out: dict[int, list[Path]] = {}
    for label in range(NUM_CLASSES):
        files = sorted((base / str(label)).glob("*.jpg"))
        out[label] = files[:limit_per_class] if limit_per_class else files
    return out


def emit_runs(root: str | Path, size: int = 64, images_per_window: int = 32,
              limit_per_class: int | None = None, jitter: int = 4, seed: int = 0):
    """Yield (packets, label, split) windows across both splits.

    Every image appears exactly once. Window order is shuffled with a fixed seed.
    """
    rng = random.Random(seed)  # nosec B311 - synthetic test data, not security
    plan: list[tuple[str, int, list[Path]]] = []
    for split in SPLITS:
        for label, files in list_images(root, split, limit_per_class).items():
            for i in range(0, len(files), images_per_window):
                plan.append((split, label, files[i : i + images_per_window]))
    rng.shuffle(plan)

    seq = 0
    for split, label, files in plan:
        packets = [RawPacket(seq=seq + i, samples=load_image(f, size))
                   for i, f in enumerate(files)]
        seq += len(files)
        _shuffle_bounded(packets, jitter, rng)
        yield packets, label, split
