"""Emulated instrument: labeled multi-class spectral signals.

This is the honest emulated source for the signal-classification demo. The real
instrument (an FTICR mass spectrometer or microscope) is not available, so we
emulate one that produces data with a *learnable, labelable structure* — which
is exactly what a known synthetic source legitimately provides: ground-truth
labels for free. "Emulated in source, real in effect": the pipeline, the
training, and the measured accuracy are all real; only the signal origin is
synthetic.

Each sample is a 1-D spectrum of `width` channels: a small number of Gaussian
"peaks" at class-characteristic positions, plus additive noise and small
per-sample jitter in peak position/height so the classes are separable but not
trivially so. This mimics distinct molecular signatures a classifier must learn
to tell apart.

The output RawPackets feed the SAME edge reduce -> WAN -> S3 path already built;
the only addition is that each run now carries a ground-truth class label so the
curation stage can build a labeled dataset.
"""

from __future__ import annotations

import numpy as np

try:
    from edge.reduce import RawPacket
except ModuleNotFoundError:  # pragma: no cover
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.reduce import RawPacket

# Class-characteristic peak positions (as fractions of the spectrum width).
# Each class is a distinct "molecular signature" — a set of peak locations.
CLASS_SIGNATURES: dict[int, list[float]] = {
    0: [0.10, 0.18],          # signature A — low band, 2 close peaks
    1: [0.38, 0.50, 0.62],    # signature B — mid band, 3 peaks
    2: [0.80, 0.90],          # signature C — high band, 2 peaks
    3: [0.15, 0.50, 0.85],    # signature D — spread across all three bands
}
NUM_CLASSES = len(CLASS_SIGNATURES)

# Closed loop (docs/CLOSED_LOOP_CONTRACT.md): a compound the edge has never
# seen. Class id 4. Defined here so the emulator can inject it, but NOT part of
# the initial known set (CLASS_SIGNATURES / NUM_CLASSES stay at 4 classes).
NOVEL_SIGNATURES: dict[int, list[float]] = {
    4: [0.27, 0.66, 0.72],    # novel-1 — peaks between the known bands
}
ALL_SIGNATURES: dict[int, list[float]] = {**CLASS_SIGNATURES, **NOVEL_SIGNATURES}


def _gaussian(x: np.ndarray, center: float, width_frac: float, height: float) -> np.ndarray:
    sigma = max(width_frac, 1e-3)
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def make_spectrum(
    label: int, width: int, rng: np.random.Generator, noise: float = 0.15,
    signatures: dict[int, list[float]] | None = None,
) -> np.ndarray:
    """One spectrum (float32, shape (width,)) for the given class label.

    ``signatures`` (class id -> peak positions) defaults to ALL_SIGNATURES; pass
    another table (e.g. DatasetSpec.all_signatures) to emulate another dataset.
    """
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    spectrum = np.zeros(width, dtype=np.float32)
    for center in (ALL_SIGNATURES if signatures is None else signatures)[label]:
        jitter = rng.normal(0.0, 0.01)              # small position jitter
        height = 1.0 + rng.normal(0.0, 0.1)         # small height jitter
        spectrum += _gaussian(x, center + jitter, 0.02, height)
    spectrum += rng.normal(0.0, noise, width).astype(np.float32)
    return spectrum.astype(np.float32)


def labeled_window(
    start_seq: int, count: int, width: int, label: int, rng: np.random.Generator,
    signatures: dict[int, list[float]] | None = None,
) -> tuple[list[RawPacket], int]:
    """A window of `count` spectra, all of one class. Returns (packets, label).

    All spectra in a window share a class so the window-level manifest can carry
    one ground-truth label — the unit the curation stage labels on.
    """
    packets = [
        RawPacket(seq=start_seq + i,
                  samples=make_spectrum(label, width, rng, signatures=signatures))
        for i in range(count)
    ]
    return packets, label


def emit_run(
    windows: int, packets_per_window: int, width: int, seed: int = 0
):
    """Yield (packets, label) windows with balanced, shuffled class labels.

    This is the emulated instrument's output stream. Labels are round-robin over
    the classes so the dataset is balanced, with a fixed seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    labels = [w % NUM_CLASSES for w in range(windows)]
    rng.shuffle(labels)
    for w in range(windows):
        yield labeled_window(w * packets_per_window, packets_per_window, width, labels[w], rng)


def closed_loop_labels(
    windows: int, novel_fraction: float = 0.25, seed: int = 0,
    known_classes: list[int] | None = None, novel_class: int = 4,
) -> list[int]:
    """Window labels for a closed-loop run: known classes plus a novel fraction.

    Deterministic for a seed, so run 1 and run 2 replay the same stream and an
    out-of-process emitter and the edge agree on ground truth.
    """
    known = list(known_classes) if known_classes is not None else sorted(CLASS_SIGNATURES)
    n_novel = int(round(windows * novel_fraction))
    labels = [novel_class] * n_novel + [known[i % len(known)] for i in range(windows - n_novel)]
    np.random.default_rng(seed).shuffle(labels)
    return [int(x) for x in labels]


def emit_closed_loop_run(
    windows: int, packets_per_window: int = 32, width: int = 512, seed: int = 0,
    novel_fraction: float = 0.25, known_classes: list[int] | None = None,
    novel_class: int = 4, signatures: dict[int, list[float]] | None = None,
):
    """Yield (packets, label) windows mixing known and novel classes.

    Same output shape as :func:`emit_run`. Spectra are synthetic. ``signatures``
    swaps in another peak table (see instrument/dataset_spec.py).
    """
    labels = closed_loop_labels(windows, novel_fraction, seed, known_classes, novel_class)
    rng = np.random.default_rng(seed + 1)
    for w, label in enumerate(labels):
        yield labeled_window(w * packets_per_window, packets_per_window, width, label, rng,
                             signatures=signatures)
