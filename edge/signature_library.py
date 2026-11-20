"""Edge signature library + model bundle handling (docs/CLOSED_LOOP_CONTRACT.md).

The edge gate has two parts:

1. A signature library: one prototype spectrum per known class. A spectrum is
   "unknown" when its max cosine similarity to every prototype (both smoothed)
   is below ``similarity_threshold``. A window is a "near_miss" when its mean
   spectrum falls below its class's calibrated ``window_similarity_floor``.
2. A SpectralCNN (pipeline/model.py) whose softmax confidence gates the rest.

Both arrive together in one model bundle:

    bundle.bin = pack_blob(meta, torch_state_dict_bytes)

The numpy parts (smoothing, similarity, bundle parsing) do not import torch, so
the library is usable on a host without torch. Model loading imports torch lazily.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time

import numpy as np

try:
    from edge.protocol import ProtocolError, pack_blob, unpack_blob
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.protocol import ProtocolError, pack_blob, unpack_blob

SMOOTH_KERNEL = 9
DEFAULT_SIMILARITY_THRESHOLD = 0.80
DEFAULT_CONFIDENCE_GATE = 0.90
# Near-miss check: a window's mean spectrum must stay within K standard
# deviations of its class's held-out window-mean similarity (bundle meta
# "window_similarity_floor"). Bundles without the key skip the check.
DEFAULT_WINDOW_FLOOR_K = 6.0
MIN_CALIBRATION_ROWS = 8
REQUIRED_META = ("model_id", "num_classes", "width", "signature_library")


class BundleError(Exception):
    """A model bundle is malformed or fails verification."""


def smooth(x: np.ndarray, k: int = SMOOTH_KERNEL) -> np.ndarray:
    """Moving-average smoothing along the last axis (same length out)."""
    x = np.asarray(x, dtype=np.float32)
    if k <= 1:
        return x
    kernel = np.ones(k, dtype=np.float32) / k
    if x.ndim == 1:
        return np.convolve(x, kernel, mode="same").astype(np.float32)
    return np.stack([np.convolve(row, kernel, mode="same") for row in x]).astype(np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def clean_prototype(peaks: list[float], width: int) -> np.ndarray:
    """Noise-free template for a set of peak positions (same shape as the emulator)."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    proto = np.zeros(width, dtype=np.float32)
    for c in peaks:
        proto += np.exp(-0.5 * ((x - c) / 0.02) ** 2).astype(np.float32)
    return proto


class SignatureLibrary:
    """Prototype spectra per class, compared by cosine similarity after smoothing."""

    def __init__(self, prototypes: dict[int, np.ndarray], names: dict[int, str],
                 smooth_kernel: int = SMOOTH_KERNEL):
        if not prototypes:
            raise BundleError("signature library is empty")
        self.class_ids = sorted(int(k) for k in prototypes)
        self.names = {int(k): v for k, v in names.items()}
        self.smooth_kernel = int(smooth_kernel)
        try:
            mat = np.stack([np.asarray(prototypes[c], dtype=np.float32)
                            for c in self.class_ids])
        except ValueError as exc:
            raise BundleError(f"signature library prototypes differ in length: {exc}") from exc
        self._protos = _unit(smooth(mat, self.smooth_kernel))

    @property
    def width(self) -> int:
        return int(self._protos.shape[1])

    @classmethod
    def from_meta(cls, lib: dict, smooth_kernel: int = SMOOTH_KERNEL) -> "SignatureLibrary":
        protos, names = {}, {}
        for k, v in lib.items():
            protos[int(k)] = np.asarray(v["prototype"], dtype=np.float32)
            names[int(k)] = v.get("name", f"class-{k}")
        return cls(protos, names, smooth_kernel)

    @classmethod
    def from_signatures(cls, signatures: dict[int, list[float]], width: int,
                        names: dict[int, str] | None = None) -> "SignatureLibrary":
        names = names or {c: f"class-{c}" for c in signatures}
        return cls({c: clean_prototype(p, width) for c, p in signatures.items()}, names)

    def to_meta(self) -> dict:
        # The unit-norm smoothed prototype is itself a valid prototype.
        return {str(c): {"name": self.names.get(c, f"class-{c}"),
                         "prototype": [round(float(v), 6) for v in self._protos[i]]}
                for i, c in enumerate(self.class_ids)}

    def max_similarity(self, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (max cosine similarity, best class id) per spectrum."""
        s = _unit(smooth(np.atleast_2d(spectra), self.smooth_kernel))
        sims = s @ self._protos.T
        best = np.argmax(sims, axis=1)
        return sims[np.arange(len(s)), best], np.asarray(self.class_ids)[best]

    def window_similarity(self, spectra: np.ndarray) -> tuple[float, int]:
        """(cosine similarity, best class id) of the window's MEAN spectrum.

        Averaging a window cancels most per-spectrum noise and peak jitter, so a
        compound whose peaks sit slightly off a known one is far easier to see in
        the mean than in any single spectrum (see calibrate_window_floors).
        """
        mean = np.asarray(spectra, dtype=np.float32).mean(axis=0, keepdims=True)
        sim, cls = self.max_similarity(mean)
        return float(sim[0]), int(cls[0])

    def similarity_to(self, spectra: np.ndarray, class_id: int) -> np.ndarray:
        """Cosine similarity of each spectrum to one class's prototype."""
        s = _unit(smooth(np.atleast_2d(spectra), self.smooth_kernel))
        return s @ self._protos[self.class_ids.index(int(class_id))]


def calibrate_window_floors(library: SignatureLibrary, x: np.ndarray, y: np.ndarray,
                            window: int = 32, n_windows: int = 200,
                            k: float = DEFAULT_WINDOW_FLOOR_K, seed: int = 0) -> dict[str, float]:
    """Per-class floor on window-mean similarity: mean - k * std over held-out windows.

    For each class with at least MIN_CALIBRATION_ROWS labeled spectra in (x, y),
    draw n_windows windows of `window` spectra (with replacement), take each
    window's mean spectrum and its similarity to that class's own prototype. A
    window decided as this class whose mean falls below the floor is a near
    miss: close to the class spectrum by spectrum, but off as a whole. Pass
    held-out data (not the rows the prototypes were averaged from), or the floor
    is set too tight. Classes with too few rows get no floor (no check). The
    prototypes must be mean spectra of measured (noisy, jittered) data, as the
    outer loop builds them: a noise-free template is sharper than any window
    mean, and the floor it gives does not separate near misses.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y)
    floors: dict[str, float] = {}
    for c in library.class_ids:
        rows = x[y == c]
        if len(rows) < MIN_CALIBRATION_ROWS:
            continue
        idx = rng.integers(0, len(rows), size=(n_windows, window))
        sims = library.similarity_to(rows[idx].mean(axis=1), c)
        floors[str(c)] = round(float(sims.mean() - k * sims.std()), 4)
    return floors


# --- bundle -----------------------------------------------------------------

def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundle(meta: dict, state_bytes: bytes) -> bytes:
    for k in REQUIRED_META:
        if k not in meta:
            raise BundleError(f"bundle meta missing {k!r}")
    return pack_blob(meta, state_bytes)


def parse_bundle(bundle: bytes) -> tuple[dict, bytes]:
    """Split a bundle into (meta, state_dict bytes) and validate the meta."""
    try:
        meta, body = unpack_blob(bundle)
    except ProtocolError as exc:
        raise BundleError(f"malformed bundle: {exc}") from exc
    for k in REQUIRED_META:
        if k not in meta:
            raise BundleError(f"bundle meta missing {k!r}")
    if not body:
        raise BundleError("bundle has no weights")
    lib = SignatureLibrary.from_meta(meta["signature_library"])  # validates shape
    if lib.width != int(meta["width"]):
        raise BundleError(f"signature library prototypes have {lib.width} bins but the "
                          f"bundle declares width {meta['width']}")
    return meta, body


def build_spectral_cnn(num_classes: int, width: int, channels: int = 32, pool_bins: int = 1):
    """SpectralCNN from pipeline/model.py, optionally with positional pooling.

    pipeline/model.py ends in AdaptiveAvgPool1d(1): a global average that throws
    away WHERE peaks are. Classes that differ only in peak position (signature A
    vs C: two peaks each) are then indistinguishable (measured: 50% on A-vs-C).
    ``pool_bins > 1`` keeps a coarse position axis (AdaptiveAvgPool1d(bins)) and
    widens the linear head to match. Bundles declare it as meta["pool_bins"];
    absent means 1, the unmodified SpectralCNN.
    """
    import torch.nn as nn

    from pipeline.model import SpectralCNN

    model = SpectralCNN(num_classes=num_classes, width=width, channels=channels)
    if pool_bins > 1:
        model.features[-1] = nn.AdaptiveAvgPool1d(pool_bins)
        model.head[-1] = nn.Linear(channels * 2 * pool_bins, num_classes)
    return model


def load_model(meta: dict, state_bytes: bytes, device: str = "cpu"):
    """Instantiate the bundle's SpectralCNN and load its weights (torch lazily)."""
    import torch

    model = build_spectral_cnn(int(meta["num_classes"]), int(meta["width"]),
                               int(meta.get("channels", 32)), int(meta.get("pool_bins", 1)))
    # weights_only=True loads tensors only (no arbitrary pickle objects), and the bundle's
    # sha256 is verified against the published manifest before this is called.
    state = torch.load(io.BytesIO(state_bytes), map_location=device, weights_only=True)  # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
    model.load_state_dict(state)
    return model.to(device).eval()


# --- model dir (the applied bundle on the edge) ------------------------------

BUNDLE_FILE = "bundle.bin"
CURRENT_FILE = "current.json"


def read_current(model_dir: str) -> tuple[dict, bytes] | None:
    """Return (current.json, bundle bytes) or None if no verified bundle is applied."""
    cur_path = os.path.join(model_dir, CURRENT_FILE)
    bun_path = os.path.join(model_dir, BUNDLE_FILE)
    if not (os.path.isfile(cur_path) and os.path.isfile(bun_path)):
        return None
    with open(cur_path) as f:
        cur = json.load(f)
    with open(bun_path, "rb") as f:
        data = f.read()
    if sha256_hex(data) != cur.get("sha256"):
        raise BundleError("applied bundle does not match current.json sha256")
    return cur, data


def write_current(model_dir: str, bundle: bytes, expected_sha256: str) -> dict:
    """Verify then atomically install a bundle as the applied model.

    Raises BundleError (and leaves the current bundle untouched) when the sha256
    does not match or the bundle does not parse.
    """
    actual = sha256_hex(bundle)
    if actual != expected_sha256:
        raise BundleError(f"sha256 mismatch: expected {expected_sha256}, got {actual}")
    meta, _ = parse_bundle(bundle)
    os.makedirs(model_dir, exist_ok=True)
    tmp = os.path.join(model_dir, BUNDLE_FILE + ".tmp")
    with open(tmp, "wb") as f:
        f.write(bundle)
    os.replace(tmp, os.path.join(model_dir, BUNDLE_FILE))
    cur = {"model_id": meta["model_id"], "sha256": actual, "applied": time.time()}
    tmpc = os.path.join(model_dir, CURRENT_FILE + ".tmp")
    with open(tmpc, "w") as f:
        json.dump(cur, f)
    os.replace(tmpc, os.path.join(model_dir, CURRENT_FILE))
    return cur


# --- local bootstrap (tests and smoke stand-ins only) -------------------------

def bootstrap_bundle(class_ids: list[int], width: int = 512, seed: int = 0,
                     per_class: int = 160, epochs: int = 6, model_id: str | None = None,
                     pool_bins: int = 16,
                     similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
                     confidence_gate: float = DEFAULT_CONFIDENCE_GATE,
                     signatures: dict[int, list[float]] | None = None,
                     names: dict[int, str] | None = None) -> bytes:
    """Train a SpectralCNN locally on emulator data labeled BY CONSTRUCTION.

    This is NOT the outer loop. It exists so tests (and an explicitly labeled
    smoke stand-in) have a bundle without the cloud. The real v0 bundle comes
    from cloud/outer_loop.py --bootstrap; the real run-2 bundle from Claude-
    labeled escalations.
    """
    import torch
    import torch.nn as nn

    from instrument.spectra import ALL_SIGNATURES, make_spectrum

    # signatures/names default to the shipped emulator; pass
    # DatasetSpec.all_signatures / DatasetSpec.names() for another dataset.
    signatures = ALL_SIGNATURES if signatures is None else signatures
    # CNN output index i is class id i (the contract assumes ids 0..N-1).
    if class_ids != list(range(len(class_ids))):
        raise BundleError("bootstrap class ids must be 0..N-1")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    index = {c: i for i, c in enumerate(class_ids)}
    X, y = [], []
    for c in class_ids:
        for _ in range(per_class):
            X.append(make_spectrum(c, width, rng, signatures=signatures))
            y.append(index[c])
    X = torch.tensor(np.stack(X))
    y = torch.tensor(y)
    model = build_spectral_cnn(len(class_ids), width, pool_bins=pool_bins)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    if names is None:
        names = {c: (f"signature-{'ABCD'[c]}" if c < 4 else f"novel-{c - 3}") for c in class_ids}
    else:
        names = {c: names.get(c, f"class-{c}") for c in class_ids}
    lib = SignatureLibrary.from_signatures({c: signatures[c] for c in class_ids}, width, names)
    meta = {
        "model_id": model_id or f"clf-local-{len(class_ids)}c-{seed}",
        "num_classes": len(class_ids), "width": width, "pool_bins": pool_bins,
        "class_names": {str(c): n for c, n in names.items()},
        "signature_library": lib.to_meta(),
        "similarity_threshold": similarity_threshold,
        "confidence_gate": confidence_gate,
        "trained_on": "LOCAL BOOTSTRAP: emulator data labeled by construction (not the outer loop)",
        "created": time.time(),
    }
    return build_bundle(meta, buf.getvalue())


def main(argv: list[str] | None = None) -> int:
    """Write a locally bootstrapped bundle (stand-in only; clearly labeled)."""
    import argparse

    p = argparse.ArgumentParser(description="Write a LOCAL BOOTSTRAP bundle (not the outer loop)")
    p.add_argument("--classes", type=int, default=4)
    p.add_argument("--out", required=True, help="output bundle.bin path")
    p.add_argument("--install-into", default=None, help="also apply into this --model-dir")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    b = bootstrap_bundle(list(range(a.classes)), seed=a.seed)
    with open(a.out, "wb") as f:
        f.write(b)
    if a.install_into:
        write_current(a.install_into, b, sha256_hex(b))
    print(json.dumps({"out": a.out, "sha256": sha256_hex(b), "bytes": len(b),
                      "model_id": parse_bundle(b)[0]["model_id"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
