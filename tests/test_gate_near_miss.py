"""Window near-miss floor (edge stage 3): calibration, decisions, compatibility."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cloud import outer_loop
from edge import signature_library as sl
from edge.edge_loop import EdgeGate
from instrument.spectra import ALL_SIGNATURES, CLASS_SIGNATURES, make_spectrum
from workflow.workflow import MemStore

WIDTH, PER_WINDOW = 512, 32


def _window(label: int, rng, sigs=None) -> np.ndarray:
    return np.stack([make_spectrum(label, WIDTH, rng, signatures=sigs)
                     for _ in range(PER_WINDOW)])


def _shifted_b(delta: float) -> dict:
    peaks = list(ALL_SIGNATURES[1])
    peaks[1] += delta
    return {**ALL_SIGNATURES, 99: peaks}


def _bootstrap_gate(floor_k: float) -> EdgeGate:
    store = MemStore()
    cfg = replace(outer_loop.DEFAULT_TRAIN, window_floor_k=floor_k)
    outer_loop.bootstrap(store, epochs=4, seed=0, seed_windows_per_class=12, device="cpu",
                         eval_per_class=10, cfg=cfg)
    latest = json.loads(store.get_bytes("models/latest.json"))
    return EdgeGate(store.get_bytes(latest["key"]), device="cpu")


@pytest.fixture(scope="module")
def floor_gate() -> EdgeGate:
    return _bootstrap_gate(outer_loop.WINDOW_FLOOR_K)


@pytest.fixture(scope="module")
def no_floor_gate() -> EdgeGate:
    return _bootstrap_gate(0.0)


def _rows(c: int, n: int, rng) -> np.ndarray:
    return np.stack([make_spectrum(c, WIDTH, rng) for _ in range(n)])


def test_calibrate_window_floors_separates_known_from_shifted():
    # Prototypes as the outer loop builds them (mean training spectrum per
    # class), floors calibrated on separate held-out rows.
    rng = np.random.default_rng(0)
    lib = sl.SignatureLibrary({c: _rows(c, 64, rng).mean(axis=0) for c in CLASS_SIGNATURES},
                              {c: str(c) for c in CLASS_SIGNATURES})
    x = np.concatenate([_rows(c, 64, rng) for c in CLASS_SIGNATURES])
    y = np.repeat(sorted(CLASS_SIGNATURES), 64)
    floors = sl.calibrate_window_floors(lib, x, y, window=PER_WINDOW)
    assert set(floors) == {str(c) for c in CLASS_SIGNATURES}
    assert all(0.9 < f < 1.0 for f in floors.values())
    sim, cls = lib.window_similarity(_window(1, rng))
    assert cls == 1 and sim >= floors["1"]
    sim, cls = lib.window_similarity(_window(99, rng, _shifted_b(0.02)))
    assert cls == 1 and sim < floors["1"]


def test_calibrate_skips_classes_with_too_few_rows():
    lib = sl.SignatureLibrary.from_signatures(dict(CLASS_SIGNATURES), WIDTH)
    rng = np.random.default_rng(1)
    x = np.stack([make_spectrum(0, WIDTH, rng) for _ in range(sl.MIN_CALIBRATION_ROWS)]
                 + [make_spectrum(1, WIDTH, rng) for _ in range(sl.MIN_CALIBRATION_ROWS - 1)])
    y = np.asarray([0] * sl.MIN_CALIBRATION_ROWS + [1] * (sl.MIN_CALIBRATION_ROWS - 1))
    assert set(sl.calibrate_window_floors(lib, x, y)) == {"0"}


def test_bundle_carries_floors_and_calibration(floor_gate, no_floor_gate):
    assert set(floor_gate.window_floors) == set(CLASS_SIGNATURES)
    assert floor_gate.meta["window_floor_calibration"]["split"] == "val"
    assert no_floor_gate.window_floors == {}
    assert "window_similarity_floor" not in no_floor_gate.meta


def test_known_windows_stay_local(floor_gate):
    rng = np.random.default_rng(5)
    for c in CLASS_SIGNATURES:
        for _ in range(5):
            d = floor_gate.gate_window(_window(c, rng))
            assert not d["escalate"], (c, d)
            assert d["predicted"] == c and d["window_similarity"] >= d["window_floor"]


def test_near_miss_escalates_only_with_floor(floor_gate, no_floor_gate):
    rng = np.random.default_rng(6)
    sigs = _shifted_b(0.02)
    for _ in range(5):
        w = _window(99, rng, sigs)
        assert not no_floor_gate.gate_window(w)["escalate"]
        d = floor_gate.gate_window(w)
        assert d["escalate"] and d["reason"] == "near_miss"


def test_novel_compound_keeps_unknown_reason(floor_gate):
    d = floor_gate.gate_window(_window(4, np.random.default_rng(7)))
    assert d["escalate"] and d["reason"] == "unknown"


def test_gate_windows_matches_gate_window(floor_gate):
    rng = np.random.default_rng(8)
    windows = [_window(1, rng), _window(99, rng, _shifted_b(0.02)), _window(4, rng)]
    batched = floor_gate.gate_windows(windows)
    for w, b in zip(windows, batched):
        s = floor_gate.gate_window(w)
        for k in ("escalate", "reason", "predicted", "window_similarity", "window_floor"):
            assert s[k] == b[k], k


def test_bundle_without_floors_skips_check():
    bundle = sl.bootstrap_bundle(list(range(4)), seed=0, epochs=2, per_class=40)
    gate = EdgeGate(bundle, device="cpu")
    d = gate.gate_window(_window(1, np.random.default_rng(9)))
    assert gate.window_floors == {} and "window_similarity" not in d
