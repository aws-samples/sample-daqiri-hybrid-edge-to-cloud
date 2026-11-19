"""Near-duplicate compounds against the CNN edge gate (offline, no AWS).

Builds the v0 bundle exactly as the closed loop does (cloud.outer_loop.bootstrap
into an in-memory store), twice: once with the window near-miss floor disabled
(--window-floor-k 0, the original two-stage gate) and once with the default
floor. Each bundle then gates windows of:

  * every known signature (should be decided locally as itself),
  * the shipped novel compound (should escalate),
  * "B with one peak shifted by delta" for each of B's three peaks: an unseen
    compound that should escalate, but that the gate may take for B.

For each case it reports how many of N windows were decided locally as the
known class, how many escalated and why, mean max cosine similarity, mean CNN
confidence and how many spectra fell below the confidence gate.

Without the floor, the CNN confidence gate never fires on this data, every
escalation comes from the per-spectrum similarity threshold, and shifts of 0.03
or less pass as B. With the floor, the window's mean spectrum is compared with
its class's calibrated floor, which catches shifts the per-spectrum checks miss.

    PYTHONPATH=. python3.12 -m bench.gate_near_duplicate [--windows 20] [--out file.json]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace

import numpy as np

from cloud import outer_loop
from edge.edge_loop import EdgeGate
from instrument.spectra import ALL_SIGNATURES, CLASS_SIGNATURES, make_spectrum
from workflow.workflow import MemStore

WIDTH, PER_WINDOW = 512, 32
DELTAS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
B = 1


def _case(gate: EdgeGate, label: int, sigs, n: int, rng, local_class: int) -> dict:
    rows = [gate.gate_window(np.stack([make_spectrum(label, WIDTH, rng, signatures=sigs)
                                       for _ in range(PER_WINDOW)])) for _ in range(n)]
    reasons = Counter(r["reason"] for r in rows if r["escalate"])
    return {
        "local_as_known": sum((not r["escalate"]) and r["predicted"] == local_class
                              for r in rows),
        "escalated": sum(r["escalate"] for r in rows),
        "escalation_reasons": dict(sorted(reasons.items())),
        "windows": n,
        "mean_similarity": round(float(np.mean([r["max_similarity"] for r in rows])), 3),
        "mean_window_similarity": (round(float(np.mean([r["window_similarity"] for r in rows])),
                                         4) if "window_similarity" in rows[0] else None),
        "mean_confidence": round(float(np.mean([r["confidence"] for r in rows])), 3),
        "spectra_below_confidence_gate": sum(r["n_low_confidence"] for r in rows),
    }


def _gate_for(floor_k: float) -> EdgeGate:
    store = MemStore()
    cfg = replace(outer_loop.DEFAULT_TRAIN, window_floor_k=floor_k)
    outer_loop.bootstrap(store, epochs=8, seed=0, device="cpu", eval_per_class=40, cfg=cfg)
    latest = json.loads(store.get_bytes("models/latest.json"))
    return EdgeGate(store.get_bytes(latest["key"]), device="cpu")


def run_mode(floor_k: float, windows: int, seed: int) -> dict:
    gate = _gate_for(floor_k)
    rng = np.random.default_rng(seed)
    out = {"model_id": gate.model_id, "window_floor_k": floor_k,
           "similarity_threshold": gate.similarity_threshold,
           "confidence_gate": gate.confidence_gate,
           "window_similarity_floor": {str(k): v for k, v in gate.window_floors.items()},
           "cases": {}}
    for c in sorted(CLASS_SIGNATURES):
        out["cases"][f"known {'ABCD'[c]}"] = _case(gate, c, None, windows, rng, c)
    out["cases"]["shipped novel compound"] = _case(gate, 4, None, windows, rng, B)
    for peak in range(len(ALL_SIGNATURES[B])):
        for d in DELTAS:
            peaks = list(ALL_SIGNATURES[B])
            peaks[peak] += d
            sigs = {**ALL_SIGNATURES, 99: peaks}
            out["cases"][f"B peak {peak} +{d:.3f}"] = _case(gate, 99, sigs, windows, rng, B)
    return out


def run(windows: int = 20, seed: int = 11,
        floor_k: float = outer_loop.WINDOW_FLOOR_K) -> dict:
    return {"windows_per_case": windows, "seed": seed,
            "modes": {"without_floor": run_mode(0.0, windows, seed),
                      "with_floor": run_mode(floor_k, windows, seed)}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--window-floor-k", type=float, default=outer_loop.WINDOW_FLOOR_K)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = run(a.windows, a.seed, a.window_floor_k)
    for mode, r in res["modes"].items():
        print(f"\n{mode}: model {r['model_id']}  floors {r['window_similarity_floor'] or 'none'}")
        print(f"{'case':26s} {'local as known':>14s} {'escalated':>10s} {'sim':>6s} "
              f"{'win sim':>8s}  reasons")
        for name, c in r["cases"].items():
            ws = f"{c['mean_window_similarity']:.4f}" if c["mean_window_similarity"] else "   -"
            print(f"{name:26s} {c['local_as_known']:>7d}/{c['windows']:<6d} "
                  f"{c['escalated']:>5d}/{c['windows']:<4d} {c['mean_similarity']:6.3f} "
                  f"{ws:>8s}  {c['escalation_reasons']}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
