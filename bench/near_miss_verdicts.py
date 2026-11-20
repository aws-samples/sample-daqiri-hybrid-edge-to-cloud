"""Reasoner verdicts on near-miss windows (offline fallback, or Claude with --live).

The edge escalates a window as ``near_miss`` when its mean spectrum sits below
its class's floor (signature B with one peak shifted by about 0.01 or more).
This asks the reasoner about such windows, plus controls, and reports whether
each verdict calls the window a different compound:

  * B with one peak shifted by 0.01, 0.02, 0.03 (each of B's three peaks),
    flagged near_miss: should be is_novel=true (a different compound),
  * clean known A to D windows flagged near_miss: should match their class
    (a false-alarm near miss must not turn a known compound into a new one),
  * the shipped novel compound flagged unknown: should be is_novel=true.

The reasoner sees what the outer loop sends it: the window's mean-spectrum peak
summary, the edge reason and the known library. Never the ground truth.

    PYTHONPATH=. python3 -m bench.near_miss_verdicts [--live] [--out file.json]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from cloud import outer_loop as ol
from cloud import reasoner

SHIFTS = (0.01, 0.02, 0.03)


def _library(rng):
    """Prototypes and floors built the way the outer loop builds them (mean of
    measured spectra per class; floors calibrated on separate rows)."""
    from edge import signature_library as sl
    from instrument.spectra import make_spectrum

    def rows(c, n):
        return np.stack([make_spectrum(c, ol.WIDTH, rng) for _ in range(n)])
    lib = sl.SignatureLibrary({c: rows(c, 96).mean(axis=0) for c in ol.KNOWN_SIGNATURES},
                              {c: str(c) for c in ol.KNOWN_SIGNATURES})
    x = np.concatenate([rows(c, 96) for c in ol.KNOWN_SIGNATURES])
    y = np.repeat(sorted(ol.KNOWN_SIGNATURES), 96)
    return lib, sl.calibrate_window_floors(lib, x, y, window=ol.PACKETS_PER_WINDOW)


def _state(peaks, reason: str, rng, lib=None, floors=None) -> dict:
    spectra = np.stack([p.samples for p in ol._window(peaks, 0, rng)])
    mean = spectra.mean(axis=0)
    state = {"kind": "escalated-window", "width": ol.WIDTH,
             "spectra": ol.PACKETS_PER_WINDOW, "edge_reason": reason,
             "peaks": reasoner.peak_summary(mean)}
    if lib is not None and reason == "near_miss":  # what the edge header carries
        sim, cls = lib.window_similarity(spectra)
        state["edge_window_similarity"] = round(sim, 4)
        state["edge_window_floor"] = floors.get(str(cls))
    return state


def cases() -> list[dict]:
    out = []
    for peak in range(3):
        for d in SHIFTS:
            p = list(ol.KNOWN_SIGNATURES[1])
            p[peak] += d
            out.append({"case": f"B peak {peak} +{d:.2f}", "peaks": p, "reason": "near_miss",
                        "expect": "novel"})
    for c, p in sorted(ol.KNOWN_SIGNATURES.items()):
        out.append({"case": f"known {'ABCD'[c]} flagged near_miss", "peaks": p,
                    "reason": "near_miss", "expect": c})
    out.append({"case": "shipped novel compound", "peaks": ol.NOVEL_SIGNATURES[4],
                "reason": "unknown", "expect": "novel"})
    return out


def run(live: bool, model: str, region: str, seed: int = 5, repeats: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    lib = ol.known_library_for_prompt()
    edge_lib, floors = _library(rng)
    rows = []
    for c in cases() * repeats:
        state = _state(c["peaks"], c["reason"], rng, edge_lib, floors)
        t0 = time.perf_counter()
        v = reasoner.verdict(state, lib, live=live, model=model, region=region)
        dt = round(time.perf_counter() - t0, 3)
        got = "novel" if v["is_novel"] else v.get("matches_known_class")
        rows.append({"case": c["case"], "edge_reason": c["reason"], "expect": c["expect"],
                     "got": got, "correct": got == c["expect"], "action": v["action"],
                     "edge_window_similarity": state.get("edge_window_similarity"),
                     "edge_window_floor": state.get("edge_window_floor"),
                     "source": v["source"], "latency_s": dt, "rationale": v.get("rationale"),
                     "usage": v.get("usage"), "error": v.get("error")})
    return {"live": live, "model": model if live else None, "seed": seed, "repeats": repeats,
            "correct": sum(r["correct"] for r in rows), "cases": len(rows),
            "fallbacks": sum(r["source"] == "fallback" for r in rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--live", action="store_true", help="ask Claude on Bedrock")
    p.add_argument("--model", default=reasoner.DEFAULT_CLAUDE_MODEL)
    p.add_argument("--region", default="us-west-2")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--repeats", type=int, default=1, help="run every case this many times")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = run(a.live, a.model, a.region, a.seed, a.repeats)
    for r in res["rows"]:
        print(f"{r['case']:30s} expect {str(r['expect']):6s} got {str(r['got']):6s} "
              f"{'ok ' if r['correct'] else 'BAD'} {r['action']:26s} {r['source']} "
              f"{r['latency_s']:.2f}s")
    print(f"{res['correct']} of {res['cases']} correct; {res['fallbacks']} fallbacks")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)
    return 0 if (res["fallbacks"] == 0 or not a.live) else 3


if __name__ == "__main__":
    raise SystemExit(main())
