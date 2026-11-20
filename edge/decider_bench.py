"""Benchmark the real Strands Decider 2B as the edge triage gate.

Same task as edge/edge_loop.py's gate: for each 32-spectrum window, decide the
known compound locally or escalate the unknown one. The Decider sees a text
state (the window's detected peaks plus the known signature library) and
answers two typed questions:

  * choice  "Which library signature matches?" over the 4 known names + "none"
  * noul    "Do the peaks match a known signature within 0.03?"

Gate: decide locally only if choice != "none", choice confidence >= --gate and
P(match) >= 0.5. Otherwise escalate. Every window is scored against the
emulator's ground truth, and warm latency is measured per window (the model
load is reported separately).

Run on the DGX Spark inside daqiri:torch with the decider venv:
    HF_HOME=/work/hf /work/decider-venv/bin/python -m edge.decider_bench \
        --windows 40 --out /work/out/decider_bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from edge.decider import CHECKPOINT
from edge.signature_library import smooth
from instrument.spectra import CLASS_SIGNATURES, emit_closed_loop_run

NAMES = {0: "signature-A", 1: "signature-B", 2: "signature-C", 3: "signature-D"}


def detect_peaks(window: np.ndarray, k: int = 4, min_sep: float = 0.03) -> list[float]:
    """Peak positions (fraction of width) of one spectrum or a window's mean."""
    window = np.asarray(window, dtype=np.float32)
    mean = smooth(window.mean(axis=0) if window.ndim == 2 else window)
    width = mean.size
    order = np.argsort(mean)[::-1]
    peaks: list[float] = []
    floor = float(mean.mean() + 2.0 * mean.std())
    for idx in order:
        if mean[idx] < floor or len(peaks) >= k:
            break
        pos = idx / width
        if all(abs(pos - p) >= min_sep for p in peaks):
            peaks.append(round(float(pos), 3))
    return sorted(peaks)


DEFAULT_LIBRARY = {NAMES[c]: list(CLASS_SIGNATURES[c]) for c in sorted(CLASS_SIGNATURES)}


DEFAULT_PEAK_PHRASE = "Mass spectrum peaks at normalized m/z positions"


def build_request(peaks: list[float], library: dict[str, list[float]] | None = None,
                  peak_phrase: str = DEFAULT_PEAK_PHRASE, tolerance: float = 0.03):
    """Triage request. `library` maps signature name -> peak positions; the edge
    loop passes the library of the currently applied model bundle. `peak_phrase`
    and `tolerance` let another spectral technique reuse the same request shape."""
    from strands_decider.schema import ChoiceQuestion, NoulQuestion, SystemOneRequest

    library = library or DEFAULT_LIBRARY
    lib_text = "; ".join(f"{name} peaks {', '.join(f'{p:.2f}' for p in pk)}"
                         for name, pk in library.items())
    state = (f"{peak_phrase} "
             f"{', '.join(f'{p:.3f}' for p in peaks)}. Known library: {lib_text}.")
    criteria = {name: f"peaks near {', '.join(f'{p:.2f}' for p in pk)}"
                for name, pk in library.items()}
    criteria["none"] = "no library signature matches these peaks"
    return SystemOneRequest(state=state, questions={
        "signature": ChoiceQuestion(
            instructions="Which library signature matches these peaks? Every peak "
                         f"must be within {tolerance:g} of a signature peak.",
            criteria=criteria),
        "is_known": NoulQuestion(
            instructions="Do these peaks match one of the known library signatures "
                         f"within {tolerance:g}?"),
    })


def run(args) -> dict:
    from strands_decider.infer import load_engine

    t0 = time.perf_counter()
    engine = load_engine(args.checkpoint, device=args.device)
    load_s = time.perf_counter() - t0

    # Warm-up request, excluded from latency (kernel compile / allocator).
    engine.evaluate(build_request([0.10, 0.18]))

    rows, lat = [], []
    for w, (packets, label) in enumerate(emit_closed_loop_run(
            windows=args.windows, packets_per_window=32, width=512, seed=args.seed,
            novel_fraction=args.novel_fraction)):
        window = np.stack([p.samples for p in packets])
        peaks = detect_peaks(window)
        t = time.perf_counter()
        resp = engine.evaluate(build_request(peaks))
        ms = (time.perf_counter() - t) * 1000
        lat.append(ms)
        sig, known = resp.answers["signature"], resp.answers["is_known"]
        local = (sig.choice != "none" and sig.confidence >= args.gate
                 and known.noul >= 0.5)
        novel = label not in CLASS_SIGNATURES
        if novel:
            correct = not local
        else:
            correct = local and sig.choice == NAMES[label]
        rows.append({
            "window": w, "ground_truth": int(label), "novel": novel, "peaks": peaks,
            "choice": sig.choice, "choice_confidence": round(float(sig.confidence), 4),
            "p_match": round(float(known.noul), 4),
            "decision": "local" if local else "escalate", "correct": bool(correct),
            "latency_ms": round(ms, 1),
        })

    def frac(sel):
        sel = list(sel)
        return round(sum(r["correct"] for r in sel) / len(sel), 4) if sel else None

    known_rows = [r for r in rows if not r["novel"]]
    novel_rows = [r for r in rows if r["novel"]]
    summary = {
        "engine": "strands-decider", "checkpoint": args.checkpoint, "device": args.device,
        "gate": args.gate, "windows": len(rows), "model_load_s": round(load_s, 1),
        "latency_ms": {"p50": round(statistics.median(lat), 1),
                       "p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1),
                       "max": round(max(lat), 1)},
        "escalation_rate": round(sum(r["decision"] == "escalate" for r in rows) / len(rows), 4),
        "triage_accuracy": frac(rows),
        "known_decided_locally_correctly": frac(known_rows),
        "novel_escalated": frac(novel_rows),
        "rows": rows,
        "note": "synthetic spectra; the Decider sees detected peaks as text",
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strands Decider 2B as the edge gate")
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gate", type=float, default=0.90)
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--novel-fraction", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="decider_bench.json")
    return p


def main(argv=None) -> int:
    s = run(build_parser().parse_args(argv))
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
