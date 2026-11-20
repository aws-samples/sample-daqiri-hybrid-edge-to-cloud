"""Recorded live run of 4 Nov 2026, read from the result files in the repo.

Sources (all under data/results/):
  closed_loop_live/{r1,r2,d1,d2}-*_summary.json   edge run summaries from the Spark
  closed_loop_live/RESULTS.md                      outer-loop numbers (the cycle
                                                   summaries live in S3, not the repo)
  decider_spark/decider_heldout_seed7_gate0448.json  per-window Decider rows
  decider_spark/RESULTS.md                         gate calibration margin
  spark/sw_loopback_reorder_seq_1024.log           DAQIRI reorder benchmark
  demo_1793797453/ (CNN), demo_1793797577/ (Decider)  scripts/demo.sh LIVE rehearsal,
                                                   full cycle summaries included

Two replay sources:
  "rehearsal"  the scripts/demo.sh LIVE rehearsal (default; the exact path LIVE drives)
  "first"      the first closed-loop live runs (closed_loop_live/)

Parsers fail loudly (ValueError) if a file changes shape, so a stale number
can never reach the screen silently.
"""

from __future__ import annotations

import glob
import json
import os
import re

from demo.presenter.model import (Cycle, EdgeRun, WindowRow, cycle_from_summary,
                                  rows_from_counts, stream_labels)

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(HERE, "data", "results")
LIVE = os.path.join(RESULTS, "closed_loop_live")
DECIDER = os.path.join(RESULTS, "decider_spark")
SPARK = os.path.join(RESULTS, "spark")
REPLAY_LABEL = "Recorded live run, 4 Nov 2026"
REHEARSAL = {"cnn": os.path.join(RESULTS, "demo_1793797453"),
             "decider": os.path.join(RESULTS, "demo_1793797577")}
SOURCES = ("rehearsal", "first")
# Wall-clock time of the whole scripts/demo.sh LIVE loop (bootstrap, run 1, outer
# loop, run 2), measured by the operator in the 4 Nov rehearsal above. The
# Decider path is longer mostly because of two Decider model loads (about 30 s each).
LIVE_DURATION_S = {"cnn": 106, "decider": 181}


def _json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def rehearsal_summary(gate: str, phase: int) -> dict:
    return _json(os.path.join(REHEARSAL[gate], f"run{phase}_summary.json"))


def _summary(prefix: str) -> dict:
    paths = sorted(glob.glob(os.path.join(LIVE, f"{prefix}-*_summary.json")))
    if not paths:
        raise ValueError(f"no recorded summary for {prefix} in {LIVE}")
    with open(paths[-1]) as f:
        return json.load(f)


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _need(pattern: str, text: str, what: str, flags=0) -> re.Match:
    m = re.search(pattern, text, flags)
    if not m:
        raise ValueError(f"recorded results: could not find {what}")
    return m


def decider_rows() -> list[dict]:
    with open(os.path.join(DECIDER, "decider_heldout_seed7_gate0448.json")) as f:
        return json.load(f)["rows"]


def edge_run(gate: str, phase: int, source: str = "first") -> EdgeRun:
    prefix = {("cnn", 1): "r1", ("cnn", 2): "r2", ("decider", 1): "d1",
              ("decider", 2): "d2"}[(gate, phase)]
    s = rehearsal_summary(gate, phase) if source == "rehearsal" else _summary(prefix)
    labels = stream_labels(int(s["windows"]), 7)
    if gate == "decider" and phase == 1:
        bench = decider_rows()
        rows = [WindowRow(window=r["window"], ground_truth=r["ground_truth"],
                          decision="escalated" if r["decision"] == "escalate" else "local",
                          latency_ms=r["latency_ms"], predicted=r["choice"],
                          confidence=r["choice_confidence"], p_match=r["p_match"],
                          reason="below gate" if r["decision"] == "escalate" else None)
                for r in bench]
        esc = sum(r.decision == "escalated" for r in rows)
        if esc != s["escalated"] or len(rows) != s["windows"]:
            rows = rows_from_counts(s, labels)
            src = f"rebuilt from run {s['run_id']} per-class counts"
        else:
            src = ("per-window detail from the held-out Decider bench (same seed 7 stream, "
                   f"same 0.448 gate); counts match run {s['run_id']}")
    else:
        rows = rows_from_counts(s, labels)
        src = (f"run {s['run_id']} per-class counts, laid out in the seed 7 stream order; "
               "latency p50 / p95 / max from the summary")
    return EdgeRun(gate=gate, phase=phase, summary=s, rows=rows, rows_source=src,
                   status="measured")


def cycle(gate: str, source: str = "first") -> Cycle:
    if source == "rehearsal":
        c = cycle_from_summary(_json(os.path.join(REHEARSAL[gate], "cycle_summary_full.json")),
                               gate, "measured")
        run2 = rehearsal_summary(gate, 2)
        if c.bundle_sha != (run2.get("pull_first") or {}).get("sha256"):
            raise ValueError(f"rehearsal {gate}: published sha256 does not match run 2 pull")
        c.bundle_sha_source = (f"published by the cycle; the edge verified the same sha256 "
                               f"when run {run2['run_id']} pulled it")
        c.source_note = os.path.relpath(REHEARSAL[gate], HERE)
        return c
    md = _read(os.path.join(LIVE, "RESULTS.md"))
    run2 = _summary("r2" if gate == "cnn" else "d2")
    if gate == "cnn":
        cid = _need(r"Outer loop \(cycle (c[\w-]+)\)", md, "CNN cycle id").group(1)
        m = _need(r"Claude verdicts correct vs ground truth \| (\d+) of (\d+) \(novel recall "
                  r"([\d.]+), precision ([\d.]+)\)", md, "CNN verdict accuracy")
        correct, scored, recall, precision = int(m[1]), int(m[2]), float(m[3]), float(m[4])
        src = _need(r"Reasoner source \| (\S+)", md, "reasoner source").group(1)
        t = _need(r"Retrain device / time \| CUDA \((\w+)\) / ([\d.]+) s, (\d+) epochs", md,
                  "CNN retrain")
        device, secs, epochs = t[1], float(t[2]), int(t[3])
        a = _need(r"Held-out test accuracy \| ([\d.]+) on (\d+) samples", md, "test accuracy")
        acc, n = float(a[1]), int(a[2])
        esc = int(_need(r"Escalations received \| (\d+)", md, "escalations")[1])
        e = _need(r"Example verdict \(window (\d+)\): peaks found at ([\d.]+), ([\d.]+), "
                  r"([\d.]+)\s+\(true ([\d.]+),\s+([\d.]+), ([\d.]+)\); is_novel (\w+); "
                  r"action (\w+)", md, "example verdict")
        example = {"window": int(e[1]), "peaks": [float(e[2]), float(e[3]), float(e[4])],
                   "true_peaks": [float(e[5]), float(e[6]), float(e[7])],
                   "is_novel": e[8] == "true", "action": e[9], "source": src}
    else:
        cid = _need(r"Outer loop between them \(cycle (c[\w-]+)\)", md, "Decider cycle").group(1)
        m = _need(r"cycle c[\w-]+\): Claude (\d+) of (\d+) correct", md, "Decider verdicts")
        correct, scored = int(m[1]), int(m[2])
        recall = precision = None
        src = _need(r"Reasoner source \| (\S+)", md, "reasoner source").group(1)
        t = _need(r"A10G retrain ([\d.]+) s, held-out test accuracy (\d+(?:\.\d+)?)", md,
                  "Decider retrain")
        device, secs, epochs, acc, n = "A10G", float(t[1]), None, float(t[2]), None
        esc, example = correct, None
    return Cycle(
        gate=gate, cycle_id=cid, escalations=esc, correct=correct, scored=scored,
        novel_recall=recall, novel_precision=precision, reasoner_source=src,
        train_seconds=secs, device=device, epochs=epochs, test_accuracy=acc, test_n=n,
        bundle_model_id=run2.get("model_id_before"),
        bundle_sha=(run2.get("pull_first") or {}).get("sha256"),
        bundle_sha_source=f"sha256 the edge verified when run {run2['run_id']} pulled it",
        example=example, status="measured",
        source_note="data/results/closed_loop_live/RESULTS.md")


def bootstrap_model_id(gate: str, source: str = "first") -> str:
    if source == "rehearsal":
        return rehearsal_summary(gate, 1)["model_id_before"]
    return _summary("r1" if gate == "cnn" else "d1")["model_id_before"]


def decider_margin() -> tuple[float, float]:
    md = _read(os.path.join(DECIDER, "RESULTS.md"))
    m = _need(r"novel confidence, ([\d.]+) and ([\d.]+)\)", md, "Decider gate margin")
    return float(m[1]), float(m[2])


def reorder_benchmark() -> dict:
    """DAQIRI software reorder over loopback on the Spark (default 10 s window)."""
    text = _read(os.path.join(SPARK, "sw_loopback_reorder_seq_1024.log"))
    m = _need(r"RX complete: packets=(\d+) bytes=(\d+) bursts=(\d+).*?timeout_batches=(\d+)",
              text, "reorder RX line")
    packets, nbytes, bursts, timeouts = int(m[1]), int(m[2]), int(m[3]), int(m[4])
    seconds = 10.0  # benchmark default duration; the log does not print it
    return {"packets": packets, "bytes": nbytes, "bursts": bursts, "timeouts": timeouts,
            "seconds": seconds, "gbps": round(nbytes * 8 / seconds / 1e9, 1)}
