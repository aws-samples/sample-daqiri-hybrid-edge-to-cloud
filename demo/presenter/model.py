"""Normalized results the presenter shows, whatever backend produced them.

Every field is read from a run summary, a cycle summary, a verdicts file or a
result file. Nothing here invents a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

KNOWN = ("0", "1", "2", "3")
NOVEL = "4"
GATE_LABEL = {"cnn": "Signature library + CNN", "decider": "Strands Decider 2B"}


@dataclass
class WindowRow:
    window: int
    ground_truth: int | None
    decision: str  # "local" | "escalated"
    latency_ms: float | None = None
    reason: str | None = None
    predicted: int | str | None = None
    confidence: float | None = None
    p_match: float | None = None


@dataclass
class EdgeRun:
    gate: str
    phase: int
    summary: dict
    rows: list[WindowRow]
    rows_source: str
    status: str  # measured | sim

    @property
    def run_id(self) -> str:
        return self.summary.get("run_id", "?")

    @property
    def windows(self) -> int:
        return int(self.summary.get("windows") or len(self.rows))

    @property
    def escalated(self) -> int:
        return int(self.summary.get("escalated") or 0)

    @property
    def local(self) -> int:
        return int(self.summary.get("local") or 0)

    @property
    def escalation_rate(self) -> float:
        return float(self.summary.get("escalation_rate") or 0.0)

    def known(self) -> tuple[int, int]:
        pc = self.summary.get("per_class", {})
        return (sum(pc.get(k, {}).get("local_correct", 0) for k in KNOWN),
                sum(pc.get(k, {}).get("windows", 0) for k in KNOWN))

    def novel(self) -> dict:
        return self.summary.get("per_class", {}).get(NOVEL, {})

    def latency(self) -> dict:
        return self.summary.get("gate_latency_ms", {}) or {}

    def model_id(self) -> str | None:
        return self.summary.get("model_id_before")

    def pulled_sha(self) -> str | None:
        return (self.summary.get("pull_first") or {}).get("sha256")

    def rx(self) -> dict | None:
        return self.summary.get("daqiri_rx")


@dataclass
class Cycle:
    gate: str  # which gate's escalations it consumed ("cnn", "decider" or "cnn+decider")
    cycle_id: str
    escalations: int | None
    correct: int | None
    scored: int | None
    novel_recall: float | None
    novel_precision: float | None
    reasoner_source: str | None
    train_seconds: float | None
    device: str | None
    epochs: int | None
    test_accuracy: float | None
    test_n: int | None
    bundle_model_id: str | None
    bundle_sha: str | None
    bundle_sha_source: str
    example: dict | None
    status: str
    verdicts: list[dict] = field(default_factory=list)
    source_note: str = ""


def rows_from_decisions(records: list[dict]) -> list[WindowRow]:
    """edge_loop decisions.jsonl records -> rows."""
    out = []
    for r in records:
        out.append(WindowRow(
            window=int(r.get("window", len(out))),
            ground_truth=r.get("ground_truth_for_scoring"),
            decision="escalated" if r.get("decision") == "escalated" else "local",
            latency_ms=r.get("latency_ms"), reason=r.get("reason"),
            predicted=r.get("predicted"), confidence=r.get("confidence")))
    return sorted(out, key=lambda w: w.window)


def rows_from_counts(summary: dict, labels: list[int]) -> list[WindowRow]:
    """Per-window rows rebuilt from per-class counts and the stream's label order.

    Exact when each class is all-local or all-escalated (true for every recorded
    run). Otherwise the per-class counts still hold; only the within-class
    order is assumed.
    """
    pc = summary.get("per_class", {})
    left = {k: int(v.get("escalated", 0)) for k, v in pc.items()}
    rows = []
    for w, gt in enumerate(labels[: int(summary.get("windows") or len(labels))]):
        k = str(gt)
        esc = left.get(k, 0) > 0
        if esc:
            left[k] -= 1
        rows.append(WindowRow(window=w, ground_truth=int(gt),
                              decision="escalated" if esc else "local"))
    return rows


def stream_labels(windows: int = 40, seed: int = 7) -> list[int]:
    from instrument.spectra import closed_loop_labels  # noqa: PLC0415

    return [int(x) for x in closed_loop_labels(windows, 0.25, seed, None, 4)]


def cycle_from_summary(c: dict | None, gate: str, status: str,
                       verdicts: list[dict] | None = None) -> Cycle | None:
    if not c:
        return None
    va = c.get("verdict_accuracy") or {}
    model = c.get("model") or {}
    ex = example_verdict(verdicts or [])
    return Cycle(
        gate=gate, cycle_id=c.get("cycle_id", "?"), escalations=c.get("escalations"),
        correct=va.get("correct"), scored=va.get("scored"),
        novel_recall=va.get("novel_recall"), novel_precision=va.get("novel_precision"),
        reasoner_source=c.get("reasoner_source"), train_seconds=c.get("train_seconds"),
        device=c.get("device"), epochs=c.get("epochs"), test_accuracy=c.get("test_accuracy"),
        test_n=None, bundle_model_id=model.get("model_id"), bundle_sha=model.get("sha256"),
        bundle_sha_source="cycle summary (published pointer)", example=ex, status=status,
        verdicts=verdicts or [])


def example_verdict(verdicts: list[dict]) -> dict | None:
    """First novel verdict, else the first verdict."""
    if not verdicts:
        return None
    pick = next((v for v in verdicts if (v.get("verdict") or {}).get("is_novel")), verdicts[0])
    v = pick.get("verdict") or {}
    peaks = v.get("peaks") or [p.get("pos") for p in pick.get("peaks", []) if isinstance(p, dict)]
    return {"window": pick.get("window"), "peaks": [round(float(p), 3) for p in peaks
                                                    if isinstance(p, (int, float))],
            "true_peaks": None, "is_novel": v.get("is_novel"), "action": v.get("action"),
            "source": v.get("source"), "rationale": v.get("rationale")}
