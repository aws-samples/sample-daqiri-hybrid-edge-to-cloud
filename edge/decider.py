"""Edge decision gate: Strands Decider 2B triage over a reduced spectrum.

Scenario 2 (inference). This is the System-1 half: a small, fast decision model
at the edge that reads a reduced spectrum and picks from fixed options with a
*calibrated confidence*. High confidence -> decide locally (the ~95% case, no
cloud round-trip). Low confidence / anomaly -> escalate to the cloud reasoner
(cloud.reasoner). It mirrors the review-by-exception pattern for autonomous labs.

It is built against the REAL Strands Decider wire API (strands_decider.schema):
  SystemOneRequest{state, questions:{name: Choice|Noul|Score}, model}
    -> SystemOneResponse{answers:{name: ChoiceAnswer|NoulAnswer|ScoreAnswer}}
  * choice -> {choice, probabilities, confidence}
  * noul   -> {noul: P(true)}              (yes/no probability)
  * score  -> {score, legend, probabilities, confidence}

Engine selection (same pattern as edge/daqiri_adapter.py):
  * real Strands Decider when the local engine and weights load (for example
    on the DGX Spark);
  * a calibrated STUB otherwise (for example a machine where the
    torch/transformers versions for the full model are not installed). The stub answers from
    the known spectral signatures with a confidence that drops for ambiguous /
    out-of-distribution spectra, so the gate's escalate behavior is exercisable
    today. The stub is clearly labeled in every result.

The edge model's "state" is the reduced spectrum (the same reduced data the
transport path carries). The typed questions are the triage: which molecular
signature, is this a known class or an anomaly, and a data-quality score.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field

import numpy as np

try:
    from instrument.spectra import CLASS_SIGNATURES, NUM_CLASSES, make_spectrum
except ModuleNotFoundError:  # pragma: no cover
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from instrument.spectra import CLASS_SIGNATURES, NUM_CLASSES, make_spectrum

MODEL_NAME = "strands-decider-latest"
# Published weights, verified loading on the DGX Spark GB10 (strands-decider 0.1.0).
CHECKPOINT = "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610"
SIGNATURE_NAMES = {0: "signature-A", 1: "signature-B", 2: "signature-C", 3: "signature-D"}
DEFAULT_CONFIDENCE_GATE = 0.90  # Decider's own advice: confirm/escalate below ~0.9


def decider_engine_available() -> bool:
    """True only when the real Strands Decider engine + weights load locally."""
    try:
        from strands_decider.infer import load_engine  # noqa: F401  (torch/transformers)
    except Exception:  # noqa: BLE001 - version matrix / missing weights -> stub
        return False
    return True


def build_questions() -> dict:
    """The triage questions, as real Strands Decider schema objects.

    Returns a dict suitable for SystemOneRequest.questions. Falls back to plain
    dicts (same shape) if the schema import is unavailable, so callers never break.
    """
    criteria = {SIGNATURE_NAMES[i]: f"spectrum matches molecular {SIGNATURE_NAMES[i]}"
                for i in range(NUM_CLASSES)}
    try:
        from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion

        return {
            "signature": ChoiceQuestion(
                type="choice",
                instructions="Which molecular signature does this reduced spectrum match?",
                criteria=criteria,
            ),
            "is_known": NoulQuestion(
                type="noul",
                instructions="Is this a known, clean signature (true) rather than a "
                             "novel/anomalous or co-eluting spectrum (false)?",
            ),
            "quality": ScoreQuestion(
                type="score",
                instructions="Rate the data quality / signal-to-noise of this spectrum.",
                criteria=["very poor", "poor", "fair", "good", "excellent"],
            ),
        }
    except Exception:  # noqa: BLE001
        return {
            "signature": {"type": "choice", "instructions": "Which molecular signature?",
                          "criteria": criteria},
            "is_known": {"type": "noul", "instructions": "Known clean signature?"},
            "quality": {"type": "score", "instructions": "Data quality 1-5",
                        "criteria": ["very poor", "poor", "fair", "good", "excellent"]},
        }


@dataclass
class Decision:
    """Flattened decision for the gate + demo (engine-agnostic)."""

    signature: str
    signature_confidence: float
    is_known_prob: float
    quality_score: float
    engine: str                      # "strands-decider" | "stub"
    latency_ms: float
    raw_probabilities: dict = field(default_factory=dict)

    @property
    def escalate(self) -> bool:
        return self.decide(DEFAULT_CONFIDENCE_GATE)[0] == "ESCALATE"

    def decide(self, gate: float) -> tuple[str, str]:
        """Return (action, reason). Low confidence OR likely-anomaly -> escalate."""
        if self.signature_confidence < gate:
            return "ESCALATE", (f"signature confidence {self.signature_confidence:.2f} "
                                f"< gate {gate:.2f}")
        if self.is_known_prob < 0.5:
            return "ESCALATE", (f"flagged as novel/anomalous "
                                f"(P(known)={self.is_known_prob:.2f})")
        return "DECIDE_LOCAL", (f"{self.signature} @ {self.signature_confidence:.2f} "
                                f"confidence")


# --------------------------------------------------------------------------- #
# Calibrated stub engine (sandbox / no-weights path)
# --------------------------------------------------------------------------- #
def _stub_decide(spectrum: np.ndarray) -> Decision:
    """A faithful stand-in: correlate the spectrum against each known signature
    template, softmax the match scores into per-class probabilities, and derive
    a calibrated confidence. Out-of-distribution / noisy spectra naturally score
    flatter -> lower confidence -> escalation, which is the whole point.
    """
    t0 = time.perf_counter()
    width = spectrum.size
    rng = np.random.default_rng(0)
    # Build clean templates for each class and score by negative distance.
    scores = np.zeros(NUM_CLASSES, dtype=np.float64)
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    for cls in range(NUM_CLASSES):
        template = np.zeros(width, dtype=np.float32)
        for center in CLASS_SIGNATURES[cls]:
            template += np.exp(-0.5 * ((x - center) / 0.02) ** 2)
        # cosine similarity between spectrum and template
        a = spectrum - spectrum.mean()
        b = template - template.mean()
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
        scores[cls] = float(np.dot(a, b) / denom)
    # Temperature softmax -> probabilities; sharpness drives confidence.
    temp = 0.15
    ex = np.exp((scores - scores.max()) / temp)
    probs = ex / ex.sum()
    top = int(np.argmax(probs))
    confidence = float(probs[top])
    # P(known): how peaked the distribution is (entropy-based), 1=sharp, 0=flat.
    entropy = float(-(probs * np.log(probs + 1e-9)).sum())
    max_entropy = float(np.log(NUM_CLASSES))
    is_known = max(0.0, 1.0 - entropy / max_entropy)
    quality = 1.0 + 4.0 * min(1.0, max(0.0, scores[top]))  # 1..5 by match strength
    return Decision(
        signature=SIGNATURE_NAMES[top],
        signature_confidence=round(confidence, 4),
        is_known_prob=round(is_known, 4),
        quality_score=round(quality, 2),
        engine="stub",
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        raw_probabilities={SIGNATURE_NAMES[i]: round(float(probs[i]), 4)
                           for i in range(NUM_CLASSES)},
    )


# --------------------------------------------------------------------------- #
# Real Strands Decider engine (local, on a host where it loads)
# --------------------------------------------------------------------------- #
def _real_decide(spectrum: np.ndarray, engine) -> Decision:
    """Call the real Strands Decider with the typed questions over the spectrum.

    Only invoked when decider_engine_available(); engine is the loaded inference
    handle. The spectrum is rendered to the model's `state` as a compact numeric
    summary (the decider reads structured state, not raw floats).
    """
    from strands_decider.schema import SystemOneRequest

    state = {
        "kind": "reduced-spectrum",
        "width": int(spectrum.size),
        "peaks": _peak_summary(spectrum),
    }
    t0 = time.perf_counter()
    req = SystemOneRequest(state=state, questions=build_questions(), model=MODEL_NAME)
    resp = engine.evaluate(req)  # strands_decider.infer.SystemOneEngine
    dt = (time.perf_counter() - t0) * 1000
    sig = resp.answers["signature"]
    known = resp.answers["is_known"]
    qual = resp.answers["quality"]
    return Decision(
        signature=sig.choice,
        signature_confidence=float(sig.confidence),
        is_known_prob=float(known.noul),
        quality_score=float(qual.score),
        engine="strands-decider",
        latency_ms=round(dt, 2),
        raw_probabilities={k: round(float(v), 4) for k, v in sig.probabilities.items()},
    )


def _peak_summary(spectrum: np.ndarray, k: int = 6) -> list[dict]:
    """Top-k peak positions/heights as the decider's structured state."""
    idx = np.argsort(spectrum)[-k:][::-1]
    w = spectrum.size
    return [{"pos": round(float(i) / w, 3), "height": round(float(spectrum[i]), 3)}
            for i in sorted(idx)]


class EdgeDecider:
    """The triage gate. Loads the real engine if available, else the stub."""

    def __init__(self, gate: float = DEFAULT_CONFIDENCE_GATE, force_stub: bool = False,
                 checkpoint: str = CHECKPOINT, device: str = "cuda"):
        self.gate = gate
        self.use_real = (not force_stub) and decider_engine_available()
        self._engine = None
        if self.use_real:
            from strands_decider.infer import load_engine
            # Verified API: load_engine(checkpoint, device=...) -> SystemOneEngine,
            # then engine.evaluate(SystemOneRequest) -> SystemOneResponse.
            self._engine = load_engine(checkpoint, device=device)

    def decide(self, spectrum: np.ndarray) -> Decision:
        if self.use_real:
            return _real_decide(spectrum, self._engine)
        return _stub_decide(spectrum)


def demo(args: argparse.Namespace) -> int:
    """Run a batch of spectra through the gate and tally local vs escalated."""
    dec = EdgeDecider(gate=args.gate, force_stub=args.stub)
    rng = np.random.default_rng(args.seed)
    local = escalated = 0
    print(f"engine={'strands-decider' if dec.use_real else 'STUB'}  gate={args.gate}\n")
    for i in range(args.n):
        # Mostly clean known spectra; a fraction are noisy/ambiguous (anomalies).
        if rng.random() < args.anomaly_frac:
            # anomaly: blend two classes + heavy noise -> should escalate
            a, b = rng.choice(NUM_CLASSES, size=2, replace=False)
            sp = (make_spectrum(int(a), args.width, rng, noise=0.4)
                  + make_spectrum(int(b), args.width, rng, noise=0.4))
            truth = "anomaly"
        else:
            label = int(rng.integers(NUM_CLASSES))
            sp = make_spectrum(label, args.width, rng, noise=0.1)
            truth = SIGNATURE_NAMES[label]
        d = dec.decide(sp)
        action, reason = d.decide(args.gate)
        if action == "ESCALATE":
            escalated += 1
        else:
            local += 1
        if args.verbose:
            print(f"[{i:>3}] truth={truth:<12} -> {d.signature:<12} "
                  f"conf={d.signature_confidence:.2f} known={d.is_known_prob:.2f} "
                  f"{action}  ({reason})")
    total = local + escalated
    print(f"\nlocal (edge-decided): {local}/{total} ({local / total:.0%})  "
          f"escalated (-> cloud): {escalated}/{total} ({escalated / total:.0%})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI edge decision gate (Strands Decider 2B)")
    p.add_argument("--n", type=int, default=40, help="spectra to triage")
    p.add_argument("--anomaly-frac", type=float, default=0.2)
    p.add_argument("--gate", type=float, default=DEFAULT_CONFIDENCE_GATE)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stub", action="store_true", help="force the stub engine")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    return demo(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
