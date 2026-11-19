"""DeciderGate: Strands Decider as the edge gate, with a fake engine.

The real model runs on the DGX Spark (data/results/decider_spark). Here a fake
engine checks the wiring: the library comes from the applied bundle, a new
compound in the bundle appears in the Decider's request with no retraining,
and the escalation rule follows the calibrated thresholds.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from edge import edge_loop
from edge import signature_library as sl
from instrument.spectra import ALL_SIGNATURES, make_spectrum

pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _schema_stub(monkeypatch):
    """Minimal strands_decider.schema when the real package is not installed
    (it runs on the Spark). Same constructor keywords as the real classes."""
    try:
        import strands_decider.schema  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    import sys
    import types

    class _Obj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    schema = types.ModuleType("strands_decider.schema")
    schema.ChoiceQuestion = schema.NoulQuestion = schema.SystemOneRequest = _Obj
    pkg = types.ModuleType("strands_decider")
    pkg.schema = schema
    monkeypatch.setitem(sys.modules, "strands_decider", pkg)
    monkeypatch.setitem(sys.modules, "strands_decider.schema", schema)


class FakeEngine:
    """Answers like the Decider: confident on a library match, unsure otherwise."""

    def __init__(self):
        self.requests = []

    def evaluate(self, req):
        self.requests.append(req)
        body = req.state.split("positions ", 1)[1].split(". Known library", 1)[0]
        peaks = [float(p) for p in body.split(", ") if p.strip()]
        crit = req.questions["signature"].criteria
        best, best_err = "none", 1.0
        for name, desc in crit.items():
            if name == "none":
                continue
            ref = [float(x) for x in desc.replace("peaks near ", "").split(", ")]
            if len(ref) == len(peaks):
                err = max(abs(a - b) for a, b in zip(sorted(peaks), sorted(ref)))
                if err < best_err:
                    best, best_err = name, err
        match = best_err < 0.03
        return SimpleNamespace(answers={
            "signature": SimpleNamespace(choice=best if match else "signature-D",
                                         confidence=0.8 if match else 0.38),
            "is_known": SimpleNamespace(noul=0.8 if match else 0.38),
        })


def _bundle(classes):
    return sl.bootstrap_bundle(classes, width=512, seed=0)


def _window(label, rng):
    return np.stack([make_spectrum(label, 512, rng) for _ in range(32)])


def _requests_text(gate):
    return gate.engine.requests[-1].state


def test_decider_gate_escalates_novel_with_v0_library():
    eng = FakeEngine()
    gate = edge_loop.DeciderGate(_bundle([0, 1, 2, 3]), engine=eng)
    assert "novel" not in " ".join(gate.library)
    rng = np.random.default_rng(1)
    known = gate.gate_window(_window(1, rng))
    assert not known["escalate"] and known["predicted"] == 1
    novel = gate.gate_window(_window(4, rng))
    assert novel["escalate"] and novel["reason"] == "unknown"


def test_new_compound_reaches_decider_through_bundle_only():
    eng = FakeEngine()
    gate = edge_loop.DeciderGate(_bundle([0, 1, 2, 3, 4]), engine=eng)
    # The novel compound's peaks are read off the bundle prototype.
    novel_name = [n for n, c in gate.name_to_class.items() if c == 4][0]
    assert all(abs(a - b) < 0.03 for a, b in zip(gate.library[novel_name], ALL_SIGNATURES[4]))
    rng = np.random.default_rng(2)
    g = gate.gate_window(_window(4, rng))
    assert not g["escalate"] and g["predicted"] == 4
    assert novel_name in _requests_text(gate)


def test_low_confidence_escalates():
    class Unsure(FakeEngine):
        def evaluate(self, req):
            r = super().evaluate(req)
            r.answers["signature"].confidence = 0.40  # below the 0.448 gate
            return r

    gate = edge_loop.DeciderGate(_bundle([0, 1, 2, 3]), engine=Unsure())
    g = gate.gate_window(_window(0, np.random.default_rng(3)))
    assert g["escalate"] and g["reason"] == "low_confidence"
