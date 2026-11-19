"""Tests for the Scenario-2 inference path: edge decider gate + cloud reasoner.

Runs entirely on the calibrated stub engine and the labeled fallback — no model
weights, no AWS. Verifies: clean known spectra get decided locally with high
confidence; noisy/blended anomalies escalate; the reasoner fallback is labeled.
"""

from __future__ import annotations

import numpy as np

from cloud.reasoner import reason
from edge.decider import EdgeDecider, SIGNATURE_NAMES
from instrument.spectra import NUM_CLASSES, make_spectrum


def test_clean_spectrum_decides_locally_with_high_confidence():
    dec = EdgeDecider(force_stub=True)
    rng = np.random.default_rng(1)
    local = 0
    for label in range(NUM_CLASSES):
        for _ in range(10):
            sp = make_spectrum(label, 256, rng, noise=0.1)
            d = dec.decide(sp)
            action, _ = d.decide(dec.gate)
            if action == "DECIDE_LOCAL":
                local += 1
                assert d.signature == SIGNATURE_NAMES[label]  # correct class
    # The clear majority of clean spectra are handled at the edge.
    assert local >= 30  # of 40


def test_anomaly_escalates():
    dec = EdgeDecider(force_stub=True)
    rng = np.random.default_rng(2)
    escalated = 0
    for _ in range(20):
        a, b = rng.choice(NUM_CLASSES, size=2, replace=False)
        sp = (make_spectrum(int(a), 256, rng, noise=0.4)
              + make_spectrum(int(b), 256, rng, noise=0.4))
        d = dec.decide(sp)
        action, _ = d.decide(dec.gate)
        if action == "ESCALATE":
            escalated += 1
    # Blended, noisy spectra should mostly escalate (flat distribution -> low conf).
    assert escalated >= 12  # of 20


def test_decision_latency_recorded():
    dec = EdgeDecider(force_stub=True)
    d = dec.decide(make_spectrum(0, 256, np.random.default_rng(3), noise=0.1))
    assert d.latency_ms >= 0.0
    assert d.engine == "stub"


def test_reasoner_fallback_is_labeled_and_structured():
    state = {"kind": "reduced-spectrum", "width": 256, "peaks": [
        {"pos": 0.12, "height": 0.9}, {"pos": 0.45, "height": 0.8},
        {"pos": 0.60, "height": 0.7}, {"pos": 0.88, "height": 0.9},
    ]}
    v = reason(state, live=False, model="x", region="us-west-2")
    assert v["source"] == "canned-fallback"           # provenance is explicit
    assert v["action"] in {"CONTINUE_SCAN", "TRIGGER_MS3_FRAGMENTATION",
                           "DILUTE_AND_RESCAN", "FLAG_FOR_HUMAN"}
    assert "diagnosis" in v and "recommended_step" in v
