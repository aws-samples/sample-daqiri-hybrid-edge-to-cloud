"""Outer loop end to end, offline (MemStore + fake reasoner, CPU, tiny epochs).

The key honesty test: training labels for escalated windows come from the
reasoner's verdicts, not from ground_truth_for_scoring. A reasoner that
mislabels one novel window must change that window's training label.
"""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pytest
import torch

from cloud import outer_loop as ol
from cloud import reasoner
from cloud.reasoner import verdict_fallback
from edge.protocol import unpack_blob
from edge.reduce import reduce_window
from edge.signature_library import load_model
from receiver.receiver import StoreSink
from workflow.workflow import MemStore

NOVEL = {4: [0.27, 0.66, 0.72]}  # contract value
FAST = dict(epochs=1, seed_windows_per_class=3, device="cpu", eval_per_class=8)


def _land_escalations(store, run_id="r1-test"):
    """4 novel windows + 2 low-confidence class-1 windows, as the receiver lands them."""
    sink = StoreSink(store)
    rng = np.random.default_rng(42)
    plan = [(0, 4), (1, 1), (2, 4), (3, 4), (4, 1), (5, 4)]
    for w, gt in plan:
        peaks = NOVEL[4] if gt == 4 else ol.KNOWN_SIGNATURES[gt]
        chunk = reduce_window(ol._window(peaks, w * 32, rng))
        sink.put_escalation({"run_id": run_id, "window": w, "seq_lo": w * 32,
                             "seq_hi": w * 32 + 31, "edge_model_id": "clf-v0",
                             "predicted": 1, "confidence": 0.4, "max_similarity": 0.5,
                             "reason": "unknown" if gt == 4 else "low_confidence",
                             "ground_truth_for_scoring": gt}, chunk)
    return plan


def honest_reasoner(state, library):
    v = verdict_fallback(state, library)
    v["source"] = "fake-test-reasoner"
    return v


def _latest_bundle(store):
    ptr = json.loads(store.objects["models/latest.json"])
    body = store.objects[ptr["key"]]
    assert hashlib.sha256(body).hexdigest() == ptr["sha256"]
    return ptr, *unpack_blob(body)


def test_bootstrap_publishes_v0_known_classes():
    store = MemStore()
    s = ol.bootstrap(store, epochs=1, seed_windows_per_class=3, device="cpu",
                     eval_per_class=8)
    ptr, meta, weights = _latest_bundle(store)
    assert meta["num_classes"] == 4 and meta["width"] == 512
    assert sorted(meta["signature_library"]) == ["0", "1", "2", "3"]
    assert len(meta["signature_library"]["0"]["prototype"]) == 512
    # Load exactly as the edge does: the bundle declares its own architecture.
    assert meta["pool_bins"] == ol.POOL_BINS
    load_model(meta, weights)
    assert s["device"] == "cpu" and s["model"]["model_id"] == ptr["model_id"]


def test_outer_loop_end_to_end_with_fake_reasoner():
    store = MemStore()
    ol.bootstrap(store, epochs=1, seed_windows_per_class=3, device="cpu", eval_per_class=8)
    _land_escalations(store)
    s = ol.run_cycle(store, ["r1-test"], honest_reasoner, cycle_id="cyc1", **FAST)

    assert s["escalations"] == 6
    assert s["verdict_counts"]["novel"] == 4
    assert s["verdict_accuracy"]["accuracy"] == 1.0
    assert s["reasoner_source"] == "fake-test-reasoner"
    assert s["num_classes"] == 5
    assert "synthetic" in s["data_note"]
    for k in ("train_seconds", "device", "test_accuracy", "emulator_eval"):
        assert k in s
    assert "4" in s["emulator_eval"]["per_class"]

    ptr, meta, weights = _latest_bundle(store)
    assert ptr["model_id"] == s["model"]["model_id"]
    assert meta["num_classes"] == 5 and meta["class_names"]["4"] == "novel-1"
    assert "4" in meta["signature_library"]
    load_model(meta, weights)  # the edge's loader must accept the cloud's bundle
    assert "outer_loop/cyc1/summary.json" in store.objects
    assert len(json.loads(store.objects["outer_loop/cyc1/verdicts.json"])) == 6
    lineage = json.loads(store.objects["curated/closed_loop/cyc1/lineage.json"])
    assert lineage["label_provenance"]["escalations"].startswith("reasoner verdicts only")


def test_training_labels_come_from_verdicts_not_ground_truth():
    """A reasoner that calls novel window 2 'class 2' must change its training label."""

    def mislabeling_reasoner(state, library):
        v = honest_reasoner(state, library)
        # Identify window 2 by its spectrum alone is not possible, so mislabel the
        # SECOND novel call deterministically (escalations are read in window order).
        mislabeling_reasoner.novel_calls += v["is_novel"]
        if v["is_novel"] and mislabeling_reasoner.novel_calls == 2:
            v.update(is_novel=False, matches_known_class=2, proposed_label="signature-C")
        return v

    mislabeling_reasoner.novel_calls = 0

    honest_store, bad_store = MemStore(), MemStore()
    for st in (honest_store, bad_store):
        _land_escalations(st)
    ol.run_cycle(honest_store, ["r1-test"], honest_reasoner, cycle_id="c", **FAST)
    s_bad = ol.run_cycle(bad_store, ["r1-test"], mislabeling_reasoner, cycle_id="c", **FAST)

    def labels(store):
        lin = json.loads(store.objects["curated/closed_loop/c/lineage.json"])
        return {r["run_id"]: r["label"] for r in lin["source_runs"]}

    target = "esc-r1-test-w00002"  # second novel window; ground truth 4
    assert labels(honest_store)[target] == 4
    assert labels(bad_store)[target] == 2  # verdict, not ground truth

    def class_total(store, c):
        lin = json.loads(store.objects["curated/closed_loop/c/lineage.json"])
        return sum(part.get(str(c), part.get(c, 0)) for part in lin["class_counts"].values())

    assert class_total(bad_store, 2) == class_total(honest_store, 2) + 32
    assert class_total(bad_store, 4) == class_total(honest_store, 4) - 32
    # The scorer still sees the truth: one verdict is wrong.
    assert s_bad["verdict_accuracy"]["correct"] == 5


# --- live reasoner failures must not be hidden ------------------------------

def _failing_reasoner(state, library):
    """A --live reasoner whose model call fails, as reasoner.verdict() reports it."""
    v = verdict_fallback(state, library)
    v["error"] = "ValidationException: temperature is not supported for this model"
    return v


def test_live_cycle_with_fallback_verdicts_publishes_nothing():
    store = MemStore()
    ol.bootstrap(store, epochs=1, seed_windows_per_class=3, device="cpu", eval_per_class=8)
    _land_escalations(store)
    before = store.objects["models/latest.json"]
    with pytest.raises(ol.LiveReasonerError, match="fell back"):
        ol.run_cycle(store, ["r1-test"], _failing_reasoner, cycle_id="cfail",
                     require_model_verdicts=True, **FAST)
    assert store.objects["models/latest.json"] == before  # nothing published
    failed = json.loads(store.objects[f"{ol.OUTER_PREFIX}/cfail/failed_verdicts.json"])
    assert failed["fallback_count"] == 6 and "temperature" in failed["errors"][0]
    # Without the guard (offline default) the same cycle runs and is labeled fallback.
    s = ol.run_cycle(store, ["r1-test"], _failing_reasoner, cycle_id="cok", **FAST)
    assert s["reasoner_fallback_count"] == 6 and "warning" in s


def test_live_verdict_request_has_no_temperature_and_room_for_thinking(monkeypatch):
    sent = {}

    class _Body:
        def __init__(self, payload):
            self._p = payload

        def read(self):
            return json.dumps(self._p).encode()

    class _Client:
        def invoke_model(self, modelId, body):  # noqa: N803 - boto3 signature
            sent.update(json.loads(body))
            return {"body": _Body({"stop_reason": "end_turn", "content": [
                {"type": "thinking", "thinking": "{not json}"},
                {"type": "text", "text": '{"is_novel": true, "action": "CONTINUE_SCAN"}'}]})}

    import boto3
    monkeypatch.setattr(boto3, "client", lambda *a, **k: _Client())
    lib = ol.known_library_for_prompt(None)
    v = reasoner.verdict_live({"peaks": [{"pos": 0.27, "height": 1.0}]}, lib, "m", "us-west-2")
    assert "temperature" not in sent
    assert sent["max_tokens"] >= 2000
    assert v["is_novel"] is True and v["source"] == "bedrock:m"  # thinking block ignored


def test_live_verdict_cut_off_at_max_tokens_raises(monkeypatch):
    class _Client:
        def invoke_model(self, modelId, body):  # noqa: N803
            class _B:
                def read(self):
                    return json.dumps({"stop_reason": "max_tokens",
                                       "content": [{"type": "text", "text": '{"is_no'}]}).encode()
            return {"body": _B()}

    import boto3
    monkeypatch.setattr(boto3, "client", lambda *a, **k: _Client())
    with pytest.raises(ValueError, match="cut off"):
        reasoner.verdict_live({"peaks": []}, ol.known_library_for_prompt(None),
                              "m", "us-west-2")


# --- near-miss escalations ---------------------------------------------------

def _b_shifted(delta: float) -> list[float]:
    peaks = list(ol.KNOWN_SIGNATURES[1])
    peaks[1] += delta
    return peaks


def _near_miss_state(peaks, reason="near_miss"):
    rng = np.random.default_rng(3)
    mean = ol._window(peaks, 0, rng)
    spectra = np.stack([p.samples for p in mean]).mean(axis=0)
    return {"kind": "escalated-window", "width": 512, "spectra": 32,
            "edge_reason": reason, "peaks": reasoner.peak_summary(spectra)}


def test_fallback_uses_tight_tolerance_for_near_miss():
    lib = ol.known_library_for_prompt()
    shifted = _near_miss_state(_b_shifted(0.02))
    v = verdict_fallback(shifted, lib)
    assert v["is_novel"] and v["action"] == "FLAG_FOR_HUMAN"
    # The same peaks escalated for another reason still match B at 0.03.
    v = verdict_fallback({**shifted, "edge_reason": "unknown"}, lib)
    assert v["matches_known_class"] == 1
    # A clean B window flagged near_miss still matches B at the tight tolerance.
    assert verdict_fallback(_near_miss_state(ol.KNOWN_SIGNATURES[1]), lib)[
        "matches_known_class"] == 1


def test_verdict_prompt_explains_near_miss():
    assert "near_miss" in reasoner.VERDICT_SYSTEM_PROMPT
    assert "0.008" in reasoner.VERDICT_SYSTEM_PROMPT


def test_near_miss_escalations_are_held_not_trained():
    store = MemStore()
    ol.bootstrap(store, epochs=1, seed_windows_per_class=3, device="cpu", eval_per_class=8)
    _land_escalations(store)  # windows 0-5: 4 novel, 2 low-confidence class 1
    sink, rng = StoreSink(store), np.random.default_rng(9)
    for w in (6, 7):
        chunk = reduce_window(ol._window(_b_shifted(0.02), w * 32, rng))
        sink.put_escalation({"run_id": "r1-test", "window": w, "seq_lo": w * 32,
                             "seq_hi": w * 32 + 31, "edge_model_id": "clf-v0",
                             "predicted": 1, "confidence": 0.99, "max_similarity": 0.88,
                             "reason": "near_miss", "ground_truth_for_scoring": 99}, chunk)

    def says_known_b(state, library):  # the worst case: the reasoner calls it B
        if state["edge_reason"] == "near_miss":
            v = verdict_fallback({**state, "edge_reason": "unknown"}, library)
            assert v["matches_known_class"] == 1
            return {**v, "source": "fake-test-reasoner"}
        return honest_reasoner(state, library)

    s = ol.run_cycle(store, ["r1-test"], says_known_b, cycle_id="cyc-nm", **FAST)
    assert s["escalations"] == 8 and s["verdict_counts"]["held_for_review"] == 2
    held = json.loads(store.objects["outer_loop/cyc-nm/held_for_review.json"])
    assert sorted(w["window"] for w in held["windows"]) == [6, 7]
    verdicts = json.loads(store.objects["outer_loop/cyc-nm/verdicts.json"])
    for v in verdicts:
        assert v["held_for_review"] == (v["window"] in (6, 7))
        if v["held_for_review"]:
            assert v["training_label"] is None
    lineage = json.loads(store.objects[f"{ol.CURATED_PREFIX}/cyc-nm/lineage.json"])
    used = {k for k in lineage["label_provenance"]["escalation_runs"]}
    assert not any(k.endswith(("w00006", "w00007")) for k in used)
