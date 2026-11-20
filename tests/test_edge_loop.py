"""Edge inner loop (docs/CLOSED_LOOP_CONTRACT.md): offline tests.

Bundles here are LOCAL BOOTSTRAP bundles (emulator data labeled by
construction). They stand in for the outer loop's v0 / run-2 bundles so the
edge's gate, transport, and apply logic can be tested without the cloud.
"""

from __future__ import annotations

import argparse
import importlib.util
import os

import numpy as np
import pytest

from edge import edge_loop
from edge import signature_library as sl
from edge.protocol import unpack_blob
from instrument import udp_emitter
from instrument.spectra import NOVEL_SIGNATURES, NUM_CLASSES, closed_loop_labels

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("fake_cloud",
                                               os.path.join(_ROOT, "scripts", "fake_cloud.py"))
fake_cloud = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_cloud)

WINDOWS = 16
NOVEL = 4


@pytest.fixture(scope="module")
def v0_bundle() -> bytes:
    return sl.bootstrap_bundle(list(range(4)), seed=0, model_id="clf-test-v0")


@pytest.fixture(scope="module")
def v1_bundle() -> bytes:
    return sl.bootstrap_bundle(list(range(5)), seed=1, model_id="clf-test-v1")


def _args(model_dir, out_dir, port, **kw) -> argparse.Namespace:
    a = edge_loop.build_parser().parse_args(
        ["--model-dir", str(model_dir), "--out-dir", str(out_dir),
         "--cloud-port", str(port), "--windows", str(WINDOWS), "--seed", "3"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _install(model_dir, bundle):
    sl.write_current(str(model_dir), bundle, sl.sha256_hex(bundle))


def test_known_set_excludes_novel():
    assert NUM_CLASSES == 4 and NOVEL in NOVEL_SIGNATURES
    labels = closed_loop_labels(WINDOWS, 0.25, seed=3)
    assert labels.count(NOVEL) == 4 and set(labels) == {0, 1, 2, 3, 4}


def test_closed_loop_v0_escalates_novel_then_v1_decides_it(tmp_path, v0_bundle, v1_bundle):
    model_dir = tmp_path / "model"
    _install(model_dir, v0_bundle)

    # Run 1: v0 (4-class library). The fake cloud offers v1 on MODEL_REQUEST.
    fc = fake_cloud.FakeCloud(0, bundle=v1_bundle)
    t = fc.serve_in_thread(1)
    s1 = edge_loop.run(_args(model_dir, tmp_path, fc.port, run_id="r1-test"))
    t.join(10)
    sess = fc.sessions[0]
    gts = closed_loop_labels(WINDOWS, 0.25, seed=3)

    novel_windows = {w for w, g in enumerate(gts) if g == NOVEL}
    escalated = {e["window"] for e in sess["escalations"]}
    assert novel_windows <= escalated                      # every novel window escalates
    assert s1["per_class"]["4"]["local"] == 0
    assert s1["escalated"] == len(sess["escalations"])
    assert sess["eos"] and sess["model_request"] == {"current_model_id": "clf-test-v0"}
    for e in sess["escalations"]:                          # header per contract
        assert e["ground_truth_for_scoring"] == gts[e["window"]]
        assert e["edge_model_id"] == "clf-test-v0" and e["run_id"] == "r1-test"
        assert e["reason"] in ("unknown", "low_confidence") and e["chunk_bytes"] > 0
        assert e["seq_hi"] - e["seq_lo"] == 31
    for c in ("0", "1", "2", "3"):                         # known classes stay local
        assert s1["per_class"][c]["local_accuracy"] == 1.0
    assert s1["model_reply"]["result"] == "applied"
    assert (s1["model_id_before"], s1["model_id_after"]) == ("clf-test-v0", "clf-test-v1")
    assert s1["gate_latency_ms"]["p50"] is not None

    # Run 2: same stream with the applied 5-class bundle. Novel decided locally.
    fc2 = fake_cloud.FakeCloud(0, bundle=v1_bundle)
    t2 = fc2.serve_in_thread(1)
    s2 = edge_loop.run(_args(model_dir, tmp_path, fc2.port, run_id="r2-test"))
    t2.join(10)
    assert s2["per_class"]["4"]["escalated"] == 0
    assert s2["per_class"]["4"]["local_accuracy"] == 1.0
    assert s2["escalated"] < s1["escalated"]
    assert fc2.sessions[0]["reply"] == "NO_UPDATE"
    assert s2["model_id_after"] == "clf-test-v1"


def test_model_apply_rejects_bad_sha(tmp_path, v0_bundle, v1_bundle):
    model_dir = tmp_path / "model"
    _install(model_dir, v0_bundle)
    fc = fake_cloud.FakeCloud(0, bundle=v1_bundle, corrupt_sha=True)
    t = fc.serve_in_thread(1)
    s = edge_loop.run(_args(model_dir, tmp_path, fc.port, windows=4))
    t.join(10)
    assert s["model_reply"]["result"] == "rejected"
    assert "sha256 mismatch" in s["model_reply"]["error"]
    assert s["model_id_after"] == "clf-test-v0"            # current bundle kept
    assert sl.read_current(str(model_dir))[1] == v0_bundle


def test_write_current_rejects_bad_sha_directly(tmp_path, v0_bundle):
    with pytest.raises(sl.BundleError):
        sl.write_current(str(tmp_path), v0_bundle, "f" * 64)
    assert sl.read_current(str(tmp_path)) is None


def test_fail_closed_without_bundle(tmp_path):
    fc = fake_cloud.FakeCloud(0)
    with pytest.raises(edge_loop.FailClosed):
        edge_loop.run(_args(tmp_path / "empty", tmp_path, fc.port))
    rc = edge_loop.main(["--model-dir", str(tmp_path / "empty"), "--out-dir", str(tmp_path),
                         "--cloud-port", str(fc.port)])
    assert rc == 3
    fc.srv.close()


def test_fail_closed_on_tampered_applied_bundle(tmp_path, v0_bundle):
    _install(tmp_path, v0_bundle)
    with open(tmp_path / sl.BUNDLE_FILE, "ab") as f:
        f.write(b"x")
    with pytest.raises(edge_loop.FailClosed):
        edge_loop.load_applied_gate(str(tmp_path))


def test_pull_first_fetches_v0(tmp_path, v0_bundle):
    fc = fake_cloud.FakeCloud(0, bundle=v0_bundle)
    t = fc.serve_in_thread(2)  # pull connection + run connection
    s = edge_loop.run(_args(tmp_path / "model", tmp_path, fc.port, pull_first=True, windows=4))
    t.join(10)
    assert s["pull_first"]["result"] == "applied"
    assert s["model_id_before"] == "clf-test-v0"
    assert fc.sessions[0]["model_request"] == {"current_model_id": None}


def test_datagram_round_trip_and_loopback_only():
    x = np.arange(512, dtype=np.float32)
    d = udp_emitter.encode_datagram(77, 2, x)
    assert len(d) == 2056
    seq, w, y = udp_emitter.decode_datagram(d, 512)
    assert (seq, w) == (77, 2) and np.array_equal(x, y)
    with pytest.raises(SystemExit):
        udp_emitter._require_loopback("192.168.1.5")


def test_escalation_blob_parses(tmp_path):
    # Escalation payloads are pack_blob(header, reduce_window chunk) per contract.
    from edge.reduce import inflate_chunk
    from edge.protocol import pack_blob
    from instrument.spectra import emit_closed_loop_run

    packets, _ = next(emit_closed_loop_run(1, 32, 512, seed=0))
    from edge.reduce import reduce_window
    h, body = unpack_blob(pack_blob({"window": 0}, reduce_window(packets)))
    tensor, meta = inflate_chunk(body)
    assert h == {"window": 0} and tensor.shape == (32, 512)


@pytest.mark.parametrize("bundle_name", ["v0_bundle", "v1_bundle"])
def test_batched_gate_matches_per_window_gate(request, bundle_name):
    """gate_windows() must give every window exactly gate_window()'s decision."""
    from instrument.spectra import emit_closed_loop_run

    gate = edge_loop.EdgeGate(request.getfixturevalue(bundle_name), device="cpu")
    windows = [np.stack([p.samples for p in packets])
               for packets, _label in emit_closed_loop_run(24, 32, 512, seed=7,
                                                           novel_fraction=0.25)]
    single = [gate.gate_window(w) for w in windows]
    for batch in (1, 5, 24):
        batched = []
        for i in range(0, len(windows), batch):
            batched += gate.gate_windows(windows[i:i + batch])
        assert len(batched) == len(single)
        for s, b in zip(single, batched):
            for k in ("predicted", "escalate", "reason", "n", "n_unknown", "n_low_confidence"):
                assert s[k] == b[k], (batch, k)
            assert abs(s["confidence"] - b["confidence"]) <= 1e-3
            assert abs(s["max_similarity"] - b["max_similarity"]) <= 1e-6
            assert 1 <= b["batch_windows"] <= batch
    assert gate.gate_windows([]) == []

    # Padding every call to a fixed batch (for a compiled model) changes nothing.
    padded = edge_loop.EdgeGate(request.getfixturevalue(bundle_name), device="cpu", pad_batch=8)
    got = []
    for i in range(0, len(windows), 3):
        got += padded.gate_windows(windows[i:i + 3])
    for s, b in zip(single, got):
        assert (s["predicted"], s["escalate"], s["n_unknown"]) == \
            (b["predicted"], b["escalate"], b["n_unknown"])
        assert abs(s["confidence"] - b["confidence"]) <= 1e-3
    assert not padded.fast  # fast is CUDA-only; on CPU it stays off
