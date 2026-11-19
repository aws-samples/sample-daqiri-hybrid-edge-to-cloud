"""The pipeline is not tied to the shipped dataset shape.

Runs the full closed loop (real receiver socket, edge gate, outer loop with the
offline fallback reasoner, MemStore, CPU) on a DIFFERENT synthetic dataset than
the default: 256-bin spectra instead of 512, 16 spectra per window instead of
32, and 3 known classes at other peak positions instead of 4. Nothing in the
code is edited for it; the dataset arrives as a JSON DatasetSpec and the edge
reads the spectrum length from the model bundle. The edge must escalate the
novel compound before the cycle and decide it locally after.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from cloud import outer_loop  # noqa: E402
from edge import edge_loop  # noqa: E402
from edge import signature_library as sl  # noqa: E402
from edge.protocol import unpack_blob  # noqa: E402
from instrument import spectra  # noqa: E402
from instrument.dataset_spec import DEFAULT_SPEC, DatasetSpec, load_spec  # noqa: E402
from tests.test_closed_loop_integration import _start_receiver  # noqa: E402
from workflow.workflow import MemStore  # noqa: E402

ALT_SPEC = {
    "name": "alt-test-dataset (synthetic)",
    "width": 256,
    "packets_per_window": 16,
    "known": {"0": {"name": "compound-a", "peaks": [0.12, 0.30]},
              "1": {"name": "compound-b", "peaks": [0.50]},
              "2": {"name": "compound-c", "peaks": [0.70, 0.88]}},
    "novel": {"3": {"name": "novel-x", "peaks": [0.40, 0.60, 0.95]}},
}


def _edge(port, model_dir, out_dir, run_id, spec_path, extra=()):
    argv = ["--source", "simulation", "--cloud-host", "127.0.0.1", "--cloud-port", str(port),
            "--model-dir", model_dir, "--run-id", run_id, "--windows", "24", "--seed", "7",
            "--out-dir", out_dir, "--device", "cpu", "--pull-first",
            "--dataset-spec", spec_path, *extra]
    return edge_loop.run(edge_loop.build_parser().parse_args(argv))


def _latest_meta(store):
    ptr = json.loads(store.objects["models/latest.json"])
    return unpack_blob(store.objects[ptr["key"]])[0]


def test_default_spec_matches_shipped_constants():
    """The refactor must not move the defaults the published results used."""
    assert DEFAULT_SPEC.width == outer_loop.WIDTH == 512
    assert DEFAULT_SPEC.packets_per_window == outer_loop.PACKETS_PER_WINDOW == 32
    assert DEFAULT_SPEC.known == spectra.CLASS_SIGNATURES
    assert DEFAULT_SPEC.novel == spectra.NOVEL_SIGNATURES
    assert DEFAULT_SPEC.novel_class == 4
    assert DEFAULT_SPEC.names() == {**outer_loop.KNOWN_NAMES, 4: outer_loop.NOVEL_NAME}


def test_dataset_spec_validation(tmp_path):
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(ALT_SPEC))
    s = load_spec(str(p))
    assert (s.width, s.packets_per_window, s.known_ids, s.novel_class) == (256, 16, [0, 1, 2], 3)
    assert DatasetSpec.from_dict(s.to_dict()) == s
    with pytest.raises(ValueError, match="0..N-1"):
        DatasetSpec.from_dict({**ALT_SPEC, "known": {"1": [0.5]}, "novel": {}})
    with pytest.raises(ValueError, match="novel class id"):
        DatasetSpec.from_dict({**ALT_SPEC, "novel": {"7": [0.4]}})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        DatasetSpec.from_dict({**ALT_SPEC, "known": {"0": [1.4]}, "novel": {}})


def test_closed_loop_on_a_different_dataset_shape(tmp_path):
    spec_path = tmp_path / "alt_spec.json"
    spec_path.write_text(json.dumps(ALT_SPEC))
    spec = load_spec(str(spec_path))

    store = MemStore()
    port = _start_receiver(store)
    outer_loop.bootstrap(store, epochs=8, seed=0, device="cpu", eval_per_class=20,
                         seed_windows_per_class=12, spec=spec)
    v0 = _latest_meta(store)
    assert v0["width"] == 256 and v0["num_classes"] == 3
    assert sorted(v0["class_names"].values()) == ["compound-a", "compound-b", "compound-c"]

    model_dir, out = str(tmp_path / "model"), str(tmp_path / "out")
    r1 = _edge(port, model_dir, out, "alt-r1", str(spec_path))
    # Width came from the bundle (no --width), window size from the spec.
    assert r1["width"] == 256 and r1["packets_per_window"] == 16
    assert r1["escalated"] > 0 and r1["escalation_rate"] > 0.1
    assert r1["per_class"]["3"]["escalated"] == r1["per_class"]["3"]["windows"]

    cycle = outer_loop.run_cycle(
        store, ["alt-r1"], outer_loop.make_reasoner(live=False, model="unused",
                                                    region="us-west-2"),
        epochs=8, seed=0, device="cpu", eval_per_class=20, seed_windows_per_class=12,
        spec=spec)
    assert cycle["reasoner_source"] == "fallback"
    assert cycle["verdict_accuracy"]["novel_called"] > 0
    assert cycle["num_classes"] == 4
    v1 = _latest_meta(store)
    assert v1["width"] == 256 and v1["class_names"]["3"] == "novel-x"

    r2 = _edge(port, model_dir, out, "alt-r2", str(spec_path))
    assert r2["model_id_before"] == v1["model_id"] != r1["model_id_before"]
    assert r2["escalation_rate"] < r1["escalation_rate"]
    assert r2["escalation_rate"] <= 0.1
    assert r2["per_class"]["3"]["local_correct"] > 0  # novel compound now decided locally


def test_edge_refuses_width_that_disagrees_with_bundle(tmp_path):
    b = sl.bootstrap_bundle([0, 1], width=128, seed=0, per_class=8, epochs=1,
                            signatures={0: [0.2], 1: [0.7]})
    model_dir = str(tmp_path / "m")
    sl.write_current(model_dir, b, sl.sha256_hex(b))
    args = edge_loop.build_parser().parse_args(
        ["--model-dir", model_dir, "--out-dir", str(tmp_path), "--device", "cpu",
         "--width", "512"])
    with pytest.raises(edge_loop.FailClosed, match="width"):
        edge_loop.run(args)


def test_bundle_with_inconsistent_width_is_rejected():
    b = sl.bootstrap_bundle([0, 1], width=128, seed=0, per_class=8, epochs=1,
                            signatures={0: [0.2], 1: [0.7]})
    meta, body = unpack_blob(b)
    with pytest.raises(sl.BundleError, match="width"):
        sl.parse_bundle(sl.build_bundle({**meta, "width": 256}, body))
