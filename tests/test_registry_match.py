"""Instrument Registry intake: facet parse, ranking, overlay, run spec. Offline, no network.

Runs against the committed, fully synthetic sample (samples/registry/), which
scripts/make_synthetic_registry_sample.py generates from source alone.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import urllib.request

import pytest

from demo import registry_match as bm

yaml = pytest.importorskip("yaml")

SAMPLE = bm.SAMPLE_SNAPSHOT
TOP3 = ["15 T FTICR mass spectrometer", "9.4 T FTICR mass spectrometer", "Benchtop FTMS"]
GENERATOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "scripts", "make_synthetic_registry_sample.py")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("registry_match must not touch the network")
    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    monkeypatch.setattr(socket, "create_connection", _boom)


def _spec(**kw):
    return bm.build_run_spec(snapshot_path=SAMPLE, **kw)


def test_parse_default_request_facets():
    f = bm.parse_request(bm.DEFAULT_REQUEST)
    assert set(f) == {"technique", "application", "throughput", "latency"}


def test_ranking_on_the_public_sample():
    ranking = bm.score_instruments(bm.load_snapshot(SAMPLE), bm.parse_request(bm.DEFAULT_REQUEST))
    ranked = [c for c in ranking if not c.excluded]
    assert [c.name for c in ranked[:3]] == TOP3
    assert [round(c.score, 2) for c in ranked[:3]] == [4.65, 1.8, 0.65]
    excluded = {c.name for c in ranking if c.excluded}
    assert "Quadrupole time-of-flight mass spectrometer" in excluded  # not FT
    top = ranked[0]
    assert top.daq["name"] == "Transient capture unit" and top.bonus == bm.ROOM_DAQ_BONUS
    assert ranked[2].daq is None  # Lab B has no transient capture unit
    fia = next(m for m in top.matches if "FIA-MRMS" in m["capability"])
    assert fia["confidence"] == 0.85 and fia["source"] == "kb_vendor_doc"
    assert fia["last_validated"]  # edge provenance carried through


def test_overlay_is_local_proposed_inference():
    spec, _, ov = _spec(ts=1)
    assert ov["confidence"] == 0.5 and ov["source"] == "daqiri_overlay_inference"
    assert ov["status"] == "proposed" and ov["written_to_graph"] is False
    assert ov["edge_node"] == "DGX Spark (GB10)"
    assert ov["tap_point"].startswith("Transient capture unit")
    assert "planning estimate" in ov["rate_basis"]
    assert ov["eligible"] is True
    assert spec["intent"]["facets_unmet_by_graph"] == ["latency"]


def test_run_spec_written_with_gate_and_provenance(tmp_path):
    spec, _, _ = _spec(gate_engine="decider", ts=1793790000)
    path = bm.write_run_spec(spec, str(tmp_path))
    assert path.endswith("registry-fticr-metab-1793790000.yaml")
    loaded = yaml.safe_load(open(path))
    assert loaded["gate_engine"] == "decider"
    assert loaded["triage"]["gate_engine"] == "decider"
    assert loaded["source"]["instrument"] == TOP3[0]
    assert loaded["source"]["room"] == "Lab A"
    assert loaded["source"]["daq"] == "Transient capture unit"
    assert loaded["edge"]["stream_type"] == "socket"
    prov = loaded["provenance"]
    assert prov["overlay"] == "daqiri_overlay_inference@0.5"
    assert prov["matched_capabilities"] and all("confidence" in m and "source" in m
                                               for m in prov["matched_capabilities"])
    assert [r["instrument"] for r in prov["ranking"]][0] == TOP3[0]


def test_cli_offline(tmp_path, capsys):
    assert bm.main(["--runs-dir", str(tmp_path), "--snapshot", SAMPLE]) == 0
    out = capsys.readouterr().out
    assert "NOT written to Neptune" in out
    assert len(os.listdir(tmp_path)) == 1


def test_no_live_endpoint_or_flag():
    with pytest.raises(SystemExit):
        bm.build_parser().parse_args(["--live"])
    src = open(bm.__file__).read()
    assert "http://" not in src and "https://" not in src


def test_no_match_raises():
    with pytest.raises(ValueError):
        _spec(request="cryo-EM tomography of membranes", ts=1)


def test_snapshot_untouched():
    before = open(SAMPLE, "rb").read()
    _spec(ts=2)
    assert open(SAMPLE, "rb").read() == before
    assert json.loads(before)["snapshot_meta"]["counts"]["mass_spec_chain"] == 10


def test_sample_is_the_synthetic_generator_output():
    """The committed sample must be exactly what the input-free generator writes."""
    spec = importlib.util.spec_from_file_location("gen", GENERATOR)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    assert json.load(open(SAMPLE)) == gen.build()
    assert json.load(open(SAMPLE))["snapshot_meta"]["source"].startswith("Synthetic")


def test_sample_has_no_unit_identifiers():
    for inst in bm.load_snapshot(SAMPLE)["instruments"]:
        for f in ("serial_number", "assettag", "manufacturer", "model", "building"):
            assert f not in inst
