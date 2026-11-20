"""Presenter TUI, driven headless with Textual's Pilot.

Covers REPLAY and OFFLINE to the final table, every decision point, the LIVE
path through the run_demo dry-run plan only (nothing remote executes), the
LIVE preflight failure panel, and redaction of Instrument Registry identifiers.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time

import pytest

pytest.importorskip("textual")

from demo import run_demo  # noqa: E402
from demo.presenter import backends, content, recorded  # noqa: E402
from demo.presenter.app import PresenterApp, main  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from demo import registry_match  # noqa: E402

# The snapshot the presenter reads (the synthetic sample). Its ids must never reach
# the screen.
SNAPSHOT = registry_match.DEFAULT_SNAPSHOT


def _app(tmp_path, **kw):
    return PresenterApp(pace=0, runs_dir=str(tmp_path / "runs"),
                        results_root=str(tmp_path / "res"), **kw)


async def _idle(app, pilot, timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        await pilot.pause(0.05)
        if not app.busy and not app.animating:
            return
    raise TimeoutError(f"stuck on {app.step}")


async def _pick(app, pilot, cid):
    """Highlight the option with id ``cid`` and press Enter."""
    from textual.widgets import OptionList  # noqa: PLC0415

    ol = app.query_one("#choices", OptionList)
    ids = [ol.get_option_at_index(i).id for i in range(ol.option_count)]
    assert cid in ids, (app.step, ids)
    ol.highlighted = ids.index(cid)
    await pilot.press("enter")
    await _idle(app, pilot)


def _screen_text(app) -> str:
    svg = app.export_screenshot()
    return re.sub(r"<[^>]+>", "", svg).replace("&#160;", " ")


def test_replay_path_reaches_every_decision_and_the_final_table(tmp_path):
    async def go():
        app = _app(tmp_path)
        seen = []
        async with app.run_test(size=(160, 45)) as pilot:
            await _idle(app, pilot)
            seen.append(app.step)                       # mode (decision)
            await _pick(app, pilot, "REPLAY")
            assert app.step == "preflight" and app.preflight_lines
            await pilot.press("enter"); await _idle(app, pilot)
            seen.append(app.step)                       # request (decision 1)
            await _pick(app, pilot, "preset")
            assert app.step == "registry" and app.spec["source"]["instrument"] == "15 T FTICR mass spectrometer"
            assert "LATENCY GAP" in _screen_text(app)
            await pilot.press("enter"); await _idle(app, pilot)
            seen.append(app.step)                       # gate (decision 2)
            await _pick(app, pilot, "both")
            assert app.step == "bootstrap" and app.v0
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "run1" and set(app.runs1) == {"cnn", "decider"}
            assert app.runs1["cnn"].escalated == 10
            await pilot.press("enter"); await _idle(app, pilot)
            seen.append(app.step)                       # escalations (decision 3)
            await _pick(app, pilot, "send")
            assert app.step == "outer"                  # decision 4: verdicts, retrain, sha
            text = _screen_text(app)
            assert "10 of 10 correct" in text and "sha256" in text
            c = app.cycles["cnn"]
            assert c.bundle_sha.startswith("1c4d86df")  # demo_1793797453 cycle
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "run2" and app.runs2["cnn"].escalated == 0
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "results"
            await pilot.press("enter"); await _idle(app, pilot)
            seen.append(app.step)                       # deep dives (decision 5)
            for key, _label in content.DIVE_OPTIONS[:-1]:
                await _pick(app, pilot, key)
                assert app.step == key
                assert "Could not draw" not in _screen_text(app)
                await pilot.press("b"); await pilot.pause(0.05)
                assert app.step == "deepdives"
            await _pick(app, pilot, "final")
            text = _screen_text(app)
            assert app.step == "final" and "Before / after" in text
            assert "25%" in text and "0%" in text and "Strands Decider 2B" in text
            assert "Could not draw" not in text
        assert seen == ["mode", "request", "gate", "escalations", "deepdives"]
    asyncio.run(go())


def test_offline_path_labels_simulation_and_falls_back_to_cnn(tmp_path):
    pytest.importorskip("torch")

    async def go():
        app = _app(tmp_path, windows=24, epochs=3)
        async with app.run_test(size=(160, 45)) as pilot:
            await _idle(app, pilot)
            await _pick(app, pilot, "OFFLINE")
            assert "OFFLINE SIMULATION" in _screen_text(app)
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "preset")
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "decider")
            assert app.gates == ["cnn"]                 # Decider runs only on the Spark
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "run1"
            assert "fell back to CNN" in _screen_text(app)
            r1 = app.runs1["cnn"]
            assert r1.status == "sim" and r1.escalated > 0
            assert "decisions log" in r1.rows_source
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "send")
            c = app.cycles["cnn"]
            assert c.reasoner_source == "fallback" and c.status == "sim"
            assert c.bundle_sha and len(c.bundle_sha) == 64
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.runs2["cnn"].escalation_rate < r1.escalation_rate
            await pilot.press("enter"); await _idle(app, pilot)
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "final")
            text = _screen_text(app)
            assert "OFFLINE SIMULATION" in text and "Before / after" in text
            assert "simulation source, no DAQIRI" in text
    asyncio.run(go())


def test_live_dry_run_runs_nothing_remote_and_never_crashes(tmp_path, monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("dry run must not execute commands")
    monkeypatch.setattr(subprocess, "run", _boom)

    async def go():
        app = _app(tmp_path, dry_run=True)
        async with app.run_test(size=(160, 45)) as pilot:
            await _idle(app, pilot)
            await _pick(app, pilot, "LIVE")
            assert app.backend.cfg.dry_run and app.backend.cfg.seed == 7
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "preset")
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "both")
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "run1"
            assert "Dry run" in _screen_text(app)
            flat = [" ".join(c) for c in app.backend.s.r.commands]
            runs = [f for f in flat if "spark_edge_live.sh" in f]
            assert any("GATE_ENGINE=cnn" in f for f in runs)
            assert any("GATE_ENGINE=decider" in f for f in runs)
            assert all("SEED=7" in f for f in runs)
            assert sum("send-command" in f for f in flat) == 1  # bootstrap only so far
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "escalations"
            await pilot.press("d"); await _idle(app, pilot)
            await _pick(app, pilot, "final")
            assert "table is empty" in _screen_text(app)
    asyncio.run(go())


def test_live_preflight_failure_shows_restart_and_switches_to_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(run_demo, "port_open", lambda *a, **k: False)

    async def go():
        app = _app(tmp_path)
        async with app.run_test(size=(160, 45)) as pilot:
            await _idle(app, pilot)
            await _pick(app, pilot, "LIVE")
            assert "preflight" in app.errors
            text = _screen_text(app)
            assert "STEP FAILED" in text and "start-session" in text
            await _pick(app, pilot, "to_replay")
            assert app.mode == "REPLAY" and app.step == "preflight" and not app.errors
    asyncio.run(go())


def test_replay_key_switches_mid_flow_and_keeps_place(tmp_path):
    async def go():
        app = _app(tmp_path, dry_run=True)
        async with app.run_test(size=(160, 45)) as pilot:
            await _idle(app, pilot)
            await _pick(app, pilot, "OFFLINE")
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "custom")
            assert app.custom_mode
            await pilot.press(*"FTICR metabolomics real-time triage")
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "registry" and app.request.startswith("FTICR")
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "cnn")
            assert app.step == "bootstrap"
            await pilot.press("r"); await _idle(app, pilot)
            assert app.mode == "REPLAY" and app.step == "bootstrap" and app.v0
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "run1" and app.runs1["cnn"].run_id.startswith("r1-")
    asyncio.run(go())


def test_warmup_screen_explains_and_runs_dry(tmp_path, monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("dry run must not execute commands")
    monkeypatch.setattr(subprocess, "run", _boom)

    async def go():
        app = _app(tmp_path, dry_run=True)
        async with app.run_test(size=(160, 45)) as pilot:
            await _idle(app, pilot)
            await _pick(app, pilot, "WARMUP")
            assert app.step == "warmup" and "Preflight only" in _screen_text(app)
            await _pick(app, pilot, "boot")
            assert "warmup" in app.done
            await pilot.press("enter"); await _idle(app, pilot)
            assert app.step == "mode"
    asyncio.run(go())
    assert main(["--warmup", "--bootstrap", "--dry-run"]) == 0


def test_warmup_v0_is_offered_only_while_valid(tmp_path):
    cfg = backends.make_cfg(results_root=str(tmp_path))
    assert backends.read_warmup(cfg) is None
    backends.write_warmup(cfg, bootstrap="clf-x")
    assert backends.read_warmup(cfg)["v0_model_id"] == "clf-x"
    backends.clear_warmup(cfg)  # an outer loop published v1
    assert backends.read_warmup(cfg) is None


def _identifiers() -> list[str]:
    snap = json.load(open(SNAPSHOT))
    vals = []
    for inst in snap["instruments"]:
        for k in ("serial_number", "assettag", "id", "_graph_vertex_id"):
            v = inst.get(k)
            if v:
                vals.append(str(v))
    return vals


def test_registry_screen_never_shows_serials_asset_tags_or_ids(tmp_path):
    ids = _identifiers()
    assert ids

    async def go():
        app = _app(tmp_path)
        texts = []
        async with app.run_test(size=(160, 45)) as pilot:
            await _idle(app, pilot)
            await _pick(app, pilot, "REPLAY")
            await pilot.press("enter"); await _idle(app, pilot)
            await _pick(app, pilot, "preset")
            for toggle in ("", "n"):  # with and without presenter notes
                if toggle:
                    await pilot.press(toggle); await pilot.pause(0.05)
                texts.append(_screen_text(app))
            for small in ((100, 30), (200, 60)):
                await pilot.resize_terminal(*small)
                await pilot.pause(0.1)
                texts.append(_screen_text(app))
        return texts

    for text in asyncio.run(go()):
        assert "15 T FTICR mass spectrometer" in text
        for v in ids:
            assert not re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", text), v
        assert "serial" not in text.lower() and "assettag" not in text.lower()


def test_recorded_sources_parse_and_agree():
    for src in recorded.SOURCES:
        for gate in ("cnn", "decider"):
            r1, r2 = recorded.edge_run(gate, 1, src), recorded.edge_run(gate, 2, src)
            assert (r1.escalated, r2.escalated) == (10, 0)
            assert len(r1.rows) == 40 and sum(r.decision == "escalated" for r in r1.rows) == 10
            c = recorded.cycle(gate, src)
            assert (c.correct, c.scored) == (10, 10) and len(c.bundle_sha) == 64
            assert c.bundle_sha == r2.pulled_sha()
    assert recorded.LIVE_DURATION_S == {"cnn": 106, "decider": 181}
    b = recorded.reorder_benchmark()
    assert b["packets"] == 118611968 and b["timeouts"] == 0 and round(b["gbps"]) == 95
    assert recorded.decider_margin() == (0.483, 0.412)


def test_live_backend_refuses_another_seed():
    cfg = backends.make_cfg(dry_run=True)
    cfg.seed = 11
    with pytest.raises(ValueError):
        backends.LiveBackend(cfg)


def test_auto_researcher_name_is_one_constant():
    assert content.AUTO_RESEARCHER_OWNER in content.callout("dive_next", None).what
