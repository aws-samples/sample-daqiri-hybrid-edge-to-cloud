"""Demo driver: dry-run command plan, results table, and the full offline sequence."""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from demo import run_demo

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.path.join(HERE, "data", "results", "closed_loop_live")


def _cfg(tmp_path, *extra):
    return run_demo.build_parser().parse_args(
        ["--runs-dir", str(tmp_path / "runs"), "--results-root", str(tmp_path / "results"),
         "--ts", "1793790000", *extra])


def test_dry_run_runs_nothing_and_plans_every_stage(tmp_path, monkeypatch, capsys):
    def _boom(*a, **k):
        raise AssertionError("dry-run must not execute commands")
    monkeypatch.setattr(subprocess, "run", _boom)
    res = run_demo.run(_cfg(tmp_path, "--dry-run", "--gate", "decider", "--bucket", "bkt",
                            "--instance", "i-0123456789abcdef0", "--profile", "demo-profile"))
    out = capsys.readouterr().out
    cmds = res["commands"]
    flat = [" ".join(c) for c in cmds]
    ssh_cmds = [c for c in cmds if c[0] == "ssh"]
    assert ssh_cmds
    for c in ssh_cmds:
        assert c[1:9] == run_demo.SSH_OPTS
        assert "BatchMode" not in " ".join(c)
    assert not any("s3 cp" in f for f in flat)
    ssm = [c for c in cmds if c[:3] == ["aws", "ssm", "send-command"]]
    assert len(ssm) == 2  # bootstrap + outer loop
    assert all("i-0123456789abcdef0" in c and "demo-profile" in c for c in ssm)
    assert "--bootstrap" in " ".join(ssm[0]) and "--live" in " ".join(ssm[1])
    assert "/dev/tcp" not in " ".join(flat)
    assert "python3 -c" in flat[0]  # remote socket probe
    runs = [f for f in flat if "spark_edge_live.sh" in f]
    assert len(runs) == 2 and runs[0].endswith("fresh") and not runs[1].endswith("fresh")
    assert all("GATE_ENGINE=decider" in f for f in runs)
    assert "[7/7] results" in out and "table not built" in out
    assert os.path.exists(res["spec_path"])  # Instrument Registry stage is local, still runs


def test_preflight_failure_prints_restart(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_demo, "port_open", lambda *a, **k: False)
    with pytest.raises(run_demo.StageError):
        run_demo.preflight(_cfg(tmp_path), run_demo.Runner(dry_run=False))
    assert run_demo.SSM_RESTART in capsys.readouterr().out


def test_results_table_from_recorded_live_summaries(tmp_path):
    s1 = json.load(open(os.path.join(LIVE, "r1-1793792250_summary.json")))
    s2 = json.load(open(os.path.join(LIVE, "r2-1793792345_summary.json")))
    cycle = {"cycle_id": "c1", "verdict_accuracy": {"scored": 10, "correct": 10,
             "novel_recall": 1.0, "novel_precision": 1.0},
             "reasoner_source": "bedrock:x", "train_seconds": 3.09, "device": "cuda",
             "test_accuracy": 1.0}
    a, b = run_demo.edge_row(s1), run_demo.edge_row(s2)
    assert a["escalation_rate"] == "25%" and b["escalation_rate"] == "0%"
    assert a["known_accuracy"] == "30 of 30"
    assert a["datagrams"] == "1280 / 1280, 0 dropped"
    assert b["novel"].startswith("0 escalated, 10 correct")
    assert a["gate_latency"] == "0.335 / 0.404 ms"
    assert "10 of 10" in run_demo.cycle_row(cycle)["verdicts"]


def test_last_json_picks_cycle_summary():
    text = 'epoch 1\n{"x": 1}\nnoise\n{\n  "cycle_id": "c9",\n  "escalations": 3\n}\n'
    assert run_demo.last_json(text, "cycle_id") == {"cycle_id": "c9", "escalations": 3}


def test_offline_demo_end_to_end(tmp_path):
    pytest.importorskip("torch")
    res = run_demo.run(_cfg(tmp_path, "--offline", "--windows", "24", "--epochs", "6"))
    assert res["mode"] == "offline"
    r1, r2, cyc = res["run1"], res["run2"], res["cycle"]
    assert r1["escalated"] > 0
    assert r2["escalation_rate"] < r1["escalation_rate"] and r2["escalation_rate"] <= 0.05
    assert cyc["reasoner_source"] == "fallback"  # labeled, never passed off as Claude
    out = res["out_dir"]
    for f in ("RESULTS.md", "results.json", "run1_summary.json", "run2_summary.json",
              "cycle_summary.json", "registry-fticr-metab-1793790000.yaml"):
        assert os.path.exists(os.path.join(out, f)), f
    md = open(os.path.join(out, "RESULTS.md")).read()
    assert "fallback reasoner instead of Claude" in md and "15 T FTICR mass spectrometer" in md


@pytest.mark.parametrize("flag,value", [
    ("--instance", "-oProxyCommand=x"),
    ("--instance", "i-xyz"),
    ("--region", "--endpoint-url=http://x"),
    ("--profile", "-h"),
    ("--spark", "-oProxyCommand=x"),
    ("--spark", "user@host; reboot"),
    ("--bucket", "Bad_Bucket"),
])
def test_targets_are_validated_at_parse_time(flag, value):
    with pytest.raises(SystemExit):
        run_demo.build_parser().parse_args([f"{flag}={value}"])


@pytest.mark.parametrize("flag,value", [
    ("--instance", "i-0123456789abcdef0"),
    ("--region", "us-west-2"),
    ("--profile", "my.sso-profile_1"),
    ("--spark", "alice@spark-01.example.com"),
    ("--spark", "10.0.0.5"),
    ("--bucket", "my-landing-bucket-123456789012"),
])
def test_valid_targets_are_accepted(flag, value):
    assert getattr(run_demo.build_parser().parse_args([f"{flag}={value}"]), flag[2:]) == value


def test_ssh_argv_ends_options_before_the_host():
    cfg = run_demo.build_parser().parse_args(["--spark", "alice@spark-01"])
    argv = run_demo.ssh(cfg, "true")
    assert argv[-3:] == ["--", "alice@spark-01", "true"]
