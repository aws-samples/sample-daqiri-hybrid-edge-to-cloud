"""bench/e2e_table.py builds the per-stage table from committed results (no AWS)."""

from __future__ import annotations

import os
import subprocess  # nosec B404 - fixed argv list, no shell
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run() -> str:
    env = {**os.environ, "PYTHONPATH": ROOT}
    # Fixed argv (sys.executable and a literal module name): no user input, no shell.
    out = subprocess.run(  # nosec B603  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        [sys.executable, "-m", "bench.e2e_table"], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=60, check=True)
    return out.stdout


def test_table_has_both_gate_columns_and_stages():
    text = _run()
    lines = [ln for ln in text.splitlines() if ln.startswith("| ")]
    assert lines[0] == "| Stage | Where it runs | CNN gate path | Decider 2B path | Source file |"
    rows = [ln for ln in lines[1:] if not ln.startswith("|---")]
    assert len(rows) >= 15
    for ln in rows:  # five cells per row, no unescaped pipe inside a cell
        assert ln.replace("\\|", "").count("|") == 6, ln
    stages = [ln.split(" | ")[0][2:] for ln in rows]
    assert any(s.startswith("Gate latency per 32-spectrum window") for s in stages)
    assert any(s.startswith("Retrain") for s in stages)
    assert "not measured" in text
    assert "derived" in text


def test_measured_gate_numbers_come_from_the_result_files():
    text = _run()
    gate = next(ln for ln in text.splitlines() if "(live loop)" in ln and "p50 / p95" in ln)
    assert "live r1 0.335 / 0.404 ms" in gate  # closed_loop_live/r1 summary
    assert "live d1 112.516 / 113.588 ms" in gate  # closed_loop_live/d1 summary
    assert "Sources:" in text and "- S1: `data/results/" in text


def test_committed_doc_matches_generated_table():
    with open(os.path.join(ROOT, "docs/benchmarks/END_TO_END.md")) as f:
        doc = f.read()
    begin = "<!-- BEGIN GENERATED TABLE: bench/e2e_table.py -->\n"
    body = doc[doc.index(begin) + len(begin):doc.index("<!-- END GENERATED TABLE -->")]
    assert body.strip() == _run().strip(), "regenerate: python -m bench.e2e_table"
