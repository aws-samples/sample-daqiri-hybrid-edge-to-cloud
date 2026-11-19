"""Full closed loop, offline: real receiver socket + outer loop + edge loop.

edge run 1 (v0 pulled from the receiver) escalates the novel compound ->
receiver lands escalations in the store -> outer loop labels them from verdicts,
retrains, publishes v1 -> edge pulls v1 at the end of run 1 -> edge run 2 on the
same stream decides the novel compound locally.

The reasoner here is the labeled offline fallback (peak matching), so this test
needs no AWS. The live demo swaps in Claude on Bedrock with --live.
"""

from __future__ import annotations

import argparse
import socket
import threading

from cloud import outer_loop
from edge import edge_loop
from receiver import receiver as receiver_mod
from workflow.workflow import MemStore


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_receiver(store) -> int:
    port = _free_port()
    args = argparse.Namespace(bucket="mem", prefix="runs", region=None, bind="127.0.0.1",
                              port=port, run_id=None, verbose=False, conn_timeout=30.0)
    ready = threading.Event()
    threading.Thread(
        target=receiver_mod.serve_forever,
        kwargs={"args": args, "sink": receiver_mod.StoreSink(store),
                "max_connections": 20, "ready": ready},
        daemon=True,
    ).start()
    assert ready.wait(5)
    return port


def _edge(port: int, model_dir: str, out_dir: str, run_id: str, pull_first: bool) -> dict:
    argv = ["--source", "simulation", "--cloud-host", "127.0.0.1", "--cloud-port", str(port),
            "--model-dir", model_dir, "--run-id", run_id, "--windows", "24",
            "--seed", "7", "--out-dir", out_dir, "--device", "cpu"]
    if pull_first:
        argv.append("--pull-first")
    return edge_loop.run(edge_loop.build_parser().parse_args(argv))


def test_closed_loop_edge_gets_smarter(tmp_path):
    store = MemStore()
    port = _start_receiver(store)
    v0 = outer_loop.bootstrap(store, epochs=8, seed=0, device="cpu", eval_per_class=40)
    assert v0  # v0 published to models/latest.json

    model_dir, out = str(tmp_path / "model"), str(tmp_path / "out")
    r1 = _edge(port, model_dir, out, "r1-test", pull_first=True)
    assert r1["escalated"] > 0, "v0 must escalate the novel compound"
    assert r1["escalation_rate"] > 0.1

    cycle = outer_loop.run_cycle(store, ["r1-test"], outer_loop.make_reasoner(
        live=False, model="unused", region="us-west-2"), epochs=8, seed=0,
        device="cpu", eval_per_class=40)
    assert cycle["verdict_accuracy"]["novel_called"] > 0  # verdicts found the new compound
    assert cycle["reasoner_source"] == "fallback"  # offline fallback, labeled as such

    # Run 2: edge asks for the new model first (it was published after run 1
    # finished its own model exchange), then the same stream.
    r2 = _edge(port, model_dir, out, "r2-test", pull_first=True)
    assert r2["model_id_before"] != r1["model_id_before"]
    assert r2["escalation_rate"] < r1["escalation_rate"]
    assert r2["escalation_rate"] <= 0.05
