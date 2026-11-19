"""End-to-end test of the whole pipeline over a real loopback socket.

A producer thread connects to the receiver's listening socket, streams reduced
frames, and the receiver drains them into an in-memory fake sink. This exercises
protocol framing, reorder/quantize/compress, the socket transport, and the
receiver reassembly -- everything except the real S3 call (covered separately
with moto). No AWS credentials required.
"""

from __future__ import annotations

import argparse
import socket
import threading

from edge.reduce import inflate_chunk
from producer import producer as producer_mod
from receiver import receiver as receiver_mod


class FakeSink:
    """In-memory stand-in for S3Sink."""

    def __init__(self):
        self.chunks = {}
        self.manifest = None

    def put_chunk(self, run_id, seq_lo, seq_hi, body):
        key = f"{run_id}/chunk-{seq_lo:09d}-{seq_hi:09d}.bin"
        self.chunks[key] = body
        return key

    def put_manifest(self, run_id, manifest):
        self.manifest = manifest
        return f"{run_id}/_manifest.json"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_producer_to_receiver_end_to_end():
    port = _free_port()
    sink = FakeSink()

    recv_args = argparse.Namespace(
        bucket="x", prefix="runs", region=None, bind="127.0.0.1",
        port=port, run_id="testrun", verbose=False,
    )

    manifest_holder = {}

    def serve():
        manifest_holder["m"] = receiver_mod.serve_once(recv_args, sink=sink)

    server = threading.Thread(target=serve, daemon=True)
    server.start()

    prod_args = producer_mod.build_parser().parse_args(
        ["--host", "127.0.0.1", "--port", str(port),
         "--windows", "10", "--packets-per-window", "32",
         "--width", "256", "--jitter", "4"]
    )
    # The receiver accepts exactly one connection, so we must not open a probe
    # socket (it would steal the accept slot). Instead retry the real producer
    # run until the listener is bound.
    import time

    last_err = None
    for _ in range(100):
        try:
            producer_mod.run(prod_args)
            last_err = None
            break
        except (ConnectionRefusedError, OSError) as exc:
            last_err = exc
            time.sleep(0.02)
    assert last_err is None, f"producer never connected: {last_err}"
    server.join(timeout=10)

    m = manifest_holder["m"]
    assert m["chunks"] == 10
    assert len(sink.chunks) == 10
    assert m["reduction_ratio"] > 1.0
    assert sink.manifest is not None

    # Every landed chunk must inflate cleanly with the right shape.
    for body in sink.chunks.values():
        tensor, meta = inflate_chunk(body)
        assert tensor.shape == (32, 256)
