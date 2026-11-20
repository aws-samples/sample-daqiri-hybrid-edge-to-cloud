"""Receiver closed-loop frames over a real localhost socket, MemStore-backed.

Covers ESCALATION landing, MODEL_REQUEST -> MODEL (sha256 verified),
MODEL_REQUEST -> NO_UPDATE when the edge is current or nothing is published,
and the escalation manifest written on EOS. No AWS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import threading

import numpy as np

from edge.protocol import (FrameKind, encode_frame, pack_blob, read_frame,
                           recv_exactly_from_socket, unpack_blob)
from edge.reduce import RawPacket, reduce_window
from receiver import receiver as receiver_mod
from workflow.workflow import MemStore


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _chunk(window: int, rng) -> bytes:
    pk = [RawPacket(seq=window * 32 + i, samples=rng.normal(0, 1, 512).astype(np.float32))
          for i in range(32)]
    return reduce_window(pk)


def _start(sink, n_conns: int):
    port = _free_port()
    args = argparse.Namespace(bucket="mem", prefix="runs", region=None, bind="127.0.0.1",
                              port=port, run_id="conn", verbose=False, conn_timeout=10.0)
    ready = threading.Event()
    out = {}

    def run():
        out["m"] = receiver_mod.serve_forever(args, sink=sink, max_connections=n_conns,
                                              ready=ready)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(5)
    return port, t, out


def _model_request(sock, current):
    sock.sendall(encode_frame(FrameKind.MODEL_REQUEST, pack_blob({"current_model_id": current})))
    kind, payload = read_frame(recv_exactly_from_socket(sock))
    return kind, *unpack_blob(payload)


def _publish(store, model_id: str, body: bytes):
    key = f"models/{model_id}/bundle.bin"
    store.put_bytes(key, body)
    store.put_bytes("models/latest.json", json.dumps(
        {"model_id": model_id, "key": key, "sha256": hashlib.sha256(body).hexdigest()}).encode())


def test_escalations_land_and_model_served_then_no_update():
    store = MemStore()
    sink = receiver_mod.StoreSink(store)
    bundle = pack_blob({"model_id": "clf-test"}, b"weights" * 100)
    _publish(store, "clf-test", bundle)
    rng = np.random.default_rng(0)
    port, t, out = _start(sink, n_conns=2)

    # Connection 1: 3 escalations, then a model request from an edge on v0.
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        for w in (3, 7, 9):
            hdr = {"run_id": "r1-test", "window": w, "seq_lo": w * 32, "seq_hi": w * 32 + 31,
                   "edge_model_id": "clf-v0", "predicted": 2, "confidence": 0.4,
                   "max_similarity": 0.5, "reason": "unknown", "ground_truth_for_scoring": 4}
            s.sendall(encode_frame(FrameKind.ESCALATION, pack_blob(hdr, _chunk(w, rng))))
        kind, header, body = _model_request(s, "clf-v0")
        s.sendall(encode_frame(FrameKind.EOS, b""))
    assert kind is FrameKind.MODEL
    assert header["model_id"] == "clf-test"
    assert header["bytes"] == len(body) == len(bundle)
    assert header["sha256"] == hashlib.sha256(body).hexdigest()

    # Connection 2: edge already current -> NO_UPDATE.
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        kind, header, body = _model_request(s, "clf-test")
        s.sendall(encode_frame(FrameKind.EOS, b""))
    assert kind is FrameKind.NO_UPDATE
    assert header == {"model_id": "clf-test"} and body == b""
    t.join(10)

    for w in (3, 7, 9):
        assert f"escalations/r1-test/{w:05d}.bin" in store.objects
        h = json.loads(store.objects[f"escalations/r1-test/{w:05d}.json"])
        assert h["window"] == w and h["ground_truth_for_scoring"] == 4
    man = json.loads(store.objects["escalations/r1-test/_manifest.json"])
    assert man["escalations"] == 3 and man["windows"] == [3, 7, 9]
    assert man["model_exchange"]["reply"] == "MODEL"
    assert out["m"][0]["escalations"] == 3


def test_no_update_when_nothing_published_and_tensor_path_kept():
    store = MemStore()
    sink = receiver_mod.StoreSink(store)
    port, t, _ = _start(sink, n_conns=1)
    rng = np.random.default_rng(1)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(encode_frame(FrameKind.TENSOR, _chunk(0, rng)))
        kind, header, _ = _model_request(s, None)
        s.sendall(encode_frame(FrameKind.EOS, b""))
    t.join(10)
    assert kind is FrameKind.NO_UPDATE and header["model_id"] is None
    assert any(k.startswith("runs/conn-0/chunk-") for k in store.objects)
    assert "runs/conn-0/_manifest.json" in store.objects
