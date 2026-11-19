"""Localhost stand-in for the cloud receiver (smoke/tests only, NOT the real cloud).

Speaks the closed-loop frame protocol on 127.0.0.1: counts ESCALATION frames,
answers MODEL_REQUEST with MODEL (a bundle file you supply) or NO_UPDATE, and
writes a small JSON log per connection on EOS. No S3, no Bedrock, no training.

    python scripts/fake_cloud.py --port 9000 --bundle new_bundle.bin --connections 1
    python scripts/fake_cloud.py --port 9000 --corrupt-sha   # test the edge's sha check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from edge.protocol import (FrameKind, encode_frame, pack_blob, read_frame,  # noqa: E402
                           recv_exactly_from_socket, unpack_blob)


class FakeCloud:
    def __init__(self, port: int = 0, bundle: bytes | None = None, corrupt_sha: bool = False,
                 log_dir: str | None = None):
        self.bundle = bundle
        self.corrupt_sha = corrupt_sha
        self.log_dir = log_dir
        self.sessions: list[dict] = []
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))  # loopback only
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]

    def _model_id(self) -> str | None:
        if not self.bundle:
            return None
        meta, _ = unpack_blob(self.bundle)
        return meta["model_id"]

    def handle(self, conn) -> dict:
        recv = recv_exactly_from_socket(conn)
        s = {"escalations": [], "model_request": None, "reply": None, "eos": False}
        while True:
            kind, payload = read_frame(recv)
            if kind == FrameKind.ESCALATION:
                header, body = unpack_blob(payload)
                s["escalations"].append({**header, "chunk_bytes": len(body)})
            elif kind == FrameKind.MODEL_REQUEST:
                header, _ = unpack_blob(payload)
                s["model_request"] = header
                mid = self._model_id()
                if self.bundle and mid != header.get("current_model_id"):
                    sha = hashlib.sha256(self.bundle).hexdigest()
                    if self.corrupt_sha:
                        sha = "0" * 64
                    conn.sendall(encode_frame(FrameKind.MODEL, pack_blob(
                        {"model_id": mid, "sha256": sha, "bytes": len(self.bundle)},
                        self.bundle)))
                    s["reply"] = "MODEL"
                else:
                    conn.sendall(encode_frame(FrameKind.NO_UPDATE, pack_blob(
                        {"model_id": header.get("current_model_id")})))
                    s["reply"] = "NO_UPDATE"
            elif kind == FrameKind.EOS:
                s["eos"] = True
                break
        conn.close()
        self.sessions.append(s)
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, f"fake_cloud_{len(self.sessions)}.json"), "w") as f:
                json.dump(s, f, indent=1)
        return s

    def serve(self, connections: int) -> None:
        for _ in range(connections):
            conn, _ = self.srv.accept()
            self.handle(conn)
        self.srv.close()

    def serve_in_thread(self, connections: int) -> threading.Thread:
        t = threading.Thread(target=self.serve, args=(connections,), daemon=True)
        t.start()
        return t


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--bundle", default=None, help="bundle.bin to offer on MODEL_REQUEST")
    p.add_argument("--corrupt-sha", action="store_true")
    p.add_argument("--connections", type=int, default=1)
    p.add_argument("--log-dir", default=None)
    a = p.parse_args(argv)
    bundle = open(a.bundle, "rb").read() if a.bundle else None
    fc = FakeCloud(a.port, bundle, a.corrupt_sha, a.log_dir)
    print(f"fake cloud listening on 127.0.0.1:{fc.port}", flush=True)
    fc.serve(a.connections)
    for s in fc.sessions:
        print(json.dumps({"escalations": len(s["escalations"]), "reply": s["reply"],
                          "eos": s["eos"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
