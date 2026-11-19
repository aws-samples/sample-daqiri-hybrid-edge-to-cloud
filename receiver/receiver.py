"""Receiver: WAN socket -> S3 landing zone.

This is the cloud-facing half of the hybrid PoC. It runs on the EC2
GPU instance, listens on a TCP port, reads reduced frames (edge.protocol),
verifies/inflates them, and writes each reduced chunk to the S3 landing bucket.

It is intentionally agnostic to WHO is producing: the synthetic producer today,
DAQIRI's socket TX on the DGX Spark later. The frame contract is the only thing
both sides share.

S3 object layout:
    s3://<bucket>/<prefix>/<run_id>/chunk-<seq_lo>-<seq_hi>.bin
    s3://<bucket>/<prefix>/<run_id>/_manifest.json   (written on EOS)

Closed loop (docs/CLOSED_LOOP_CONTRACT.md):
    ESCALATION     -> escalations/<run_id>/<window:05d>.bin + .json
    MODEL_REQUEST  -> reply MODEL (models/latest.json bundle) or NO_UPDATE
    EOS            -> escalations/<run_id>/_manifest.json

Usage:
    python -m receiver.receiver --bucket <bucket> \
        --prefix runs --port 9000 --region us-west-2
    # EC2 closed loop (ingest_mode=ssm: loopback, reached via SSM port forwarding):
    python -m receiver.receiver --serve-forever --bind 127.0.0.1 --port 9000 \
        --store boto3 --bucket <bucket> --region us-west-2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
import time
import uuid

try:
    from edge.protocol import (FrameKind, ProtocolError, encode_frame, pack_blob,
                               read_frame, recv_exactly_from_socket, safe_id,
                               unpack_blob)
    from edge.reduce import inflate_chunk
except ModuleNotFoundError:  # pragma: no cover - script-path convenience
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.protocol import (FrameKind, ProtocolError, encode_frame, pack_blob,
                               read_frame, recv_exactly_from_socket, safe_id,
                               unpack_blob)
    from edge.reduce import inflate_chunk


class S3Sink:
    """Writes reduced chunks to S3. Isolated so tests can swap in a fake."""

    def __init__(self, bucket: str, prefix: str, region: str | None = None):
        import boto3  # imported lazily so unit tests need no AWS deps

        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.s3 = boto3.client("s3", region_name=region)

    def put_chunk(self, run_id: str, seq_lo: int, seq_hi: int, body: bytes) -> str:
        key = f"{self.prefix}/{run_id}/chunk-{seq_lo:09d}-{seq_hi:09d}.bin"
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body)
        return key

    def put_manifest(self, run_id: str, manifest: dict) -> str:
        key = f"{self.prefix}/{run_id}/_manifest.json"
        self.s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=json.dumps(manifest, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return key


class CliS3Sink:
    """Writes reduced chunks to S3 via the ``aws`` CLI.

    Used for local sandbox runs where credentials are vended into a profile the
    CLI resolves but an embedded SDK session may not (session-scoped credential
    files). On the EC2 receiver this is unnecessary -- the instance role is
    resolved natively from IMDS by :class:`S3Sink`. Selectable with --sink cli.
    """

    def __init__(self, bucket: str, prefix: str, region: str | None = None):
        import shutil
        import subprocess  # noqa: S404  # nosec B404 - invoking the trusted aws CLI only

        if shutil.which("aws") is None:
            raise RuntimeError("aws CLI not found on PATH for CliS3Sink")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.region = region
        self._run = subprocess.run

    def _cp(self, body: bytes, key: str, content_type: str | None = None) -> None:
        cmd = ["aws", "s3", "cp", "-", f"s3://{self.bucket}/{key}"]
        if self.region:
            cmd += ["--region", self.region]
        if content_type:
            cmd += ["--content-type", content_type]
        # Stream the body to the CLI over stdin; the CLI resolves credentials.
        proc = self._run(cmd, input=body, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"aws s3 cp failed for {key}: {proc.stderr.decode(errors='replace')}"
            )

    def put_chunk(self, run_id: str, seq_lo: int, seq_hi: int, body: bytes) -> str:
        key = f"{self.prefix}/{run_id}/chunk-{seq_lo:09d}-{seq_hi:09d}.bin"
        self._cp(body, key)
        return key

    def put_manifest(self, run_id: str, manifest: dict) -> str:
        key = f"{self.prefix}/{run_id}/_manifest.json"
        self._cp(
            json.dumps(manifest, indent=2).encode("utf-8"),
            key,
            content_type="application/json",
        )
        return key


class StoreSink:
    """Sink + closed-loop store over any object store with put_bytes/get_bytes.

    Wraps ``workflow.workflow`` stores: :class:`~workflow.workflow.MemStore` in
    tests, :class:`~workflow.workflow.S3Store` (boto3, instance role) on EC2,
    or the CLI store in the sandbox. TENSOR chunks keep the original
    ``<prefix>/<run_id>/chunk-...`` layout; closed-loop objects use the contract
    layout (``escalations/``, ``models/``).
    """

    def __init__(self, store, prefix: str = "runs"):
        self.store = store
        self.prefix = prefix.strip("/")

    @property
    def bucket(self) -> str:
        return getattr(self.store, "bucket", "?")

    # --- legacy TENSOR path (same interface as S3Sink) ---
    def put_chunk(self, run_id: str, seq_lo: int, seq_hi: int, body: bytes) -> str:
        key = f"{self.prefix}/{run_id}/chunk-{seq_lo:09d}-{seq_hi:09d}.bin"
        return self.store.put_bytes(key, body, content_type="application/octet-stream")

    def put_manifest(self, run_id: str, manifest: dict) -> str:
        key = f"{self.prefix}/{run_id}/_manifest.json"
        return self.store.put_bytes(key, json.dumps(manifest, indent=2).encode("utf-8"))

    # --- closed loop ---
    def put_escalation(self, header: dict, chunk: bytes) -> str:
        run_id = _safe_id(header["run_id"])
        base = f"{ESCALATION_PREFIX}/{run_id}/{int(header['window']):05d}"
        self.store.put_bytes(f"{base}.bin", chunk, content_type="application/octet-stream")
        self.store.put_bytes(f"{base}.json", json.dumps(header, indent=2).encode("utf-8"))
        return f"{base}.bin"

    def put_escalation_manifest(self, run_id: str, manifest: dict) -> str:
        key = f"{ESCALATION_PREFIX}/{_safe_id(run_id)}/_manifest.json"
        return self.store.put_bytes(key, json.dumps(manifest, indent=2).encode("utf-8"))

    def latest_model(self) -> dict | None:
        """``models/latest.json`` or None when no model has been published."""
        try:
            raw = self.store.get_bytes(f"{MODEL_PREFIX}/latest.json")
        except Exception:  # noqa: BLE001 - KeyError (mem) / NoSuchKey (S3)
            return None
        return json.loads(raw.decode("utf-8"))

    def get_bytes(self, key: str) -> bytes:
        return self.store.get_bytes(key)


ESCALATION_PREFIX = "escalations"
MODEL_PREFIX = "models"


_safe_id = safe_id  # shared rule, edge/protocol.py


def _model_reply(sink, request: dict) -> tuple[FrameKind, bytes, dict]:
    """Build the MODEL / NO_UPDATE reply to a MODEL_REQUEST."""
    current = request.get("current_model_id")
    latest = sink.latest_model() if hasattr(sink, "latest_model") else None
    if not latest or latest.get("model_id") == current:
        return FrameKind.NO_UPDATE, pack_blob({"model_id": current}), {
            "reply": "NO_UPDATE", "model_id": current}
    key = latest.get("key") or latest.get("model_key")
    bundle = sink.get_bytes(key)
    digest = hashlib.sha256(bundle).hexdigest()
    if latest.get("sha256") and latest["sha256"] != digest:
        # Pointer and object disagree: do not ship a bundle we cannot vouch for.
        return FrameKind.NO_UPDATE, pack_blob({"model_id": current,
                                               "error": "latest sha256 mismatch"}), {
            "reply": "NO_UPDATE", "model_id": current, "error": "sha256 mismatch"}
    header = {"model_id": latest["model_id"], "sha256": digest, "bytes": len(bundle)}
    return FrameKind.MODEL, pack_blob(header, bundle), {"reply": "MODEL", **header}


def handle_connection(conn: socket.socket, sink, run_id: str, verbose: bool) -> dict:
    """Drain one edge connection. Returns the run manifest.

    TENSOR frames land as before. ESCALATION frames land under
    ``escalations/<run_id>/``. A MODEL_REQUEST is answered on the same socket
    with MODEL or NO_UPDATE. EOS writes the manifest(s).
    """
    recv_exactly = recv_exactly_from_socket(conn)
    manifest = {
        "run_id": run_id,
        "chunks": 0,
        "reduced_bytes": 0,
        "raw_bytes": 0,
        "keys": [],
        "started": time.time(),
    }
    escalations: dict[str, list[dict]] = {}
    model_exchange = None
    edge_stats = None
    while True:
        kind, payload = read_frame(recv_exactly)
        if kind is FrameKind.EOS:
            if payload:
                try:
                    edge_stats, _ = unpack_blob(payload)
                except ProtocolError:
                    edge_stats = None
            break
        if kind is FrameKind.TENSOR:
            tensor, meta = inflate_chunk(payload)  # validates integrity end-to-end
            key = sink.put_chunk(run_id, meta["seq_lo"], meta["seq_hi"], payload)
            manifest["chunks"] += 1
            manifest["reduced_bytes"] += len(payload)
            manifest["raw_bytes"] += meta["raw_bytes"]
            manifest["keys"].append(key)
            if verbose:
                print(f"landed {key}  shape={meta['shape']}  reduced={len(payload)}B",
                      file=sys.stderr)
        elif kind is FrameKind.ESCALATION:
            header, chunk = unpack_blob(payload)
            _tensor, meta = inflate_chunk(chunk)  # integrity check before landing
            key = sink.put_escalation(header, chunk)
            rid = _safe_id(header["run_id"])
            escalations.setdefault(rid, []).append({
                "window": int(header["window"]), "key": key,
                "reason": header.get("reason"), "predicted": header.get("predicted"),
                "confidence": header.get("confidence"),
                "max_similarity": header.get("max_similarity"),
                "edge_model_id": header.get("edge_model_id"),
                "reduced_bytes": len(chunk), "raw_bytes": meta["raw_bytes"],
            })
            if verbose:
                print(f"escalation {key} reason={header.get('reason')}", file=sys.stderr)
        elif kind is FrameKind.MODEL_REQUEST:
            request, _ = unpack_blob(payload)
            reply_kind, reply_payload, model_exchange = _model_reply(sink, request)
            model_exchange["requested_current"] = request.get("current_model_id")
            conn.sendall(encode_frame(reply_kind, reply_payload))
            if verbose:
                print(f"model request -> {model_exchange['reply']}", file=sys.stderr)
        else:  # MODEL / NO_UPDATE are cloud->edge only
            raise ProtocolError(f"unexpected frame {kind.name} from edge")
    manifest["finished"] = time.time()
    manifest["reduction_ratio"] = manifest["raw_bytes"] / max(manifest["reduced_bytes"], 1)
    manifest["escalations"] = sum(len(v) for v in escalations.values())
    if model_exchange is not None:
        manifest["model_exchange"] = model_exchange
    if manifest["chunks"] or not escalations:
        sink.put_manifest(run_id, manifest)
    for rid, items in escalations.items():
        sink.put_escalation_manifest(rid, {
            "run_id": rid,
            "escalations": len(items),
            "windows": sorted(i["window"] for i in items),
            "items": sorted(items, key=lambda i: i["window"]),
            "edge_run_stats": edge_stats,
            "model_exchange": model_exchange,
            "connection_started": manifest["started"],
            "connection_finished": manifest["finished"],
            "data_note": "spectra are synthetic (instrument/spectra.py emulator)",
        })
    return manifest


def make_sink(args: argparse.Namespace):
    """Pick the write path. --store wins; legacy --sink cli maps to the CLI store."""
    try:
        from workflow.workflow import make_store
    except ModuleNotFoundError:  # pragma: no cover
        import os

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from workflow.workflow import make_store
    kind = getattr(args, "store", None)
    if kind is None:
        kind = "cli" if getattr(args, "sink", "boto3") == "cli" else "boto3"
    return StoreSink(make_store(args.bucket, args.region, kind), args.prefix)


def _print_summary(run_id: str, manifest: dict) -> None:
    print(
        f"run {run_id}: {manifest['chunks']} chunks  "
        f"{manifest.get('escalations', 0)} escalations  "
        f"raw={manifest['raw_bytes'] / 1e6:.1f}MB  "
        f"reduced={manifest['reduced_bytes'] / 1e6:.1f}MB  "
        f"reduction={manifest['reduction_ratio']:.2f}x",
        flush=True,
    )


def serve_once(args: argparse.Namespace, sink=None) -> dict:
    """Accept a single connection, process it, return the manifest."""
    if sink is None:
        sink = make_sink(args)
    run_id = args.run_id or uuid.uuid4().hex[:12]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.bind, args.port))
        srv.listen(1)
        if args.verbose:
            print(f"listening on {args.bind}:{args.port} run_id={run_id}", file=sys.stderr)
        conn, addr = srv.accept()
        with conn:
            if args.verbose:
                print(f"connection from {addr}", file=sys.stderr)
            manifest = handle_connection(conn, sink, run_id, args.verbose)
    _print_summary(run_id, manifest)
    return manifest


def serve_forever(args: argparse.Namespace, sink=None, max_connections: int | None = None,
                  ready=None) -> list[dict]:
    """Accept connections in a loop; one run per connection.

    A bad connection is logged and dropped; it never stops the server.
    ``max_connections`` and ``ready`` (a threading.Event) exist for tests.
    """
    if sink is None:
        sink = make_sink(args)
    manifests: list[dict] = []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.bind, args.port))
        srv.listen(8)
        print(f"serving forever on {args.bind}:{args.port} -> {sink.bucket}", file=sys.stderr,
              flush=True)
        if ready is not None:
            ready.set()
        while max_connections is None or len(manifests) < max_connections:
            conn, addr = srv.accept()
            run_id = (f"{args.run_id}-{len(manifests)}" if args.run_id
                      else uuid.uuid4().hex[:12])
            with conn:
                conn.settimeout(getattr(args, "conn_timeout", 300.0))
                try:
                    if args.verbose:
                        print(f"connection from {addr} run_id={run_id}", file=sys.stderr)
                    m = handle_connection(conn, sink, run_id, args.verbose)
                except Exception as exc:  # noqa: BLE001 - keep serving
                    print(f"connection from {addr} failed: {type(exc).__name__}: {exc}",
                          file=sys.stderr, flush=True)
                    m = {"run_id": run_id, "error": f"{type(exc).__name__}: {exc}"}
                else:
                    _print_summary(run_id, m)
            manifests.append(m)
    return manifests


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI hybrid PoC S3 receiver")
    p.add_argument("--bucket", required=True, help="S3 landing bucket")
    p.add_argument("--prefix", default="runs", help="S3 key prefix for TENSOR runs")
    p.add_argument("--region", default=None, help="AWS region")
    # Default to loopback, which is what ingest_mode=ssm uses on EC2. Only the
    # test-only ingest_mode=direct passes --bind 0.0.0.0, where the security
    # group (one operator CIDR) is the boundary.
    p.add_argument("--bind", default="127.0.0.1", help="listen address")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--run-id", default=None, help="override the generated run id")
    p.add_argument(
        "--sink",
        choices=["boto3", "cli"],
        default="boto3",
        help="legacy alias: S3 write path boto3 (EC2/IMDS) or cli (local sandbox)",
    )
    p.add_argument("--store", choices=["boto3", "cli", "mem"], default=None,
                   help="object store (overrides --sink): boto3 on EC2, cli, or mem")
    p.add_argument("--serve-forever", action="store_true",
                   help="keep accepting connections; one run per connection")
    p.add_argument("--conn-timeout", type=float, default=300.0,
                   help="per-connection socket timeout in --serve-forever mode")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.serve_forever:
        serve_forever(args)
    else:
        serve_once(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
