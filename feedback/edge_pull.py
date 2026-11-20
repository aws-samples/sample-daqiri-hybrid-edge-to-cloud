"""LEGACY, OPTIONAL: pull the latest model artifact directly from S3.

**Not used by the closed loop and not part of the default deployment.** This
module reads S3 itself, so it needs AWS credentials on the edge host. The closed
loop does not: the edge requests the model over its existing receiver
connection (MODEL_REQUEST frame, edge/edge_loop.py --pull-first) and holds no
AWS credentials. This module is kept for the S3-only workflow exercised in
tests/test_loop.py. If you run it on an edge host, give that host a read-only
role scoped to models/ in the one bucket.

Original note: this is **Arc 3 + Arc 4** of the end-to-end loop -- the
cloud-to-edge return path that makes this "physical AI" rather than one-way
ingest.

Architecture decision (see README "Closing the loop"): the DGX-class edge is a
remote HOST, not an IoT "thing". We distribute models **pull-based from
versioned S3** over the same secured WAN link the forward path uses, rather than
pushing via IoT Core device messaging. This mirrors the receiver's design,
avoids a per-device certificate/registry plane, and fits a small fleet of
powerful nodes. IoT Core / Greengrass stay at the instrument-bridge layer, where
facilities often already use them and the instruments are genuinely thing-like.

Flow:
  1. Poll ``models/latest.json`` (tiny pointer object -- a cheap GET).
  2. If its model_id differs from what the edge already has, GET the artifact.
  3. Verify the sha256, write it to the local model dir, and "apply" it. For the
     PoC, apply is a stub that records the active model id -- the real edge would
     reload DAQIRI/inference weights here. The point is to prove the loop closes.

Usage:
    python -m feedback.edge_pull --bucket <bucket> --model-prefix models \
        --model-dir /opt/daqiri-poc/models --region us-west-2 [--once]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

try:
    from edge.protocol import safe_id
except ModuleNotFoundError:  # pragma: no cover - script-path convenience
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.protocol import safe_id


class S3Source:
    """Pulls model pointer + artifact from S3. Isolated so tests can fake it."""

    def __init__(self, bucket: str, region: str | None = None):
        import boto3  # lazy import so unit tests need no AWS deps

        self.bucket = bucket
        self.s3 = boto3.client("s3", region_name=region)

    def get_bytes(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()


class CliS3Source:
    """Same interface as :class:`S3Source`, backed by the ``aws`` CLI.

    For local sandbox runs where boto3 cannot resolve the session-scoped
    credential file but the CLI can. A real edge host uses :class:`S3Source`
    with its own credentials. Selectable with --source cli.
    """

    def __init__(self, bucket: str, region: str | None = None):
        import shutil
        import subprocess  # noqa: S404  # nosec B404 - invoking the trusted aws CLI only

        if shutil.which("aws") is None:
            raise RuntimeError("aws CLI not found on PATH for CliS3Source")
        self.bucket = bucket
        self.region = region
        self._run = subprocess.run

    def get_bytes(self, key: str) -> bytes:
        cmd = ["aws", "s3", "cp", f"s3://{self.bucket}/{key}", "-"]
        if self.region:
            cmd += ["--region", self.region]
        proc = self._run(cmd, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"get {key} failed: {proc.stderr.decode(errors='replace')}")
        return proc.stdout


def make_source(bucket: str, region: str | None, kind: str):
    """Factory: ``boto3`` (edge host default) or ``cli`` (sandbox)."""
    return CliS3Source(bucket, region) if kind == "cli" else S3Source(bucket, region)


class AppliedState:
    """Tracks which model the edge currently has applied (local JSON file)."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.state_path = os.path.join(model_dir, "ACTIVE.json")

    def current_model_id(self) -> str | None:
        if not os.path.exists(self.state_path):
            return None
        with open(self.state_path, encoding="utf-8") as fh:
            return json.load(fh).get("model_id")

    def apply(self, pointer: dict, artifact: bytes) -> str:
        """Stub for reloading edge weights: persist the artifact + active id.

        A real edge would hand ``artifact`` to DAQIRI / the inference runtime
        here. We write it to disk and record it as active so the loop is
        observable end-to-end.
        """
        model_id = safe_id(pointer["model_id"])
        model_path = os.path.join(self.model_dir, f"{model_id}.json")
        with open(model_path, "wb") as fh:
            fh.write(artifact)
        active = {
            "model_id": model_id,
            "model_path": model_path,
            "applied": time.time(),
            "source_run": pointer.get("source_run"),
        }
        with open(self.state_path, "w", encoding="utf-8") as fh:
            json.dump(active, fh, indent=2)
        return model_path


class IntegrityError(Exception):
    """Raised when a pulled artifact fails its sha256 check."""


def poll_once(source, state: AppliedState, model_prefix: str) -> dict:
    """One poll cycle. Returns a status dict describing what happened."""
    pointer_key = f"{model_prefix.strip('/')}/latest.json"
    pointer = json.loads(source.get_bytes(pointer_key).decode("utf-8"))

    # model_id becomes a local file name and model_key an S3 key, so reject
    # anything outside the shared id charset before using either.
    safe_id(pointer["model_id"])
    model_key = str(pointer["model_key"])
    prefix = f"{model_prefix.strip('/')}/"
    if not model_key.startswith(prefix) or ".." in model_key:
        raise IntegrityError(f"model_key {model_key!r} is outside {prefix}")

    current = state.current_model_id()
    if pointer["model_id"] == current:
        return {"status": "up-to-date", "model_id": current}

    artifact = source.get_bytes(model_key)
    digest = hashlib.sha256(artifact).hexdigest()
    if digest != pointer["sha256"]:
        raise IntegrityError(
            f"sha256 mismatch for {pointer['model_id']}: "
            f"expected {pointer['sha256']}, got {digest}"
        )

    path = state.apply(pointer, artifact)
    return {
        "status": "applied",
        "model_id": pointer["model_id"],
        "from": current,
        "path": path,
        "source_run": pointer.get("source_run"),
    }


def run(args: argparse.Namespace) -> int:
    source = make_source(args.bucket, args.region, args.source)
    state = AppliedState(args.model_dir)
    while True:
        try:
            result = poll_once(source, state, args.model_prefix)
        except Exception as exc:  # noqa: BLE001 - surface + keep polling
            print(f"poll error: {exc}", file=sys.stderr)
            result = {"status": "error", "error": str(exc)}
        if result["status"] == "applied":
            print(
                f"edge applied model {result['model_id']} "
                f"(was {result['from']}) from run {result['source_run']} "
                f"-> {result['path']}  [LOOP CLOSED]"
            )
        elif result["status"] == "up-to-date":
            print(f"edge up-to-date on model {result['model_id']}")
        if args.once:
            return 0 if result["status"] != "error" else 1
        time.sleep(args.interval)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI hybrid PoC edge feedback puller (Arc 3/4)")
    p.add_argument("--bucket", required=True, help="model bucket")
    p.add_argument("--model-prefix", default="models", help="model artifact prefix")
    p.add_argument("--model-dir", default="./edge-models", help="local edge model dir")
    p.add_argument("--region", default=None)
    p.add_argument(
        "--source",
        choices=["boto3", "cli"],
        default="boto3",
        help="S3 access path: boto3 (edge host default) or cli (local sandbox)",
    )
    p.add_argument("--interval", type=float, default=15.0, help="poll interval seconds")
    p.add_argument("--once", action="store_true", help="poll once and exit (PoC/demo)")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
