"""Cloud workflow: S3 reduced-data -> training/analysis job -> model artifact.

This is **Arc 2** of the end-to-end loop. It runs on the AWS side after the
receiver has landed a run's reduced chunks in S3. It:

  1. Reads every reduced chunk of a run from the S3 landing prefix.
  2. Runs a workflow over the reconstructed data. For the PoC this is a
     deliberately lightweight stand-in for a real fine-tune: it fits a small,
     deterministic "model" (per-feature mean/variance summary of the signal)
     so the loop is demonstrable end-to-end without a GPU training cluster.
     The interface is what matters -- swap ``train`` for a SageMaker job or an
     on-GPU fine-tune and nothing else in the loop changes.
  3. Writes the resulting model artifact to a **versioned** S3 prefix
     (``models/<model_id>/model.json`` plus a ``models/latest.json`` pointer)
     so the edge feedback puller (Arc 3) can fetch the newest one.

The versioned-S3 model prefix is the loop's distribution origin: the edge is a
remote HOST that PULLS artifacts, not an IoT "thing" that is pushed to. See the
README "Closing the loop" section for why host-pull over device-messaging.

Usage:
    python -m workflow.workflow --bucket <bucket> --run-id <run_id> \
        --in-prefix runs --model-prefix models --region us-west-2
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import uuid

import numpy as np

try:
    from edge.reduce import inflate_chunk
except ModuleNotFoundError:  # pragma: no cover - script-path convenience
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.reduce import inflate_chunk


class S3Store:
    """Reads reduced chunks and writes model artifacts. Isolated for testing."""

    def __init__(self, bucket: str, region: str | None = None):
        import boto3  # lazy import so unit tests can inject a fake store

        self.bucket = bucket
        self.s3 = boto3.client("s3", region_name=region)

    def list_chunk_keys(self, in_prefix: str, run_id: str) -> list[str]:
        prefix = f"{in_prefix.strip('/')}/{run_id}/"
        keys: list[str] = []
        token = None
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            resp = self.s3.list_objects_v2(**kw)
            for obj in resp.get("Contents", []):
                if obj["Key"].endswith(".bin"):
                    keys.append(obj["Key"])
            if resp.get("IsTruncated"):
                token = resp["NextContinuationToken"]
            else:
                break
        return sorted(keys)

    def get_bytes(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put_bytes(self, key: str, body: bytes, content_type: str = "application/json") -> str:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType=content_type)
        return key


class CliS3Store:
    """Same interface as :class:`S3Store`, backed by the ``aws`` CLI.

    For local sandbox runs where credentials are vended into a profile the CLI
    resolves but an embedded SDK session may not (session-scoped credential
    files). In production this stage runs with a native role and uses
    :class:`S3Store`. Selectable with --store cli.
    """

    def __init__(self, bucket: str, region: str | None = None):
        import shutil
        import subprocess  # noqa: S404  # nosec B404 - invoking the trusted aws CLI only

        if shutil.which("aws") is None:
            raise RuntimeError("aws CLI not found on PATH for CliS3Store")
        self.bucket = bucket
        self.region = region
        self._run = subprocess.run

    def _aws(self, args: list[str], **kw):
        cmd = ["aws", *args]
        if self.region:
            cmd += ["--region", self.region]
        return self._run(cmd, capture_output=True, **kw)

    def list_chunk_keys(self, in_prefix: str, run_id: str) -> list[str]:
        import json as _json

        prefix = f"{in_prefix.strip('/')}/{run_id}/"
        proc = self._aws(
            [
                "s3api", "list-objects-v2", "--bucket", self.bucket,
                "--prefix", prefix, "--output", "json",
            ]
        )
        if proc.returncode != 0:
            raise RuntimeError(f"list-objects-v2 failed: {proc.stderr.decode(errors='replace')}")
        body = proc.stdout.decode() or "{}"
        contents = _json.loads(body).get("Contents", [])
        return sorted(o["Key"] for o in contents if o["Key"].endswith(".bin"))

    def get_bytes(self, key: str) -> bytes:
        proc = self._aws(["s3", "cp", f"s3://{self.bucket}/{key}", "-"])
        if proc.returncode != 0:
            raise RuntimeError(f"get {key} failed: {proc.stderr.decode(errors='replace')}")
        return proc.stdout

    def put_bytes(self, key: str, body: bytes, content_type: str = "application/json") -> str:
        proc = self._aws(
            ["s3", "cp", "-", f"s3://{self.bucket}/{key}", "--content-type", content_type],
            input=body,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"put {key} failed: {proc.stderr.decode(errors='replace')}")
        return key


class MemStore:
    """Same interface as :class:`S3Store`, held in process memory.

    For offline runs (local demos, the Spark before its S3 path is wired) where
    the point is the curate/train stages, not the S3 hop. Selectable with
    --store mem.
    """

    def __init__(self, bucket: str = "mem", region: str | None = None):
        self.bucket = bucket
        self.objects: dict[str, bytes] = {}

    def list_chunk_keys(self, in_prefix: str, run_id: str) -> list[str]:
        p = f"{in_prefix.strip('/')}/{run_id}/"
        return sorted(k for k in self.objects if k.startswith(p) and k.endswith(".bin"))

    def get_bytes(self, key: str) -> bytes:
        return self.objects[key]

    def put_bytes(self, key: str, body: bytes, content_type: str = "application/json") -> str:
        self.objects[key] = body
        return key


def make_store(bucket: str, region: str | None, kind: str):
    """Factory: ``boto3`` (native role, production), ``cli`` (sandbox) or ``mem``."""
    if kind == "mem":
        return MemStore(bucket or "mem", region)
    return CliS3Store(bucket, region) if kind == "cli" else S3Store(bucket, region)


def train(tensors: list[np.ndarray]) -> dict:
    """PoC stand-in for a fine-tune: summarize the signal into a tiny model.

    Returns a small, deterministic model dict. Real implementations swap this
    for a SageMaker training job or an on-GPU fine-tune; the loop is identical.
    """
    stacked = np.concatenate(tensors, axis=0) if tensors else np.zeros((1, 1), np.float32)
    feature_mean = stacked.mean(axis=0)
    feature_std = stacked.std(axis=0)
    return {
        "kind": "signal-summary-v1",
        "feature_dim": int(stacked.shape[1]),
        "samples_seen": int(stacked.shape[0]),
        "feature_mean": feature_mean.astype(float).round(6).tolist(),
        "feature_std": feature_std.astype(float).round(6).tolist(),
    }


def run_workflow(store, in_prefix: str, run_id: str, model_prefix: str) -> dict:
    """Read a run's reduced chunks, train, and publish a versioned model."""
    chunk_keys = store.list_chunk_keys(in_prefix, run_id)
    if not chunk_keys:
        raise FileNotFoundError(f"no reduced chunks under {in_prefix}/{run_id}/")

    tensors: list[np.ndarray] = []
    for key in chunk_keys:
        tensor, _meta = inflate_chunk(store.get_bytes(key))
        tensors.append(tensor)

    model = train(tensors)
    model_id = f"{run_id}-{uuid.uuid4().hex[:8]}"
    model["model_id"] = model_id
    model["source_run"] = run_id
    model["source_chunks"] = len(chunk_keys)
    model["created"] = time.time()

    body = json.dumps(model, indent=2).encode("utf-8")
    model["sha256"] = hashlib.sha256(body).hexdigest()
    # Re-serialize to embed the digest, then hash the OUTER artifact for the pointer.
    body = json.dumps(model, indent=2).encode("utf-8")

    model_key = f"{model_prefix.strip('/')}/{model_id}/model.json"
    store.put_bytes(model_key, body)

    # "latest" pointer the edge polls. Small, so a poll is cheap.
    pointer = {
        "model_id": model_id,
        "model_key": model_key,
        "sha256": hashlib.sha256(body).hexdigest(),
        "source_run": run_id,
        "created": model["created"],
    }
    pointer_key = f"{model_prefix.strip('/')}/latest.json"
    store.put_bytes(pointer_key, json.dumps(pointer, indent=2).encode("utf-8"))

    print(
        f"model {model_id}: trained on {len(chunk_keys)} chunks "
        f"({model['samples_seen']} samples, dim={model['feature_dim']}) "
        f"-> s3://{store.bucket}/{model_key}"
    )
    return pointer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI hybrid PoC cloud workflow (Arc 2)")
    p.add_argument("--bucket", required=True, help="landing + model bucket")
    p.add_argument("--run-id", required=True, help="run id to train on")
    p.add_argument("--in-prefix", default="runs", help="reduced-chunk prefix")
    p.add_argument("--model-prefix", default="models", help="model artifact prefix")
    p.add_argument("--region", default=None)
    p.add_argument(
        "--store",
        choices=["boto3", "cli"],
        default="boto3",
        help="S3 access path: boto3 (native role, default) or cli (local sandbox)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = make_store(args.bucket, args.region, args.store)
    run_workflow(store, args.in_prefix, args.run_id, args.model_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
