"""Full-loop test: reduced chunks in S3 -> workflow -> model -> edge pull.

Exercises Arc 2 (cloud workflow) and Arc 3/4 (edge feedback pull) against a
mocked S3 (moto), closing the loop with no live AWS. Mirrors test_s3_sink.py.
"""

from __future__ import annotations

import json
import os

import boto3
import pytest

moto = pytest.importorskip("moto")
from moto import mock_aws  # noqa: E402

from edge.reduce import RawPacket, reduce_window  # noqa: E402
from feedback.edge_pull import AppliedState, IntegrityError, S3Source, poll_once  # noqa: E402
from workflow.workflow import S3Store, run_workflow  # noqa: E402

import numpy as np  # noqa: E402

BUCKET = "daqiri-poc-loop-test"
REGION = "us-west-2"
RUN = "runX"


def _seed_run(s3) -> None:
    """Land a few reduced chunks under runs/<RUN>/ the way the receiver would."""
    for w in range(3):
        packets = [
            RawPacket(seq=w * 8 + i, samples=np.sin(np.linspace(0, 1, 32) + i).astype(np.float32))
            for i in range(8)
        ]
        chunk = reduce_window(packets)
        key = f"runs/{RUN}/chunk-{w * 8:09d}-{w * 8 + 7:09d}.bin"
        s3.put_object(Bucket=BUCKET, Key=key, Body=chunk)


@mock_aws
def test_full_loop_workflow_then_edge_pull(tmp_path):
    s3 = boto3.client("s3", region_name=REGION)
    s3.create_bucket(
        Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION}
    )
    _seed_run(s3)

    # --- Arc 2: cloud workflow trains a model from the run's reduced chunks ---
    store = S3Store(BUCKET, REGION)
    pointer = run_workflow(store, "runs", RUN, "models")
    assert pointer["source_run"] == RUN
    # latest.json pointer is published
    latest = json.loads(
        s3.get_object(Bucket=BUCKET, Key="models/latest.json")["Body"].read()
    )
    assert latest["model_id"] == pointer["model_id"]
    # the model artifact exists and is a signal-summary model
    model = json.loads(
        s3.get_object(Bucket=BUCKET, Key=pointer["model_key"])["Body"].read()
    )
    assert model["kind"] == "signal-summary-v1"
    assert model["feature_dim"] == 32

    # --- Arc 3/4: edge pulls the latest model and applies it ---
    source = S3Source(BUCKET, REGION)
    state = AppliedState(str(tmp_path / "edge-models"))
    assert state.current_model_id() is None

    first = poll_once(source, state, "models")
    assert first["status"] == "applied"
    assert first["model_id"] == pointer["model_id"]
    assert state.current_model_id() == pointer["model_id"]

    # Second poll is a no-op: edge already has the latest model.
    second = poll_once(source, state, "models")
    assert second["status"] == "up-to-date"


@mock_aws
def test_edge_pull_detects_corrupted_artifact(tmp_path):
    s3 = boto3.client("s3", region_name=REGION)
    s3.create_bucket(
        Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION}
    )
    _seed_run(s3)
    store = S3Store(BUCKET, REGION)
    pointer = run_workflow(store, "runs", RUN, "models")

    # Corrupt the artifact after the pointer's sha256 was computed.
    s3.put_object(Bucket=BUCKET, Key=pointer["model_key"], Body=b"tampered")

    source = S3Source(BUCKET, REGION)
    state = AppliedState(str(tmp_path / "edge-models"))
    with pytest.raises(IntegrityError):
        poll_once(source, state, "models")


class _PointerSource:
    """Fake source serving one crafted latest.json pointer."""

    def __init__(self, pointer: dict, artifact: bytes = b"{}"):
        self.pointer, self.artifact = pointer, artifact

    def get_bytes(self, key: str) -> bytes:
        if key.endswith("latest.json"):
            return json.dumps(self.pointer).encode()
        return self.artifact


@pytest.mark.parametrize("model_id", ["../../etc/cron.d/x", "/abs/path", "a/b", "..", "",
                                      "x" * 129])
def test_edge_pull_rejects_unsafe_model_id(tmp_path, model_id):
    src = _PointerSource({"model_id": model_id, "model_key": "models/m.json", "sha256": "0"})
    with pytest.raises(ValueError):
        poll_once(src, AppliedState(str(tmp_path / "m")), "models")
    assert os.listdir(tmp_path / "m") == []  # nothing written


@pytest.mark.parametrize("model_key", ["other/m.json", "models/../secrets", "/models/m.json"])
def test_edge_pull_rejects_model_key_outside_prefix(tmp_path, model_key):
    src = _PointerSource({"model_id": "m1", "model_key": model_key, "sha256": "0"})
    with pytest.raises(IntegrityError):
        poll_once(src, AppliedState(str(tmp_path / "m")), "models")
