"""S3Sink test against a mocked S3 (moto). Validates the boto3 path, no live AWS."""

from __future__ import annotations

import json

import boto3
import pytest

moto = pytest.importorskip("moto")
from moto import mock_aws  # noqa: E402

from receiver.receiver import S3Sink  # noqa: E402

BUCKET = "daqiri-poc-landing-test"
REGION = "us-west-2"


@mock_aws
def test_s3sink_writes_chunk_and_manifest():
    s3 = boto3.client("s3", region_name=REGION)
    s3.create_bucket(
        Bucket=BUCKET,
        CreateBucketConfiguration={"LocationConstraint": REGION},
    )

    sink = S3Sink(BUCKET, "runs", REGION)
    key = sink.put_chunk("run1", 0, 63, b"reduced-bytes")
    assert key == "runs/run1/chunk-000000000-000000063.bin"

    obj = s3.get_object(Bucket=BUCKET, Key=key)
    assert obj["Body"].read() == b"reduced-bytes"

    manifest = {"run_id": "run1", "chunks": 1, "reduction_ratio": 12.3}
    mkey = sink.put_manifest("run1", manifest)
    assert mkey == "runs/run1/_manifest.json"
    stored = json.loads(s3.get_object(Bucket=BUCKET, Key=mkey)["Body"].read())
    assert stored["chunks"] == 1
