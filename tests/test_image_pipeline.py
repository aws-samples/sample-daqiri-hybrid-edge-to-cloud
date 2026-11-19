"""2-D image path: images survive edge reduce -> curate -> 2-D CNN as images.

The first two tests need no dataset: tiny generated images whose class is the
orientation of a lattice-like stripe pattern. The last test runs a small slice of
the real AtomVision STEM set and is skipped if data/atomvision is not present.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from edge.reduce import RawPacket, inflate_chunk, reduce_window
from pipeline.curate import curate
from pipeline.model import ImageCNN2D, SpectralCNN, build_model
from pipeline.train_classifier import train_and_eval
from workflow.workflow import MemStore

ROOT = Path(__file__).resolve().parents[1]
ATOMVISION = ROOT / "data" / "atomvision" / "train_folder"


def _stripes(label: int, size: int, rng) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    angle = label * np.pi / 4  # 4 classes: 0, 45, 90, 135 degrees
    phase = rng.uniform(0, 2 * np.pi)
    img = np.cos(2 * np.pi * (xx * np.cos(angle) + yy * np.sin(angle)) / 6 + phase)
    img += rng.normal(0, 0.3, img.shape)
    return np.clip(img / 2, -1, 1).astype(np.float32)


def test_reduce_round_trips_2d_images():
    rng = np.random.default_rng(0)
    packets = [RawPacket(seq=i, samples=_stripes(i % 4, 32, rng)) for i in range(8)][::-1]
    tensor, meta = inflate_chunk(reduce_window(packets))
    assert tensor.shape == (8, 32, 32)
    assert meta["shape"] == [8, 32, 32]
    # reorder restored seq order; int8 error bounded by half a quantization step
    expected = np.stack([p.samples for p in sorted(packets, key=lambda p: p.seq)])
    assert np.max(np.abs(tensor - expected)) <= meta["scale"] / 2 + 1e-6


def test_build_model_picks_architecture_by_shape():
    assert isinstance(build_model(4, width=256), SpectralCNN)
    assert isinstance(build_model(4, sample_shape=(256,)), SpectralCNN)
    assert isinstance(build_model(5, sample_shape=(64, 64)), ImageCNN2D)


def test_image_pipeline_honors_source_split_and_learns():
    size, store, rng = 32, MemStore(), np.random.default_rng(1)
    run_ids = []
    for w in range(48):
        label, split = w % 4, ("test" if w % 6 == 0 else "train")
        packets = [RawPacket(seq=w * 16 + i, samples=_stripes(label, size, rng))
                   for i in range(16)]
        run_id = f"img{w:03d}"
        store.put_bytes(f"runs/{run_id}/chunk-0.bin", reduce_window(packets))
        store.put_bytes(f"runs/{run_id}/_manifest.json", json.dumps(
            {"run_id": run_id, "label": label, "split": split}).encode())
        run_ids.append(run_id)

    lineage = curate(store, "runs", run_ids, (size, size), "curated", seed=0)
    assert lineage["sample_shape"] == [size, size]
    assert lineage["split"]["test"] == 8 * 16  # exactly the runs marked "test"
    assert lineage["split_policy"].startswith("source dataset")

    metrics = train_and_eval(store, lineage["dataset_key"], "models",
                             num_classes=4, epochs=6, seed=0)
    assert metrics["model_class"] == "ImageCNN2D"
    assert metrics["sample_shape"] == [size, size]
    assert metrics["trained_test_accuracy"] > 0.9
    assert metrics["trained_balanced_accuracy"] > 0.9


@pytest.mark.skipif(not ATOMVISION.exists(), reason="AtomVision data not downloaded")
def test_atomvision_slice_runs_end_to_end():
    from pipeline.run_atomvision import build_parser, run

    args = build_parser().parse_args([
        "--root", str(ATOMVISION.parent), "--size", "48",
        "--limit-per-class", "40", "--epochs", "3", "--images-per-window", "20",
    ])
    summary = run(args)
    assert summary["metrics"]["sample_shape"] == [48, 48]
    assert summary["lineage"]["split_policy"].startswith("source dataset")
    assert summary["reduction_ratio"] > 1.0
    assert set(summary["timing"]) >= {"edge_reduce_s", "curate_s", "train_s"}


@pytest.mark.parametrize("store", ["boto3", "cli"])
def test_atomvision_real_store_requires_an_explicit_bucket(store, capsys):
    from pipeline.run_atomvision import main

    with pytest.raises(SystemExit):
        main(["--store", store])
    assert "--bucket is required" in capsys.readouterr().err


def test_atomvision_default_has_no_bucket_name():
    from pipeline.run_atomvision import build_parser

    args = build_parser().parse_args([])
    assert args.store == "mem" and args.bucket is None
