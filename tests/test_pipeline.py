"""Full classification pipeline test (offline, no AWS, no torch-GPU).

labeled spectra -> edge reduce -> in-memory store (labeled manifests)
  -> curate (Arc 1.5) -> train classifier -> assert real held-out improvement.

This is the backbone of the before/after demo: it proves the trained model beats
its random-init baseline on a held-out test set the model never saw.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from edge.reduce import reduce_window
from instrument.spectra import NUM_CLASSES, emit_run
from pipeline.curate import curate
from pipeline.train_classifier import train_and_eval
from workflow.workflow import S3Store  # noqa: F401  (interface reference)


class MemStore:
    """In-memory store with the curate/train/workflow interface."""

    def __init__(self):
        self.bucket = "mem"
        self.objects: dict[str, bytes] = {}

    def list_chunk_keys(self, in_prefix, run_id):
        p = f"{in_prefix.strip('/')}/{run_id}/"
        return sorted(k for k in self.objects if k.startswith(p) and k.endswith(".bin"))

    def get_bytes(self, key):
        return self.objects[key]

    def put_bytes(self, key, body, content_type="application/json"):
        self.objects[key] = body
        return key


def land_run(store, run_id, packets_list, label, width):
    seq = 0
    for packets in packets_list:
        chunk = reduce_window(packets)
        lo = min(p.seq for p in packets)
        hi = max(p.seq for p in packets)
        store.objects[f"runs/{run_id}/chunk-{lo:09d}-{hi:09d}.bin"] = chunk
        seq += 1
    # The labeled producer records the ground-truth class in the manifest.
    store.objects[f"runs/{run_id}/_manifest.json"] = json.dumps(
        {"run_id": run_id, "label": int(label), "chunks": len(packets_list)}
    ).encode()


def test_full_classification_pipeline_improves_accuracy():
    width = 256
    store = MemStore()

    # Emulated instrument: 120 runs (windows), each a labeled single-class window,
    # landed as its own run so each carries a ground-truth label.
    run_ids = []
    for w, (packets, label) in enumerate(
        emit_run(windows=120, packets_per_window=32, width=width, seed=3)
    ):
        run_id = f"run{w:03d}"
        land_run(store, run_id, [packets], label, width)
        run_ids.append(run_id)

    # Arc 1.5 — curate into a labeled train/val/test dataset.
    lineage = curate(store, "runs", run_ids, width, "curated", seed=1)
    assert lineage["samples_total"] == 120 * 32
    assert lineage["split"]["test"] > 0
    assert set(lineage["classes"]) == set(range(NUM_CLASSES))

    # Train — real loop; assert the trained model beats its random-init baseline
    # on the held-out test set by a clear margin (the honest before/after claim).
    metrics = train_and_eval(
        store, lineage["dataset_key"], "models",
        num_classes=NUM_CLASSES, epochs=12, seed=1,
    )
    assert metrics["trained_test_accuracy"] > metrics["baseline_test_accuracy"] + 0.4
    assert metrics["trained_test_accuracy"] > 0.8  # a real classifier, well above chance (0.25)
    # the versioned artifact + pointer were published
    assert "models/latest.json" in store.objects
    assert metrics["model_key"] in store.objects
