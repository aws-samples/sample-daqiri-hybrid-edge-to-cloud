"""Curation stage (Arc 1.5): raw landed chunks -> clean, labeled, split dataset.

This is the stage the earlier PoC was missing, and the one a scientific-community
reviewer judges hardest: you never train off the raw landing zone. It turns the
reduced chunks the receiver landed in S3 (the RAW zone) into a CURATED,
train-ready dataset with a lineage record.

Steps:
  1. VALIDATE — read each run's manifest + chunks; drop chunks that fail to
     inflate (integrity) or whose shape is wrong. Record what was dropped.
  2. REASSEMBLE / DEQUANTIZE — inflate each reduced chunk back to a float32
     spectrum (edge.reduce.inflate_chunk). The reduced int8 form is a TRANSPORT
     format, not a training format.
  3. LABEL — attach the ground-truth class the emulated instrument recorded for
     each run (written into the manifest by the labeled producer).
  4. SPLIT — deterministic train/val/test split (test is held out, never trained
     on — this is what makes the before/after metric honest).
  5. WRITE — a curated .npz dataset + a lineage.json recording which raw run(s)
     produced it, counts, drops, and the split sizes.

Works against an in-memory store (tests/demo) or real S3 via the same CLI-backed
store the rest of the stack uses.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time

import numpy as np

try:
    from edge.reduce import inflate_chunk
    from workflow.workflow import make_store
except ModuleNotFoundError:  # pragma: no cover
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.reduce import inflate_chunk
    from workflow.workflow import make_store


def _as_shape(width_or_shape) -> tuple[int, ...]:
    """Accept a 1-D width (int) or a full per-sample shape (tuple/list)."""
    if isinstance(width_or_shape, (int, np.integer)):
        return (int(width_or_shape),)
    return tuple(int(v) for v in width_or_shape)


def curate_run(store, in_prefix: str, run_id: str, expected_width) -> dict:
    """Validate + reassemble one run's chunks into labeled float32 samples.

    `expected_width` is a 1-D width (int) or a per-sample shape such as (64, 64)
    for images. Each chunk is a stack of samples: shape (N, *sample_shape).

    Returns {"samples": np.ndarray(N, *sample_shape), "label": int,
             "split": str | None, "kept": int, "dropped": int, "chunk_keys": [...]}.
    The run's label (and optional source split) come from its manifest.
    """
    expected_shape = _as_shape(expected_width)
    prefix = f"{in_prefix.strip('/')}/{run_id}/"
    manifest_key = f"{prefix}_manifest.json"
    manifest = json.loads(store.get_bytes(manifest_key).decode("utf-8"))
    label = manifest.get("label")
    if label is None:
        raise ValueError(f"run {run_id} manifest has no ground-truth label")

    chunk_keys = store.list_chunk_keys(in_prefix, run_id)
    samples: list[np.ndarray] = []
    kept = dropped = 0
    for key in chunk_keys:
        try:
            tensor, meta = inflate_chunk(store.get_bytes(key))
        except Exception:  # noqa: BLE001 - integrity failure -> drop the chunk
            dropped += 1
            continue
        if tuple(tensor.shape[1:]) != expected_shape:
            dropped += 1
            continue
        samples.extend(np.asarray(row, dtype=np.float32) for row in tensor)
        kept += 1
    if not samples:
        raise ValueError(f"run {run_id}: no valid chunks after curation")
    return {
        "samples": np.stack(samples).astype(np.float32),
        "label": int(label),
        "split": manifest.get("split"),
        "kept": kept,
        "dropped": dropped,
        "chunk_keys": chunk_keys,
    }


def split_indices(n: int, seed: int, train=0.7, val=0.15):
    """Deterministic train/val/test index split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr, n_va = int(n * train), int(n * val)
    return idx[:n_tr], idx[n_tr : n_tr + n_va], idx[n_tr + n_va :]


def split_with_source(source_split: np.ndarray, seed: int, val=0.15):
    """Honor a dataset's published train/test split.

    Samples whose run manifest says split == "test" become the held-out test set
    (the dataset authors' own split, so we cannot have tuned it). Everything else
    is divided into train/val deterministically.
    """
    test_idx = np.flatnonzero(source_split == "test")
    rest = np.flatnonzero(source_split != "test")
    rng = np.random.default_rng(seed)
    rest = rest[rng.permutation(len(rest))]
    n_va = int(len(rest) * val)
    return rest[n_va:], rest[:n_va], test_idx


def curate(store, in_prefix: str, run_ids: list[str], width,
           out_prefix: str, seed: int = 0, source: dict | None = None) -> dict:
    """Curate many labeled runs into one train/val/test dataset + lineage.

    `width` is a 1-D width (spectra) or a per-sample shape like (64, 64) (images).
    If run manifests carry a "split" field, the source dataset's own test split is
    used as the held-out set; otherwise a deterministic random split is made.
    `source` (optional) is recorded in the lineage, e.g. dataset name + license.
    """
    sample_shape = _as_shape(width)
    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_split: list[str] = []
    lineage_runs = []
    total_kept = total_dropped = 0
    for run_id in run_ids:
        r = curate_run(store, in_prefix, run_id, sample_shape)
        all_x.append(r["samples"])
        all_y.extend([r["label"]] * len(r["samples"]))
        all_split.extend([r["split"] or ""] * len(r["samples"]))
        total_kept += r["kept"]
        total_dropped += r["dropped"]
        lineage_runs.append({
            "run_id": run_id, "label": r["label"], "split": r["split"],
            "chunks_kept": r["kept"], "chunks_dropped": r["dropped"],
            "samples": int(len(r["samples"])),
        })

    X = np.concatenate(all_x, axis=0).astype(np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    source_split = np.asarray(all_split)
    if (source_split == "test").any():
        tr, va, te = split_with_source(source_split, seed)
        split_policy = "source dataset's published test split held out"
    else:
        tr, va, te = split_indices(len(y), seed)
        split_policy = "deterministic random 70/15/15 split"

    # Serialize the curated dataset as a single .npz (train-ready format).
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        x_train=X[tr], y_train=y[tr],
        x_val=X[va], y_val=y[va],
        x_test=X[te], y_test=y[te],
        width=np.int64(int(np.prod(sample_shape))),
        sample_shape=np.asarray(sample_shape, dtype=np.int64),
    )
    data_bytes = buf.getvalue()
    dataset_key = f"{out_prefix.strip('/')}/dataset.npz"
    store.put_bytes(dataset_key, data_bytes, content_type="application/octet-stream")

    lineage = {
        "dataset_key": dataset_key,
        "created": time.time(),
        "source_runs": lineage_runs,
        "raw_prefix": in_prefix,
        "width": int(np.prod(sample_shape)),
        "sample_shape": list(sample_shape),
        "source": source or {"name": "emulated instrument (instrument/spectra.py)"},
        "split_policy": split_policy,
        "class_counts": {
            part: {int(c): int((y[idx] == c).sum()) for c in sorted(set(y.tolist()))}
            for part, idx in (("train", tr), ("val", va), ("test", te))
        },
        "total_chunks_kept": total_kept,
        "total_chunks_dropped": total_dropped,
        "samples_total": int(len(y)),
        "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "classes": sorted(set(int(v) for v in y)),
        "sha256": hashlib.sha256(data_bytes).hexdigest(),
        "note": "test split is held out and never used for training",
    }
    lineage_key = f"{out_prefix.strip('/')}/lineage.json"
    store.put_bytes(lineage_key, json.dumps(lineage, indent=2).encode("utf-8"))

    print(
        f"curated {len(run_ids)} runs -> {len(y)} samples "
        f"(train {len(tr)}/val {len(va)}/test {len(te)}), "
        f"dropped {total_dropped} bad chunks -> s3://{store.bucket}/{dataset_key}"
    )
    return lineage


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI curation stage (Arc 1.5)")
    p.add_argument("--bucket", required=True)
    p.add_argument("--run-ids", required=True, help="comma-separated run ids")
    p.add_argument("--in-prefix", default="runs")
    p.add_argument("--out-prefix", default="curated")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--region", default=None)
    p.add_argument("--store", choices=["boto3", "cli"], default="boto3")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = make_store(args.bucket, args.region, args.store)
    curate(store, args.in_prefix, args.run_ids.split(","), args.width,
           args.out_prefix, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
