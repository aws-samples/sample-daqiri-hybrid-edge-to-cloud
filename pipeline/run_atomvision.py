"""End-to-end image run: AtomVision STEM -> edge reduce -> land -> curate -> 2-D CNN.

Same stages as the spectral pipeline, with images that stay images:

  1. SOURCE  instrument/atomvision.emit_runs: 2-D micrographs as RawPackets
  2. REDUCE  edge.reduce.reduce_window: reorder -> int8 -> zlib, per window
  3. LAND    one run per window under runs/<run_id>/, manifest = {label, split}
  4. CURATE  pipeline.curate.curate with sample_shape=(size, size); the dataset
             authors' published test split is the held-out set
  5. TRAIN   pipeline.train_classifier.train_and_eval -> ImageCNN2D

Each stage is timed with perf_counter and the timings are written next to the
model metrics. --store mem runs fully offline; --store boto3/cli lands the
chunks in a real bucket (the LAND stage then includes the S3 upload).

Usage:
    python -m pipeline.run_atomvision --root data/atomvision --size 64
    python -m pipeline.run_atomvision --root data/atomvision --limit-per-class 100  # quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time

try:
    from edge.reduce import reduce_window
    from instrument.atomvision import NUM_CLASSES, SOURCE_INFO, emit_runs
    from pipeline.curate import curate
    from pipeline.train_classifier import train_and_eval
    from workflow.workflow import make_store
except ModuleNotFoundError:  # pragma: no cover
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.reduce import reduce_window
    from instrument.atomvision import NUM_CLASSES, SOURCE_INFO, emit_runs
    from pipeline.curate import curate
    from pipeline.train_classifier import train_and_eval
    from workflow.workflow import make_store


def land_windows(store, windows, in_prefix: str, run_prefix: str) -> dict:
    """Reduce each window at the edge and land it as one labeled run.

    Returns run ids, byte totals, and the separate source-decode vs reduce times.
    """
    run_ids: list[str] = []
    raw = reduced = 0
    t_reduce = t_land = 0.0
    t0 = time.perf_counter()
    for w, (packets, label, split) in enumerate(windows):
        t = time.perf_counter()
        chunk = reduce_window(packets)
        t_reduce += time.perf_counter() - t
        run_id = f"{run_prefix}{w:05d}"
        lo, hi = min(p.seq for p in packets), max(p.seq for p in packets)
        t = time.perf_counter()
        store.put_bytes(f"{in_prefix}/{run_id}/chunk-{lo:09d}-{hi:09d}.bin", chunk,
                        content_type="application/octet-stream")
        store.put_bytes(f"{in_prefix}/{run_id}/_manifest.json", json.dumps(
            {"run_id": run_id, "label": int(label), "split": split, "chunks": 1,
             "source": SOURCE_INFO["name"]}).encode("utf-8"))
        t_land += time.perf_counter() - t
        run_ids.append(run_id)
        raw += sum(p.samples.nbytes for p in packets)
        reduced += len(chunk)
    total = time.perf_counter() - t0
    return {
        "run_ids": run_ids, "raw_bytes": raw, "reduced_bytes": reduced,
        # emit_runs decodes JPEGs lazily, so "source" = total minus reduce + land.
        "t_source": total - t_reduce - t_land, "t_reduce": t_reduce, "t_land": t_land,
    }


def run(args: argparse.Namespace) -> dict:
    store = make_store(args.bucket, args.region, args.store)
    windows = emit_runs(args.root, size=args.size,
                        images_per_window=args.images_per_window,
                        limit_per_class=args.limit_per_class, seed=args.seed)
    landed = land_windows(store, windows, "runs", "atomvision-")
    ratio = landed["raw_bytes"] / max(landed["reduced_bytes"], 1)
    print(f"landed {len(landed['run_ids'])} runs  raw={landed['raw_bytes'] / 1e6:.1f}MB  "
          f"reduced={landed['reduced_bytes'] / 1e6:.1f}MB  reduction={ratio:.2f}x")

    t = time.perf_counter()
    lineage = curate(store, "runs", landed["run_ids"], (args.size, args.size),
                     "curated/atomvision", seed=args.seed, source=SOURCE_INFO)
    t_curate = time.perf_counter() - t

    t = time.perf_counter()
    metrics = train_and_eval(store, lineage["dataset_key"], "models/atomvision",
                             num_classes=NUM_CLASSES, epochs=args.epochs, lr=args.lr,
                             seed=args.seed, batch=args.batch,
                             class_weighted=args.class_weighted)
    t_train_total = time.perf_counter() - t

    timing = {
        "host": args.host_label,
        "source_decode_s": round(landed["t_source"], 2),
        "edge_reduce_s": round(landed["t_reduce"], 2),
        "land_s": round(landed["t_land"], 2),
        "curate_s": round(t_curate, 2),
        "train_s": metrics["train_seconds"],
        "train_stage_total_s": round(t_train_total, 2),
        "store": args.store,
    }
    summary = {"lineage": {k: lineage[k] for k in ("split", "class_counts", "split_policy",
                                                   "sample_shape", "source")},
               "reduction_ratio": round(ratio, 3), "metrics": metrics, "timing": timing}
    store.put_bytes(f"models/atomvision/{metrics['model_id']}/run_summary.json",
                    json.dumps(summary, indent=2).encode("utf-8"))
    if args.summary_out:
        with open(args.summary_out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    print("\nstage timing (s): " + "  ".join(f"{k}={v}" for k, v in timing.items()
                                             if k.endswith("_s")))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AtomVision STEM image pipeline (2-D CNN)")
    p.add_argument("--root", default="data/atomvision", help="unzipped stem_2d_image dir")
    p.add_argument("--size", type=int, default=64, help="square image size after resize")
    p.add_argument("--images-per-window", type=int, default=32)
    p.add_argument("--limit-per-class", type=int, default=None, help="cap per class per split")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--class-weighted", action="store_true",
                   help="inverse-frequency loss weights (AtomVision is imbalanced)")
    p.add_argument("--store", choices=["mem", "boto3", "cli"], default="mem")
    p.add_argument("--bucket", default=None,
                   help="landing bucket; required with --store boto3 or cli (your own, uniquely named)")
    p.add_argument("--region", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--host-label", default="local", help="recorded in timing, e.g. local / spark")
    p.add_argument("--summary-out", default=None, help="also write run summary JSON here")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.store != "mem" and not args.bucket:
        parser.error("--bucket is required with --store boto3 or cli; use a bucket you own")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
