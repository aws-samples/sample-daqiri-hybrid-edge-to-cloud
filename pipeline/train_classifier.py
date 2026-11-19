"""Training + evaluation: training from scratch and the honest before/after metric.

Reads the curated dataset (from the curation stage), measures the model's
accuracy on the held-out TEST set BEFORE training (random-init baseline), trains
on the TRAIN split, then measures TEST accuracy AFTER training. The two numbers
on the same held-out set are the demo's defensible "it got better" claim.

The trained weights are published as a versioned artifact to S3 — the same
model-publish shape as the original Arc 2 workflow — so the edge feedback puller
can pull it back and close the loop.

Everything here is real: a real torch training loop, real backprop, a real
held-out metric. Only the data's origin is emulated.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

try:
    from pipeline.model import build_model
    from workflow.workflow import make_store
except ModuleNotFoundError:  # pragma: no cover
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.model import build_model
    from workflow.workflow import make_store


def _load_dataset(store, dataset_key: str) -> dict:
    raw = store.get_bytes(dataset_key)
    with np.load(io.BytesIO(raw)) as d:
        return {k: d[k] for k in d.files}


@torch.no_grad()
def predict(model, x: np.ndarray, batch: int = 256) -> np.ndarray:
    """Class predictions, evaluated in batches so large image sets fit in memory."""
    model.eval()
    preds = []
    for i in range(0, len(x), batch):
        logits = model(torch.from_numpy(x[i : i + batch]).float())
        preds.append(logits.argmax(dim=1).numpy())
    return np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)


def accuracy(model, x: np.ndarray, y: np.ndarray) -> float:
    return float((predict(model, x) == y).mean())


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    """Mean per-class recall. Robust to class imbalance (chance = 1/num_classes)."""
    recalls = [float((pred[y == c] == c).mean()) for c in np.unique(y)]
    return float(np.mean(recalls))


def train_and_eval(store, dataset_key: str, out_prefix: str, num_classes: int,
                   epochs: int = 12, lr: float = 1e-3, seed: int = 0,
                   batch: int = 64, task: str | None = None,
                   class_weighted: bool = False) -> dict:
    data = _load_dataset(store, dataset_key)
    width = int(data["width"])
    sample_shape = (tuple(int(v) for v in data["sample_shape"])
                    if "sample_shape" in data else (width,))
    x_tr, y_tr = data["x_train"], data["y_train"]
    x_va, y_va = data["x_val"], data["y_val"]
    x_te, y_te = data["x_test"], data["y_test"]
    task = task or ("image-classification" if len(sample_shape) == 2
                    else "spectral-classification")

    torch.manual_seed(seed)
    model = build_model(num_classes=num_classes, sample_shape=sample_shape, seed=seed)

    # Reference floor: always predicting the most common TRAIN class. With
    # imbalanced classes this is the number a trained model must clearly beat.
    majority = int(np.bincount(y_tr, minlength=num_classes).argmax())
    majority_acc = float((y_te == majority).mean())

    # BEFORE: random-init baseline on the held-out test set.
    base_pred = predict(model, x_te)
    baseline_acc = float((base_pred == y_te).mean())
    baseline_bal = balanced_accuracy(base_pred, y_te)
    t_train = time.perf_counter()

    # Real training loop on the TRAIN split only.
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Optional inverse-frequency class weights (computed from TRAIN only) so a
    # rare class is not ignored on an imbalanced dataset.
    weight = None
    if class_weighted:
        counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
        weight = torch.from_numpy(len(y_tr) / (num_classes * np.maximum(counts, 1)))
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    xt = torch.from_numpy(x_tr).float()
    yt = torch.from_numpy(y_tr).long()
    n = len(yt)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(n)
        epoch_loss = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            opt.zero_grad()
            out = model(xt[idx])
            loss = loss_fn(out, yt[idx])
            loss.backward()
            opt.step()
            epoch_loss += float(loss) * len(idx)
        # Progress is reported on VAL, never TEST: the held-out set is only
        # touched twice, before and after training.
        val_msg = f"val_acc={accuracy(model, x_va, y_va):.3f}" if len(y_va) else ""
        print(f"epoch {epoch + 1:>2}/{epochs}  loss={epoch_loss / n:.4f}  {val_msg}")
    train_seconds = time.perf_counter() - t_train

    # AFTER: trained accuracy on the SAME held-out test set.
    pred = predict(model, x_te)
    trained_acc = float((pred == y_te).mean())
    trained_bal = balanced_accuracy(pred, y_te)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_te, pred):
        confusion[int(t), int(p)] += 1

    # Publish the trained weights as a versioned artifact (Arc 2 shape).
    wbuf = io.BytesIO()
    torch.save(model.state_dict(), wbuf)
    weights = wbuf.getvalue()
    model_id = f"clf-{int(time.time())}-{hashlib.sha256(weights).hexdigest()[:8]}"
    model_key = f"{out_prefix.strip('/')}/{model_id}/model.pt"
    store.put_bytes(model_key, weights, content_type="application/octet-stream")

    metrics = {
        "model_id": model_id,
        "model_key": model_key,
        "task": task,
        "num_classes": num_classes,
        "width": width,
        "sample_shape": list(sample_shape),
        "model_class": type(model).__name__,
        "epochs": epochs,
        "class_weighted": class_weighted,
        "train_seconds": round(train_seconds, 2),
        "majority_class_test_accuracy": round(majority_acc, 4),
        "baseline_test_accuracy": round(baseline_acc, 4),
        "trained_test_accuracy": round(trained_acc, 4),
        "baseline_balanced_accuracy": round(baseline_bal, 4),
        "trained_balanced_accuracy": round(trained_bal, 4),
        "improvement": round(trained_acc - baseline_acc, 4),
        "confusion_matrix": confusion.tolist(),
        "test_samples": int(len(y_te)),
        "created": time.time(),
        "sha256": hashlib.sha256(weights).hexdigest(),
    }
    store.put_bytes(f"{out_prefix.strip('/')}/{model_id}/metrics.json",
                    json.dumps(metrics, indent=2).encode("utf-8"))
    store.put_bytes(f"{out_prefix.strip('/')}/latest.json", json.dumps({
        "model_id": model_id, "model_key": model_key, "sha256": metrics["sha256"],
    }, indent=2).encode("utf-8"))

    print(
        f"\nmajority-class floor  test accuracy: {majority_acc:.1%}\n"
        f"BEFORE (random-init)  test accuracy: {baseline_acc:.1%}  "
        f"(balanced {baseline_bal:.1%})\n"
        f"AFTER  (trained)      test accuracy: {trained_acc:.1%}  "
        f"(balanced {trained_bal:.1%})  [{train_seconds:.1f}s training]\n"
        f"improvement: {trained_acc - baseline_acc:+.1%} on {len(y_te)} held-out samples\n"
        f"published: s3://{store.bucket}/{model_key}"
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI spectral classifier train + eval")
    p.add_argument("--bucket", required=True)
    p.add_argument("--dataset-key", default="curated/dataset.npz")
    p.add_argument("--out-prefix", default="models")
    p.add_argument("--num-classes", type=int, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--region", default=None)
    p.add_argument("--store", choices=["boto3", "cli"], default="boto3")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = make_store(args.bucket, args.region, args.store)
    train_and_eval(store, args.dataset_key, args.out_prefix, args.num_classes,
                   args.epochs, args.lr, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
