"""Outer loop (cloud): escalations -> Claude verdicts -> curate -> retrain -> publish.

Implements docs/CLOSED_LOOP_CONTRACT.md "Outer loop". Runs on the EC2 GPU
instance against the landing bucket; runs offline against workflow.MemStore in
tests.

Two entry points:

  --bootstrap   publish the v0 bundle: SpectralCNN trained on the known
                classes only (default: the 4 in instrument.spectra.CLASS_SIGNATURES).
  --run-ids     one outer-loop cycle over the escalations of the given run(s).

Dataset shape and label space come from a DatasetSpec (instrument/dataset_spec.py,
``--dataset-spec path.json``); model/training knobs from TrainConfig. Both
default to the values this sample was measured with. See
docs/BRING_YOUR_OWN_DATA.md.

Honesty rules enforced here:
  * Training labels for escalated windows come ONLY from the reasoner verdicts.
    ``ground_truth_for_scoring`` is read only by :func:`score_verdicts`, after
    the labels are fixed, to report how often Claude was right.
  * Every verdict carries ``source``. If any verdict is not a real Bedrock call
    the cycle's ``reasoner_source`` says so ("fallback" or "mixed").
  * Spectra are synthetic (instrument/spectra.py emulator); every summary says so.

Usage (EC2):
    python -m cloud.outer_loop --store boto3 --bucket <b> --region us-west-2 --bootstrap
    python -m cloud.outer_loop --store boto3 --bucket <b> --region us-west-2 \\
        --run-ids r1-abc --live --epochs 15
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import uuid
from dataclasses import asdict, dataclass

import numpy as np

try:
    from cloud import reasoner as reasoner_mod
    from edge.protocol import pack_blob
    from edge.reduce import RawPacket, inflate_chunk, reduce_window
    from instrument import spectra
    from instrument.dataset_spec import DEFAULT_SPEC, DatasetSpec, load_spec
    from pipeline.curate import curate
    from pipeline.model import SpectralCNN
    from workflow.workflow import make_store
except ModuleNotFoundError:  # pragma: no cover - script-path convenience
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from cloud import reasoner as reasoner_mod
    from edge.protocol import pack_blob
    from edge.reduce import RawPacket, inflate_chunk, reduce_window
    from instrument import spectra
    from instrument.dataset_spec import DEFAULT_SPEC, DatasetSpec, load_spec
    from pipeline.curate import curate
    from pipeline.model import SpectralCNN
    from workflow.workflow import make_store

WIDTH = 512
PACKETS_PER_WINDOW = 32
CHANNELS = 32  # SpectralCNN default; recorded in the bundle so the edge rebuilds it
# Peak POSITION is what separates the signatures, and a single global average
# pool erases it (signatures A and C both have two peaks). 16 coarse bins keep
# position. Must match the edge: edge.signature_library.build_spectral_cnn
# reads meta["pool_bins"].
POOL_BINS = 16
SIMILARITY_THRESHOLD = 0.80
CONFIDENCE_GATE = 0.90
# Near-miss floor = mean - K * std of held-out window-mean similarity per class
# (edge.signature_library.calibrate_window_floors). 0 disables the check.
WINDOW_FLOOR_K = 6.0
KNOWN_SIGNATURES: dict[int, list[float]] = dict(spectra.CLASS_SIGNATURES)
# Contract value; prefer the emulator's definition once it exists.
NOVEL_SIGNATURES: dict[int, list[float]] = dict(
    getattr(spectra, "NOVEL_SIGNATURES", None) or {4: [0.27, 0.66, 0.72]})
KNOWN_NAMES = {0: "signature-A", 1: "signature-B", 2: "signature-C", 3: "signature-D"}
NOVEL_NAME = "novel-1"
SMOOTH_KERNEL = 9  # edge.signature_library.SMOOTH_KERNEL; recorded in the bundle
SYNTHETIC_NOTE = ("spectra are synthetic, produced by the instrument/spectra.py emulator; "
                  "the pipeline, Claude calls, training and metrics are real")



@dataclass(frozen=True)
class TrainConfig:
    """Model + training knobs. Architecture fields are written into the bundle,
    so the edge rebuilds the same network without code changes."""

    lr: float = 1e-3
    batch: int = 64
    channels: int = CHANNELS
    pool_bins: int = POOL_BINS
    similarity_threshold: float = SIMILARITY_THRESHOLD
    confidence_gate: float = CONFIDENCE_GATE
    smooth_kernel: int = SMOOTH_KERNEL
    window_floor_k: float = WINDOW_FLOOR_K


DEFAULT_TRAIN = TrainConfig()


def _spec(spec: "DatasetSpec | None") -> "DatasetSpec":
    return DEFAULT_SPEC if spec is None else spec


def _class_range(ids) -> str:
    ids = sorted(ids)
    return f"{ids[0]}-{ids[-1]}" if len(ids) > 1 else str(ids[0])


ESC_PREFIX = "escalations"
MODEL_PREFIX = "models"
CURATED_PREFIX = "curated/closed_loop"
OUTER_PREFIX = "outer_loop"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _spectrum_from_peaks(peaks, width: int, rng: np.random.Generator,
                         noise: float = 0.15) -> np.ndarray:
    """Same generative form as instrument.spectra.make_spectrum, for any peak set."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    s = np.zeros(width, dtype=np.float32)
    for c in peaks:
        h = 1.0 + rng.normal(0.0, 0.1)
        s += h * np.exp(-0.5 * ((x - (c + rng.normal(0.0, 0.01))) / 0.02) ** 2)
    s += rng.normal(0.0, noise, width).astype(np.float32)
    return s.astype(np.float32)


def _window(peaks, start_seq: int, rng, width: int = WIDTH,
            packets_per_window: int = PACKETS_PER_WINDOW) -> list[RawPacket]:
    return [RawPacket(seq=start_seq + i, samples=_spectrum_from_peaks(peaks, width, rng))
            for i in range(packets_per_window)]


def known_library_for_prompt(spec: "DatasetSpec | None" = None) -> dict:
    """Known signature peak positions given to the reasoner (no novel class)."""
    spec = _spec(spec)
    names = spec.names()
    return {str(k): {"name": names[k], "peaks": spec.known[k]} for k in spec.known_ids}


def pick_device(requested: str | None = None):
    import torch

    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _json(obj) -> bytes:
    return json.dumps(obj, indent=2).encode("utf-8")


def _list_escalations(store, run_id: str) -> list[str]:
    return [k for k in store.list_chunk_keys(ESC_PREFIX, run_id)]


def _write_labeled_run(store, raw_prefix: str, run_id: str, chunk: bytes, manifest: dict):
    """Write one labeled pseudo-run (chunk + manifest) for pipeline.curate."""
    store.put_bytes(f"{raw_prefix}/{run_id}/chunk-000.bin", chunk,
                    content_type="application/octet-stream")
    store.put_bytes(f"{raw_prefix}/{run_id}/_manifest.json", _json(manifest))


def _seed_runs(store, raw_prefix: str, windows_per_class: int, seed: int,
               spec: "DatasetSpec | None" = None) -> list[str]:
    """Known-class seed data regenerated from the emulator, labeled by construction.

    With your own data, replace this with your labeled known-class windows
    (same chunk + manifest layout); see docs/BRING_YOUR_OWN_DATA.md.
    """
    spec = _spec(spec)
    ppw = spec.packets_per_window
    rng = np.random.default_rng(seed)
    ids = []
    for cid in spec.known_ids:
        peaks = spec.known[cid]
        for w in range(windows_per_class):
            rid = f"seed-c{cid}-w{w:03d}"
            chunk = reduce_window(_window(peaks, w * ppw, rng, spec.width, ppw))
            _write_labeled_run(store, raw_prefix, rid, chunk, {
                "label": cid, "label_source": "emulator_construction (known class seed)"})
            ids.append(rid)
    return ids


# ---------------------------------------------------------------------------
# training + bundle
# ---------------------------------------------------------------------------

def train_model(data: dict, num_classes: int, epochs: int, seed: int, device,
                lr: float = 1e-3, batch: int = 64, width: int | None = None,
                channels: int = CHANNELS, pool_bins: int = POOL_BINS):
    """Train SpectralCNN on x_train; return (model on cpu, metrics).

    width defaults to the curated data's own spectrum length.
    """
    import torch
    import torch.nn as nn

    from edge.signature_library import build_spectral_cnn

    torch.manual_seed(seed)
    # Same constructor the edge uses to load the bundle, so the two never drift.
    width = int(data["x_train"].shape[1]) if width is None else int(width)
    model = build_spectral_cnn(num_classes, width, channels, pool_bins).to(device)
    x_tr = torch.from_numpy(data["x_train"]).float().to(device)
    y_tr = torch.from_numpy(data["y_train"]).long().to(device)
    counts = np.bincount(data["y_train"], minlength=num_classes).astype(np.float32)
    weight = torch.from_numpy(len(data["y_train"]) / (num_classes * np.maximum(counts, 1)))
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(n)).to(device)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        print(f"epoch {epoch + 1:>2}/{epochs}  loss={total / max(n, 1):.4f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0
    model = model.cpu().eval()
    test_acc = _accuracy(model, data["x_test"], data["y_test"])
    return model, {"train_seconds": round(train_seconds, 3), "device": str(device),
                   "epochs": epochs, "test_accuracy": test_acc,
                   "train_samples": int(n), "test_samples": int(len(data["y_test"]))}


def _predict(model, x: np.ndarray) -> np.ndarray:
    import torch

    if len(x) == 0:
        return np.zeros(0, dtype=np.int64)
    with torch.no_grad():
        out = [model(torch.from_numpy(x[i : i + 256]).float()).argmax(1).numpy()
               for i in range(0, len(x), 256)]
    return np.concatenate(out)


def _accuracy(model, x, y) -> float | None:
    if len(y) == 0:
        return None
    return round(float((_predict(model, x) == y).mean()), 4)


def emulator_eval(model, class_peaks: dict[int, list[float]], per_class: int,
                  seed: int, width: int = WIDTH) -> dict:
    """Accuracy on FRESH emulator spectra with true labels (never trained on).

    For the novel class this is the honest check that Claude-labeled training
    data taught the model the real compound, not just Claude's opinion of it.
    """
    rng = np.random.default_rng(seed + 10_000)
    xs, ys = [], []
    for cid, peaks in class_peaks.items():
        for _ in range(per_class):
            xs.append(_spectrum_from_peaks(peaks, width, rng))
            ys.append(cid)
    x = np.stack(xs).astype(np.float32)
    y = np.asarray(ys)
    pred = _predict(model, x)
    return {
        "overall": round(float((pred == y).mean()), 4),
        "per_class": {str(c): round(float((pred[y == c] == c).mean()), 4)
                      for c in class_peaks},
        "samples_per_class": per_class,
        "note": "fresh emulator spectra with ground-truth labels; scoring only",
    }


def build_bundle(model, num_classes: int, class_names: dict, prototypes: dict,
                 trained_on: str, extra: dict | None = None,
                 cfg: TrainConfig | None = None) -> tuple[bytes, dict]:
    """bundle.bin = pack_blob(meta, torch state_dict bytes). Returns (bytes, meta).

    width is taken from the prototypes, so it always matches the data trained on.
    """
    cfg = cfg or DEFAULT_TRAIN
    import torch

    wbuf = io.BytesIO()
    torch.save(model.state_dict(), wbuf)
    weights = wbuf.getvalue()
    model_id = f"clf-{int(time.time())}-{hashlib.sha256(weights).hexdigest()[:8]}"
    meta = {
        "model_id": model_id,
        "num_classes": num_classes,
        "width": int(len(next(iter(prototypes.values())))),
        "arch": "SpectralCNN",
        "channels": cfg.channels,
        "pool_bins": cfg.pool_bins,
        "smooth_kernel": cfg.smooth_kernel,
        "class_names": {str(k): v for k, v in class_names.items()},
        "signature_library": {
            str(k): {"name": class_names[k],
                     "prototype": [round(float(v), 6) for v in prototypes[k]]}
            for k in sorted(prototypes)
        },
        "similarity_threshold": cfg.similarity_threshold,
        "confidence_gate": cfg.confidence_gate,
        "trained_on": trained_on,
        "created": time.time(),
    }
    if extra:
        meta.update(extra)
    return pack_blob(meta, weights), meta


def publish_bundle(store, bundle: bytes, meta: dict, metrics: dict) -> dict:
    model_id = meta["model_id"]
    key = f"{MODEL_PREFIX}/{model_id}/bundle.bin"
    digest = hashlib.sha256(bundle).hexdigest()
    store.put_bytes(key, bundle, content_type="application/octet-stream")
    store.put_bytes(f"{MODEL_PREFIX}/{model_id}/metrics.json",
                    _json({**metrics, "model_id": model_id, "sha256": digest}))
    pointer = {"model_id": model_id, "key": key, "sha256": digest}
    store.put_bytes(f"{MODEL_PREFIX}/latest.json", _json(pointer))
    print(f"published {model_id} sha256={digest[:12]} -> {store.bucket}/{key}", flush=True)
    return pointer


def _load_npz(store, key: str) -> dict:
    with np.load(io.BytesIO(store.get_bytes(key))) as d:
        return {k: d[k] for k in d.files}


def _latest_meta(store) -> dict | None:
    """Meta of the currently published bundle, or None before bootstrap."""
    from edge.protocol import unpack_blob

    try:
        ptr = json.loads(store.get_bytes(f"{MODEL_PREFIX}/latest.json").decode("utf-8"))
        return unpack_blob(store.get_bytes(ptr["key"]))[0]
    except Exception:  # noqa: BLE001 - no bundle yet (or unreadable): nothing to check
        return None


def _latency_summary(values: list[float]) -> dict | None:
    """p50 / max / total seconds of per-verdict reasoner calls (sequential)."""
    if not values:
        return None
    return {"p50": round(float(np.percentile(values, 50)), 3),
            "max": round(float(max(values)), 3), "total": round(float(sum(values)), 3),
            "n": len(values)}


def _prototypes_from_train(data: dict, classes) -> dict[int, np.ndarray]:
    return {int(c): data["x_train"][data["y_train"] == c].mean(axis=0) for c in classes}


def _window_floor_meta(data: dict, protos: dict, cfg: "TrainConfig", window: int,
                       seed: int) -> dict:
    """Bundle meta for the edge near-miss check, calibrated on the VALIDATION split.

    The prototypes are averaged from x_train, so calibrating on x_val keeps the
    floor honest. Empty when cfg.window_floor_k <= 0 (check disabled).
    """
    if cfg.window_floor_k <= 0:
        return {}
    from edge.signature_library import SignatureLibrary, calibrate_window_floors

    lib = SignatureLibrary(protos, {c: str(c) for c in protos}, cfg.smooth_kernel)
    floors = calibrate_window_floors(lib, data["x_val"], data["y_val"], window=window,
                                     k=cfg.window_floor_k, seed=seed)
    return {"window_similarity_floor": floors,
            "window_floor_calibration": {"k": cfg.window_floor_k, "window": window,
                                         "windows_per_class": 200, "split": "val"}}


# ---------------------------------------------------------------------------
# bootstrap (v0)
# ---------------------------------------------------------------------------

def bootstrap(store, epochs: int = 12, seed: int = 0, seed_windows_per_class: int = 24,
              device: str | None = None, eval_per_class: int = 200,
              spec: "DatasetSpec | None" = None, cfg: TrainConfig | None = None) -> dict:
    """Publish the v0 bundle: SpectralCNN on the spec's known classes only."""
    spec, cfg = _spec(spec), cfg or DEFAULT_TRAIN
    cycle_id = "v0-bootstrap"
    raw = f"{CURATED_PREFIX}/{cycle_id}/raw"
    run_ids = _seed_runs(store, raw, seed_windows_per_class, seed, spec)
    crange = _class_range(spec.known_ids)
    lineage = curate(store, raw, run_ids, spec.width, f"{CURATED_PREFIX}/{cycle_id}", seed,
                     source={"name": f"emulator known classes {crange}", "note": SYNTHETIC_NOTE})
    data = _load_npz(store, lineage["dataset_key"])
    dev = pick_device(device)
    num_classes = len(spec.known)
    model, tm = train_model(data, num_classes, epochs, seed, dev, cfg.lr, cfg.batch,
                            spec.width, cfg.channels, cfg.pool_bins)
    protos = _prototypes_from_train(data, spec.known_ids)
    names = spec.names()
    bundle, meta = build_bundle(model, num_classes, {c: names[c] for c in spec.known_ids},
                                protos, trained_on=f"emulator seed, known classes {crange}",
                                extra=_window_floor_meta(data, protos, cfg,
                                                         spec.packets_per_window, seed),
                                cfg=cfg)
    ev = emulator_eval(model, spec.known, eval_per_class, seed, spec.width)
    metrics = {**tm, "cycle_id": cycle_id, "emulator_eval": ev,
               "dataset_key": lineage["dataset_key"], "data_note": SYNTHETIC_NOTE,
               "dataset_spec": spec.to_dict(), "train_config": asdict(cfg)}
    pointer = publish_bundle(store, bundle, meta, metrics)
    summary = {"cycle_id": cycle_id, "model": pointer, **metrics}
    store.put_bytes(f"{OUTER_PREFIX}/{cycle_id}/summary.json", _json(summary))
    return summary


# ---------------------------------------------------------------------------
# one outer-loop cycle
# ---------------------------------------------------------------------------

def label_from_verdict(v: dict, novel_class: int) -> int | None:
    """Training label implied by a verdict. None = not usable for training."""
    if v.get("is_novel"):
        return novel_class
    m = v.get("matches_known_class")
    return int(m) if m is not None else None


def score_verdicts(records: list[dict], known_ids) -> dict:
    """Score verdicts against ground_truth_for_scoring (AFTER labels are fixed)."""
    known = {int(k) for k in known_ids}
    scored = correct = novel_tp = novel_gt = novel_called = 0
    for r in records:
        gt = r["header"].get("ground_truth_for_scoring")
        if gt is None:
            continue
        gt = int(gt)
        v = r["verdict"]
        scored += 1
        gt_novel = gt not in known
        novel_gt += gt_novel
        novel_called += bool(v.get("is_novel"))
        if gt_novel:
            ok = bool(v.get("is_novel"))
            novel_tp += ok
        else:
            ok = (not v.get("is_novel")) and v.get("matches_known_class") == gt
        correct += ok
    return {
        "scored": scored,
        "correct": correct,
        "accuracy": round(correct / scored, 4) if scored else None,
        "novel_ground_truth": novel_gt,
        "novel_called": novel_called,
        "novel_recall": round(novel_tp / novel_gt, 4) if novel_gt else None,
        "novel_precision": round(novel_tp / novel_called, 4) if novel_called else None,
    }


def _reasoner_source(records: list[dict]) -> str:
    sources = {r["verdict"].get("source", "unknown") for r in records}
    if not sources:
        return "none (no escalations)"
    if len(sources) == 1:
        return sources.pop()
    return "mixed: " + ",".join(sorted(sources))


def make_reasoner(live: bool, model: str, region: str):
    def _r(state: dict, library: dict) -> dict:
        return reasoner_mod.verdict(state, library, live=live, model=model, region=region)
    return _r


class LiveReasonerError(RuntimeError):
    """A --live cycle got fallback verdicts instead of model verdicts; nothing was published."""


def run_cycle(store, run_ids: list[str], reasoner, epochs: int = 12, seed: int = 0,
              seed_windows_per_class: int = 24, device: str | None = None,
              cycle_id: str | None = None, eval_per_class: int = 200,
              spec: "DatasetSpec | None" = None, cfg: TrainConfig | None = None,
              require_model_verdicts: bool = False) -> dict:
    """Escalations of run_ids -> verdicts -> curate -> train -> publish -> summary.

    require_model_verdicts=True (the CLI sets it for --live): if any verdict came
    from the labeled fallback instead of the model, stop before curating,
    training or publishing, write the verdicts and errors for diagnosis, and
    raise LiveReasonerError. A failing model call must never be hidden behind a
    deterministic fallback that still produces a perfect-looking cycle.
    """
    spec, cfg = _spec(spec), cfg or DEFAULT_TRAIN
    cycle_id = cycle_id or f"c{int(time.time())}-{uuid.uuid4().hex[:6]}"
    library = known_library_for_prompt(spec)
    novel_class = spec.novel_class  # = number of known classes
    latest = _latest_meta(store)
    if latest is not None and int(latest["width"]) != spec.width:
        raise ValueError(f"published bundle has width {latest['width']} but the dataset spec "
                         f"says {spec.width}; pass the matching --dataset-spec")

    # 1-2. read escalations and ask the reasoner.
    records: list[dict] = []
    for run_id in run_ids:
        for key in _list_escalations(store, run_id):
            header = json.loads(store.get_bytes(key[:-4] + ".json").decode("utf-8"))
            chunk = store.get_bytes(key)
            tensor, _meta = inflate_chunk(chunk)
            if tensor.ndim != 2 or int(tensor.shape[1]) != spec.width:
                raise ValueError(f"escalation {key} has shape {tuple(tensor.shape)}; the "
                                 f"dataset spec expects (n, {spec.width})")
            # The reasoner sees only the spectrum-derived state. Ground truth is
            # deliberately not passed.
            state = {"kind": "escalated-window", "width": int(tensor.shape[1]),
                     "spectra": int(tensor.shape[0]),
                     "edge_reason": header.get("reason"),
                     "peaks": reasoner_mod.peak_summary(tensor.mean(axis=0))}
            if header.get("window_similarity") is not None:
                state["edge_window_similarity"] = header["window_similarity"]
                state["edge_window_floor"] = header.get("window_floor")
            t_v = time.perf_counter()
            v = reasoner(state, library)
            v["latency_s"] = round(time.perf_counter() - t_v, 3)
            records.append({"run_id": run_id, "key": key, "header": header,
                            "state": state, "verdict": v, "_chunk": chunk,
                            "_mean": tensor.mean(axis=0)})
    print(f"cycle {cycle_id}: {len(records)} escalations from {run_ids}", flush=True)
    fell_back = [r for r in records if r["verdict"].get("source") == "fallback"]
    if require_model_verdicts and fell_back:
        errors = sorted({r["verdict"].get("error", "no error recorded") for r in fell_back})
        store.put_bytes(f"{OUTER_PREFIX}/{cycle_id}/failed_verdicts.json", _json({
            "cycle_id": cycle_id, "run_ids": run_ids, "escalations": len(records),
            "fallback_count": len(fell_back), "errors": errors,
            "note": "nothing was curated, trained or published"}))
        raise LiveReasonerError(
            f"{len(fell_back)} of {len(records)} verdicts fell back instead of coming from "
            f"the model, so nothing was published. First error: {errors[0]}. Details: "
            f"{OUTER_PREFIX}/{cycle_id}/failed_verdicts.json. Pass --allow-fallback to "
            "publish anyway.")

    # 3. labels from verdicts ONLY. (Ground truth is not read here.)
    # Near-miss windows are never trained on automatically. A near miss is close
    # to a known class by construction, so a "matches known" verdict would fold
    # it into that class and undo the edge's catch, and a "novel" verdict would
    # merge it with any other novel compound in this cycle (one novel class per
    # cycle). Claude's verdict is kept as a recommendation for a person.
    held = []
    for r in records:
        if r["header"].get("reason") == "near_miss":
            r["label"] = None
            r["held_for_review"] = True
            held.append(r)
        else:
            r["label"] = label_from_verdict(r["verdict"], novel_class)
    if held:
        store.put_bytes(f"{OUTER_PREFIX}/{cycle_id}/held_for_review.json", _json({
            "cycle_id": cycle_id,
            "note": ("edge near_miss escalations: not used for training; a person decides "
                     "what each compound is. verdict is the reasoner's recommendation."),
            "windows": [{"run_id": r["run_id"], "window": r["header"].get("window"),
                         "escalation_key": r["key"], "peaks": r["state"]["peaks"],
                         "verdict": r["verdict"]} for r in held]}))

    # 4. curate: seed known data + verdict-labeled escalations.
    raw = f"{CURATED_PREFIX}/{cycle_id}/raw"
    curate_ids = _seed_runs(store, raw, seed_windows_per_class, seed, spec)
    for r in records:
        if r["label"] is None:
            continue
        rid = f"esc-{r['run_id']}-w{int(r['header']['window']):05d}"
        _write_labeled_run(store, raw, rid, r["_chunk"], {
            "label": r["label"], "label_source": "reasoner_verdict",
            "verdict_source": r["verdict"].get("source"), "escalation_key": r["key"]})
        r["curated_run_id"] = rid
        curate_ids.append(rid)
    lineage = curate(store, raw, curate_ids, spec.width, f"{CURATED_PREFIX}/{cycle_id}", seed,
                     source={"name": "closed loop: emulator seed + reasoner-labeled escalations",
                             "note": SYNTHETIC_NOTE})
    lineage["label_provenance"] = {
        "seed": "emulator construction (known classes)",
        "escalations": "reasoner verdicts only; ground_truth_for_scoring never used",
        "escalation_runs": {r["curated_run_id"]: {"label": r["label"],
                                                 "verdict_source": r["verdict"].get("source"),
                                                 "escalation_key": r["key"]}
                            for r in records if "curated_run_id" in r},
    }
    store.put_bytes(f"{CURATED_PREFIX}/{cycle_id}/lineage.json", _json(lineage))
    data = _load_npz(store, lineage["dataset_key"])

    # 5. train, new library, publish.
    novel_windows = [r for r in records if r["label"] == novel_class]
    num_classes = novel_class + 1 if novel_windows else novel_class
    dev = pick_device(device)
    model, tm = train_model(data, num_classes, epochs, seed, dev, cfg.lr, cfg.batch,
                            spec.width, cfg.channels, cfg.pool_bins)
    protos = _prototypes_from_train(data, spec.known_ids)
    names = spec.names()
    class_names = {c: names[c] for c in spec.known_ids}
    proposed = []
    if novel_windows:
        protos[novel_class] = np.mean([r["_mean"] for r in novel_windows], axis=0)
        class_names[novel_class] = spec.novel_name()
        proposed = sorted({r["verdict"].get("proposed_label", "") for r in novel_windows})
    reasoner_source = _reasoner_source(records)
    bundle, meta = build_bundle(
        model, num_classes, class_names, protos,
        trained_on=f"cycle {cycle_id}: emulator seed + reasoner-labeled escalations of "
                   f"{','.join(run_ids)}",
        extra={"novel_proposed_labels": proposed, "reasoner_source": reasoner_source,
               **_window_floor_meta(data, protos, cfg, spec.packets_per_window, seed)},
        cfg=cfg)
    eval_peaks = dict(spec.known)
    if novel_windows:
        eval_peaks.update(spec.novel)
    ev = emulator_eval(model, eval_peaks, eval_per_class, seed, spec.width)
    metrics = {**tm, "cycle_id": cycle_id, "emulator_eval": ev,
               "test_accuracy_note": "held-out curated test split; escalation labels "
                                     "in it are reasoner labels",
               "dataset_key": lineage["dataset_key"], "data_note": SYNTHETIC_NOTE,
               "dataset_spec": spec.to_dict(), "train_config": asdict(cfg)}
    pointer = publish_bundle(store, bundle, meta, metrics)

    # 6. score verdicts (after the fact) and write verdicts + summary.
    scoring = score_verdicts(records, spec.known_ids)
    verdicts_out = [{"run_id": r["run_id"], "window": r["header"].get("window"),
                     "escalation_key": r["key"], "edge_reason": r["header"].get("reason"),
                     "peaks": r["state"]["peaks"], "verdict": r["verdict"],
                     "training_label": r["label"],
                     "held_for_review": bool(r.get("held_for_review")),
                     "ground_truth_for_scoring": r["header"].get("ground_truth_for_scoring")}
                    for r in records]
    store.put_bytes(f"{OUTER_PREFIX}/{cycle_id}/verdicts.json", _json(verdicts_out))
    fallback_n = sum(1 for r in records if r["verdict"].get("source") == "fallback")
    summary = {
        "cycle_id": cycle_id,
        "run_ids": run_ids,
        "data_note": SYNTHETIC_NOTE,
        "escalations": len(records),
        "verdict_counts": {
            "novel": sum(1 for r in records if r["verdict"].get("is_novel")),
            "matched_known": sum(1 for r in records if not r["verdict"].get("is_novel")
                                 and r["verdict"].get("matches_known_class") is not None),
            "unlabeled": sum(1 for r in records if r["label"] is None),
            "held_for_review": len(held),
        },
        "verdict_accuracy": scoring,
        "reasoner_source": reasoner_source,
        "reasoner_fallback_count": fallback_n,
        "reasoner_errors": [r["verdict"]["error"] for r in records if "error" in r["verdict"]],
        "verdict_latency_s": _latency_summary([r["verdict"]["latency_s"] for r in records]),
        "verdict_tokens": {
            k: sum((r["verdict"].get("usage") or {}).get(k) or 0 for r in records)
            for k in ("input_tokens", "output_tokens")},
        "labels_from": "reasoner verdicts only (ground truth used for scoring only)",
        "num_classes": num_classes,
        "train_seconds": tm["train_seconds"],
        "device": tm["device"],
        "epochs": tm["epochs"],
        "test_accuracy": tm["test_accuracy"],
        "emulator_eval": ev,
        "dataset_key": lineage["dataset_key"],
        "lineage_key": f"{CURATED_PREFIX}/{cycle_id}/lineage.json",
        "model": pointer,
    }
    if fallback_n:
        summary["warning"] = (f"{fallback_n} of {len(records)} verdicts came from the labeled "
                              "fallback, not Claude")
    store.put_bytes(f"{OUTER_PREFIX}/{cycle_id}/summary.json", _json(summary))
    print(json.dumps({k: summary[k] for k in ("cycle_id", "escalations", "verdict_accuracy",
                                              "reasoner_source", "device", "train_seconds",
                                              "test_accuracy")}, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI closed-loop outer loop")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bootstrap", action="store_true", help="publish the v0 bundle")
    mode.add_argument("--run-ids", help="comma-separated run ids to process")
    p.add_argument("--store", choices=["mem", "boto3", "cli"], default="boto3")
    p.add_argument("--bucket", default="mem")
    p.add_argument("--region", default="us-west-2")
    p.add_argument("--live", action="store_true", help="real Claude on Bedrock")
    p.add_argument("--allow-fallback", action="store_true",
                   help="with --live, still train and publish if some model calls failed "
                        "and fell back (default: stop, publish nothing, exit 3)")
    p.add_argument("--model", default=reasoner_mod.DEFAULT_CLAUDE_MODEL)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed-windows-per-class", type=int, default=24)
    p.add_argument("--device", default=None, help="force cuda/cpu (default: auto)")
    p.add_argument("--cycle-id", default=None)
    p.add_argument("--dataset-spec", default=None,
                   help="JSON dataset spec (instrument/dataset_spec.py); default: shipped emulator")
    p.add_argument("--lr", type=float, default=DEFAULT_TRAIN.lr)
    p.add_argument("--batch", type=int, default=DEFAULT_TRAIN.batch)
    p.add_argument("--channels", type=int, default=DEFAULT_TRAIN.channels,
                   help="SpectralCNN width (multiple of 8; recorded in the bundle)")
    p.add_argument("--pool-bins", type=int, default=DEFAULT_TRAIN.pool_bins,
                   help="positional pooling bins (recorded in the bundle)")
    p.add_argument("--similarity-threshold", type=float,
                   default=DEFAULT_TRAIN.similarity_threshold)
    p.add_argument("--confidence-gate", type=float, default=DEFAULT_TRAIN.confidence_gate)
    p.add_argument("--window-floor-k", type=float, default=DEFAULT_TRAIN.window_floor_k,
                   help="near-miss floor = mean - K * std of held-out window-mean "
                        "similarity per class; 0 disables the edge near-miss check")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = make_store(args.bucket, args.region, args.store)
    spec = load_spec(args.dataset_spec)
    cfg = TrainConfig(lr=args.lr, batch=args.batch, channels=args.channels,
                      pool_bins=args.pool_bins, similarity_threshold=args.similarity_threshold,
                      confidence_gate=args.confidence_gate, window_floor_k=args.window_floor_k)
    if args.bootstrap:
        bootstrap(store, args.epochs, args.seed, args.seed_windows_per_class, args.device,
                  spec=spec, cfg=cfg)
    else:
        if not args.live:
            print("WARNING: --live not set; verdicts use the labeled fallback, not Claude",
                  file=sys.stderr)
        try:
            run_cycle(store, [r for r in args.run_ids.split(",") if r],
                      make_reasoner(args.live, args.model, args.region), args.epochs, args.seed,
                      args.seed_windows_per_class, args.device, args.cycle_id,
                      spec=spec, cfg=cfg,
                      require_model_verdicts=args.live and not args.allow_fallback)
        except LiveReasonerError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
