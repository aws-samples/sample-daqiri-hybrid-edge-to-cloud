# Closed-loop contract (edge <-> cloud)

The closed-loop demo runs the inner loop at the edge and the outer loop in the
cloud, twice:

1. Run 1: the edge (DGX Spark) classifies spectra. A compound it has never seen
   ("novel") is injected. Low-confidence or unknown windows are escalated.
2. Escalations cross the WAN to the EC2 receiver and land in S3.
3. The outer loop (EC2) asks Claude on Bedrock for a verdict on each escalation,
   groups confirmed-novel escalations into a new class, curates, retrains the
   CNN on the GPU, and publishes a new model bundle (weights + signature library).
4. The edge pulls the new bundle over its own outbound connection, verifies the
   sha256, and applies it.
5. Run 2: same stream. The novel compound is now decided at the edge.

All numbers in the final table are measured in the run.

## Honesty rules (non-negotiable)

- Training labels for the new class come ONLY from Claude's verdicts. Ground
  truth travels with escalations in `ground_truth_for_scoring` and is used ONLY
  to score Claude and the edge after the fact. A test must assert this.
- The Claude call is real (Bedrock). If it fails, the run records
  `reasoner_source: "fallback"` and the summary says so. Never silent.
- The edge holds no AWS credentials. It only speaks the frame protocol below.
- Spectra are synthetic (instrument/spectra.py); say so in every summary.

## Data

Defaults below; every value is a `DatasetSpec` field
(instrument/dataset_spec.py). See docs/BRING_YOUR_OWN_DATA.md.

- Width: 512 channels per spectrum (fits one UDP datagram with header).
- Known classes 0-3: `instrument.spectra.CLASS_SIGNATURES` (unchanged).
- Novel compound: class id 4, `NOVEL_SIGNATURES = {4: [0.27, 0.66, 0.72]}`,
  defined in instrument/spectra.py but NOT part of the initial known set.
- A run is N windows of 32 spectra; each window is one class. Run 1 mixes
  known classes with a configurable novel fraction (default 0.25).

## Wire protocol (edge/protocol.py)

TCP to the receiver port (9000). Frames: `encode_frame(kind, payload)`.
Closed-loop payloads are `pack_blob(header, body)`.

| Kind | Direction | Header | Body |
|---|---|---|---|
| TENSOR (1) | edge->cloud | n/a (raw reduced chunk) | `reduce_window` chunk |
| EOS (2) | edge->cloud | n/a | empty |
| ESCALATION (3) | edge->cloud | see below | `reduce_window` chunk |
| MODEL_REQUEST (4) | edge->cloud | `{"current_model_id": str or null}` | empty |
| MODEL (5) | cloud->edge | `{"model_id","sha256","bytes"}` | model bundle bytes |
| NO_UPDATE (6) | cloud->edge | `{"model_id": current}` | empty |

A connection carries any number of ESCALATION frames, then optionally one
MODEL_REQUEST (the receiver replies MODEL or NO_UPDATE on the same socket),
then EOS. The receiver writes the run manifest on EOS.

ESCALATION header:

```json
{"run_id": "r1-...", "window": 7, "seq_lo": 224, "seq_hi": 255,
 "edge_model_id": "clf-...", "predicted": 2, "confidence": 0.41,
 "max_similarity": 0.52, "reason": "unknown|low_confidence|near_miss",
 "ground_truth_for_scoring": 4}
```

## S3 layout (landing bucket)

- `escalations/<run_id>/<window:05d>.bin` (chunk) and `.json` (header)
- `escalations/<run_id>/_manifest.json` (written on EOS, includes edge run stats)
- `models/<model_id>/bundle.bin`, `models/<model_id>/metrics.json`
- `models/latest.json` = `{"model_id","key","sha256"}`
- `outer_loop/<cycle_id>/verdicts.json`, `outer_loop/<cycle_id>/summary.json`
- `curated/closed_loop/...` (curation output, with lineage)

## Model bundle format

`bundle.bin` = `pack_blob(meta, torch_state_dict_bytes)` where `meta` is:

```json
{"model_id": "clf-...", "num_classes": 5, "width": 512,
 "class_names": {"0": "signature-A", "4": "novel-1"},
 "signature_library": {"0": {"name": "signature-A", "prototype": [512 floats]}},
 "similarity_threshold": 0.80, "confidence_gate": 0.90,
 "trained_on": "...", "created": 0.0}
```

The MODEL frame header `sha256` is the sha256 of `bundle.bin`. The edge
verifies it before applying.

## Edge gate (edge/edge_loop.py)

For each spectrum: smooth, then max cosine similarity to library prototypes.
`unknown` if max_similarity < similarity_threshold. Else CNN (SpectralCNN from
pipeline/model.py) predicts a class with softmax confidence; `low_confidence`
if confidence < confidence_gate. A window escalates if more than half of its
spectra are unknown or low_confidence. Otherwise, if the bundle meta carries
`window_similarity_floor` (class id -> floor), the window's mean spectrum is
compared with the best-matching prototype, and the window escalates as
`near_miss` when that similarity is below the class's floor. The outer loop
calibrates the floors on the validation split (mean - k * std of 200 resampled
window means per class, `window_floor_calibration` records k and the window
size). Bundles without floors skip this check. Otherwise the window is decided
locally. A `near_miss` escalation header also carries `window_similarity` and
`window_floor`, which the outer loop passes to the reasoner as
`edge_window_similarity` and `edge_window_floor`. The outer loop never trains on
a `near_miss` window; it lists them in `outer_loop/<cycle>/held_for_review.json`
with the reasoner's verdict as a recommendation for a person.

## Outer loop (cloud/outer_loop.py)

1. Read escalations for the given run(s).
2. For each escalated window: compute a peak summary of the window mean and ask
   Claude (`us.anthropic.claude-sonnet-5-5` by default) for a JSON verdict
   `{"is_novel": bool, "matches_known_class": int|null, "peaks": [...],
   "proposed_label": str, "action": one of CONTINUE_SCAN |
   TRIGGER_MS3_FRAGMENTATION | DILUTE_AND_RESCAN | FLAG_FOR_HUMAN, "rationale": str}`
   given the known signature library peak positions.
3. Windows Claude calls novel become class `num_known` ("novel-1"); windows it
   matches to a known class get that label.
4. Curate: known-class seed data (regenerated from the emulator, labeled by
   construction) + Claude-labeled escalations. Train SpectralCNN on GPU if
   available. Hold out a test split.
5. Build the new signature library (add the novel prototype = mean of
   Claude-labeled novel windows). Publish the bundle and latest.json.
6. Write summary.json: verdict accuracy vs ground truth, counts, train seconds,
   device, test accuracy, reasoner_source.

v0 bundle: before run 1 the outer loop publishes a v0 bundle trained on the 4
known classes only (`--bootstrap`).
