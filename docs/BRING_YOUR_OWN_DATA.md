# Bring your own data, model, and Decider library

The sample ships with one synthetic dataset: 512-bin spectra, 32 spectra per
window, four known classes (ids 0-3) and one novel compound (id 4), all from
the `instrument/spectra.py` emulator. None of the pipeline stages are tied to
those numbers. This page shows where each of them is set, how to replace the
data source, the model, and the Decider library, and what is still fixed.

`tests/test_generality.py` runs the whole closed loop on another dataset shape
(256-bin spectra, 16 spectra per window, three known classes at other peak
positions) with no code changes. The edge escalates the novel compound in run
1 (6 of 24 windows) and decides it locally in run 2 (0 of 24) after one outer
loop cycle. That test uses the offline fallback reasoner, so it needs no AWS.

## 1. Describe your dataset: the DatasetSpec

`instrument/dataset_spec.py` holds the shape and label space of a dataset in
one object. The default (`DEFAULT_SPEC`) reproduces the shipped emulator
exactly, so default runs give the same weights and metrics as before.

```json
{
  "name": "my-dataset",
  "width": 256,
  "packets_per_window": 16,
  "known": {"0": {"name": "compound-a", "peaks": [0.12, 0.30]},
            "1": {"name": "compound-b", "peaks": [0.50]},
            "2": {"name": "compound-c", "peaks": [0.70, 0.88]}},
  "novel": {"3": {"name": "novel-x", "peaks": [0.40, 0.60, 0.95]}}
}
```

| Field | Meaning | Rule |
|---|---|---|
| `width` | bins per spectrum | >= 16 |
| `packets_per_window` | spectra per triage window | >= 1 |
| `known` | class id -> name and peak positions | ids must be 0..N-1 (CNN output index i is class id i) |
| `novel` | what the emulator injects as the unseen compound (optional) | at most one, id N |
| `peaks` | peak positions as fractions of the width, 0-1 | used by the emulator and the offline fallback reasoner only |

Pass it with `--dataset-spec path.json` to:

- `python -m cloud.outer_loop` (bootstrap and cycles: seed data, label space,
  reasoner library, emulator scoring)
- `python -m edge.edge_loop` (simulation source and `--bootstrap-local`)
- `python -m instrument.udp_emitter` (the DAQIRI loopback emitter)
- `python -m demo.registry_match` (recorded in the run spec's `data` block)

Use the same spec file on every stage of one experiment. The outer loop refuses
to run a cycle when the published bundle's width differs from the spec's, and
when an escalated window's shape differs from `(n, width)`.

## 2. Plug in your own spectral data

A real instrument replaces the emulator. The pipeline needs three things from
it.

### Producer contract (edge input)

The edge loop consumes windows: an iterable of `(window_index, packets,
ground_truth)` where `packets` is a list of `edge.reduce.RawPacket(seq,
samples)` and `samples` is a 1-D `float32` array of length `width`. Packets
in a window are sorted by `seq` before triage. `ground_truth` is only for
scoring and is never used for training. Without real ground truth the edge's
per-class accuracy and the outer loop's verdict accuracy are not meaningful
(the outer loop scores a verdict only when `ground_truth_for_scoring` is not
null; an id outside the known set is scored as novel).

Two sources are built in:

- `simulation_source(args, spec)` in `edge/edge_loop.py`: the emulator.
- `DaqiriUdpSource`: real DAQIRI UDP RX. Each datagram is
  `>II` (seq, window index) followed by `width` little-endian float32 samples
  (`instrument/udp_emitter.py: encode_datagram`). It needs `--labels`, a JSON
  side file with a `labels` list (one entry per window, scoring only).

To add your own, write a generator with the same yield shape and select it in
`edge_loop.run()` next to the two above.

The spectrum length is read from the applied model bundle (`meta["width"]`);
you only pass `--width` to pin it, and the edge fails closed if it disagrees
with the bundle or if a window arrives with another length.

### Frame format (edge to cloud)

Unchanged and dataset-agnostic (`edge/protocol.py`,
`docs/CLOSED_LOOP_CONTRACT.md`). An escalated window travels as
`ESCALATION` = `pack_blob(header_json, reduce_window(packets))`. The reduced
chunk is self-describing: its JSON header carries `shape`, `dtype` (int8),
`scale`, `codec` (zlib) and the seq range, so the receiver and the outer loop
recover `(n, width)` without out-of-band metadata. The header fields
(`run_id`, `window`, `seq_lo`, `seq_hi`, `edge_model_id`, `predicted`,
`confidence`, `max_similarity`, `reason`, `ground_truth_for_scoring`) do not
depend on the dataset.

### Labeled windows for training (window / label manifest)

`pipeline/curate.py` builds the training set from runs laid out as:

```
<prefix>/<run_id>/chunk-*.bin        reduce_window chunks, each (n, width)
<prefix>/<run_id>/_manifest.json     {"label": <int class id>, "split": "test" (optional), ...}
```

One label per run (a window of one class). A manifest with `"split": "test"`
puts that run in the held-out test set (use it for a published split);
otherwise curation makes a deterministic 70/15/15 split. Chunks whose shape
differs from the expected sample shape are dropped and counted in the
lineage.

The outer loop currently regenerates the known-class seed data from the
emulator (`_seed_runs` in `cloud/outer_loop.py`). With real data, replace
`_seed_runs` with a function that writes your labeled known-class windows in
the layout above and returns their run ids. Escalated windows are labeled
from reasoner verdicts and written in the same layout automatically.

## 3. Plug in your own CNN or model

### Bundle format

`bundle.bin = pack_blob(meta, torch_state_dict_bytes)`. The edge reads
everything it needs to rebuild and gate from `meta`:

| Key | Required | Used for |
|---|---|---|
| `model_id` | yes | identity; safe charset `[A-Za-z0-9._-]` |
| `num_classes` | yes | CNN head size |
| `width` | yes | CNN input length; must equal the prototype length (checked) |
| `signature_library` | yes | `{"<id>": {"name": str, "prototype": [width floats]}}` |
| `class_names` | no | display; the Decider falls back to it |
| `arch` | no | informational (`SpectralCNN`) |
| `channels` | no (32) | SpectralCNN conv width; multiple of 8 (GroupNorm(8)) |
| `pool_bins` | no (1) | positional pooling bins before the linear head |
| `smooth_kernel` | no (9) | moving-average kernel before library cosine similarity |
| `similarity_threshold` | no (0.80) | below this, a spectrum is `unknown` |
| `confidence_gate` | no (0.90) | below this softmax confidence, `low_confidence` |

The outer loop writes all of these. Architecture and gate knobs are CLI flags
on `cloud.outer_loop` (`--channels`, `--pool-bins`, `--similarity-threshold`,
`--confidence-gate`, `--lr`, `--batch`, `--epochs`) and are recorded in the
bundle and in `metrics.json` (`train_config`, `dataset_spec`), so the edge
picks them up with no code change.

### What the edge loader expects

`edge.signature_library.load_model(meta, state_bytes)` builds
`build_spectral_cnn(num_classes, width, channels, pool_bins)` and loads the
state dict with `torch.load(..., weights_only=True)`. Input is
`(batch, width)` float32; output is `(batch, num_classes)` logits where index
i is class id i. A different network needs:

1. a constructor in `build_spectral_cnn` (or a new `arch` branch in
   `load_model`) that both the outer loop's `train_model` and the edge call,
   so training and loading never drift;
2. the same input/output contract, or a matching change in `EdgeGate._score`.

### Integrity (sha256)

`models/latest.json` = `{"model_id", "key", "sha256"}`, where `sha256` is the
hex digest of the whole `bundle.bin`. The receiver sends it in the `MODEL`
frame header; the edge applies a bundle only if the digest and byte count
match (`write_current`) and otherwise keeps the current one. On startup it
re-verifies the applied bundle against `current.json` and refuses to triage on
a mismatch. If you publish bundles yourself, compute the digest over the exact
bytes you upload.

## 4. Your own Decider library text

The Strands Decider gate (`--gate-engine decider`) gets no task training. Its
knowledge is the signature library of the applied bundle, rendered as text:
`DeciderGate` reads each prototype in `meta["signature_library"]`, detects its
peaks (`edge.decider_bench.detect_peaks`), and builds the request with
`build_request(peaks, library)`. So a new bundle is a new library with no
retraining.

To adapt the text to another technique:

- `build_request(..., peak_phrase=..., tolerance=...)`: the state sentence
  (default `"Mass spectrum peaks at normalized m/z positions"`) and the match
  tolerance written into both questions (default 0.03).
- `--decider-max-peaks` (default 4): peaks detected per window and per
  prototype. Raise it if a signature has more than four peaks.
- `--decider-gate` / `--decider-match-gate`: thresholds. Recalibrate on a
  separate seed of your data; the shipped 0.448 was set on calibration seed 11
  of the emulator.

The cloud reasoner takes the same kind of override:
`cloud.reasoner.verdict(..., system_prompt=..., tol=...)` replaces
`VERDICT_SYSTEM_PROMPT` (it must still ask for the same JSON keys) and the
fallback's peak tolerance.

## 5. Remaining limitations

These are known and documented rather than refactored, because changing them
would change shipped behavior or needs real data to validate.

- **One novel class per cycle.** Every window the reasoner calls novel gets
  class id N (= number of known classes). Two different new compounds in one
  cycle are merged into one class. `proposed_label` is recorded but not used
  to split classes.
- **No accumulation across cycles.** Cycle 2 starts from the spec's known
  classes again, not from the class added in cycle 1. Promoting a learned class
  means adding it to `known` in the spec (with its peaks) for the next cycle.
- **Seed data comes from the emulator.** `_seed_runs` regenerates known-class
  windows from peak positions. Real data needs a replacement that writes your
  labeled windows (section 2).
- **The fallback reasoner and Decider work on peak positions.** Both assume
  spectra are a few distinct peaks. Broad bands, baselines or overlapping
  envelopes need another state summary (`cloud.reasoner.peak_summary`,
  `detect_peaks`) and a reasoner prompt to match. `peak_summary` smoothing
  (k=5), its half-height floor and 1% merge distance are fixed.
- **Reasoner prompts and actions are mass-spectrometry specific.**
  `VERDICT_SYSTEM_PROMPT`, `SYSTEM_PROMPT` and `ALLOWED_ACTIONS` name MS
  actions (`TRIGGER_MS3_FRAGMENTATION`, ...). The prompt is overridable; the
  action set is a module constant.
- **int8 reduction.** `edge/reduce.py` quantizes each window to int8 with one
  scale. Spectra with a large dynamic range (small peaks next to very large
  ones) lose the small peaks; change the codec in `reduce_window` and
  `inflate_chunk` together.
- **UDP datagram size.** One spectrum per datagram: `8 + 4 * width` bytes.
  `configs/daqiri_spark_udp.yaml` sizes `max_payload_size`/`buf_size` for
  width 512 (2056 bytes); a larger width needs those raised, and widths above
  a jumbo frame need a multi-datagram layout.
- **SpectralCNN constraints.** `channels` must be a multiple of 8, and the
  architecture is fixed to three conv blocks; other networks need the loader
  change in section 3.
- **Hard-coded in standalone tools.** `edge/decider.py` (stand-alone Decider
  demo), `edge/decider_bench.py run()`, `bench/*` and `pipeline/run_atomvision.py`
  still use the default emulator shape; they are benchmarks, not part of the
  closed loop.
- **Instrument Registry run spec intent.** `demo/registry_match.py` writes fixed intent
  labels (`technique: FTICR-MRMS`, `mode: FIA`) and a `registry-fticr-metab-`
  run id prefix regardless of the request. The edge does not read the run
  spec; its `data` block records what the run was planned for.
- **Window labels.** Curation labels whole runs (one class per window). Mixed
  windows need per-spectrum labels in the manifest and a change in
  `curate_run`.
