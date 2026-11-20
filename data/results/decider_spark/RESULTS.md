# Real Strands Decider 2B on the DGX Spark, 2026-11-04

Model: `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`, strands-decider 0.1.0,
on the GB10 (CUDA) inside the `daqiri:torch` container. The container's torch
2.10 (NVIDIA build) is reused through a venv with `--system-site-packages`; the
only override is torchao 0.16 in that venv, which peft requires.
`flash-linear-attention` and `causal_conv1d` are not installed, so two Qwen3.5
layers run their reference PyTorch kernels.

Task: the edge triage gate. Each 32-spectrum window's detected peaks are sent
as text with the known signature library. Questions: a choice over the four
known signatures plus "none", and a noul "do the peaks match a known signature
within 0.03". Decide locally only if choice != none, choice confidence >= gate,
and P(match) >= 0.5. Spectra are synthetic.

| Run | Seed | Gate | Triage correct | Known decided locally, correct | Novel escalated | Escalation | p50 / p95 latency |
|---|---|---|---|---|---|---|---|
| Default gate | 7 | 0.90 | 10 of 40 | 0 of 30 | 10 of 10 | 100% | 111.8 / 113.6 ms |
| Calibration | 11 | 0.90 (used to set gate) | n/a | top choice right 30 of 30 | n/a | n/a | n/a |
| Held-out | 7 | 0.448 | 40 of 40 | 30 of 30 | 10 of 10 | 25% | 112.7 / 114.5 ms |

Model load: 25 to 31 s (cached weights).

## What this shows

- At the Decider's text-task rule of thumb (0.9), it escalates everything. It
  ranks the right signature first every time, but with confidence 0.48 to 0.88:
  numeric peak matching is outside its training, so its calibration does not
  transfer as is.
- A gate set on a separate calibration seed (midpoint between the lowest known
  and highest novel confidence, 0.483 and 0.412) triages the held-out run
  perfectly. The margin is thin, so more calibration data is the next step.
- Latency is of the same order as the Decider project's published 115 ms median
  per question on an RTX 3090 under WSL2 (v19 checkpoint, same architecture and
  size; [strands-decider README](https://github.com/strands-labs/strands-decider),
  Performance table). That figure is per JevBench question on a different GPU,
  so it is a rough reference, not a like-for-like comparison. Our figure is per
  32-spectrum window on a DGX Spark without the optimized kernels.

## Comparison with the CNN gate used in the closed loop

| Gate | Per-window latency (p50) | Needs training on this task | Adding a compound |
|---|---|---|---|
| Signature library + CNN | 0.335 ms | yes | retrain in the cloud, push the model |
| Strands Decider 2B | 112.7 ms | no (one calibration run) | edit the library text in the request |

Files: decider_bench.json (seed 7, gate 0.9), decider_calib_seed11.json,
decider_heldout_seed7_gate0448.json.
