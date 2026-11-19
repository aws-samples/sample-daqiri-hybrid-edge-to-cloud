# Closed-loop live run, 2026-11-04

Spectra are synthetic (instrument/spectra.py). Everything else ran live.

## Path

DGX Spark (GB10): emulator -> real NVIDIA DAQIRI 2026.7.0 UDP RX (127.0.0.1)
-> edge gate on CUDA -> escalations -> Spark loopback :9000 -> SSH reverse
tunnel -> Mac -> AWS Systems Manager port-forwarding session (TLS, IAM) ->
EC2 g5.xlarge receiver (us-west-2) -> S3. Outer loop on the EC2 A10G with
Claude Sonnet 4.5 on Amazon Bedrock through a VPC endpoint.

The WAN hop runs through the operator Mac because the account has VPC Block
Public Access set to block-ingress. No internet ingress port is open.

## Results

| Measure | Run 1 (model v0, 4 classes) | Run 2 (model v1, 5 classes) |
|---|---|---|
| Edge model | clf-1793791794-e77d076c | clf-1793792331-de4882a2 |
| DAQIRI datagrams received / sent | 1280 / 1280 | 1280 / 1280 |
| Bad / duplicate / missing windows | 0 / 0 / 0 | 0 / 0 / 0 |
| Windows decided at edge / escalated | 30 / 10 | 40 / 0 |
| Escalation rate | 25% | 0% |
| Known classes 0-3, edge accuracy | 30 of 30 | 30 of 30 |
| Novel compound (class 4) | 10 of 10 escalated | 10 of 10 decided at edge, correct |
| Gate latency per 32-spectrum window, p50 / p95 | 0.335 / 0.404 ms | 0.334 / 0.378 ms |

Outer loop (cycle c1793792267-66e63c):

| Measure | Value |
|---|---|
| Escalations received | 10 |
| Claude verdicts correct vs ground truth | 10 of 10 (novel recall 1.0, precision 1.0) |
| Reasoner source | bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0 (no fallback) |
| Training labels for new class | from Claude verdicts only |
| Retrain device / time | CUDA (A10G) / 3.09 s, 15 epochs |
| Held-out test accuracy | 1.0 on 510 samples |
| v0 bootstrap | 3,072 curated spectra, A10G |

Example verdict (window 0): peaks found at 0.272, 0.661, 0.718 (true 0.27,
0.66, 0.72); is_novel true; action TRIGGER_MS3_FRAGMENTATION.

## Second live loop: real Strands Decider 2B as the edge gate

Same path, `--gate-engine decider` (StrandsAgents/strands-decider-2B-qwen3.5-v1-2610
on the GB10). The Decider is never trained on this task. Its library is the
applied bundle's signature prototypes, rendered as text. Gate 0.448 and
P(match) 0.5 were set on a calibration seed (data/results/decider_spark).

| Measure | Run d1 (v0 library, 4 entries) | Run d2 (v1 library, 5 entries) |
|---|---|---|
| Edge model bundle | clf-1793793610-e77d076c | clf-1793793767-de4882a2 |
| DAQIRI datagrams received / sent | 1280 / 1280, 0 dropped | 1280 / 1280, 0 dropped |
| Windows decided at edge / escalated | 30 / 10 | 40 / 0 |
| Escalation rate | 25% | 0% |
| Known classes 0-3, edge accuracy | 30 of 30 | 30 of 30 |
| Novel compound (class 4) | 10 of 10 escalated | 10 of 10 decided at edge, correct |
| Decider latency per window, p50 / p95 | 112.5 / 113.6 ms | 123.0 / 125.3 ms |
| Library seen by the Decider | 4 known signatures | adds novel-1 at 0.271, 0.662, 0.717 |

Outer loop between them (cycle c1793793704-627f21): Claude 10 of 10 correct
(bedrock, no fallback), A10G retrain 1.68 s, held-out test accuracy 1.0.

The Decider learned the new compound only through the library text in its
request. Its weights did not change. DAQIRI buffered the stream while the
slower gate worked: RX drained over about 4.5 s instead of 0.16 s with no loss.

## Caveats

- Synthetic data with a clean, well-separated novel signature. Perfect
  scores reflect an easy task, not a hard benchmark.
- The first loop's gate is a signature-library check plus a small CNN. The
  second loop uses the real Strands Decider 2B. Its 0.448 gate is a
  per-task calibration from one 40-window run with a thin margin (0.483 vs
  0.412); its default 0.9 rule escalates every window on this task.
- DAQIRI ran on the socket (UDP) engine over loopback, not ConnectX-7 raw
  Ethernet at line rate.

Source files: r1-1793792250_summary.json, r2-1793792345_summary.json (Spark);
outer_loop/c1793792267-66e63c/summary.json and verdicts.json (S3).
