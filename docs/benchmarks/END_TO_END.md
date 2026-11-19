# End-to-end benchmarks, per pipeline stage: CNN gate compared with Strands Decider 2B

This page puts every stage of the closed loop side by side for the two edge
gates: the spectral CNN (signature library plus a small CNN) and the Strands
Decider 2B (`StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`). It covers the
edge (DGX Spark, GB10) and the cloud (EC2 g5.xlarge with an A10G, Amazon S3,
Claude Sonnet 4.5 on Amazon Bedrock).

Every number is read from a committed result file. The table is generated, not
typed:

```bash
PYTHONPATH=. python -m bench.e2e_table
```

A cell marked **derived** is computed from measured values, with the formula
in the cell. A cell marked **not measured** has no committed data. Nothing is
estimated. Spectra are synthetic in every run (`instrument/spectra.py`).

## Per-stage table

<!-- BEGIN GENERATED TABLE: bench/e2e_table.py -->
| Stage | Where it runs | CNN gate path | Decider 2B path | Source file |
|---|---|---|---|---|
| DAQIRI transport ceiling, no pipeline | Edge, ConnectX-7 cable loopback | gate-independent: DPDK 8,000 B 98.34 Gb/s (mean of 3); socket UDP 8,000 B 82.27 Gb/s (mean of 3, unpaced, lossy) | same (gate-independent) | S1, S2 |
| DAQIRI UDP RX + Python drain (ingest only) | Edge, cable | gate-independent: loss-free to 1 Gb/s (60,800 spectra/s); rx_decode busy 1.65 s of 15 s | same (gate-independent) | S3 |
| DAQIRI RX drain, 1,280 datagrams (first to last packet) | Edge, loopback 127.0.0.1 | live r1 1280 pkts, 0 missing windows, 0.16 s; live r2 1280 pkts, 0 missing windows, 0.16 s; demo r1 1280 pkts, 0 missing windows, 0.112 s; demo r2 1280 pkts, 0 missing windows, 0.168 s | live d1 1280 pkts, 0 missing windows, 4.402 s; live d2 1280 pkts, 0 missing windows, 4.765 s; demo d1 1280 pkts, 0 missing windows, 4.374 s; demo d2 1280 pkts, 0 missing windows, 4.767 s (gate-bound: DAQIRI buffers while the gate works) | S4, S5, S6, S7; S8, S9, S10, S11 |
| Window receive + decode + assembly | Edge, cable | baseline 0.095 ms/window at 1 Gb/s (derived: rx_decode busy 2.711 s / 28,499 windows_complete); optimized 0.088 ms/window at 1.5 Gb/s (derived: rx_decode busy 3.775 s / 42,749 windows_complete) | 0.182 ms/window at 0.005 Gb/s (derived: rx_decode busy 0.026 s / 143 windows_complete) | S12, S13, S3 |
| Gate latency per 32-spectrum window, p50 / p95 (live loop) | Edge, GB10 CUDA | live r1 0.335 / 0.404 ms; live r2 0.334 / 0.378 ms; demo r1 0.333 / 0.439 ms; demo r2 0.353 / 0.385 ms | live d1 112.516 / 113.588 ms; live d2 123.023 / 125.261 ms; demo d1 111.71 / 113.58 ms; demo d2 122.548 / 125.819 ms | S4, S5, S6, S7; S8, S9, S10, S11 |
| Gate latency per window, p50 / p95 (cable, top loss-free rate) | Edge, GB10 CUDA | baseline fp32 0.315 / 0.325 ms at 1 Gb/s; optimized bf16 batched 0.167 / 0.183 ms at 1.5 Gb/s (batch time / windows, mean batch 6.77) | 112.484 / 114.701 ms at 0.005 Gb/s; standalone bench 112.7 / 114.5 ms | S12, S13, S3, S14 |
| Decider / CNN gate latency ratio (live loop) | Edge | baseline (1x) | 351x (derived: median p50 117.532 / 0.3345 ms over 4 runs each) | S4, S5, S6, S7; S8, S9, S10, S11 |
| Gate load + first-call warmup | Edge, GB10 CUDA | warmup 266.085, 267.162, 283.449, 275.385 ms (fp32); compiled bf16 warmup 12003.3, 4805.36 ms; load time not measured | model load 30.2, 31.3, 31, 30.3 s live, 25.2 to 30.8 s bench; warmup 769.344, 774.257, 773.65, 777.373 ms | S4, S5, S6, S7; S8, S9, S10, S11; S15; S16 |
| Reduce escalated windows | Edge, cable | baseline 0.251 ms/window at 1 Gb/s (derived: reduce busy 1.789 s / 7,126 escalated); optimized 0.264 ms/window at 1.5 Gb/s (derived: reduce busy 2.826 s / 10,687 escalated) | 0.378 ms/window at 0.005 Gb/s (derived: reduce busy 0.014 s / 37 escalated) | S12, S13, S3 |
| Edge decided throughput (receive + gate + reduce) | Edge, cable | baseline loss-free to 1 Gb/s, 1,899.9 windows/s (derived: 28,499 windows / 15 s); optimized loss-free to 1.5 Gb/s, 2,849.7 windows/s (derived: 42,749 windows / 15.001 s) | Decider loss-free to 0.005 Gb/s, 8.9 windows/s (derived: 143 windows / 16.121 s); CNN optimized / Decider = 321x (derived) | S12, S13, S3 |
| Gate share of edge thread time | Edge, cable | baseline 9.6 s of 15 s (64%, derived; >100% means the gate ran past the RX span) at 1 Gb/s; optimized 7.782 s of 15.001 s (52%, derived; >100% means the gate ran past the RX span) at 1.5 Gb/s | 16.188 s of 16.121 s (100%, derived; >100% means the gate ran past the RX span) at 0.005 Gb/s | S12, S13, S3 |
| Edge window loop wall time (RX wait + gate + reduce + escalation send) | Edge, loopback | live r1 0.196 s / 40 windows; live r2 0.195 s / 40 windows; demo r1 0.151 s / 40 windows; demo r2 0.205 s / 40 windows | live d1 4.532 s / 40 windows; live d2 4.931 s / 40 windows; demo d1 4.512 s / 40 windows; demo d2 4.922 s / 40 windows | S4, S5, S6, S7; S8, S9, S10, S11 |
| Escalation frames to receiver (bytes, seconds) | Edge -> SSM tunnel -> EC2 | not measured (escalations per run: 10, 0, 10, 0) | not measured (escalations per run: 10, 0, 10, 0) | S4, S5, S6, S7; S8, S9, S10, S11 |
| Receiver write to S3 | Cloud, EC2 receiver | not measured | not measured | - |
| Claude verdict per escalated window (Bedrock) | Cloud, EC2 via VPC endpoint | latency not measured; 10 of 10 correct, fallbacks 0 | latency not measured; 10 of 10 correct, fallbacks 0 | S17, S18 |
| Curation (verdicts -> labelled dataset) | Cloud, EC2 | not measured | not measured | - |
| Retrain CNN (both paths; Decider path uses it for library prototypes) | Cloud, EC2 A10G | 3.09 s live cycle; 1.694 s demo cycle (15 epochs, cuda) | 1.68 s live cycle; 1.734 s demo cycle (15 epochs, cuda) | S19; S17, S18 |
| Publish model bundle to S3 | Cloud, EC2 | not measured | not measured | - |
| Model pull-back + sha256 verify + apply | Edge <- EC2 | time not measured; pull at run start / request after run: applied/no_update, applied/no_update, applied/no_update, applied/no_update | time not measured; pull at run start / request after run: applied/no_update, applied/no_update, applied/no_update, applied/no_update | S4, S5, S6, S7; S8, S9, S10, S11 |
| Whole loop wall clock (first escalation -> new model applied) | Edge + cloud | not measured | not measured | - |

Sources:

- S1: `data/results/spark/wire_loopback/20261104T165242Z-dpdk-smoke/runs.csv`
- S2: `data/results/spark/wire_loopback/20261104T170343Z-socket-udp-smoke/runs.csv`
- S3: `data/results/spark/pipeline_wire/20261104T173545Z/results.jsonl`
- S4: `data/results/closed_loop_live/r1-1793792250_summary.json`
- S5: `data/results/closed_loop_live/r2-1793792345_summary.json`
- S6: `data/results/demo_1793797453/run1_summary.json`
- S7: `data/results/demo_1793797453/run2_summary.json`
- S8: `data/results/closed_loop_live/d1-1793793649_summary.json`
- S9: `data/results/closed_loop_live/d2-1793793811_summary.json`
- S10: `data/results/demo_1793797577/run1_summary.json`
- S11: `data/results/demo_1793797577/run2_summary.json`
- S12: `data/results/spark/pipeline_wire/20261104T182229Z/results.jsonl`
- S13: `data/results/spark/pipeline_wire/20261104T183111Z/results.jsonl`
- S14: `data/results/decider_spark/decider_heldout_seed7_gate0448.json`
- S15: `data/results/spark/pipeline_wire/fast_gate_check.json`
- S16: `data/results/decider_spark/decider_*.json`
- S17: `data/results/demo_1793797453/cycle_summary.json`
- S18: `data/results/demo_1793797577/cycle_summary.json`
- S19: `data/results/closed_loop_live/RESULTS.md`
<!-- END GENERATED TABLE -->

Run labels: `live r1/r2` and `live d1/d2` are the two live closed loops of
4 November 2026 (`data/results/closed_loop_live/`); `demo r1/r2` and
`demo d1/d2` are the recorded demo runs (`data/results/demo_1793797453/` for
the CNN, `data/results/demo_1793797577/` for the Decider). Run 1 of each pair
uses the v0 bundle (four known compounds), run 2 the v1 bundle (adds the novel
compound).

## How to read it

**Where each number comes from.** Three different setups feed the table, and
they are not interchangeable:

| Setup | Stages | Network path |
|---|---|---|
| DAQIRI wire loopback (NVIDIA harness) | Transport ceiling | ConnectX-7 port 0 to port 1 over a QSFP cable on one Spark. No pipeline |
| `bench/pipeline_wire.py` sweep | Ingest, receive + decode, gate, reduce, edge throughput | Same cable, real DAQIRI UDP RX, one queue. Nothing goes to the cloud |
| Live closed loop and demo runs | Live RX drain, live gate latency, warmup, model load, edge loop wall time, retrain, verdict quality | DAQIRI UDP RX on 127.0.0.1, then escalations over the real WAN path (SSH reverse tunnel and AWS Systems Manager port forwarding) to the EC2 receiver |
| `edge/decider_bench.py` | Standalone Decider latency and load | No network |

**The gate dominates the edge.** With the CNN baseline at 1 Gb/s, the gate is
64% of the single edge thread's time (9.6 of 15 s); receive and decode and the
reduce step share the rest. With the optimized CNN (compiled bf16, batched),
the gate drops to 52% and the work spreads across all three stages. With the
Decider, the gate is the whole budget: it is busy 100% of the time at
0.005 Gb/s offered.

**CNN compared with Decider.** Per window, the Decider takes about 351 times
longer than the CNN in the live loop (median p50 117.5 ms against 0.33 ms,
derived). In decided throughput on the cable, the optimized CNN handles about
321 times more windows per second (2,850 against 8.9, derived); the CNN
baseline handles about 214 times more (1,900 / 8.9, derived). The Decider's
latency rises from about 112 ms with the four-entry library (run 1) to about
123 ms with five entries (run 2), consistent with a longer prompt per request.
In the live loop the slower gate does not lose data: DAQIRI buffers the
stream, and RX drains over about 4.4 to 4.8 s instead of 0.11 to 0.17 s.

**Load and warmup.** The Decider costs 25 to 31 s to load (cached weights) and
about 0.77 s of first-call warmup. The CNN's first-call warmup is about
0.27 s in fp32; the compiled bf16 variant pays 4.8 to 12 s of compile warmup
once. CNN load time itself is not recorded.

**The cloud side is mostly unmeasured.** The only timed cloud stage is the
retrain on the A10G: 1.7 to 3.1 s for 15 epochs. The verdict stage is measured
for quality (10 of 10 correct, no fallbacks, in every cycle) but not for
latency. So this table cannot yet say which stage dominates the whole loop.
The gaps are listed below with the instrumentation each needs.

**Both paths share the cloud stages.** In both paths, escalations go to Claude
and the outer loop retrains the CNN. The CNN path applies the new weights; the
Decider path takes the bundle's signature prototypes as library text and its
own weights never change. Retrain times in the two columns are separate
cycles of the same job, not a comparison between gates.

## Caveats

- **Synthetic data.** Spectra come from an emulator with a clean, well
  separated novel signature. Accuracy is perfect because the task is easy.
  Timings depend on window shape (32 spectra, 2,056-byte datagrams), not on
  how hard the chemistry is.
- **Loopback in the live loop.** The live loop's DAQIRI receive runs on the
  socket (UDP) engine over 127.0.0.1, not ConnectX-7 at line rate. Only the
  `pipeline_wire` sweep and the transport rows cross the cable.
- **No CPU isolation.** No `isolcpus` on the Spark; NVIDIA's published profile
  isolates CPUs 16 to 19. Small-packet and unpaced UDP loss in the transport
  rows is partly due to this.
- **Decider latency is likely pessimistic.** `flash-linear-attention` and
  `causal_conv1d` are not installed, so two Qwen3.5 layer types run their
  reference PyTorch kernels. It is of the same order as the Decider project's
  published 115 ms median per question on an RTX 3090 (v19 checkpoint, same
  architecture and size; [strands-decider README](https://github.com/strands-labs/strands-decider),
  Performance table), though that figure is per JevBench question on a different
  GPU. An optimized build has not been measured in this document.
- **Decider gate threshold.** The 0.448 confidence gate was set on one
  40-window calibration seed with a thin margin (0.483 against 0.412).
  Latency does not depend on it; escalation rate does.
- **Small samples.** Live runs are 40 windows each; the cable sweep is 15 s
  per point; the transport rows are three 30-second repeats. The Decider's
  cable result rests on one sweep.
- **Loss-free** means loss fraction under 0.1% and no partial windows evicted,
  the same rule as the README.
- **Wall time includes waiting.** The edge window loop wall time covers RX
  waiting, gate, reduce and the escalation `sendall` (which returns when the
  kernel accepts the bytes, not when the receiver has them). It excludes the
  post-run model request.
- **Retrain times for the live cycles** (3.09 s and 1.68 s) are read from
  `data/results/closed_loop_live/RESULTS.md`; their cycle `summary.json` files
  are in S3 and not committed. The demo cycles' times come from committed
  `cycle_summary.json` files.

## Not yet measured, and how to measure it

| Gap | Instrumentation needed |
|---|---|
| Escalation transfer, edge to receiver (bytes, seconds) | In `edge/edge_loop.py` `CloudLink.send_escalation`, record frame bytes and a UTC timestamp per frame. In `receiver/receiver.py`, record bytes and receive timestamp per frame. Add per-window p50 / p95 transfer time and total bytes to both summaries. One-way time needs synced clocks (chrony on both hosts) or an echo frame to measure round trip |
| Reduction ratio in the live loop | Record raw window bytes against `len(reduce_window(packets))` per escalation in the edge summary |
| Receiver write to S3 | Time each `put_object` in `receiver/receiver.py` (seconds and bytes) and write p50 / p95 to a receiver summary |
| Claude verdict latency per window | Time each `invoke_model` call in `cloud/reasoner.py`; store `latency_ms`, input and output tokens per verdict in `verdicts.json`, and p50 / p95 in the cycle summary |
| Curation | Time the dataset build in `pipeline/curate.py` (around `np.savez_compressed`) from the outer loop; record rows and seconds in the cycle summary |
| Publish model bundle | Time the bundle and pointer uploads in `cloud/outer_loop.py`; record bytes and seconds |
| Model pull-back, verify, apply | Time `pull_model` and `CloudLink.request_model` plus `apply_model_reply` in `edge/edge_loop.py`, split into transfer, sha256 verify and apply; record bundle bytes |
| CNN gate load time | `load_applied_gate` records `load_s` only for the Decider; time the CNN path the same way |
| Live-loop stage split | `edge/edge_loop.py` times only the gate. Add the `busy_s` split (receive + decode, gate, reduce, send) that `bench/pipeline_wire.py` already records |
| Whole loop wall clock | UTC timestamps at first escalation sent, receiver frame received, cycle start and end, model published, and new model applied on the edge, collected into one cycle timeline |
| Decider with optimized kernels | Install `flash-linear-attention` and `causal_conv1d` in the Decider venv and rerun `edge/decider_bench.py` and the `gate-decider` cable cell |
| CNN gate microbench in committed results | The README's CNN forward-pass numbers come from `bench/gate_microbench.py` and `bench/gate_split_bench.py`, whose outputs are not committed. Commit their JSON so this table can cite them |
| Live outer-loop cycle summaries | Commit the live cycles' `summary.json` and `verdicts.json` (scrubbed) so retrain times stop depending on `RESULTS.md` text |
