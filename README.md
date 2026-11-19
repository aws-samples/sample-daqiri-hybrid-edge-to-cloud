# DAQIRI Hybrid Edge-to-Cloud: closed-loop scientific instrument triage with NVIDIA DGX Spark and AWS

A working proof of concept for a closed loop between a scientific instrument and AWS. An NVIDIA DGX Spark at the edge receives the instrument stream with NVIDIA DAQIRI, decides most data windows locally, and sends only the windows it cannot decide to AWS. In AWS, Anthropic Claude on Amazon Bedrock labels those windows, a GPU instance retrains the edge model, and the edge pulls the new model back. On the same stream, the second run decides at the edge what the first run had to escalate.

Every number in this README comes from the result files under [`data/results/`](data/results/). Estimates are labeled as estimates.

## Table of Contents

1. [Overview](#overview)
    - [Explainer videos](#explainer-videos)
    - [Architecture](#architecture)
    - [DAQIRI transport on the DGX Spark compared with NVIDIA's published results](#daqiri-transport-on-the-dgx-spark-compared-with-nvidias-published-results)
    - [Our edge pipeline over the same cable](#our-edge-pipeline-over-the-same-cable)
    - [Cost](#cost)
2. [Prerequisites](#prerequisites)
    - [Operating System](#operating-system)
    - [Third-party tools](#third-party-tools)
    - [AWS account requirements](#aws-account-requirements)
    - [AWS CDK bootstrap](#aws-cdk-bootstrap)
    - [Service limits](#service-limits)
    - [Supported Regions](#supported-regions)
3. [Deployment Steps](#deployment-steps)
4. [Deployment Validation](#deployment-validation)
5. [Running the Guidance](#running-the-guidance)
6. [Next Steps](#next-steps)
7. [Cleanup](#cleanup)
8. [FAQ, known issues, additional considerations, and limitations](#faq-known-issues-additional-considerations-and-limitations)
9. [Revisions](#revisions)
10. [Notices](#notices)
11. [Data and attribution](#data-and-attribution)
12. [License](#license)
13. [Authors](#authors)

## Overview

Large scientific instruments produce more data than a WAN can carry. A 15 T FTICR mass spectrometer in a research facility's mass spec lab can write gigabytes per series, and most of that data is routine. The useful question is which windows need a scientist, or a larger model, to look at them.

This PoC answers that question at the edge and sends only the exceptions to the cloud. It also closes the loop: what the cloud learns from the exceptions goes back to the edge as a new, checksummed model, so the edge handles that case itself next time.

What ran live on 4 November 2026 (from [`data/results/closed_loop_live/RESULTS.md`](data/results/closed_loop_live/RESULTS.md)):

| Measure | Run 1 (before) | Run 2 (after) |
|---|---|---|
| DAQIRI datagrams received / sent | 1,280 / 1,280, 0 dropped | 1,280 / 1,280, 0 dropped |
| Windows decided at edge / escalated | 30 / 10 | 40 / 0 |
| Escalation rate | 25% | 0% |
| Known compounds, edge accuracy | 30 of 30 | 30 of 30 |
| Novel compound | 10 of 10 escalated | 10 of 10 decided at edge, correct |
| CNN gate latency per 32-spectrum window, p50 / p95 | 0.335 / 0.404 ms | 0.334 / 0.378 ms |

Between the two runs, Claude Sonnet 4.5 on Amazon Bedrock labeled the 10 escalations, 10 of 10 correct against ground truth, and the A10G retrained the classifier in 3.09 s. A second live loop with the Strands Decider 2B model as the edge gate gave the same 25% to 0% result (p50 112.5 ms per window in run 1).

**Re-run on 16 November 2026, with the current code and Claude Sonnet 5.5** ([`data/results/demo_1794883983/`](data/results/demo_1794883983/), CNN gate, one stack in us-west-2c on a g5.xlarge). The edge ran the near-miss check described under [Limitations](#limitations-and-caveats): every one of the 80 window decisions in the two runs carries the window-mean evidence, and none was escalated as a near miss.

| Measure | Run 1 (before) | Run 2 (after) |
|---|---|---|
| DAQIRI datagrams received / sent | 1,280 / 1,280, 0 dropped | 1,280 / 1,280, 0 dropped |
| Windows decided at edge / escalated | 30 / 10 | 40 / 0 |
| Known compounds, edge accuracy | 30 of 30 | 30 of 30 |
| Novel compound | 10 of 10 escalated | 10 of 10 decided at edge, correct |
| CNN gate latency per 32-spectrum window, p50 / p95 | 0.338 / 0.469 ms | 0.337 / 0.626 ms |

Claude Sonnet 5.5 labeled the 10 escalations 10 of 10 correct with no fallback verdicts. The 10 sequential verdicts took 18.8 s in total (p50 1.86 s, max 2.39 s) and used 9,233 input and 1,914 output tokens, about $0.04 at the list price in the cost table. The A10G retrained the classifier in 2.39 s over 15 epochs. The per-window decisions are in `r1_decisions.jsonl` and `r2_decisions.jsonl`. This run does not time the model pull, and it does not exercise `near_miss` escalations against Claude (the offline fallback results are under Limitations).

The spectra are synthetic, with a cleanly separated novel compound. The perfect scores show that the loop works. They do not measure model quality on hard data. See [Limitations](#limitations-and-caveats).

### Explainer videos

Two narrated explainers walk through the live runs. GitHub plays MP4 files that are stored in a repository from the file view: click a poster to open the file, then use the player on that page (or download it).

**The closed loop** (3 min 0 s). A scientist's request goes in, Instrument Registry picks the instrument, DAQIRI and the edge gate triage the stream, Claude and the A10G teach the edge a new compound, and run 2 decides it locally.

[![The closed loop explainer](assets/images/video-closed-loop.png)](assets/videos/daqiri-closed-loop-explainer.mp4)

Scenes: title; 1 Instrument Registry; 2 edge ingest (NVIDIA DAQIRI on the DGX Spark); 3 edge triage on the GB10; 4 WAN crossing; 5 outer loop (Amazon EC2 and Amazon Bedrock); 6 run 2, the model back at the edge; 7 training proof; 8 the loop closes; end card.

**Decide at the edge, reason in the cloud** (2 min 1 s). How the Strands Decider 2B model works as the edge gate, why its default 0.9 confidence rule escalates everything on this task, how a calibrated gate of 0.448 fixes that, and how the Decider learns a new compound from library text with no weight change.

[![Decide at the edge, reason in the cloud explainer](assets/images/video-decider.png)](assets/videos/daqiri-decider-explainer.mp4)

Scenes: title; 1 Strands Decider 2B on the GB10; 2 the default 0.9 gate; 3 per-task calibration; 4 live closed loop with the Decider; 5 learning from the library; 6 two gates, two learning paths; end card.

### Architecture

![DAQIRI Hybrid Edge-to-Cloud reference architecture](assets/images/architecture.png)

The editable diagram is [`assets/architecture/daqiri-hybrid-reference-architecture.pptx`](assets/architecture/daqiri-hybrid-reference-architecture.pptx).

1. A scientist describes an experiment. Instrument Registry, a knowledge graph of lab instruments in Amazon Neptune Analytics, matches the request to an instrument and its capabilities, flags the real-time triage gap, proposes a DAQIRI-enabled capability (inferred, confidence 0.50, never written to the graph), and emits a run spec for the edge.
2. The instrument streams spectra as UDP packets to NVIDIA DAQIRI on an NVIDIA DGX Spark (GB10) at the edge. DAQIRI receives and reorders packets into complete windows (1,280 of 1,280 datagrams, zero dropped in every live run).
3. On the GB10 GPU, the edge reduces each window and runs a triage gate: a signature library plus small CNN (0.335 ms per window p50) or the Strands Decider 2B model (about 112 ms p50, calibrated gate 0.448). Known compounds are decided locally (30 of 30); unknowns escalate (10 of 40 windows, 25%).
4. Only escalated windows cross the WAN, over AWS Systems Manager Session Manager port forwarding (TLS, IAM-authenticated). No inbound internet port is open on AWS; the VPC has VPC Block Public Access in block-ingress mode. The edge holds no AWS credentials.
5. A receiver on Amazon EC2 (g5.xlarge, NVIDIA A10G, AWS Deep Learning AMI) validates each frame and writes escalations to an Amazon S3 landing bucket through a gateway VPC endpoint.
6. The outer loop calls Anthropic Claude on Amazon Bedrock through an interface VPC endpoint (default Claude Sonnet 5.5; the 4 November runs recorded below used Sonnet 4.5). Claude labels each escalation; scored against ground truth it was 10 of 10 correct. Training labels come only from Claude, never from ground truth, and windows the edge escalated as near misses are held for a person instead of trained on.
7. The outer loop curates the labeled data with lineage, retrains the classifier on the A10G (1.7 to 3.1 seconds in the live runs), and publishes a versioned model bundle and signature library with a sha256 checksum to Amazon S3.
8. The edge pulls the new bundle over its own outbound session, verifies the sha256, and applies it. On the same stream, escalation drops from 25% to 0% and the new compound is decided at the edge, 10 of 10.

AWS services used: Amazon Neptune Analytics (the Instrument Registry graph, a separate deployment), Amazon EC2, AWS Deep Learning AMI, Amazon S3, Amazon Bedrock, AWS Systems Manager (Session Manager), Amazon VPC with interface endpoints (SSM, SSM messages, EC2 messages, Bedrock runtime) and an S3 gateway endpoint, VPC Block Public Access, and AWS IAM. The cloud side is deployed with the AWS CDK app in [`infra/`](infra/). Non-AWS components: NVIDIA DGX Spark (GB10), NVIDIA DAQIRI 2026.7.0, and Strands Decider 2B (`StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`).

### DAQIRI transport on the DGX Spark compared with NVIDIA's published results

NVIDIA publishes DAQIRI receive performance for the DGX Spark in [`docs/benchmarks/performance-dgx-spark.md`](https://github.com/NVIDIA/daqiri/blob/main/docs/benchmarks/performance-dgx-spark.md) of the DAQIRI repository. We reran its single-host wire-loopback set on our Spark with NVIDIA's own harness, `examples/run_cabled_loopback_bench.sh` at commit `c4973cb`, using the same tests, payload sizes, 30-second windows and three repeats.

Setup, ours compared with NVIDIA's:

| | This repository (4 November 2026) | NVIDIA published |
|---|---|---|
| Path | Single DGX Spark, ConnectX-7 port 0 to port 1 over a QSFP loopback cable (over the wire, not on-chip) | Same |
| Link | **200 Gb/s** (the cable negotiates 200G and will not train at a forced 100G) | 100 GbE |
| CPU isolation | None (no `isolcpus`) | CPUs 16 to 19 isolated |
| NIC firmware / kernel | 28.50.1002 / Linux 7.0.0-1019-nvidia | 28.45.4028 / Linux 6.17.0-1014-nvidia |
| MTU / pause | 9000 / off | 9000 / off |
| Harness change | Expected link speed set to 200,000 Mb/s in a local worktree (the value NVIDIA's IGX Thor profile uses). Nothing else changed. | None |

Results (mean of three 30-second runs, standard deviation in parentheses; raw rows in [`data/results/spark/wire_loopback/`](data/results/spark/wire_loopback/)):

| Transport | Message size | Ours, Gb/s | Loss | NVIDIA single host, Gb/s |
|---|---|---|---|---|
| Raw Ethernet / GPUDirect (DPDK), 1 queue | 8,000 B | **98.34** (0.17) | none | 98.7 |
| Raw Ethernet / GPUDirect (DPDK), 1 queue | 4,096 B | **105.16** (1.01) | none | 98.5 |
| Raw Ethernet / GPUDirect (DPDK), 1 queue | 1,024 B, unpaced | 95.88 (0.13) | 7.5% dropped | 97.1 (loss-free) |
| Raw Ethernet / GPUDirect (DPDK), 1 queue | 1,024 B, paced to 88 Gb/s | 87.31 (one run) | 33 of 301 million | not published |
| Socket / TCP, 4 pairs | 8,000 B | **110.44** (0.04) | 2 to 132 retransmits | 97.7 (1 MiB, 4 workers) |
| Socket / UDP, 4 pairs, unpaced | 8,000 B | 82.27 (3.30) | 12.7% dropped | 64.7 (paced, loss-free) |
| Socket / RoCE RC SEND | 8 MB | **107.71** (0.22) | none | 96.8 (8 MiB) |

How to read it:

- **At 8,000 B, raw DPDK matches NVIDIA's number** (98.3 against 98.7 Gb/s) on one receive queue. Our link is twice as fast and the result is the same, so one core sets that ceiling. The multi-queue sweep below shows it is the transmit core.
- **TCP, RoCE and raw DPDK at 4,096 B beat NVIDIA's single-host rows** because our link runs at 200 Gb/s and theirs at 100. Those rows show the Spark has headroom above a 100 GbE link. They are not a like-for-like win.
- **Small packets and unpaced UDP lose data here.** NVIDIA publishes loss-free results only. With no isolated CPUs and a faster wire, our sender outruns the receiver at 1,024 B and on UDP. Pacing 1,024 B to 88 Gb/s brings loss down to about one packet in 10 million, but not to zero. CPU isolation is the first thing to try.
- **None of this is our pipeline.** These runs measure DAQIRI's transport ceiling on this hardware. The next section runs our edge pipeline over the same cable.

#### Multi-queue core scaling

NVIDIA's `examples/run_spark_mq_bench.sh` (same commit `c4973cb`, unmodified, 30 s runs, 3 repeats, the published re-run settings) adds a second transmit core, a second receive core, or both, on the same cable. Mean Gb/s with standard deviation in parentheses; **zero drops in all 60 runs**. CPU isolation was still off. Raw rows: [`data/results/spark/wire_loopback/20261105T214632Z-dpdk-mq/runs.csv`](data/results/spark/wire_loopback/20261105T214632Z-dpdk-mq/runs.csv).

| Payload | 1 TX, 1 RX core | 1 TX, 2 RX | 2 TX, 1 RX | 2 TX, 2 RX |
|---|---|---|---|---|
| 64 B | 21.27 (0.16) | **35.25** (0.12) | 20.78 (0.12) | 31.88 (0.20) |
| 256 B | 50.78 (0.34) | **80.33** (0.04) | 45.18 (0.12) | 64.74 (0.26) |
| 1,024 B | 95.96 (0.54) | 103.82 (0.00) | 90.40 (1.17) | **105.47** (0.35) |
| 4,096 B | 104.55 (0.56) | 103.76 (0.01) | **108.77** (0.05) | 108.72 (0.01) |
| 8,000 B | 97.99 (0.41) | 97.38 (0.02) | **110.13** (0.01) | 110.10 (0.03) |

- **Large payloads are transmit-bound.** At 8,000 B a second TX core lifts the ceiling from 98 to 110 Gb/s, and a second RX core changes nothing. The receiver keeps up with one core. 110 Gb/s is the limit of one PCIe link, not of the cores; the next section shows why and how to reach 200 Gb/s.
- **Small payloads are receive-bound.** A second RX core lifts 64 B from 21 to 35 Gb/s and 256 B from 51 to 80 Gb/s, at roughly the same packet rate per core (about 17 to 20 Mpps).
- **Adding a TX core hurts small packets slightly** (2 TX, 2 RX trails 1 TX, 2 RX at 64 B and 256 B). We have not investigated why; CPU isolation is the first variable to rule out.

#### 200 Gb/s on one Spark: use both PCIe links

The Spark's ConnectX-7 reaches the host over two PCIe Gen5 x4 links, so each physical port appears twice, once per PCIe domain (`0000:01:00.x` and `0002:01:00.x`; see `phys_port_name` in NVIDIA's DGX Spark system-configuration guide). One x4 link carries about 110 Gb/s after overhead, which is the ceiling above: NVIDIA's single-host harness sends from `0000:01:00.0` and receives on `0002:01:00.1`, one link per direction. NVIDIA confirmed that 200 Gb/s needs both links active as two parallel TX/RX paths.

We ran two cabled loopbacks at the same time, one per PCIe domain: link A `0000:01:00.0` (p0) to `0000:01:00.1` (p1), and link B `0002:01:00.0` (p0) to `0002:01:00.1` (p1), each with its own queue cores (16/17 and 18/19). Both configs come from DAQIRI's own generator (`scripts/gen_daqiri_config.py raw-pair`) and pass `daqiri_config_validate`. DAQIRI `main` at `fba62da`, ibverbs engine, `host_pinned` memory, 8,000 B payload, 30 s, MTU 9000, pause frames left on, no CPU isolation.

| Measure | Result |
|---|---|
| Wire rate, `mlnx_perf` (p0 TX and p1 RX agree), 26 stable 1-second samples | **201.7 Gb/s** mean (201.3 to 203.2) |
| Delivered to the application | **199.2 Gb/s** (99.6 per link) |
| PHY packets, p0 TX against p1 RX | 92,748,813 both |
| Discards, out-of-buffer, pause frames, CQE errors, ring drops | 0 |

NVIDIA's published two-host ibverbs result at 8,000 B is 199.1 Gb/s on the wire and 199.0 Gb/s delivered; this is the same rate from one box. **DPDK across both links did not run yet:** two DPDK processes at once fail to create their receive mempools with our 1,024 x 2 MB hugepage pool, and link A alone runs at 88.6 Gb/s (10 s). A larger hugepage pool or a single-process two-link config is the next step. Configs, run script, logs and counters: [`data/results/spark/wire_loopback/20261106T194324Z-dual-link/`](data/results/spark/wire_loopback/20261106T194324Z-dual-link/) (MAC addresses replaced; see `SUMMARY.txt`).

### Our edge pipeline over the same cable

[`bench/pipeline_wire.py`](bench/pipeline_wire.py) runs our edge path inside the two network namespaces NVIDIA's harness creates, so every datagram leaves ConnectX-7 port 0 and returns on port 1 over the cable. A paced sender emits our synthetic spectra (one 2,056-byte UDP datagram per spectrum, 32 per window). The receiver uses real DAQIRI UDP RX, one queue, and then either only drains the datagrams (ingest) or runs the full edge path (assemble each window, run the gate, reduce escalated windows). Nothing goes to the cloud, so this measures the edge only. [`bench/run_pipeline_wire.sh`](bench/run_pipeline_wire.sh) runs the sweep, 15 seconds per point.

![Edge pipeline over the cable compared with DAQIRI transport and instrument need](assets/images/pipeline-wire.png)

| Path | Loss-free (under 0.1%) up to | Highest decided or delivered | What limits it |
|---|---|---|---|
| Ingest only: DAQIRI UDP RX, Python drain | 1 Gb/s (60,800 spectra/s) | 10.7 Gb/s delivered, unpaced, with 16% loss | One Python thread on one queue; 3 to 8% loss from 2 Gb/s up |
| Edge path, CNN gate, baseline (one thread, one window per call, fp32) | 1 Gb/s (1,900 windows/s decided, no windows lost) | 1.0 Gb/s decided | One thread spends 9.6 s of 15 s in the gate, 2.7 s in receive and decode, 1.8 s in reduce. Overload lowers it to 0.76 Gb/s, because time goes to windows that never complete |
| **Edge path, CNN gate, optimized (one thread, batched, compiled bf16)** | **1.5 Gb/s (2,850 windows/s decided, no windows lost)** | **1.58 Gb/s decided (about 3,000 windows/s)** | Gate 7.1 s, receive and decode 4.4 s, reduce 2.9 s of 15 s: the work is now spread across all three |
| Edge path, Strands Decider 2B gate | 0.0047 Gb/s (8.9 windows/s) | 0.0047 Gb/s | The gate itself: 112 ms per window, busy 100% of the time |

Gate quality held at every rate: the v0 model (four known compounds) decided all local windows correctly and escalated the novel compound, 25% of windows. Data: [`data/results/spark/pipeline_wire/`](data/results/spark/pipeline_wire/).

What this means for the architecture:

- **DAQIRI is not the bottleneck.** On this Spark it carries 82 to 110 Gb/s over one PCIe link and 200 Gb/s over both, 50 to 200 times what our edge path can decide.
- **The CNN path covers the planning estimate for an FTICR stream, 0.1 to 1 Gb/s.** The baseline has no headroom at the top of that range; the optimized path is loss-free to 1.5 Gb/s, 50% above it.
- **The Decider alone cannot keep up with a raw stream.** It handles about 9 windows a second, roughly 200 to 300 times fewer than the CNN. It fits as a second stage on windows the CNN is unsure about, or on a reduced stream.
- **The gains are on our side of the pipe, not DAQIRI's.** See the optimization results below.

#### Optimizing the edge path

Profiling the gate on its own ([`bench/gate_microbench.py`](bench/gate_microbench.py), [`bench/gate_split_bench.py`](bench/gate_split_bench.py)) showed where the time goes. Copying a window to the GPU costs about 0.001 ms. The CNN forward pass costs about 0.22 ms per window and is **memory-bandwidth bound**: the first layer widens each spectrum to 32 channels at full width, and every layer runs as a separate kernel. Batching more windows per call barely helped, and neither did cuDNN autotuning or bf16 autocast (which keeps GroupNorm in fp32).

What worked, and what did not:

| Change | Result | Kept? |
|---|---|---|
| `EdgeGate.gate_windows()`: several windows per forward pass and one GPU sync | Decisions identical to one window at a time (tested). Little speedup on its own | Yes, as the batching mechanism |
| `EdgeGate(fast=True)`: `torch.compile` plus the whole CNN in bfloat16, padded to 8 windows per call | CNN time per window 0.216 to 0.079 ms; the gate alone goes from 3,494 to 6,543 windows/s | Yes, opt-in |
| Same fast gate, single thread, scoring the windows that complete across bursts in one call (`--mode gate-batch`) | Loss-free 1.0 to 1.5 Gb/s; peak decided 1.0 to 1.58 Gb/s | **Yes. This is the optimized row above** |
| Separate receive thread feeding the batched gate (`--mode gate-opt`) | **Worse than the baseline.** Peak 0.77 Gb/s decided, with 10% of windows lost even at 0.5 Gb/s. The pure-Python receive loop holds the GIL and starves the gate thread | No. Kept in the code and on the chart as a measured dead end |

The fast gate does not change what the edge does: across 4,096 windows (four seeds, both bundles) it escalated exactly the windows fp32 escalated and reported the same class for every window decided locally ([`data/results/spark/pipeline_wire/fast_gate_check.json`](data/results/spark/pipeline_wire/fast_gate_check.json)). Eight escalated windows had a different class guess, which the edge does not act on. That check uses synthetic data with cleanly separated classes, so validate `fast=True` on real data before relying on it. It stays off by default.

Next steps, in the order we would try them: receive and decode in a separate **process** (avoids the GIL, unlike a thread); a second DAQIRI queue on its own core; move the reduce step, now 20% of the time, onto the GPU; isolate CPUs as NVIDIA's profile does.

#### Per-stage results and the FFT stage

- [`docs/benchmarks/END_TO_END.md`](docs/benchmarks/END_TO_END.md) puts every measured stage side by side for the CNN gate and the Strands Decider 2B, edge and cloud, and lists the stages that are not instrumented yet. It is generated from the committed result files by [`bench/e2e_table.py`](bench/e2e_table.py). Headline: the Decider takes about 351 times longer per window than the CNN gate, and most cloud stages (Claude verdict latency, WAN transfer, publish, pull-back) still need timing.
- [`bench/FFT_STAGE.md`](bench/FFT_STAGE.md) adds `--mode fft` to the cable benchmark: each window is assembled into a 32 x 512 image and run through a batched FFT on the GB10, with per-stage timings. On the DGX Spark over the cable (5 November 2026):

  | Cell | Loss-free (under 0.1%) up to | Highest processed | Note |
  |---|---|---|---|
  | FFT only | **2 Gb/s** (3,800 windows/s, loss 0.02%) | 4.3 Gb/s at 8 Gb/s offered (36% lost) | Receive and decode take 72 to 103 µs per window; the FFT itself 1.8 to 25 µs |
  | FFT, then the batched CNN gate | 1 Gb/s (1,900 windows/s) | 1.6 Gb/s at 2 Gb/s offered (13% lost) | The gate adds 157 to 746 µs per window; local accuracy 1.0 |
  | Compute only, no network (`fft_stage_bench.py`) | n/a | **99,300 windows/s, 52 Gb/s equivalent** at batch 32 | Assembly 7.0 µs, host-to-device 1.5 µs, FFT 0.7 µs, reduce and copy back 0.5 µs per window |

  So the GPU work (assembly, transfer and FFT) fits about half of a 100 Gb/s stream on one host thread, and its budget is about 5.3 µs per window at 100 Gb/s. On the wire, the Python receive path caps the rate near 2 Gb/s loss-free, the same ceiling the ingest-only cell shows. 100 Gb/s with processing needs DAQIRI to hand over whole windows from the GPU, across several queues, rather than packets to Python. Data: [`data/results/spark/pipeline_wire/20261105T213251Z/`](data/results/spark/pipeline_wire/20261105T213251Z/).

### Cost

_You are responsible for the cost of the AWS services used while running this Guidance. As of November 2026, the cost for running this Guidance with the default settings in the US West (Oregon) Region is approximately $224.06 per month for processing (1,000 escalated windows), with the GPU instance running 8 hours a day on 22 working days. Left running around the clock, the same deployment costs approximately $781.38 per month._

_We recommend creating a [Budget](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html) through [AWS Cost Explorer](https://aws.amazon.com/aws-cost-management/aws-cost-explorer/) to help manage costs. Prices are subject to change. For full details, refer to the pricing webpage for each AWS service used in this Guidance._

### Sample cost table

The following table provides a sample cost breakdown for deploying this Guidance with the default parameters in the US West (Oregon) Region for one month. Prices are on-demand list prices read from the AWS Price List API (`aws pricing get-products`) on 4 November 2026.

| AWS service | Dimensions | Cost [USD] |
| ----------- | ------------ | ------------ |
| Amazon EC2 | 1 x g5.xlarge, Linux, on-demand, $1.006 per hour, 176 hours (8 h x 22 days) | $177.06 |
| Amazon EBS | 150 GB gp3 root volume, $0.08 per GB-month (billed all month, also while the instance is stopped) | $12.00 |
| Amazon VPC interface endpoints | 4 endpoints (SSM, SSM messages, EC2 messages, Bedrock runtime) x 1 AZ x 730 hours, $0.01 per endpoint-hour | $29.20 |
| Amazon VPC interface endpoints | Data processed, under 1 GB, $0.01 per GB | $0.01 |
| Amazon VPC S3 gateway endpoint | Gateway endpoint | $0.00 |
| AWS KMS | 1 customer managed key for flow-log encryption, $1.00 per key-month; requests within the free tier | $1.00 |
| Amazon CloudWatch Logs | VPC flow logs, about 1 GB ingested ($0.50 per GB vended logs) and stored 30 days | $0.53 |
| Amazon S3 Standard | 5 GB stored ($0.023 per GB), 10,000 PUT/LIST ($0.005 per 1,000), 50,000 GET ($0.004 per 10,000) | $0.19 |
| Amazon Bedrock, Claude Sonnet 5.5 | 1,000 verdicts x about 600 input and 250 output tokens, US cross-Region inference profile: $2.20 per million input, $11.00 per million output | $4.07 |
| AWS Systems Manager Session Manager | Port forwarding and shell sessions to the EC2 instance | $0.00 |
| **Total (8 h x 22 days)** | | **$224.06** |
| **Total (always on, 730 hours)** | EC2 $734.38 instead of the part-time figure | **$781.38** |

Assumptions:

- The default `ingest_mode=ssm` has no public IPv4 address. `ingest_mode=direct` adds one at $0.005 per hour ($0.88 part-time, $3.65 always on). KMS and CloudWatch Logs figures are list prices from the public pricing pages; flow-log volume depends on traffic.
- One stack in one Availability Zone (`max_azs=1` in [`infra/daqiri_poc/daqiri_poc_stack.py`](infra/daqiri_poc/daqiri_poc_stack.py)). The interface endpoints and EBS volume are billed whether the instance runs or not, until you destroy the stack.
- 1,000 escalated windows a month is about 100 demo loops at 10 escalations each.
- Tokens per verdict are an estimate from [`cloud/reasoner.py`](cloud/reasoner.py): the system prompt is 803 characters and a rendered user prompt with an 8-peak summary and the 4-entry library is about 980 characters. At about 3 to 4 characters per token for indented JSON, that is roughly 500 to 600 input tokens. Output is a compact JSON verdict, capped at `max_tokens` 600; 250 is an estimate. The code calls the `us.` cross-Region inference profile, which is priced at the Regional (Geo) rate. The global profile is about 10% cheaper.
- Session Manager has no extra charge for EC2 instances; the Price List API only lists a per-session charge for on-premises (hybrid) managed nodes. See [AWS Systems Manager pricing](https://aws.amazon.com/systems-manager/pricing/).
- Data transfer out to the operator machine (model bundles, under 1 MB each) is negligible and within the 100 GB monthly free tier.
- The DGX Spark, the WAN link, and the operator machine are not AWS costs and are not included.
- **Instrument Registry is a separate deployment and is out of scope for this total.** For reference, the smallest Amazon Neptune Analytics graph (16 m-NCU) lists at $0.48 per hour in US West (Oregon), about $350.40 per month if left running, or $0.048 per hour while stopped. The demo reads a static snapshot of the graph, so it does not need Neptune Analytics running.

## Prerequisites

### Operating System

The deployment and demo drivers were run on **macOS (Apple silicon)** with Python 3.12 from Homebrew (`/opt/homebrew/bin/python3.12`). Linux works for everything except where noted. Deployment in another OS may require additional steps.

The three machines in the loop have different requirements:

| Machine | Role | Requirements |
|---|---|---|
| Operator machine (macOS or Linux) | Deploys the stack, holds the AWS credentials, runs the SSM port-forwarding session and the demo drivers | Python 3.10 or later (3.12 used), AWS CLI v2, the Session Manager plugin for the AWS CLI, Node.js 22 or 24 (Node.js 20 is end of life), AWS CDK CLI 2.1147.0, OpenSSH |
| NVIDIA DGX Spark (GB10) | Edge: DAQIRI RX, edge gate, model pull | Docker with the NVIDIA container runtime and a `daqiri:torch` image with NVIDIA DAQIRI 2026.7.0 and PyTorch (CUDA) |
| Amazon EC2 g5.xlarge | Receiver and outer loop | AWS Deep Learning AMI (PyTorch, NVIDIA driver, Amazon Linux 2023), picked by the stack from the public SSM parameter. torch, numpy and boto3 are preinstalled; nothing is installed with pip |

Python packages on the operator machine are installed into a local `pylibs/` directory with `pip install --target` (no virtual environment). Every dependency is pinned to an exact version. The full transitive sets are locked in [`requirements.txt`](requirements.txt) and [`infra/requirements.txt`](infra/requirements.txt), and [`pyproject.toml`](pyproject.toml) pins the top-level packages:

- Runtime: `numpy==2.5.4`, `boto3==1.43.124`
- Tests: `pytest==9.2.0`, `moto[s3]==5.2.5`, `PyYAML==6.0.3`, `torch==2.14.1` (optional; tests that need torch are skipped without it)
- Optional AtomVision image pipeline: `pillow==13.0.0`
- Presenter TUI: `textual==8.2.8` (pulls `rich==15.0.0`)
- Simple dashboard: `rich==13.9.4` for `demo/tui.py` (install it into its own `--target` directory, because textual needs the newer rich)
- Infrastructure: `aws-cdk-lib==2.275.0`, `constructs==10.8.1`, `cdk-nag==2.38.2`

torch is not installed from these files on the target hosts. The EC2 receiver uses the torch that the AWS Deep Learning AMI (PyTorch 2.14) ships, and the DGX Spark uses the torch in NVIDIA's DAQIRI container (2.10).

Both lock files were audited with `pip-audit` 2.10.1 (no known vulnerabilities), and CycloneDX SBOMs are in [`docs/security/dependencies/`](docs/security/dependencies/). Re-run the audit before you deploy:

```bash
python3.12 -m pip install pip-audit==2.10.1
python3.12 -m pip_audit -r requirements.txt -r infra/requirements.txt --strict
```

### Third-party tools

- **NVIDIA DAQIRI 2026.7.0**, built from NVIDIA's repository into the `daqiri:torch` container on the DGX Spark. This repository does not ship that build. The edge scripts expect DAQIRI's Python bindings at `/opt/daqiri/lib/python` inside the container.
- **Strands Decider 2B** (optional, only for `--gate decider`): `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610` with `strands-decider` 0.1.0, installed in a venv at `/work/decider-venv` inside the container, created with `--system-site-packages` so it reuses the container's torch 2.10, plus `torchao` 0.16 (required by peft). Optional, about 20% faster: `CAUSAL_CONV1D_FORCE_BUILD=TRUE TORCH_CUDA_ARCH_LIST=12.1 /work/decider-venv/bin/python -m pip install --no-build-isolation flash-linear-attention==0.6.0 causal-conv1d==1.7.0` (the CUDA build takes about 15 minutes on the Spark). Weights are cached under `HF_HOME` (default `/work/hf`).
- **AWS CDK CLI 2.1147.0** (`npm install -g aws-cdk@2.1147.0`, or prefix commands with `npx aws-cdk@2.1147.0`). It reads cloud assembly schema 55, which `aws-cdk-lib` 2.275.0 writes. An older CLI refuses the assembly.
- **Session Manager plugin** for the AWS CLI, for `aws ssm start-session`.
- **ffmpeg** is not needed to run anything; it was only used to make the video posters.

### AWS account requirements

- An AWS account and an IAM principal on the operator machine that can deploy CloudFormation stacks (VPC, EC2, IAM role, S3), run `ssm:StartSession` and `ssm:SendCommand` on the instance, and write to the landing bucket.
- **Amazon Bedrock model access** to Anthropic Claude Sonnet 5.5 in US West (Oregon), invoked through the `us.anthropic.claude-sonnet-5-5` cross-Region inference profile (routes to us-east-1, us-east-2 and us-west-2).
- **VPC Block Public Access** in block-ingress mode is recommended and is how the test account ran. In the default `ingest_mode=ssm` the receiver has no public IP and its security group has no inbound rules; all traffic arrives over Session Manager port forwarding.
- The stack assumes the instance has **no general internet egress**. SSM and Bedrock are reached through interface endpoints, S3 through a gateway endpoint, and code arrives as a bundle in the landing bucket.
- **Instrument Registry** (optional): an existing Amazon Neptune Analytics graph of lab instruments. The demo reads a static, read-only JSON snapshot and never writes to the graph. The repository ships a fully synthetic sample, [`samples/registry/instrument_graph_sample.json`](samples/registry/instrument_graph_sample.json): an invented lab with made-up instruments, capabilities and ids, generated from source alone by [`scripts/make_synthetic_registry_sample.py`](scripts/make_synthetic_registry_sample.py). To use your own graph, export it in the same shape and pass `--snapshot <path>` to `demo.registry_match`. The intake makes no network calls.

### AWS CDK bootstrap

This Guidance uses AWS CDK. If you are using AWS CDK for the first time in the account and Region, bootstrap it once:

```bash
cdk bootstrap aws://<account-id>/us-west-2
```

This creates the `CDKToolkit` stack with a staging bucket and deployment roles.

### Service limits

- **EC2 On-Demand G and VT instances (vCPU quota).** A g5.xlarge needs 4 vCPUs of the "Running On-Demand G and VT instances" quota in US West (Oregon). New accounts often start at 0. Request an increase on the [Service Quotas console](https://console.aws.amazon.com/servicequotas/home/services/ec2/quotas) if `cdk deploy` fails with `VcpuLimitExceeded`.
- **Amazon Bedrock** on-demand tokens-per-minute and requests-per-minute quotas for Claude Sonnet 5.5 are far above what a 10-escalation loop needs (10 sequential calls per cycle).

### Supported Regions

The stack defaults to **US West (Oregon), us-west-2** (`CDK_DEFAULT_REGION`), where it was tested. Any Region with g5 instances, the AWS Deep Learning AMI SSM parameter used by the stack, the Bedrock runtime interface endpoint, and access to Claude Sonnet 4.5 through a US inference profile should work. Regions outside the US need a different inference profile prefix in the instance role and the outer loop's `--model` argument.

## Deployment Steps

These steps deploy the cloud side, start the receiver, open the WAN path, and prepare the edge. Run them on the operator machine unless a step says otherwise.

1. Clone the repository:

    ```bash
    git clone https://github.com/aws-samples/<repository-name>.git daqiri-hybrid-poc
    ```

2. Change to the repository folder:

    ```bash
    cd daqiri-hybrid-poc
    ```

3. Install the Python dependencies into `pylibs/`:

    ```bash
    python3.12 -m pip install --target ./pylibs -r requirements.txt
    ```

4. Run the test suite (no AWS needed). It uses the committed synthetic Instrument Registry sample, so it passes on a fresh clone. One test is skipped unless the AtomVision dataset is downloaded.

    ```bash
    PYTHONPATH="$PWD/pylibs:$PWD" python3.12 -m pytest tests/ -q
    ```

5. Install the CDK library for the infrastructure app:

    ```bash
    cd infra
    python3.12 -m pip install --target ./pylibs -r requirements.txt
    ```

    `infra/cdk.json` runs the app with `python3.12`, the same interpreter these packages are installed for. If your Python 3.12 has another name, change the `app` line to match, or CDK will run a different Python that cannot find them.

    Every synth runs the [cdk-nag](https://github.com/cdklabs/cdk-nag) AwsSolutions rule pack. Accepted findings are suppressed with a written reason in [`infra/daqiri_poc/nag_suppressions.py`](infra/daqiri_poc/nag_suppressions.py); any other finding fails the synth.

6. Set the account, Region, and Python path. Use a named profile; do not export credential values.

    ```bash
    export AWS_PROFILE=<your-profile> AWS_REGION=us-west-2
    export CDK_DEFAULT_ACCOUNT=<account-id> CDK_DEFAULT_REGION=us-west-2
    export PYTHONPATH="$PWD/pylibs"
    ```

7. Bootstrap CDK if this is the first CDK deployment in the account and Region (see [AWS CDK bootstrap](#aws-cdk-bootstrap)).

8. Deploy the stack. The default `ingest_mode=ssm` gives the receiver no public IP and no inbound security group rule, and the receiver binds `127.0.0.1`; the edge reaches it only through a Session Manager port-forwarding session (step 12).

    ```bash
    cdk deploy -c launch_receiver=true -c instance_type=g5.xlarge --require-approval never
    ```

    Context flags read by [`infra/app.py`](infra/app.py):

    | Flag | Default | Meaning |
    |---|---|---|
    | `launch_receiver` | `true` | `false` deploys only the bucket, VPC and endpoints (no EC2) |
    | `ingest_mode` | `ssm` | `ssm`: no inbound rule, no public IP. `direct` (**test only, not for production**): public IP and the ingest port open to one operator CIDR |
    | `allowed_ingest_cidr` | none | Operator CIDR opened to the **ingest port** (not SSH). Required only with `ingest_mode=direct`; must be no broader than `/24` |
    | `receiver_port` | `9000` | Receiver listen port |
    | `instance_type` | `g5.xlarge` | GPU instance type |
    | `stack_name` | `DaqiriPocStack` | CloudFormation stack name. Use another name to deploy a second copy next to an existing one (for example in a different Availability Zone), and set `DAQIRI_STACK_NAME` to the same value for `scripts/demo.sh` |
    | `bedrock_model` | `us.anthropic.claude-sonnet-5-5` | The single inference profile the instance role and the Bedrock endpoint policy allow. To use another model, set this and redeploy, and pass the same ID to `cloud.outer_loop --model` |
    | `availability_zone` | first zone of the Region | Zone for the single-AZ VPC and the GPU instance, for example `us-west-2b`. Use it when the default zone has no g5 capacity |

    > **`ingest_mode=direct` is for short tests only. Do not use it in production.** The ingest protocol has no TLS and no authentication. In direct mode the port is on a public IP, so anything at the allowed CIDR can write frames into the landing bucket and request the current model bundle. `cdk synth` prints a warning when direct mode is selected. Use the default `ssm` mode, where the only path in is an IAM-authenticated, TLS-encrypted Session Manager session. A production version would add mutual TLS or signed frames to the ingest protocol.

9. Capture the stack outputs:

    ```bash
    aws cloudformation describe-stacks --stack-name DaqiriPocStack --region us-west-2 \
      --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table
    export BUCKET=$(aws cloudformation describe-stacks --stack-name DaqiriPocStack --region us-west-2 \
      --query "Stacks[0].Outputs[?OutputKey=='LandingBucketName'].OutputValue" --output text)
    export INSTANCE=$(aws cloudformation describe-stacks --stack-name DaqiriPocStack --region us-west-2 \
      --query "Stacks[0].Outputs[?OutputKey=='ReceiverInstanceId'].OutputValue" --output text)
    cd ..
    ```

10. Build the code bundle, record its sha256, and upload it to the landing bucket. [`scripts/ec2_bootstrap.sh`](scripts/ec2_bootstrap.sh) expects it at `code/closed_loop_bundle.tgz`.

    ```bash
    mkdir -p dist
    # COPYFILE_DISABLE=1 keeps macOS tar from adding extended attributes, which
    # GNU tar on the instance would otherwise warn about (harmless) for every file.
    COPYFILE_DISABLE=1 tar --exclude __pycache__ -czf dist/closed_loop_bundle.tgz \
        receiver cloud edge instrument pipeline workflow feedback scripts/ec2_bootstrap.sh
    export BUNDLE_SHA=$(shasum -a 256 dist/closed_loop_bundle.tgz | awk '{print $1}')
    aws s3 cp dist/closed_loop_bundle.tgz "s3://$BUCKET/code/closed_loop_bundle.tgz" --region us-west-2
    ```

11. Start the receiver on the instance over SSM. The bootstrap script verifies the bundle's sha256, refuses archives with unsafe paths, extracts to `/opt/daqiri-poc`, and starts the receiver with the boto3 S3 sink. An optional fifth argument sets the bind address: `127.0.0.1` (default, for `ingest_mode=ssm`) or `0.0.0.0` (only for `ingest_mode=direct`).

    ```bash
    aws ssm send-command --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
      --region us-west-2 --comment "daqiri receiver bootstrap" \
      --parameters "commands=[\"cd /tmp && aws s3 cp s3://$BUCKET/code/closed_loop_bundle.tgz b.tgz --region us-west-2 && tar -xzf b.tgz scripts/ec2_bootstrap.sh && bash scripts/ec2_bootstrap.sh $BUCKET $BUNDLE_SHA us-west-2 9000\"]" \
      --query Command.CommandId --output text
    ```

12. Open the WAN path. In its own terminal, start a Session Manager port-forwarding session from the operator machine's port 19000 to the receiver's port 9000, and leave it running:

    ```bash
    aws ssm start-session --target "$INSTANCE" \
      --document-name AWS-StartPortForwardingSession \
      --parameters '{"portNumber":["9000"],"localPortNumber":["19000"]}' --region us-west-2
    ```

13. Prepare the edge. Copy the repository to `~/daqiri-work/poc` on the DGX Spark (mounted at `/work` in the container), then, in another terminal, open a reverse tunnel so the Spark's `127.0.0.1:9000` reaches the operator's port 19000:

    ```bash
    rsync -a --exclude pylibs --exclude dist ./ <user>@<spark-host>:~/daqiri-work/poc/
    ssh -o StrictHostKeyChecking=yes -o PasswordAuthentication=no \
        -N -R 9000:127.0.0.1:19000 <user>@<spark-host>
    ```

    The edge never holds AWS credentials. Its only path to AWS is this tunnel into the Session Manager session.

14. Point the demo driver and the presenter at your deployment. Copy [`.env.example`](.env.example) to `.env.local` (git-ignored) and set `DAQIRI_INSTANCE_ID`, `DAQIRI_REGION`, `DAQIRI_AWS_PROFILE` and `DAQIRI_SPARK_HOST`. `scripts/demo.sh` and `scripts/present.sh` load it automatically. `scripts/demo.sh` also accepts `--instance`, `--profile`, `--spark` and `--bucket` flags, which override the file.

## Deployment Validation

- Open the AWS CloudFormation console and verify that the stack `DaqiriPocStack` is in `CREATE_COMPLETE` or `UPDATE_COMPLETE`, or run:

    ```bash
    aws cloudformation describe-stacks --stack-name DaqiriPocStack --region us-west-2 \
      --query "Stacks[0].StackStatus" --output text
    ```

- Verify the five VPC endpoints (four interface, one S3 gateway) are `available`:

    ```bash
    aws ec2 describe-vpc-endpoints --region us-west-2 \
      --filters Name=tag:project,Values=daqiri-hybrid-poc \
      --query "VpcEndpoints[].[ServiceName,VpcEndpointType,State]" --output table
    ```

- Verify the instance is registered with Systems Manager (`PingStatus` is `Online`):

    ```bash
    aws ssm describe-instance-information --region us-west-2 \
      --filters Key=InstanceIds,Values="$INSTANCE" \
      --query "InstanceInformationList[].[InstanceId,PingStatus]" --output text
    ```

- Read the bootstrap result. A successful run ends with `sha256 verified: ...` and `receiver running pid ... port 9000`:

    ```bash
    aws ssm get-command-invocation --region us-west-2 --instance-id "$INSTANCE" \
      --command-id <command-id-from-step-11> --query StandardOutputContent --output text
    ```

- Check both tunnels with the warm-up, which runs no UI and changes nothing:

    ```bash
    scripts/present.sh --warmup
    ```

## Running the Guidance

### Inputs

- A free-text experiment request. The default is `high-throughput FTICR metabolomics screen with real-time triage` (`--request`).
- A synthetic spectra stream from [`instrument/udp_emitter.py`](instrument/udp_emitter.py): 40 windows of 32 spectra, seed 7 (`--windows`, `--seed`). Classes 0 to 3 are known compounds; class 4 is the novel compound. Seed 7 is the seed the Decider gate was scored on.
- The edge gate: `cnn` (signature library plus small CNN) or `decider` (Strands Decider 2B) (`--gate`).

### Offline rehearsal (no AWS, no Spark)

Runs the whole sequence in-process: a real receiver on loopback, an in-memory store, the simulation source instead of DAQIRI, and a labeled offline fallback reasoner instead of Claude.

```bash
scripts/demo.sh --offline
```

For a one-screen view of the earlier transport loop (edge reduce, WAN, S3, cloud train, edge pull) against an in-memory S3:

```bash
python3.12 -m pip install --target ./pylibs-rich "rich==13.9.4"   # one-time
PYTHONPATH="$PWD/pylibs-rich:$PWD/pylibs:$PWD" python3.12 -m demo.tui --windows 40 --delay 0.08
```

### Dry run

Prints every live command (SSH to the Spark, SSM send-command to EC2) and runs nothing remote:

```bash
scripts/demo.sh --dry-run --gate cnn
```

### Live closed loop

Needs the Session Manager session on port 19000 and the Spark reverse tunnel from [Deployment Steps](#deployment-steps).

```bash
scripts/demo.sh --gate cnn       # or --gate decider
```

[`scripts/demo.sh`](scripts/demo.sh) runs seven stages:

1. Preflight: checks the operator port 19000 and that the Spark reaches `127.0.0.1:9000`.
2. Instrument Registry intake: matches the request against the snapshot, shows the matched capability edges with confidence and source, computes the DAQIRI overlay locally (`daqiri_overlay_inference`, 0.50, proposed), and writes `runs/<run_id>.yaml`. It makes no network calls and never writes to Neptune Analytics.
3. Bootstrap: publishes a fresh v0 model bundle on EC2 over SSM.
4. Run 1 on the Spark: `docker run ... daqiri:torch bash /work/scripts/spark_edge_live.sh <run> 127.0.0.1 fresh`. The edge pulls v0 first, receives the stream through DAQIRI, and escalates what it cannot decide.
5. Outer loop on EC2 over SSM: `cloud.outer_loop --live`, Claude verdicts, curation with lineage, A10G retrain, publish v1.
6. Run 2 on the Spark: same stream, the edge pulls v1 first.
7. Results: a before/after table built only from the run summary JSONs, saved to `data/results/demo_<ts>/`.

The instruments shown ("15 T FTICR mass spectrometer", "transient capture unit") come from the synthetic sample and describe an invented lab.

### Presenter TUI

[`scripts/present.sh`](scripts/present.sh) is a Textual app that a presenter steps through. Nothing auto-advances. It reuses the stage logic in `demo/run_demo.py` and `demo/registry_match.py`.

```bash
scripts/present.sh                        # opening screen: LIVE / OFFLINE / REPLAY / WARM UP
scripts/present.sh --mode replay          # play back the recorded live runs
scripts/present.sh --dry-run              # LIVE prints every command, runs nothing remote
scripts/present.sh --warmup               # check both tunnels, no UI
scripts/present.sh --warmup --bootstrap   # also publish a fresh v0 on EC2 ahead of time
```

- **LIVE** drives the Spark and EC2 after a preflight. A failed preflight shows the exact SSM and reverse-tunnel restart commands and offers REPLAY or OFFLINE.
- **OFFLINE** runs the loop in-process, labeled as simulation on every screen. A Decider choice falls back to the CNN gate.
- **REPLAY** plays back the recorded runs of 4 November 2026: by default the `scripts/demo.sh` rehearsal (`data/results/demo_1793797453/`, CNN, and `data/results/demo_1793797577/`, Decider), or `--replay-source first` for `data/results/closed_loop_live/`.

Keys: Enter or Space advance, `b` back, `c` callouts, `n` presenter notes, `d` deep dives, `r` switch to REPLAY, `q` quit. Best at about 160 by 45 characters. Measured live wall clock for one whole loop: CNN 106 s, Decider 181 s. The talk track is in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).

### Expected output

The results stage prints, and saves as `RESULTS.md`, a table like this one from the live CNN rehearsal (`data/results/demo_1793797453/`):

| Measure | Run 1 (before) | Run 2 (after) |
|---|---|---|
| Escalation rate | 25% | 0% |
| Windows local / escalated | 30 / 10 | 40 / 0 |
| Known classes 0-3, edge accuracy | 30 of 30 | 30 of 30 |
| Novel compound (class 4) | 10 escalated, 0 correct at edge, of 10 | 0 escalated, 10 correct at edge, of 10 |
| Gate latency p50 / p95 | 0.333 / 0.439 ms | 0.353 / 0.385 ms |
| DAQIRI datagrams received / expected | 1280 / 1280, 0 dropped | 1280 / 1280, 0 dropped |

Outer loop for that rehearsal: 10 of 10 verdicts correct (novel recall 1.0, precision 1.0), reasoner `bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0`, retrain 1.694 s on CUDA, held-out test accuracy 1.0. With `--gate decider` (`data/results/demo_1793797577/`) the counts are the same and gate latency is 111.71 / 113.58 ms in run 1 and 122.548 / 125.819 ms in run 2.

How to read it: run 1 shows the edge keeping every known window local and escalating only the novel compound. Run 2 shows the same stream after the model update; the edge now decides the novel compound itself. The summaries in S3 are under `runs/`, `outer_loop/<cycle>/` (`summary.json`, `verdicts.json`), `curated/closed_loop/<cycle>/` (dataset and lineage), and `models/` (bundle, sha256, `latest.json`).

### Transport-only proof

[`scripts/run_live_e2e.sh`](scripts/run_live_e2e.sh) is the earlier one-way proof: synthetic producer, edge reduce, loopback socket, receiver, S3. It passes only the profile name and file locations, never credential values.

```bash
AWS_PROFILE=<profile> AWS_SHARED_CREDENTIALS_FILE=<creds-path> AWS_CONFIG_FILE=<config-path> \
AWS_REGION=us-west-2 bash scripts/run_live_e2e.sh "$BUCKET" 9060 20
aws s3 ls "s3://$BUCKET/runs/" --recursive --region us-west-2
```

On 20 windows it landed 21 objects (20 chunks and a manifest), 5.2 MB raw to 1.3 MB reduced, a 4.13 times reduction on near-worst-case synthetic noise.

## Next Steps

- **Real instrument data.** Replace [`instrument/spectra.py`](instrument/spectra.py) with transients from the transient capture unit. Expect lower edge accuracy than the synthetic results and plan for a held-out test set with hard negatives. [`docs/BRING_YOUR_OWN_DATA.md`](docs/BRING_YOUR_OWN_DATA.md) explains the dataset spec (spectrum width, window size, known and novel classes), the bundle format your own model must follow, and the remaining limitations.
- **More Decider calibration.** The 0.448 gate came from one 40-window calibration run with a 0.483 against 0.412 margin. Calibrate on several seeds and on real data before trusting it.
- **Line rate.** Move DAQIRI from the socket engine over loopback to `stream_type: raw` on ConnectX-7 with hardware reorder. On GB10 the reorder region stays `host_pinned`, because the NIC cannot peer-DMA into the integrated GPU's memory.
- **Direct WAN path.** Replace the operator-machine hop with AWS Direct Connect or Site-to-Site VPN into the VPC, with MACsec or TLS on the WAN leg, so the edge reaches the receiver without a person's laptop in the path.
- **Training tier.** For larger retrains, feed a training cluster from S3 (for example Amazon FSx for Lustre with P5 instances and GPUDirect Storage). This is designed but not built.
- **Parameters to change:** `instance_type` (a larger g5 or g6 for bigger models), `--epochs` on the driver (15 live and 8 offline by default; `cloud.outer_loop` alone defaults to 12), `--windows` and `--seed` on the driver, and `--model` on `cloud.outer_loop` to try another Bedrock model.

## Cleanup

1. Stop the Session Manager session and the reverse tunnel (Ctrl-C in their terminals).
2. Destroy the stack:

    ```bash
    cd infra
    export AWS_PROFILE=<profile> AWS_REGION=us-west-2 PYTHONPATH="$PWD/pylibs"
    export CDK_DEFAULT_ACCOUNT=<account-id> CDK_DEFAULT_REGION=us-west-2
    cdk destroy --force
    ```

    This removes the EC2 instance and its EBS volume, the VPC and its endpoints, the IAM role, the flow-log group and its KMS key (scheduled for deletion after 7 days). The landing bucket and the access-log bucket are **retained** so run data, curated datasets, model bundles and logs survive the stack.

3. When you no longer need the data, empty and delete both retained buckets. They are versioned, so delete every object version. Copy anything you want to keep first. The bucket names are the `LandingBucketName` output and the bucket whose name starts with `daqiripocstack-accesslogbucket`:

    ```bash
    python3.12 - <<'EOF'
    import boto3
    s3 = boto3.resource("s3", region_name="us-west-2")
    for name in ["<landing-bucket-name>", "<access-log-bucket-name>"]:
        b = s3.Bucket(name)
        b.object_versions.delete()
        b.delete()
        print("deleted", name)
    EOF
    ```

    This is irreversible.

4. Verify the stack is gone:

    ```bash
    aws cloudformation describe-stacks --stack-name DaqiriPocStack --region us-west-2
    ```

    The call returns a "does not exist" error once deletion finishes.

5. Optional: the `CDKToolkit` bootstrap stack and its staging bucket stay in the account. Delete them only if no other CDK app in the account and Region uses them.
6. On the Spark, remove `~/daqiri-work/poc/out/` and `~/daqiri-work/poc/model_live/` if you no longer need the run outputs.

## FAQ, known issues, additional considerations, and limitations

### Known issues

- **No GPU capacity in the zone.** `cdk deploy` fails with `InsufficientInstanceCapacity` when the zone has no g5 capacity; the stack uses one zone, by default the Region's first. Retry with `-c availability_zone=<another zone>` or `-c instance_type=g6.xlarge`, or use an On-Demand Capacity Reservation in the chosen zone. An independent deployment found no g5 or g6 capacity in any us-west-2 zone at one point, so plan for this.
- **A live outer loop stops instead of quietly falling back.** With `--live`, if any Bedrock call fails, `cloud.outer_loop` publishes nothing, writes the errors to `outer_loop/<cycle>/failed_verdicts.json` and exits with status 3. Before this guard, a failing model call fell back to the deterministic peak matcher, so a cycle could still report perfect verdicts; the only sign was `reasoner_source: fallback`. Pass `--allow-fallback` to publish anyway.
- **Newer Claude models.** The verdict request no longer sets `temperature`, which newer Claude models on Bedrock reject, and allows 2,000 output tokens, because thinking tokens count toward `max_tokens`. A reply cut off at the limit counts as a failed call. The default model is Claude Sonnet 5.5. The 4 November runs recorded in this README used Claude Sonnet 4.5, which is now a legacy model on Bedrock (end of life 8 April 2027). To use another model, set `bedrock_model` (redeploy) and pass the same ID to `--model`.
- **CDK schema mismatch.** `This CDK CLI is not compatible with the CDK library` means your CDK CLI is older than the pinned `aws-cdk-lib` 2.275.0 needs. Use CLI 2.1147.0 (`npx aws-cdk@2.1147.0`).
- **`ingest_mode=direct requires -c allowed_ingest_cidr=<your-ip>/32`.** In the test-only direct mode the stack fails at synth time without a specific operator CIDR, or with one broader than `/24`. This is deliberate. The default `ssm` mode needs no CIDR. The old name `allowed_ssh_cidr` is rejected with a message pointing to the new one.
- **cdk-nag fails the synth.** A new resource that trips an AwsSolutions rule fails `cdk synth`. Fix it, or add a suppression with a reason in `infra/daqiri_poc/nag_suppressions.py`.
- **Preflight fails.** If the operator port 19000 is closed, restart the Session Manager session from step 12. If the Spark cannot reach `127.0.0.1:9000`, restart the reverse tunnel from step 13. Sessions time out when idle.
- **Decider model load** takes 25 to 31 s with cached weights. Without `flash-linear-attention` and `causal-conv1d`, two Qwen3.5 layer types run their reference PyTorch kernels: 112.7 ms per window (median), the same order as the Decider project's published 115 ms median per question on an RTX 3090 (v19 checkpoint, same architecture and size; [strands-decider README](https://github.com/strands-labs/strands-decider), Performance table). The published figure is per JevBench question on a different GPU, so treat it as a rough reference, not a like-for-like comparison. With `flash-linear-attention==0.6.0` and `causal-conv1d==1.7.0` built for the GB10 (`TORCH_CUDA_ARCH_LIST=12.1`), the same held-out run (seed 7, gate 0.448) takes **90.6 ms median, 92.3 ms p95**, about 20% faster, with every window's decision unchanged and confidences within 0.015 ([`data/results/decider_spark/decider_heldout_seed7_gate0448_kernels.json`](data/results/decider_spark/decider_heldout_seed7_gate0448_kernels.json)). The live-loop and cable figures elsewhere in this README were measured before the kernels were installed.

### Limitations and caveats

- **Synthetic spectra.** Spectra come from [`instrument/spectra.py`](instrument/spectra.py), with a cleanly separated novel compound. Perfect scores show the loop works. They are not a measure of model quality on hard data.
- **The closed loop ran DAQIRI's UDP socket engine over the loopback interface**, not over ConnectX-7. The reorder benchmark moved 118.6 million packets in the default 10 s window, about 95 Gb/s, with zero timeouts, in-memory loopback on 3 CPU cores ([`data/results/spark/`](data/results/spark/)). DAQIRI's transport over ConnectX-7 and a loopback cable was measured separately with NVIDIA's harness; see [the comparison](#daqiri-transport-on-the-dgx-spark-compared-with-nvidias-published-results).
- **Near-duplicate compounds: fixed down to a shift of 0.01, not below.** The two per-spectrum checks (cosine similarity to the signature library, then CNN softmax confidence) miss a compound that is a known one with a peak moved slightly: on the emulator data the CNN is 0.96 to 1.00 confident on every spectrum that passes similarity, so the confidence gate never fires, and signature B with one peak moved by 0.01 to 0.03 passed as B in nearly every window (found by an independent tester on v0 and the retrained v1; thanks to them). A single spectrum cannot show such a shift, because the emulator jitters each peak by σ = 0.01, but the mean of a 32-spectrum window can (jitter about 0.002). The gate now has a third check: each bundle carries a per-class floor on the similarity of a window's **mean** spectrum to its class prototype, calibrated by the outer loop on the held-out validation split as mean minus 6 standard deviations (`--window-floor-k`, 0 disables; bundles without floors skip the check). A window below its floor escalates with reason `near_miss`. Measured with [`bench/gate_near_duplicate.py`](bench/gate_near_duplicate.py), 40 windows per case ([`data/results/gate/near_duplicate_v0.json`](data/results/gate/near_duplicate_v0.json)): known A to D stay local 40 of 40 with and without the floor; shifts of 0.01 now escalate 39 of 40, 0.02 and 0.03 escalate 40 of 40 (before: 0 to 2 of 40); a 0.005 shift, half the emulator's own jitter, escalates only 1 to 11 of 40. What it does not solve: the floor is calibrated on synthetic data with a known noise level, so recalibrate it and test hard negatives near each known class on real data. **What happens after the catch:** the verdict prompt's general rule matches peaks within about 0.03, wider than the shifts the floor catches, so a near miss sent to the reasoner unchanged would come back as the known compound and retraining would fold it in. Two changes stop that. The edge sends its window similarity and floor with a `near_miss` escalation, and the prompt tells Claude to match such a window only if every peak is within about 0.008 (the error of peak positions picked from a clean window's mean is up to about 0.007, so peaks alone cannot resolve every 0.01 shift). And the outer loop never trains on a `near_miss` window: it writes `outer_loop/<cycle>/held_for_review.json` with the reasoner's verdict as a recommendation for a person, because the loop learns one novel class per cycle and a near miss is by construction close to a known one. Measured with [`bench/near_miss_verdicts.py`](bench/near_miss_verdicts.py), offline fallback reasoner, 20 windows per case ([`data/results/gate/near_miss_verdicts_fallback.json`](data/results/gate/near_miss_verdicts_fallback.json)): shifts of 0.02 and 0.03 are called a different compound 120 of 120 times, 0.01 shifts 51 of 60, and clean known windows flagged as near misses still match their class 80 of 80. The same bench run live against Claude Sonnet 5.5 on Amazon Bedrock (20 repeats, 280 verdicts, [`data/results/gate/near_miss_verdicts_live.json`](data/results/gate/near_miss_verdicts_live.json)) gave the same counts: 271 of 280 correct, no fallback verdicts. The nine misses are all 0.01 shifts whose picked peaks lie within the 0.008 tolerance (largest offset 0.0075), so the model applied the rule as written; a wrong verdict cannot reach the edge model because near misses are held for review and never trained on. Verdict latency was p50 3.44 s and max 8.54 s, using 255,086 input and 100,209 output tokens.
- **The Decider gate of 0.448** came from one calibration run (seed 11) with a thin margin, 0.483 for the lowest known compound against 0.412 for the highest novel one. At its default 0.9 rule the Decider escalates every window on this task, because its confidence on numeric peak matching sat between 0.48 and 0.88 ([`data/results/decider_spark/RESULTS.md`](data/results/decider_spark/RESULTS.md)).
- **Instrument Registry data rates are planning estimates** and are not in the graph: about 10 to 100 MB per transient set at seconds-scale cadence, roughly 0.1 to 1 Gb/s raw.
- **The WAN hop runs through an operator machine** because the test account has VPC Block Public Access in block-ingress mode. Path: Spark loopback port 9000, SSH reverse tunnel, operator machine, Session Manager port forwarding (TLS, IAM), EC2 receiver.
- **Data retention.** Both buckets are versioned (noncurrent versions expire after 30 days) and are retained on stack deletion; access logs expire after 90 days. Encryption is SSE-S3. For production, consider SSE-KMS, Object Lock and longer retention.

### Why this architecture

DAQIRI captures instrument packets into GPU memory at 100 to 400 Gb/s over a lossless RoCE LAN with GPUDirect RDMA. That path is LAN-only. The AWS fabric (EFA with SRD) is not RoCE, and EFA does not cross an Availability Zone or AWS Direct Connect. So the raw stream cannot be DMA'd into AWS.

The answer is to decide and reduce at the edge, then forward only what needs the cloud. The edge reorders and reduces the stream and runs the triage gate. Only escalations, and in the transport-only path the reduced stream, cross the WAN over ordinary TCP. The design target for reduction is 10 to 100 times; the PoC measured 4.13 times on near-worst-case synthetic noise.

```
Instrument --UDP/RDMA--> Edge GPU (DAQIRI reorder, reduce, triage) --TCP over the WAN--> EC2 receiver --> S3
                         LAN-only                                     escalations only
```

### Two transport paths: receiver (default) and edge-direct (fallback)

S3 accepts an HTTPS `PutObject` from anywhere, and DAQIRI can write to S3 directly. The PoC still uses an EC2 receiver by default.

**Default: escalations through an EC2 receiver.** The edge forwards frames over one persistent connection to a receiver near S3. The receiver is where cloud orchestration hangs off (the outer loop, events, the bucket layout), and it keeps AWS credentials and the S3 schema on the AWS side. The edge needs to reach one endpoint, and the WAN transport can be tuned on its own (persistent connection, congestion control, later gRPC or QUIC) instead of paying a TLS round trip per object across the full WAN distance.

**Fallback: the edge writes directly to S3.** For a plain instrument-to-S3 dump, DAQIRI built with `-DDAQIRI_ENABLE_S3=ON` writes raw packets to S3-compatible object stores, and `-DDAQIRI_ENABLE_GDS=ON` adds cuFile/GDS device-memory writes. It writes raw packets, not the PoC's self-describing chunks with a manifest.

```
Instrument --> Edge GPU (reduce) --HTTPS PutObject--> S3
```

Edge-direct needs no EC2, but the edge node then holds long-lived credentials that can write to the bucket, which is a weaker trust boundary when the node sits in a lab or a facility you do not control. Every chunk is an independent TLS round trip over the WAN, which throttles throughput on a long, high-latency link, and the edge is coupled to the bucket name, Region and key convention. Any cloud reaction has to come from S3 event notifications afterwards.

Use edge-direct to prove transport cheaply or for a pure dump. Use the receiver for the closed loop and whenever the edge runs outside a trust boundary you control.

### The DAQIRI swap seam

The edge and cloud share one contract: the frame protocol in [`edge/protocol.py`](edge/protocol.py), a 9-byte header and an opaque payload over TCP. The transport knows nothing about tensors, quantization, or S3.

- **DAQIRI does:** capture packets off the NIC into a memory region, and reorder and dtype-convert on ingest through `rx.reorder_configs` (its `ReorderDataType` includes INT8, FP16 and BF16). Output comes back as a burst: `get_rx_burst()`, `get_packet_bytes()`, then `free_*`.
- **The PoC adds:** compression (zlib in the PoC; nvCOMP is the GPU option), the self-describing chunk framing, the edge gate, the WAN forward, and everything downstream.

```
DAQIRI:  instrument -> NIC -> reorder + dtype convert -> burst
                                         | get_rx_burst() / get_packet_bytes()
PoC:     -> gate -> frame -> WAN (TCP) -> receiver -> S3 -> outer loop -> model -> edge
```

[`edge/daqiri_adapter.py`](edge/daqiri_adapter.py) runs DAQIRI's lifecycle (`daqiri_init(yaml)`, the `get_rx_burst()` loop, `free`, `shutdown`) when the `daqiri` module is importable and falls back to a simulation source otherwise, so the same code runs on a laptop and on the Spark. The Spark configs are [`configs/daqiri_spark_udp.yaml`](configs/daqiri_spark_udp.yaml) (used by the live edge loop) and [`configs/daqiri_spark_socket.yaml`](configs/daqiri_spark_socket.yaml). On the integrated GB10 GPU, the reorder output region is `host_pinned`, not `device`.

### Closing the loop

The outer loop is [`cloud/outer_loop.py`](cloud/outer_loop.py), and the contract it follows is [`docs/CLOSED_LOOP_CONTRACT.md`](docs/CLOSED_LOOP_CONTRACT.md):

1. Read the escalations for a run from S3.
2. Ask the reasoner ([`cloud/reasoner.py`](cloud/reasoner.py)) for a verdict per window. Claude sees only the window's peak summary and the known signature library. Ground truth is never passed in; it is used afterwards for scoring only.
3. Turn verdicts into labels, curate a dataset with lineage under `curated/closed_loop/<cycle>/`.
4. Retrain the classifier on the A10G and score it on held-out samples.
5. Publish a versioned bundle (weights and signature library) with its sha256 under `models/`, and update `models/latest.json`.

The edge ([`edge/edge_loop.py`](edge/edge_loop.py) with `--pull-first`) requests the latest bundle over its own connection, verifies the sha256, and applies it before the run. The CNN gate learns through new weights. The Strands Decider learns through the new library line in its request; its weights do not change. Both took the same stream from 25% to 0% escalation.

| Gate | Per-window latency (p50) | Training on this task | Adding a compound |
|---|---|---|---|
| Signature library + CNN | 0.335 ms | yes | retrain in the cloud, push the model |
| Strands Decider 2B | 112.7 ms (90.6 ms with the optimized kernels, see Known issues) | no (one calibration run) | edit the library text in the request |

When the Decider is the gate, DAQIRI buffers the stream while the slower gate works: RX drained over about 4.5 s instead of 0.16 s, with no loss.

### Distribution model: the edge is a host

A DGX-class edge is a small number of full Linux GPU hosts on a persistent link, not a fleet of constrained, intermittently connected devices. So models are distributed pull-based from versioned S3 over the same secured path the forward traffic uses. This avoids a per-device certificate and registry plane and keeps the trust boundary on the AWS side.

- The DAQIRI edge node is managed as a remote host, and model distribution is a pull from S3.
- Instruments and lab gateways behind it are thing-like. AWS IoT Core and AWS IoT Greengrass fit that layer as the instrument bridge, outside this PoC.
- Greengrass becomes worth considering for the edge itself if the fleet grows into many smaller distributed nodes that need managed, staged deployments.

MQTT and device shadows are not used for model distribution. Model artifacts are large binaries, MQTT is a small-message control plane, and the bytes would still come from S3.

### Security posture

- **No inbound internet path.** In the default `ingest_mode=ssm` the receiver has no public IP, its security group has no inbound rules and allows only HTTPS egress, and the receiver binds `127.0.0.1`. The test account also has VPC Block Public Access (block-ingress). There is no SSH rule; operator access is keyless through Session Manager.
- **No edge credentials.** The edge reaches AWS only through the tunnel into the operator's Session Manager session.
- **Bounded ingest.** The frame protocol is unauthenticated, so `read_frame` rejects any frame whose declared payload exceeds 64 MiB before allocating, which stops a peer from exhausting receiver memory with a forged length.
- **S3 landing bucket:** all public access blocked, SSE-S3 encryption, TLS enforced by bucket policy (`aws:SecureTransport` deny), versioning on, retained on stack deletion, server access logs to a separate versioned log bucket with 90-day expiry. No auto-delete Lambda.
- **Least-privilege instance role:** `s3:GetObject` and `s3:PutObject` on the landing bucket's objects and `s3:ListBucket` on the bucket, `bedrock:InvokeModel` on the one Claude Sonnet 5.5 inference profile and its backing foundation models, and `AmazonSSMManagedInstanceCore`.
- **Private service access:** SSM, SSM messages, EC2 messages and Bedrock runtime through interface endpoints that accept HTTPS from the VPC CIDR only; S3 through a gateway endpoint. No NAT gateway.
- **VPC endpoint policies:** the S3 gateway endpoint allows only the landing bucket (for principals in this account) and read-only access to the AWS-owned buckets SSM Agent needs in the Region. The Bedrock runtime endpoint allows only `bedrock:InvokeModel` on the one inference profile and its foundation models.
- **Encryption at rest:** SSE-S3 on both buckets, KMS for the flow logs, encrypted EBS. For production, use SSE-KMS with a customer managed key on the buckets so decrypt access is a separate, auditable grant.
- **Instance hardening:** IMDSv2 required, encrypted root volume, detailed monitoring, VPC flow logs to CloudWatch Logs (30-day retention) encrypted with a rotating customer managed KMS key scoped to that log group.
- **Code integrity:** the code bundle and every model bundle are checked against a sha256 before use, and the bootstrap rejects archives with absolute or parent-relative paths.
- **Automated checks:** cdk-nag AwsSolutions runs on every synth; the reports are in [`docs/security/`](docs/security/) with the static scan results and threat model.
- **Credentials on the operator machine** are resolved by profile name. Scripts pass profile names and file locations, never credential values. On EC2, boto3 uses the instance role.

No customer data is used. The closed loop and the Instrument Registry intake run on synthetic data generated by this repository. The optional image pipeline uses the public NIST AtomVision dataset (CC BY 4.0), which you download separately; see [Data and attribution](#data-and-attribution).

### Generative AI in this sample

- **Claude Sonnet 5.5 on Amazon Bedrock** (Sonnet 4.5 in the 4 November runs) labels escalated windows in the outer loop ([`cloud/reasoner.py`](cloud/reasoner.py)). It sees only a numeric peak summary, the edge's escalation reason (with the window-mean similarity and floor for a near miss) and the known signature library. Its reply is parsed as JSON and validated, and labels outside the allowed set are dropped or flagged for a human. Without `--live`, a clearly labeled fallback is used and no model is called.
- **Strands Decider 2B** can run as the edge gate on the DGX Spark ([`edge/decider.py`](edge/decider.py)). It runs locally; no data leaves the edge for it.
- **Model outputs train the next model.** Claude's labels drive the retrain, so a wrong or manipulated label can teach the edge a wrong class. The sample reports held-out accuracy each cycle but promotes the new model automatically. Before using this pattern on real data, add human review of the labels and an accuracy gate before a model is promoted; see the [threat model](docs/security/THREAT_MODEL.md).
- Review your use case against your organization's generative AI policies before you adapt it, and do not send confidential data to a model your organization has not approved.

### What is not in this PoC

- **DAQIRI line-rate capture** (100 to 400 Gb/s NIC to GPU over RDMA). Needs ConnectX-7 on a lossless LAN and validates the edge leg, not the AWS leg.
- **The training tier** (FSx for Lustre, P5, GPUDirect Storage). Designed, not built.
- **cuObject** (native GPU to S3). Not generally available; tracked as an open question.
- **Native TLS on DAQIRI's socket and RDMA paths.** The PoC gets TLS from Session Manager. A production WAN leg would use MACsec on Direct Connect or a TLS tunnel.
- **An autonomous researcher agent** that tunes the gate threshold and reduce settings against a test harness. Proposed, not built.

### Open questions for NVIDIA

1. **cuObject timeline.** Does native GPU to S3 land inside the build window? It would remove the host-memory hop on the receiver.
2. **EFA or libfabric backend.** Will DAQIRI add an EFA backend, and would it be RX-only or bidirectional?
3. **WAN transport.** Socket TCP or gRPC/QUIC for the escalation stream (encryption, WAN behavior, throughput)?
4. **Two-Spark line rate.** What throughput do two directly connected Sparks reach for a capture demo, compared with DGX or IGX-class hardware?

### Repository layout

```
daqiri-hybrid-poc/
  assets/        architecture image and pptx, explainer videos and posters
  cloud/         outer_loop.py (verdicts, curate, retrain, publish), reasoner.py (Claude on Bedrock)
  configs/       DAQIRI configs for the DGX Spark (UDP, socket)
  data/results/  result files for every number in this README
  demo/          run_demo.py (7-stage driver), registry_match.py, presenter/ (Textual TUI), tui.py
  diagrams/      earlier transport-only diagram (drawio, png, svg)
  docs/          CLOSED_LOOP_CONTRACT.md, DEMO_SCRIPT.md
  edge/          edge_loop.py, daqiri_adapter.py, decider.py, signature_library.py, protocol.py, reduce.py
  feedback/      edge_pull.py (legacy, optional: pulls a model straight from S3, so it needs
                 credentials on the edge; the closed loop does not use it)
  infra/         CDK app (app.py, daqiri_poc/daqiri_poc_stack.py, cdk.json)
  instrument/    spectra.py (synthetic spectra), udp_emitter.py, atomvision.py
  pipeline/      curate.py, model.py, train_classifier.py, run_atomvision.py
  producer/      synthetic producer for the transport-only proof
  receiver/      receiver.py (WAN socket to S3)
  scripts/       demo.sh, present.sh, ec2_bootstrap.sh, spark_edge_live.sh, spark_edge_smoke.sh,
                 run_live_e2e.sh, fake_cloud.py
  tests/         pytest suite (offline; moto for S3)
  workflow/      workflow.py (transport-era training workflow)
```

For feedback, questions, or suggestions, please use the issues tab under this repository.

## Revisions

### 0.1.0 (November 2026)

- Closed loop ran live on 4 November 2026: NVIDIA DAQIRI 2026.7.0 on a DGX Spark, CNN gate and Strands Decider 2B gate, Claude Sonnet 4.5 on Amazon Bedrock, A10G retrain, model pull back to the edge.
- Added `scripts/demo.sh` (7-stage driver) and `scripts/present.sh` (presenter TUI) with LIVE, OFFLINE and REPLAY modes, and generic instrument names by default.
- Added the two narrated explainer videos and the reference architecture.
- Earlier: transport-only proof (producer, receiver, S3) and the first train-and-pull loop.

## Notices

*Customers are responsible for making their own independent assessment of the information in this Guidance. This Guidance: (a) is for informational purposes only, (b) represents AWS current product offerings and practices, which are subject to change without notice, and (c) does not create any commitments or assurances from AWS and its affiliates, suppliers or licensors. AWS products or services are provided “as is” without warranties, representations, or conditions of any kind, whether express or implied. AWS responsibilities and liabilities to its customers are controlled by AWS agreements, and this Guidance is not part of, nor does it modify, any agreement between AWS and its customers.*

## Data and attribution

- **Synthetic data.** The spectra ([`instrument/spectra.py`](instrument/spectra.py)) and the Instrument Registry sample ([`scripts/make_synthetic_registry_sample.py`](scripts/make_synthetic_registry_sample.py)) are generated by this repository and describe no real instrument or facility.
- **NIST AtomVision data** (optional image pipeline only): Choudhary, Kamal (2021). *AtomVision data*. figshare. [doi:10.6084/m9.figshare.16788268.v2](https://doi.org/10.6084/m9.figshare.16788268.v2). Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: Choudhary, K., Gurunathan, R., DeCost, B., Biacchi, A. "AtomVision: A Machine Vision Library for Atomistic Images." *J. Chem. Inf. Model.* 63(6), 1708-1722 (2023), [doi:10.1021/acs.jcim.2c01533](https://doi.org/10.1021/acs.jcim.2c01533). The dataset is not included here; `data/results/atomvision_*.json` hold only metrics computed on it.

Third-party software, models and data, with their licenses, are listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file. NVIDIA DAQIRI, the Strands Decider model and the other third-party components are separate projects under their own licenses and are not distributed in this repository; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). To report a security issue, see [SECURITY.md](SECURITY.md).

This is sample code for demonstration and education. Do not deploy it in production without your own security review, testing and hardening.

## Authors

- Todd Fortier, AWS
