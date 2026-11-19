# FFT stage over the loopback cable

NVIDIA's suggestion for the next wire test was to run real data through image
assembly and a simple task such as an FFT over the cable-loopback path, and use
that to show whether 100 Gb-class processing is feasible. This stage does that.
It adds two receiver modes to `bench/pipeline_wire.py` and a compute-only
companion, `bench/fft_stage_bench.py`.

## What the stage does

The sender is unchanged. It emits synthetic spectra, one 2,056-byte UDP
datagram per spectrum (8-byte `seq, window` header plus 512 float32 bins), with
32 spectra per window, paced to `--rate-gbps`.

`--mode fft` on the receiver runs these steps for each window:

| Stage | What happens | Timer key |
|---|---|---|
| receive + decode | DAQIRI UDP RX burst (or socket fallback), header unpack, zero-copy float32 view per datagram, grouped by window | `rx_decode` |
| image assembly | the window's 32 datagrams, put in sequence order (arrival order does not matter), copied into a 32 x 512 image in a batch buffer (pinned host memory on CUDA) | `assemble` |
| H2D | the batch of `--fft-batch` images copied to the GPU (0 on CPU) | `h2d` |
| FFT | `torch.fft.rfft` over the bin axis, then magnitude, for the whole batch in one call (numpy `rfft` on CPU) | `fft` |
| D2H / reduce | mean magnitude spectrum per window (B x 257), copied back to the host. The peak non-DC bin per window is kept as a cheap result | `d2h_reduce` |

`--mode fft-gate` runs the same steps, then sends the assembled images to the
existing gate (batched `gate_windows` when the gate has it) and reduces the
escalated windows, the same way the gate modes do.

The receiver JSON adds `windows_per_s`, `processed_gbps` (image bytes FFT'd per
second), `delivered_gbps` (wire bytes received), `busy_s` and `per_window_us`
per stage, `loss_fraction_from_seq` (the receiver's own estimate from the
sequence range), `fft_device` and `rx_backend`. The sweep script also
computes loss against the sender's count, as it does for every cell.

The existing modes (`ingest`, `gate`, `gate-batch`, `gate-opt`) do not change.
The FFT modes take a separate code path (`receiver_fft`).

### RX backends

- `--rx-backend daqiri` uses real DAQIRI UDP RX, with the same YAML and
  `10.250.0.2:5001` server endpoint as the other modes. Use this on the Spark.
- `--rx-backend socket` uses a plain UDP socket bound to `--listen`, for local
  functional checks without DAQIRI or network namespaces. It follows the
  simulation-fallback pattern in `edge/daqiri_adapter.py`. The bind address must
  be loopback or in the `10.250.0.0/24` cable-namespace subnet. Anything else is
  refused.
- `--rx-backend auto` (the default) picks DAQIRI when `daqiri` imports, and the
  socket otherwise.

`--fft-device auto` picks torch CUDA when it is available and numpy on CPU
otherwise. `cuda` fails if CUDA is not present, so a Spark run never falls back
to CPU without you noticing.

## Running it on the Spark

Use the same privileged DAQIRI + torch container and namespace setup as the
rest of the sweep (`bench/run_pipeline_wire.sh` brings the `dq_wire_client` and
`dq_wire_server` namespaces up and down with NVIDIA's
`setup_cabled_loopback_netns.sh`). Replace the placeholders with your own paths:

```bash
ssh <spark-host>

# FFT cells only: skip the other groups (an empty variable skips that group).
docker run --rm --privileged --network=host --gpus all \
  -e PYTHONPATH=/opt/daqiri/lib/python:/work -e HF_HOME=/work/hf \
  -e INGEST_RATES= -e CNN_RATES= -e BATCH_RATES= -e DECIDER_RATES= \
  -e FFT_RATES="0.5 1 2 4 8 0" -e FFT_GATE_RATES="0.5 1 2" \
  -e SECONDS_PER_CELL=15 \
  -v <repo-dir>:/work -v <daqiri-repo-dir>:/nv \
  daqiri:torchbench bash /work/bench/run_pipeline_wire.sh
```

Each FFT cell runs:

```bash
ip netns exec dq_wire_server python3 -m bench.pipeline_wire receiver --mode fft \
    --rx-backend daqiri --fft-device cuda --fft-batch 32 --seconds 15 \
    --out <cell>/receiver.json --ready-file <cell>/ready
ip netns exec dq_wire_client python3 -m bench.pipeline_wire sender \
    --rate-gbps <rate> --seconds 15 --out <cell>/sender.json
```

`FFT_FLAGS` and `FFT_GATE_FLAGS` override the receiver flags. With
`FFT_STAGE_BENCH=1` (the default), the script also writes the compute-only
ceiling to `out/pipeline_wire/<ts>/fft_stage.json`:

```bash
python3 -m bench.fft_stage_bench --fft-device cuda --batches 8 32 128 512 --out fft_stage.json
```

Copy `out/pipeline_wire/<ts>/` to `data/results/spark/pipeline_wire/` as with
the earlier sweeps.

## What to expect

100 Gb/s of these datagrams is 100e9 / 8 / (32 x 2,056) = about 190,000
windows/s (6.1 M spectra/s). That leaves about 5.3 us per window across all
stages.

The two numbers answer different questions:

1. `fft_stage.json` shows whether the processing (assembly, H2D, FFT, D2H) can
   keep up at 100 Gb-class rates. Batched cuFFT on 32 x 512 images should run
   well under the 5.3 us budget at batch sizes of 32 and up. The numbers will
   show whether assembly and the copies also stay under it. This is the
   feasibility evidence for the processing side.
2. The `fft` wire cells show the end-to-end rate through the current Python
   receive path. Earlier Spark sweeps put that path's ceiling at about 10 Gb/s
   delivered for `ingest` when unpaced, with loss starting between 2 and 4 Gb/s
   when paced. The `fft` cells should follow `ingest` closely, with
   `per_window_us.fft` small next to `rx_decode`. If they do, the FFT is not
   the bottleneck, and the receive path is.

Reaching 100 Gb/s on the wire is a receive-path problem, not an FFT problem:
per-datagram Python handling of 2 KB packets does not scale that far. The next
step on the wire would be DAQIRI's GPU-side reorder into a GPU memory region,
so that full windows arrive as aggregated bursts and Python never touches
individual datagrams, plus several RX queues and cores. Do not claim 100 Gb/s
on the wire from this stage alone. Report the compute ceiling and the wire
ceiling separately.

## Results on the DGX Spark (5 November 2026)

DAQIRI UDP RX over the ConnectX-7 cable, GB10 FFT (`--rx-backend daqiri --fft-device cuda --fft-batch 32`),
15 s per cell, no CPU isolation. Raw rows: `data/results/spark/pipeline_wire/20261105T213251Z/`.

| Cell | Target Gb/s | Delivered | Processed | Windows/s | Loss | rx_decode us/win | FFT us/win |
|---|---|---|---|---|---|---|---|
| fft | 0.5 | 0.500 | 0.498 | 950 | 0 | 71.7 | 25.0 |
| fft | 1 | 1.000 | 0.996 | 1,900 | 0.003% | 79.9 | 17.9 |
| fft | 2 | 2.000 | 1.992 | 3,799 | 0.02% | 80.9 | 10.3 |
| fft | 4 | 3.055 | 2.790 | 5,322 | 24% | 88.9 | 9.2 |
| fft | 8 | 5.099 | 4.270 | 8,144 | 36% | 103.2 | 1.8 |
| fft | unpaced (12.7 offered) | 5.713 | 2.819 | 5,377 | 55% | 166.8 | 1.5 |
| fft-gate | 0.5 | 0.500 | 0.498 | 950 | 0 | 96.2 | 29.7 (gate 745.6) |
| fft-gate | 1 | 1.000 | 0.996 | 1,900 | 0.003% | 82.7 | 12.7 (gate 337.4) |
| fft-gate | 2 | 1.729 | 1.585 | 3,022 | 13% | 88.9 | 4.5 (gate 157.1) |

Per-window FFT time falls as the rate rises because batches fill and GPU launch cost is shared.
`fft-gate` decided every local window correctly (local accuracy 1.0).

Compute only, no network (`fft_stage_bench.py`, per window):

| Batch | Windows/s | Wire-equivalent Gb/s | Assemble us | H2D us | FFT us | D2H + reduce us |
|---|---|---|---|---|---|---|
| 8 | 75,062 | 39.5 | 6.43 | 2.28 | 2.24 | 1.66 |
| **32** | **99,318** | **52.3** | 6.95 | 1.51 | 0.72 | 0.52 |
| 128 | 92,535 | 48.7 | 7.89 | 1.27 | 1.16 | 0.19 |
| 512 | 66,194 | 34.8 | 11.82 | 1.20 | 1.64 | 0.16 |

What it shows, against the expectations above:

1. **The FFT itself is not a limit.** At batch 32 it costs 0.72 us per window, well under the 5.3 us budget.
2. **The full compute path is not yet 100 Gb/s.** Assembly, copies and FFT total about 9.7 us per window
   (about 52 Gb/s), and CPU-side assembly is 70% of it. Reordering on the GPU (DAQIRI's GPU-side
   reorder, or a GPU assembly kernel) is the change that would close that gap.
3. **The wire rate is set by the Python receive path.** `rx_decode` takes 72 to 167 us per window, about
   10 times the whole compute path, and loss starts between 2 and 4 Gb/s, the same ceiling as `ingest`.

## Local functional check (not a Spark benchmark)

These runs only check that the code works. The receive path is a plain UDP
socket on 127.0.0.1 on a development machine (no CUDA, so the FFT runs in numpy on
the CPU). No DAQIRI, no cable and no namespaces are involved. Each run lasted
10 s.

| Mode | Target Gb/s | Delivered Gb/s | Processed Gb/s | Windows/s | Loss | FFT us/window | Assembly us/window |
|---|---|---|---|---|---|---|---|
| fft (cpu) | 0.1 | 0.100 | 0.0996 | 190 | 0 | 45.1 | 10.5 |
| fft (cpu) | 0.5 | 0.500 | 0.498 | 950 | 0 | 41.9 | 10.4 |
| fft (cpu) | unpaced (sender reached 0.80) | 0.803 | 0.800 | 1,526 | 0.0007 | 41.1 | 10.4 |

On the socket fallback, `rx_decode` includes time the socket spends blocked
waiting for data, so it is not a per-datagram cost at low rates.

Compute-only ceiling on the same CPU (`fft_stage_bench --fft-device cpu`): about
21,000 windows/s, or 11 Gb/s wire-equivalent, at batch sizes of 8, 64 and 256.
That is about 38 us of FFT and 7 us of assembly per window. The GPU numbers are
the ones that matter for the Spark.

`--mode fft-gate` also ran end to end locally at 0.05 Gb/s: 265 windows, 61
escalated, local accuracy 1.0. The CNN gate on CPU takes about 42 ms per window,
so it is the bottleneck locally and the run dropped datagrams. This only checks
that the wiring works.
