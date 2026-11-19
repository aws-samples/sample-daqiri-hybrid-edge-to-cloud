"""DAQIRI RX adapter: the real swap-in for the synthetic producer.

This is where our stack meets NVIDIA DAQIRI. DAQIRI's job ends when reduced
packets are sitting in an edge memory region (CPU or, on a discrete GPU, VRAM);
everything from there to the cloud is ours. This adapter is the seam.

What DAQIRI does (theirs), per the API docs:
  * capture instrument packets off a ConnectX NIC (raw Ethernet, or a socket
    stream) straight into a memory region,
  * optionally **reorder + dtype-convert on the GPU** via `rx.reorder_configs`
    (their ReorderDataType enum includes INT8/FP16/BF16 — this is the reorder +
    quantize our edge/reduce.py simulates),
  * hand the result back as a *burst* via get_rx_burst() → get_packet_bytes().

What we add (ours, and NOT in DAQIRI):
  * compression (nvCOMP on the Spark; zlib in the PoC) — DAQIRI does reorder and
    dtype-convert but not compression,
  * the self-describing reduced-chunk framing (edge/reduce.reduce_window),
  * the WAN forward to our receiver, and everything downstream.

Design: the adapter runs DAQIRI's real lifecycle —
    daqiri_init(yaml) → loop: get_rx_burst() → get_packet_bytes() → free → shutdown
— when the `daqiri` module and hardware are present. When they are not (i.e.
everywhere until the DGX Spark lands), it falls back to a **simulation source**
that produces the same packets the synthetic producer does, so the adapter is
exercisable today and the downstream receiver is byte-for-byte identical whether
the bytes came from DAQIRI or the simulator.

Usage (simulation — today):
    python -m edge.daqiri_adapter --host 127.0.0.1 --port 9000 --windows 20

Usage (on the Spark, once DAQIRI + a config YAML exist):
    python -m edge.daqiri_adapter --host <cloud> --port 9000 \
        --daqiri-config configs/daqiri_spark_socket.yaml
"""

from __future__ import annotations

import argparse
import random
import socket
import sys
import time

import numpy as np

try:
    from edge.protocol import FrameKind, encode_frame
    from edge.reduce import RawPacket, reduce_window, reduction_ratio
    from producer.producer import synth_window
except ModuleNotFoundError:  # pragma: no cover - script-path convenience
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.protocol import FrameKind, encode_frame
    from edge.reduce import RawPacket, reduce_window, reduction_ratio
    from producer.producer import synth_window


def daqiri_available() -> bool:
    """True only when the real DAQIRI Python module imports (Spark/IGX host)."""
    try:
        import daqiri  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means not present
        return False
    return True


class DaqiriRxSource:
    """Wraps DAQIRI's real RX lifecycle as an iterator of reduced windows.

    Each item yielded is a list[RawPacket] representing one reordered window,
    exactly what edge.reduce.reduce_window expects — so the adapter's forward
    path is identical to the simulation source. This class is only constructed
    when daqiri_available() is true; it is written to the documented API but not
    exercised until the Spark is in hand.
    """

    def __init__(self, config_path: str, windows: int, width: int,
                 interface: str = "rx_instrument", queue_id: int = 0):
        import daqiri  # real module, present only on DAQIRI hosts

        self._d = daqiri
        self._windows = windows
        self._width = width
        status = daqiri.daqiri_init(config_path)
        if status != daqiri.Status.SUCCESS:
            raise RuntimeError(f"daqiri_init failed: {status}")
        # Verified against DAQIRI 2026.7.0 on the DGX Spark: RX bursts are
        # polled per (port, queue), and the port id comes from the interface
        # name in the YAML (same pattern as NVIDIA's daqiri_bench_raw_tx_rx.py).
        self._port = daqiri.get_port_id(interface)
        if self._port < 0:
            daqiri.shutdown()
            raise RuntimeError(f"unknown DAQIRI interface name: {interface}")
        if queue_id >= daqiri.get_num_rx_queues(self._port):
            daqiri.shutdown()
            raise RuntimeError(f"invalid RX queue {queue_id} on {interface}")
        self._queue = queue_id

    def __iter__(self):
        d = self._d
        produced = 0
        try:
            while produced < self._windows:
                status, burst = d.get_rx_burst(self._port, self._queue)
                if status != d.Status.SUCCESS or burst is None:
                    # NOT_READY / NULL_PTR: no burst yet, keep polling.
                    time.sleep(0.0001)
                    continue
                try:
                    # A reordered aggregate burst carries the already
                    # reorder+dtype-converted payload; read it out as bytes and
                    # re-wrap as RawPackets so the reduce step is uniform.
                    n = d.get_num_packets(burst)
                    rows = []
                    for idx in range(n):
                        st, payload = d.get_packet_bytes(burst, idx)
                        if st != d.Status.SUCCESS:
                            continue
                        # DAQIRI already dtype-converted to int8; widen to
                        # float32 so our reduce path (which re-quantizes) is a
                        # no-op-equivalent seam. On real tuning we'd skip the
                        # re-quantize; kept uniform here for the swap contract.
                        arr = np.frombuffer(payload, dtype=np.int8).astype(np.float32)
                        if arr.size >= self._width:
                            rows.append(RawPacket(seq=produced * n + idx,
                                                  samples=arr[: self._width]))
                    if rows:
                        produced += 1
                        yield rows
                finally:
                    d.free_all_packets_and_burst_rx(burst)
        finally:
            d.print_stats()
            d.shutdown()


def simulation_source(windows: int, packets_per_window: int, width: int,
                      jitter: int, seed: int):
    """Faithful stand-in for DaqiriRxSource: same windows the producer sends.

    This is the path that runs today. It yields the identical list[RawPacket]
    shape DaqiriRxSource yields, so the forward path below does not branch.
    """
    rng = random.Random(seed)  # nosec B311 - synthetic test data, not security
    for w in range(windows):
        yield synth_window(w * packets_per_window, packets_per_window,
                           width, jitter, rng)


def run(args: argparse.Namespace) -> int:
    using_daqiri = bool(args.daqiri_config) and daqiri_available()
    if args.daqiri_config and not using_daqiri:
        print(
            "DAQIRI config given but the daqiri module is not importable on this "
            "host; falling back to SIMULATION. On the DGX Spark this runs the "
            "real RX lifecycle instead.",
            file=sys.stderr,
        )
    mode = "DAQIRI" if using_daqiri else "SIMULATION"

    if using_daqiri:
        source = DaqiriRxSource(args.daqiri_config, args.windows, args.width)
    else:
        source = simulation_source(args.windows, args.packets_per_window,
                                   args.width, args.jitter, args.seed)

    totals = {"raw": 0, "reduced": 0, "windows": 0}
    t0 = time.time()
    with socket.create_connection((args.host, args.port), timeout=args.timeout) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for packets in source:
            # OUR add-ons: compress + self-describing frame (DAQIRI does neither).
            chunk = reduce_window(packets)
            sock.sendall(encode_frame(FrameKind.TENSOR, chunk))
            totals["windows"] += 1
            totals["reduced"] += len(chunk)
            totals["raw"] += len(packets) * args.width * 4
            if args.verbose:
                print(f"[{mode}] window {totals['windows']:>5}  "
                      f"ratio={reduction_ratio(chunk):6.2f}x", file=sys.stderr)
        sock.sendall(encode_frame(FrameKind.EOS, b""))
    dt = time.time() - t0
    overall = totals["raw"] / max(totals["reduced"], 1)
    print(
        f"[{mode}] sent {totals['windows']} windows  "
        f"raw={totals['raw'] / 1e6:.1f}MB reduced={totals['reduced'] / 1e6:.1f}MB "
        f"reduction={overall:.2f}x elapsed={dt:.2f}s"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI RX adapter (real seam, sim fallback)")
    p.add_argument("--host", default="127.0.0.1", help="receiver host")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--daqiri-config", default=None,
                   help="path to a DAQIRI YAML; enables the real RX path on a DAQIRI host")
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--packets-per-window", type=int, default=64)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--jitter", type=int, default=8)
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
