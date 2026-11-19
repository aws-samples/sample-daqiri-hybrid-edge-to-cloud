"""Producer: synthetic instrument -> edge reduction -> WAN forward.

This stands in for the DGX Spark running DAQIRI. It generates synthetic,
deliberately out-of-order instrument packets (as a real detector feeding a NIC
would), reduces each window at the "edge" (edge.reduce), and forwards the
reduced frames over a plain TCP socket -- the WAN leg of the hybrid architecture.

When the Spark arrives, DAQIRI's socket backend replaces this process. The
receiver does not change: it still reads the same frames off the same socket.

Usage:
    python -m producer.producer --host 1.2.3.4 --port 9000 \
        --windows 100 --packets-per-window 64 --width 1024 --jitter 8
"""

from __future__ import annotations

import argparse
import random
import socket
import sys
import time

import numpy as np

# Allow running both as a module and as a script.
try:
    from edge.protocol import FrameKind, encode_frame
    from edge.reduce import RawPacket, reduce_window, reduction_ratio
except ModuleNotFoundError:  # pragma: no cover - script-path convenience
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.protocol import FrameKind, encode_frame
    from edge.reduce import RawPacket, reduce_window, reduction_ratio


def synth_window(
    start_seq: int, count: int, width: int, jitter: int, rng: random.Random
) -> list[RawPacket]:
    """Generate one window of `count` packets, shuffled within a `jitter` span.

    The signal is a sum of sinusoids plus noise -- compressible enough to show a
    realistic reduction ratio, noisy enough that quantization is lossy in a
    measurable way.
    """
    np_rng = np.random.default_rng(start_seq)
    t = np.linspace(0, 1, width, dtype=np.float32)
    packets = []
    for i in range(count):
        seq = start_seq + i
        phase = seq * 0.01
        row = (
            np.sin(2 * np.pi * 5 * t + phase)
            + 0.5 * np.sin(2 * np.pi * 13 * t)
            + 0.1 * np_rng.standard_normal(width).astype(np.float32)
        ).astype(np.float32)
        packets.append(RawPacket(seq=seq, samples=row))
    # Reorder within a bounded jitter window to mimic NIC/instrument reordering.
    _shuffle_bounded(packets, jitter, rng)
    return packets


def _shuffle_bounded(packets: list[RawPacket], jitter: int, rng: random.Random) -> None:
    """In-place bounded shuffle: each element moves at most `jitter` positions."""
    if jitter <= 0:
        return
    for i in range(len(packets)):
        j = min(len(packets) - 1, i + rng.randint(0, jitter))
        packets[i], packets[j] = packets[j], packets[i]


def run(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)  # nosec B311 - synthetic test data, not security
    totals = {"raw": 0, "reduced": 0, "windows": 0}
    t0 = time.time()
    with socket.create_connection((args.host, args.port), timeout=args.timeout) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for w in range(args.windows):
            packets = synth_window(
                w * args.packets_per_window,
                args.packets_per_window,
                args.width,
                args.jitter,
                rng,
            )
            chunk = reduce_window(packets)
            sock.sendall(encode_frame(FrameKind.TENSOR, chunk))
            totals["windows"] += 1
            totals["reduced"] += len(chunk)
            totals["raw"] += args.packets_per_window * args.width * 4  # float32
            if args.verbose and w % max(1, args.windows // 10) == 0:
                print(
                    f"window {w:>5}  ratio={reduction_ratio(chunk):6.2f}x",
                    file=sys.stderr,
                )
        sock.sendall(encode_frame(FrameKind.EOS, b""))
    dt = time.time() - t0
    overall = totals["raw"] / max(totals["reduced"], 1)
    mbps = (totals["raw"] / 1e6) / max(dt, 1e-6)
    print(
        f"sent {totals['windows']} windows  "
        f"raw={totals['raw'] / 1e6:.1f}MB  reduced={totals['reduced'] / 1e6:.1f}MB  "
        f"reduction={overall:.2f}x  edge_throughput={mbps:.1f}MB/s  elapsed={dt:.2f}s"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI hybrid PoC synthetic producer")
    p.add_argument("--host", default="127.0.0.1", help="receiver host")
    p.add_argument("--port", type=int, default=9000, help="receiver port")
    p.add_argument("--windows", type=int, default=50, help="number of windows to send")
    p.add_argument("--packets-per-window", type=int, default=64)
    p.add_argument("--width", type=int, default=1024, help="samples per packet")
    p.add_argument("--jitter", type=int, default=8, help="max reorder distance")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
