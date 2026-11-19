"""Instrument emulator -> DAQIRI over UDP (loopback only).

Sends each spectrum as ONE UDP datagram to the DAQIRI UDP server endpoint
(configs/daqiri_spark_udp.yaml). Spectra are synthetic (instrument/spectra.py)
and identical, for a given seed, to the edge loop's in-process simulation source.

Datagram layout (2056 bytes for width 512):

    seq    uint32 big-endian   global spectrum sequence number
    window uint32 big-endian   window index (32 spectra per window)
    data   float32 x width     little-endian samples

Ground truth is NOT on the data path. The emitter writes it to a side file
(--labels-out) that the edge reads only to score itself and to fill
``ground_truth_for_scoring`` on escalations.

Binds and sends to 127.0.0.1 only. A non-loopback address is refused.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import struct
import sys
import time

import numpy as np

try:
    from instrument.spectra import closed_loop_labels, emit_closed_loop_run
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from instrument.spectra import closed_loop_labels, emit_closed_loop_run

DGRAM_HEADER = struct.Struct(">II")  # seq, window


def encode_datagram(seq: int, window: int, samples: np.ndarray) -> bytes:
    return DGRAM_HEADER.pack(seq, window) + np.asarray(samples, dtype="<f4").tobytes()


def decode_datagram(data: bytes, width: int) -> tuple[int, int, np.ndarray]:
    need = DGRAM_HEADER.size + 4 * width
    if len(data) < need:
        raise ValueError(f"datagram {len(data)} bytes < {need}")
    seq, window = DGRAM_HEADER.unpack_from(data, 0)
    samples = np.frombuffer(data, dtype="<f4", count=width, offset=DGRAM_HEADER.size)
    return seq, window, samples.astype(np.float32)


def _require_loopback(host: str) -> None:
    if not ipaddress.ip_address(host).is_loopback:
        raise SystemExit(f"refusing non-loopback address {host}; the emulator is loopback-only")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Synthetic instrument -> DAQIRI UDP (loopback)")
    p.add_argument("--dst", default="127.0.0.1:5001", help="DAQIRI udp_server local_addr")
    p.add_argument("--src", default="127.0.0.1:5002", help="must match DAQIRI remote_addr")
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--packets-per-window", type=int, default=None,
                   help="spectra per window (default: dataset spec, 32)")
    p.add_argument("--width", type=int, default=None,
                   help="spectrum bins (default: dataset spec, 512)")
    p.add_argument("--dataset-spec", default=None,
                   help="JSON dataset spec (instrument/dataset_spec.py); default: shipped emulator")
    p.add_argument("--novel-fraction", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--window-gap-ms", type=float, default=2.0, help="pacing between windows")
    p.add_argument("--labels-out", required=True, help="ground-truth side file (scoring only)")
    p.add_argument("--wait-for-file", default=None,
                   help="block until this file exists (the edge's DAQIRI-ready marker)")
    p.add_argument("--wait-timeout", type=float, default=60.0)
    p.add_argument("--labels-only", action="store_true",
                   help="write the ground-truth side file and exit (edge reads it first)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    dst_host, dst_port = a.dst.rsplit(":", 1)
    src_host, src_port = a.src.rsplit(":", 1)
    _require_loopback(dst_host)
    _require_loopback(src_host)

    from instrument.dataset_spec import load_spec

    spec = load_spec(a.dataset_spec)
    a.width = a.width or spec.width
    a.packets_per_window = a.packets_per_window or spec.packets_per_window
    kw = ({"known_classes": spec.known_ids, "novel_class": spec.novel_class}
          if a.dataset_spec else {})
    labels = closed_loop_labels(a.windows, a.novel_fraction, a.seed, **kw)
    with open(a.labels_out, "w") as f:
        json.dump({"seed": a.seed, "novel_fraction": a.novel_fraction,
                   "packets_per_window": a.packets_per_window, "width": a.width,
                   "labels": labels, "note": "synthetic spectra; ground truth for scoring only"}, f)

    if a.labels_only:
        return 0
    if a.wait_for_file:
        deadline = time.time() + a.wait_timeout
        while not os.path.exists(a.wait_for_file):
            if time.time() > deadline:
                print(f"timed out waiting for {a.wait_for_file}", file=sys.stderr)
                return 2
            time.sleep(0.05)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((src_host, int(src_port)))
    sent = 0
    t0 = time.time()
    for w, (packets, _label) in enumerate(emit_closed_loop_run(
            a.windows, a.packets_per_window, a.width, seed=a.seed,
            novel_fraction=a.novel_fraction,
            **({**kw, "signatures": spec.all_signatures} if a.dataset_spec else {}))):
        for p in packets:
            sock.sendto(encode_datagram(p.seq, w, p.samples), (dst_host, int(dst_port)))
            sent += 1
        if a.window_gap_ms > 0:
            time.sleep(a.window_gap_ms / 1000.0)
    sock.close()
    dt = time.time() - t0
    print(json.dumps({"emitter_sent_datagrams": sent, "windows": a.windows,
                      "datagram_bytes": DGRAM_HEADER.size + 4 * a.width,
                      "elapsed_s": round(dt, 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
