"""Compute-only ceiling of the FFT stage (no network): assemble + H2D + FFT + D2H.

Feeds the same _FftEngine the wire receiver uses with pre-built windows, so the
number is what the stage can absorb if receive were free. Compare it with the
100 Gb/s target: 100e9 / 8 / (ppw * (8 + 4 * width)) windows/s (~190k for 32 x 512).

    python -m bench.fft_stage_bench --batches 8 64 256 --seconds 3 --out fft_stage.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from bench.pipeline_wire import _FftEngine, _pick_fft_device
from instrument.udp_emitter import DGRAM_HEADER


def bench(device: str, batch: int, ppw: int, width: int, seconds: float, seed: int = 7) -> dict:
    eng = _FftEngine(device, batch, ppw, width)
    rng = np.random.default_rng(seed)
    rows = [{k: rng.standard_normal(width).astype(np.float32) for k in range(ppw)}
            for _ in range(batch)]
    for _ in range(3):  # warm up (CUDA context, cuFFT plan)
        for i, r in enumerate(rows):
            eng.assemble(i, r)
        eng.run(batch)
    eng.t = {k: 0.0 for k in eng.t}
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for i, r in enumerate(rows):
            eng.assemble(i, r)
        eng.run(batch)
        n += batch
    span = time.perf_counter() - t0
    wire_window_bytes = ppw * (DGRAM_HEADER.size + 4 * width)
    return {"device": device, "batch": batch, "image_shape": [ppw, width], "windows": n,
            "seconds": round(span, 3), "windows_per_s": round(n / span, 1),
            "wire_equiv_gbps": round(n * wire_window_bytes * 8 / span / 1e9, 3),
            "per_window_us": {k: round(v / n * 1e6, 3) for k, v in eng.t.items()},
            "windows_per_s_for_100gbps": round(100e9 / 8 / wire_window_bytes, 1)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fft-device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--batches", type=int, nargs="+", default=[8, 64, 256])
    p.add_argument("--ppw", type=int, default=32)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    device = _pick_fft_device(a.fft_device)
    rows = [bench(device, b, a.ppw, a.width, a.seconds) for b in a.batches]
    for r in rows:
        print(json.dumps(r))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
