"""Split CNN gate GPU time into host-to-device copy and forward pass (CUDA events).

    python -m bench.gate_split_bench --batch 32 --iters 200
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:  # pragma: no cover
    sys.path.insert(0, HERE)

from edge import signature_library as sl  # noqa: E402
from edge.edge_loop import load_applied_gate  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=32, help="windows per call")
    p.add_argument("--iters", type=int, default=200)
    a = p.parse_args(argv)
    d = tempfile.mkdtemp(prefix="gsb_")
    b = sl.bootstrap_bundle(list(range(4)), width=512, seed=7)
    sl.write_current(d, b, sl.sha256_hex(b))
    gate = load_applied_gate(d, "cuda", "cnn")
    torch = gate._torch
    n = a.batch * 32
    x_np = np.random.default_rng(0).standard_normal((n, 512)).astype(np.float32)
    x_pinned = torch.from_numpy(x_np).pin_memory()
    x_dev = x_pinned.to("cuda")
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    out = {"batch_windows": a.batch, "spectra": n}

    def timed(fn):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        s, e = ev(), ev()
        s.record()
        for _ in range(a.iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / a.iters / a.batch  # ms per window

    with torch.no_grad():
        out["copy_pageable_ms_per_window"] = round(timed(lambda: torch.from_numpy(x_np).to("cuda")), 4)
        out["copy_pinned_ms_per_window"] = round(timed(lambda: x_pinned.to("cuda", non_blocking=True)), 4)
        out["forward_fp32_ms_per_window"] = round(timed(lambda: gate.model(x_dev)), 4)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out["forward_bf16_ms_per_window"] = round(timed(lambda: gate.model(x_dev)), 4)
        # Per-layer forward time, fp32.
        layers = {}
        h = x_dev.unsqueeze(1)
        for i, m in enumerate(list(gate.model.features) + list(gate.model.head)):
            hin = h
            layers[f"{i}:{type(m).__name__}"] = round(timed(lambda m=m, hin=hin: m(hin)), 4)
            h = m(hin)
        out["forward_fp32_per_layer_ms_per_window"] = layers
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
