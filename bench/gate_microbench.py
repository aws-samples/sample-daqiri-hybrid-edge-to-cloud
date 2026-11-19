"""Time the CNN gate alone (no network) per window, split by stage, at several batch sizes.

    python -m bench.gate_microbench --batches 1 8 32 --windows 2048
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:  # pragma: no cover
    sys.path.insert(0, HERE)

from edge import signature_library as sl  # noqa: E402
from edge.edge_loop import load_applied_gate  # noqa: E402
from instrument.spectra import emit_closed_loop_run  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--windows", type=int, default=2048)
    p.add_argument("--device", default=None)
    p.add_argument("--variants", nargs="+", default=["fp32"],
                   help="fp32, fp32-cudnn-bench, bf16, bf16-cudnn-bench")
    a = p.parse_args(argv)
    d = tempfile.mkdtemp(prefix="gmb_")
    b = sl.bootstrap_bundle(list(range(4)), width=512, seed=7)
    sl.write_current(d, b, sl.sha256_hex(b))
    gate = load_applied_gate(d, a.device, "cnn")
    pool = [np.stack([pk.samples for pk in packets]).astype(np.float32)
            for packets, _ in emit_closed_loop_run(64, 32, 512, seed=7, novel_fraction=0.25)]
    torch = gate._torch
    # fp32 reference decisions, one window at a time, for the equality check.
    ref = [gate.gate_window(w) for w in pool]
    res = {"device": gate.device, "cells": []}

    import copy

    models = {}

    def model_for(variant):
        """fp32 / bf16 (autocast) / bf16full (weights + activations bf16), optional compile."""
        if variant not in models:
            m = copy.deepcopy(gate.model)
            if "bf16full" in variant:
                m = m.to(torch.bfloat16)
            if "compile" in variant:
                m = torch.compile(m, mode="max-autotune-no-cudagraphs")
            models[variant] = m
        return models[variant]

    def cnn(x, variant):
        m = model_for(variant)
        with torch.no_grad():
            xt = torch.from_numpy(x).to(gate.device)
            if "bf16full" in variant:
                logits = m(xt.to(torch.bfloat16))
            elif variant.startswith("bf16"):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = m(xt)
            else:
                logits = m(xt)
            conf, pred = torch.softmax(logits.float(), dim=1).max(dim=1)
            if gate.device.startswith("cuda"):
                torch.cuda.synchronize()
            return conf.cpu().numpy(), pred.cpu().numpy()

    for variant in a.variants:
        amp = variant
        torch.backends.cudnn.benchmark = variant.endswith("cudnn-bench")
        # Warm-up at every timed batch size, so compilation and autotuning are not timed.
        for bs in sorted(set(a.batches) | {8}):
            for _ in range(3):
                cnn(np.concatenate([pool[i % 64] for i in range(bs)], axis=0), amp)
        # Decision equality against the fp32 reference (whole pool, batch 8).
        mism = 0
        for i in range(0, 64, 8):
            x = np.concatenate(pool[i:i + 8], axis=0)
            sim, _ = gate.library.max_similarity(x)
            conf, pred = cnn(x, amp)
            for j in range(8):
                d = gate._decide(sim[j * 32:(j + 1) * 32], conf[j * 32:(j + 1) * 32],
                                 pred[j * 32:(j + 1) * 32], 0.0)
                r = ref[i + j]
                mism += int((d["escalate"], d["predicted"]) != (r["escalate"], r["predicted"]))
        for bs in a.batches:
            wins = [pool[i % 64] for i in range(a.windows)]
            t_stack = t_sim = t_cnn = 0.0
            t0 = time.perf_counter()
            for i in range(0, len(wins), bs):
                c0 = time.perf_counter()
                x = np.concatenate(wins[i:i + bs], axis=0)
                c1 = time.perf_counter()
                gate.library.max_similarity(x)
                c2 = time.perf_counter()
                cnn(x, amp)
                c3 = time.perf_counter()
                t_stack += c1 - c0
                t_sim += c2 - c1
                t_cnn += c3 - c2
            total = time.perf_counter() - t0
            n = len(wins)
            res["cells"].append({"variant": variant, "batch": bs, "windows": n,
                                 "decision_mismatches_vs_fp32": mism,
                                 "windows_per_s": round(n / total, 1),
                                 "ms_per_window": {"concat": round(t_stack / n * 1e3, 4),
                                                   "library_cpu": round(t_sim / n * 1e3, 4),
                                                   "cnn_gpu": round(t_cnn / n * 1e3, 4),
                                                   "total": round(total / n * 1e3, 4)}})
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
