"""Decision agreement: production EdgeGate fp32 vs fast (compiled, bf16, padded).

Runs both gates on the same windows (several seeds, the 4- and 5-class bootstrap
bundles) and counts any window whose decision (escalate, predicted class) differs.
CUDA only, since fast=True is a no-op on CPU.

    python -m bench.fast_gate_check --windows-per-seed 512 --seeds 7 11 13 17
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:  # pragma: no cover
    sys.path.insert(0, HERE)

from edge import signature_library as sl  # noqa: E402
from edge.edge_loop import EdgeGate  # noqa: E402
from instrument.spectra import emit_closed_loop_run  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--windows-per-seed", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13, 17])
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args(argv)
    out = {"bundles": []}
    for classes, label in ((list(range(4)), "v0 (4 known classes)"),
                           (list(range(5)), "v1 (4 known + novel)")):
        bundle = sl.bootstrap_bundle(classes, width=512, seed=0)
        ref = EdgeGate(bundle, device="cuda")
        fast = EdgeGate(bundle, device="cuda", fast=True, pad_batch=a.batch)
        n = mism = act = esc_ref = esc_fast = 0
        conf_diff = []
        for seed in a.seeds:
            wins = [np.stack([pk.samples for pk in packets]).astype(np.float32)
                    for packets, _ in emit_closed_loop_run(a.windows_per_seed, 32, 512, seed=seed,
                                                           novel_fraction=0.25)]
            for i in range(0, len(wins), a.batch):
                chunk = wins[i:i + a.batch]
                for r, f in zip(ref.gate_windows(chunk), fast.gate_windows(chunk)):
                    n += 1
                    esc_ref += int(r["escalate"])
                    esc_fast += int(f["escalate"])
                    mism += int((r["escalate"], r["predicted"]) != (f["escalate"], f["predicted"]))
                    # What the edge DOES: escalate or not, and the class it reports locally.
                    # An escalated window's class guess is not acted on (the cloud labels it).
                    act += int(r["escalate"] != f["escalate"]
                               or (not r["escalate"] and r["predicted"] != f["predicted"]))
                    conf_diff.append(abs(r["confidence"] - f["confidence"]))
        out["bundles"].append({"bundle": label, "windows": n,
                               "action_mismatches": act,
                               "raw_mismatches_incl_class_guess_on_escalated": mism,
                               "escalated_fp32": esc_ref, "escalated_fast": esc_fast,
                               "mean_confidence_abs_diff": round(float(np.mean(conf_diff)), 5),
                               "max_confidence_abs_diff": round(float(np.max(conf_diff)), 5),
                               "fast_warmup_ms": fast.warmup_ms})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
