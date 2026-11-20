"""Chart: our edge pipeline over the cable against DAQIRI transport and instrument need.

Reads a bench/run_pipeline_wire.sh results.jsonl and writes a PNG. Every plotted
number comes from that file or from the committed DAQIRI transport results
(data/results/spark/wire_loopback/); the instrument band is a planning estimate.

    PYTHONPATH=.:pylibs python3 bench/plot_pipeline_wire.py \
        data/results/spark/pipeline_wire/<ts>/results.jsonl assets/images/pipeline-wire.png
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOSS_FREE = 1e-3  # at or below 0.1% loss counts as "loss-free" on the chart
# Transport ceilings measured with NVIDIA's harness on this Spark (wire_loopback/).
DAQIRI_UDP_4PAIR = 82.27   # unpaced, 12.7% loss
DAQIRI_TCP_4PAIR = 110.44  # loss-free
NVIDIA_UDP_PUBLISHED = 64.7  # NVIDIA single-host, paced, loss-free

SERIES = [("ingest", "Ingest only (DAQIRI UDP RX + Python drain)", "#232F3E", "o"),
          ("gate-cnn", "Edge path, CNN gate, one thread (baseline)", "#FF9900", "s"),
          ("gate-cnn-batch", "Edge path, CNN gate, one thread, batched compiled bf16", "#C7511F", "D"),
          ("gate-cnn-opt", "Edge path, CNN gate, two threads (GIL-bound, slower)", "#B0B7C0", "v"),
          ("gate-decider", "Edge path, Strands Decider 2B gate", "#8C4FFF", "^")]


def _y(r: dict) -> float:
    """Ingest: bytes delivered. Gate: bytes in windows the gate actually decided.

    Above the knee some datagrams arrive but their window never completes (others
    in it were dropped), so they never reach the gate; counting them would
    overstate the edge path.
    """
    x = r["receiver"]
    if x.get("mode") not in ("gate", "gate-opt", "gate-batch") or not x.get("rx_span_s"):
        return x["delivered_gbps"]
    bits = x["windows_complete"] * 32 * r["sender"]["datagram_bytes"] * 8
    return round(bits / x["rx_span_s"] / 1e9, 4)


def _loss(r: dict) -> float:
    """Ingest: datagrams lost. Gate: windows sent but never decided (dropped datagrams,
    evicted partial windows, or a full hand-off queue all count)."""
    x, s = r["receiver"], r["sender"]
    if x.get("mode") in ("gate", "gate-opt", "gate-batch") and s.get("windows_sent"):
        return max(0.0, 1 - x["windows_complete"] / s["windows_sent"])
    return r["loss_fraction"] or 0.0


def main(srcs: list[str], out: str) -> int:
    """Plot one or more results.jsonl files. For a cell measured in several files,
    the LAST file listed wins, so a newer sweep replaces older points."""
    by_key: dict[tuple, dict] = {}
    for src in srcs:
        for line in open(src):
            if line.strip():
                r = json.loads(line)
                by_key[(r["cell"], r["target_gbps"])] = r
    rows = list(by_key.values())
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=160)
    plt.rcParams["font.family"] = "Arial"
    for cell, label, color, marker in SERIES:
        pts = sorted(((r["sender"]["offered_gbps"], _y(r), _loss(r))
                      for r in rows if r["cell"] == cell), key=lambda p: p[0])
        if not pts:
            continue
        xs, ys, loss = zip(*pts)
        ax.plot(xs, ys, color=color, lw=1.6, label=label)
        for x, y, lf in pts:
            ax.scatter([x], [y], s=46, marker=marker, zorder=3,
                       facecolor=color if lf <= LOSS_FREE else "white", edgecolor=color, lw=1.4)
    lo, hi = 5e-4, 200
    ax.plot([lo, hi], [lo, hi], color="#9AA3AD", lw=1, ls=":", label="Delivered = offered")
    ax.axvspan(0.1, 1.0, color="#F2C14E", alpha=0.18, lw=0,
               label="Instrument stream, 0.1 to 1 Gb/s (planning estimate)")
    for y, text, ls in ((DAQIRI_TCP_4PAIR, "DAQIRI TCP transport, 4 pairs, this Spark: 110 Gb/s", "-"),
                        (DAQIRI_UDP_4PAIR, "DAQIRI UDP transport, 4 pairs, this Spark: 82 Gb/s (lossy)", "--"),
                        (NVIDIA_UDP_PUBLISHED, "NVIDIA published UDP, single host: 65 Gb/s", "-.")):
        ax.axhline(y, color="#2E7D5B", lw=1.1, ls=ls, label=text)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Offered rate over the cable, Gb/s (log)")
    ax.set_ylabel("Ingest: delivered. Gate: decided at the edge. Gb/s (log)")
    ax.set_title("Edge pipeline over ConnectX-7 loopback on a DGX Spark "
                 "(filled = under 0.1% of datagrams or windows lost)", fontsize=11)
    ax.grid(True, which="major", color="#E3E6EA", lw=0.8)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.text(0.01, 0.01, "Synthetic spectra, 2,056-byte datagrams, 32 per window. One receive queue, "
             "CPUs not isolated. 15 s per point. Source: data/results/spark/.", fontsize=7.5,
             color="#545B64")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: plot_pipeline_wire.py RESULTS.jsonl [RESULTS.jsonl ...] OUT.png")
    raise SystemExit(main(sys.argv[1:-1], sys.argv[-1]))
