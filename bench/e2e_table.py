"""Build the end-to-end, per-stage benchmark table from committed result files.

Reads only files under data/results/ and prints a markdown table:

    Stage | Where it runs | CNN gate path | Decider 2B path | Source file

Rules: every number is read from a committed file. A value computed from
other measured values is labelled "derived" with its formula. A stage with
no committed measurement says "not measured". Nothing is estimated.

    python -m bench.e2e_table              # print the table
    python -m bench.e2e_table --root DIR   # read results from another checkout
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

NM = "not measured"
LOSS_FREE = 0.001  # loss fraction below 0.1%, as in the README


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _rel(root: str, path: str) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/")


def _one(root: str, pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(root, pattern)))
    if not hits:
        raise SystemExit(f"missing result file: {pattern}")
    return hits[0]


def _ms(x: float) -> str:
    return f"{x:g} ms"


def _p(lat: dict) -> str:
    return f"{lat['p50']:g} / {lat['p95']:g} ms"


# --------------------------------------------------------------------- loaders

def live_runs(root: str) -> dict:
    """Edge run summaries from the two live loops and the two demo runs."""
    d = os.path.join(root, "data/results")
    files = {
        "cnn": [_one(root, "data/results/closed_loop_live/r1-*_summary.json"),
                _one(root, "data/results/closed_loop_live/r2-*_summary.json"),
                os.path.join(d, "demo_1793797453/run1_summary.json"),
                os.path.join(d, "demo_1793797453/run2_summary.json")],
        "decider": [_one(root, "data/results/closed_loop_live/d1-*_summary.json"),
                    _one(root, "data/results/closed_loop_live/d2-*_summary.json"),
                    os.path.join(d, "demo_1793797577/run1_summary.json"),
                    os.path.join(d, "demo_1793797577/run2_summary.json")],
    }
    return {k: [(p, _load(p)) for p in v] for k, v in files.items()}


def wire_cells(root: str) -> dict:
    """Latest pipeline_wire sweep per cell name -> list of rows."""
    cells: dict[str, tuple[str, list]] = {}
    for path in sorted(glob.glob(os.path.join(root, "data/results/spark/pipeline_wire/*/results.jsonl"))):
        rows: dict[str, list] = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows.setdefault(r["cell"], []).append(r)
        for name, rs in rows.items():
            cells[name] = (path, rs)  # sorted by timestamp dir, so the latest wins
    return cells


def loopback_means(root: str) -> dict:
    """Mean rx Gb/s of the 3-repeat smoke runs, keyed by (backend, payload)."""
    out: dict = {}
    for path in sorted(glob.glob(os.path.join(root, "data/results/spark/wire_loopback/*-smoke/runs.csv"))):
        with open(path) as f:
            for row in csv.DictReader(f):
                out.setdefault((row["backend"], int(row["payload"])), (path, []))[1].append(
                    float(row["rx_gbps"]))
    return {k: (p, statistics.mean(v), len(v)) for k, (p, v) in out.items()}


def outer_loops(root: str) -> dict:
    """Retrain time per outer-loop cycle, for each gate path."""
    md_path = os.path.join(root, "data/results/closed_loop_live/RESULTS.md")
    with open(md_path) as f:
        md = f.read()
    m_cnn = re.search(r"Retrain device / time \| CUDA \(A10G\) / ([\d.]+) s", md)
    m_dec = re.search(r"A10G retrain ([\d.]+) s", md)
    if not (m_cnn and m_dec):
        raise SystemExit("retrain times not found in closed_loop_live/RESULTS.md")
    out = {"md": md_path, "cnn_live": float(m_cnn.group(1)), "decider_live": float(m_dec.group(1))}
    for key, run in (("cnn", "demo_1793797453"), ("decider", "demo_1793797577")):
        p = os.path.join(root, "data/results", run, "cycle_summary.json")
        out[key] = (p, _load(p))
    return out


# ----------------------------------------------------------------------- table

def _loss_free_top(rows: list) -> dict | None:
    ok = [r for r in rows if r["target_gbps"] > 0 and r["loss_fraction"] < LOSS_FREE
          and r["receiver"].get("windows_partial_evicted", 0) == 0]
    return max(ok, key=lambda r: r["target_gbps"]) if ok else None


def _wps(r: dict) -> float:
    rx = r["receiver"]
    return rx["windows_complete"] / rx["rx_span_s"]


def _busy(r: dict, *keys: str) -> float:
    b = r["receiver"]["busy_s"]
    for k in keys:
        if k in b:
            return b[k]
    raise KeyError(keys)


def build_rows(root: str) -> tuple[list[list[str]], dict[str, str]]:
    live = live_runs(root)
    cells = wire_cells(root)
    lb = loopback_means(root)
    ol = outer_loops(root)
    dec_bench_p = os.path.join(root, "data/results/decider_spark/decider_heldout_seed7_gate0448.json")
    dec_bench = _load(dec_bench_p)
    dec_load = [_load(p)["model_load_s"] for p in
                sorted(glob.glob(os.path.join(root, "data/results/decider_spark/decider_*.json")))]
    fgc_p = os.path.join(root, "data/results/spark/pipeline_wire/fast_gate_check.json")
    fgc = _load(fgc_p)

    sources: dict[str, str] = {}

    def rel(p: str) -> str:
        r = _rel(root, p) if os.path.isabs(p) else p
        return sources.setdefault(r, f"S{len(sources) + 1}")

    live_src = lambda k: ", ".join(rel(p) for p, _ in live[k])  # noqa: E731
    rows: list[list[str]] = []

    # 1. Transport ceiling (DAQIRI only, no pipeline)
    p_dpdk, dpdk, n1 = lb[("dpdk", 8000)]
    p_udp, udp, n2 = lb[("socket-udp", 8000)]
    t = (f"gate-independent: DPDK 8,000 B {dpdk:.2f} Gb/s (mean of {n1}); "
         f"socket UDP 8,000 B {udp:.2f} Gb/s (mean of {n2}, unpaced, lossy)")
    rows.append(["DAQIRI transport ceiling, no pipeline", "Edge, ConnectX-7 cable loopback",
                 t, "same (gate-independent)", f"{rel(p_dpdk)}, {rel(p_udp)}"])

    # 2. Ingest only
    p_ing, ing = cells["ingest"]
    top = _loss_free_top(ing)
    rows.append(["DAQIRI UDP RX + Python drain (ingest only)", "Edge, cable",
                 f"gate-independent: loss-free to {top['target_gbps']:g} Gb/s "
                 f"({top['receiver']['spectra_per_s']:,.0f} spectra/s); "
                 f"rx_decode busy {_busy(top, 'rx_decode'):g} s of {top['receiver']['rx_span_s']:g} s",
                 "same (gate-independent)", rel(p_ing)])

    # 3. Live loop RX
    def rx_cell(k: str) -> str:
        parts = []
        for p, s in live[k]:
            rx = s["daqiri_rx"]
            parts.append(f"{_lbl(p, s)} {rx['packets']} pkts, "
                         f"{rx['missing_windows']} missing windows, {rx['rx_elapsed_s']:g} s")
        return "; ".join(parts)
    rows.append(["DAQIRI RX drain, 1,280 datagrams (first to last packet)",
                 "Edge, loopback 127.0.0.1", rx_cell("cnn"),
                 rx_cell("decider") + " (gate-bound: DAQIRI buffers while the gate works)",
                 f"{live_src('cnn')}; {live_src('decider')}"])

    # 4. Receive + decode per window, cable
    p_base, base = cells["gate-cnn"]
    p_bat, bat = cells["gate-cnn-batch"]
    p_dec, dec = cells["gate-decider"]
    b_top, o_top, d_top = _loss_free_top(base), _loss_free_top(bat), _loss_free_top(dec)

    def per_win(r: dict, key: str, label: str, denom: str = "windows_complete") -> str:
        v = _busy(r, key)
        n = r["receiver"][denom]
        return (f"{v / n * 1000:.3f} ms/window at {r['target_gbps']:g} Gb/s "
                f"(derived: {label} busy {v:g} s / {n:,} {denom})")
    rows.append(["Window receive + decode + assembly", "Edge, cable",
                 f"baseline {per_win(b_top, 'rx_decode', 'rx_decode')}; "
                 f"optimized {per_win(o_top, 'rx_decode', 'rx_decode')}",
                 per_win(d_top, "rx_decode", "rx_decode"),
                 f"{rel(p_base)}, {rel(p_bat)}, {rel(p_dec)}"])

    # 5. Gate latency, live loop
    def lat_cell(k: str) -> str:
        return "; ".join(f"{_lbl(p, s)} {_p(s['gate_latency_ms'])}" for p, s in live[k])
    rows.append(["Gate latency per 32-spectrum window, p50 / p95 (live loop)", "Edge, GB10 CUDA",
                 lat_cell("cnn"), lat_cell("decider"), f"{live_src('cnn')}; {live_src('decider')}"])

    # 6. Gate latency, cable sweep and standalone bench
    rows.append(["Gate latency per window, p50 / p95 (cable, top loss-free rate)", "Edge, GB10 CUDA",
                 f"baseline fp32 {_p(b_top['receiver']['gate_latency_ms'])} at {b_top['target_gbps']:g} Gb/s; "
                 f"optimized bf16 batched {_p(o_top['receiver']['gate_latency_ms'])} at "
                 f"{o_top['target_gbps']:g} Gb/s (batch time / windows, mean batch "
                 f"{o_top['receiver']['gate_batch']['mean']:g})",
                 f"{_p(d_top['receiver']['gate_latency_ms'])} at {d_top['target_gbps']:g} Gb/s; "
                 f"standalone bench {_p(dec_bench['latency_ms'])}",
                 f"{rel(p_base)}, {rel(p_bat)}, {rel(p_dec)}, {rel(dec_bench_p)}"])

    # 7. Gate ratio
    cnn_p50 = statistics.median(s["gate_latency_ms"]["p50"] for _, s in live["cnn"])
    dec_p50 = statistics.median(s["gate_latency_ms"]["p50"] for _, s in live["decider"])
    rows.append(["Decider / CNN gate latency ratio (live loop)", "Edge",
                 "baseline (1x)", f"{dec_p50 / cnn_p50:.0f}x (derived: median p50 {dec_p50:g} / {cnn_p50:g} ms over 4 runs each)",
                 f"{live_src('cnn')}; {live_src('decider')}"])

    # 8. Warmup / model load
    wu = lambda k: ", ".join(f"{s['gate_latency_ms']['warmup_excluded_ms']:g}" for _, s in live[k])  # noqa: E731
    loads = [s["gate_thresholds"]["model_load_s"] for _, s in live["decider"]]
    fast_wu = ", ".join(f"{b['fast_warmup_ms']:g}" for b in fgc["bundles"])
    rows.append(["Gate load + first-call warmup", "Edge, GB10 CUDA",
                 f"warmup {wu('cnn')} ms (fp32); compiled bf16 warmup {fast_wu} ms; load time {NM}",
                 f"model load {', '.join(f'{x:g}' for x in loads)} s live, "
                 f"{min(dec_load):g} to {max(dec_load):g} s bench; warmup {wu('decider')} ms",
                 f"{live_src('cnn')}; {live_src('decider')}; {rel(fgc_p)}; {rel('data/results/decider_spark/decider_*.json')}"])

    # 9. Reduce
    rows.append(["Reduce escalated windows", "Edge, cable",
                 f"baseline {per_win(b_top, 'reduce', 'reduce', 'escalated')}; "
                 f"optimized {per_win(o_top, 'reduce', 'reduce', 'escalated')}",
                 per_win(d_top, "reduce", "reduce", "escalated"),
                 f"{rel(p_base)}, {rel(p_bat)}, {rel(p_dec)}"])

    # 10. Throughput
    def tput(r: dict, label: str) -> str:
        rx = r["receiver"]
        return (f"{label} loss-free to {r['target_gbps']:g} Gb/s, {_wps(r):,.1f} windows/s "
                f"(derived: {rx['windows_complete']:,} windows / {rx['rx_span_s']:g} s)")
    rows.append(["Edge decided throughput (receive + gate + reduce)", "Edge, cable",
                 f"{tput(b_top, 'baseline')}; {tput(o_top, 'optimized')}",
                 tput(d_top, "Decider") + f"; CNN optimized / Decider = {_wps(o_top) / _wps(d_top):.0f}x (derived)",
                 f"{rel(p_base)}, {rel(p_bat)}, {rel(p_dec)}"])

    # 11. Gate busy share
    def share(r: dict) -> str:
        g, span = _busy(r, "gate"), r["receiver"]["rx_span_s"]
        return f"{g:g} s of {span:g} s ({g / span:.0%}, derived; >100% means the gate ran past the RX span) at {r['target_gbps']:g} Gb/s"
    rows.append(["Gate share of edge thread time", "Edge, cable",
                 f"baseline {share(b_top)}; optimized {share(o_top)}", share(d_top),
                 f"{rel(p_base)}, {rel(p_bat)}, {rel(p_dec)}"])

    # 12. Live window loop wall time
    el = lambda k: "; ".join(f"{_lbl(p, s)} {s['elapsed_s']:g} s / {s['windows']} windows"  # noqa: E731
                             for p, s in live[k])
    rows.append(["Edge window loop wall time (RX wait + gate + reduce + escalation send)",
                 "Edge, loopback", el("cnn"), el("decider"), f"{live_src('cnn')}; {live_src('decider')}"])

    # 13-14. WAN and receiver
    esc = lambda k: ", ".join(str(s["escalated"]) for _, s in live[k])  # noqa: E731
    rows.append(["Escalation frames to receiver (bytes, seconds)", "Edge -> SSM tunnel -> EC2",
                 f"{NM} (escalations per run: {esc('cnn')})",
                 f"{NM} (escalations per run: {esc('decider')})", f"{live_src('cnn')}; {live_src('decider')}"])
    rows.append(["Receiver write to S3", "Cloud, EC2 receiver", NM, NM, "-"])

    # 15. Claude
    def verdict(k: str) -> str:
        c = ol[k][1]
        va = c["verdict_accuracy"]
        return (f"latency {NM}; {va['correct']} of {va['scored']} correct, "
                f"fallbacks {c['reasoner_fallback_count']}")
    rows.append(["Claude verdict per escalated window (Bedrock)", "Cloud, EC2 via VPC endpoint",
                 verdict("cnn"), verdict("decider"), f"{rel(ol['cnn'][0])}, {rel(ol['decider'][0])}"])
    rows.append(["Curation (verdicts -> labelled dataset)", "Cloud, EC2", NM, NM, "-"])

    # 16. Retrain
    def rt(k: str) -> str:
        c = ol[k][1]
        return (f"{ol[k + '_live']:g} s live cycle; {c['train_seconds']:g} s demo cycle "
                f"({c['epochs']} epochs, {c['device']})")
    rows.append(["Retrain CNN (both paths; Decider path uses it for library prototypes)",
                 "Cloud, EC2 A10G", rt("cnn"), rt("decider"),
                 f"{rel(ol['md'])}; "
                 f"{rel(ol['cnn'][0])}, {rel(ol['decider'][0])}"])
    rows.append(["Publish model bundle to S3", "Cloud, EC2", NM, NM, "-"])

    # 17. Pull-back
    pa = lambda k: ", ".join(f"{s['pull_first']['result']}/{s['model_reply']['result']}"  # noqa: E731
                             for _, s in live[k])
    rows.append(["Model pull-back + sha256 verify + apply", "Edge <- EC2",
                 f"time {NM}; pull at run start / request after run: {pa('cnn')}",
                 f"time {NM}; pull at run start / request after run: {pa('decider')}",
                 f"{live_src('cnn')}; {live_src('decider')}"])
    rows.append(["Whole loop wall clock (first escalation -> new model applied)", "Edge + cloud",
                 NM, NM, "-"])
    return rows, sources


def _lbl(path: str, s: dict) -> str:
    where = "live" if "closed_loop_live" in path else "demo"
    return f"{where} {s['run_id'].split('-')[0]}"


HEADER = ["Stage", "Where it runs", "CNN gate path", "Decider 2B path", "Source file"]


def render(rows: list[list[str]], sources: dict[str, str]) -> str:
    esc = lambda s: s.replace("|", "\\|")  # noqa: E731
    out = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    out += ["", "Sources:", ""]
    out += [f"- {tag}: `{path}`" for path, tag in sources.items()]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="repository root holding data/results/")
    a = ap.parse_args(argv)
    print(render(*build_rows(a.root)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
