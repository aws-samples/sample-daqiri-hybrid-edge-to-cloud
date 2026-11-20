"""Rich renderables for the presenter: pipeline strip, window grid, tables."""

from __future__ import annotations

from rich import box
from rich.console import Group
from rich.table import Table
from rich.text import Text

from demo.presenter import theme as T
from demo.presenter.model import GATE_LABEL, Cycle, EdgeRun

STAGES = ["Registry", "DAQIRI", "Triage", "WAN", "Outer loop", "Run 2"]
SPARK_CHARS = "▁▂▃▄▅▆▇█"


# ---------------------------------------------------------------------------
# pipeline strip
# ---------------------------------------------------------------------------

def pipeline(active: set[int], done_upto: int, running: bool, tick: int) -> Text:
    """Registry > DAQIRI > ... with the active stages lit and flow arrows animated."""
    t = Text(justify="center")
    for i, name in enumerate(STAGES):
        if i in active:
            style = f"bold {T.INK_DEEP} on {T.ORANGE}"
        elif i <= done_upto:
            style = f"bold {T.WHITE} on {T.INK_LIGHT}"
        else:
            style = f"{T.MUTED} on {T.INK}"
        t.append(f"  {name}  ", style=style)
        if i < len(STAGES) - 1:
            if running and (i in active or i + 1 in active):
                frames = ["›  ", " › ", "  ›"]
                t.append(f" {frames[tick % 3]} ", style=f"bold {T.ORANGE}")
            else:
                t.append("  >  ", style=T.ORANGE if i < done_upto else T.INK_LIGHT)
    return t


# ---------------------------------------------------------------------------
# big numbers
# ---------------------------------------------------------------------------

_FONT = {
    "0": ["███", "█ █", "█ █", "█ █", "███"],
    "1": [" █ ", "██ ", " █ ", " █ ", "███"],
    "2": ["███", "  █", "███", "█  ", "███"],
    "3": ["███", "  █", " ██", "  █", "███"],
    "4": ["█ █", "█ █", "███", "  █", "  █"],
    "5": ["███", "█  ", "███", "  █", "███"],
    "6": ["███", "█  ", "███", "█ █", "███"],
    "7": ["███", "  █", "  █", "  █", "  █"],
    "8": ["███", "█ █", "███", "█ █", "███"],
    "9": ["███", "█ █", "███", "  █", "███"],
    "%": ["█  █", "  █ ", " █  ", "█   ", "█  █"],
    "→": ["     ", "  █  ", "█████", "  █  ", "     "],
    ".": [" ", " ", " ", " ", "█"],
    " ": ["  "] * 5,
}


def big(text: str, style: str) -> Text:
    """Five-row block digits, legible on a screen share."""
    rows = [""] * 5
    for ch in text:
        glyph = _FONT.get(ch, [" " + ch + " "] * 5)
        for k in range(5):
            rows[k] += glyph[k] + "  "
    return Text("\n".join(rows), style=style)


# ---------------------------------------------------------------------------
# window grid + counters
# ---------------------------------------------------------------------------

def grid(run: EdgeRun | None, revealed: int, per_row: int = 10) -> Text:
    t = Text()
    rows = run.rows if run else []
    n = len(rows) or 40
    for i in range(n):
        if i and i % per_row == 0:
            t.append("\n")
        r = rows[i] if i < len(rows) else None
        if r is None or i >= revealed:
            t.append(f" {i:02d} ", style=f"{T.MUTED} on {T.INK_LIGHT}")
        elif r.decision == "escalated":
            t.append(f" {i:02d} ", style=f"bold {T.INK_DEEP} on {T.ORANGE}")
        else:
            t.append(f" {i:02d} ", style=f"bold {T.INK_DEEP} on {T.EMERALD}")
        t.append(" ")
    return t


def grid_legend() -> Text:
    t = Text()
    t.append("    ", style=f"on {T.EMERALD}")
    t.append(" decided at the edge   ", style=T.MUTED)
    t.append("    ", style=f"on {T.ORANGE}")
    t.append(" escalated to the cloud   ", style=T.MUTED)
    t.append("    ", style=f"on {T.INK_LIGHT}")
    t.append(" not yet decided", style=T.MUTED)
    return t


def sparkline(values: list[float], width: int = 40) -> Text:
    if not values:
        return Text("")
    vals = values[-width:]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return Text("".join(SPARK_CHARS[int((v - lo) / span * (len(SPARK_CHARS) - 1))]
                        for v in vals))


def counters(run: EdgeRun | None, revealed: int, status: str) -> Table:
    tab = Table.grid(padding=(0, 2))
    tab.add_column(style=T.MUTED, justify="right")
    tab.add_column()
    if run is None:
        tab.add_row("windows", T.num("no data", "sim"))
        return tab
    shown = run.rows[:revealed]
    esc = sum(r.decision == "escalated" for r in shown)
    loc = len(shown) - esc
    rate = (esc / len(shown)) if shown else 0.0
    tab.add_row("windows", Text.assemble(T.num(f"{len(shown)}", status),
                                         (f" of {run.windows}", T.MUTED)))
    tab.add_row("decided at edge", T.num(loc, status))
    tab.add_row("escalated", Text(str(esc), style=f"bold {T.ORANGE}"))
    tab.add_row("escalation rate", T.num(f"{100 * rate:.0f}%", status))
    lat = [r.latency_ms for r in shown if r.latency_ms is not None]
    L = run.latency()
    if lat:
        sl = sparkline(lat)
        sl.stylize(T.color(status))
        sl.append(f"  last {lat[-1]:.3f} ms", style=T.MUTED)
        tab.add_row("gate latency", sl)
    if revealed >= len(run.rows) and L:
        tab.add_row("latency p50 / p95", T.num(f"{L.get('p50')} / {L.get('p95')} ms", status))
    rx = run.rx()
    if rx and revealed >= len(run.rows):
        exp = run.windows * 32
        tab.add_row("DAQIRI datagrams", T.num(
            f"{rx['packets']} of {exp}, {max(0, exp - rx['packets'])} dropped", status))
    return tab


def edge_block(run: EdgeRun | None, revealed: int, status: str, title: str,
               per_row: int = 10) -> Group:
    head = Text()
    head.append(title, style=f"bold {T.WHITE}")
    if run:
        head.append(f"   run {run.run_id}   model {run.model_id()}", style=T.MUTED)
    body = Table.grid(padding=(0, 3))
    body.add_column()
    body.add_column()
    body.add_row(grid(run, revealed, per_row), counters(run, revealed, status))
    parts = [head, Text(""), body]
    if run and revealed >= len(run.rows):
        parts.append(Text(f"source: {run.rows_source}", style=f"italic {T.MUTED}"))
    return Group(*parts)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

# Redaction: the snapshot carries serial_number, assettag, id and
# _graph_vertex_id. The presenter shows ONLY these instrument fields.
SAFE_INSTRUMENT_FIELDS = ("name", "common_name", "room", "instrument_class")


def safe_instrument(inst: dict) -> dict:
    return {k: inst.get(k) for k in SAFE_INSTRUMENT_FIELDS}


def registry_view(spec: dict, ranking, overlay: dict) -> Group:
    req = Text()
    req.append("Request  ", style=T.MUTED)
    req.append(spec["intent"]["text"], style=f"bold {T.WHITE}")
    facets = Text("Facets   ", style=T.MUTED)
    facets.append(", ".join(f"{k} = {v}" for k, v in spec["intent"]["facets"].items()),
                  style=T.WHITE)

    rank = Table(box=box.SIMPLE_HEAD, header_style=f"bold {T.ORANGE}", expand=True,
                 title="Ranking from the Instrument Registry graph snapshot", title_style=f"bold {T.WHITE}",
                 title_justify="left")
    rank.add_column("#", width=3)
    rank.add_column("Instrument")
    rank.add_column("Class", max_width=26, no_wrap=True, overflow="ellipsis")
    rank.add_column("Lab", width=6)
    rank.add_column("Score", justify="right", width=7)
    rank.add_column("Note")
    n = 0
    for c in ranking:
        i = safe_instrument(c.instrument)
        klass = Text(str(i["instrument_class"] or ""), style=T.MUTED, overflow="ellipsis",
                     no_wrap=True)
        if c.excluded:
            rank.add_row("-", Text(str(i["name"]), style=T.MUTED), klass, str(i["room"] or ""),
                         "", Text(f"excluded: {c.excluded}", style=T.MUTED))
            continue
        n += 1
        note = (f"+{c.bonus:.1f} {safe_instrument(c.daq)['name']} in the same lab"
                if c.daq else "")
        rank.add_row(str(n), Text(str(i["name"]), style=f"bold {T.WHITE}" if n == 1
                                  else T.WHITE), klass, str(i["room"] or ""),
                     T.num(f"{c.score:.2f}", "measured"), note)

    top = next(c for c in ranking if not c.excluded)
    ev = Table(box=box.SIMPLE_HEAD, header_style=f"bold {T.ORANGE}", expand=True,
               title=f"Why {top.name}: the graph edges that matched",
               title_style=f"bold {T.WHITE}", title_justify="left")
    ev.add_column("Confidence", width=11)
    ev.add_column("Source", width=16)
    ev.add_column("Capability")
    ev.add_column("Facets hit")
    for m in top.matches:
        ev.add_row(T.num(f"{m['confidence']:.2f}", "measured"), str(m["source"]),
                   m["capability"], ", ".join(m["facets"]))

    gap = Text()
    unmet = spec["intent"]["facets_unmet_by_graph"]
    if unmet:
        gap.append(" LATENCY GAP ", style=f"bold {T.INK_DEEP} on {T.AMBER}")
        gap.append(f"  No capability in the graph covers: {', '.join(unmet)}. "
                   "That is the hole DAQIRI fills.", style=T.WHITE)

    ov = Table.grid(padding=(0, 2))
    ov.add_column(style=T.MUTED, justify="right")
    ov.add_column()
    ov.add_row("capability", Text(overlay["capability"], style=f"bold {T.WHITE}"))
    ov.add_row("confidence", Text.assemble(T.num(overlay["confidence_tier"], "inferred"),
                                           ("   source ", T.MUTED),
                                           (overlay["source"], T.AMBER)))
    ov.add_row("edge node", Text(overlay["edge_node"]))
    ov.add_row("tap point", Text(overlay["tap_point"]))
    ov.add_row("ingest", T.num(overlay["ingest_rate_est"], "estimate"))
    ov.add_row("WAN", T.num(overlay["wan_rate_est"], "estimate"))
    ov.add_row("written to graph", T.num("no, computed locally", "inferred"))
    ovt = Text(" DAQIRI OVERLAY (proposed, amber = inferred) ",
               style=f"bold {T.INK_DEEP} on {T.AMBER}")
    return Group(req, facets, Text(""), rank, ev, gap, Text(""), ovt, ov)


# ---------------------------------------------------------------------------
# escalations + outer loop
# ---------------------------------------------------------------------------

def escalations_view(runs: dict[str, EdgeRun], status: str) -> Group:
    parts = []
    for gate, run in runs.items():
        if run is None:
            parts.append(Text(f"{GATE_LABEL[gate]}: no run data", style=T.RED))
            continue
        esc = [r for r in run.rows if r.decision == "escalated"]
        if not any(r.reason or r.predicted is not None for r in esc):
            head = Text(f"{GATE_LABEL[gate]}: {len(esc)} of {run.windows} windows escalated",
                        style=f"bold {T.WHITE}")
            ws = Text("windows  ", style=T.MUTED)
            for r in esc:
                ws.append(f" {r.window:02d} ", style=f"bold {T.INK_DEEP} on {T.ORANGE}")
                ws.append(" ")
            parts += [head, Text(""), ws, Text("per-window reasons are in the decisions log on "
                                               "the Spark, not in the run summary",
                                               style=f"italic {T.MUTED}"), Text("")]
            continue
        tab = Table(box=box.SIMPLE_HEAD, header_style=f"bold {T.ORANGE}", expand=True,
                    title=f"{GATE_LABEL[gate]}: {len(esc)} of {run.windows} windows escalated",
                    title_style=f"bold {T.WHITE}", title_justify="left")
        tab.add_column("Window", width=8)
        tab.add_column("Edge reason")
        tab.add_column("Best guess")
        tab.add_column("Confidence")
        for r in esc[:12]:
            guess = r.predicted if r.predicted is not None else "not recorded"
            conf = (f"{r.confidence:.3f}" if isinstance(r.confidence, (int, float))
                    else "not recorded")
            if r.p_match is not None:
                conf += f"  P(match) {r.p_match:.3f}"
            tab.add_row(Text(f"{r.window:02d}", style=f"bold {T.ORANGE}"),
                        r.reason or "not recorded", str(guess), T.num(conf, status, False))
        if len(esc) > 12:
            tab.add_row("...", f"{len(esc) - 12} more", "", "")
        parts += [tab]
    return Group(*parts)


def outer_view(cycles: dict[str, Cycle], revealed: int, train_frac: float) -> Group:
    parts = []
    seen = set()
    for gate, c in cycles.items():
        if c is None:
            parts.append(Text(f"{GATE_LABEL.get(gate, gate)}: outer loop produced no data",
                              style=T.RED))
            continue
        if id(c) in seen:
            continue
        seen.add(id(c))
        st = c.status
        head = Text()
        head.append(f"Cycle {c.cycle_id}", style=f"bold {T.WHITE}")
        head.append(f"   escalations from {c.gate}   reasoner ", style=T.MUTED)
        reasoner = c.reasoner_source or "?"
        head.append(reasoner, style=T.RED if reasoner == "fallback" else T.EMERALD)
        parts.append(head)

        n = c.scored or c.escalations or 0
        bar = Text("verdicts  ", style=T.MUTED)
        for i in range(n):
            bar.append("■ " if i < revealed else "□ ",
                       style=T.color(st) if i < revealed else T.INK_LIGHT)
        if revealed >= n and c.correct is not None:
            bar.append(f"  {c.correct} of {c.scored} correct against ground truth",
                       style=f"bold {T.color(st)}")
        parts.append(bar)
        if revealed >= n:
            if c.novel_recall is not None:
                parts.append(Text.assemble(("          novel recall ", T.MUTED),
                                           T.num(c.novel_recall, st),
                                           ("   precision ", T.MUTED),
                                           T.num(c.novel_precision, st)))
            ex = c.example
            if ex:
                line = Text("example   ", style=T.MUTED)
                line.append(f"window {ex.get('window')}: peaks at "
                            f"{', '.join(str(p) for p in ex.get('peaks') or [])}", style=T.WHITE)
                if ex.get("true_peaks"):
                    line.append(f"  (true {', '.join(str(p) for p in ex['true_peaks'])})",
                                style=T.MUTED)
                line.append(f"  novel {ex.get('is_novel')}  ", style=T.WHITE)
                line.append(str(ex.get("action")), style=f"bold {T.ORANGE}")
                parts.append(line)
                if ex.get("note"):
                    parts.append(Text(f"          {ex['note']}", style=f"italic {T.MUTED}"))
            else:
                parts.append(Text("example   per-verdict detail for this cycle is in S3 "
                                  "(verdicts.json), not in the repo", style=T.MUTED))
        # retrain bar
        w = 30
        filled = int(w * max(0.0, min(1.0, train_frac))) if revealed >= n else 0
        tb = Text("retrain   ", style=T.MUTED)
        tb.append("█" * filled, style=T.ORANGE)
        tb.append("░" * (w - filled), style=T.INK_LIGHT)
        if filled == w:
            dev = c.device or "?"
            if dev == "cuda" and c.status == "measured":
                dev = "cuda (A10G)"
            tb.append("  ")
            tb.append(f"{c.train_seconds} s on {dev}", style=f"bold {T.color(st)}")
            if c.epochs:
                tb.append(f", {c.epochs} epochs", style=T.MUTED)
            if c.test_accuracy is not None:
                tb.append("   held-out accuracy ", style=T.MUTED)
                tb.append(f"{c.test_accuracy}", style=f"bold {T.color(st)}")
                if c.test_n:
                    tb.append(f" on {c.test_n} samples", style=T.MUTED)
        parts.append(tb)
        if filled == w:
            sha = Text("bundle    ", style=T.MUTED)
            sha.append(f"{c.bundle_model_id}  ", style=T.WHITE)
            sha.append(f"sha256 {c.bundle_sha}", style=f"{T.color(st)}")
            parts.append(sha)
            parts.append(Text(f"          {c.bundle_sha_source}", style=f"italic {T.MUTED}"))
        parts.append(Text(""))
    return Group(*parts)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

def before_after(r1: EdgeRun | None, r2: EdgeRun | None, status: str) -> Group:
    if not (r1 and r2):
        return Group(Text("Before/after needs both runs. One of them has no data.",
                          style=T.RED))
    a, b = f"{100 * r1.escalation_rate:.0f}%", f"{100 * r2.escalation_rate:.0f}%"
    nv1, nv2 = r1.novel(), r2.novel()
    head = Text(f"{GATE_LABEL[r1.gate]}: escalation rate", style=f"bold {T.WHITE}")
    nums = big(f"{a}→{b}", f"bold {T.color(status)}")
    sub = Text()
    sub.append("novel compound  ", style=T.MUTED)
    sub.append(f"run 1: {nv1.get('escalated', 0)} of {nv1.get('windows', 0)} escalated",
               style=T.ORANGE)
    sub.append("   >   ", style=T.MUTED)
    sub.append(f"run 2: {nv2.get('local_correct', 0)} of {nv2.get('windows', 0)} decided at "
               "the edge, correct", style=f"bold {T.color(status)}")
    plain = Text(f"{a} to {b}", style=f"bold {T.color(status)}")
    return Group(head, nums, plain, sub)


def _cell(v, status):
    return T.num(v if v is not None else "n/a", status, False)


def results_table(runs1: dict, runs2: dict, cycles: dict, status: str, mode_label: str) -> Table:
    tab = Table(box=box.HEAVY_HEAD, header_style=f"bold {T.ORANGE}", expand=True,
                border_style=T.INK_LIGHT, title=f"Before / after  ({mode_label})",
                title_style=f"bold {T.WHITE}")
    tab.add_column("Measure", style=T.WHITE, min_width=18)
    for gate in runs1:
        tab.add_column(f"{GATE_LABEL[gate]}\nrun 1 (before)")
        tab.add_column(f"{GATE_LABEL[gate]}\nrun 2 (after)")

    def row(label, fn):
        cells = []
        for gate in runs1:
            for run in (runs1.get(gate), runs2.get(gate)):
                try:
                    cells.append(_cell(fn(run) if run else None, status))
                except (KeyError, TypeError, ZeroDivisionError):
                    cells.append(_cell(None, status))
        tab.add_row(label, *cells)

    row("Edge model", lambda r: r.model_id())
    row("Run", lambda r: r.run_id)
    row("Windows local / escalated", lambda r: f"{r.local} / {r.escalated}")
    row("Escalation rate", lambda r: f"{100 * r.escalation_rate:.0f}%")
    row("Known classes 0 to 3 correct", lambda r: "{} of {}".format(*r.known()))
    row("Novel compound", lambda r: (f"{r.novel().get('escalated', 0)} escalated, "
                                     f"{r.novel().get('local_correct', 0)} correct at edge"))
    row("Gate latency p50 / p95", lambda r: f"{r.latency().get('p50')} / "
                                            f"{r.latency().get('p95')} ms")
    row("DAQIRI datagrams", lambda r: (f"{r.rx()['packets']} of {r.windows * 32}" if r.rx()
                                       else "simulation source, no DAQIRI"))
    return tab


def cycles_summary(cycles: dict) -> Table:
    t = Table.grid(padding=(0, 2))
    t.add_column(style=T.MUTED)
    t.add_column()
    seen = []
    for c in cycles.values():
        if c is None or any(c is x for x in seen):
            continue
        seen.append(c)
        t.add_row(f"outer loop {c.cycle_id}", T.num(
            f"verdicts {c.correct} of {c.scored} correct, reasoner {c.reasoner_source}, "
            f"retrain {c.train_seconds} s on {c.device}", c.status, False))
    return t
