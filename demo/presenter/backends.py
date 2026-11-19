"""The three ways the presenter can run the loop.

  LiveBackend     real Spark + EC2 through demo/run_demo.py (LiveSession)
  OfflineBackend  everything in-process on the Mac (run_demo.OfflineSession)
  ReplayBackend   the recorded live run of 4 Nov 2026 (demo/presenter/recorded.py)

All three return the same normalized objects (model.EdgeRun, model.Cycle).
They print progress to stdout; the app captures it into the run log.
"""

from __future__ import annotations

import json
import os
import time

from demo import registry_match, run_demo
from demo.presenter import recorded
from demo.presenter.model import (Cycle, EdgeRun, cycle_from_summary, rows_from_counts,
                                  rows_from_decisions, stream_labels)


def make_cfg(gate: str = "cnn", offline: bool = False, dry_run: bool = False,
             runs_dir: str | None = None, results_root: str | None = None,
             windows: int = 40, epochs: int | None = None, ts: int | None = None):
    argv = ["--gate", gate, "--windows", str(windows)]
    if offline:
        argv.append("--offline")
    if dry_run:
        argv.append("--dry-run")
    if runs_dir:
        argv += ["--runs-dir", runs_dir]
    if results_root:
        argv += ["--results-root", results_root]
    if epochs:
        argv += ["--epochs", str(epochs)]
    if ts:
        argv += ["--ts", str(ts)]
    return run_demo.configure(run_demo.build_parser().parse_args(argv))


class Backend:
    mode = "?"
    label = "?"
    status = "measured"     # status color for the numbers this backend produces
    gate_note = ""

    def __init__(self, cfg):
        self.cfg = cfg

    def effective_gates(self, gates: list[str]) -> list[str]:
        return gates

    def preflight(self) -> list[str]:
        return []

    def registry(self, request: str, gate: str):
        spec, ranking, overlay = registry_match.build_run_spec(request, gate, ts=self.cfg.ts)
        path = registry_match.write_run_spec(spec, self.cfg.runs_dir)
        print(f"  run spec written: {path}")
        return spec, ranking, overlay, path

    def bootstrap(self) -> str | None:
        raise NotImplementedError

    def edge_run(self, gate: str, phase: int) -> EdgeRun | None:
        raise NotImplementedError

    def outer_loop(self, runs: dict[str, EdgeRun | None]) -> dict[str, Cycle | None]:
        raise NotImplementedError


class ReplayBackend(Backend):
    mode = "REPLAY"
    label = recorded.REPLAY_LABEL
    status = "measured"

    def __init__(self, cfg, pace: float = 1.0, source: str = "rehearsal"):
        super().__init__(cfg)
        self.pace = pace
        self.source = source
        where = ("scripts/demo.sh rehearsal, data/results/demo_1793797453 and _577"
                 if source == "rehearsal" else "first live loops, data/results/closed_loop_live")
        self.label = f"{recorded.REPLAY_LABEL} ({where})"

    def _wait(self, s: float) -> None:
        if self.pace > 0:
            time.sleep(s * self.pace)

    def preflight(self) -> list[str]:
        print(f"  replay source: {self.label}")
        lines = []
        for gate in ("cnn", "decider"):
            for phase in (1, 2):
                r = recorded.edge_run(gate, phase, self.source)
                lines.append(f"{r.run_id} ({gate}, run {phase}) loaded")
                print(f"  loaded {r.run_id}")
                self._wait(0.15)
        for gate in ("cnn", "decider"):
            c = recorded.cycle(gate, self.source)
            lines.append(f"{c.cycle_id} (outer loop after {gate}) loaded")
            print(f"  loaded {c.cycle_id}")
        return lines

    def bootstrap(self) -> str:
        print("  replay: v0 bootstrap was 3,072 curated spectra on the A10G")
        self._wait(0.8)
        return recorded.bootstrap_model_id("cnn", self.source)

    def edge_run(self, gate: str, phase: int) -> EdgeRun:
        r = recorded.edge_run(gate, phase, self.source)
        if gate == "decider":
            load = (r.summary.get("gate_thresholds") or {}).get("model_load_s")
            print(f"  replay: Decider model load took {load} s on the Spark (skipped here)")
        print(f"  replay: {r.run_id} on the DGX Spark, {r.windows} windows")
        self._wait(0.6)
        return r

    def outer_loop(self, runs):
        out = {}
        for gate in runs:
            c = recorded.cycle(gate, self.source)
            if c.example is None and gate == "cnn" and self.source != "first":
                first = recorded.cycle("cnn", "first")
                c.example = dict(first.example or {}, note=f"example verdict from the first "
                                 f"live loop, cycle {first.cycle_id}")
            print(f"  replay: cycle {c.cycle_id}, {c.escalations} escalations to Claude")
            self._wait(1.0)
            out[gate] = c
        return out


class OfflineBackend(Backend):
    mode = "OFFLINE"
    label = "Offline simulation on the Mac"
    status = "sim"
    gate_note = ("OFFLINE uses the CNN gate. Strands Decider 2B runs only on the Spark, "
                 "so a Decider choice falls back to CNN here.")

    def __init__(self, cfg):
        super().__init__(cfg)
        self.s = run_demo.OfflineSession(cfg)
        self.started = False

    def effective_gates(self, gates):
        return ["cnn"]

    def preflight(self) -> list[str]:
        if not self.started:
            port = self.s.start()
            self.started = True
        else:
            port = self.s.port
        return [f"in-process receiver on 127.0.0.1:{port}", "in-memory store (no S3)",
                "simulation source (no DAQIRI)", "labeled fallback reasoner (not Claude)"]

    def bootstrap(self) -> str:
        if not self.started:
            self.preflight()
        v0 = self.s.bootstrap()
        return v0["model"]["model_id"]

    def edge_run(self, gate: str, phase: int) -> EdgeRun:
        r1, r2 = run_demo.offline_run_ids(self.cfg)
        run_id = r1 if phase == 1 else r2
        run_demo.banner(4 if phase == 1 else 6, f"run {phase} ({run_id}, simulation source)")
        s = self.s.edge_run(run_id)
        print(f"  escalated {s['escalated']} of {s['windows']}")
        rows, src = None, ""
        try:
            with open(s["decisions_log"]) as f:
                rows = rows_from_decisions([json.loads(x) for x in f if x.strip()])
            src = f"per-window decisions log of {run_id}"
        except (OSError, KeyError, ValueError):
            rows = rows_from_counts(s, stream_labels(int(s["windows"]), self.cfg.seed))
            src = f"{run_id} per-class counts"
        return EdgeRun(gate="cnn", phase=phase, summary=s, rows=rows, rows_source=src,
                       status="sim")

    def outer_loop(self, runs):
        ids = [r.run_id for r in runs.values() if r is not None]
        c = self.s.outer_loop(ids)
        cyc = cycle_from_summary(c, "cnn", "sim", self.s.verdicts(c["cycle_id"]))
        if cyc:
            cyc.bundle_sha_source = "published pointer in the in-memory store"
            cyc.test_n = None
        return {g: cyc for g in runs}


class LiveBackend(Backend):
    mode = "LIVE"
    label = "Live: DGX Spark + EC2 g5.xlarge, us-west-2"
    status = "measured"

    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.seed != 7:  # the Decider gate (0.448) was scored on seed 7
            raise ValueError("LIVE runs the fixed seed 7 stream")
        self.s = run_demo.LiveSession(cfg)
        if cfg.dry_run:
            self.label = "LIVE dry run: prints every command, runs nothing remote"

    def preflight(self) -> list[str]:
        self.s.preflight()
        return [f"Mac SSM tunnel 127.0.0.1:{run_demo.MAC_TUNNEL_PORT} up",
                f"Spark reaches the cloud port 127.0.0.1:{run_demo.CLOUD_PORT}"]

    def bootstrap(self) -> str | None:
        out = self.s.bootstrap()
        last = run_demo.last_json(out or "", "model")
        mid = ((last or {}).get("model") or {}).get("model_id") or (
            "published (see log)" if out else None)
        if not self.cfg.dry_run:
            write_warmup(self.cfg, bootstrap=mid)
        return mid

    def edge_run(self, gate: str, phase: int) -> EdgeRun | None:
        r1, r2 = run_demo.run_ids_for(self.cfg, gate)
        run_id = r1 if phase == 1 else r2
        run_demo.banner(4 if phase == 1 else 6,
                        f"run {phase} on the DGX Spark ({run_id}, gate={gate})")
        s = self.s.edge_run(run_id, fresh=(phase == 1), gate=gate)
        if not s:
            return None
        recs = self.s.fetch_decisions(run_id)
        if recs:
            rows, src = rows_from_decisions(recs), f"per-window decisions log of {run_id}"
        else:
            rows = rows_from_counts(s, stream_labels(int(s["windows"]), self.cfg.seed))
            src = f"{run_id} per-class counts in stream order"
        return EdgeRun(gate=gate, phase=phase, summary=s, rows=rows, rows_source=src,
                       status="measured")

    def outer_loop(self, runs):
        ids = [r.run_id for r in runs.values() if r is not None]
        if not ids and not self.cfg.dry_run:
            return {g: None for g in runs}
        cycle_id = f"c{self.cfg.ts}-demo"
        c = self.s.outer_loop(ids or [run_demo.run_ids_for(self.cfg, g)[0] for g in runs],
                              cycle_id)
        clear_warmup(self.cfg)  # latest is now v1: a warm-up v0 no longer applies
        verdicts = self.s.fetch_verdicts(cycle_id)
        cyc = cycle_from_summary(c, "+".join(runs), "measured", verdicts)
        return {g: cyc for g in runs}


# ---------------------------------------------------------------------------
# warm-up (run about 10 minutes before the meeting)
# ---------------------------------------------------------------------------

WARMUP_MAX_AGE_S = 45 * 60


def warmup_path(cfg) -> str:
    return os.path.join(cfg.results_root, "warmup.json")


def write_warmup(cfg, bootstrap: str | None = None, preflight_ok: bool = True) -> None:
    os.makedirs(cfg.results_root, exist_ok=True)
    with open(warmup_path(cfg), "w") as f:
        json.dump({"ts": time.time(), "preflight_ok": preflight_ok,
                   "v0_model_id": bootstrap}, f)


def clear_warmup(cfg) -> None:
    try:
        os.remove(warmup_path(cfg))
    except OSError:
        pass


def read_warmup(cfg) -> dict | None:
    """A recent warm-up v0, valid until an outer loop publishes over it."""
    try:
        with open(warmup_path(cfg)) as f:
            w = json.load(f)
    except (OSError, ValueError):
        return None
    if not w.get("v0_model_id") or time.time() - float(w.get("ts", 0)) > WARMUP_MAX_AGE_S:
        return None
    return w


def warmup(bootstrap: bool = False, dry_run: bool = False) -> int:
    """Preflight both tunnels and, optionally, publish a fresh v0 ahead of time.

    Prints what it did. Never touches the Spark beyond the read-only port probe.
    """
    cfg = make_cfg(dry_run=dry_run)
    s = run_demo.LiveSession(cfg)
    print("WARM-UP: checks the Mac SSM tunnel (127.0.0.1:19000) and that the Spark reaches "
          "the cloud port through the reverse tunnel.")
    try:
        s.preflight()
    except run_demo.StageError as exc:
        print(f"WARM-UP FAILED: {exc}")
        return 2
    if not bootstrap:
        print("WARM-UP OK. Tunnels are up. v0 was NOT bootstrapped (add --bootstrap).")
        return 0
    print("WARM-UP: publishing a fresh v0 bundle on EC2 now, so the live bootstrap step "
          "can be skipped. Valid for 45 minutes, or until an outer loop publishes v1.")
    s.resolve_bucket()
    out = s.bootstrap()
    last = run_demo.last_json(out or "", "model")
    mid = ((last or {}).get("model") or {}).get("model_id") or "published (see output)"
    if not dry_run:
        write_warmup(cfg, bootstrap=mid)
    print(f"WARM-UP OK. Tunnels up, v0 {mid} is the current model.")
    return 0


def make_backend(mode: str, gate: str = "cnn", dry_run: bool = False, pace: float = 1.0,
                 runs_dir: str | None = None, results_root: str | None = None,
                 windows: int = 40, epochs: int | None = None, ts: int | None = None,
                 replay_source: str = "rehearsal"):
    mode = mode.upper()
    cfg = make_cfg(gate, offline=(mode == "OFFLINE"), dry_run=(mode == "LIVE" and dry_run),
                   runs_dir=runs_dir, results_root=results_root, windows=windows,
                   epochs=epochs, ts=ts)
    if mode == "REPLAY":
        return ReplayBackend(cfg, pace, replay_source)
    if mode == "OFFLINE":
        return OfflineBackend(cfg)
    if mode == "LIVE":
        return LiveBackend(cfg)
    raise ValueError(mode)


__all__ = ["Backend", "LiveBackend", "OfflineBackend", "ReplayBackend", "make_backend",
           "make_cfg", "warmup", "read_warmup"]
