"""Presenter TUI for the DAQIRI closed-loop demo (Textual).

The presenter drives every step. Nothing auto-advances.

    scripts/present.sh                  # pick LIVE / OFFLINE / REPLAY on the first screen
    scripts/present.sh --mode replay    # start straight in REPLAY
    scripts/present.sh --dry-run        # LIVE prints every command and runs nothing remote

Keys: Enter/Space advance, b back, c callouts, n notes, d deep dives,
r switch to REPLAY, q quit.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
import traceback

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Footer, Input, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from demo import registry_match, run_demo
from demo.presenter import backends, content, recorded, views
from demo.presenter import theme as T
from demo.presenter.backends import make_backend, read_warmup, warmup
from demo.presenter.model import GATE_LABEL

ORDER = ["mode", "preflight", "request", "registry", "gate", "bootstrap", "run1",
         "escalations", "outer", "run2", "results", "deepdives", "final"]
NEXT = {a: b for a, b in zip(ORDER, ORDER[1:])}
NEXT["final"] = "deepdives"
NEXT["warmup"] = "mode"
RUN_STEPS = {"warmup", "preflight", "registry", "bootstrap", "run1", "outer", "run2"}
DIVES = {k for k, _ in content.DIVE_OPTIONS if k != "final"}
STAGE_ACTIVE = {"warmup": {3}, "preflight": {3}, "request": {0}, "registry": {0}, "gate": {1, 2},
                "bootstrap": {4}, "run1": {1, 2}, "escalations": {3}, "outer": {4},
                "run2": {5}}
STAGE_DONE = {"mode": -1, "preflight": -1, "request": -1, "registry": 0, "gate": 0,
              "bootstrap": 0, "run1": 2, "escalations": 3, "outer": 4, "run2": 5}
TITLES = {
    "mode": "Choose how the demo runs",
    "warmup": "Warm-up: run about 10 minutes before the meeting",
    "preflight": "Preflight",
    "request": "Decision 1: what does the scientist want?",
    "registry": "Instrument Registry: match the request to an instrument",
    "gate": "Decision 2: which gate decides at the edge?",
    "bootstrap": "Bootstrap: publish model v0 and hand it to the edge",
    "run1": "Run 1 on the DGX Spark: model v0",
    "escalations": "Decision 3: the escalations",
    "outer": "Decision 4: the cloud outer loop",
    "run2": "Run 2 on the DGX Spark: the new bundle",
    "results": "The loop closed",
    "deepdives": "Decision 5: deep dives",
    "dive_daqiri": "Deep dive: DAQIRI on the DGX Spark",
    "dive_security": "Deep dive: the security path",
    "dive_learning": "Deep dive: two learning paths side by side",
    "dive_real": "Deep dive: what is real and what is synthetic",
    "dive_next": "Deep dive: next step",
    "final": "Final results",
}

CSS = f"""
Screen {{ background: {T.INK_DEEP}; color: {T.WHITE}; }}
#topbar {{ height: 1; background: {T.INK}; padding: 0 1; }}
#pipeline {{ height: 3; padding: 1 1 0 1; }}
#body {{ height: 1fr; }}
#stage {{ width: 2fr; border: round {T.INK_LIGHT}; background: {T.INK};
          padding: 0 1; border-title-color: {T.ORANGE}; border-title-style: bold; }}
#callout {{ width: 1fr; min-width: 38; height: 100%; border: round {T.ORANGE}; background: {T.INK};
            padding: 0 1; border-title-color: {T.ORANGE}; border-title-style: bold; }}
#notes {{ height: auto; max-height: 9; border: round {T.AMBER}; background: {T.INK};
          padding: 0 1; display: none; border-title-color: {T.AMBER}; }}
#choices {{ height: auto; max-height: 12; margin: 1 0; background: {T.INK_DEEP};
            border: tall {T.ORANGE}; }}
#choices > .option-list--option-highlighted {{ background: {T.ORANGE}; color: {T.INK_DEEP};
                                               text-style: bold; }}
#custom {{ margin: 0 0 1 0; border: tall {T.ORANGE}; background: {T.INK_DEEP}; }}
#log {{ height: 7; border: round {T.INK_LIGHT}; background: {T.INK_DEEP};
        border-title-color: {T.MUTED}; }}
#hint {{ height: 1; color: {T.MUTED}; }}
.hidden {{ display: none; }}
Footer {{ background: {T.INK}; }}
FooterKey .footer-key--key {{ background: {T.ORANGE}; color: {T.INK_DEEP}; }}
"""


class _Lines(io.TextIOBase):
    """stdout replacement that hands complete lines to a callback."""

    def __init__(self, cb):
        self.cb, self.buf = cb, ""

    def write(self, s: str) -> int:
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.cb(line)
        return len(s)

    def flush(self) -> None:
        if self.buf:
            self.cb(self.buf)
            self.buf = ""


class PresenterApp(App):
    CSS = CSS
    TITLE = "DAQIRI closed loop"
    BINDINGS = [
        Binding("enter", "advance", "Advance"),
        Binding("space", "advance", "Advance", show=False),
        Binding("b", "back", "Back"),
        Binding("c", "toggle_callout", "Callouts"),
        Binding("n", "toggle_notes", "Notes"),
        Binding("d", "deepdives", "Deep dives"),
        Binding("r", "replay", "Replay mode"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, mode: str | None = None, dry_run: bool = False, pace: float = 1.0,
                 runs_dir: str | None = None, results_root: str | None = None,
                 windows: int = 40, epochs: int | None = None, ts: int | None = None,
                 replay_source: str = "rehearsal"):
        super().__init__()
        self.opts = dict(dry_run=dry_run, pace=pace, runs_dir=runs_dir,
                         results_root=results_root, windows=windows, epochs=epochs, ts=ts,
                         replay_source=replay_source)
        self.warmup_choice: str | None = None
        self.boot_choice: str | None = None
        self.warm: dict | None = None
        self.step_started = 0.0
        self.start_mode = mode.upper() if mode else None
        self.pace = pace
        self.backend = None
        self.mode = None
        self.step = "mode"
        self.history: list[str] = []
        self.gate_choice = "cnn"
        self.gates = ["cnn"]
        self.request = registry_match.DEFAULT_REQUEST
        self.custom_mode = False
        self.reset_results()
        self.busy = False
        self.gen = 0
        self.errors: dict[str, str] = {}
        self.anim: dict = {}
        self.animating = False
        self.tick = 0
        self.callouts_on = True
        self.notes_on = False
        self._timer = None

    # ------------------------------------------------------------------ state
    def reset_results(self, keep_registry: bool = False) -> None:
        if not keep_registry:
            self.spec = self.ranking = self.overlay = self.spec_path = None
        self.preflight_lines: list[str] = []
        self.v0 = None
        self.runs1: dict = {}
        self.runs2: dict = {}
        self.cycles: dict = {}
        self.done: set[str] = set()

    # ---------------------------------------------------------------- compose
    def compose(self) -> ComposeResult:
        yield Static(id="topbar")
        yield Static(id="pipeline")
        with Horizontal(id="body"):
            with VerticalScroll(id="stage"):
                yield Static(id="view")
                yield Input(placeholder="Type a request and press Enter", id="custom",
                            classes="hidden")
                yield OptionList(id="choices", classes="hidden")
                yield RichLog(id="log", classes="hidden", wrap=True, markup=False)
                yield Static(id="hint")
            yield Static(id="callout")
        yield Static(id="notes")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#callout").border_title = "Callout"
        self.query_one("#notes").border_title = "Presenter notes (hidden from the main view)"
        self.query_one("#log").border_title = "run log"
        self.set_interval(0.2, self._on_tick)
        if self.size.width < 120:
            self.callouts_on = False
        if self.start_mode:
            self.set_mode(self.start_mode)
            self.goto("preflight", push=False)
        else:
            self.goto("mode", push=False)

    def on_resize(self, event) -> None:
        self._apply_panels()

    # --------------------------------------------------------------- navigate
    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.backend = make_backend(mode, gate=self.gate_choice, **self.opts)
        self.gates = self.backend.effective_gates(self._chosen_gates())

    def _chosen_gates(self) -> list[str]:
        return ["cnn", "decider"] if self.gate_choice == "both" else [self.gate_choice]

    def goto(self, step: str, push: bool = True) -> None:
        if push and self.step != step:
            self.history.append(self.step)
        if step == "final" and self.step != "final":
            self.callouts_on = False  # the table needs the full width; c brings it back
        self.step = step
        self.custom_mode = False
        self.anim, self.animating = {}, False
        if step == "bootstrap" and self.mode == "LIVE" and self.boot_choice is None:
            self.warm = None if self.opts["dry_run"] else read_warmup(self.backend.cfg)
            if self.warm is None:
                self.boot_choice = "fresh"
        if (step in RUN_STEPS and step not in self.done and step not in self.errors
                and self._can_start(step)):
            self.start_step(step)
        self.refresh_all()

    def _can_start(self, step: str) -> bool:
        if step == "warmup":
            return self.warmup_choice is not None
        if step == "bootstrap" and self.mode == "LIVE":
            return self.boot_choice is not None
        return True

    def start_step(self, step: str) -> None:
        self.step_started = time.monotonic()
        self.busy = True
        self.gen += 1
        gen = self.gen
        log = self.query_one("#log", RichLog)
        log.clear()

        def emit(line: str) -> None:
            self.call_from_thread(self._log, gen, line)

        def work() -> None:
            out = _Lines(emit)
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    result = self._do(step)
                out.flush()
                self.call_from_thread(self._finished, gen, step, result, None)
            except Exception as exc:  # noqa: BLE001 - every failure lands in a panel
                out.flush()
                detail = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, (run_demo.StageError, ValueError)):
                    detail += "\n" + traceback.format_exc(limit=4)
                self.call_from_thread(self._finished, gen, step, None, detail)

        self.run_worker(work, thread=True, exclusive=True, group="step")

    def _do(self, step: str):
        b = self.backend
        if step == "warmup":
            code = warmup(bootstrap=self.warmup_choice == "boot", dry_run=self.opts["dry_run"])
            if code:
                raise run_demo.StageError("warm-up preflight failed (see the log)")
            return ["Mac SSM tunnel and the Spark reverse tunnel are up"] + (
                ["fresh v0 published on EC2; the live bootstrap step can use it"]
                if self.warmup_choice == "boot" else ["v0 not bootstrapped"])
        if step == "bootstrap" and self.boot_choice == "warm" and self.warm:
            print(f"  using the warm-up v0 {self.warm['v0_model_id']} "
                  f"(published {time.strftime('%H:%M', time.localtime(self.warm['ts']))})")
            return self.warm["v0_model_id"]
        if step == "preflight":
            return b.preflight()
        if step == "registry":
            return b.registry(self.request, self.gates[0])
        if step == "bootstrap":
            return b.bootstrap()
        if step in ("run1", "run2"):
            phase = 1 if step == "run1" else 2
            return {g: b.edge_run(g, phase) for g in self.gates}
        if step == "outer":
            return b.outer_loop({g: self.runs1.get(g) for g in self.gates})
        raise ValueError(step)

    def _log(self, gen: int, line: str) -> None:
        if gen == self.gen:
            self.query_one("#log", RichLog).write(Text(line, style=T.MUTED))

    def _finished(self, gen: int, step: str, result, error: str | None) -> None:
        if gen != self.gen:
            return  # stale: the presenter switched modes while this ran
        self.busy = False
        if error:
            self.errors[step] = error
        else:
            self.errors.pop(step, None)
            self.done.add(step)
            if step in ("preflight", "warmup"):
                self.preflight_lines = result or []
            elif step == "registry":
                self.spec, self.ranking, self.overlay, self.spec_path = result
            elif step == "bootstrap":
                self.v0 = result
            elif step == "run1":
                self.runs1 = result
            elif step == "run2":
                self.runs2 = result
            elif step == "outer":
                self.cycles = result
            if step == self.step:
                self.start_anim(step)
        self.refresh_all()

    # -------------------------------------------------------------- animation
    def start_anim(self, step: str) -> None:
        if step in ("run1", "run2"):
            runs = self.runs1 if step == "run1" else self.runs2
            self.anim = {"gates": [g for g in self.gates if runs.get(g)], "i": 0,
                         "revealed": {g: 0 for g in self.gates}, "acc": 0.0}
        elif step == "outer":
            self.anim = {"verdicts": 0, "train": 0.0, "acc": 0.0}
        else:
            return
        self.animating = True
        if self.pace <= 0:
            self.finish_anim()
            return
        self._timer = self.set_interval(0.05, self._anim_step)

    def _anim_step(self) -> None:
        if not self.animating:
            if self._timer:
                self._timer.stop()
            return
        a = self.anim
        if self.step in ("run1", "run2"):
            runs = self.runs1 if self.step == "run1" else self.runs2
            if a["i"] >= len(a["gates"]):
                return self.finish_anim()
            g = a["gates"][a["i"]]
            run = runs[g]
            p50 = (run.latency().get("p50") or 0) / 1000.0
            per = max(p50, 0.07) * self.pace
            a["acc"] += 0.05
            while a["acc"] >= per and a["revealed"][g] < len(run.rows):
                a["acc"] -= per
                a["revealed"][g] += 1
            if a["revealed"][g] >= len(run.rows):
                a["i"] += 1
                a["acc"] = -0.4 * self.pace  # short beat between gates
        elif self.step == "outer":
            c = next((c for c in self.cycles.values() if c), None)
            if c is None:
                return self.finish_anim()
            n = c.scored or c.escalations or 0
            if a["verdicts"] < n:
                a["acc"] += 0.05
                if a["acc"] >= 0.18 * self.pace:
                    a["acc"] = 0.0
                    a["verdicts"] += 1
            else:
                dur = min(float(c.train_seconds or 1.0), 3.5) * self.pace
                a["train"] = min(1.0, a["train"] + 0.05 / max(dur, 0.05))
                if a["train"] >= 1.0:
                    return self.finish_anim()
        self.refresh_view()

    def finish_anim(self) -> None:
        self.animating = False
        if self._timer:
            self._timer.stop()
            self._timer = None
        if "revealed" in self.anim:
            runs = self.runs1 if self.step == "run1" else self.runs2
            for g, r in runs.items():
                if r:
                    self.anim["revealed"][g] = len(r.rows)
        if "verdicts" in self.anim:
            self.anim["verdicts"], self.anim["train"] = 10**6, 1.0
        self.refresh_all()

    def _on_tick(self) -> None:
        self.tick += 1
        if self.busy or self.animating:
            self.refresh_pipeline()
            if self.busy:
                self.refresh_hint()

    # ---------------------------------------------------------------- actions
    def action_advance(self) -> None:
        if self.custom_mode:
            return
        if self.busy:
            self.notify("Still running. The log shows progress.", timeout=2)
            return
        if self.animating:
            self.finish_anim()
            return
        if self._choices():
            ol = self.query_one("#choices", OptionList)
            if ol.highlighted is not None:
                self._choose(ol.get_option_at_index(ol.highlighted).id)
            return
        nxt = "deepdives" if self.step in DIVES else NEXT.get(self.step)
        if nxt:
            self.goto(nxt)

    def action_back(self) -> None:
        if self.busy:
            self.notify("Wait for this step to finish, or press r for REPLAY.", timeout=3)
            return
        if self.custom_mode:
            self.custom_mode = False
            self.refresh_all()
            return
        if self.history:
            self.goto(self.history.pop(), push=False)

    def action_toggle_callout(self) -> None:
        self.callouts_on = not self.callouts_on
        self._apply_panels()

    def action_toggle_notes(self) -> None:
        self.notes_on = not self.notes_on
        self._apply_panels()

    def action_deepdives(self) -> None:
        if not self.busy and self.step != "mode":
            self.goto("deepdives")

    def action_replay(self) -> None:
        if self.mode == "REPLAY":
            self.notify("Already in REPLAY.", timeout=2)
            return
        self.switch_mode("REPLAY")

    def switch_mode(self, mode: str) -> None:
        self.gen += 1  # results from a still-running worker are now stale
        self.busy = False
        self.errors.clear()
        keep = self.spec is not None
        self.reset_results(keep_registry=keep)
        if keep:
            self.done.add("registry")
        self.set_mode(mode)
        self.notify(f"Switched to {mode}: {self.backend.label}", timeout=4)
        step = self.step
        if step in ("mode", "preflight"):
            self.goto("preflight", push=False)
            return
        # Re-run what the current step needs, in order, then show it.
        self.goto("preflight" if step in RUN_STEPS and step != "preflight" and
                  self.mode != "REPLAY" else step, push=False)
        if self.mode == "REPLAY" and step in ("bootstrap", "run1", "escalations", "outer",
                                              "run2", "results", "final"):
            self._replay_catch_up(step)

    def _replay_catch_up(self, step: str) -> None:
        """REPLAY data is local and fast: fill everything up to ``step`` in place."""
        b = self.backend
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet):
            b.pace, saved = 0.0, b.pace
            try:
                self.v0 = b.bootstrap()
                self.done.add("bootstrap")
                if ORDER.index(step) > ORDER.index("run1"):
                    self.runs1 = {g: b.edge_run(g, 1) for g in self.gates}
                    self.done.add("run1")
                if ORDER.index(step) > ORDER.index("outer"):
                    self.cycles = b.outer_loop(self.runs1)
                    self.done.add("outer")
                if ORDER.index(step) > ORDER.index("run2"):
                    self.runs2 = {g: b.edge_run(g, 2) for g in self.gates}
                    self.done.add("run2")
            finally:
                b.pace = saved
        self.done.add("preflight")
        self.goto(step, push=False)

    # ---------------------------------------------------------------- choices
    def _choices(self) -> list[tuple[str, str]] | None:
        s = self.step
        if s in self.errors:
            if s == "preflight" and self.mode == "LIVE":
                return [("retry", "Retry the preflight"),
                        ("to_replay", "Switch to REPLAY (recorded live run, 4 Nov 2026)"),
                        ("to_offline", "Switch to OFFLINE (simulation on this Mac)")]
            return [("retry", "Retry this step"),
                    ("to_replay", "Switch to REPLAY and continue"),
                    ("continue", "Continue without this step")]
        if s == "mode":
            live = "LIVE  (dry run: print the commands, run nothing remote)" if \
                self.opts["dry_run"] else "LIVE  real DGX Spark + EC2 (needs both tunnels)"
            return [("LIVE", live),
                    ("OFFLINE", "OFFLINE  the full loop on this Mac, labeled simulation"),
                    ("REPLAY", "REPLAY  recorded live run, 4 Nov 2026"),
                    ("WARMUP", "WARM UP  check both tunnels, optionally bootstrap v0 "
                               "(10 minutes before)")]
        if s == "warmup" and self.warmup_choice is None:
            return [("pre", "Preflight only: check both tunnels"),
                    ("boot", "Preflight, then bootstrap a fresh v0 on EC2 now")]
        if s == "bootstrap" and self.mode == "LIVE" and self.boot_choice is None:
            age = (time.time() - self.warm["ts"]) / 60 if self.warm else 0
            return [("warm", f"Use the warm-up v0 {self.warm['v0_model_id']} "
                             f"({age:.0f} minutes old)" if self.warm else "Use the warm-up v0"),
                    ("fresh", "Bootstrap a fresh v0 now")]
        if s == "request" and not self.custom_mode:
            return [("preset", f"Preset: {registry_match.DEFAULT_REQUEST}"),
                    ("custom", "Type a custom request")]
        if s == "gate":
            return [("cnn", "Signature library + CNN  (0.335 ms per window, learns by "
                            "retraining)"),
                    ("decider", "Strands Decider 2B  (about 113 ms, learns by library text, "
                                "gate 0.448)"),
                    ("both", "Both, back to back")]
        if s == "escalations" and "run1" in self.done:
            return [("send", "Send the escalations to the cloud outer loop"),
                    ("skip", "Skip ahead to the deep dives")]
        if s == "deepdives":
            return content.DIVE_OPTIONS
        return None

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self._choose(event.option.id)

    def _choose(self, cid: str) -> None:
        s = self.step
        if s in self.errors:
            if cid == "retry":
                self.errors.pop(s, None)
                self.goto(s, push=False)
            elif cid == "to_replay":
                self.errors.pop(s, None)
                self.switch_mode("REPLAY")
            elif cid == "to_offline":
                self.errors.pop(s, None)
                self.switch_mode("OFFLINE")
            elif cid == "continue":
                self.errors.pop(s, None)
                self.done.add(s)
                self.goto(NEXT.get(s, "deepdives"))
            return
        if s == "mode":
            if cid == "WARMUP":
                self.set_mode("LIVE")
                self.reset_results()
                self.warmup_choice = None
                self.done.discard("warmup")
                self.goto("warmup")
                return
            self.set_mode(cid)
            self.reset_results()
            self.boot_choice = None
            self.goto("preflight")
        elif s == "warmup":
            self.warmup_choice = cid
            self.goto("warmup", push=False)
        elif s == "bootstrap":
            self.boot_choice = cid
            self.goto("bootstrap", push=False)
        elif s == "request":
            if cid == "custom":
                self.custom_mode = True
                self.refresh_all()
                self.query_one("#custom", Input).focus()
                return
            self._set_request(registry_match.DEFAULT_REQUEST)
        elif s == "gate":
            self.gate_choice = cid
            self.gates = self.backend.effective_gates(self._chosen_gates())
            self.v0 = None
            self.boot_choice = None
            self.runs1, self.runs2, self.cycles = {}, {}, {}
            self.done -= {"bootstrap", "run1", "outer", "run2"}
            self.goto("bootstrap")
        elif s == "escalations":
            self.goto("outer" if cid == "send" else "deepdives")
        elif s == "deepdives":
            self.goto(cid)

    def _set_request(self, text: str) -> None:
        self.request = text
        self.done.discard("registry")
        self.errors.pop("registry", None)
        self.goto("registry")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        text = event.value.strip()
        if text:
            self.custom_mode = False
            self._set_request(text)

    # --------------------------------------------------------------- rendering
    def refresh_all(self) -> None:
        self.refresh_top()
        self.refresh_pipeline()
        self.refresh_view()
        self.refresh_controls()
        self.refresh_callout()
        self.refresh_notes()
        self.refresh_hint()
        self._apply_panels()

    def refresh_top(self) -> None:
        t = Table.grid(expand=True)
        t.add_column(justify="left")
        t.add_column(justify="right")
        left = Text()
        left.append("DAQIRI hybrid loop", style=f"bold {T.ORANGE}")
        left.append("  |  instrument to edge to cloud and back", style=T.MUTED)
        if self.mode == "LIVE":
            badge = Text(f" LIVE  {self.backend.label} ", style=f"bold {T.INK_DEEP} on "
                         f"{T.EMERALD if not self.opts['dry_run'] else T.AMBER}")
        elif self.mode == "OFFLINE":
            badge = Text(" OFFLINE SIMULATION  numbers from an in-process run on this Mac ",
                         style=f"bold {T.INK_DEEP} on {T.RED}")
        elif self.mode == "REPLAY":
            badge = Text(f" REPLAY  {recorded.REPLAY_LABEL} ",
                         style=f"bold {T.INK_DEEP} on {T.ORANGE}")
        else:
            badge = Text(" choose a mode ", style=T.MUTED)
        t.add_row(left, badge)
        self.query_one("#topbar", Static).update(t)

    def refresh_pipeline(self) -> None:
        s = self.step
        active = set(STAGE_ACTIVE.get(s, set()))
        if s in ("run1", "run2") and self.busy:
            active = {1, 2} if s == "run1" else {5}
        done = STAGE_DONE.get(s, 5)
        self.query_one("#pipeline", Static).update(
            views.pipeline(active, done, self.busy or self.animating, self.tick))

    def stamp(self) -> Text:
        t = Text()
        if self.mode == "OFFLINE":
            t.append(" OFFLINE SIMULATION ", style=f"bold {T.INK_DEEP} on {T.RED}")
            t.append("  simulation source, in-memory store, fallback reasoner. Not DAQIRI, "
                     "not Claude.", style=T.RED)
        elif self.mode == "REPLAY":
            t.append(f" {recorded.REPLAY_LABEL.upper()} ",
                     style=f"bold {T.INK_DEEP} on {T.ORANGE}")
            where = ("data/results/demo_1793797453 (CNN) and demo_1793797577 (Decider)"
                     if getattr(self.backend, "source", "") == "rehearsal"
                     else "data/results/closed_loop_live/")
            t.append(f"  numbers read from {where}", style=T.MUTED)
        elif self.mode == "LIVE":
            t.append(" LIVE ", style=f"bold {T.INK_DEEP} on "
                     f"{T.AMBER if self.opts['dry_run'] else T.EMERALD}")
            t.append(f"  {self.backend.label}", style=T.MUTED)
        return t

    def refresh_view(self) -> None:
        stage = self.query_one("#stage")
        title = TITLES.get(self.step, self.step)
        if self.mode == "OFFLINE" and self.step in ("run1", "run2"):
            title = title.replace("on the DGX Spark", "at the edge (simulated on this Mac)")
        stage.border_title = title
        try:
            body = self.view_body()
        except Exception as exc:  # noqa: BLE001 - never crash the presenter
            body = Text(f"Could not draw this step: {type(exc).__name__}: {exc}", style=T.RED)
        self.query_one("#view", Static).update(body)

    def view_body(self):
        s = self.step
        if s in self.errors:
            return self.error_view(s)
        if s in RUN_STEPS and self.busy:
            return Group(self.stamp(), Text(""), Text(self.running_text(s),
                                                      style=f"bold {T.ORANGE}"))
        if s == "mode":
            return self.mode_view()
        if s == "warmup" and self.warmup_choice is None:
            return Group(
                Text("Run this about 10 minutes before the meeting, in this terminal.",
                     style=T.WHITE), Text(""),
                Text("Preflight only: checks the Mac SSM tunnel on 127.0.0.1:19000, and that "
                     "the Spark reaches the cloud port 127.0.0.1:9000 through the reverse "
                     "tunnel. Changes nothing.", style=T.WHITE),
                Text("Bootstrap: also publishes a fresh v0 bundle on EC2 now (SSM). The live "
                     "bootstrap step then offers to reuse it, so there is less dead air. "
                     "Valid for 45 minutes, or until an outer loop publishes v1.",
                     style=T.WHITE))
        if s in ("preflight", "warmup"):
            lines = [self.stamp(), Text("")]
            for ln in self.preflight_lines:
                lines.append(Text.assemble(("  ok  ", f"bold {T.EMERALD}"), (ln, T.WHITE)))
            if self.mode == "OFFLINE":
                lines += [Text(""), Text(self.backend.gate_note, style=T.RED)]
            return Group(*lines)
        if s == "request":
            return Group(Text("The scientist types what they need. Instrument Registry finds the "
                              "instrument.", style=T.WHITE),
                         Text("Pick the rehearsed preset, or type your own.", style=T.MUTED))
        if s == "registry":
            if not self.spec:
                return Text("No Instrument Registry result yet.", style=T.MUTED)
            return views.registry_view(self.spec, self.ranking, self.overlay)
        if s == "gate":
            t = Text("Both gates run on the Spark's GB10 GPU against the same DAQIRI stream.",
                     style=T.WHITE)
            parts = [t]
            if self.mode == "OFFLINE":
                parts += [Text(""), Text(self.backend.gate_note, style=T.RED)]
            return Group(*parts)
        if s == "bootstrap" and self.mode == "LIVE" and self.boot_choice is None:
            return Group(Text("A warm-up published a v0 earlier. Reuse it, or bootstrap a "
                              "fresh one now (about a minute on EC2).", style=T.WHITE))
        if s == "bootstrap":
            return Group(self.stamp(), Text(""), Text.assemble(
                ("v0 published  ", T.MUTED), T.num(self.v0 or "no model id reported",
                                                   self.backend.status)),
                Text("Four known signatures. The novel compound is not in it.", style=T.MUTED))
        if s in ("run1", "run2"):
            return self.edge_view(s)
        if s == "escalations":
            if not self.runs1:
                return Text("Run 1 has no data, so there are no escalations to show.",
                            style=T.RED)
            return Group(self.stamp(), Text(""),
                         views.escalations_view(self.runs1, self.backend.status))
        if s == "outer":
            a = self.anim
            rev = a.get("verdicts", 10**6) if self.animating else 10**6
            tf = a.get("train", 1.0) if self.animating else 1.0
            return Group(self.stamp(), Text(""), views.outer_view(self.cycles, rev, tf))
        if s == "results":
            parts = [self.stamp(), Text("")]
            for g in self.gates:
                parts += [views.before_after(self.runs1.get(g), self.runs2.get(g),
                                             self.backend.status), Text("")]
            return Group(*parts)
        if s == "deepdives":
            return Text("Short, optional. End on the final table.", style=T.MUTED)
        if s in DIVES:
            return self.dive_view(s)
        if s == "final":
            label = self.backend.label if self.backend else ""
            if not (self.runs1 and self.runs2):
                return Group(self.stamp(), Text(""), Text(
                    "This path skipped a run, so the table is empty. Press r to see the "
                    "recorded live run.", style=T.AMBER))
            return Group(self.stamp(), Text(""),
                         views.results_table(self.runs1, self.runs2, self.cycles,
                                             self.backend.status, label),
                         views.cycles_summary(self.cycles), Text(""), T.legend())
        return Text("")

    def running_text(self, s: str) -> str:
        dots = "." * (1 + self.tick % 3)
        tail = ""
        if self.mode == "LIVE" and s in ("bootstrap", "run1", "outer", "run2"):
            el = time.monotonic() - self.step_started
            total = sum(recorded.LIVE_DURATION_S[g] for g in self.gates)
            tail = (f"\nelapsed {el:.0f} s.  In rehearsal the whole loop took about "
                    f"{total} s for {' + '.join(self.gates)}.")
        return {
            "preflight": "Checking the path",
            "registry": "Matching the request against the Instrument Registry snapshot",
            "bootstrap": "Training and publishing model v0",
            "run1": "Streaming 40 windows through DAQIRI and the edge gate",
            "run2": "Pulling the new bundle, then streaming the same 40 windows",
            "outer": "Escalations to the cloud: verdicts, curate, retrain, publish",
            "warmup": "Warming up: checking both tunnels",
        }.get(s, "Working") + dots + tail

    def mode_view(self):
        title = views.big("40", f"bold {T.ORANGE}")
        return Group(
            Text("DAQIRI hybrid loop", style=f"bold {T.ORANGE}"),
            Text("A DGX Spark decides at the instrument. AWS learns from the exceptions. "
                 "The edge gets a better model back.", style=T.WHITE),
            Text(""), title,
            Text("windows of synthetic FTICR spectra, 32 spectra each, per run",
                 style=T.MUTED),
            Text(""), T.legend())

    def edge_view(self, s: str):
        runs = self.runs1 if s == "run1" else self.runs2
        if not runs or not any(runs.values()):
            msg = ("Dry run: the commands are in the log. No run data."
                   if self.opts["dry_run"] else "This run returned no summary.")
            return Group(self.stamp(), Text(""), Text(msg, style=T.AMBER))
        parts = [self.stamp(), Text("")]
        rev = self.anim.get("revealed", {}) if self.animating else {}
        for g in self.gates:
            r = runs.get(g)
            n = rev.get(g, len(r.rows) if r else 0) if self.animating else (
                len(r.rows) if r else 0)
            title = GATE_LABEL[g]
            if self.mode == "OFFLINE" and self.gate_choice in ("decider", "both"):
                title += "  (Decider choice fell back to CNN offline)"
            parts += [views.edge_block(r, n, self.backend.status, title), Text("")]
        parts.append(views.grid_legend())
        return Group(*parts)

    def error_view(self, s: str):
        err = self.errors[s]
        parts = [Text(" STEP FAILED ", style=f"bold {T.INK_DEEP} on {T.RED}"), Text(""),
                 Text(err, style=T.RED)]
        if s == "preflight" and self.mode == "LIVE":
            parts += [Text(""),
                      Text("Restart the SSM tunnel in a second terminal:", style=T.WHITE),
                      Text(run_demo.SSM_RESTART, style=f"bold {T.AMBER}"),
                      Text(""),
                      Text("If the Spark still cannot reach the cloud port, restart the "
                           "reverse tunnel:", style=T.WHITE),
                      Text(run_demo.REVERSE_TUNNEL, style=f"bold {T.AMBER}"),
                      Text(""),
                      Text("Or keep going on a fallback below.", style=T.MUTED)]
        return Group(*parts)

    def dive_view(self, s: str):
        if s == "dive_daqiri":
            b = recorded.reorder_benchmark()
            t = Table.grid(padding=(0, 2))
            t.add_column(style=T.MUTED, justify="right")
            t.add_column()
            t.add_row("engine", Text("DAQIRI DPDK, software reorder, loopback port on the GB10"))
            t.add_row("window", T.num(f"{b['seconds']:.0f} s (benchmark default)", "measured"))
            t.add_row("packets", T.num(f"{b['packets']:,}  ({b['packets'] / 1e6:.1f} million)",
                                       "measured"))
            t.add_row("bytes", T.num(f"{b['bytes']:,}", "measured"))
            t.add_row("throughput", T.num(f"about {b['gbps']:.0f} Gb/s", "measured"))
            t.add_row("bursts", T.num(f"{b['bursts']:,}", "measured"))
            t.add_row("timeout batches", T.num(b["timeouts"], "measured"))
            t.add_row("ConnectX-7 line rate", T.num("not measured", "notbuilt"))
            r = recorded.edge_run("cnn", 1).rx()
            t2 = Text.assemble(("In the closed loop: ", T.MUTED),
                               T.num(f"{r['packets']} of 1280 datagrams, "
                                     f"{r['missing_windows']} missing windows", "measured"),
                               ("  (UDP socket engine, run r1)", T.MUTED))
            big = views.big(f"{b['gbps']:.0f}", f"bold {T.EMERALD}")
            return Group(big, Text("Gb/s over loopback, zero timeouts", style=T.MUTED),
                         Text(""), t, Text(""), t2,
                         Text("Source: data/results/spark/sw_loopback_reorder_seq_1024.log",
                              style=f"italic {T.MUTED}"))
        if s == "dive_security":
            t = Table.grid(padding=(0, 2))
            t.add_column()
            t.add_column()
            for k, v in [
                ("VPC Block Public Access", "account set to block ingress; no internet port open"),
                ("WAN hop", "SSM port-forwarding session: TLS, IAM-authenticated"),
                ("Spark to Mac", "SSH reverse tunnel, host keys pinned, no passwords"),
                ("Bedrock and S3", "reached through private VPC endpoints"),
                ("Edge credentials", "none. The edge speaks framed TCP to the receiver only"),
                ("S3 bucket", "public access blocked, SSE-S3, TLS-only bucket policy"),
                ("Production WAN", "MACsec on Direct Connect or a TLS tunnel: not built"),
            ]:
                st = "notbuilt" if "not built" in v else "measured"
                t.add_row(Text(k, style=f"bold {T.WHITE}"), T.num(v, st, False))
            return Group(t)
        if s == "dive_learning":
            d2 = recorded.edge_run("decider", 2).summary
            lib = (d2.get("gate_thresholds") or {}).get("library", {})
            novel = lib.get("novel-1")
            hi, lo = recorded.decider_margin()
            t = Table(header_style=f"bold {T.ORANGE}", border_style=T.INK_LIGHT, expand=True)
            t.add_column("")
            t.add_column("Signature library + CNN")
            t.add_column("Strands Decider 2B")
            t.add_row("Latency per window, p50", T.num("0.335 ms", "measured"),
                      T.num("112.7 ms", "measured"))
            t.add_row("Training on this task", T.num("yes", "measured"),
                      T.num("no, one calibration run", "measured"))
            t.add_row("How it learns novel-1", Text("cloud retrains, edge pulls new weights"),
                      Text("library text gains an entry, weights unchanged"))
            t.add_row("Learned entry", Text("new class in the CNN head"),
                      T.num(f"novel-1 at {', '.join(str(x) for x in novel)}" if novel
                            else "n/a", "measured"))
            t.add_row("Gate", Text("confidence + similarity"),
                      T.num(f"0.448, margin {hi} vs {lo}", "estimate"))
            t.add_row("Default 0.9 rule", Text(""), T.num("escalates every window", "measured"))
            return Group(t, Text(""), Text(
                "DAQIRI buffered the stream while the slower gate worked: RX drained over "
                "about 4.5 s instead of 0.16 s, with no loss.", style=T.WHITE))
        if s == "dive_real":
            t = Table(header_style=f"bold {T.ORANGE}", border_style=T.INK_LIGHT, expand=True)
            t.add_column("Real")
            t.add_column("Synthetic or not built")
            real = ["NVIDIA DAQIRI 2026.7.0 UDP RX on the DGX Spark",
                    "Edge gates on the GB10 GPU (CNN and Strands Decider 2B)",
                    "WAN path: reverse tunnel, SSM, EC2 receiver, S3",
                    "Claude Sonnet 4.5 on Amazon Bedrock",
                    "GPU retrain on the A10G, sha256-checked bundle pull"]
            fake = ["Spectra from instrument/spectra.py",
                    "A cleanly separated novel compound",
                    "DAQIRI over loopback, not ConnectX-7 line rate",
                    "Instrument Registry rates: planning estimates",
                    "Autonomous AI Researcher: not built"]
            for a, b in zip(real, fake):
                t.add_row(T.num(a, "measured", False), T.num(b, "sim", False))
            return Group(t)
        if s == "dive_next":
            return Group(Text(" NOT BUILT ", style=f"bold {T.INK_DEEP} on {T.RED}"), Text(""),
                         Text("Instrument Registry tells an AI researcher agent which instruments exist. "
                              "The agent proposes and scores experiments. The DAQIRI edge runs "
                              "them through this loop. Results flow back into what the agent "
                              "knows.", style=T.WHITE),
                         Text(""), Text("Nothing on this screen is built yet.", style=T.RED))
        return Text("")

    def refresh_controls(self) -> None:
        ol = self.query_one("#choices", OptionList)
        inp = self.query_one("#custom", Input)
        log = self.query_one("#log", RichLog)
        choices = None if (self.busy or self.animating) else self._choices()
        if choices:
            ids = [c[0] for c in choices]
            current = [ol.get_option_at_index(i).id for i in range(ol.option_count)]
            if current != ids:
                ol.clear_options()
                ol.add_options([Option(Text(label), id=cid) for cid, label in choices])
                ol.highlighted = 0
            ol.remove_class("hidden")
            if not self.custom_mode:
                ol.focus()
        else:
            ol.add_class("hidden")
        inp.set_class(not self.custom_mode, "hidden")
        log.set_class(not (self.step in RUN_STEPS and (self.busy or self.step in self.errors
                                                        or self.step in self.done)), "hidden")
        if self.step in RUN_STEPS and not self.busy and self.step in self.done \
                and self.step not in ("preflight",):
            log.styles.height = 5
        else:
            log.styles.height = 9

    def refresh_hint(self) -> None:
        if self.busy:
            h = "running ... the log shows progress   r switch to REPLAY"
        elif self.animating:
            h = "Enter to skip the animation"
        elif self.custom_mode:
            h = "Type the request, then Enter.   b cancel"
        elif self._choices():
            h = "Up / Down to choose, Enter to select"
        elif self.step == "final":
            h = "End of the demo. d deep dives, c callout, q quit"
        elif self.step == "outer" and "outer" in self.done:
            h = "Enter to start run 2"
        else:
            h = "Enter to continue"
        self.query_one("#hint", Static).update(Text(h, style=T.MUTED))

    def refresh_callout(self) -> None:
        key = self.step
        try:
            c = content.callout(key, self)
        except Exception as exc:  # noqa: BLE001
            c = content.Callout("Callout unavailable", str(exc), "")
        if c is None:
            self.query_one("#callout", Static).update("")
            return
        parts = [Text(c.headline, style=f"bold {T.ORANGE}"), Text(""),
                 Text("What is happening", style=f"bold {T.MUTED}"), Text(c.what), Text(""),
                 Text("Why it matters", style=f"bold {T.MUTED}"), Text(c.why)]
        if c.numbers:
            t = Table.grid(padding=(0, 1))
            t.add_column(style=T.MUTED, justify="right")
            t.add_column()
            for label, val, st in c.numbers:
                t.add_row(label, T.num(val, st))
            parts += [Text(""), Text("Key numbers", style=f"bold {T.MUTED}"), t]
        if self.mode == "OFFLINE" and c.numbers:
            parts += [Text(""), Text("Offline simulation numbers", style=T.RED)]
        self.query_one("#callout", Static).update(Group(*parts))

    def refresh_notes(self) -> None:
        notes = content.NOTES.get(self.step, [])
        self.query_one("#notes", Static).update(
            Text("\n".join(f"- {n}" for n in notes) or "(no notes)", style=T.WHITE))

    def _apply_panels(self) -> None:
        self.query_one("#callout").display = self.callouts_on
        self.query_one("#notes").display = self.notes_on


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI demo presenter TUI")
    p.add_argument("--mode", choices=["live", "offline", "replay"], default=None,
                   help="skip the opening screen")
    p.add_argument("--dry-run", action="store_true",
                   help="LIVE prints every command and runs nothing remote")
    p.add_argument("--pace", type=float, default=1.0,
                   help="animation pace multiplier (0 = no animation)")
    p.add_argument("--replay-source", choices=["rehearsal", "first"], default="rehearsal",
                   help="rehearsal: scripts/demo.sh LIVE runs; first: closed_loop_live/")
    p.add_argument("--warmup", action="store_true",
                   help="no UI: preflight both tunnels, then exit (run 10 minutes before)")
    p.add_argument("--bootstrap", action="store_true",
                   help="with --warmup: also publish a fresh v0 on EC2 now")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.warmup:
        return warmup(bootstrap=a.bootstrap, dry_run=a.dry_run)
    PresenterApp(mode=a.mode, dry_run=a.dry_run, pace=a.pace,
                 replay_source=a.replay_source).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
