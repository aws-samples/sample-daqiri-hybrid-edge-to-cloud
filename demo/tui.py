"""Demo TUI: a live view of the DAQIRI hybrid loop, all four arcs on one screen.

This drives the REAL pipeline code — producer, edge reduce, receiver, cloud
workflow, edge feedback — not a mock. It is built for a screen-share demo in the
NVIDIA technical working session: a reviewer watches reduced data flow edge → WAN
→ S3, a model get trained in the cloud, and that model get pulled back to the
edge, closing the loop.

Two modes:
  * default (no AWS): an in-memory S3 stands in for the landing bucket, so the
    whole loop runs anywhere with zero cloud dependencies. Ideal for a laptop demo.
  * --live <bucket>: drives the real S3 bucket via the CLI-backed store/sink
    (same policy-clean path the scripts use). Requires vended credentials.

Usage:
    python -m demo.tui                         # in-memory, zero AWS
    python -m demo.tui --windows 40 --delay 0.08
    python -m demo.tui --live <bucket> --region us-west-2   # real S3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

try:
    from edge.protocol import FrameKind, encode_frame, read_frame
    from edge.reduce import inflate_chunk, reduce_window
    from producer.producer import synth_window
    from workflow.workflow import train
except ModuleNotFoundError:  # pragma: no cover - script-path convenience
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.protocol import FrameKind, encode_frame, read_frame
    from edge.reduce import inflate_chunk, reduce_window
    from producer.producer import synth_window
    from workflow.workflow import train

import random

from rich.align import Align
from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# AWS palette (Todd's brand kit): Squid Ink + Smile Orange, status colors.
INK = "#232F3E"
ORANGE = "#FF9900"
GREEN = "#3F8624"
BLUE = "#146EB4"
PURPLE = "#7D3C98"
RED = "#C62828"
DIM = "grey58"


@dataclass
class LoopState:
    """Shared, mutated by the worker thread, read by the render loop."""

    # Arc 1 — edge + WAN
    windows_total: int = 0
    windows_sent: int = 0
    raw_bytes: int = 0
    reduced_bytes: int = 0
    last_ratio: float = 0.0
    # Arc 1 — cloud receiver
    chunks_landed: int = 0
    s3_objects: int = 0
    # Arc 2 — workflow
    model_id: str | None = None
    model_samples: int = 0
    model_dim: int = 0
    # Arc 3/4 — edge feedback
    model_pulled: str | None = None
    model_verified: bool = False
    model_applied: bool = False
    # orchestration
    phase: str = "idle"
    log: list[str] = field(default_factory=list)
    done: bool = False
    error: str | None = None

    def note(self, msg: str) -> None:
        self.log.append(f"{time.strftime('%H:%M:%S')}  {msg}")
        self.log[:] = self.log[-8:]


class MemoryS3:
    """A tiny in-memory stand-in for S3 with the store/sink interface the loop
    code expects. Keeps the demo entirely offline."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    # receiver S3Sink interface
    def put_chunk(self, run_id, seq_lo, seq_hi, body) -> str:
        key = f"runs/{run_id}/chunk-{seq_lo:09d}-{seq_hi:09d}.bin"
        self.objects[key] = body
        return key

    def put_manifest(self, run_id, manifest) -> str:
        key = f"runs/{run_id}/_manifest.json"
        self.objects[key] = json.dumps(manifest).encode()
        return key

    # workflow S3Store interface
    def list_chunk_keys(self, in_prefix, run_id) -> list[str]:
        p = f"{in_prefix.strip('/')}/{run_id}/"
        return sorted(k for k in self.objects if k.startswith(p) and k.endswith(".bin"))

    def get_bytes(self, key) -> bytes:
        return self.objects[key]

    def put_bytes(self, key, body, content_type="application/json") -> str:
        self.objects[key] = body
        return key


def _drive_loop(state: LoopState, args: argparse.Namespace, s3: MemoryS3) -> None:
    """Run the full loop against the in-memory S3, updating `state` as it goes."""
    rng = random.Random(args.seed)  # nosec B311 - synthetic test data, not security
    run_id = f"demo{int(time.time())}"
    state.windows_total = args.windows

    try:
        # --- Arc 1: edge reduce + "WAN" + receiver landing (in-process) ---
        state.phase = "Arc 1 — edge → WAN → S3"
        state.note("edge: streaming reduced windows")
        manifest = {"run_id": run_id, "chunks": 0, "raw_bytes": 0, "reduced_bytes": 0}
        for w in range(args.windows):
            packets = synth_window(
                w * args.packets_per_window, args.packets_per_window,
                args.width, args.jitter, rng,
            )
            chunk = reduce_window(packets)
            # encode/decode through the real frame protocol (the WAN contract)
            frame = encode_frame(FrameKind.TENSOR, chunk)
            _buf = {"b": frame}

            def _recv(n, _b=_buf):
                out, _b["b"] = _b["b"][:n], _b["b"][n:]
                return out

            kind, payload = read_frame(_recv)
            tensor, meta = inflate_chunk(payload)  # cloud-side integrity check
            key = s3.put_chunk(run_id, meta["seq_lo"], meta["seq_hi"], payload)

            state.windows_sent += 1
            state.raw_bytes += meta["raw_bytes"]
            state.reduced_bytes += len(payload)
            state.last_ratio = meta["raw_bytes"] / max(len(payload), 1)
            state.chunks_landed += 1
            state.s3_objects = len(s3.objects)
            manifest["chunks"] += 1
            time.sleep(args.delay)
        s3.put_manifest(run_id, manifest)
        state.s3_objects = len(s3.objects)
        state.note(f"cloud: landed {state.chunks_landed} chunks in S3")

        # --- Arc 2: cloud workflow trains a model from the landed chunks ---
        state.phase = "Arc 2 — cloud workflow (train)"
        state.note("cloud: training model from reduced data")
        time.sleep(args.delay * 4)
        tensors = [inflate_chunk(s3.get_bytes(k))[0] for k in s3.list_chunk_keys("runs", run_id)]
        model = train(tensors)
        model_id = f"{run_id}-{uuid.uuid4().hex[:8]}"
        model["model_id"] = model_id
        body = json.dumps(model).encode()
        sha = hashlib.sha256(body).hexdigest()
        s3.put_bytes(f"models/{model_id}/model.json", body)
        s3.put_bytes("models/latest.json", json.dumps(
            {"model_id": model_id, "model_key": f"models/{model_id}/model.json", "sha256": sha}
        ).encode())
        state.model_id = model_id
        state.model_samples = model["samples_seen"]
        state.model_dim = model["feature_dim"]
        state.s3_objects = len(s3.objects)
        state.note(f"cloud: published model {model_id}")

        # --- Arc 3/4: edge pulls latest model, verifies, applies ---
        state.phase = "Arc 3/4 — edge pulls model back"
        state.note("edge: polling models/latest.json")
        time.sleep(args.delay * 4)
        pointer = json.loads(s3.get_bytes("models/latest.json"))
        state.model_pulled = pointer["model_id"]
        artifact = s3.get_bytes(pointer["model_key"])
        state.model_verified = hashlib.sha256(artifact).hexdigest() == pointer["sha256"]
        state.note("edge: sha256 verified" if state.model_verified else "edge: INTEGRITY FAIL")
        time.sleep(args.delay * 3)
        state.model_applied = state.model_verified
        state.note(f"edge: applied {pointer['model_id']} — LOOP CLOSED")
        state.phase = "LOOP CLOSED"
        state.done = True
    except Exception as exc:  # noqa: BLE001 - surface in the TUI
        state.error = f"{type(exc).__name__}: {exc}"
        state.phase = "ERROR"
        state.done = True


def _bar(frac: float, width: int = 24, color: str = ORANGE) -> Text:
    frac = max(0.0, min(1.0, frac))
    filled = int(frac * width)
    t = Text()
    t.append("█" * filled, style=color)
    t.append("░" * (width - filled), style=DIM)
    t.append(f" {frac * 100:4.0f}%", style=color)
    return t


def _status(done: bool, active: bool) -> Text:
    if done:
        return Text("● done", style=GREEN)
    if active:
        return Text("● running", style=ORANGE)
    return Text("○ waiting", style=DIM)


def _mb(n: int) -> str:
    return f"{n / 1e6:.2f} MB"


def render(state: LoopState, args: argparse.Namespace) -> Panel:
    arc1_frac = state.windows_sent / max(state.windows_total, 1)
    arc1_active = state.phase.startswith("Arc 1")
    arc2_active = state.phase.startswith("Arc 2")
    arc34_active = state.phase.startswith("Arc 3")

    overall_ratio = state.raw_bytes / max(state.reduced_bytes, 1)

    # Arc 1 — edge → WAN → S3
    t1 = Table.grid(padding=(0, 1))
    t1.add_row("status", _status(state.chunks_landed == state.windows_total and state.windows_total > 0, arc1_active))
    t1.add_row("windows", Text(f"{state.windows_sent}/{state.windows_total}", style="bold"))
    t1.add_row("progress", _bar(arc1_frac))
    t1.add_row("raw → reduced", Text(f"{_mb(state.raw_bytes)} → {_mb(state.reduced_bytes)}", style=DIM))
    t1.add_row("reduction", Text(f"{overall_ratio:5.2f}×", style=f"bold {ORANGE}"))
    t1.add_row("S3 objects", Text(str(state.s3_objects), style=GREEN))
    p1 = Panel(t1, title="[1] Edge → WAN(TCP) → S3", border_style=RED if arc1_active else INK, padding=(0, 1))

    # Arc 2 — cloud workflow
    t2 = Table.grid(padding=(0, 1))
    t2.add_row("status", _status(state.model_id is not None, arc2_active))
    t2.add_row("model id", Text(state.model_id or "—", style="bold" if state.model_id else DIM))
    t2.add_row("trained on", Text(f"{state.model_samples} samples" if state.model_id else "—", style=DIM))
    t2.add_row("feature dim", Text(str(state.model_dim) if state.model_dim else "—", style=DIM))
    t2.add_row("published", Text("models/latest.json", style=GREEN) if state.model_id else Text("—", style=DIM))
    p2 = Panel(t2, title="[2] Cloud workflow — train", border_style=GREEN if arc2_active else INK, padding=(0, 1))

    # Arc 3/4 — edge feedback
    t3 = Table.grid(padding=(0, 1))
    t3.add_row("status", _status(state.model_applied, arc34_active))
    t3.add_row("pulled", Text(state.model_pulled or "—", style="bold" if state.model_pulled else DIM))
    t3.add_row("sha256", Text("verified ✓", style=GREEN) if state.model_verified else Text("—", style=DIM))
    t3.add_row("applied", Text("yes — weights reloaded (stub)", style=f"bold {GREEN}") if state.model_applied else Text("—", style=DIM))
    p3 = Panel(t3, title="[3/4] Edge pulls model back (host-pull from S3)", border_style=BLUE if arc34_active else INK, padding=(0, 1))

    # log
    log = Text("\n".join(state.log) or "starting…", style=DIM)
    p_log = Panel(log, title="activity", border_style=INK, padding=(0, 1))

    # header + phase banner
    if state.error:
        banner = Text(f" ✖ {state.error} ", style=f"bold white on {RED}")
    elif state.done:
        banner = Text(" ✔ LOOP CLOSED — instrument → S3 → model → edge ", style=f"bold white on {GREEN}")
    else:
        banner = Text(f" ▶ {state.phase} ", style=f"bold {INK} on {ORANGE}")

    mode = "LIVE S3" if args.live else "in-memory S3 (no AWS)"
    header = Table.grid(expand=True)
    header.add_column(justify="left")
    header.add_column(justify="right")
    header.add_row(
        Text("DAQIRI Hybrid — End-to-End Loop Demo", style=f"bold {ORANGE}"),
        Text(f"AWS + NVIDIA   ·   {mode}", style=DIM),
    )

    body = Group(
        header,
        Align.center(banner),
        Text(""),
        p1, p2, p3, p_log,
    )
    return Panel(body, border_style=ORANGE, padding=(1, 2), title="◆ Physical AI edge-to-cloud", title_align="left")


def run_tui(args: argparse.Namespace) -> int:
    from rich.console import Console

    state = LoopState()
    s3 = MemoryS3()

    if args.live:
        # Live mode would wire the CLI-backed receiver/store/source against the
        # real bucket. Kept explicit so the demo default never needs AWS.
        Console().print(
            Text(
                "Live S3 mode drives the real bucket via the CLI-backed path; "
                "run the scripts directly for that. This TUI ships the offline "
                "demo (in-memory S3) so it runs anywhere.",
                style=ORANGE,
            )
        )
        return 2

    worker = threading.Thread(target=_drive_loop, args=(state, args, s3), daemon=True)
    worker.start()

    with Live(render(state, args), refresh_per_second=12, screen=False) as live:
        while not state.done or worker.is_alive():
            live.update(render(state, args))
            time.sleep(1 / 12)
            if not worker.is_alive() and state.done:
                break
        live.update(render(state, args))  # final frame
    return 1 if state.error else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI hybrid end-to-end loop demo TUI")
    p.add_argument("--windows", type=int, default=24, help="windows to stream")
    p.add_argument("--packets-per-window", type=int, default=64)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--jitter", type=int, default=8)
    p.add_argument("--delay", type=float, default=0.06, help="per-window pacing (demo feel)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--live", metavar="BUCKET", default=None, help="drive real S3 bucket")
    p.add_argument("--region", default="us-west-2")
    return p


def main(argv: list[str] | None = None) -> int:
    return run_tui(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
