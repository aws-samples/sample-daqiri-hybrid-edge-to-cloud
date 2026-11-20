"""One-command closed-loop demo: Instrument Registry intake -> run 1 -> outer loop -> run 2.

Stages
  1 preflight   Mac SSM tunnel on 127.0.0.1:19000; the Spark sees 127.0.0.1:9000
  2 registry      Instrument Registry snapshot -> facet match -> DAQIRI overlay -> runs/<id>.yaml
  3 bootstrap   fresh v0 bundle on EC2 (SSM send-command)
  4 run 1       edge run on the DGX Spark (ssh + scripts/spark_edge_live.sh, fresh)
  5 outer loop  Claude on Bedrock + GPU retrain on EC2 (SSM send-command, --live)
  6 run 2       same stream, edge pulls the new bundle first
  7 results     before/after table built ONLY from the run summary JSONs,
                saved to data/results/demo_<ts>/

Modes
  (default)  live: drives the EC2 instance and the Spark. Needs the SSM tunnel,
             the Spark reverse tunnel and AWS credentials for --profile.
  --dry-run  prints every command, runs nothing remote.
  --offline  the whole sequence in-process: real receiver on loopback, in-memory
             store, outer loop with the LABELED offline fallback reasoner (not
             Claude), simulation source (not DAQIRI). No network.

    scripts/demo.sh --offline
    scripts/demo.sh --dry-run --gate decider
    scripts/demo.sh --gate cnn                 # live
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import socket
import subprocess  # nosec B404 - argv lists only, never shell=True
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:  # pragma: no cover - script-path convenience
    sys.path.insert(0, HERE)

from demo import registry_match  # noqa: E402

# Environment-specific values come from the environment (scripts/*.sh load a
# git-ignored .env.local; see .env.example). Nothing account-specific is committed.
INSTANCE_ID = os.environ.get("DAQIRI_INSTANCE_ID", "<receiver-instance-id>")
REGION = os.environ.get("DAQIRI_REGION", "us-west-2")
PROFILE = os.environ.get("DAQIRI_AWS_PROFILE", "default")
SPARK = os.environ.get("DAQIRI_SPARK_HOST", "<user>@<spark-host>")
STACK = os.environ.get("DAQIRI_STACK_NAME", "DaqiriPocStack")  # matches -c stack_name
MAC_TUNNEL_PORT = 19000
CLOUD_PORT = 9000
APP_DIR = "/opt/daqiri-poc"
SPARK_WORK = "$HOME/daqiri-work/poc"  # mounted at /work in the daqiri:torch container
SSH_OPTS = ["-o", "StrictHostKeyChecking=yes", "-o", "NumberOfPasswordPrompts=0",
            "-o", "PasswordAuthentication=no", "-o", "KbdInteractiveAuthentication=no"]
SSM_RESTART = (f"aws ssm start-session --target {INSTANCE_ID} "
               "--document-name AWS-StartPortForwardingSession "
               "--parameters '{\"portNumber\":[\"9000\"],\"localPortNumber\":[\"19000\"]}' "
               f"--profile {PROFILE} --region {REGION}")
# Spark loopback :9000 -> reverse tunnel -> Mac :19000 (path from
# data/results/closed_loop_live/RESULTS.md; the exact flags are not recorded there).
REVERSE_TUNNEL = ("ssh " + " ".join(SSH_OPTS) + f" -N -R {CLOUD_PORT}:127.0.0.1:"
                  f"{MAC_TUNNEL_PORT} {SPARK}")
# Same python discovery as scripts/ec2_bootstrap.sh (DLAMI layouts vary).
EC2_PY = ('PY=""; for c in /opt/pytorch/bin/python3 /opt/conda/envs/pytorch/bin/python3 '
          '/opt/conda/bin/python3 /usr/local/bin/python3 python3; do '
          'if command -v "$c" >/dev/null 2>&1 && "$c" -c "import torch, numpy, boto3" '
          '2>/dev/null; then PY="$(command -v "$c")"; break; fi; done; '
          '[ -n "$PY" ] || PY=python3')
KNOWN = ("0", "1", "2", "3")
NOVEL = "4"


class StageError(RuntimeError):
    pass


def banner(n: int, title: str) -> None:
    print(f"\n--- [{n}/7] {title} " + "-" * max(0, 60 - len(title)), flush=True)


# ---------------------------------------------------------------------------
# command runner
# ---------------------------------------------------------------------------

class Runner:
    """Runs argv lists (never a shell). In dry-run it prints and returns ''."""

    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        self.commands: list[list[str]] = []

    def run(self, argv: list[str], timeout: float = 600.0, check: bool = True) -> str:
        self.commands.append(argv)
        print("  $ " + shlex.join(argv), flush=True)
        if self.dry_run:
            return ""
        # argv is a list built in this module (ssh/aws), never a shell string.
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)  # nosec B603  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        if check and p.returncode != 0:
            raise StageError(f"command failed (rc={p.returncode}): {shlex.join(argv[:4])} ...\n"
                             f"{(p.stderr or p.stdout)[-1500:]}")
        return p.stdout


# Operator-supplied targets (flags and DAQIRI_* environment variables) end up in
# ssh and aws argv lists. There is no shell, but a value that starts with "-" would
# be read by ssh or aws as an option, so each is checked against a strict pattern
# at parse time. "<placeholder>" values (the committed defaults) are accepted so
# --dry-run and --offline work without real targets.
_PLACEHOLDER = re.compile(r"<[A-Za-z0-9_.-]{1,40}>(@<[A-Za-z0-9_.-]{1,40}>)?")
_INSTANCE_RE = re.compile(r"i-[0-9a-f]{8,17}")
_REGION_RE = re.compile(r"[a-z]{2}(-[a-z]+)+-[0-9]")
_PROFILE_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@+=,-]{0,127}")
_SPARK_RE = re.compile(r"([A-Za-z0-9_][A-Za-z0-9._-]{0,31}@)?[A-Za-z0-9][A-Za-z0-9.-]{0,252}")
_BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")


def _checked(pattern: re.Pattern, what: str):
    def check(value: str) -> str:
        if _PLACEHOLDER.fullmatch(value) or pattern.fullmatch(value):
            return value
        raise argparse.ArgumentTypeError(f"invalid {what}: {value!r}")
    return check


def aws(cfg, *args: str) -> list[str]:
    return ["aws", *args, "--profile", cfg.profile, "--region", cfg.region]


def ssh(cfg, remote: str) -> list[str]:
    return ["ssh", *SSH_OPTS, "--", cfg.spark, remote]


# ---------------------------------------------------------------------------
# stage 1: preflight
# ---------------------------------------------------------------------------

def port_open(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def remote_port_probe(port: int) -> str:
    code = (f'import socket; socket.create_connection(("127.0.0.1", {port}), 3).close(); '
            'print("ok")')
    return "python3 -c " + shlex.quote(code)


def preflight(cfg, r: Runner) -> None:
    banner(1, "preflight: tunnels")
    print(f"  check Mac SSM tunnel 127.0.0.1:{MAC_TUNNEL_PORT} (python socket)")
    if not r.dry_run and not port_open("127.0.0.1", MAC_TUNNEL_PORT):
        print(f"  FAIL: nothing listening on 127.0.0.1:{MAC_TUNNEL_PORT}. Restart the SSM "
              f"tunnel in another terminal:\n    {SSM_RESTART}")
        raise StageError("Mac SSM tunnel down")
    out = r.run(ssh(cfg, remote_port_probe(CLOUD_PORT)), timeout=30, check=False)
    if not r.dry_run and "ok" not in out:
        print(f"  FAIL: the Spark cannot reach 127.0.0.1:{CLOUD_PORT}.\n"
              f"    1) SSM tunnel (Mac):     {SSM_RESTART}\n"
              f"    2) reverse tunnel (Mac): {REVERSE_TUNNEL}")
        raise StageError("Spark cannot reach the cloud port")
    print("  ok" if not r.dry_run else "  (dry-run: not executed)")


# ---------------------------------------------------------------------------
# SSM helpers
# ---------------------------------------------------------------------------

def ssm_run(cfg, r: Runner, script: str, comment: str, timeout_s: int = 1800) -> str:
    params = json.dumps({"commands": [script], "executionTimeout": [str(timeout_s)]})
    out = r.run(aws(cfg, "ssm", "send-command", "--instance-ids", cfg.instance,
                    "--document-name", "AWS-RunShellScript", "--comment", comment[:100],
                    "--timeout-seconds", "60", "--parameters", params,
                    "--query", "Command.CommandId", "--output", "text"))
    poll = aws(cfg, "ssm", "get-command-invocation", "--command-id", "<command-id>",
               "--instance-id", cfg.instance, "--output", "json")
    if r.dry_run:
        print("  $ " + shlex.join(poll) + "   # polled until Success/Failed")
        return ""
    cmd_id = out.strip()
    poll[poll.index("<command-id>")] = cmd_id
    deadline = time.time() + timeout_s + 60
    while time.time() < deadline:
        time.sleep(5)
        p = subprocess.run(poll, capture_output=True, text=True, timeout=60)  # nosec B603  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit - fixed aws argv list, no shell
        if p.returncode != 0:  # InvocationDoesNotExist right after send
            continue
        inv = json.loads(p.stdout)
        status = inv.get("Status")
        if status in ("Pending", "InProgress", "Delayed"):
            continue
        if status != "Success":
            raise StageError(f"SSM {comment} {status}:\n"
                             f"{inv.get('StandardErrorContent', '')[-1500:]}")
        return inv.get("StandardOutputContent", "")
    raise StageError(f"SSM {comment} timed out")


def last_json(text: str, key: str) -> dict | None:
    """Last top-level JSON object in ``text`` that has ``key``."""
    dec = json.JSONDecoder()
    found = None
    for i, ch in enumerate(text):
        if ch != "{" or (i and text[i - 1] not in "\n"):
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and key in obj:
            found = obj
    return found


def resolve_bucket(cfg, r: Runner) -> str:
    if cfg.bucket:
        return cfg.bucket
    out = r.run(aws(cfg, "cloudformation", "describe-stacks", "--stack-name", STACK,
                    "--query", "Stacks[0].Outputs[?OutputKey=='LandingBucketName'].OutputValue",
                    "--output", "text"), timeout=60)
    return out.strip() or "<landing-bucket>"


def outer_loop_script(bucket: str, region: str, extra: str) -> str:
    return (f"set -e; cd {APP_DIR}; {EC2_PY}; PYTHONPATH={APP_DIR} \"$PY\" -m cloud.outer_loop "
            f"--store boto3 --bucket {shlex.quote(bucket)} --region {shlex.quote(region)} {extra}")


# ---------------------------------------------------------------------------
# live stages 3-6
# ---------------------------------------------------------------------------

def spark_run(cfg, r: Runner, run_id: str, fresh: bool) -> dict | None:
    envs = ["-e", "PYTHONPATH=/opt/daqiri/lib/python:/work", "-e", f"GATE_ENGINE={cfg.gate}",
            "-e", f"WINDOWS={cfg.windows}", "-e", f"SEED={cfg.seed}",
            "-e", f"CLOUD_PORT={CLOUD_PORT}"]
    if cfg.gate == "decider":
        envs += ["-e", "PY=/work/decider-venv/bin/python", "-e", f"HF_HOME={cfg.hf_home}"]
    docker = ["docker", "run", "--rm", "--gpus", "all", "--network=host", *envs,
              "-v", f"{SPARK_WORK}:/work", "daqiri:torch", "bash",
              "/work/scripts/spark_edge_live.sh", run_id, "127.0.0.1"]
    if fresh:
        docker.append("fresh")
    # $HOME must expand on the Spark, so it stays outside the quotes.
    remote = " ".join(a if "$HOME" in a else shlex.quote(a) for a in docker)
    log = r.run(ssh(cfg, remote), timeout=1800)
    if log:
        print("  " + "\n  ".join(log.strip().splitlines()[-6:]))
    out = r.run(ssh(cfg, f"cat {SPARK_WORK}/out/{shlex.quote(run_id)}/"
                         f"{shlex.quote(run_id)}_summary.json"), timeout=60)
    return json.loads(out) if out else None


def run_ids_for(cfg, gate: str | None = None) -> tuple[str, str]:
    gate = gate or cfg.gate
    p1, p2 = ("d1", "d2") if gate == "decider" else ("r1", "r2")
    return f"{p1}-{cfg.ts}", f"{p2}-{cfg.ts}"


class LiveSession:
    """Live stages as separate calls, so a presenter UI can drive them one by one.

    ``run_live`` calls these in order; the commands and output are unchanged.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.r = Runner(cfg.dry_run)
        self.bucket: str | None = None

    def preflight(self) -> None:
        preflight(self.cfg, self.r)

    def resolve_bucket(self) -> str:
        self.bucket = resolve_bucket(self.cfg, self.r)
        print(f"  landing bucket: {self.bucket}")
        return self.bucket

    def bootstrap(self) -> str:
        if self.bucket is None:
            self.resolve_bucket()
        banner(3, "fresh v0 bootstrap on EC2 (SSM)")
        out = ssm_run(self.cfg, self.r, outer_loop_script(self.bucket, self.cfg.region,
                                                          "--bootstrap"), "daqiri v0 bootstrap")
        if out:
            print("  " + "\n  ".join(out.strip().splitlines()[-4:]))
        return out

    def edge_run(self, run_id: str, fresh: bool, gate: str | None = None) -> dict | None:
        cfg = self.cfg
        if gate and gate != cfg.gate:
            cfg = argparse.Namespace(**{**vars(cfg), "gate": gate})
        return spark_run(cfg, self.r, run_id, fresh=fresh)

    def fetch_decisions(self, run_id: str) -> list[dict] | None:
        """Per-window decisions log from the Spark (read-only, best effort)."""
        try:
            out = self.r.run(ssh(self.cfg, f"cat {SPARK_WORK}/out/{shlex.quote(run_id)}/"
                                           f"{shlex.quote(run_id)}_decisions.jsonl"), timeout=60)
        except (StageError, OSError, subprocess.SubprocessError) as exc:
            print(f"  note: decisions log not fetched ({exc})")
            return None
        rows = []
        for line in (out or "").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows or None

    def outer_loop(self, run_ids: list[str], cycle_id: str) -> dict | None:
        cfg, r = self.cfg, self.r
        if self.bucket is None:
            self.resolve_bucket()
        banner(5, f"outer loop on EC2 ({cycle_id}, Claude on Bedrock, GPU retrain)")
        out = ssm_run(cfg, r, outer_loop_script(
            self.bucket, cfg.region, f"--run-ids {shlex.quote(','.join(run_ids))} --live "
            f"--epochs {cfg.epochs} --cycle-id {shlex.quote(cycle_id)}"), "daqiri outer loop")
        cycle = last_json(out, "cycle_id") if out else None
        if not r.dry_run:  # full summary (read-only download, best effort)
            full = os.path.join(cfg.out_dir, "cycle_summary_full.json")
            try:
                os.makedirs(cfg.out_dir, exist_ok=True)
                r.run(aws(cfg, "s3api", "get-object", "--bucket", self.bucket, "--key",
                          f"outer_loop/{cycle_id}/summary.json", full), timeout=60)
                with open(full) as f:
                    cycle = json.load(f)
            except (StageError, OSError, json.JSONDecodeError) as exc:
                print(f"  note: full cycle summary not fetched ({exc}); using SSM stdout")
        else:
            r.run(aws(cfg, "s3api", "get-object", "--bucket", self.bucket, "--key",
                      f"outer_loop/{cycle_id}/summary.json",
                      os.path.join(cfg.out_dir, "cycle_summary_full.json")))
        return cycle

    def fetch_verdicts(self, cycle_id: str) -> list[dict] | None:
        """outer_loop/<cycle>/verdicts.json from S3 (read-only, best effort)."""
        if self.r.dry_run or self.bucket is None:
            return None
        path = os.path.join(self.cfg.out_dir, "verdicts.json")
        try:
            os.makedirs(self.cfg.out_dir, exist_ok=True)
            self.r.run(aws(self.cfg, "s3api", "get-object", "--bucket", self.bucket, "--key",
                           f"outer_loop/{cycle_id}/verdicts.json", path), timeout=60)
            with open(path) as f:
                return json.load(f)
        except (StageError, OSError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
            print(f"  note: verdicts not fetched ({exc})")
            return None


def run_live(cfg, registry_stage) -> dict:
    s = LiveSession(cfg)
    s.preflight()
    registry_stage()
    s.resolve_bucket()
    s.bootstrap()

    r1_id, r2_id = run_ids_for(cfg)
    banner(4, f"run 1 on the DGX Spark ({r1_id}, gate={cfg.gate}, fresh model)")
    s1 = s.edge_run(r1_id, fresh=True)

    cycle = s.outer_loop([r1_id], f"c{cfg.ts}-demo")

    banner(6, f"run 2 on the DGX Spark ({r2_id}, pulls the new bundle first)")
    s2 = s.edge_run(r2_id, fresh=False)
    return {"run1": s1, "cycle": cycle, "run2": s2, "commands": s.r.commands, "mode": "live"}


# ---------------------------------------------------------------------------
# offline: whole sequence in-process
# ---------------------------------------------------------------------------

OFFLINE_DECIDER_NOTE = ("  note: --offline uses the CNN gate; Strands Decider 2B runs only "
                        "on the Spark")


class OfflineSession:
    """Offline stages as separate calls (in-process receiver, in-memory store).

    ``run_offline`` calls these in order; a presenter UI can call them one by one.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.store = None
        self.port: int | None = None
        self.gate = cfg.gate
        self.gate_fallback = False
        self.model_dir = os.path.join(cfg.out_dir, "model_offline")
        self.edge_out = os.path.join(cfg.out_dir, "edge")

    def start(self) -> int:
        import argparse as _ap  # noqa: PLC0415

        from receiver import receiver as receiver_mod  # noqa: PLC0415
        from workflow.workflow import MemStore  # noqa: PLC0415

        banner(1, "preflight (offline: loopback receiver, in-memory store)")
        try:  # small CPU models: oversubscribed torch threads cost more than they give
            import torch  # noqa: PLC0415
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        except ImportError:  # pragma: no cover
            pass
        self.store = MemStore()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        rargs = _ap.Namespace(bucket="mem", prefix="runs", region=None, bind="127.0.0.1",
                              port=port, run_id=None, verbose=False, conn_timeout=60.0)
        ready = threading.Event()
        threading.Thread(target=receiver_mod.serve_forever, daemon=True,
                         kwargs={"args": rargs, "sink": receiver_mod.StoreSink(self.store),
                                 "max_connections": 50, "ready": ready}).start()
        if not ready.wait(5):
            raise StageError("in-process receiver did not start")
        print(f"  receiver listening on 127.0.0.1:{port}")
        self.port = port
        if self.gate == "decider":
            print(OFFLINE_DECIDER_NOTE)
            self.gate, self.gate_fallback = "cnn", True
        return port

    def bootstrap(self) -> dict:
        from cloud import outer_loop  # noqa: PLC0415

        banner(3, "fresh v0 bootstrap (in-process)")
        v0 = outer_loop.bootstrap(self.store, epochs=self.cfg.epochs, seed=0, device="cpu",
                                  eval_per_class=40)
        print(f"  v0 published: {v0['model']['model_id']}")
        return v0

    def edge_run(self, run_id: str) -> dict:
        from edge import edge_loop  # noqa: PLC0415

        cfg = self.cfg
        argv = ["--source", "simulation", "--gate-engine", self.gate, "--cloud-host",
                "127.0.0.1", "--cloud-port", str(self.port), "--model-dir", self.model_dir,
                "--run-id", run_id, "--windows", str(cfg.windows), "--seed", str(cfg.seed),
                "--out-dir", self.edge_out, "--device", "cpu", "--pull-first"]
        return edge_loop.run(edge_loop.build_parser().parse_args(argv))

    def outer_loop(self, run_ids: list[str], cycle_id: str | None = None) -> dict:
        from cloud import outer_loop  # noqa: PLC0415

        cfg = self.cfg
        banner(5, "outer loop (in-process, LABELED offline fallback reasoner, not Claude)")
        return outer_loop.run_cycle(self.store, run_ids, outer_loop.make_reasoner(
            live=False, model="unused", region=cfg.region), epochs=cfg.epochs, seed=0,
            device="cpu", eval_per_class=40, cycle_id=cycle_id or f"c{cfg.ts}-offline")

    def verdicts(self, cycle_id: str) -> list[dict] | None:
        try:
            return json.loads(self.store.get_bytes(f"outer_loop/{cycle_id}/verdicts.json"))
        except (KeyError, ValueError, AttributeError):
            return None


def offline_run_ids(cfg) -> tuple[str, str]:
    return f"r1-offline-{cfg.ts}", f"r2-offline-{cfg.ts}"


def run_offline(cfg, registry_stage) -> dict:
    s = OfflineSession(cfg)
    s.start()
    registry_stage()
    s.bootstrap()

    r1_id, r2_id = offline_run_ids(cfg)
    banner(4, f"run 1 ({r1_id}, simulation source)")
    s1 = s.edge_run(r1_id)
    print(f"  escalated {s1['escalated']} of {s1['windows']}")

    cycle = s.outer_loop([r1_id])

    banner(6, f"run 2 ({r2_id})")
    s2 = s.edge_run(r2_id)
    print(f"  escalated {s2['escalated']} of {s2['windows']}")
    return {"run1": s1, "cycle": cycle, "run2": s2, "commands": [], "mode": "offline"}


# ---------------------------------------------------------------------------
# stage 7: results table (summary JSONs only)
# ---------------------------------------------------------------------------

def _frac(a: int, b: int) -> str:
    return f"{a} of {b}" if b else "n/a"


def edge_row(s: dict | None) -> dict:
    if not s:
        return {}
    pc = s.get("per_class", {})
    kw = sum(pc.get(k, {}).get("windows", 0) for k in KNOWN)
    kc = sum(pc.get(k, {}).get("local_correct", 0) for k in KNOWN)
    nv = pc.get(NOVEL, {})
    lat = s.get("gate_latency_ms", {})
    rx = s.get("daqiri_rx")
    if rx:
        expected = s["windows"] * 32  # packets-per-window default in spark_edge_live.sh
        dg = f"{rx['packets']} / {expected}, {max(0, expected - rx['packets'])} dropped"
    else:
        dg = "n/a (simulation source, no DAQIRI)"
    return {
        "model": s.get("model_id_before"),
        "gate_engine": s.get("gate_engine", "cnn"),
        "source": s.get("source"),
        "escalation_rate": f"{100 * (s.get('escalation_rate') or 0):.0f}%",
        "local_escalated": f"{s.get('local')} / {s.get('escalated')}",
        "known_accuracy": _frac(kc, kw),
        "novel": (f"{nv.get('escalated', 0)} escalated, {nv.get('local_correct', 0)} correct "
                  f"at edge, of {nv.get('windows', 0)}"),
        "gate_latency": f"{lat.get('p50')} / {lat.get('p95')} ms",
        "datagrams": dg,
    }


def cycle_row(c: dict | None) -> dict:
    if not c:
        return {}
    va = c.get("verdict_accuracy") or {}
    return {
        "cycle_id": c.get("cycle_id"),
        "verdicts": f"{_frac(va.get('correct', 0), va.get('scored', 0))} correct "
                    f"(novel recall {va.get('novel_recall')}, precision {va.get('novel_precision')})",
        "reasoner": c.get("reasoner_source"),
        "retrain": f"{c.get('train_seconds')} s on {c.get('device')}",
        "test_accuracy": c.get("test_accuracy"),
    }


EDGE_ROWS = [("Edge model", "model"), ("Gate engine", "gate_engine"), ("Source", "source"),
             ("Escalation rate", "escalation_rate"), ("Windows local / escalated", "local_escalated"),
             ("Known classes 0-3, edge accuracy", "known_accuracy"),
             ("Novel compound (class 4)", "novel"), ("Gate latency p50 / p95", "gate_latency"),
             ("DAQIRI datagrams received / expected", "datagrams")]
CYCLE_ROWS = [("Cycle", "cycle_id"), ("Verdict accuracy vs ground truth", "verdicts"),
              ("Reasoner source", "reasoner"), ("Retrain", "retrain"),
              ("Held-out test accuracy", "test_accuracy")]


def results_markdown(res: dict, spec: dict) -> str:
    a, b, c = edge_row(res.get("run1")), edge_row(res.get("run2")), cycle_row(res.get("cycle"))
    out = [f"# Demo results ({res['mode']}), Instrument Registry run {spec['run_id']}", "",
           "Spectra are synthetic (instrument/spectra.py). Every number below is read from "
           "the run summary JSONs in this folder.", ""]
    if res["mode"] == "offline":
        out += ["Offline rehearsal: in-process receiver, simulation source (no DAQIRI), "
                "CPU, and the labeled offline fallback reasoner instead of Claude.", ""]
    out += [f"Instrument: {spec['source']['instrument']} (room {spec['source']['room']}), "
            f"tap: {spec['source']['daq']}, gate: {spec['gate_engine']}", "",
            "| Measure | Run 1 (before) | Run 2 (after) |", "|---|---|---|"]
    out += [f"| {label} | {a.get(k, 'n/a')} | {b.get(k, 'n/a')} |" for label, k in EDGE_ROWS]
    out += ["", "| Outer loop | Value |", "|---|---|"]
    out += [f"| {label} | {c.get(k, 'n/a')} |" for label, k in CYCLE_ROWS]
    return "\n".join(out) + "\n"


def save_results(res: dict, spec: dict, spec_path: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    for name in ("run1", "run2", "cycle"):
        if res.get(name):
            with open(os.path.join(out_dir, f"{name}_summary.json"), "w") as f:
                json.dump(res[name], f, indent=2, default=str)
    with open(os.path.join(out_dir, os.path.basename(spec_path)), "w") as f, \
            open(spec_path) as src:
        f.write(src.read())
    md = results_markdown(res, spec)
    with open(os.path.join(out_dir, "RESULTS.md"), "w") as f:
        f.write(md)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"mode": res["mode"], "registry_run_id": spec["run_id"],
                   "run1": edge_row(res.get("run1")), "run2": edge_row(res.get("run2")),
                   "outer_loop": cycle_row(res.get("cycle"))}, f, indent=2)
    return md


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI closed-loop demo driver")
    m = p.add_mutually_exclusive_group()
    m.add_argument("--dry-run", action="store_true", help="print commands, run nothing remote")
    m.add_argument("--offline", action="store_true", help="run everything in-process, no network")
    p.add_argument("--gate", choices=["cnn", "decider"], default="cnn")
    p.add_argument("--request", default=registry_match.DEFAULT_REQUEST)
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--epochs", type=int, default=None, help="default 15 live, 8 offline")
    p.add_argument("--bucket", default=None, type=_checked(_BUCKET_RE, "bucket name"),
                   help="landing bucket (default: CFN output)")
    p.add_argument("--instance", default=INSTANCE_ID, type=_checked(_INSTANCE_RE, "instance id"))
    p.add_argument("--region", default=REGION, type=_checked(_REGION_RE, "region"))
    p.add_argument("--profile", default=PROFILE, type=_checked(_PROFILE_RE, "profile name"))
    p.add_argument("--spark", default=SPARK, type=_checked(_SPARK_RE, "Spark host (user@host)"))
    p.add_argument("--hf-home", default="/work/hf",
                   help="HF_HOME inside the container for the Decider weights")
    p.add_argument("--runs-dir", default=registry_match.DEFAULT_RUNS_DIR)
    p.add_argument("--results-root", default=os.path.join(HERE, "data", "results"))
    p.add_argument("--ts", type=int, default=None)
    return p


def configure(cfg):
    """Fill the derived fields (ts, epochs, out_dir). Idempotent."""
    cfg.ts = cfg.ts or int(time.time())
    cfg.epochs = cfg.epochs or (8 if cfg.offline else 15)
    cfg.out_dir = os.path.join(cfg.results_root, f"demo_{cfg.ts}")
    return cfg


def run(cfg) -> dict:
    configure(cfg)
    mode = "offline" if cfg.offline else ("dry-run" if cfg.dry_run else "live")
    print(f"DAQIRI closed-loop demo  mode={mode}  gate={cfg.gate}  ts={cfg.ts}")

    spec, ranking, overlay = registry_match.build_run_spec(cfg.request, cfg.gate, ts=cfg.ts)
    spec_path = registry_match.write_run_spec(spec, cfg.runs_dir)

    def registry_stage() -> None:
        banner(2, "Instrument Registry intake -> run spec (offline snapshot)")
        print(registry_match.render(spec, ranking, overlay, spec_path))

    res = (run_offline if cfg.offline else run_live)(cfg, registry_stage)

    banner(7, "results")
    if res.get("run1") and res.get("run2"):
        md = save_results(res, spec, spec_path, cfg.out_dir)
        print(md)
        print(f"saved to {cfg.out_dir}")
    else:
        print("  (dry-run: no summaries, table not built)")
    res["spec_path"] = spec_path
    res["out_dir"] = cfg.out_dir
    return res


def main(argv: list[str] | None = None) -> int:
    cfg = build_parser().parse_args(argv)
    try:
        run(cfg)
    except StageError as exc:
        print(f"\nSTOPPED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
