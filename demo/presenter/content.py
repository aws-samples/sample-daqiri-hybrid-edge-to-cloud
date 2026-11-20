"""Callouts, presenter notes and deep dives.

Callout voice: plain engineer, short declarative sentences, no em dashes, no
hype. Numbers come from the state the backends produced, or from the recorded
result files. Estimates say so.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from demo.presenter import recorded
from demo.presenter.model import GATE_LABEL

# Whose autonomous researcher agent the next-step callout names. One place to change.
AUTO_RESEARCHER_OWNER = "a colleague's agent"


@dataclass
class Callout:
    headline: str
    what: str
    why: str
    numbers: list[tuple[str, str, str]] = field(default_factory=list)  # label, value, status


def _first(d: dict):
    return next((v for v in d.values() if v is not None), None) if d else None


def callout(step: str, S) -> Callout | None:
    b = getattr(S, "backend", None)
    st = b.status if b else "measured"
    if step == "mode":
        return Callout(
            "One loop, three ways to run it",
            "LIVE drives the DGX Spark and the EC2 instance. OFFLINE runs the same code on "
            "this Mac. REPLAY plays back the recorded live run from 4 Nov 2026.",
            "If the network drops in the middle, press r and keep going in REPLAY.")
    if step == "warmup":
        return Callout(
            "Warm up before the meeting",
            "Preflight checks the Mac SSM tunnel and that the Spark reaches the cloud port "
            "through the reverse tunnel. Bootstrap also publishes a fresh v0 on EC2 now.",
            "A warm v0 lets the live section skip about a minute of dead air. It stays valid "
            "for 45 minutes, or until an outer loop publishes v1.")
    if step == "preflight":
        return Callout(
            "Check the path before we use it",
            "The Spark reaches AWS through two tunnels. A reverse SSH tunnel to this Mac, "
            "then a Systems Manager port forward to the EC2 receiver.",
            "The account blocks internet ingress. No port is open to the internet, so the "
            "WAN hop rides an IAM-authenticated SSM session.")
    if step == "request":
        return Callout(
            "Start from what the scientist wants",
            "A plain-language request goes to Instrument Registry, a knowledge graph of the "
            "lab's instruments. Every edge in it has a confidence and a source.",
            "The scientist never has to know which instrument has the right capability.")
    if step == "registry":
        nums = []
        if S.spec:
            top = S.spec["provenance"]["ranking"][0]
            nums = [("top match", f"{top['instrument']} (score {top['score']})", "measured"),
                    ("DAQIRI overlay", "Inferred, 0.50", "inferred"),
                    ("ingest rate", "0.1 to 1 Gb/s raw", "estimate"),
                    ("WAN rate", "1 to 100 Mb/s after reduction", "estimate")]
        return Callout(
            "The graph knows the instrument, not the speed",
            "Instrument Registry ranks the 15 Tesla FTICR first. It matches on capability edges at 0.85 "
            "confidence from vendor docs. A transient capture unit in the same lab taps the "
            "raw signal.",
            "Nothing in the graph covers real-time triage. That gap is where DAQIRI goes. "
            "The overlay is computed locally, marked inferred, and never written to the graph.",
            nums)
    if step == "gate":
        return Callout(
            "Two ways to decide at the edge",
            "The CNN checks the window against a signature library in about a third of a "
            "millisecond. Strands Decider 2B reads the library as text and answers in about "
            "113 milliseconds.",
            "The CNN learns by retraining. The Decider learns when we edit the library text. "
            "Its weights never change.",
            [("CNN p50", "0.335 ms per window", "measured"),
             ("Decider p50", "112.7 ms per window", "measured"),
             ("Decider gate", "0.448, one calibration run", "estimate"),
             ("live loop, CNN", f"{recorded.LIVE_DURATION_S['cnn']} s end to end", "measured"),
             ("live loop, Decider", f"{recorded.LIVE_DURATION_S['decider']} s end to end",
              "measured")])
    if step == "bootstrap":
        return Callout(
            "Give the edge a starting model",
            "The cloud trains v0 on the four known signatures and publishes it with a sha256. "
            "The edge pulls it and checks the hash before it uses it.",
            "v0 has never seen the novel compound. That is the point of run 1.",
            [("v0 model", str(S.v0 or "pending"), st)])
    if step in ("run1", "run2"):
        runs = S.runs1 if step == "run1" else S.runs2
        r = _first(runs)
        nums = []
        if r:
            L = r.latency()
            nums = [("escalation rate", f"{100 * r.escalation_rate:.0f}%", st),
                    ("known correct", "{} of {}".format(*r.known()), st),
                    ("gate p50", f"{L.get('p50')} ms", st)]
            if r.rx():
                nums.append(("DAQIRI datagrams", f"{r.rx()['packets']}, none dropped"
                             if r.rx().get("missing_windows", 0) == 0 else
                             str(r.rx()['packets']), st))
        if step == "run1":
            return Callout(
                "Run 1: the edge meets something new",
                "DAQIRI receives the stream on the Spark. The gate decides each 32-spectrum "
                "window locally, or escalates it. Green stayed at the edge. Orange went to "
                "the cloud.",
                "Only the hard windows cross the WAN. Every known window is settled in "
                "instrument time.", nums)
        return Callout(
            "Run 2: same stream, new model",
            "The edge pulled the bundle the cloud just published, checked its sha256, and "
            "ran the identical stream again.",
            "The novel compound is now decided at the edge. Nothing escalates.", nums)
    if step == "escalations":
        r = _first(S.runs1)
        n = r.escalated if r else 0
        return Callout(
            "These are the windows the edge could not settle",
            f"{n} windows did not match any known signature with enough confidence. The "
            "edge reduced them and sent them over the WAN to the EC2 receiver.",
            "The cloud sees the exceptions, not the whole stream.",
            [("escalated windows", str(n), st)])
    if step == "outer":
        c = _first(S.cycles)
        nums = []
        if c:
            nums = [("verdicts correct", f"{c.correct} of {c.scored}", c.status),
                    ("retrain", f"{c.train_seconds} s on {c.device}", c.status),
                    ("reasoner", str(c.reasoner_source), c.status if c.reasoner_source !=
                     "fallback" else "sim")]
        offline = S.backend is not None and S.backend.mode == "OFFLINE"
        return Callout(
            "The outer loop: reason, label, retrain, publish",
            ("A labeled fallback peak matcher stands in for Claude offline. " if offline else
             "Claude on Amazon Bedrock looks at each escalated window and says what it is. ")
            + "Those verdicts are the only training labels for the new class. Ground truth is "
            "used only to score the verdicts afterward.",
            "The GPU retrains in seconds and publishes a new bundle the edge can verify.",
            nums)
    if step == "results":
        r1, r2 = _first(S.runs1), _first(S.runs2)
        nums = []
        if r1 and r2:
            nums = [("run 1 escalation", f"{100 * r1.escalation_rate:.0f}%", st),
                    ("run 2 escalation", f"{100 * r2.escalation_rate:.0f}%", st)]
        return Callout(
            "The loop closed",
            "Run 1 escalated the novel compound. The cloud labeled it and retrained. Run 2 "
            "decided it at the edge.",
            "Each side did the job it is good at. The edge is fast. The cloud has context "
            "and GPUs.", nums)
    if step == "deepdives":
        return Callout("Pick a deep dive", "Each one is short. Press Enter to open, b to "
                       "come back.", "Choose by audience. Engineers usually want DAQIRI and "
                       "the learning paths.")
    if step == "dive_daqiri":
        b = recorded.reorder_benchmark()
        return Callout(
            "DAQIRI on the Spark, by itself",
            "The software reorder benchmark ran over loopback on the GB10 for the default "
            "10 second window.",
            "It shows DAQIRI keeps up with no timeouts. It is loopback, not ConnectX-7 at "
            "line rate.",
            [("packets", f"{b['packets'] / 1e6:.1f} million", "measured"),
             ("throughput", f"about {b['gbps']:.0f} Gb/s", "measured"),
             ("timeouts", str(b["timeouts"]), "measured"),
             ("ConnectX-7 line rate", "not measured", "notbuilt")])
    if step == "dive_security":
        return Callout(
            "No open ports, no keys at the edge",
            "VPC Block Public Access blocks ingress. The WAN hop is an SSM session. Bedrock "
            "and S3 are reached through private endpoints.",
            "The edge holds no AWS credentials. It speaks a framed TCP protocol to the "
            "receiver and nothing else.")
    if step == "dive_learning":
        hi, lo = recorded.decider_margin()
        return Callout(
            "Two ways to learn a new compound",
            "The CNN learns by retraining in the cloud. The Decider learns when the library "
            "text gains an entry.",
            "Retraining costs GPU seconds. Editing text costs nothing, but each window costs "
            "about 113 milliseconds.",
            [("Decider calibration margin", f"{hi} vs {lo}", "estimate")])
    if step == "dive_real":
        return Callout(
            "What is real and what is synthetic",
            "The spectra are synthetic, with a cleanly separated novel compound. DAQIRI, the "
            "Spark, the WAN path, Claude, the GPU retrain and S3 are real.",
            "Perfect scores here mean the task is easy. They do not mean the problem is "
            "solved.")
    if step == "dive_next":
        return Callout(
            "Next: an autonomous AI researcher",
            f"The next step plugs in {AUTO_RESEARCHER_OWNER}: it reads, proposes "
            "experiments, runs them on the edge through this loop, and keeps what it learns.",
            "None of that integration is built yet.",
            [("status", "not built", "notbuilt")])
    if step == "final":
        return Callout("Before and after", "Every cell comes from a run summary or the "
                       "recorded result files.", "Colors show where each number came from.")
    return None


NOTES: dict[str, list[str]] = {
    "mode": ["Pick LIVE if the preflight was green in the last five minutes.",
             "Pick REPLAY for a mixed audience or a shaky network.",
             "Press r at any point to fall back to REPLAY without losing your place."],
    "preflight": ["If the tunnel is down, do not debug live. Choose REPLAY.",
                  "The restart command is on screen. Run it in the second terminal."],
    "request": ["Read the request out loud. Ask: how would a scientist find the right "
                "instrument today?",
                "Custom requests work, but the preset is the one we rehearsed."],
    "registry": ["Point at the confidence and the source on each edge.",
               "Say plainly: the overlay is inferred at 0.5, and the rates are estimates.",
               "The latency facet is the gap. That is our opening."],
    "warmup": ["Run this about 10 minutes before the meeting.",
               "Preflight only checks both tunnels. Bootstrap also publishes a fresh v0 now, "
               "so the live bootstrap step has no dead air."],
    "gate": ["Engineering audience: choose Both. Mixed audience: choose CNN.",
             "Same stream, seed 7, every time. The 0.448 gate was set on seed 11 and scored "
             "on seed 7.",
             "Live timing: CNN loop about 106 s, Decider loop about 181 s, both about 5 min.",
             "Mention the Decider gate came from one calibration run. Margin 0.483 vs 0.412."],
    "bootstrap": ["v0 knows four signatures. It has never seen the novel compound."],
    "run1": ["Same stream, seed 7. The emulator sends identical windows every run.",
             "Let the grid fill. Point at the orange cells: those are the novel compound.",
             "Decider path: DAQIRI buffers the stream while the slower gate works. No loss.",
             "Press c to show the callout if you want the numbers on screen."],
    "escalations": ["Ask: what should the cloud do with these?",
                    "Choose Send to the outer loop. Skip only if you are short on time."],
    "outer": ["Claude never saw the ground truth. It is only used to score afterward.",
              "Read the example peaks against the true peaks.",
              "Point at the sha256. The edge refuses a bundle whose hash does not match."],
    "run2": ["Same stream, same seed. Only the bundle changed.",
             "Watch for zero orange cells."],
    "results": ["Land it: 25 percent to 0 percent, and the novel compound decided at the edge.",
                "Then say the caveats. Synthetic data, easy task."],
    "deepdives": ["NVIDIA engineers: DAQIRI on the Spark, then the learning paths.",
                  "Security folks: the security path.",
                  "Always end on the final table."],
    "dive_daqiri": ["Loopback, not ConnectX-7. Say it before they ask."],
    "dive_security": ["Block Public Access is account-level, set to block ingress."],
    "dive_learning": ["The interesting question for NVIDIA: which gate for which instrument?"],
    "dive_real": ["Say this one plainly. It builds the trust the rest of the demo runs on."],
    "dive_next": ["Not built. Frame it as the ask: who wants to build it with us?"],
    "final": ["Stop talking. Let them read the table. Take questions."],
}


DIVE_OPTIONS = [
    ("dive_daqiri", "DAQIRI on the Spark: reorder benchmark"),
    ("dive_security", "The security path"),
    ("dive_learning", "Two learning paths side by side"),
    ("dive_real", "What is real vs synthetic"),
    ("dive_next", "Next step: Autonomous AI Researcher (not built)"),
    ("final", "Final before / after results table"),
]
