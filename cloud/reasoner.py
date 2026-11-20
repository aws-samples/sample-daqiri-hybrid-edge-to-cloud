"""Cloud reasoner: Claude on Amazon Bedrock for escalated spectra.

Scenario 2 (inference), System-2 half. When the edge decider (edge/decider.py)
is NOT confident — a novel, ambiguous, or low-quality spectrum — it escalates
here. This performs full reasoning over the anomalous spectrum and returns a
STRUCTURED verdict + recommended action. Deep and deliberate; invoked only for
the ~5% the edge cannot settle, which is what keeps it economical.

Honesty / safety design (matches the rest of the stack):
  * The real Bedrock call is GATED behind --live. Without it (the default), a
    clearly-LABELED canned reasoning response is returned so the demo always
    runs and no one mistakes a stub for a real model call.
  * With --live it invokes Claude via boto3 bedrock-runtime, resolving AWS
    credentials from the environment's profile the sanctioned way (the agent
    never handles credential material; the SDK resolves a profile). Requires
    Bedrock model access enabled on the account and incurs real spend.

The reasoner returns a dict: {diagnosis, action, recommended_step, confidence,
source}. `source` is "bedrock:<model>" for a real call or "canned-fallback" so
the provenance is never ambiguous.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap

# Cross-region inference profile for Claude Sonnet 4.5, verified invokable in
# us-west-2. Override with --model for another account/region.
DEFAULT_CLAUDE_MODEL = "us.anthropic.claude-sonnet-5-5"
VERDICT_MAX_TOKENS = 2000
# Peak-match tolerance for a window the edge escalated as near_miss. The edge's
# window-mean floor catches peak shifts of about 0.01 and more, so matching such
# a window at the general 0.03 would undo the catch. Peak positions picked from
# a clean known window's mean are off by up to about 0.007 (p99, 200 windows per
# class), so 0.008 is the tightest tolerance that keeps clean windows matching.
# It cannot resolve every 0.01 shift; the edge's whole-spectrum check can, which
# is why near-miss windows are held for a person rather than trained on.
NEAR_MISS_TOL = 0.008


SYSTEM_PROMPT = (
    "You are an autonomous mass-spectrometry analyst supervising an edge "
    "instrument. A fast edge decision model escalated a spectrum it could not "
    "confidently classify. Reason over the spectrum's peak summary, diagnose "
    "whether it is a novel signature, a co-eluting mixture, or a quality "
    "problem, and recommend ONE next instrument action from this allowed set: "
    "[CONTINUE_SCAN, TRIGGER_MS3_FRAGMENTATION, DILUTE_AND_RESCAN, FLAG_FOR_HUMAN]. "
    "Respond ONLY with a compact JSON object with keys: diagnosis (string), "
    "action (one of the allowed set), recommended_step (string), confidence (0-1)."
)


def _prompt_for(spectrum_state: dict) -> str:
    return (
        "The edge decider escalated this reduced spectrum (low confidence / "
        "possible anomaly). Peak summary follows.\n\n"
        f"{json.dumps(spectrum_state, indent=2)}\n\n"
        "Diagnose and recommend one allowed action. JSON only."
    )


def reason_live(spectrum_state: dict, model: str, region: str) -> dict:
    """Invoke Claude on Bedrock. Credentials resolve from the env profile (SDK-side)."""
    import boto3  # lazy

    client = boto3.client("bedrock-runtime", region_name=region)
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": _prompt_for(spectrum_state)}],
    }
    resp = client.invoke_model(modelId=model, body=json.dumps(body))
    payload = json.loads(resp["body"].read())
    text = "".join(block.get("text", "") for block in payload.get("content", []))
    verdict = _parse_json_verdict(text)
    verdict["source"] = f"bedrock:{model}"
    return verdict


def _parse_json_verdict(text: str) -> dict:
    """Extract the JSON object from the model's reply; tolerate prose around it."""
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    return {"diagnosis": text.strip()[:500], "action": "FLAG_FOR_HUMAN",
            "recommended_step": "model reply was not valid JSON; human review",
            "confidence": 0.0}


def reason_fallback(spectrum_state: dict) -> dict:
    """Clearly-labeled canned verdict for the gated (no-Bedrock) path."""
    peaks = spectrum_state.get("peaks", [])
    spread = len({round(p.get("pos", 0), 1) for p in peaks})
    # A plausible, deterministic verdict — explicitly marked as NOT a model call.
    if spread >= 4:
        diagnosis = ("Peaks span multiple signature bands — consistent with a "
                     "co-eluting mixture rather than a single known signature.")
        action = "TRIGGER_MS3_FRAGMENTATION"
        step = "Fragment the dominant precursor to resolve the overlapping species."
    else:
        diagnosis = ("Low-confidence match with elevated noise — likely a quality "
                     "problem rather than a true novel signature.")
        action = "DILUTE_AND_RESCAN"
        step = "Dilute and re-acquire to improve signal-to-noise before classifying."
    return {"diagnosis": diagnosis, "action": action, "recommended_step": step,
            "confidence": 0.0, "source": "canned-fallback"}


def reason(spectrum_state: dict, live: bool, model: str, region: str) -> dict:
    """Entry point: real Bedrock reasoning when live, labeled fallback otherwise."""
    if live:
        try:
            return reason_live(spectrum_state, model, region)
        except Exception as exc:  # noqa: BLE001 - surface + fall back, never fake
            fb = reason_fallback(spectrum_state)
            fb["source"] = f"canned-fallback (live call failed: {type(exc).__name__})"
            return fb
    return reason_fallback(spectrum_state)


# ---------------------------------------------------------------------------
# Closed-loop verdict (docs/CLOSED_LOOP_CONTRACT.md, "Outer loop" step 2)
# ---------------------------------------------------------------------------

ALLOWED_ACTIONS = ("CONTINUE_SCAN", "TRIGGER_MS3_FRAGMENTATION",
                   "DILUTE_AND_RESCAN", "FLAG_FOR_HUMAN")

VERDICT_SYSTEM_PROMPT = (
    "You are an autonomous mass-spectrometry analyst supervising an edge "
    "instrument. The edge classifier escalated a window of spectra it could not "
    "decide. You get the peak positions (fractions of the spectrum width, 0-1) "
    "of the window's mean spectrum and the peak positions of every KNOWN "
    "signature in the library. Decide whether the window matches one known "
    "signature (all its peaks line up with that signature's peaks within about "
    "0.03 and no large extra peaks) or is a NOVEL compound. The state's "
    "edge_reason says why the edge escalated. If it is near_miss, the edge "
    "compared the whole window's mean spectrum with its closest known "
    "signature and found it below that class's calibrated floor "
    "(edge_window_similarity below edge_window_floor), even though each "
    "spectrum resembled the signature. That whole-spectrum check resolves "
    "smaller shifts than these peak positions, whose own error is up to about "
    "0.007. For a near_miss, treat the window as the known signature only if "
    "every peak lies within about 0.008 of it; any peak offset by more means a "
    "different compound (is_novel true, action FLAG_FOR_HUMAN). "
    "Respond ONLY with a "
    "compact JSON object with keys: is_novel (bool), matches_known_class "
    "(integer class id or null), peaks (list of peak positions you relied on), "
    "proposed_label (short string), action (one of CONTINUE_SCAN, "
    "TRIGGER_MS3_FRAGMENTATION, DILUTE_AND_RESCAN, FLAG_FOR_HUMAN), "
    "rationale (one or two sentences)."
)


def peak_summary(spectrum, max_peaks: int = 8) -> list[dict]:
    """Peaks of a (mean) spectrum as [{"pos": frac, "height": h}], tallest first.

    Light moving-average smoothing, then local maxima above half of the tallest
    peak. Positions are fractions of the width so they compare directly with the
    signature library's peak positions.
    """
    import numpy as np

    x = np.asarray(spectrum, dtype=np.float32)
    n = len(x)
    k = 5
    sm = np.convolve(x, np.ones(k, dtype=np.float32) / k, mode="same")
    floor = 0.5 * float(sm.max()) if n else 0.0
    peaks = []
    for i in range(1, n - 1):
        if sm[i] >= floor and sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]:
            peaks.append({"pos": round(i / max(n - 1, 1), 4), "height": round(float(sm[i]), 4)})
    # Merge peaks closer than 1% of the width (keep the taller one).
    merged: list[dict] = []
    for p in sorted(peaks, key=lambda d: d["pos"]):
        if merged and p["pos"] - merged[-1]["pos"] < 0.01:
            if p["height"] > merged[-1]["height"]:
                merged[-1] = p
        else:
            merged.append(p)
    return sorted(merged, key=lambda d: -d["height"])[:max_peaks]


def _verdict_prompt(state: dict, known_library: dict) -> str:
    return (
        "Escalated window peak summary:\n"
        f"{json.dumps(state, indent=2)}\n\n"
        "Known signature library (class id -> name and peak positions):\n"
        f"{json.dumps(known_library, indent=2)}\n\n"
        "Return the JSON verdict only."
    )


def normalize_verdict(raw: dict, known_ids) -> dict:
    """Coerce a model reply into the contract schema. Raises ValueError if unusable."""
    if not isinstance(raw, dict) or "is_novel" not in raw:
        raise ValueError("verdict missing is_novel")
    is_novel = bool(raw["is_novel"])
    m = raw.get("matches_known_class")
    try:
        m = int(m) if m is not None else None
    except (TypeError, ValueError):
        m = None
    known = {int(k) for k in known_ids}
    if m is not None and m not in known:
        m = None
    if is_novel:
        m = None
    action = raw.get("action")
    if action not in ALLOWED_ACTIONS:
        action = "FLAG_FOR_HUMAN"
    peaks = raw.get("peaks") or []
    return {
        "is_novel": is_novel,
        "matches_known_class": m,
        "peaks": peaks if isinstance(peaks, list) else [peaks],
        "proposed_label": str(raw.get("proposed_label") or ("novel-1" if is_novel else "")),
        "action": action,
        "rationale": str(raw.get("rationale") or ""),
    }


def verdict_live(state: dict, known_library: dict, model: str, region: str,
                 system_prompt: str | None = None) -> dict:
    """Ask Claude on Bedrock for a contract verdict. Raises on any failure.

    system_prompt overrides VERDICT_SYSTEM_PROMPT (e.g. another technique or
    match tolerance); it must still ask for the same JSON keys.
    """
    import boto3  # lazy

    client = boto3.client("bedrock-runtime", region_name=region)
    # No "temperature": newer Claude models on Bedrock reject it. max_tokens leaves
    # room for thinking tokens, which count toward it on models that think.
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": VERDICT_MAX_TOKENS,
        "system": system_prompt or VERDICT_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": _verdict_prompt(state, known_library)}],
    }
    resp = client.invoke_model(modelId=model, body=json.dumps(body))
    payload = json.loads(resp["body"].read())
    if payload.get("stop_reason") == "max_tokens":
        raise ValueError(f"model reply was cut off at max_tokens={VERDICT_MAX_TOKENS}")
    text = "".join(b.get("text", "") for b in payload.get("content", [])
                   if b.get("type", "text") == "text")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model reply had no JSON object")
    v = normalize_verdict(json.loads(text[start : end + 1]), known_library.keys())
    v["source"] = f"bedrock:{model}"
    usage = payload.get("usage") or {}
    v["usage"] = {"input_tokens": usage.get("input_tokens"),
                  "output_tokens": usage.get("output_tokens")}
    return v


def _lib_entry(known_library: dict, cid: int) -> dict:
    return known_library.get(str(cid)) or known_library[cid]


def verdict_fallback(state: dict, known_library: dict, tol: float = 0.03) -> dict:
    """Deterministic peak-matching verdict, labeled source="fallback".

    NOT a model call. Used when --live is off or the Bedrock call fails, so the
    loop still runs and the summary says plainly that Claude did not decide.
    A near_miss window is matched at NEAR_MISS_TOL instead of tol.
    """
    near_miss = state.get("edge_reason") == "near_miss"
    if near_miss:
        tol = min(tol, NEAR_MISS_TOL)
    peaks = sorted(p["pos"] for p in state.get("peaks", []))
    best = None
    for cid, entry in known_library.items():
        sig = sorted(entry["peaks"])
        if len(sig) != len(peaks):
            continue
        if all(abs(a - b) <= tol for a, b in zip(sig, peaks)):
            best = int(cid)
            break
    is_novel = best is None
    return {
        "is_novel": is_novel,
        "matches_known_class": best,
        "peaks": peaks,
        "proposed_label": "novel-1" if is_novel else _lib_entry(known_library, best)["name"],
        "action": ("FLAG_FOR_HUMAN" if near_miss and is_novel else
                   "TRIGGER_MS3_FRAGMENTATION" if is_novel else "CONTINUE_SCAN"),
        "rationale": "fallback peak matching (not a model call)",
        "source": "fallback",
    }


def verdict(state: dict, known_library: dict, live: bool,
            model: str = DEFAULT_CLAUDE_MODEL, region: str = "us-west-2",
            system_prompt: str | None = None, tol: float = 0.03) -> dict:
    """Contract verdict. Real Claude when live; labeled fallback otherwise or on failure."""
    if live:
        try:
            return verdict_live(state, known_library, model, region, system_prompt)
        except Exception as exc:  # noqa: BLE001 - record the failure, never fake
            fb = verdict_fallback(state, known_library, tol)
            fb["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            return fb
    return verdict_fallback(state, known_library, tol)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DAQIRI cloud reasoner (Claude on Bedrock)")
    p.add_argument("--live", action="store_true",
                   help="invoke Claude on Bedrock (needs model access + spend); "
                        "default is the labeled canned fallback")
    p.add_argument("--model", default=DEFAULT_CLAUDE_MODEL)
    p.add_argument("--region", default="us-west-2")
    p.add_argument("--state-json", default=None,
                   help="spectrum peak-summary JSON; omit for a built-in example")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.state_json:
        state = json.loads(args.state_json)
    else:
        state = {"kind": "reduced-spectrum", "width": 256, "peaks": [
            {"pos": 0.12, "height": 0.9}, {"pos": 0.45, "height": 0.8},
            {"pos": 0.50, "height": 0.7}, {"pos": 0.85, "height": 0.95},
        ]}
    verdict = reason(state, args.live, args.model, args.region)
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
