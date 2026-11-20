"""Edge inner loop for the closed-loop demo (docs/CLOSED_LOOP_CONTRACT.md).

Per window of spectra:
  1. Gate each spectrum: smooth, max cosine similarity to the signature library
     (``unknown`` below similarity_threshold), else SpectralCNN softmax
     (``low_confidence`` below confidence_gate).
  2. If more than half the spectra are unknown or low_confidence, escalate the
     window. Otherwise, if the bundle carries window_similarity_floor, compare the
     window's mean spectrum with its class's floor and escalate a ``near_miss``.
     An escalation sends an ESCALATION frame (header + reduce_window chunk) to
     the cloud. Otherwise decide locally and log it.
At the end: MODEL_REQUEST; apply a MODEL reply only after its sha256 verifies
(keep the current bundle on mismatch); EOS; write a run summary JSON.

Sources:
  * simulation -- in-process emulator (instrument.spectra), synthetic spectra.
  * daqiri     -- real DAQIRI UDP RX (configs/daqiri_spark_udp.yaml), fed by
                  instrument/udp_emitter.py on loopback.

Fail closed: with no verified bundle in --model-dir the edge refuses to triage.
--bootstrap-local trains a throwaway local bundle (tests only; labeled as such).
The edge holds no AWS credentials; it only speaks the frame protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from collections import Counter

import numpy as np

try:
    from edge.protocol import (FrameKind, encode_frame, pack_blob, read_frame,
                               recv_exactly_from_socket, unpack_blob)
    from edge.reduce import RawPacket, reduce_window
    from edge import signature_library as sl
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from edge.protocol import (FrameKind, encode_frame, pack_blob, read_frame,
                               recv_exactly_from_socket, unpack_blob)
    from edge.reduce import RawPacket, reduce_window
    from edge import signature_library as sl


class FailClosed(RuntimeError):
    """The edge refuses to triage (no verified bundle, or no inference runtime)."""


# --- gate --------------------------------------------------------------------

class EdgeGate:
    """Signature-library novelty + CNN confidence gate built from one bundle."""

    def __init__(self, bundle: bytes, device: str | None = None, fast: bool = False,
                 pad_batch: int | None = None):
        """fast=True (CUDA only): run the CNN compiled (torch.compile) and fully in
        bfloat16. On the GB10 this cut CNN time per 32-spectrum window from about
        0.22 to 0.08 ms with no decision changes against fp32 on the test pool
        (bench/gate_microbench.py). Off by default; validate on your data first.

        pad_batch: pad every gate_windows() call to this many windows, so a compiled
        model sees one input shape and compiles once instead of per batch size.
        """
        self.meta, state = sl.parse_bundle(bundle)
        try:
            import torch
        except Exception as exc:  # noqa: BLE001
            raise FailClosed(f"torch unavailable ({exc}); refusing triage") from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = sl.load_model(self.meta, state, self.device)
        self.fast = bool(fast) and self.device.startswith("cuda")
        self.pad_batch = int(pad_batch) if pad_batch else None
        if self.fast:
            self.model = torch.compile(self.model.to(torch.bfloat16),
                                       mode="max-autotune-no-cudagraphs", dynamic=False)
        self.library = sl.SignatureLibrary.from_meta(
            self.meta["signature_library"], int(self.meta.get("smooth_kernel", sl.SMOOTH_KERNEL)))
        self.model_id = self.meta["model_id"]
        self.width = int(self.meta["width"])
        self.similarity_threshold = float(self.meta.get("similarity_threshold",
                                                        sl.DEFAULT_SIMILARITY_THRESHOLD))
        self.confidence_gate = float(self.meta.get("confidence_gate",
                                                   sl.DEFAULT_CONFIDENCE_GATE))
        # Per-class near-miss floors on window-mean similarity (absent in older
        # bundles: no near-miss check, the original two-stage gate).
        self.window_floors = {int(k): float(v) for k, v in
                              (self.meta.get("window_similarity_floor") or {}).items()}
        # One untimed warm-up window so CUDA init/kernel selection is not
        # counted as gate latency; its cost is reported separately.
        t0 = time.perf_counter()
        zeros = np.zeros((32, int(self.meta["width"])), dtype=np.float32)
        self.gate_window(zeros)
        if self.pad_batch:  # compile the padded batch shape too, before timing starts
            self.gate_windows([zeros] * self.pad_batch)
        self.warmup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    def _score(self, spectra: np.ndarray, pad_rows: int = 0
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-spectrum (max library similarity, CNN confidence, CNN class) in one pass.

        pad_rows zero rows are appended to the CNN input only (fixed shape for a
        compiled model) and dropped from the outputs.
        """
        torch = self._torch
        real = len(spectra)
        sim, _ = self.library.max_similarity(spectra)
        x_np = np.ascontiguousarray(spectra, dtype=np.float32)
        if pad_rows:
            x_np = np.concatenate([x_np, np.zeros((pad_rows, x_np.shape[1]), np.float32)])
        with torch.no_grad():
            x = torch.from_numpy(x_np).to(self.device)
            logits = self.model(x.to(torch.bfloat16)) if self.fast else self.model(x)
            probs = torch.softmax(logits.float(), dim=1)
            conf_t, pred_t = probs.max(dim=1)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            conf = conf_t.cpu().numpy()[:real]
            pred = pred_t.cpu().numpy()[:real]
        return sim, conf, pred

    def _decide(self, sim: np.ndarray, conf: np.ndarray, pred: np.ndarray,
                latency_ms: float, spectra: np.ndarray | None = None) -> dict:
        unknown = sim < self.similarity_threshold
        low = (~unknown) & (conf < self.confidence_gate)
        n = len(sim)
        n_unknown, n_low = int(unknown.sum()), int(low.sum())
        escalate = (n_unknown + n_low) > n / 2
        reason = ("unknown" if n_unknown >= n_low else "low_confidence") if escalate else None
        out = {}
        if self.window_floors and spectra is not None:
            # Stage 3: a window that passes spectrum by spectrum but whose mean
            # sits below its class's calibrated floor is a near miss (e.g. a
            # known compound with one peak slightly shifted).
            w_sim, w_cls = self.library.window_similarity(spectra)
            floor = self.window_floors.get(w_cls)
            out = {"window_similarity": round(w_sim, 4), "window_floor": floor}
            if not escalate and floor is not None and w_sim < floor:
                escalate, reason = True, "near_miss"
        return {
            "predicted": int(Counter(pred.tolist()).most_common(1)[0][0]),
            "confidence": round(float(conf.mean()), 4),
            "max_similarity": round(float(sim.mean()), 4),
            "n": n, "n_unknown": n_unknown, "n_low_confidence": n_low,
            "escalate": bool(escalate),
            "reason": reason,
            "latency_ms": latency_ms,
            **out,
        }

    def gate_window(self, spectra: np.ndarray) -> dict:
        t0 = time.perf_counter()
        sim, conf, pred = self._score(spectra)
        return self._decide(sim, conf, pred, (time.perf_counter() - t0) * 1000.0, spectra)

    def gate_windows(self, windows: list[np.ndarray]) -> list[dict]:
        """Gate several windows with one forward pass and one GPU sync.

        Each window gets exactly the decision gate_window() would give it (the
        library check and the CNN score every spectrum independently). Its
        latency_ms is the batch time divided by the number of windows;
        batch_latency_ms carries the whole call.
        """
        if not windows:
            return []
        t0 = time.perf_counter()
        sizes = [len(w) for w in windows]
        stacked = np.concatenate(windows, axis=0)
        pad_rows = 0
        if self.pad_batch and len(windows) < self.pad_batch:
            pad_rows = (self.pad_batch - len(windows)) * sizes[0]
        sim, conf, pred = self._score(stacked, pad_rows)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        out, i = [], 0
        for w, n in zip(windows, sizes):
            d = self._decide(sim[i:i + n], conf[i:i + n], pred[i:i + n], batch_ms / len(sizes), w)
            d["batch_latency_ms"] = batch_ms
            d["batch_windows"] = len(sizes)
            out.append(d)
            i += n
        return out


class DeciderGate:
    """Strands Decider 2B as the edge gate, same interface as :class:`EdgeGate`.

    The Decider gets no task training. Its knowledge is the signature library
    of the applied bundle, rendered as text in each request: when the outer
    loop publishes a bundle with a new compound, the Decider sees it on the
    next run with no retraining. Thresholds come from a calibration run on a
    separate seed (data/results/decider_spark/RESULTS.md), not the test data.
    """

    def __init__(self, bundle: bytes, device: str | None = None,
                 confidence_gate: float = 0.448, match_gate: float = 0.5,
                 checkpoint: str | None = None, engine=None, max_peaks: int = 4):
        from edge import decider_bench as db

        self._db = db
        self.meta, _state = sl.parse_bundle(bundle)
        self.model_id = self.meta["model_id"]
        self.width = int(self.meta["width"])
        self.max_peaks = int(max_peaks)  # signatures with more peaks need a larger value
        self.confidence_gate = float(confidence_gate)
        self.match_gate = float(match_gate)
        # Library: peak positions read off each class prototype in the bundle.
        self.library: dict[str, list[float]] = {}
        self.name_to_class: dict[str, int] = {}
        for cls, entry in sorted(self.meta["signature_library"].items(), key=lambda kv: int(kv[0])):
            name = entry.get("name") or self.meta["class_names"].get(cls, f"class-{cls}")
            self.library[name] = db.detect_peaks(np.asarray(entry["prototype"], dtype=np.float32),
                                                 k=self.max_peaks)
            self.name_to_class[name] = int(cls)
        if engine is None:
            try:
                from strands_decider.infer import load_engine
            except Exception as exc:  # noqa: BLE001
                raise FailClosed(f"strands-decider unavailable ({exc}); refusing triage") from exc
            self.device = device or "cuda"
            t0 = time.perf_counter()
            engine = load_engine(checkpoint or db.CHECKPOINT, device=self.device)
            self.load_s = round(time.perf_counter() - t0, 1)
        else:  # injected (tests)
            self.device = device or "test"
            self.load_s = 0.0
        self.engine = engine
        t0 = time.perf_counter()
        self.engine.evaluate(db.build_request([0.5], self.library))  # untimed warm-up
        self.warmup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    def gate_window(self, spectra: np.ndarray) -> dict:
        db = self._db
        t0 = time.perf_counter()
        peaks = db.detect_peaks(spectra, k=self.max_peaks)
        resp = self.engine.evaluate(db.build_request(peaks, self.library))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        sig, known = resp.answers["signature"], resp.answers["is_known"]
        conf, p_match = float(sig.confidence), float(known.noul)
        unknown = sig.choice == "none" or p_match < self.match_gate
        low = (not unknown) and conf < self.confidence_gate
        escalate = unknown or low
        return {
            "predicted": self.name_to_class.get(sig.choice, -1),
            "confidence": round(conf, 4),
            "max_similarity": round(p_match, 4),  # P(match) stands in for similarity
            "n": len(spectra), "n_unknown": len(spectra) if unknown else 0,
            "n_low_confidence": len(spectra) if low else 0,
            "escalate": bool(escalate),
            "reason": ("unknown" if unknown else "low_confidence") if escalate else None,
            "latency_ms": latency_ms,
            "decider_choice": sig.choice, "decider_peaks": peaks,
        }


def load_applied_gate(model_dir: str, device: str | None = None, engine: str = "cnn",
                      **gate_kwargs):
    """Load the verified applied bundle as a gate. gate_kwargs go to the gate:
    DeciderGate thresholds for engine="decider"; fast / pad_batch for the CNN."""
    try:
        cur = sl.read_current(model_dir)
    except sl.BundleError as exc:
        raise FailClosed(f"applied bundle failed verification: {exc}") from exc
    if cur is None:
        raise FailClosed(f"no verified model bundle in {model_dir}; refusing triage "
                         "(pull the v0 bundle with --pull-first)")
    if engine == "decider":
        return DeciderGate(cur[1], device, **gate_kwargs)
    return EdgeGate(cur[1], device, **gate_kwargs)


# --- cloud link ----------------------------------------------------------------

class CloudLink:
    """One TCP connection to the receiver carrying closed-loop frames."""

    def __init__(self, host: str, port: int, timeout: float = 30.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._recv = recv_exactly_from_socket(self.sock)

    def send_escalation(self, header: dict, chunk: bytes) -> None:
        self.sock.sendall(encode_frame(FrameKind.ESCALATION, pack_blob(header, chunk)))

    def request_model(self, current_model_id: str | None) -> tuple[FrameKind, dict, bytes]:
        self.sock.sendall(encode_frame(FrameKind.MODEL_REQUEST,
                                       pack_blob({"current_model_id": current_model_id})))
        kind, payload = read_frame(self._recv)
        if kind not in (FrameKind.MODEL, FrameKind.NO_UPDATE):
            raise RuntimeError(f"unexpected reply to MODEL_REQUEST: {kind.name}")
        header, body = unpack_blob(payload)
        return kind, header, body

    def close(self, send_eos: bool = True) -> None:
        try:
            if send_eos:
                self.sock.sendall(encode_frame(FrameKind.EOS, b""))
        finally:
            self.sock.close()


def apply_model_reply(model_dir: str, kind: FrameKind, header: dict, body: bytes) -> dict:
    """Apply a MODEL reply only if the sha256 (and byte count) verify."""
    if kind == FrameKind.NO_UPDATE:
        return {"result": "no_update", "model_id": header.get("model_id")}
    if int(header.get("bytes", len(body))) != len(body):
        return {"result": "rejected", "error": "byte count mismatch",
                "offered_model_id": header.get("model_id")}
    try:
        cur = sl.write_current(model_dir, body, str(header.get("sha256", "")))
    except sl.BundleError as exc:
        return {"result": "rejected", "error": str(exc),
                "offered_model_id": header.get("model_id")}
    return {"result": "applied", "model_id": cur["model_id"], "sha256": cur["sha256"]}


def pull_model(args, current_model_id: str | None) -> dict:
    link = CloudLink(args.cloud_host, args.cloud_port, args.timeout)
    try:
        kind, header, body = link.request_model(current_model_id)
        return apply_model_reply(args.model_dir, kind, header, body)
    finally:
        link.close()


# --- sources ---------------------------------------------------------------------

def simulation_source(args, spec=None):
    """In-process emulator. Yields (window, packets, ground_truth).

    ``spec`` (instrument.dataset_spec.DatasetSpec) picks the emulated dataset's
    peak table and label space; None keeps the shipped emulator.
    """
    from instrument.spectra import emit_closed_loop_run

    kw = {}
    if spec is not None:
        kw = {"known_classes": spec.known_ids, "novel_class": spec.novel_class,
              "signatures": spec.all_signatures}
    for w, (packets, label) in enumerate(emit_closed_loop_run(
            args.windows, args.packets_per_window, args.width, seed=args.seed,
            novel_fraction=args.novel_fraction, **kw)):
        yield w, packets, int(label)


class DaqiriUdpSource:
    """Real DAQIRI UDP RX: datagrams (seq, window, float32 x width) -> windows.

    Lifecycle verified against DAQIRI 2026.7.0: daqiri_init(path),
    get_port_id(name), get_rx_burst(port, q) -> (Status, burst),
    get_num_packets, get_packet_bytes(burst, idx) -> (Status, bytes),
    free_all_packets_and_burst_rx, shutdown.
    """

    def __init__(self, config_path: str, labels: list[int], packets_per_window: int,
                 width: int, interface: str = "udp_server", queue_id: int = 0,
                 idle_timeout: float = 5.0, start_timeout: float = 60.0,
                 ready_file: str | None = None):
        import daqiri

        self._d = daqiri
        self.labels = labels
        self.ppw = packets_per_window
        self.width = width
        self.idle_timeout = idle_timeout
        self.start_timeout = start_timeout
        self.stats = {"packets": 0, "bytes": 0, "bad_datagrams": 0, "duplicates": 0,
                      "partial_windows": 0, "missing_windows": 0, "bursts": 0,
                      "first_packet_s": None, "rx_elapsed_s": None}
        if daqiri.daqiri_init(config_path) != daqiri.Status.SUCCESS:
            raise RuntimeError(f"daqiri_init failed for {config_path}")
        self._port = daqiri.get_port_id(interface)
        if self._port < 0:
            daqiri.shutdown()
            raise RuntimeError(f"unknown DAQIRI interface name: {interface}")
        self._queue = queue_id
        if ready_file:
            with open(ready_file, "w") as f:
                f.write("ready\n")

    def __iter__(self):
        from instrument.udp_emitter import decode_datagram

        d = self._d
        expected = len(self.labels)
        buf: dict[int, dict[int, np.ndarray]] = {}
        done: set[int] = set()
        t_start = time.time()
        t_first = None
        last_rx = None

        def emit(w):
            rows = buf.pop(w)
            if len(rows) < self.ppw:
                self.stats["partial_windows"] += 1
            done.add(w)
            packets = [RawPacket(seq=s, samples=v) for s, v in sorted(rows.items())]
            return w, packets, int(self.labels[w])

        try:
            while len(done) < expected:
                status, burst = d.get_rx_burst(self._port, self._queue)
                now = time.time()
                if status != d.Status.SUCCESS or burst is None:
                    if last_rx is None and now - t_start > self.start_timeout:
                        break
                    if last_rx is not None and now - last_rx > self.idle_timeout:
                        break
                    time.sleep(0.0001)
                    continue
                complete = []
                try:
                    self.stats["bursts"] += 1
                    for idx in range(d.get_num_packets(burst)):
                        st, payload = d.get_packet_bytes(burst, idx)
                        if st != d.Status.SUCCESS:
                            self.stats["bad_datagrams"] += 1
                            continue
                        try:
                            seq, w, samples = decode_datagram(bytes(payload), self.width)
                        except ValueError:
                            self.stats["bad_datagrams"] += 1
                            continue
                        if w >= expected or w in done:
                            self.stats["bad_datagrams" if w >= expected else "duplicates"] += 1
                            continue
                        self.stats["packets"] += 1
                        self.stats["bytes"] += len(payload)
                        rows = buf.setdefault(w, {})
                        if seq in rows:
                            self.stats["duplicates"] += 1
                        rows[seq] = samples
                        if len(rows) == self.ppw:
                            complete.append(w)
                finally:
                    d.free_all_packets_and_burst_rx(burst)
                last_rx = now
                if t_first is None:
                    t_first = now
                    self.stats["first_packet_s"] = round(now - t_start, 3)
                for w in complete:
                    if w in buf:
                        yield emit(w)
            for w in sorted(buf):  # flush partial windows left after idle timeout
                yield emit(w)
            self.stats["missing_windows"] = expected - len(done)
            if t_first is not None and last_rx is not None:
                self.stats["rx_elapsed_s"] = round(last_rx - t_first, 3)
        finally:
            d.shutdown()


# --- run -------------------------------------------------------------------------

def _pct(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 3) if values else None


def run(args) -> dict:
    os.makedirs(args.out_dir, exist_ok=True)
    run_id = args.run_id or f"r-{int(time.time())}"

    from instrument.dataset_spec import load_spec

    spec = load_spec(getattr(args, "dataset_spec", None))
    custom_spec = bool(getattr(args, "dataset_spec", None))
    if args.packets_per_window is None:
        args.packets_per_window = spec.packets_per_window

    if args.bootstrap_local and sl.read_current(args.model_dir) is None:
        b = sl.bootstrap_bundle(spec.known_ids, width=args.width or spec.width, seed=args.seed,
                                signatures=spec.all_signatures, names=spec.names())
        sl.write_current(args.model_dir, b, sl.sha256_hex(b))

    pull_first = None
    if args.pull_first:
        cur = sl.read_current(args.model_dir)
        pull_first = pull_model(args, sl.parse_bundle(cur[1])[0]["model_id"] if cur else None)

    decider_kwargs = {}
    if args.gate_engine == "decider":
        decider_kwargs = {"confidence_gate": args.decider_gate,
                          "match_gate": args.decider_match_gate,
                          "checkpoint": args.decider_checkpoint,
                          "max_peaks": args.decider_max_peaks}
    gate = load_applied_gate(args.model_dir, args.device, args.gate_engine,
                             **decider_kwargs)  # fail closed
    model_id_before = gate.model_id
    # Spectrum length comes from the applied bundle unless --width pins it; a
    # mismatch would make every window fail inside the CNN, so refuse up front.
    if args.width is None:
        args.width = gate.width
    elif int(args.width) != gate.width:
        raise FailClosed(f"--width {args.width} does not match the applied bundle's width "
                         f"{gate.width}; retrain or drop --width")

    if args.source == "daqiri":
        with open(args.labels) as f:
            labels = json.load(f)["labels"]
        src = DaqiriUdpSource(args.daqiri_config, labels, args.packets_per_window,
                              args.width, args.daqiri_interface,
                              idle_timeout=args.idle_timeout, ready_file=args.ready_file)
        windows_iter = iter(src)
    else:
        src = None
        windows_iter = simulation_source(args, spec if custom_spec else None)

    link = CloudLink(args.cloud_host, args.cloud_port, args.timeout)
    decisions_path = os.path.join(args.out_dir, f"{run_id}_decisions.jsonl")
    latencies: list[float] = []
    per_class: dict[int, dict] = {}
    n_windows = n_local = n_esc = 0
    t0 = time.time()
    model_reply = None
    try:
        with open(decisions_path, "w") as log:
            for w, packets, gt in windows_iter:
                spectra = np.stack([p.samples for p in sorted(packets, key=lambda p: p.seq)])
                if spectra.shape[1] != gate.width:
                    raise FailClosed(f"window {w}: spectra have {spectra.shape[1]} bins, bundle "
                                     f"expects {gate.width}")
                g = gate.gate_window(spectra)
                latencies.append(g["latency_ms"])
                n_windows += 1
                pc = per_class.setdefault(gt, {"windows": 0, "local": 0, "escalated": 0,
                                               "local_correct": 0})
                pc["windows"] += 1
                rec = {"window": w, "ground_truth_for_scoring": gt, **g,
                       "latency_ms": round(g["latency_ms"], 3)}
                if g["escalate"]:
                    n_esc += 1
                    pc["escalated"] += 1
                    header = {
                        "run_id": run_id, "window": w,
                        "seq_lo": int(min(p.seq for p in packets)),
                        "seq_hi": int(max(p.seq for p in packets)),
                        "edge_model_id": gate.model_id, "predicted": g["predicted"],
                        "confidence": g["confidence"], "max_similarity": g["max_similarity"],
                        "reason": g["reason"], "ground_truth_for_scoring": gt,
                    }
                    if "window_similarity" in g:  # near-miss evidence for the reasoner
                        header["window_similarity"] = g["window_similarity"]
                        header["window_floor"] = g["window_floor"]
                    link.send_escalation(header, reduce_window(packets))
                    rec["decision"] = "escalated"
                else:
                    n_local += 1
                    pc["local"] += 1
                    pc["local_correct"] += int(g["predicted"] == gt)
                    rec["decision"] = "local"
                log.write(json.dumps(rec) + "\n")
        elapsed = time.time() - t0
        kind, header, body = link.request_model(gate.model_id)
        model_reply = apply_model_reply(args.model_dir, kind, header, body)
    finally:
        link.close()

    after = sl.read_current(args.model_dir)
    model_id_after = sl.parse_bundle(after[1])[0]["model_id"] if after else None
    for pc in per_class.values():
        pc["local_accuracy"] = round(pc["local_correct"] / pc["local"], 4) if pc["local"] else None
        pc["edge_correct_rate"] = round(pc["local_correct"] / pc["windows"], 4)
    summary = {
        "run_id": run_id,
        "data": ("synthetic spectra (instrument/spectra.py)" if not custom_spec else
                 f"synthetic spectra (instrument/spectra.py, dataset spec {spec.name!r})"),
        "width": int(args.width), "packets_per_window": int(args.packets_per_window),
        "source": "DAQIRI UDP RX" if args.source == "daqiri" else "simulation (in-process)",
        "windows": n_windows, "local": n_local, "escalated": n_esc,
        "escalation_rate": round(n_esc / n_windows, 4) if n_windows else None,
        "per_class": {str(k): v for k, v in sorted(per_class.items())},
        "gate_latency_ms": {"p50": _pct(latencies, 50), "p95": _pct(latencies, 95),
                            "max": round(max(latencies), 3) if latencies else None,
                            "warmup_excluded_ms": gate.warmup_ms},
        "model_id_before": model_id_before, "model_id_after": model_id_after,
        "model_reply": model_reply, "pull_first": pull_first,
        "device": gate.device, "elapsed_s": round(elapsed, 3),
        "gate_engine": args.gate_engine,
        "gate_thresholds": ({"confidence_gate": gate.confidence_gate,
                             "match_gate": gate.match_gate,
                             "library": gate.library, "model_load_s": gate.load_s}
                            if args.gate_engine == "decider" else
                            {"confidence_gate": gate.confidence_gate,
                             "similarity_threshold": gate.similarity_threshold}),
        "decisions_log": decisions_path,
        "bootstrap_local": bool(args.bootstrap_local),
    }
    if src is not None:
        summary["daqiri_rx"] = src.stats
    path = args.summary or os.path.join(args.out_dir, f"{run_id}_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    summary["summary_path"] = path
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Edge inner loop (closed-loop demo)")
    p.add_argument("--source", choices=["simulation", "daqiri"], default="simulation")
    p.add_argument("--gate-engine", choices=["cnn", "decider"], default="cnn",
                   help="cnn: library + CNN (0.3 ms); decider: Strands Decider 2B (~110 ms)")
    p.add_argument("--decider-gate", type=float, default=0.448,
                   help="choice confidence gate, set on calibration seed 11")
    p.add_argument("--decider-match-gate", type=float, default=0.5)
    p.add_argument("--decider-checkpoint", default=None)
    p.add_argument("--decider-max-peaks", type=int, default=4,
                   help="peaks detected per window/prototype for the Decider prompt")
    p.add_argument("--dataset-spec", default=None,
                   help="JSON dataset spec (instrument/dataset_spec.py) for the simulation "
                        "source and --bootstrap-local; default: shipped emulator")
    p.add_argument("--daqiri-config", default="configs/daqiri_spark_udp.yaml")
    p.add_argument("--daqiri-interface", default="udp_server")
    p.add_argument("--labels", default=None, help="emitter ground-truth side file (daqiri)")
    p.add_argument("--ready-file", default=None, help="written after daqiri_init succeeds")
    p.add_argument("--idle-timeout", type=float, default=5.0)
    p.add_argument("--cloud-host", default="127.0.0.1")
    p.add_argument("--cloud-port", type=int, default=9000)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--pull-first", action="store_true",
                   help="MODEL_REQUEST before triage (how the edge gets v0)")
    p.add_argument("--bootstrap-local", action="store_true",
                   help="TESTS ONLY: train a throwaway local bundle on the dataset spec's "
                        "known classes (4 by default) if none applied")
    p.add_argument("--device", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--windows", type=int, default=40)
    p.add_argument("--packets-per-window", type=int, default=None,
                   help="spectra per window (default: dataset spec, 32)")
    p.add_argument("--width", type=int, default=None,
                   help="spectrum bins (default: read from the applied model bundle)")
    p.add_argument("--novel-fraction", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-dir", default="data/results/edge")
    p.add_argument("--summary", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.source == "daqiri" and not args.labels:
        print("--source daqiri needs --labels (emitter ground-truth file)", file=sys.stderr)
        return 2
    try:
        summary = run(args)
    except FailClosed as exc:
        print(f"FAIL CLOSED: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
