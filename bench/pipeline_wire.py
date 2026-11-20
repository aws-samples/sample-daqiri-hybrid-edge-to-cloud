"""Our edge pipeline over the ConnectX-7 loopback cable, at a stepped offered rate.

Two halves, each run in one of the network namespaces NVIDIA's harness creates
(scripts/setup_cabled_loopback_netns.sh in the DAQIRI repo), so every datagram
leaves port 0 and comes back on port 1 over the cable:

  sender    (dq_wire_client, 10.250.0.1): synthetic spectra as UDP datagrams, the
            same format as instrument/udp_emitter.py, paced to --rate-gbps.
  receiver  (dq_wire_server, 10.250.0.2): real DAQIRI UDP RX, then either
            --mode ingest  receive + decode only (our Python ingest ceiling), or
            --mode gate    the edge path: assemble 32-spectrum windows, run the
                           CNN or Strands Decider gate, reduce escalated windows.
            --mode fft     assemble each window into a 32 x width image and run a
                           batched FFT (GPU when torch CUDA is present); fft-gate
                           adds the gate. See bench/FFT_STAGE.md.

Nothing is sent to the cloud; this measures the edge only. Spectra are synthetic.
The sender accepts only loopback or the 10.250.0.0/24 cable-namespace subnet.

    python -m bench.pipeline_wire receiver --mode gate --seconds 20 --out r.json --ready-file ready
    python -m bench.pipeline_wire sender --rate-gbps 1.0 --seconds 20 --out s.json --wait-for-file ready
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:  # pragma: no cover - script-path convenience
    sys.path.insert(0, HERE)

from instrument.spectra import closed_loop_labels, emit_closed_loop_run  # noqa: E402
from instrument.udp_emitter import DGRAM_HEADER, decode_datagram  # noqa: E402

CLIENT = "10.250.0.1"
SERVER = "10.250.0.2"
WIRE_NET = ipaddress.ip_network("10.250.0.0/24")
POOL_WINDOWS = 64  # distinct windows, reused cyclically; labels follow the same cycle


def _allowed(host: str) -> None:
    ip = ipaddress.ip_address(host)
    if not (ip.is_loopback or ip in WIRE_NET):
        raise SystemExit(f"refusing {host}: only loopback or the {WIRE_NET} cable namespaces")


def _pool(width: int, ppw: int, seed: int, novel_fraction: float):
    """Precomputed spectra (float32 bytes) and labels for POOL_WINDOWS windows."""
    labels = closed_loop_labels(POOL_WINDOWS, novel_fraction, seed)
    rows = []
    for packets, _label in emit_closed_loop_run(POOL_WINDOWS, ppw, width, seed=seed,
                                                novel_fraction=novel_fraction):
        rows.append([np.asarray(p.samples, dtype="<f4").tobytes() for p in packets])
    return rows, labels


# --- sender -----------------------------------------------------------------------

def sender(a) -> dict:
    dst_host, dst_port = a.dst.rsplit(":", 1)
    src_host, src_port = a.src.rsplit(":", 1)
    _allowed(dst_host)
    _allowed(src_host)
    rows, _ = _pool(a.width, a.ppw, a.seed, a.novel_fraction)
    if a.wait_for_file:
        deadline = time.time() + 120
        while not os.path.exists(a.wait_for_file):
            if time.time() > deadline:
                raise SystemExit(f"timed out waiting for {a.wait_for_file}")
            time.sleep(0.05)
    dgram_bytes = DGRAM_HEADER.size + 4 * a.width
    window_bytes = dgram_bytes * a.ppw
    # Pace per window: one window every window_s seconds at the target rate.
    window_s = (window_bytes * 8) / (a.rate_gbps * 1e9) if a.rate_gbps > 0 else 0.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    sock.bind((src_host, int(src_port)))
    dst = (dst_host, int(dst_port))
    sent = errors = w = 0
    t0 = time.perf_counter()
    end = t0 + a.seconds
    nxt = t0
    while True:
        now = time.perf_counter()
        if now >= end:
            break
        if window_s and now < nxt:
            if nxt - now > 0.0002:  # sleep for long gaps, spin for short ones
                time.sleep(min(nxt - now, 0.001))
            continue
        base = w * a.ppw
        for i, payload in enumerate(rows[w % POOL_WINDOWS]):
            try:
                sock.sendto(DGRAM_HEADER.pack(base + i, w) + payload, dst)
                sent += 1
            except OSError:
                errors += 1
        w += 1
        nxt += window_s
    elapsed = time.perf_counter() - t0
    sock.close()
    return {"role": "sender", "target_gbps": a.rate_gbps, "seconds": round(elapsed, 3),
            "datagrams_sent": sent, "windows_sent": w, "send_errors": errors,
            "datagram_bytes": dgram_bytes,
            "offered_gbps": round(sent * dgram_bytes * 8 / elapsed / 1e9, 4)}


# --- receiver ---------------------------------------------------------------------

DAQIRI_YAML = """%YAML 1.2
---
daqiri:
  cfg:
    version: 1
    stream_type: "socket"
    master_core: {master_core}
    debug: false
    log_level: "warn"
    memory_regions:
    - name: "SPECTRA_RX"
      kind: "host"
      affinity: 0
      num_bufs: {num_bufs}
      buf_size: {buf_size}
    interfaces:
    - name: udp_server
      address: {server}
      socket_config:
        mode: server
        local_addr: "udp://{server}:{port}"
        remote_addr: "udp://{client}:{client_port}"
        max_payload_size: {buf_size}
      rx:
        queues:
        - name: "Spectra_RX_Queue"
          id: 0
          cpu_core: {rx_core}
          batch_size: {batch}
          memory_regions:
            - "SPECTRA_RX"
"""


def _make_gate(a):
    from edge import signature_library as sl
    from edge.edge_loop import load_applied_gate

    model_dir = tempfile.mkdtemp(prefix="pw_model_")
    b = sl.bootstrap_bundle(list(range(4)), width=a.width, seed=a.seed)
    sl.write_current(model_dir, b, sl.sha256_hex(b))
    kw = {}
    if a.gate_engine == "decider":
        kw = {"confidence_gate": a.decider_gate, "match_gate": 0.5, "checkpoint": None}
    elif a.fast_gate or a.pad_batch:
        kw = {"fast": a.fast_gate, "pad_batch": a.pad_batch}
    return load_applied_gate(model_dir, a.device, a.gate_engine, **kw)


def receiver_opt(a, daqiri, port, gate, labels) -> dict:
    """Optimized edge path: a receive thread feeds a batched gate.

    The receive thread drains DAQIRI, reads samples as zero-copy views on each
    datagram, assembles windows and queues complete ones. The gate thread takes
    up to --gate-batch queued windows and scores them in one gate_windows() call
    (one forward pass, one GPU sync), then reduces the escalated ones. A full
    queue drops the window (counted) rather than stalling receive.
    """
    import queue
    import threading

    from edge.reduce import RawPacket, reduce_window

    q: queue.Queue = queue.Queue(maxsize=a.queue_windows)
    st = {"datagrams": 0, "bytes": 0, "bad": 0, "bursts": 0, "windows_complete": 0,
          "windows_partial_evicted": 0, "windows_dropped_queue_full": 0, "escalated": 0,
          "local": 0, "local_correct": 0, "gate_calls": 0}
    timing = {"t_first": None, "t_last": None, "rx": 0.0}
    rx_done = threading.Event()
    hdr = DGRAM_HEADER
    need = hdr.size + 4 * a.width

    def rx_loop():
        open_w: dict[int, dict[int, np.ndarray]] = {}
        t_start = time.perf_counter()
        try:
            while True:
                now = time.perf_counter()
                tf, tl = timing["t_first"], timing["t_last"]
                if tf is None and now - t_start > a.start_timeout:
                    break
                if tl is not None and now - tl > a.idle_timeout:
                    break
                if tf is not None and now - tf > a.seconds + 5:
                    break
                t0 = time.perf_counter()
                status, burst = daqiri.get_rx_burst(port, 0)
                if status != daqiri.Status.SUCCESS or burst is None:
                    continue
                complete = []
                try:
                    st["bursts"] += 1
                    for idx in range(daqiri.get_num_packets(burst)):
                        s, payload = daqiri.get_packet_bytes(burst, idx)
                        if s != daqiri.Status.SUCCESS:
                            st["bad"] += 1
                            continue
                        raw = bytes(payload)
                        st["datagrams"] += 1
                        st["bytes"] += len(raw)
                        if len(raw) < need:
                            st["bad"] += 1
                            continue
                        seq, w = hdr.unpack_from(raw, 0)
                        rows = open_w.setdefault(w, {})
                        rows[seq] = np.frombuffer(raw, dtype="<f4", count=a.width, offset=hdr.size)
                        if len(rows) == a.ppw:
                            complete.append(w)
                finally:
                    daqiri.free_all_packets_and_burst_rx(burst)
                t1 = time.perf_counter()
                if timing["t_first"] is None:
                    timing["t_first"] = t0
                timing["t_last"] = t1
                timing["rx"] += t1 - t0
                for w in complete:
                    rows = open_w.pop(w)
                    try:
                        q.put_nowait((w, rows))
                    except queue.Full:
                        st["windows_dropped_queue_full"] += 1
                if len(open_w) > 256:
                    for w in sorted(open_w)[:-128]:
                        open_w.pop(w)
                        st["windows_partial_evicted"] += 1
        finally:
            rx_done.set()

    t = threading.Thread(target=rx_loop, name="daqiri-rx", daemon=True)
    t.start()
    t_gate = t_reduce = 0.0
    lat: list[float] = []
    batch_sizes: list[int] = []
    while not (rx_done.is_set() and q.empty()):
        try:
            items = [q.get(timeout=0.05)]
        except queue.Empty:
            continue
        while len(items) < a.gate_batch:
            try:
                items.append(q.get_nowait())
            except queue.Empty:
                break
        wins = [np.stack([rows[k] for k in sorted(rows)]) for _w, rows in items]
        g0 = time.perf_counter()
        decisions = gate.gate_windows(wins)
        g1 = time.perf_counter()
        t_gate += g1 - g0
        st["gate_calls"] += 1
        batch_sizes.append(len(items))
        for (w, rows), d in zip(items, decisions):
            lat.append(d["latency_ms"])
            st["windows_complete"] += 1
            if d["escalate"]:
                st["escalated"] += 1
                reduce_window([RawPacket(seq=k, samples=rows[k]) for k in sorted(rows)])
            else:
                st["local"] += 1
                st["local_correct"] += int(d["predicted"] == labels[w % POOL_WINDOWS])
        t_reduce += time.perf_counter() - g1
    t.join(timeout=5)
    span = ((timing["t_last"] - timing["t_first"])
            if timing["t_first"] and timing["t_last"] else 0.0)
    out = {"role": "receiver", "mode": "gate-opt", "gate_engine": a.gate_engine, **st,
           "rx_span_s": round(span, 3),
           "delivered_gbps": round(st["bytes"] * 8 / span / 1e9, 4) if span else 0.0,
           "spectra_per_s": round(st["datagrams"] / span, 1) if span else 0.0,
           "busy_s": {"rx_decode_thread": round(timing["rx"], 3), "gate": round(t_gate, 3),
                      "reduce_and_bookkeeping": round(t_reduce, 3)},
           "gate_latency_ms": ({"p50": round(float(np.percentile(lat, 50)), 3),
                                "p95": round(float(np.percentile(lat, 95)), 3)} if lat else None),
           "gate_batch": {"max": a.gate_batch,
                          "mean": round(float(np.mean(batch_sizes)), 2) if batch_sizes else None},
           "device": getattr(gate, "device", None),
           "config": {"batch": a.batch, "num_bufs": a.num_bufs, "rx_core": a.rx_core,
                      "queue_windows": a.queue_windows}}
    if st["local"]:
        out["local_accuracy"] = round(st["local_correct"] / st["local"], 4)
    return out


def _gate_pending(pending, gate, labels, st, lat, t_gate, t_reduce, batch_sizes):
    """Score every pending window in one gate_windows() call; reduce the escalated."""
    from edge.reduce import RawPacket, reduce_window

    wins = [np.stack([rows[k] for k in sorted(rows)]) for _w, rows in pending]
    g0 = time.perf_counter()
    decisions = gate.gate_windows(wins)
    g1 = time.perf_counter()
    batch_sizes.append(len(pending))
    for (w, rows), d in zip(pending, decisions):
        lat.append(d["latency_ms"])
        st["windows_complete"] += 1
        if d["escalate"]:
            st["escalated"] += 1
            reduce_window([RawPacket(seq=k, samples=rows[k]) for k in sorted(rows)])
        else:
            st["local"] += 1
            st["local_correct"] += int(d["predicted"] == labels[w % POOL_WINDOWS])
    pending.clear()
    return t_gate + (g1 - g0), t_reduce + (time.perf_counter() - g1)


# --- FFT stage ("real data, image assembly, a simple task such as an FFT") --------
#
# --mode fft       receive, assemble each window into a 2-D image (ppw spectra x
#                  width bins, rows ordered by sequence), batched FFT over the bin
#                  axis (torch.fft.rfft on CUDA when available, else numpy on CPU),
#                  magnitude, then reduce the result to a per-window mean spectrum
#                  that comes back to the host.
# --mode fft-gate  the same, then the existing gate on the assembled images.
#
# The RX side is DAQIRI UDP RX when the daqiri module imports (the Spark), else a
# plain UDP socket (local functional check, 127.0.0.1 or the cable namespaces only),
# following the simulation-fallback pattern in edge/daqiri_adapter.py.

FFT_MODES = ("fft", "fft-gate")


def parse_datagram(raw: bytes, width: int):
    """(seq, window, samples) with samples a zero-copy float32 view, or None if short."""
    if len(raw) < DGRAM_HEADER.size + 4 * width:
        return None
    seq, w = DGRAM_HEADER.unpack_from(raw, 0)
    return seq, w, np.frombuffer(raw, dtype="<f4", count=width, offset=DGRAM_HEADER.size)


def assemble_image(rows: dict, out: np.ndarray | None = None) -> np.ndarray:
    """Window image (ppw x width): the window's spectra ordered by sequence number."""
    keys = sorted(rows)
    if out is None:
        return np.stack([rows[k] for k in keys])
    for i, k in enumerate(keys):
        out[i] = rows[k]
    return out


def fft_magnitude_numpy(images: np.ndarray) -> np.ndarray:
    """|rfft| over the bin axis for a (..., width) float32 array (CPU reference)."""
    return np.abs(np.fft.rfft(images, axis=-1)).astype(np.float32)


def fft_magnitude_torch(x):
    """|rfft| over the bin axis for a (..., width) torch tensor, on its device."""
    import torch

    return torch.fft.rfft(x, dim=-1).abs()


class _FftEngine:
    """Batched FFT over window images with per-stage timing.

    cuda: pinned host batch -> H2D -> torch.fft.rfft + abs -> mean over spectra ->
    D2H of the (B, width//2+1) reduced result. cpu: numpy rfft on the host batch.
    """

    def __init__(self, device: str, batch: int, ppw: int, width: int):
        self.batch, self.ppw, self.width = batch, ppw, width
        self.device = device
        self.t = {"assemble": 0.0, "h2d": 0.0, "fft": 0.0, "d2h_reduce": 0.0}
        if device == "cuda":
            import torch

            self._torch = torch
            pinned = torch.empty((batch, ppw, width), dtype=torch.float32).pin_memory()
            self._pinned = pinned
            self.host = pinned.numpy()
        else:
            self.host = np.empty((batch, ppw, width), dtype=np.float32)
        self.last_peak_bins: list[int] = []

    def assemble(self, i: int, rows: dict) -> None:
        t0 = time.perf_counter()
        assemble_image(rows, self.host[i])
        self.t["assemble"] += time.perf_counter() - t0

    def run(self, n: int) -> np.ndarray:
        """FFT the first n assembled images; return the (n, bins) mean magnitude."""
        if self.device == "cuda":
            torch = self._torch
            t0 = time.perf_counter()
            x = self._pinned[:n].to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            mag = fft_magnitude_torch(x)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            red = mag.mean(dim=1).cpu().numpy()
            t3 = time.perf_counter()
            self.t["h2d"] += t1 - t0
        else:
            t1 = time.perf_counter()
            mag = fft_magnitude_numpy(self.host[:n])
            t2 = time.perf_counter()
            red = mag.mean(axis=1)
            t3 = time.perf_counter()
        self.t["fft"] += t2 - t1
        self.t["d2h_reduce"] += t3 - t2
        # DC excluded: the dominant non-DC bin per window, a cheap "result" to check.
        self.last_peak_bins = [int(b) + 1 for b in np.argmax(red[:, 1:], axis=1)]
        return red


def _pick_fft_device(want: str) -> str:
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - torch missing or broken means CPU
        cuda = False
    if want == "cuda" and not cuda:
        raise SystemExit("--fft-device cuda requested but torch CUDA is not available")
    if want == "auto":
        return "cuda" if cuda else "cpu"
    return want


class _DaqiriRx:
    """DAQIRI UDP RX (same YAML and server endpoint as the other modes)."""

    name = "daqiri"

    def __init__(self, a):
        import daqiri

        self._d = daqiri
        buf_size = ((DGRAM_HEADER.size + 4 * a.width + 63) // 64) * 64
        cfg_path = os.path.join(tempfile.mkdtemp(prefix="pw_cfg_"), "daqiri_wire_udp.yaml")
        with open(cfg_path, "w") as f:
            f.write(DAQIRI_YAML.format(master_core=a.master_core, num_bufs=a.num_bufs,
                                       buf_size=buf_size, server=SERVER, port=5001,
                                       client=CLIENT, client_port=5002, rx_core=a.rx_core,
                                       batch=a.batch))
        if daqiri.daqiri_init(cfg_path) != daqiri.Status.SUCCESS:
            raise SystemExit("daqiri_init failed")
        self._port = daqiri.get_port_id("udp_server")
        self.bound_port = 5001

    def recv(self):
        d = self._d
        status, burst = d.get_rx_burst(self._port, 0)
        if status != d.Status.SUCCESS or burst is None:
            return [], 0
        out, bad = [], 0
        try:
            for idx in range(d.get_num_packets(burst)):
                s, payload = d.get_packet_bytes(burst, idx)
                if s != d.Status.SUCCESS:
                    bad += 1
                    continue
                out.append(bytes(payload))
        finally:
            d.free_all_packets_and_burst_rx(burst)
        return out, bad

    def close(self):
        self._d.shutdown()


class _SocketRx:
    """Plain UDP socket fallback for local validation; loopback or cable subnet only."""

    name = "socket"

    def __init__(self, a):
        host, port = a.listen.rsplit(":", 1)
        _allowed(host)
        self._s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 << 20)
        self._s.bind((host, int(port)))
        self._s.settimeout(0.005)
        self._batch = a.batch
        self.bound_port = self._s.getsockname()[1]

    def recv(self):
        try:
            out = [self._s.recv(65535)]
        except socket.timeout:
            return [], 0
        self._s.setblocking(False)
        try:
            while len(out) < self._batch:
                out.append(self._s.recv(65535))
        except BlockingIOError:
            pass
        finally:
            self._s.settimeout(0.005)
        return out, 0

    def close(self):
        self._s.close()


def _open_rx(a):
    backend = a.rx_backend
    if backend == "auto":
        try:
            import daqiri  # noqa: F401
            backend = "daqiri"
        except Exception:  # noqa: BLE001 - not a DAQIRI host: local socket fallback
            backend = "socket"
    return _DaqiriRx(a) if backend == "daqiri" else _SocketRx(a)


def receiver_fft(a) -> dict:
    """--mode fft / fft-gate: assemble window images, batched FFT, optional gate."""
    from edge.reduce import RawPacket, reduce_window

    device = _pick_fft_device(a.fft_device)
    eng = _FftEngine(device, a.fft_batch, a.ppw, a.width)
    gate = labels = None
    if a.mode == "fft-gate":
        gate = _make_gate(a)
        _, labels = _pool(a.width, a.ppw, a.seed, a.novel_fraction)
    rx = _open_rx(a)
    if a.ready_file:
        with open(a.ready_file, "w") as f:
            f.write(f"ready\nport={rx.bound_port}\n")

    st = {"datagrams": 0, "bytes": 0, "bad": 0, "bursts": 0, "windows_complete": 0,
          "windows_partial_evicted": 0, "windows_partial_at_end": 0, "fft_calls": 0,
          "escalated": 0, "local": 0, "local_correct": 0}
    t_rx = t_gate = t_reduce = 0.0
    seq_lo = seq_hi = None
    open_w: dict[int, dict[int, np.ndarray]] = {}
    pending: list = []  # (window, rows) assembled into eng.host[:len(pending)]
    batch_sizes: list[int] = []
    peak_hist: dict[int, int] = {}

    def flush():
        nonlocal t_gate, t_reduce
        n = len(pending)
        eng.run(n)
        st["fft_calls"] += 1
        batch_sizes.append(n)
        st["windows_complete"] += n
        for b in eng.last_peak_bins:
            peak_hist[b] = peak_hist.get(b, 0) + 1
        if gate is not None:
            imgs = [eng.host[i] for i in range(n)]
            g0 = time.perf_counter()
            if hasattr(gate, "gate_windows"):
                decisions = gate.gate_windows(imgs)
            else:
                decisions = [gate.gate_window(x) for x in imgs]
            g1 = time.perf_counter()
            t_gate += g1 - g0
            for (w, rows), d in zip(pending, decisions):
                if d["escalate"]:
                    st["escalated"] += 1
                    reduce_window([RawPacket(seq=k, samples=rows[k]) for k in sorted(rows)])
                else:
                    st["local"] += 1
                    st["local_correct"] += int(d["predicted"] == labels[w % POOL_WINDOWS])
            t_reduce += time.perf_counter() - g1
        pending.clear()

    t_start = time.perf_counter()
    t_first = t_last = None
    try:
        while True:
            now = time.perf_counter()
            if t_first is None and now - t_start > a.start_timeout:
                break
            if t_last is not None and now - t_last > a.idle_timeout:
                break
            if t_first is not None and now - t_first > a.seconds + 5:
                break
            t0 = time.perf_counter()
            raws, bad = rx.recv()
            st["bad"] += bad
            if not raws:
                if pending:  # receive momentarily idle: process what is waiting
                    flush()
                continue
            st["bursts"] += 1
            complete = []
            for raw in raws:
                st["datagrams"] += 1
                st["bytes"] += len(raw)
                p = parse_datagram(raw, a.width)
                if p is None:
                    st["bad"] += 1
                    continue
                seq, w, samples = p
                seq_lo = seq if seq_lo is None else min(seq_lo, seq)
                seq_hi = seq if seq_hi is None else max(seq_hi, seq)
                rows = open_w.setdefault(w, {})
                rows[seq] = samples
                if len(rows) == a.ppw:
                    complete.append(w)
            t_last = time.perf_counter()
            if t_first is None:
                t_first = t0
            t_rx += t_last - t0
            for w in complete:
                rows = open_w.pop(w)
                eng.assemble(len(pending), rows)
                pending.append((w, rows))
                if len(pending) >= a.fft_batch:
                    flush()
            if len(open_w) > 256:
                for w in sorted(open_w)[:-128]:
                    open_w.pop(w)
                    st["windows_partial_evicted"] += 1
        if pending:
            flush()
        st["windows_partial_at_end"] = len(open_w)
    finally:
        rx.close()
    span = (t_last - t_first) if (t_first and t_last) else 0.0
    image_bytes = a.ppw * a.width * 4
    expected = (seq_hi - seq_lo + 1) if seq_lo is not None else 0
    good = st["datagrams"] - st["bad"]
    busy = {"rx_decode": t_rx, **eng.t, "gate": t_gate, "reduce": t_reduce}
    nw = st["windows_complete"]
    out = {"role": "receiver", "mode": a.mode, "rx_backend": rx.name, "fft_device": device,
           "gate_engine": a.gate_engine if gate else None, **st,
           "image_shape": [a.ppw, a.width], "fft_bins": a.width // 2 + 1,
           "fft_batch": {"max": a.fft_batch,
                         "mean": round(float(np.mean(batch_sizes)), 2) if batch_sizes else None},
           "rx_span_s": round(span, 3),
           "delivered_gbps": round(st["bytes"] * 8 / span / 1e9, 4) if span else 0.0,
           "processed_gbps": round(nw * image_bytes * 8 / span / 1e9, 4) if span else 0.0,
           "windows_per_s": round(nw / span, 1) if span else 0.0,
           "spectra_per_s": round(st["datagrams"] / span, 1) if span else 0.0,
           "datagrams_expected_from_seq": expected,
           "loss_fraction_from_seq": round(1 - good / expected, 6) if expected else None,
           "busy_s": {k: round(v, 4) for k, v in busy.items()},
           "per_window_us": ({k: round(v / nw * 1e6, 2) for k, v in busy.items()}
                             if nw else None),
           "fft_peak_bins_top": sorted(peak_hist.items(), key=lambda kv: -kv[1])[:5],
           "device": getattr(gate, "device", None),
           "config": {"batch": a.batch, "num_bufs": a.num_bufs, "rx_core": a.rx_core}}
    if st["local"]:
        out["local_accuracy"] = round(st["local_correct"] / st["local"], 4)
    return out


def receiver(a) -> dict:
    if a.mode in FFT_MODES:
        return receiver_fft(a)

    import daqiri

    from edge.reduce import RawPacket, reduce_window

    buf_size = ((DGRAM_HEADER.size + 4 * a.width + 63) // 64) * 64
    cfg_path = os.path.join(tempfile.mkdtemp(prefix="pw_cfg_"), "daqiri_wire_udp.yaml")
    with open(cfg_path, "w") as f:
        f.write(DAQIRI_YAML.format(master_core=a.master_core, num_bufs=a.num_bufs,
                                   buf_size=buf_size, server=SERVER, port=5001,
                                   client=CLIENT, client_port=5002, rx_core=a.rx_core,
                                   batch=a.batch))
    gating = a.mode in ("gate", "gate-opt", "gate-batch")
    gate = _make_gate(a) if gating else None
    _, labels = _pool(a.width, a.ppw, a.seed, a.novel_fraction) if gating else (None, None)
    if a.mode in ("gate-opt", "gate-batch") and not hasattr(gate, "gate_windows"):
        raise SystemExit(f"--mode {a.mode} needs a batched gate; {a.gate_engine} has none")

    if daqiri.daqiri_init(cfg_path) != daqiri.Status.SUCCESS:
        raise SystemExit("daqiri_init failed")
    port = daqiri.get_port_id("udp_server")
    if a.ready_file:
        with open(a.ready_file, "w") as f:
            f.write("ready\n")
    if a.mode == "gate-opt":
        try:
            return receiver_opt(a, daqiri, port, gate, labels)
        finally:
            daqiri.shutdown()

    st = {"datagrams": 0, "bytes": 0, "bad": 0, "bursts": 0, "windows_complete": 0,
          "windows_partial_evicted": 0, "escalated": 0, "local": 0, "local_correct": 0}
    t_rx = t_gate = t_reduce = 0.0
    lat: list[float] = []
    pending: list = []          # gate-batch: complete windows waiting for one batched call
    batch_sizes: list[int] = []
    open_w: dict[int, dict[int, np.ndarray]] = {}
    t_start = time.perf_counter()
    t_first = t_last = None
    try:
        while True:
            now = time.perf_counter()
            if t_first is None and now - t_start > a.start_timeout:
                break
            if t_last is not None and now - t_last > a.idle_timeout:
                break
            if t_first is not None and now - t_first > a.seconds + 5:
                break
            t0 = time.perf_counter()
            status, burst = daqiri.get_rx_burst(port, 0)
            if status != daqiri.Status.SUCCESS or burst is None:
                if pending:  # receive queue momentarily empty: gate what is waiting
                    t_gate, t_reduce = _gate_pending(pending, gate, labels, st, lat,
                                                     t_gate, t_reduce, batch_sizes)
                continue
            complete = []
            try:
                st["bursts"] += 1
                for idx in range(daqiri.get_num_packets(burst)):
                    s, payload = daqiri.get_packet_bytes(burst, idx)
                    if s != daqiri.Status.SUCCESS:
                        st["bad"] += 1
                        continue
                    raw = bytes(payload)
                    st["datagrams"] += 1
                    st["bytes"] += len(raw)
                    if gate is None:
                        continue  # ingest mode: receive only, no decode or assembly
                    if a.mode == "gate-batch":  # zero-copy: samples are a view on raw
                        if len(raw) < DGRAM_HEADER.size + 4 * a.width:
                            st["bad"] += 1
                            continue
                        seq, w = DGRAM_HEADER.unpack_from(raw, 0)
                        samples = np.frombuffer(raw, dtype="<f4", count=a.width,
                                                offset=DGRAM_HEADER.size)
                    else:
                        try:
                            seq, w, samples = decode_datagram(raw, a.width)
                        except ValueError:
                            st["bad"] += 1
                            continue
                    rows = open_w.setdefault(w, {})
                    rows[seq] = samples
                    if len(rows) == a.ppw:
                        complete.append(w)
            finally:
                daqiri.free_all_packets_and_burst_rx(burst)
            t_last = time.perf_counter()
            if t_first is None:
                t_first = t0
            t_rx += t_last - t0
            if a.mode == "gate-batch":
                # Single thread, batched: collect windows that complete across bursts and
                # score them together once gate_batch are waiting (or the queue idles).
                for w in complete:
                    pending.append((w, open_w.pop(w)))
                if len(pending) >= a.gate_batch:
                    t_gate, t_reduce = _gate_pending(pending, gate, labels, st, lat,
                                                     t_gate, t_reduce, batch_sizes)
                complete = []
            for w in complete:
                rows = open_w.pop(w)
                spectra = np.stack([rows[k] for k in sorted(rows)])
                g0 = time.perf_counter()
                g = gate.gate_window(spectra)
                g1 = time.perf_counter()
                t_gate += g1 - g0
                lat.append(g["latency_ms"])
                st["windows_complete"] += 1
                if g["escalate"]:
                    st["escalated"] += 1
                    reduce_window([RawPacket(seq=k, samples=rows[k]) for k in sorted(rows)])
                    t_reduce += time.perf_counter() - g1
                else:
                    st["local"] += 1
                    st["local_correct"] += int(g["predicted"] == labels[w % POOL_WINDOWS])
            # Bound memory: windows that will never complete (datagrams dropped).
            if len(open_w) > 256:
                for w in sorted(open_w)[:-128]:
                    open_w.pop(w)
                    st["windows_partial_evicted"] += 1
        if pending:
            t_gate, t_reduce = _gate_pending(pending, gate, labels, st, lat,
                                             t_gate, t_reduce, batch_sizes)
    finally:
        daqiri.shutdown()
    span = (t_last - t_first) if (t_first and t_last) else 0.0
    out = {"role": "receiver", "mode": a.mode, "gate_engine": a.gate_engine if gate else None,
           "gate_batch": ({"max": a.gate_batch,
                           "mean": round(float(np.mean(batch_sizes)), 2) if batch_sizes else None}
                          if a.mode == "gate-batch" else None),
           **st, "rx_span_s": round(span, 3),
           "delivered_gbps": round(st["bytes"] * 8 / span / 1e9, 4) if span else 0.0,
           "spectra_per_s": round(st["datagrams"] / span, 1) if span else 0.0,
           "busy_s": {"rx_decode": round(t_rx, 3), "gate": round(t_gate, 3),
                      "reduce": round(t_reduce, 3)},
           "gate_latency_ms": ({"p50": round(float(np.percentile(lat, 50)), 3),
                                "p95": round(float(np.percentile(lat, 95)), 3)} if lat else None),
           "device": getattr(gate, "device", None),
           "config": {"batch": a.batch, "num_bufs": a.num_bufs, "rx_core": a.rx_core}}
    if st["local"]:
        out["local_accuracy"] = round(st["local_correct"] / st["local"], 4)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="role", required=True)
    for name in ("sender", "receiver"):
        q = sub.add_parser(name)
        q.add_argument("--seconds", type=float, default=20.0)
        q.add_argument("--width", type=int, default=512)
        q.add_argument("--ppw", type=int, default=32, help="spectra per window")
        q.add_argument("--seed", type=int, default=7)
        q.add_argument("--novel-fraction", type=float, default=0.25)
        q.add_argument("--out", required=True)
    s = sub.choices["sender"]
    s.add_argument("--rate-gbps", type=float, required=True, help="0 = unpaced")
    s.add_argument("--dst", default=f"{SERVER}:5001")
    s.add_argument("--src", default=f"{CLIENT}:5002")
    s.add_argument("--wait-for-file", default=None)
    r = sub.choices["receiver"]
    r.add_argument("--mode", choices=["ingest", "gate", "gate-opt", "gate-batch", *FFT_MODES],
                   required=True,
                   help="gate = baseline single thread; gate-batch = single thread, batched "
                        "gate; gate-opt = receive thread + batched gate (GIL-bound, slower); "
                        "fft = window image assembly + batched FFT; fft-gate = fft then gate")
    r.add_argument("--fft-batch", type=int, default=8, help="fft: windows per FFT call")
    r.add_argument("--fft-device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="fft: auto = torch CUDA when available, else numpy on CPU")
    r.add_argument("--rx-backend", choices=["auto", "daqiri", "socket"], default="auto",
                   help="fft modes only: auto = DAQIRI when importable, else a UDP socket")
    r.add_argument("--listen", default=f"{SERVER}:5001",
                   help="socket backend bind address (loopback or the cable subnet only)")
    r.add_argument("--gate-batch", type=int, default=8, help="gate-opt: max windows per call")
    r.add_argument("--fast-gate", action="store_true",
                   help="CNN gate compiled and in bfloat16 (EdgeGate fast=True, CUDA only)")
    r.add_argument("--pad-batch", type=int, default=None,
                   help="pad each gate call to this many windows (one compiled shape)")
    r.add_argument("--queue-windows", type=int, default=4096,
                   help="gate-opt: complete windows buffered between the threads")
    r.add_argument("--gate-engine", choices=["cnn", "decider"], default="cnn")
    r.add_argument("--decider-gate", type=float, default=0.448)
    r.add_argument("--device", default=None)
    r.add_argument("--ready-file", default=None)
    r.add_argument("--batch", type=int, default=32,
                   help="recvmmsg batch; DAQIRI's UDP socket engine allows 1 to 32")
    r.add_argument("--num-bufs", type=int, default=16384)
    r.add_argument("--rx-core", type=int, default=18)
    r.add_argument("--master-core", type=int, default=8)
    r.add_argument("--idle-timeout", type=float, default=3.0)
    r.add_argument("--start-timeout", type=float, default=180.0)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    res = sender(a) if a.role == "sender" else receiver(a)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
