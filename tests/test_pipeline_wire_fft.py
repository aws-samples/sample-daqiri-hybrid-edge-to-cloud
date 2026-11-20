"""bench/pipeline_wire.py --mode fft: image assembly, FFT correctness, local wire run.

Runs without DAQIRI, network namespaces or CUDA: the receiver falls back to a plain
UDP socket on 127.0.0.1 and the FFT runs on the CPU.
"""

from __future__ import annotations

import json
import random
import threading
import time

import numpy as np
import pytest

from bench import pipeline_wire as pw
from instrument.udp_emitter import DGRAM_HEADER


def _datagrams(window: int, ppw: int, width: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    image = rng.standard_normal((ppw, width)).astype("<f4")
    dgrams = [DGRAM_HEADER.pack(window * ppw + i, window) + image[i].tobytes()
              for i in range(ppw)]
    return image, dgrams


def test_image_assembly_from_shuffled_datagrams():
    ppw, width = 32, 512
    image, dgrams = _datagrams(3, ppw, width)
    random.Random(1).shuffle(dgrams)
    rows = {}
    for raw in dgrams:
        seq, w, samples = pw.parse_datagram(raw, width)
        assert w == 3
        rows[seq] = samples
    np.testing.assert_array_equal(pw.assemble_image(rows), image)
    out = np.empty((ppw, width), dtype=np.float32)
    np.testing.assert_array_equal(pw.assemble_image(rows, out), image)


def test_parse_datagram_rejects_short_payload():
    assert pw.parse_datagram(b"\x00" * 16, 512) is None


def test_engine_cpu_batched_fft_and_reduction():
    ppw, width, n = 4, 64, 3
    eng = pw._FftEngine("cpu", 4, ppw, width)
    t = np.arange(width)
    for i in range(n):
        rows = {k: np.sin(2 * np.pi * (5 + i) * t / width).astype(np.float32)
                for k in range(ppw)}
        eng.assemble(i, rows)
    red = eng.run(n)
    assert red.shape == (n, width // 2 + 1)
    assert eng.last_peak_bins == [5, 6, 7]


def test_torch_fft_matches_numpy_on_known_sine():
    torch = pytest.importorskip("torch")
    width, f = 512, 37
    t = np.arange(width)
    x = (np.sin(2 * np.pi * f * t / width) + 0.25 * np.cos(2 * np.pi * 3 * f * t / width))
    images = np.broadcast_to(x, (2, 32, width)).astype(np.float32).copy()
    ref = pw.fft_magnitude_numpy(images)
    got = pw.fft_magnitude_torch(torch.from_numpy(images)).numpy()  # CPU tensor
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-3)
    assert int(np.argmax(got[0, 0])) == f
    assert got[0, 0, f] == pytest.approx(width / 2, rel=1e-3)


def test_fft_mode_refuses_non_loopback_listen(tmp_path):
    with pytest.raises(SystemExit):
        pw.main(["receiver", "--mode", "fft", "--rx-backend", "socket", "--fft-device", "cpu",
                 "--listen", "192.168.1.5:0", "--seconds", "1", "--out",
                 str(tmp_path / "r.json")])


def test_fft_mode_end_to_end_over_loopback(tmp_path):
    pytest.importorskip("torch")
    ready, r_out, s_out = tmp_path / "ready", tmp_path / "r.json", tmp_path / "s.json"
    rc = {}

    def run_rx():
        rc["rx"] = pw.main(["receiver", "--mode", "fft", "--rx-backend", "socket",
                            "--fft-device", "cpu", "--listen", "127.0.0.1:0",
                            "--seconds", "2", "--idle-timeout", "1.0",
                            "--start-timeout", "20", "--ready-file", str(ready),
                            "--out", str(r_out)])

    t = threading.Thread(target=run_rx)
    t.start()
    deadline = time.time() + 20
    while not (ready.exists() and "port=" in ready.read_text()):
        assert time.time() < deadline, "receiver never became ready"
        time.sleep(0.02)
    port = int(ready.read_text().split("port=")[1])
    assert pw.main(["sender", "--rate-gbps", "0.01", "--seconds", "2.0", "--out", str(s_out),
                    "--dst", f"127.0.0.1:{port}", "--src", "127.0.0.1:0"]) == 0
    t.join(timeout=30)
    assert rc.get("rx") == 0
    s, r = json.loads(s_out.read_text()), json.loads(r_out.read_text())
    assert r["mode"] == "fft" and r["rx_backend"] == "socket" and r["fft_device"] == "cpu"
    assert r["windows_complete"] > 0
    assert r["datagrams"] == s["datagrams_sent"]  # zero loss at a low rate
    assert r["windows_complete"] == s["windows_sent"]
    assert r["loss_fraction_from_seq"] == 0.0
    assert r["image_shape"] == [32, 512] and r["processed_gbps"] > 0
    assert set(r["busy_s"]) >= {"rx_decode", "assemble", "h2d", "fft", "d2h_reduce"}


def test_fft_stage_bench_cpu_runs():
    from bench import fft_stage_bench as fb

    r = fb.bench("cpu", 4, 32, 512, seconds=0.2)
    assert r["windows"] > 0 and r["wire_equiv_gbps"] > 0
    assert r["windows_per_s_for_100gbps"] == pytest.approx(100e9 / 8 / (32 * 2056), rel=1e-3)
