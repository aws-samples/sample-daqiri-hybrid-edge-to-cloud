"""bench/pipeline_wire.py sender: address guard, datagram format, pacing (loopback)."""

from __future__ import annotations

import json
import socket
import threading

import pytest

from bench import pipeline_wire as pw
from instrument.udp_emitter import decode_datagram


@pytest.mark.parametrize("host", ["192.168.1.5", "8.8.8.8", "10.250.1.1"])
def test_sender_refuses_addresses_outside_loopback_and_cable_subnet(host):
    with pytest.raises(SystemExit):
        pw._allowed(host)


@pytest.mark.parametrize("host", ["127.0.0.1", "10.250.0.1", "10.250.0.2"])
def test_sender_accepts_loopback_and_cable_subnet(host):
    pw._allowed(host)


def test_sender_paces_and_emits_decodable_datagrams(tmp_path):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.5)
    port = rx.getsockname()[1]
    got = []

    def drain():
        while True:
            try:
                got.append(rx.recv(4096))
            except socket.timeout:
                return

    t = threading.Thread(target=drain)
    t.start()
    out = tmp_path / "s.json"
    rc = pw.main(["sender", "--rate-gbps", "0.02", "--seconds", "1.0", "--out", str(out),
                  "--dst", f"127.0.0.1:{port}", "--src", "127.0.0.1:0"])
    t.join()
    rx.close()
    assert rc == 0
    s = json.loads(out.read_text())
    assert s["datagram_bytes"] == 8 + 4 * 512
    # Paced at 20 Mb/s for 1 s: about 1,200 datagrams; allow wide timing slack.
    assert 0.5 * 0.02 < s["offered_gbps"] < 1.5 * 0.02
    assert got and len(got) <= s["datagrams_sent"]
    seq, w, samples = decode_datagram(got[0], 512)
    assert (seq, w) == (0, 0) and samples.shape == (512,)
