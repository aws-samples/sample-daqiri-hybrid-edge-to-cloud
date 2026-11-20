"""Frame parser limits on the unauthenticated ingest port."""

from __future__ import annotations

import struct

import pytest

from edge.protocol import (MAGIC, MAX_FRAME_PAYLOAD, FrameKind, ProtocolError, encode_frame,
                           read_frame)


def _reader(buf: bytes):
    pos = [0]
    reads = []

    def recv_exactly(n: int) -> bytes:
        reads.append(n)
        chunk = buf[pos[0]:pos[0] + n]
        if len(chunk) != n:
            raise ProtocolError("short read")
        pos[0] += n
        return chunk

    return recv_exactly, reads


def test_round_trip_within_limit():
    r, _ = _reader(encode_frame(FrameKind.ESCALATION, b"x" * 1000))
    kind, payload = read_frame(r)
    assert kind == FrameKind.ESCALATION and payload == b"x" * 1000


def test_oversized_length_is_rejected_before_reading_the_payload():
    # A header claiming a ~4 GB payload, with nothing after it.
    header = struct.pack(">4sBI", MAGIC, int(FrameKind.ESCALATION), 0xFFFFFFF0)
    r, reads = _reader(header)
    with pytest.raises(ProtocolError, match="exceeds limit"):
        read_frame(r)
    assert reads == [len(header)]  # never asked the socket for the payload


def test_limit_is_configurable_and_default_covers_a_model_bundle():
    assert MAX_FRAME_PAYLOAD >= 1 << 20  # bundles are about 134 KB
    r, _ = _reader(encode_frame(FrameKind.MODEL, b"y" * 2048))
    with pytest.raises(ProtocolError):
        read_frame(r, max_payload=1024)
