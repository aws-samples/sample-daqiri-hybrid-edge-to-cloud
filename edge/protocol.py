"""Wire protocol for the DAQIRI hybrid PoC.

This module defines the single seam between the EDGE half (producer + edge
reduction, which the real DGX Spark / DAQIRI pipeline replaces later) and the
CLOUD half (WAN receiver -> S3). Keeping framing here means the receiver never
changes when the synthetic producer is swapped for DAQIRI's socket TX: both
sides only need to agree on these frame bytes.

Frame layout (all integers big-endian / network byte order):

    +---------------------+-------------------------------+
    | magic   (4 bytes)   | b"DQR1"                       |
    | kind    (1 byte)    | FrameKind                     |
    | length  (4 bytes)   | payload length N              |
    | payload (N bytes)   | opaque to the transport layer |
    +---------------------+-------------------------------+

The transport layer is deliberately dumb: it moves framed bytes over a plain
TCP socket (the WAN leg). It knows nothing about tensors, quantization, or S3.
That is the whole point of the hybrid architecture -- the expensive reduction
happens at the edge, and the WAN carries only opaque reduced frames.
"""

from __future__ import annotations

import enum
import struct

MAGIC = b"DQR1"
_HEADER = struct.Struct(">4sBI")  # magic, kind, length
HEADER_SIZE = _HEADER.size


class FrameKind(enum.IntEnum):
    """Type tag for a frame on the wire."""

    TENSOR = 1  # a reduced (quantized + compressed) tensor chunk
    EOS = 2  # end of stream: producer is done, flush and close
    # Closed loop (see docs/CLOSED_LOOP_CONTRACT.md). Payloads for 3-6 are
    # pack_blob(header_dict, body_bytes).
    ESCALATION = 3  # edge -> cloud: an escalated window (header + reduced chunk)
    MODEL_REQUEST = 4  # edge -> cloud: {"current_model_id": str|None}, empty body
    MODEL = 5  # cloud -> edge: model header + model bundle bytes
    NO_UPDATE = 6  # cloud -> edge: {"model_id": current}, empty body


_BLOB_LEN = struct.Struct(">I")


def pack_blob(header: dict, body: bytes = b"") -> bytes:
    """JSON header (length-prefixed) + opaque body. Used by closed-loop frames."""
    import json

    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return _BLOB_LEN.pack(len(h)) + h + body


def unpack_blob(payload: bytes) -> tuple[dict, bytes]:
    """Inverse of :func:`pack_blob`. Raises ProtocolError on a malformed blob."""
    import json

    if len(payload) < _BLOB_LEN.size:
        raise ProtocolError("blob shorter than its length prefix")
    (n,) = _BLOB_LEN.unpack_from(payload, 0)
    start = _BLOB_LEN.size
    if start + n > len(payload):
        raise ProtocolError("blob header length exceeds payload")
    try:
        header = json.loads(payload[start : start + n].decode("utf-8"))
    except ValueError as exc:
        raise ProtocolError("blob header is not valid JSON") from exc
    return header, payload[start + n :]


class ProtocolError(Exception):
    """Raised when bytes on the wire do not match the frame contract."""


def encode_frame(kind: FrameKind, payload: bytes) -> bytes:
    """Serialize one frame to bytes ready for the socket."""
    return _HEADER.pack(MAGIC, int(kind), len(payload)) + payload


# Largest payload either side accepts. A model bundle is about 134 KB and an
# escalated window about 13 KB, so 64 MiB is generous and still bounds memory.
def safe_id(value) -> str:
    """Restrict ids used in object keys and file names to a conservative charset.

    Shared by the receiver (S3 keys from edge-supplied run ids) and the edge
    (local file names from model ids in a pulled pointer), so both sides apply
    exactly the same rule: 1-128 chars of [A-Za-z0-9._-], no "..".
    """
    s = str(value)
    if not s or len(s) > 128 or not all(c.isalnum() or c in "-_." for c in s) or ".." in s:
        raise ValueError(f"unsafe id {s!r}")
    return s


MAX_FRAME_PAYLOAD = 64 * 1024 * 1024


def read_frame(recv_exactly, max_payload: int = MAX_FRAME_PAYLOAD) -> tuple[FrameKind, bytes]:
    """Read exactly one frame using a ``recv_exactly(n) -> bytes`` callable.

    ``recv_exactly`` must return exactly ``n`` bytes or raise. This keeps the
    parser independent of whether the source is a socket, a file, or a test
    buffer.
    """
    header = recv_exactly(HEADER_SIZE)
    magic, kind, length = _HEADER.unpack(header)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}, expected {MAGIC!r}")
    try:
        kind = FrameKind(kind)
    except ValueError as exc:
        raise ProtocolError(f"unknown frame kind {kind}") from exc
    # The ingest port is unauthenticated, so never trust the length field enough
    # to allocate it: reject before reading the payload (memory-exhaustion guard).
    if length > max_payload:
        raise ProtocolError(f"frame payload {length} bytes exceeds limit {max_payload}")
    payload = recv_exactly(length) if length else b""
    return kind, payload


def recv_exactly_from_socket(sock):
    """Return a ``recv_exactly(n)`` bound to a connected socket."""

    def _recv_exactly(n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining:
            chunk = sock.recv(remaining)
            if not chunk:
                raise ProtocolError("connection closed mid-frame")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    return _recv_exactly
