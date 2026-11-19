"""Edge reduction stage: reorder -> quantize -> compress.

On the DGX Spark this work runs as CUDA kernels against tensors already resident
in GPU VRAM (placed there by DAQIRI's GPUDirect RDMA capture). Here it runs on
the CPU with numpy so the whole pipeline is exercisable today, before the Spark
arrives. The *interface* is identical, so the Spark swap is a backend change,
not a pipeline change.

The reduction turns a window of raw, possibly out-of-order instrument packets
into one compact reduced chunk:

  1. Reorder  -- sort packets by sequence number into a contiguous tensor.
  2. Quantize -- float32 -> int8 with a per-chunk scale (affine, symmetric).
  3. Compress -- zlib here; nvCOMP on the Spark. Opaque to the transport.

The reduced chunk is self-describing: it carries the scale and shape needed to
dequantize on the cloud side, so the receiver can reconstruct without out-of-band
metadata.
"""

from __future__ import annotations

import io
import json
import struct
import zlib
from dataclasses import dataclass

import numpy as np

# Reduced-chunk container: a small JSON header (length-prefixed) followed by the
# compressed int8 bytes. JSON keeps the metadata readable and language-neutral.
_META_LEN = struct.Struct(">I")


@dataclass(frozen=True)
class RawPacket:
    """One synthetic instrument packet: a sequence number and a float32 sample row."""

    seq: int
    samples: np.ndarray  # dtype float32, shape (width,)


def quantize_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric affine float32 -> int8. Returns (q, scale) with x ~= q * scale."""
    x = np.asarray(x, dtype=np.float32)
    max_abs = float(np.max(np.abs(x))) if x.size else 0.0
    scale = (max_abs / 127.0) if max_abs > 0 else 1.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_int8(q: np.ndarray, scale: float) -> np.ndarray:
    """Inverse of :func:`quantize_int8`."""
    return q.astype(np.float32) * np.float32(scale)


def reorder(packets: list[RawPacket]) -> np.ndarray:
    """Sort packets by sequence number into a contiguous 2-D float32 tensor."""
    ordered = sorted(packets, key=lambda p: p.seq)
    return np.stack([p.samples for p in ordered]).astype(np.float32)


def reduce_window(packets: list[RawPacket]) -> bytes:
    """Reduce a window of raw packets into one compressed, self-describing chunk."""
    tensor = reorder(packets)
    q, scale = quantize_int8(tensor)
    compressed = zlib.compress(q.tobytes(), level=6)
    meta = {
        "dtype": "int8",
        "shape": list(tensor.shape),
        "scale": scale,
        "seq_lo": int(min(p.seq for p in packets)),
        "seq_hi": int(max(p.seq for p in packets)),
        "codec": "zlib",
        "raw_bytes": int(tensor.nbytes),
        "reduced_bytes": len(compressed),
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    return _META_LEN.pack(len(meta_bytes)) + meta_bytes + compressed


def inflate_chunk(chunk: bytes) -> tuple[np.ndarray, dict]:
    """Cloud-side inverse: reduced chunk -> (float32 tensor, metadata)."""
    (meta_len,) = _META_LEN.unpack_from(chunk, 0)
    offset = _META_LEN.size
    meta = json.loads(chunk[offset : offset + meta_len].decode("utf-8"))
    offset += meta_len
    raw = zlib.decompress(chunk[offset:])
    q = np.frombuffer(raw, dtype=np.int8).reshape(meta["shape"])
    tensor = dequantize_int8(q, meta["scale"])
    return tensor, meta


def reduction_ratio(chunk: bytes) -> float:
    """Convenience: raw_bytes / reduced_bytes for the given chunk (>= 1 means shrunk)."""
    buf = io.BytesIO(chunk)
    (meta_len,) = _META_LEN.unpack(buf.read(_META_LEN.size))
    meta = json.loads(buf.read(meta_len).decode("utf-8"))
    return meta["raw_bytes"] / max(meta["reduced_bytes"], 1)
