"""Unit tests for edge reduction: quantize round-trip, reorder, chunk integrity."""

from __future__ import annotations

import numpy as np

from edge.reduce import (
    RawPacket,
    dequantize_int8,
    inflate_chunk,
    quantize_int8,
    reduce_window,
    reduction_ratio,
    reorder,
)


def test_quantize_roundtrip_is_bounded():
    x = np.linspace(-3, 3, 256, dtype=np.float32)
    q, scale = quantize_int8(x)
    assert q.dtype == np.int8
    recon = dequantize_int8(q, scale)
    # Error must be within one quantization step.
    assert np.max(np.abs(recon - x)) <= scale + 1e-6


def test_quantize_handles_all_zero():
    x = np.zeros(16, dtype=np.float32)
    q, scale = quantize_int8(x)
    assert scale == 1.0
    assert np.all(q == 0)


def test_reorder_sorts_by_seq():
    rng = np.random.default_rng(0)
    packets = [RawPacket(seq=s, samples=rng.standard_normal(4).astype(np.float32))
               for s in [3, 1, 2, 0]]
    tensor = reorder(packets)
    assert tensor.shape == (4, 4)
    # Row 0 must correspond to seq 0 == the packet we created last.
    np.testing.assert_allclose(tensor[0], packets[3].samples)


def test_reduce_and_inflate_roundtrip():
    rng = np.random.default_rng(42)
    packets = [RawPacket(seq=s, samples=rng.standard_normal(128).astype(np.float32))
               for s in range(32)]
    chunk = reduce_window(packets)
    tensor, meta = inflate_chunk(chunk)
    assert tensor.shape == (32, 128)
    assert meta["seq_lo"] == 0 and meta["seq_hi"] == 31
    assert meta["codec"] == "zlib"
    # Reduction ratio should be > 1 (int8 + zlib shrinks float32).
    assert reduction_ratio(chunk) > 1.0


def test_reduction_ratio_matches_metadata():
    packets = [RawPacket(seq=s, samples=np.ones(64, dtype=np.float32))
               for s in range(16)]
    chunk = reduce_window(packets)
    _, meta = inflate_chunk(chunk)
    expected = meta["raw_bytes"] / meta["reduced_bytes"]
    assert abs(reduction_ratio(chunk) - expected) < 1e-9
