"""Tests for the DAQIRI RX adapter's simulation path and availability guard."""

from __future__ import annotations

from edge.daqiri_adapter import daqiri_available, simulation_source
from edge.reduce import RawPacket, reduce_window, reduction_ratio


def test_daqiri_not_available_in_sandbox():
    # The real daqiri module is only present on a DAQIRI host (Spark/IGX).
    assert daqiri_available() is False


def test_simulation_source_yields_reducible_windows():
    windows = list(simulation_source(windows=5, packets_per_window=16, width=256, jitter=4, seed=7))
    assert len(windows) == 5
    for packets in windows:
        assert len(packets) == 16
        assert all(isinstance(p, RawPacket) for p in packets)
        # Each window reduces through the exact same path the receiver inflates.
        chunk = reduce_window(packets)
        assert reduction_ratio(chunk) > 1.0


def test_simulation_source_is_deterministic():
    a = list(simulation_source(3, 8, 128, 4, seed=42))
    b = list(simulation_source(3, 8, 128, 4, seed=42))
    assert [reduce_window(w) for w in a] == [reduce_window(w) for w in b]
