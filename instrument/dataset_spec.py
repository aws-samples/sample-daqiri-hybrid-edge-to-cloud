"""Dataset spec: the shape and label space of a spectral dataset, in one place.

The default spec reproduces the shipped emulator exactly (512-bin spectra,
32 spectra per window, known classes 0-3, novel class 4). Every stage that used
to read those numbers from module constants now accepts a :class:`DatasetSpec`
instead, so a different spectral dataset (another width, another number of
known classes, other peak positions) runs through the same edge gate and outer
loop without code edits.

JSON form (``--dataset-spec path.json`` on the edge, emitter and outer loop)::

    {
      "name": "my-dataset",
      "width": 256,
      "packets_per_window": 16,
      "known": {"0": {"name": "compound-a", "peaks": [0.2, 0.4]},
                "1": {"name": "compound-b", "peaks": [0.7]}},
      "novel": {"2": {"name": "novel-1", "peaks": [0.55, 0.9]}}
    }

``known`` class ids must be 0..N-1 (CNN output index i is class id i).
``novel`` is optional and describes what the EMULATOR injects as the unseen
compound; at most one novel class, with id N (the id the outer loop assigns to
windows the reasoner calls novel). Peak positions are fractions of the width,
0-1. Peak lists are only needed by the emulator and the offline fallback
reasoner; a real data source supplies spectra, not peaks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

try:
    from instrument import spectra
except ModuleNotFoundError:  # pragma: no cover
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from instrument import spectra

DEFAULT_KNOWN_NAMES = {0: "signature-A", 1: "signature-B", 2: "signature-C", 3: "signature-D"}
DEFAULT_NOVEL_NAMES = {4: "novel-1"}


@dataclass(frozen=True)
class DatasetSpec:
    """Width, window size and label space of one spectral dataset."""

    width: int = 512
    packets_per_window: int = 32
    known: dict[int, list[float]] = field(
        default_factory=lambda: {k: list(v) for k, v in spectra.CLASS_SIGNATURES.items()})
    known_names: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_KNOWN_NAMES))
    novel: dict[int, list[float]] = field(
        default_factory=lambda: {k: list(v) for k, v in spectra.NOVEL_SIGNATURES.items()})
    novel_names: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_NOVEL_NAMES))
    name: str = "emulator default (instrument/spectra.py)"

    def __post_init__(self):
        self.validate()

    # --- derived -----------------------------------------------------------

    @property
    def known_ids(self) -> list[int]:
        return sorted(self.known)

    @property
    def novel_class(self) -> int:
        """Class id the outer loop gives a window the reasoner calls novel."""
        return len(self.known)

    @property
    def all_signatures(self) -> dict[int, list[float]]:
        return {**self.known, **self.novel}

    def names(self) -> dict[int, str]:
        out = {c: self.known_names.get(c, f"class-{c}") for c in self.known}
        out.update({c: self.novel_names.get(c, f"novel-{i + 1}")
                    for i, c in enumerate(sorted(self.novel))})
        return out

    def novel_name(self) -> str:
        return self.names().get(self.novel_class, "novel-1")

    # --- checks ------------------------------------------------------------

    def validate(self) -> None:
        if int(self.width) < 16:
            raise ValueError(f"width {self.width} too small (need >= 16 bins)")
        if int(self.packets_per_window) < 1:
            raise ValueError("packets_per_window must be >= 1")
        if not self.known:
            raise ValueError("dataset spec needs at least one known class")
        if sorted(self.known) != list(range(len(self.known))):
            raise ValueError(f"known class ids must be 0..N-1, got {sorted(self.known)}")
        if len(self.novel) > 1:
            raise ValueError("at most one novel class per spec (the outer loop learns one "
                             "new class per cycle)")
        for c in self.novel:
            if c != self.novel_class:
                raise ValueError(f"novel class id must be {self.novel_class} "
                                 f"(= number of known classes), got {c}")
        for c, peaks in self.all_signatures.items():
            if not peaks or any(not 0.0 <= float(p) <= 1.0 for p in peaks):
                raise ValueError(f"class {c}: peaks must be fractions of the width in [0, 1]")

    # --- io ----------------------------------------------------------------

    def to_dict(self) -> dict:
        names = self.names()
        return {
            "name": self.name, "width": int(self.width),
            "packets_per_window": int(self.packets_per_window),
            "known": {str(c): {"name": names[c], "peaks": list(self.known[c])}
                      for c in self.known_ids},
            "novel": {str(c): {"name": names[c], "peaks": list(self.novel[c])}
                      for c in sorted(self.novel)},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DatasetSpec":
        def split(section):
            peaks, names = {}, {}
            for k, v in (section or {}).items():
                if isinstance(v, dict):
                    peaks[int(k)] = [float(p) for p in v["peaks"]]
                    if v.get("name"):
                        names[int(k)] = str(v["name"])
                else:  # bare peak list
                    peaks[int(k)] = [float(p) for p in v]
            return peaks, names

        known, known_names = split(d["known"])
        novel, novel_names = split(d.get("novel"))
        return cls(width=int(d.get("width", 512)),
                   packets_per_window=int(d.get("packets_per_window", 32)),
                   known=known, known_names=known_names, novel=novel,
                   novel_names=novel_names, name=str(d.get("name", "custom")))


DEFAULT_SPEC = DatasetSpec()


def load_spec(path: str | None) -> DatasetSpec:
    """Spec from a JSON file, or the default emulator spec when path is None."""
    if not path:
        return DEFAULT_SPEC
    with open(path, encoding="utf-8") as f:
        return DatasetSpec.from_dict(json.load(f))
