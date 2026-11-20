#!/usr/bin/env python3
"""Generate the fully synthetic Instrument Registry sample.

Writes samples/registry/instrument_graph_sample.json: a small, invented instrument
graph for an imaginary mass spectrometry lab, in the same shape the Instrument Registry intake
(demo/registry_match.py) reads. Nothing here comes from a real facility's
inventory: the instruments, rooms, capabilities, confidences, interfaces, data
products and dates are made up for the demo, and the ids are uuid5 hashes of the
invented names. The generator takes no input files and is deterministic, so the
committed sample can be reproduced and reviewed from this source alone.

    python3 scripts/make_synthetic_registry_sample.py
"""

from __future__ import annotations

import json
import os
import uuid

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "samples", "registry", "instrument_graph_sample.json")
NAMESPACE = uuid.UUID("6f1d9c3e-0d5a-4b7e-9a4f-000000000001")  # arbitrary, fixed
EXPORTED_AT = "2026-11-05T00:00Z"
VALIDATED = "2026-10-01T00:00:00+00:00"


def api(n: int, protocol: str = "LAN (Ethernet)") -> dict:
    return {"name": f"Scriptable data API {n}", "protocol": protocol, "scriptable": True}


def port(n: int, protocol: str) -> dict:
    return {"name": f"Instrument interface {n}", "protocol": protocol, "scriptable": False}


def product(n: int, size: str) -> dict:
    return {"name": f"Data product {n}", "typical_size": size}


# (name, class, room, demo_role, in_mass_spec_chain, capabilities, interfaces, data_products)
# capabilities: (name, confidence, source)
INSTRUMENTS = [
    ("15 T FTICR mass spectrometer", "ft_icr_mass_spectrometer", "Lab A", "ms_analyzer", True,
     [("FIA-MRMS high-throughput metabolomics screening", 0.85, "kb_vendor_doc"),
      ("Fourier transform ion cyclotron resonance mass analysis", 0.9, "kb_vendor_doc"),
      ("Non-targeted small-molecule profiling", 0.7, "web"),
      ("Isotopic fine structure resolution", 0.8, "web"),
      ("Ultrahigh mass resolving power measurement", 0.8, "web")],
     [api(1, "Local scripting API"), api(2)],
     [product(1, "1-20 MB per spectrum"), product(2, "5-50 GB per transient set")]),
    ("9.4 T FTICR mass spectrometer", "ft_icr_mass_spectrometer", "Lab A", "ms_analyzer", True,
     [("FT-ICR complex mixture analysis", 0.7, "web"),
      ("Untargeted lipid profiling", 0.6, "web"),
      ("Accurate mass formula assignment", 0.75, "web")],
     [api(1)],
     [product(1, "1-10 MB per spectrum"), product(2, "1-10 GB per batch")]),
    ("Benchtop FTMS", "ft_mass_spectrometer", "Lab B", "ms_analyzer", True,
     [("FTMS accurate-mass confirmation", 0.65, "web"),
      ("Routine purity checks", 0.6, "web")],
     [api(1)],
     [product(1, "1-5 MB per spectrum")]),
    ("Quadrupole time-of-flight mass spectrometer", "qtof_mass_spectrometer", "Lab A",
     "ms_analyzer", True,
     [("Targeted metabolite quantitation", 0.8, "web"),
      ("Untargeted metabolomics", 0.7, "web")],
     [api(1)],
     [product(1, "10-500 MB per run")]),
    ("Triple quadrupole mass spectrometer", "triple_quadrupole_mass_spectrometer", "Lab B",
     "ms_analyzer", True,
     [("Multiple reaction monitoring quantitation", 0.85, "web")],
     [api(1)],
     [product(1, "1-50 MB per run")]),
    ("Transient capture unit", "ftms_data_acquisition", "Lab A", "ms_daq", True,
     [("Raw transient digitization", 0.8, "kb_vendor_doc"),
      ("Streaming transient export", 0.6, "web")],
     [port(1, "Thunderbolt"), api(2, "Local")],
     [product(1, "5-50 GB per transient set"), product(2, "1-4 TB per campaign")]),
    ("UHPLC system", "liquid_chromatograph", "Lab A", "lc_front_end", True,
     [("Reversed-phase gradient separation", 0.7, "web")],
     [api(1)],
     [product(1, "1-10 MB per run")]),
    ("Flow injection autosampler", "automated_sample_handler", "Lab A", "lc_front_end", True,
     [("Flow injection sample delivery", 0.75, "web"),
      ("96-well plate sequencing", 0.7, "web")],
     [api(1)],
     [product(1, "under 1 MB per sequence")]),
    ("ESI ion source", "mass_spectrometry_ion_source", "Lab A", "ms_ion_source", True,
     [("Electrospray ionization", 0.8, "web")],
     [],
     []),
    ("Nano-ESI ion source", "mass_spectrometry_ion_source", "Lab B", "ms_ion_source", True,
     [("Low-flow electrospray ionization", 0.7, "web")],
     [],
     []),
    ("Nitrogen generator", "gas_supply", "Lab A", "ancillary", False,
     [("Nitrogen supply for drying gas", 0.6, "web")],
     [],
     []),
    ("Ultra-low temperature freezer", "sample_storage", "Lab B", "sample_handling", False,
     [("Sample storage at -80 C", 0.6, "web")],
     [],
     []),
]


def build() -> dict:
    instruments, edges = [], []
    for name, cls, room, role, chain, caps, ifaces, products in INSTRUMENTS:
        iid = str(uuid.uuid5(NAMESPACE, name))
        instruments.append({
            "name": name, "common_name": name, "instrument_class": cls, "room": room,
            "demo_role": role, "is_mass_spec_chain": chain, "id": iid,
            "capabilities": [{"name": c, "confidence": conf, "source": src}
                             for c, conf, src in caps],
            "interfaces": ifaces, "data_products": products,
        })
        for c, conf, src in caps:
            edges.append({"src": f"Instrument:{iid}", "dst": f"Capability:{c}",
                          "type": "HAS_CAPABILITY", "confidence": conf, "source": src,
                          "last_validated": VALIDATED})
    return {
        "snapshot_meta": {
            "exported_at": EXPORTED_AT,
            "source": "Synthetic Instrument Registry sample (invented lab, generated by "
                      "scripts/make_synthetic_registry_sample.py)",
            "counts": {"instruments": len(instruments),
                       "mass_spec_chain": sum(i["is_mass_spec_chain"] for i in instruments),
                       "edges": len(edges)},
        },
        "instruments": instruments,
        "neighbor_nodes": [],
        "edges": edges,
    }


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(build(), f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
