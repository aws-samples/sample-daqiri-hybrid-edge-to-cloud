"""Self-check the reference-architecture slide against the RA style rules.

    PYTHONPATH=pylibs /opt/homebrew/bin/python3.12 assets/architecture/check_ra.py

Checks: every text run is Arial and at least 9 pt; the title is 16 to 28 pt;
every visible line and arrow is 1.25 pt; arrows have no diagonal segments;
service/resource icons are at least 0.4 in and group icons at least 0.3 in;
no forbidden (non-public) names appear anywhere in the package.
Exits non-zero on any failure.
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
PPTX = HERE / "daqiri-hybrid-reference-architecture.pptx"
# Non-public facility, location, room, and vendor names, stored as truncated
# sha256 of the lowercase word so the public repo does not spell them out.
FORBIDDEN_SHA = {
    "aa177408a6c68051", "cb39208a8b506d68", "799ef92a11af918e", "8a737459ed3a8374",
    "06058603e0030f39", "72bafe37ac9ee6d7", "abf36cd32bcc04eb", "a0196147fec6598d",
    "080832fd778b5ac4", "48c151a29827f19a", "247643a1652a721e", "de690d1ae70d1008",
    "d4a66133ca14d9c9",
}


def _forbidden_words(txt: str) -> set[str]:
    hits = set()
    for word in re.findall(r"[A-Za-z0-9]+", txt):
        if hashlib.sha256(word.lower().encode()).hexdigest()[:16] in FORBIDDEN_SHA:
            hits.add(word)
    return hits
EMU_IN = 914400
LINE_EMU = 15875  # 1.25 pt


def main() -> int:
    errors: list[str] = []
    prs = Presentation(str(PPTX))
    s = prs.slides[0]
    runs = icons = lines = 0

    for sh in s.shapes:
        # ---- text
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if not r.text.strip():
                        continue
                    runs += 1
                    rpr = r._r.find(qn("a:rPr"))
                    faces = {e.get("typeface") for e in rpr.iter()
                             if e.tag in (qn("a:latin"), qn("a:ea"), qn("a:cs"))} if rpr is not None else set()
                    if r.font.name != "Arial" or faces - {"Arial"}:
                        errors.append(f"font: {sh.name!r} {r.text[:30]!r} -> {r.font.name} {faces}")
                    size = r.font.size.pt if r.font.size else None
                    if size is None or size < 9:
                        errors.append(f"size<9: {sh.name!r} {r.text[:30]!r} -> {size}")
        if sh.name == "Title text box":
            first = sh.text_frame.paragraphs[0].runs[0].font
            if not (16 <= first.size.pt <= 28 and first.bold):
                errors.append(f"title must be Arial Bold 16-28 pt, got {first.size.pt}")
            sub = sh.text_frame.paragraphs[2].runs[0].font
            if not (sub.size.pt == 14 and sub.bold):
                errors.append("subhead must be Arial Bold 14 pt")

        # ---- icons
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            icons += 1
            w, h = sh.width / EMU_IN, sh.height / EMU_IN
            minimum = 0.3 if sh.name.startswith("GroupIcon") else 0.4
            if min(w, h) + 1e-6 < minimum:
                errors.append(f"icon too small: {sh.name!r} {w:.2f}x{h:.2f} in (min {minimum})")

        # ---- lines and arrows
        sppr = sh._element.find(qn("p:spPr"))
        ln = sppr.find(qn("a:ln")) if sppr is not None else None
        if ln is not None and ln.find(qn("a:noFill")) is None and (
                ln.find(qn("a:solidFill")) is not None or ln.get("w")):
            lines += 1
            if int(ln.get("w", "0")) != LINE_EMU:
                errors.append(f"line width: {sh.name!r} {int(ln.get('w', '0')) / 12700:.2f} pt")
        geom = sh._element.find(".//" + qn("a:custGeom"))
        if geom is not None:
            pts = [(int(p.get("x")), int(p.get("y"))) for p in geom.iter(qn("a:pt"))]
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                if x1 != x2 and y1 != y2:
                    errors.append(f"diagonal arrow segment: {sh.name!r}")

    # ---- forbidden names anywhere in the package (slides, notes, metadata)
    with zipfile.ZipFile(PPTX) as z:
        for name in z.namelist():
            if not name.endswith((".xml", ".rels")):
                continue
            txt = z.read(name).decode("utf-8", "ignore")
            visible = " ".join(re.findall(r"<a:t>([^<]*)</a:t>", txt)) if "slide" in name else txt
            for bad in _forbidden_words(visible):
                errors.append(f"forbidden name {bad!r} in {name}")

    drawio = HERE / "daqiri-hybrid-reference-architecture.drawio"
    if drawio.exists():
        for bad in _forbidden_words(re.sub(r"data:image/[^;\"]+", "", drawio.read_text())):
            errors.append(f"forbidden name {bad!r} in {drawio.name}")

    # step markers on the diagram must match the step panel
    panel = sorted(int(sh.text_frame.text) for sh in s.shapes if sh.name.startswith("NumBox"))
    diagram = sorted(int(sh.text_frame.text) for sh in s.shapes if sh.name.startswith("Marker"))
    steps = sorted(int(sh.name.split()[1]) for sh in s.shapes if sh.name.startswith("Step "))
    if not (panel == diagram == steps == list(range(1, 9))):
        errors.append(f"step numbering mismatch: panel={panel} diagram={diagram} text={steps}")

    print(f"checked {runs} text runs, {icons} icons, {lines} lines/borders, "
          f"{len(diagram)} diagram markers, {len(steps)} step descriptions")
    if errors:
        print("FAIL")
        for e in errors:
            print("  -", e)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
