"""Build the DAQIRI Hybrid Edge-to-Cloud reference-architecture slide.

Starts from a copy of the AWS reference-architecture PowerPoint template,
removes the template's example shapes, and draws the diagram plus the
numbered step panel. Icons are official AWS Architecture Icons (SVG, with a
PNG fallback rendered by rsvg-convert).

Run from the repo root:
    PYTHONPATH=pylibs /opt/homebrew/bin/python3.12 assets/architecture/build_ra.py \
        --template "<path to aws-reference-architecture-powerpoint-template.pptx>"
"""
from __future__ import annotations

import argparse
import copy
import subprocess  # nosec B404 - argv lists only, never shell=True
import tempfile
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
ICONS = HERE / "icons"
OUT = HERE / "daqiri-hybrid-reference-architecture.pptx"

FONT = "Arial"
LINE_W = Pt(1.25)
INK = RGBColor(0x23, 0x2F, 0x3E)
ARROW = RGBColor(0x54, 0x5B, 0x64)
C_CLOUD = RGBColor(0x23, 0x2F, 0x3E)
C_REGION = RGBColor(0x00, 0xA4, 0xA6)
C_VPC = RGBColor(0x8C, 0x4F, 0xFF)
C_SUBNET_TXT = RGBColor(0x24, 0x88, 0x14)
C_SUBNET_FILL = RGBColor(0xF2, 0xF6, 0xE8)
C_DC = RGBColor(0x7D, 0x89, 0x98)
C_EC2 = RGBColor(0xD4, 0x5B, 0x07)
MARKER_FILL = RGBColor(0x23, 0x2F, 0x3E)

SVG_EXT_URI = "{96DAC541-7B7A-43D3-8B79-37D633B846F1}"
ASVG_NS = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"

_svg_counter = [0]
_tmp = Path(tempfile.mkdtemp(prefix="ra_png_"))


# ---------------------------------------------------------------- helpers
def set_run_font(run, size, bold=False, color=INK, italic=False):
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", FONT)


def text(slide, x, y, w, h, paras, size=9, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.TOP, color=INK, name=None):
    """paras: list of paragraphs; each paragraph is a str or list of (text, bold)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.0)
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = [(para, False)] if isinstance(para, str) else para
        for t, b in runs:
            r = p.add_run()
            r.text = t
            set_run_font(r, size, bold=b, color=color)
    return tb


def png_fallback(svg: Path, px=256) -> Path:
    out = _tmp / (svg.stem + ".png")
    if not out.exists():
        # nosec B603 B607 - fixed argv list, no shell; local build tool on PATH
        subprocess.run(["rsvg-convert", "-w", str(px), "-h", str(px),  # nosec B603 B607
                        "-o", str(out), str(svg)], check=True)
    return out


def icon(slide, fname, x, y, size, name):
    svg = ICONS / fname
    pic = slide.shapes.add_picture(str(png_fallback(svg)), Inches(x), Inches(y),
                                   Inches(size), Inches(size))
    pic.name = name
    # Attach the SVG so PowerPoint renders the vector icon.
    _svg_counter[0] += 1
    part = Part(PackURI(f"/ppt/media/ra_icon{_svg_counter[0]}.svg"),
                "image/svg+xml", slide.part.package, svg.read_bytes())
    rid = slide.part.relate_to(part, RT.IMAGE)
    blip = pic._element.find(".//" + qn("a:blip"))
    ext_lst = etree.SubElement(blip, qn("a:extLst"))
    ext = etree.SubElement(ext_lst, qn("a:ext"))
    ext.set("uri", SVG_EXT_URI)
    sb = etree.SubElement(ext, "{%s}svgBlip" % ASVG_NS, nsmap={"asvg": ASVG_NS})
    sb.set(qn("r:embed"), rid)
    return pic


def group(slide, x, y, w, h, gicon, label, color, dash=False, fill=None,
          border=True, label_color=None, name="Group", label_lines=1, label_size=10):
    r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                               Inches(w), Inches(h))
    r.name = name
    r.shadow.inherit = False
    if fill is None:
        r.fill.background()
    else:
        r.fill.solid()
        r.fill.fore_color.rgb = fill
    if border:
        r.line.width = LINE_W
        r.line.color.rgb = color
        if dash:
            ln = r._element.spPr.find(qn("a:ln"))
            d = etree.SubElement(ln, qn("a:prstDash"))
            d.set("val", "dash")
    else:
        r.line.fill.background()
    if r.has_text_frame:
        r.text_frame.text = ""
    icon(slide, gicon, x, y, 0.3, f"GroupIcon {label if isinstance(label, str) else name}")
    paras = [label] if isinstance(label, str) else label
    text(slide, x + 0.34, y + 0.06, w - 0.36, 0.17 * label_lines + 0.05, paras,
         size=label_size, align=PP_ALIGN.LEFT, color=label_color or color,
         name=f"GroupLabel {name}")
    return r


def arrow(slide, pts, dashed=False, both=False, name="Arrow"):
    """Orthogonal polyline arrow through points (inches). Head at the last point."""
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        if not (abs(x1 - x2) < 1e-6 or abs(y1 - y2) < 1e-6):
            raise ValueError(f"diagonal segment in {name}")
    emu = [(Inches(px), Inches(py)) for px, py in pts]
    fb = slide.shapes.build_freeform(emu[0][0], emu[0][1], scale=1.0)
    fb.add_line_segments(emu[1:], close=False)
    shp = fb.convert_to_shape()
    shp.name = name
    shp.fill.background()
    shp.shadow.inherit = False
    shp.line.width = LINE_W
    shp.line.color.rgb = ARROW
    ln = shp._element.spPr.find(qn("a:ln"))
    if dashed:
        d = etree.SubElement(ln, qn("a:prstDash"))
        d.set("val", "dash")
    he = etree.SubElement(ln, qn("a:headEnd"))
    he.set("type", "arrow" if both else "none")
    he.set("w", "med")
    he.set("len", "med")
    te = etree.SubElement(ln, qn("a:tailEnd"))
    te.set("type", "arrow")
    te.set("w", "med")
    te.set("len", "med")
    return shp


def marker(slide, proto, n, x, y, name=None):
    el = copy.deepcopy(proto)
    cnv = el.find(".//" + qn("p:cNvPr"))
    ids = [int(e.get("id")) for e in slide.shapes._spTree.iter(qn("p:cNvPr"))]
    cnv.set("id", str(max(ids) + 1))
    for ext in cnv.findall(qn("a:extLst")):
        cnv.remove(ext)  # drop the copied creationId so ids stay unique
    slide.shapes._spTree.append(el)
    shp = slide.shapes[-1]
    shp.name = name or f"Marker {n}"
    shp.left, shp.top = Inches(x), Inches(y)
    shp.width = shp.height = Inches(0.28)
    style_marker(shp, n)
    return shp


def style_marker(shp, n):
    shp.fill.solid()
    shp.fill.fore_color.rgb = MARKER_FILL
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = Inches(0.0)
    tf.margin_top = tf.margin_bottom = Inches(0.0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    set_run_font(r, 11, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    # keep the template's endParaRPr from carrying another font
    epr = p._p.find(qn("a:endParaRPr"))
    if epr is not None:
        p._p.remove(epr)


LINE_H = 9 * 1.2 / 72 + 0.01  # inches per 9 pt line, with margin for renderer drift
_FONTS = {}


def _font(bold, size):
    from PIL import ImageFont
    key = (bold, size)
    if key not in _FONTS:
        f = "Arial Bold.ttf" if bold else "Arial.ttf"
        _FONTS[key] = ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{f}", size * 10)
    return _FONTS[key]


def measure_lines(runs, width_in, size):
    """Greedy word wrap with real Arial metrics; returns the line count."""
    limit = width_in * 72 * 10  # font loaded at 10x pt, so px == pt*10
    lines, cur = 1, 0.0
    for t, b in runs:
        f = _font(b, size)
        sp = f.getlength(" ")
        for w in t.split(" "):
            if not w:
                continue
            ww = f.getlength(w)
            if cur and cur + sp + ww > limit:
                lines += 1
                cur = ww
            else:
                cur = cur + (sp if cur else 0) + ww
    return lines


def remove(shape):
    el = shape._element
    el.getparent().remove(el)


def set_theme_fonts(prs):
    master = prs.slide_masters[0]
    theme = master.part.part_related_by(RT.THEME)
    xml = theme.blob.decode("utf-8")
    for old in ("Calibri Light", "Calibri", "Amazon Ember"):
        xml = xml.replace(f'typeface="{old}"', f'typeface="{FONT}"')
    theme._blob = xml.encode("utf-8")


# ---------------------------------------------------------------- content
TITLE = "DAQIRI Hybrid Edge-to-Cloud"
TITLE_2 = "Closed-loop scientific instrument triage with NVIDIA DGX Spark and AWS"
SUBHEAD = "Only escalated windows cross the WAN. The edge holds no AWS credentials."

STEPS = [
    [("A scientist describes an experiment. Instrument Registry, a knowledge graph in ", False),
     ("Amazon Neptune Analytics", True),
     (", matches an instrument, flags the real-time triage gap, proposes a DAQIRI "
      "capability (inferred, 0.50, never written to the graph), and sends a run spec "
      "to the edge.", False)],
    [("The instrument streams spectra as UDP packets to ", False),
     ("NVIDIA DAQIRI", True), (" on an ", False), ("NVIDIA DGX Spark", True),
     (" (GB10), which reorders them into complete windows: 1,280 of 1,280 datagrams, "
      "zero dropped.", False)],
    [("On the GPU, the edge reduces each window and runs a triage gate: a signature "
      "library plus CNN (0.338 ms p50) or ", False),
     ("Strands Decider 2B", True),
     (" (about 112 ms p50, gate 0.448). Known compounds are decided locally (30 of 30); "
      "10 of 40 windows (25%) escalate.", False)],
    [("Only escalated windows cross the WAN, over ", False),
     ("AWS Systems Manager", True),
     (" Session Manager port forwarding (TLS, IAM-authenticated). VPC Block Public "
      "Access blocks ingress. The edge holds no AWS credentials.", False)],
    [("A receiver on ", False), ("Amazon EC2", True),
     (" (g5.xlarge, NVIDIA A10G, ", False), ("AWS Deep Learning AMI", True),
     (") validates each frame and writes escalations to ", False),
     ("Amazon S3", True), (" through a gateway VPC endpoint.", False)],
    [("The outer loop calls Claude Sonnet 5.5 on ", False),
     ("Amazon Bedrock", True),
     (" through an interface VPC endpoint. Claude labels each escalation, 10 of 10 "
      "correct against ground truth. Labels come only from Claude.", False)],
    [("The outer loop curates the labeled data with lineage, retrains on the A10G "
      "(2.4 seconds), and publishes a versioned model bundle with a sha256 "
      "checksum to ", False),
     ("Amazon S3", True), (".", False)],
    [("The edge pulls the bundle over its own outbound session, verifies the sha256, "
      "and applies it. Escalation drops from 25% to 0%; the new compound is decided at "
      "the edge, 10 of 10.", False)],
]

FOOTNOTE = [
    [("Solid arrows: data and escalations. Dashed arrows: model bundle return path. ", True),
     ("Spectra are synthetic, with a cleanly separated novel compound. DAQIRI ran its "
      "UDP socket engine over loopback, not ConnectX-7 line rate. In this test the WAN "
      "hop runs through an operator machine. Measured 16 November 2026 with the CNN gate; "
      "Decider latency is from the 4 November run. Deployed with AWS CDK.", False)],
]


def build(template: Path):
    prs = Presentation(str(template))
    set_theme_fonts(prs)
    s = prs.slides[0]

    by_name = {sh.name: sh for sh in s.shapes}
    keep = {"Sidebar Background", "Separator", "Title text box"} | {
        f"NumBox {i}" for i in range(1, 9)}
    proto = copy.deepcopy(by_name["NumBox 1"]._element)
    for sh in list(s.shapes):
        if sh.name not in keep:
            remove(sh)

    # ---- title, subtitle, subhead (reuse the template title box)
    tb = by_name["Title text box"]
    tb.left, tb.top, tb.width, tb.height = Inches(0.31), Inches(0.12), Inches(9.3), Inches(1.1)
    tf = tb.text_frame
    tf.word_wrap = True
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    p0 = tf.paragraphs[0]
    for child in list(p0._p):
        if child.tag != qn("a:pPr"):
            p0._p.remove(child)
    p0.alignment = PP_ALIGN.LEFT
    r = p0.add_run(); r.text = TITLE
    set_run_font(r, 24, bold=True)
    p1 = tf.add_paragraph(); p1.alignment = PP_ALIGN.LEFT
    r = p1.add_run(); r.text = TITLE_2
    set_run_font(r, 16, bold=False)
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.LEFT
    r = p2.add_run(); r.text = SUBHEAD
    set_run_font(r, 14, bold=True, color=RGBColor(0x54, 0x5B, 0x64))
    p2.space_before = Pt(4)

    sep = by_name["Separator"]
    sep.line.width = LINE_W
    sep.left, sep.top, sep.width = Inches(0.31), Inches(1.22), Inches(9.3)
    # remove the template's shadow effect on the separator
    style = sep._element.find(qn("p:style"))
    if style is not None:
        sep._element.remove(style)
    sep.line.color.rgb = ARROW

    # ---- step panel
    step_w = 2.95
    heights = [measure_lines(para, step_w - 0.06, 9) * LINE_H for para in STEPS]
    gap = (7.3 - sum(heights)) / (len(STEPS) - 1)
    if gap < 0.06:
        raise ValueError(f"step panel overflows (gap {gap:.3f} in)")
    y = 0.12
    for i, para in enumerate(STEPS):
        nb = by_name[f"NumBox {i + 1}"]
        nb.left, nb.top = Inches(9.95), Inches(y)
        nb.width = nb.height = Inches(0.28)
        style_marker(nb, i + 1)
        text(s, 10.32, y, step_w, heights[i] + 0.02, [para], size=9,
             align=PP_ALIGN.LEFT, name=f"Step {i + 1}")
        y += heights[i] + gap

    # ================= diagram =================
    SZ = 0.45  # service/resource icon size
    EC2_X, EC2_W = 5.76, 1.78

    # ---- Instrument Registry (separate AWS deployment)
    icon(s, "Res_User_48_Light.svg", 0.6, 1.95, SZ, "Icon Scientist")
    text(s, 0.33, 2.42, 1.0, 0.2, ["Scientist"])
    group(s, 1.35, 1.52, 2.6, 1.43, "AWS-Cloud-logo_32.svg", "AWS Cloud", C_CLOUD,
          name="Instrument Registry AWS Cloud")
    icon(s, "Arch_Amazon-Neptune_64.svg", 2.375, 1.95, SZ, "Icon Neptune Analytics")
    text(s, 1.75, 2.42, 1.7, 0.5,
         [[("Amazon Neptune Analytics", False)], "Instrument Registry graph"])
    arrow(s, [(1.05, 2.175), (2.375, 2.175)], name="Arrow 1 request")
    marker(s, proto, 1, 1.42, 2.3)
    arrow(s, [(2.825, 2.175), (3.72, 2.175), (3.72, 4.6)], name="Arrow 1 run spec")
    text(s, 2.86, 3.2, 0.8, 0.2, ["run spec"], align=PP_ALIGN.RIGHT)

    # ---- on premises
    group(s, 0.3, 3.1, 3.65, 3.85, "Corporate-data-center_32.svg",
          "Research facility (on premises)", C_DC, label_color=INK, name="On premises")
    icon(s, "Res_AWS-IoT_Sensor_48.svg", 0.6, 3.55, SZ, "Icon Instrument")
    text(s, 1.12, 3.56, 2.3, 0.45,
         [[("15 T FTICR mass spectrometer", True)], "Mass spec lab (emulated here)"],
         align=PP_ALIGN.LEFT)
    group(s, 1.35, 4.6, 2.5, 2.25, "Server-contents_32.svg",
          "NVIDIA DGX Spark (GB10)", C_DC, label_color=INK, name="DGX Spark")
    icon(s, "Res_Server_48_Light.svg", 0.6, 5.45, SZ, "Icon Transient capture")
    text(s, 0.33, 5.93, 1.0, 0.4, ["Transient", "capture unit"])
    arrow(s, [(0.825, 4.0), (0.825, 5.45)], name="Arrow 2 instrument")
    marker(s, proto, 2, 0.95, 4.6)
    cols = [1.8, 2.62, 3.42]
    icon(s, "Res_Data-Stream_48_Light.svg", cols[0] - SZ / 2, 5.45, SZ, "Icon DAQIRI")
    icon(s, "Res_Gear_48_Light.svg", cols[1] - SZ / 2, 5.45, SZ, "Icon Reduce")
    icon(s, "Res_Magnifying-Glass_48_Light.svg", cols[2] - SZ / 2, 5.45, SZ, "Icon Triage gate")
    text(s, cols[0] - 0.42, 5.93, 0.84, 0.4, ["NVIDIA", "DAQIRI"])
    text(s, cols[1] - 0.42, 5.93, 0.84, 0.4, ["Edge", "reduce"])
    text(s, cols[2] - 0.45, 5.93, 0.9, 0.55, ["Triage gate", "CNN or", "Decider 2B"])
    arrow(s, [(1.05, 5.675), (cols[0] - SZ / 2, 5.675)], name="Arrow 2 capture")
    arrow(s, [(cols[0] + SZ / 2, 5.675), (cols[1] - SZ / 2, 5.675)], name="Arrow 3 reduce")
    arrow(s, [(cols[1] + SZ / 2, 5.675), (cols[2] - SZ / 2, 5.675)], name="Arrow 3 gate")
    marker(s, proto, 3, 2.06, 5.06)

    # ---- AWS Cloud, Region, VPC, subnet
    group(s, 4.45, 1.52, 5.3, 5.43, "AWS-Cloud-logo_32.svg", "AWS Cloud", C_CLOUD,
          name="AWS Cloud")
    group(s, 4.55, 1.92, 5.13, 4.95, "Region_32.svg", "Region: us-west-2", C_REGION,
          dash=True, name="Region")
    group(s, 5.6, 2.32, 2.92, 4.47, "Virtual-private-cloud-VPC_32.svg",
          ["Virtual private cloud (VPC)", "Block Public Access: block ingress"],
          C_VPC, name="VPC", label_lines=2)
    group(s, 5.67, 2.85, 2.78, 3.86, "Public-subnet_32.svg", "Public subnet",
          C_SUBNET_TXT, fill=C_SUBNET_FILL, border=False, name="Subnet")
    group(s, EC2_X, 3.22, EC2_W, 3.4, "EC2-instance-contents_32.svg",
          ["Amazon EC2 g5.xlarge", "NVIDIA A10G GPU", "AWS Deep Learning AMI"],
          C_EC2, name="EC2 instance", label_lines=3, label_size=9)

    ax = EC2_X + 0.82  # EC2 resources column center
    bx = 8.0    # endpoints column center
    cx = 9.08   # regional services column center
    sx = 5.05   # Systems Manager / IAM column center
    r1, r2, r3 = 3.95, 4.98, 5.45  # icon tops per row

    icon(s, "Res_Recover_48_Light.svg", ax - SZ / 2, r1, SZ, "Icon Outer loop")
    text(s, ax - 0.5, r1 + 0.48, 1.0, 0.55, ["Outer loop", "label, curate,", "retrain, publish"])
    icon(s, "Res_Generic-Application_48_Light.svg", ax - SZ / 2, r3, SZ, "Icon Receiver")
    text(s, ax - 0.5, r3 + 0.48, 1.0, 0.4, ["Receiver", "validates frames"])

    icon(s, "Res_Amazon-VPC_Endpoints_48.svg", bx - SZ / 2, r1, SZ, "Icon Interface endpoints")
    text(s, bx - 0.42, r1 + 0.48, 0.84, 0.4, ["Interface", "endpoints"])
    icon(s, "Res_Amazon-VPC_Endpoints_48.svg", bx - SZ / 2, r2, SZ, "Icon Gateway endpoint")
    text(s, bx - 0.42, r2 + 0.48, 0.84, 0.4, ["Gateway", "endpoint"])

    icon(s, "Arch_Amazon-Bedrock_64.svg", cx - SZ / 2, r1, SZ, "Icon Bedrock")
    text(s, cx - 0.56, r1 + 0.48, 1.12, 0.4, ["Amazon Bedrock", "Claude Sonnet 5.5"])
    icon(s, "Arch_Amazon-Simple-Storage-Service_64.svg", cx - SZ / 2, r2, SZ, "Icon S3")
    text(s, cx - 0.56, r2 + 0.48, 1.12, 0.4, ["Amazon S3", "landing bucket"])

    icon(s, "Arch_AWS-Identity-and-Access-Management_64.svg", sx - SZ / 2, r1, SZ, "Icon IAM")
    text(s, sx - 0.47, r1 + 0.48, 0.94, 0.4, ["AWS IAM", "instance role"])
    icon(s, "Arch_AWS-Systems-Manager_64.svg", sx - SZ / 2, r3, SZ, "Icon Systems Manager")
    text(s, sx - 0.47, r3 + 0.48, 0.94, 0.55, ["AWS Systems", "Manager", "Session Manager"])

    # escalation path (solid) and model return path (dashed)
    ya, yb = 5.6, 5.8
    gate_r = cols[2] + SZ / 2
    arrow(s, [(gate_r, ya), (sx - SZ / 2, ya)], name="Arrow 4 escalations WAN")
    arrow(s, [(sx + SZ / 2, ya), (ax - SZ / 2, ya)], name="Arrow 4 escalations to receiver")
    arrow(s, [(ax - SZ / 2, yb), (sx + SZ / 2, yb)], dashed=True, name="Arrow 8 bundle to SSM")
    arrow(s, [(sx - SZ / 2, yb), (gate_r, yb)], dashed=True, name="Arrow 8 bundle to edge")
    marker(s, proto, 4, 4.06, 5.18)
    marker(s, proto, 8, 4.06, 5.98)

    # outer loop <-> interface endpoint <-> Bedrock
    yr1 = r1 + SZ / 2
    arrow(s, [(ax + SZ / 2, yr1), (bx - SZ / 2, yr1)], both=True, name="Arrow 6 to endpoint")
    arrow(s, [(bx + SZ / 2, yr1), (cx - SZ / 2, yr1)], both=True, name="Arrow 6 to Bedrock")
    marker(s, proto, 6, cx - 0.14, r1 - 0.36)
    # EC2 instance <-> gateway endpoint <-> S3
    yr2 = r2 + SZ / 2
    arrow(s, [(EC2_X + EC2_W, yr2), (bx - SZ / 2, yr2)], both=True, name="Arrow 5 to gateway")
    arrow(s, [(bx + SZ / 2, yr2), (cx - SZ / 2, yr2)], both=True, name="Arrow 5 to S3")
    marker(s, proto, 5, ax - 0.62, r3 - 0.36)
    marker(s, proto, 7, ax - 0.62, r1 + 0.02)

    # ---- footnote (legend + caveats)
    text(s, 0.3, 7.0, 9.3, 0.45, FOOTNOTE, size=9, align=PP_ALIGN.LEFT,
         name="Footnote")

    # ---- speaker notes: alt text
    notes = s.notes_slide.notes_text_frame
    notes.text = ("Alt text: Reference architecture for DAQIRI Hybrid Edge-to-Cloud. "
                  "Left: a research facility with a 15 T FTICR mass spectrometer, a "
                  "transient capture unit, and an NVIDIA DGX Spark running NVIDIA DAQIRI, "
                  "an edge reduce step, and a triage gate. Top: Instrument Registry on "
                  "Amazon Neptune Analytics sends a run spec to the edge. Right: AWS Cloud, "
                  "Region us-west-2, a VPC with Block Public Access, and an Amazon EC2 "
                  "instance running the receiver and outer loop, connected through VPC "
                  "endpoints to Amazon S3 and Amazon Bedrock. Escalations travel over AWS "
                  "Systems Manager Session Manager; the retrained model bundle returns "
                  "over the same outbound session.")
    for p in notes.paragraphs:
        for r in p.runs:
            set_run_font(r, 12)

    prs.save(str(OUT))
    scrub_package(OUT)
    print(f"wrote {OUT}")


def scrub_package(path: Path) -> None:
    """Remove template leftovers that would identify people or misstate review.

    The AWS template carries its last editor's name in docProps/core.xml, a
    comment-author list (with no comments) and a "Reviewed for technical
    accuracy Month Day, 2022" footer on the slide master. Rewrite the package
    without them, so a public copy names no individual.
    """
    import re
    import zipfile

    def edit(name: str, data: bytes) -> bytes | None:
        if name == "ppt/commentAuthors.xml":
            return None  # drop the part
        text = data.decode("utf-8")
        if name == "docProps/core.xml":
            text = re.sub(r"<dc:title>.*?</dc:title>",
                          "<dc:title>DAQIRI Hybrid Edge-to-Cloud</dc:title>", text)
            text = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>",
                          "<cp:lastModifiedBy></cp:lastModifiedBy>", text)
        elif name == "ppt/_rels/presentation.xml.rels":
            text = re.sub(r'<Relationship [^>]*Target="commentAuthors\.xml"[^>]*/>', "", text)
        elif name == "[Content_Types].xml":
            text = re.sub(r'<Override PartName="/ppt/commentAuthors\.xml"[^>]*/>', "", text)
        elif name.startswith("ppt/slideMasters/") and name.endswith(".xml"):
            text = text.replace("Reviewed for technical accuracy Month Day, 2022", "")
            text = text.replace("© 2022, Amazon Web Services", "© 2026, Amazon Web Services")
        else:
            return data
        return text.encode("utf-8")

    tmp = path.with_suffix(".tmp.pptx")
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename.endswith(".xml") or info.filename.endswith(".rels"):
                data = edit(info.filename, data)
            if data is not None:
                dst.writestr(info, data)
    tmp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path)
    ap.add_argument("--scrub-only", action="store_true",
                    help="only remove template metadata from the existing output pptx")
    a = ap.parse_args()
    if a.scrub_only:
        scrub_package(OUT)
        print(f"scrubbed {OUT}")
    else:
        if a.template is None:
            ap.error("--template is required unless --scrub-only")
        build(a.template)
