"""Convert the reference-architecture slide into a matching .drawio file.

Every shape keeps the position and size it has in the .pptx (100 px per inch),
so the draw.io render is the same layout as the slide. Used to render the PNG
when PowerPoint automation is not available:

    PYTHONPATH=pylibs /opt/homebrew/bin/python3.12 assets/architecture/pptx_to_drawio.py
    "/Applications/draw.io.app/Contents/MacOS/draw.io" --no-sandbox -x -f png -s 2 \
        -o assets/images/architecture.png \
        assets/architecture/daqiri-hybrid-reference-architecture.drawio
"""
from __future__ import annotations

import base64
import html
from pathlib import Path
from xml.sax.saxutils import quoteattr  # nosec B406  # nosemgrep: python.lang.security.use-defused-xml - attribute escaping only, no XML parsing

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
SRC = HERE / "daqiri-hybrid-reference-architecture.pptx"
OUT = HERE / "daqiri-hybrid-reference-architecture.drawio"
PX = 100.0  # px per inch
EMU_IN = 914400.0
ASVG = "{http://schemas.microsoft.com/office/drawing/2016/SVG/main}svgBlip"
THEME = {"accent3": "007CBD", "tx1": "232F3C", "lt1": "FFFFFF"}


def px(emu):
    return round(emu / EMU_IN * PX, 2)


def pt2px(pt):
    return round(pt / 72.0 * PX, 2)


def color_of(el):
    if el is None:
        return None
    srgb = el.find(qn("a:srgbClr"))
    if srgb is not None:
        return "#" + srgb.get("val")
    sch = el.find(qn("a:schemeClr"))
    if sch is not None:
        return "#" + THEME.get(sch.get("val"), "232F3E")
    return None


def shape_style(sp):
    sppr = sp._element.find(qn("p:spPr"))
    fill = "none"
    sf = sppr.find(qn("a:solidFill"))
    if sf is not None:
        fill = color_of(sf)
    ln = sppr.find(qn("a:ln"))
    stroke, width, dashed = "none", 0, False
    if ln is not None and ln.find(qn("a:noFill")) is None:
        stroke = color_of(ln.find(qn("a:solidFill"))) or "none"
        width = pt2px(int(ln.get("w", "12700")) / 12700.0)
        dashed = ln.find(qn("a:prstDash")) is not None
    return fill, stroke, width, dashed


def run_html(r, default_size=12):
    rpr = r._r.find(qn("a:rPr"))
    size = (r.font.size.pt if r.font.size else default_size)
    bold = bool(r.font.bold)
    col = "#232F3E"
    if rpr is not None:
        c = color_of(rpr.find(qn("a:solidFill")))
        if c:
            col = c
    css = f"font-size:{pt2px(size)}px;color:{col};font-family:Arial;"
    if bold:
        css += "font-weight:bold;"
    return f'<span style="{css}">{html.escape(r.text)}</span>'


def label_html(sp):
    parts = []
    for p in sp.text_frame.paragraphs:
        runs = "".join(run_html(r) for r in p.runs)
        parts.append(f"<div>{runs or '&nbsp;'}</div>")
    return "".join(parts)


def align_of(sp):
    algn = None
    for p in sp.text_frame.paragraphs:
        ppr = p._p.find(qn("a:pPr"))
        if ppr is not None and ppr.get("algn"):
            algn = ppr.get("algn")
            break
    return {"l": "left", "r": "right", "ctr": "center"}.get(algn, "left")


def main():
    prs = Presentation(str(SRC))
    s = prs.slides[0]
    cells = []
    nid = [2]

    def add(xml):
        cells.append(xml)

    def new_id():
        nid[0] += 1
        return f"c{nid[0]}"

    for sp in s.shapes:
        x, y, w, h = px(sp.left), px(sp.top), px(sp.width), px(sp.height)
        if sp.shape_type == MSO_SHAPE_TYPE.PICTURE:
            blip = sp._element.find(".//" + qn("a:blip"))
            svgb = blip.find(".//" + ASVG)
            if svgb is not None:
                part = s.part.related_part(svgb.get(qn("r:embed")))
                data, mime = part.blob, "image/svg+xml"
            else:
                data, mime = sp.image.blob, "image/png"
            b64 = base64.b64encode(data).decode()
            style = (f"shape=image;verticalLabelPosition=bottom;aspect=fixed;"
                     f"imageAspect=0;image=data:{mime},{b64};")
            add(f'<mxCell id="{new_id()}" value="" style="{style}" vertex="1" parent="1">'
                f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
            continue

        geom = sp._element.find(".//" + qn("a:custGeom"))
        prst = sp._element.find(".//" + qn("a:prstGeom"))
        is_line = sp.shape_type == MSO_SHAPE_TYPE.LINE or (
            prst is not None and prst.get("prst") in ("line", "straightConnector1"))
        if geom is not None or is_line:
            ln = sp._element.find(qn("p:spPr")).find(qn("a:ln"))
            stroke = color_of(ln.find(qn("a:solidFill"))) or "#545B64"
            width = pt2px(int(ln.get("w", "12700")) / 12700.0)
            dashed = ln.find(qn("a:prstDash")) is not None
            he, te = ln.find(qn("a:headEnd")), ln.find(qn("a:tailEnd"))
            start = "open" if he is not None and he.get("type") not in (None, "none") else "none"
            end = "open" if te is not None and te.get("type") not in (None, "none") else "none"
            if geom is not None:
                path = geom.find(".//" + qn("a:path"))
                pts = []
                for seg in path:
                    for pt in seg.findall(qn("a:pt")):
                        pts.append((x + px(int(pt.get("x"))), y + px(int(pt.get("y")))))
            else:
                pts = [(x, y), (x + w, y + h)]
            style = (f"endArrow={end};startArrow={start};endSize=7;startSize=7;"
                     f"html=1;rounded=0;edgeStyle=none;strokeColor={stroke};"
                     f"strokeWidth={width};{'dashed=1;dashPattern=6 4;' if dashed else ''}")
            mids = "".join(f'<mxPoint x="{a}" y="{b}"/>' for a, b in pts[1:-1])
            add(f'<mxCell id="{new_id()}" style="{style}" edge="1" parent="1">'
                f'<mxGeometry relative="1" as="geometry">'
                f'<mxPoint x="{pts[0][0]}" y="{pts[0][1]}" as="sourcePoint"/>'
                f'<mxPoint x="{pts[-1][0]}" y="{pts[-1][1]}" as="targetPoint"/>'
                f'<Array as="points">{mids}</Array></mxGeometry></mxCell>')
            continue

        fill, stroke, width, dashed = shape_style(sp)
        shape = "rounded=1;arcSize=12;" if (prst is not None and prst.get("prst") == "roundRect") else "rounded=0;"
        value = ""
        valign = "top"
        tf_style = "spacing=0;spacingLeft=2;spacingRight=2;"
        if sp.has_text_frame and sp.text_frame.text.strip():
            value = label_html(sp)
            body = sp.text_frame._txBody.find(qn("a:bodyPr"))
            if body is not None and body.get("anchor") == "ctr":
                valign = "middle"
        style = (f"{shape}whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                 f"strokeWidth={width};{'dashed=1;dashPattern=6 4;' if dashed else ''}"
                 f"align={align_of(sp) if value else 'center'};verticalAlign={valign};"
                 f"{tf_style}fontFamily=Arial;")
        add(f'<mxCell id="{new_id()}" value={quoteattr(value)} style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    W, H = px(prs.slide_width), px(prs.slide_height)
    doc = (
        '<mxfile host="build" type="device"><diagram id="ra" name="Reference architecture">'
        f'<mxGraphModel dx="{W}" dy="{H}" grid="0" gridSize="10" guides="1" tooltips="1" '
        f'connect="0" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" '
        f'pageHeight="{H}" math="0" shadow="0" background="#FFFFFF"><root>'
        '<mxCell id="0"/><mxCell id="1" parent="0"/>'
        # white page-sized background so the export covers the full slide
        f'<mxCell id="bg" value="" style="rounded=0;fillColor=#FFFFFF;strokeColor=none;" '
        f'vertex="1" parent="1"><mxGeometry x="0" y="0" width="{W}" height="{H}" as="geometry"/></mxCell>'
        + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
    OUT.write_text(doc)
    print(f"wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
