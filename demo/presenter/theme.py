"""AWS palette and status colors for the presenter TUI.

Every number on screen carries a status color:
  measured  emerald  measured on real hardware (live run or recorded live run)
  estimate  amber    planning estimate or inferred value
  sim       red      offline simulation, or not built
"""

from __future__ import annotations

from rich.text import Text

INK_DEEP = "#16191F"   # Squid Ink, background
INK = "#232F3E"        # Squid Ink, panels
INK_LIGHT = "#37475A"  # borders, pending cells
ORANGE = "#FF9900"     # Smile Orange, accent and "escalated"
WHITE = "#FFFFFF"
MUTED = "#AAB7B8"
EMERALD = "#2ECC71"
AMBER = "#F5C451"
RED = "#E5786D"        # muted red

STATUS = {
    "measured": EMERALD,
    "recorded": EMERALD,
    "estimate": AMBER,
    "inferred": AMBER,
    "sim": RED,
    "notbuilt": RED,
}

STATUS_LABEL = {
    "measured": "measured",
    "recorded": "recorded live run",
    "estimate": "estimate",
    "inferred": "inferred",
    "sim": "offline simulation",
    "notbuilt": "not built",
}


def color(status: str) -> str:
    return STATUS.get(status, WHITE)


def num(value, status: str, bold: bool = True) -> Text:
    """A value painted with its status color."""
    style = color(status) + (" bold" if bold else "")
    return Text(str(value), style=style)


def legend() -> Text:
    t = Text()
    for i, (k, lab) in enumerate((("measured", "measured on hardware"),
                                  ("estimate", "estimate / inferred"),
                                  ("sim", "simulated / not built"))):
        if i:
            t.append("   ")
        t.append("■ ", style=color(k))
        t.append(lab, style=MUTED)
    return t
