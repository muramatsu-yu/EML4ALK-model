"""Shared focused reaction-activity layout and ribbon drawing helpers.

Links express signalling influence rather than conserved mass transfer.
The layout is retained from the original PR, with complete ERBB–Shc inputs.
"""

from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch

CONDITIONS = ("untreated", "alk_inhibition_80")
NODES = {
    "pErbB1 + PI3K": (0.65, 4.60),
    "pErbB1:PI3K": (2.03, 4.60),
    "pErbB1:aPI3K": (3.41, 4.60),
    "pErbB2/3 + PI3K": (0.65, 3.35),
    "pErbB2/3:PI3K": (2.03, 3.35),
    "pErbB2/3:aPI3K": (3.41, 3.35),
    "pALK + PI3K": (0.65, 2.10),
    "pALK:PI3K": (2.03, 2.10),
    "pALK:aPI3K": (3.41, 2.10),
    "aPI3K": (4.79, 3.35),
    "PIP3": (6.17, 3.35),
    "pAKT": (7.55, 3.35),
    "pALK + Shc": (0.65, 0.85),
    "pALK:Shc": (2.03, 0.85),
    "pALK:pShc": (3.41, 0.85),
    "pShc:GS": (4.79, 0.85),
    "Ras-GTP": (6.17, 0.85),
    "aRaf": (7.55, 0.85),
    "pMEK": (8.93, 0.85),
    "pERK": (10.31, 0.85),
    "pErbB1 + Shc": (0.65, -0.40),
    "pErbB1:Shc": (2.03, -0.40),
    "pErbB1:pShc": (3.41, -0.40),
    "pErbB2/3 + Shc": (0.65, -1.45),
    "pErbB2/3:Shc": (2.03, -1.45),
    "pErbB2/3:pShc": (3.41, -1.45),
}
EDGES = {
    3: ("pErbB1 + PI3K", "pErbB1:PI3K"),
    4: ("pErbB1:PI3K", "pErbB1:aPI3K"),
    5: ("pErbB1:aPI3K", "aPI3K"),
    12: ("pErbB2/3 + PI3K", "pErbB2/3:PI3K"),
    13: ("pErbB2/3:PI3K", "pErbB2/3:aPI3K"),
    14: ("pErbB2/3:aPI3K", "aPI3K"),
    20: ("pALK + PI3K", "pALK:PI3K"),
    21: ("pALK:PI3K", "pALK:aPI3K"),
    22: ("pALK:aPI3K", "aPI3K"),
    42: ("aPI3K", "PIP3"),
    44: ("PIP3", "pAKT"),
    23: ("pALK + Shc", "pALK:Shc"),
    24: ("pALK:Shc", "pALK:pShc"),
    25: ("pALK:pShc", "pShc:GS"),
    32: ("pShc:GS", "Ras-GTP"),
    35: ("Ras-GTP", "aRaf"),
    37: ("aRaf", "pMEK"),
    39: ("pMEK", "pERK"),
    6: ("pErbB1 + Shc", "pErbB1:Shc"),
    7: ("pErbB1:Shc", "pErbB1:pShc"),
    8: ("pErbB1:pShc", "pShc:GS"),
    15: ("pErbB2/3 + Shc", "pErbB2/3:Shc"),
    16: ("pErbB2/3:Shc", "pErbB2/3:pShc"),
    17: ("pErbB2/3:pShc", "pShc:GS"),
}

FOCUSED = tuple(sorted(EDGES))


def node_width(name):
    return 1.08 if len(name) > 11 else (0.99 if len(name) > 8 else 0.82)


def node_label(name):
    # Keep the longer receptor-complex names readable at manuscript width.
    if name.startswith("pErbB"):
        return name.replace(" + ", "\n+ ").replace(":", ":\n")
    return name


def ribbon(ax, x0, y0, x1, y1, h, color):
    mid = (x0 + x1) / 2
    tip = 0.08
    verts = [
        (x0, y0 + h / 2),
        (mid, y0 + h / 2),
        (mid, y1 + h / 2),
        (x1 - tip, y1 + h / 2),
        (x1, y1),
        (x1 - tip, y1 - h / 2),
        (mid, y1 - h / 2),
        (mid, y0 - h / 2),
        (x0, y0 - h / 2),
        (x0, y0 + h / 2),
    ]
    codes = [
        MPath.MOVETO,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.LINETO,
        MPath.LINETO,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.CURVE4,
        MPath.CLOSEPOLY,
    ]
    ax.add_patch(
        PathPatch(
            MPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.77, zorder=2
        )
    )
