"""Shared figure dimensions, typography, pathway colors and panel labels."""

import math
import re

from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform


VARIANT_DIFFERENCE_CMAP = "coolwarm"

MM = 1 / 25.4
FULL_WIDTH = 180.0
HALF_WIDTH = 88.0
FONT = {"title": 9.0, "heading": 8.0, "variant": 9.0, "label": 7.0, "tick": 6.0,
        "legend": 6.0, "annotation": 3.0, "panel": 11.0}


def figure_size(width_mm: float, height_mm: float) -> tuple[float, float]:
    return width_mm * MM, height_mm * MM


RC = {
    "font.size": FONT["label"], "axes.titlesize": FONT["heading"],
    "figure.titlesize": FONT["title"], "axes.labelsize": FONT["label"],
    "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"],
    "legend.fontsize": FONT["legend"], "axes.linewidth": .6,
    "axes.labelpad": 2.0, "axes.titlepad": 4.0,
    "xtick.major.width": .5, "ytick.major.width": .5,
    "xtick.minor.width": .4, "ytick.minor.width": .4,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
    "lines.linewidth": .7, "grid.linewidth": .4,
    "boxplot.boxprops.linewidth": .6, "boxplot.whiskerprops.linewidth": .6,
    "boxplot.capprops.linewidth": .6, "boxplot.medianprops.linewidth": .7,
    "savefig.bbox": None,
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.bfit": "Arial:italic:bold",
    "mathtext.sf": "Arial",
    "mathtext.tt": "Arial",
    "mathtext.cal": "Arial",
    "mathtext.fallback": None,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
}


PATHWAY_TARGETS = {
    "RTK (ALK/ERBB)": ("pALK", "pErbB1", "pErbB2_3"),
    "PI3K/AKT": ("aPI3K", "PIP3", "pAKT"),
    "MAPK/ERK": ("pShc_GS", "Ras_GTP", "aRaf", "pMEK", "pERK"),
}
PATHWAY_COLORS = {
    "RTK (ALK/ERBB)": "#3B948B",
    "PI3K/AKT": "#BF3431",
    "MAPK/ERK": "#2E5C96",
}
TARGET_COLORS = {target: PATHWAY_COLORS[pathway]
                 for pathway, targets in PATHWAY_TARGETS.items() for target in targets}


# The saved flux control label uses ALK without its phosphorylation prefix.
_LABEL_TARGET_COLORS = {**TARGET_COLORS, "ALK": TARGET_COLORS["pALK"]}
_TARGET_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, _LABEL_TARGET_COLORS)) + r")(?![A-Za-z0-9_])"
)


def _target_label_parts(text: str, default_color):
    """Keep separators and annotations verbatim, coloring only exact target tokens."""
    end = 0
    for match in _TARGET_PATTERN.finditer(text):
        if match.start() > end:
            yield text[end:match.start()], default_color
        yield match.group(), _LABEL_TARGET_COLORS[match.group()]
        end = match.end()
    if end < len(text):
        yield text[end:], default_color


class _PathwayText(Text):
    """A normal tick label whose target tokens are drawn in pathway colors.

    The complete Text remains responsible for measurement and alignment. Only
    drawing is split, using its renderer-computed baseline so rotation, tight
    layout and vector exports retain the original label geometry.
    """

    def draw(self, renderer):
        if not self.get_visible() or not self.get_text():
            return
        # These labels are literal one-line identifiers, never TeX/mathtext.
        if self.get_usetex() or "\n" in self.get_text() or "$" in self.get_text():
            return super().draw(renderer)
        # Text exposes no public baseline-layout API. Reuse its own layout
        # rather than approximating the rotation/alignment from a bounding box.
        _, layout, _ = self._get_layout(renderer)
        origin = self.get_transform().transform(self.get_unitless_position())
        x, y = origin + layout[0][2:]
        angle = math.radians(self.get_rotation())
        prefix = ""
        for part, color in _target_label_parts(self.get_text(), self.get_color()):
            advance = renderer.get_text_width_height_descent(
                prefix, self.get_fontproperties(), ismath=False
            )[0] if prefix else 0.0
            fragment = Text()
            fragment.update_from(self)
            fragment.set_figure(self.get_figure())
            fragment.set_transform(IdentityTransform())
            fragment.set_position((x + advance * math.cos(angle),
                                   y + advance * math.sin(angle)))
            fragment.set_text(part)
            fragment.set_color(color)
            fragment.set_horizontalalignment("left")
            fragment.set_verticalalignment("baseline")
            fragment.set_rotation(self.get_rotation())
            fragment.set_rotation_mode("anchor")
            fragment.draw(renderer)
            prefix += part
        self.stale = False


def color_target_labels(ax) -> None:
    """Color each target in tick labels, retaining original text and placement."""
    for axis in (ax.xaxis, ax.yaxis):
        for tick in axis.get_major_ticks() + axis.get_minor_ticks():
            for attr in ("label1", "label2"):
                label = getattr(tick, attr)
                text = label.get_text()
                if text in TARGET_COLORS:
                    label.set_color(TARGET_COLORS[text])
                elif _TARGET_PATTERN.search(text) and not isinstance(label, _PathwayText):
                    colored = _PathwayText()
                    colored.update_from(label)
                    colored.set_text(text)
                    colored.set_position(label.get_position())
                    colored.set_rotation_mode(label.get_rotation_mode())
                    colored.set_figure(label.get_figure())
                    colored.axes = label.axes
                    setattr(tick, attr, colored)


def add_pathway_legend(fig, *, y: float, targets=None) -> None:
    """Add a pathway key."""
    from matplotlib.lines import Line2D

    if targets is not None:
        targets = {"pALK" if match.group() == "ALK" else match.group()
                   for label in targets for match in _TARGET_PATTERN.finditer(str(label))}
    handles = [Line2D([], [], color=color, linewidth=1.5, label=pathway)
               for pathway, color in PATHWAY_COLORS.items()
               if targets is None or not targets.isdisjoint(PATHWAY_TARGETS[pathway])]
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y),
                   ncols=len(handles), frameon=False, fontsize=FONT["legend"],
                   handlelength=.9, handletextpad=.4, columnspacing=1.2,
                   borderaxespad=0)


def add_colorbar_end_labels(colorbar, *, top: str, bottom: str,
                            ha: str = "center") -> None:
    """Explain the endpoints without changing the scale or numerical ticks."""
    for text, y, offset, va in ((top, 1., 5., "bottom"), (bottom, 0., -5., "top")):
        colorbar.ax.annotate(text, xy=(.5, y), xycoords="axes fraction",
                            xytext=(0, offset), textcoords="offset points",
                            ha=ha, va=va, fontsize=FONT["label"],
                            fontweight="bold", annotation_clip=False)


def add_panel_label(fig, letter: str, *, x_mm: float = 1., y_mm: float = 1.) -> None:
    """Anchor a manuscript letter to the canvas, independently of plot labels."""
    gid = f"panel_label_{letter}"
    if any(text.get_gid() == gid for text in fig.texts):
        return
    width, height = fig.get_size_inches() / MM
    text = fig.text(x_mm / width, 1 - y_mm / height, letter,
                    ha="left", va="top", fontsize=FONT["panel"], fontweight="bold")
    text.set_gid(gid)
    text.set_in_layout(False)


def configure_publication_style():
    """Apply the shared style and register an explicitly available Arial family."""
    import os
    from pathlib import Path
    import matplotlib
    from matplotlib import font_manager
    directories = [Path('/mnt/c/Windows/Fonts')]
    if os.environ.get('EML4ALK_ARIAL_DIR'):
        directories.insert(0, Path(os.environ['EML4ALK_ARIAL_DIR']))
    for directory in directories:
        for name in ('arial.ttf', 'arialbd.ttf', 'ariali.ttf', 'arialbi.ttf'):
            path = directory / name
            if path.is_file():
                font_manager.fontManager.addfont(str(path))
    font_manager.findfont('Arial', fallback_to_default=False)
    matplotlib.rcParams.update(RC)
