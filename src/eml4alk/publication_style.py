"""Shared figure dimensions, typography and panel labels."""

MM = 1 / 25.4
FULL_WIDTH = 180.0
HALF_WIDTH = 88.0
FONT = {"title": 9.0, "heading": 8.0, "label": 7.0, "tick": 6.0,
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
