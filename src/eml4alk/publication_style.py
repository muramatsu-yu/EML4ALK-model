"""Shared figure dimensions, typography, pathway colors and panel labels."""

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


def color_target_labels(ax) -> None:
    """Color exact single-protein tick labels with the public Text.set_color API."""
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        if label.get_text() in TARGET_COLORS:
            label.set_color(TARGET_COLORS[label.get_text()])


def add_pathway_legend(fig, *, y: float, targets=None) -> None:
    """Add a pathway key."""
    from matplotlib.lines import Line2D

    if targets is not None:
        targets = {part for label in targets for part in str(label).split(" + ")}
        if any(label.startswith("pALK only (") and label.endswith("%)") for label in targets):
            targets.add("pALK")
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
