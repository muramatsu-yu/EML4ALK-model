"""Export the reaction network at the shared manuscript width and typography."""

from matplotlib.text import Text
from ..publication_style import FONT, FULL_WIDTH, MM
from ..plotting import _save
from .paths import OUTPUTS, FIGURES, CONFIG


def save_figure(fig, path):
    """Preserve the network coordinates while scaling its fonts and line widths."""
    width, height = fig.get_size_inches()
    factor = FULL_WIDTH * MM / width
    fig.set_size_inches(FULL_WIDTH * MM, height * factor)
    for text in fig.findobj(Text):
        text.set_fontfamily("Arial")
        text.set_fontsize(
            max(FONT["tick"], min(FONT["title"], text.get_fontsize() * factor))
        )
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(FONT["label"])
        ax.yaxis.label.set_fontsize(FONT["label"])
        ax.title.set_fontsize(FONT["heading"])
        ax.tick_params(labelsize=FONT["tick"])
        for line in ax.lines:
            line.set_linewidth(max(0.5, min(1.5, line.get_linewidth() * factor)))
    _save(
        fig,
        (FIGURES / path.relative_to(OUTPUTS)).with_suffix(""),
        tuple(CONFIG["plotting"]["formats"]),
        int(CONFIG["plotting"]["dpi"]),
    )
