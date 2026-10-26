"""Use the manuscript export style and keep figures separate from tables."""

from pathlib import Path
import textwrap
from matplotlib.text import Text
from ..publication_style import FONT, FULL_WIDTH, MM
from ..plotting import _save
from .paths import OUTPUTS, FIGURES, CONFIG


def figure_path(path):
    path = Path(path)
    result = FIGURES / path.relative_to(OUTPUTS)
    result.parent.mkdir(parents=True, exist_ok=True)
    return result


def save_figure(fig, path, **kwargs):
    """Standardize typography and publication width using the existing exporter."""
    path = figure_path(path)
    saved = getattr(fig, "_eml4alk_saved_stems", set())
    if str(path.with_suffix("")) in saved:
        return
    if not getattr(fig, "_eml4alk_publication_size", False):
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
            if ax.get_legend():
                for text in ax.get_legend().get_texts():
                    text.set_fontsize(FONT["legend"])
            for line in ax.lines:
                line.set_linewidth(max(0.5, min(1.5, line.get_linewidth() * factor)))
        for text in fig.texts:
            if text is not fig._suptitle:
                text.set_text(
                    "\n".join(
                        textwrap.fill(line, width=130, break_long_words=False)
                        for line in text.get_text().splitlines()
                    )
                )
        for legend in fig.legends:
            for text in legend.get_texts():
                text.set_fontsize(FONT["legend"])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        footer = [
            text
            for text in fig.texts
            if text is not fig._suptitle and text.get_position()[1] < 0.2
        ]
        if footer:
            cursor = 0.015
            for text in sorted(footer, key=lambda t: t.get_position()[1]):
                box = text.get_window_extent(renderer).transformed(
                    fig.transFigure.inverted()
                )
                x, y = text.get_position()
                text.set_position((x, y + cursor - box.y0))
                cursor += box.height + 0.012
            if not any(ax.axison for ax in fig.axes):
                fig.subplots_adjust(bottom=max(fig.subplotpars.bottom, cursor + 0.02))
        # Recompute spacing at the publication size, after resizing the fonts.
        # Pure network drawings retain their explicit coordinate layout.
        if any(ax.axison for ax in fig.axes):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bottom = 0.03
            top = 0.94 if fig._suptitle is not None else 0.98
            for artist in [*fig.texts, *fig.legends]:
                if artist is fig._suptitle:
                    continue
                box = artist.get_window_extent(renderer).transformed(
                    fig.transFigure.inverted()
                )
                if box.y0 < 0.35:
                    bottom = max(bottom, box.y1 + 0.035)
                elif box.y0 > 0.65:
                    top = min(top, box.y0 - 0.025)
            fig.tight_layout(
                rect=(0.01, min(bottom, 0.35), 0.99, max(top, 0.65)), w_pad=1, h_pad=1.2
            )
            fig.canvas.draw()
            rotated = False
            for ax in fig.axes:
                labels = [
                    t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()
                ]
                boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in labels]
                if any(a.x1 > b.x0 for a, b in zip(boxes, boxes[1:])):
                    for text in labels:
                        text.set_rotation(90)
                        text.set_ha("center")
                    rotated = True
            if rotated:
                fig.tight_layout(
                    rect=(0.01, min(bottom, 0.35), 0.99, max(top, 0.65)),
                    w_pad=1,
                    h_pad=1.2,
                )
        fig._eml4alk_publication_size = True
    _save(
        fig,
        path.with_suffix(""),
        tuple(CONFIG["plotting"]["formats"]),
        int(CONFIG["plotting"]["dpi"]),
    )
    saved.add(str(path.with_suffix("")))
    fig._eml4alk_saved_stems = saved
