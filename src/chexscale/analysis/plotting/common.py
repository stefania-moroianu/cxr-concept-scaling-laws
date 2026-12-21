"""What the figures share: fonts and colours, panel axes, the real reference and chance lines, the
rung colour bar and its highlights, the legend under the x label, and saving."""

from __future__ import annotations

import logging
import math
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import font_manager, patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter

from chexscale.analysis.scaling.models import richards

if TYPE_CHECKING:
    from chexscale.analysis.plotting.recipes import Recipe

FORMAT_COLOUR = {"impression": "#AA4499", "keyword": "#E36C2A"}
ENCODER = {
    "biovilt": "BioViL-T",
    "chexzero": "CheXzero",
}  # the image encoders, as figures name them
REAL, INK, BLACK = "#c1272d", "#333333", "#1a1a1a"
DOTTED = (0, (1, 1.4))
CMAP = mcolors.LinearSegmentedColormap.from_list(
    "viridis_truncated", matplotlib.colormaps["viridis"](np.linspace(0.06, 0.90, 256))
)
# Rung k trains on 1/2^k of the full set; the colour bar names each rung by that share.
RUNG_SIZE = {0: "100%", 1: "50%", 2: "25%", 3: "12.5%", 4: "6.25%", 5: "3.13%", 6: "1.56%"}
RUNG_SIZE |= {7: "0.78%", 8: "0.39%", 9: "0.20%", 10: "0.10%"}
CURVE_POINTS, EDGE_POINTS = 400, 80
HIGHLIGHT_ALPHA = 0.2
BAR_PAD_PT = 5.0  # around a highlighted colour bar tick label
# A note's anchor in axes coordinates, and its alignment, by corner.
CORNERS = {
    "lower left": (0.03, 0.04, "left", "baseline"),  # of the last line
    "lower right": (0.97, 0.04, "right", "baseline"),
    "upper left": (0.03, 0.96, "left", "top"),
    "upper right": (0.97, 0.96, "right", "top"),
}
SERIF = ["Nimbus Roman", "Times New Roman", "DejaVu Serif"]  # the paper used Nimbus Roman
X_LABEL = (
    "Number of Real Examples Seen During Training\n"
    "Labeled Positive for Finding $i$ ($P_i$, log scale)"
)
Y_LABEL = "Diagnostic Judge-panel AUROC\non Synthetic CXRs"
Curve = tuple[np.ndarray, np.ndarray]  # raw P (the axis is log scale), AUROC


def style(recipe: Recipe) -> dict:
    """The rcParams the figure is drawn and saved under."""
    small, large = recipe.font_pt, recipe.large_font_pt
    return {
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "cm",
        "font.size": small,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "axes.titlesize": large,
        "axes.labelsize": large,
        "figure.titlesize": large,
        "figure.labelsize": large,
        "legend.fontsize": large,
        "axes.linewidth": 0.9,
        "axes.edgecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": BLACK,
        "text.color": BLACK,
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.color": "#e3e3e3",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.dpi": recipe.dpi,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,  # embed TrueType, so the PDF text stays text
    }


def resolved_font(recipe: Recipe) -> str:
    """The serif font matplotlib actually uses here; others change the text widths."""
    with matplotlib.rc_context(style(recipe)):
        path = font_manager.findfont(font_manager.FontProperties(family="serif"))
    return font_manager.FontProperties(fname=path).get_name()


def halo() -> list:
    """A white outline under a curve."""
    return [patheffects.Stroke(linewidth=3.0, foreground="white"), patheffects.Normal()]


def spans(
    f: Callable[[np.ndarray], np.ndarray], a: float, b: float, recipe: Recipe
) -> tuple[Curve, tuple[Curve, ...]]:
    """Curve f of log10 P, solid over [a, b] and dotted from there to each axis edge."""
    lo, hi = recipe.xlim_log10
    xs = np.linspace(a, b, CURVE_POINTS)
    edges = [np.linspace(lo, a, EDGE_POINTS), np.linspace(b, hi, EDGE_POINTS)]
    return (10**xs, f(xs)), tuple((10**e, f(e)) for e in edges if e[-1] > e[0])


def grid(recipe: Recipe, n: int) -> tuple[Figure, list]:
    """A figure with the first n axes of the recipe's grid; the rest are hidden."""
    fig = Figure(figsize=recipe.size_in, layout="constrained")
    FigureCanvasAgg(fig)
    rows = math.ceil(n / recipe.columns)
    axes = list(fig.subplots(rows, recipe.columns, squeeze=False).ravel())
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def panel_axes(
    ax,
    recipe: Recipe,
    first_column: bool,
    yticks: tuple[float, float] = (0.2, 0.1),
    every_decade: bool = False,
) -> None:
    """Log exposure axis over the recipe's decades, every other one labelled (or every one);
    linear y with major and minor tick steps."""
    lo, hi = recipe.xlim_log10
    ax.set_xscale("log")
    ax.set_xlim(10**lo, 10**hi)
    ax.set_ylim(*recipe.ylim)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=100))  # every decade
    ax.xaxis.set_major_formatter(FuncFormatter(_decade if every_decade else _even_decade))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(yticks[0]))
    ax.yaxis.set_minor_locator(MultipleLocator(yticks[1]))
    ax.grid(True, which="minor", axis="y")
    ax.tick_params(which="minor", length=2.2, color="#999999")
    if not first_column:
        ax.tick_params(axis="y", which="both", labelleft=False)


def _decade(value: float, _position: object) -> str:
    """Tick label for a decade: 10^e."""
    return rf"$\mathdefault{{10^{{{round(math.log10(value))}}}}}$"


def _even_decade(value: float, position: object) -> str:
    """Tick label for every other decade: 10^0, 10^2, ...; the odd decades get grid lines only."""
    return _decade(value, position) if round(math.log10(value)) % 2 == 0 else ""


def real_and_chance(ax, reference: tuple[float, float, float] | None, lw: float = 0.9) -> None:
    """Chance, and the real AUROC (value, ci_lo, ci_hi) with its interval when there is one."""
    ax.axhline(richards.FLOOR, color=BLACK, ls=DOTTED, lw=lw, zorder=2.5, gid="chance")
    real(ax, reference, lw)


def real(ax, reference: tuple[float, float, float] | None, lw: float = 0.9) -> None:
    """The real reference (value, ci_lo, ci_hi), with its interval when there is one."""
    if reference is not None:
        value, ci_lo, ci_hi = reference
        if ci_lo < ci_hi:  # False for a missing interval (NaN)
            ax.axhspan(ci_lo, ci_hi, color=REAL, alpha=0.1, lw=0, zorder=1.2, gid="ci")
        ax.axhline(value, color=REAL, ls=DOTTED, lw=lw, zorder=2.6, gid="reference")


def real_handle(band: bool = True, lw: float = 0.9):
    """The real reference's legend handle: its interval and line, or the line alone."""
    line = Line2D([], [], color=REAL, ls=DOTTED, lw=lw)
    return (Patch(color=REAL, alpha=0.2, lw=0), line) if band else line


def legend_tail() -> list:
    """The real AUROC and chance legend handles."""
    return [real_handle(), Line2D([], [], color=BLACK, ls=DOTTED, lw=0.9)]


def note(ax, text: str, recipe: Recipe, gid: str, corner: str = "lower left") -> None:
    """A boxed note in a corner of the panel."""
    x, y, ha, va = CORNERS[corner]
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        transform=ax.transAxes,
        fontsize=recipe.font_pt,
        color=INK,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#dddddd", "alpha": 0.7},
        zorder=7,
        gid=gid,
    )


def colour_bar(
    fig: Figure,
    axes: list,
    norm: mcolors.Normalize,
    rungs: Sequence[int],
    recipe,
    label: Sequence[str] | None = None,
):
    """The rung colour bar along the top right of the grid, largest training set at the top; its
    label's parts each wrap on their own (by default, what the shares are of)."""
    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=CMAP),
        ax=axes,
        ticks=rungs,
        shrink=0.7,
        anchor=(0.0, 1.0),
        aspect=21,
        pad=0.01,
    )
    bar.ax.set_gid("colour_bar")
    bar.set_ticklabels([RUNG_SIZE[k] for k in rungs])
    bar.ax.invert_yaxis()
    if label is None:
        label = ["Training Dataset Size", f"(% of all {recipe.n_train_images:,} real images)"]
    label = "\n".join(textwrap.fill(part, 9) for part in label)
    # Starts at the bar's left edge, so it extends over the tick labels' margin, not a panel.
    bar.ax.set_xlabel(label, fontsize=recipe.large_font_pt, ha="left", multialignment="center")
    bar.ax.xaxis.set_label_coords(0.0, -0.02)
    bar.outline.set_linewidth(0.8)
    return bar


def box(fig: Figure, corners, colour, zorder: float, gid: str) -> None:
    """A translucent box between two corners in display units, in figure coordinates."""
    (x0, y0), (x1, y1) = fig.transFigure.inverted().transform(corners)
    x1 = min(x1, 1.0)  # a box past the right edge would widen the saved figure
    box = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, lw=0, zorder=zorder)
    box.set(facecolor=colour, alpha=HIGHLIGHT_ALPHA, gid=gid)
    fig.add_artist(box)


def bold_rungs(bar, rungs: Sequence[int]) -> dict:
    """The colour bar's tick labels by rung, those of `rungs` in bold. Call it before the layout,
    which then leaves room for them."""
    ticks = zip(bar.ax.get_yticks(), bar.ax.get_yticklabels(), strict=True)
    labels = {round(t): label for t, label in ticks}
    for k in rungs:
        labels[k].set_fontweight("bold")
    return labels


def highlight_bar(fig: Figure, bar, labels: dict, rungs: Sequence[int], norm) -> None:
    """A box over each of `rungs` on the colour bar, half a rung up and down, from just left of
    the bar to just past the rung's label."""
    renderer = fig.canvas.get_renderer()
    pad = BAR_PAD_PT / 72 * fig.dpi
    x0 = bar.ax.get_window_extent(renderer).x0 - pad
    for k in rungs:
        y = sorted(bar.ax.transData.transform([(0, k - 0.5), (0, k + 0.5)])[:, 1])
        x1 = labels[k].get_window_extent(renderer).x1 + pad
        box(fig, [(x0, y[0]), (x1, y[1])], CMAP(norm(k)), 10, f"colour_bar_highlight/{k}")


def legend_below(fig: Figure, x_label, handles: list, labels: Sequence[str], ncol: int) -> None:
    """Lay the figure out, freeze it, and hang the legend under the shared x label, which the
    layout's bottom margin would make it overlap."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    y0 = x_label.get_window_extent().transformed(fig.transFigure.inverted()).y0
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y0 - 0.008),
        ncol=ncol,
        frameon=True,
        framealpha=0.9,
        edgecolor="#cccccc",
    )


def save(fig: Figure, recipe: Recipe, folder: Path) -> list[Path]:
    """`<name>.png` and `<name>.pdf` in folder; the PDF has no creation date, so it repeats."""
    paths = [folder / f"{recipe.name}.png", folder / f"{recipe.name}.pdf"]
    # Embedding a font in the PDF makes fontTools warn about the font's header timestamps (noise).
    fonttools = logging.getLogger("fontTools")
    level = fonttools.level
    fonttools.setLevel(logging.ERROR)
    try:
        with matplotlib.rc_context(style(recipe)):
            fig.savefig(paths[0])
            fig.savefig(paths[1], metadata={"CreationDate": None})
    finally:
        fonttools.setLevel(level)
    return paths
