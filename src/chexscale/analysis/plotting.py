"""Figures drawn from a saved fit. Nothing here refits.

`panels` turns the fit tables and a render recipe into plot inputs: every point, curve, marker and
string a figure shows. `draw` hands them to matplotlib and tags each data artist with a gid naming
its role, and each panel's axes with its concept ID. Tests compare plot inputs and read the drawn
artists back; they never compare pixels, which change with fonts and library versions.
"""

from __future__ import annotations

import logging
import math
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib import font_manager, patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter

from chexscale.analysis import select
from chexscale.analysis.scaling.models import richards
from chexscale.core.artifacts import PREDICTIONS, RICHARDS_PARAMETERS
from chexscale.core.io import read_yaml

FORMAT_COLOUR = {"impression": "#AA4499", "keyword": "#E36C2A"}
FORMAT_LABEL = {"impression": "Impression", "keyword": "Keyword"}
FORMAT_LINE = {"impression": "-", "keyword": (0, (5, 2))}
FORMAT_MARKER = {"impression": "o", "keyword": "s"}
REAL, INK, BLACK = "#c1272d", "#333333", "#1a1a1a"
DOTTED = (0, (1, 1.4))
CMAP = mcolors.LinearSegmentedColormap.from_list(
    "viridis_truncated", matplotlib.colormaps["viridis"](np.linspace(0.06, 0.90, 256))
)
# Rung k trains on 1/2^k of the full set; the colour bar names each rung by that share.
RUNG_SIZE = {0: "100%", 1: "50%", 2: "25%", 3: "12.5%", 4: "6.25%", 5: "3.13%", 6: "1.56%"}
RUNG_SIZE |= {7: "0.78%", 8: "0.39%", 9: "0.20%", 10: "0.10%"}
CROSSING_DRAWN = ("within_support", "extrapolated_below_support", "extrapolated_above_support")
CURVE_POINTS, EDGE_POINTS = 400, 80
SERIF = ["Nimbus Roman", "Times New Roman", "DejaVu Serif"]  # the paper used Nimbus Roman
X_LABEL = (
    "Number of Real Examples Seen During Training\n"
    "Labeled Positive for Finding $i$ ($P_i$, log scale)"
)
Y_LABEL = "Diagnostic Judge-panel AUROC\non Synthetic CXRs"
LEGEND = (
    "Model Checkpoint",
    "Pooled Richards Fit",
    "Fitted Inflection Point",
    "Fitted Reference Crossing",
    "Real AUROC (95% CI)",
    "Chance",
)


@dataclass(frozen=True)
class Recipe:
    """How one figure is drawn: from which fit, which panels in which order, at what size.

    With one format, checkpoints are coloured by rung under a colour bar and each panel notes its
    fit's R² and RMSE. With several, each format has its own colour, marker and line style, and
    there are no notes.
    """

    name: str
    model: str  # the `model` named in the fit's manifest.json
    checkpoints: str  # the fit's checkpoint selection, also in its manifest.json
    formats: tuple[str, ...]
    title: str
    panels: Mapping[str, str]  # concept ID -> panel name, in display order
    n_train_images: int  # rung 0, the full real training set: prevalence and colour bar label
    columns: int
    size_in: tuple[float, float]
    xlim_log10: tuple[float, float]
    ylim: tuple[float, float]
    font_pt: float
    large_font_pt: float  # titles, axis labels and the legend
    dpi: int


def _text(v: object) -> bool:
    return isinstance(v, str) and bool(v)


def _count(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _size(v: object) -> bool:
    return _number(v) and v > 0


def _sizes(v: object) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(map(_size, v))


def _range(v: object) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(map(_number, v)) and v[0] < v[1]


# What each recipe value must be, checked before anything is drawn.
_VALUES = {
    "model": (_text, "a non-empty string"),
    "title": (_text, "a non-empty string"),
    "n_train_images": (_count, "a positive integer"),
    "columns": (_count, "a positive integer"),
    "dpi": (_count, "a positive integer"),
    "font_pt": (_size, "a positive number"),
    "large_font_pt": (_size, "a positive number"),
    "size_in": (_sizes, "two positive numbers"),
    "xlim_log10": (_range, "two increasing numbers"),
    "ylim": (_range, "two increasing numbers"),
}


def load_recipes(path: str | Path) -> dict[str, Recipe]:
    """The recipes in a YAML file, by figure name. Missing or unknown keys, and values of the
    wrong kind, are refused."""
    raw = read_yaml(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a mapping of figure name to recipe")
    keys = {f.name for f in fields(Recipe)} - {"name"}
    recipes = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: {name}: expected a mapping")
        missing, unknown = sorted(keys - set(entry)), sorted(set(entry) - keys)
        if missing or unknown:
            raise ValueError(f"{path}: {name}: missing keys {missing}, unknown keys {unknown}")
        panels = entry["panels"]
        if not (isinstance(panels, dict) and panels) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in panels.items()
        ):
            raise ValueError(f"{path}: {name}: panels must map concept IDs to panel names")
        formats = entry["formats"]
        if not (
            isinstance(formats, list)
            and formats
            and all(isinstance(f, str) and f in FORMAT_COLOUR for f in formats)
            and len(set(formats)) == len(formats)
        ):
            raise ValueError(
                f"{path}: {name}: formats must be distinct, from {sorted(FORMAT_COLOUR)}"
            )
        if entry["checkpoints"] not in select.CHECKPOINTS:
            raise ValueError(
                f"{path}: {name}: checkpoints must be one of {list(select.CHECKPOINTS)}"
            )
        wrong = [f"{k} must be {kind}" for k, (ok, kind) in _VALUES.items() if not ok(entry[k])]
        if wrong:
            raise ValueError(f"{path}: {name}: " + "; ".join(wrong))
        pairs = {k: tuple(entry[k]) for k in ("formats", "size_in", "xlim_log10", "ylim")}
        recipes[name] = Recipe(name=str(name), **(entry | pairs))
    return recipes


@dataclass(frozen=True)
class Series:
    """One format's checkpoints and fit in a panel. Exposures are raw P (the axis is log scale)."""

    format: str
    P: np.ndarray  # one checkpoint per element
    auroc: np.ndarray
    rung: np.ndarray
    fit: tuple[np.ndarray, np.ndarray]  # solid, over the fitted support
    extrapolated: tuple[tuple[np.ndarray, np.ndarray], ...]  # dotted, support to axis edges
    inflection: tuple[float, float] | None  # None when it lies outside the axes
    crossing: tuple[float, float] | None  # where the curve reaches the reference, if drawn
    note: str


@dataclass(frozen=True)
class Panel:
    """Everything one panel shows."""

    concept: str
    title: str
    reference: tuple[float, float, float] | None  # value, ci_lo, ci_hi
    series: tuple[Series, ...]  # in the recipe's format order


def panels(parameters: pd.DataFrame, predictions: pd.DataFrame, recipe: Recipe) -> list[Panel]:
    """The plot inputs of a grid of Richards fits: one panel per concept in the recipe, with one
    series per format."""
    params = RICHARDS_PARAMETERS.validate(parameters)
    pred = PREDICTIONS.validate(predictions)
    lo, hi = recipe.xlim_log10
    y_lo, y_hi = recipe.ylim
    out = []
    for concept, name in recipe.panels.items():
        series, reference, full_set_counts = [], None, set()
        for fmt in recipe.formats:
            where = f"{fmt}/{concept}"
            row = params[(params["format"] == fmt) & (params["concept"] == concept)]
            d = pred[(pred["format"] == fmt) & (pred["concept"] == concept)]
            if row.empty or d.empty:
                raise ValueError(f"{where}: not in the fit")
            row = row.iloc[0]
            P = d["P"].to_numpy(dtype=np.float64)
            y = d["value"].to_numpy(dtype=np.float64)
            with np.errstate(divide="ignore"):
                x = np.log10(P)
            inside = (x >= lo) & (x <= hi) & (y >= y_lo) & (y <= y_hi)
            if not inside.all():
                raise ValueError(f"{where}: {int((~inside).sum())} checkpoint(s) outside the axes")
            unknown = sorted(set(d["rung"]) - set(RUNG_SIZE))
            if unknown:
                raise ValueError(f"{where}: rung(s) {unknown} have no training-set share")
            full_set_counts.update(d.loc[d["rung"] == 0, "U"])
            ref = row[["reference", "reference_ci_lo", "reference_ci_hi"]].to_numpy(np.float64)
            if reference is None:
                reference = ref
            elif not np.array_equal(ref, reference, equal_nan=True):
                raise ValueError(f"{concept}: the formats have different references")
            p = {q: float(row[q]) for q in richards.PARAMS}
            a, b = float(row["x_min"]), float(row["x_max"])
            xs = np.linspace(a, b, CURVE_POINTS)
            edges = [np.linspace(lo, a, EDGE_POINTS), np.linspace(b, hi, EDGE_POINTS)]
            x0, xc = p["x0"], float(row["x_cross"])
            if math.isfinite(ref[0]) and not y_lo <= ref[0] <= y_hi:
                raise ValueError(f"{where}: the reference {ref[0]:g} is outside the axes")
            y0 = float(richards.curve(np.array([x0]), **p)[0])
            series.append(
                Series(
                    format=fmt,
                    P=P,
                    auroc=y,
                    rung=d["rung"].to_numpy(),
                    fit=(10**xs, richards.curve(xs, **p)),
                    extrapolated=tuple(
                        (10**e, richards.curve(e, **p)) for e in edges if e[-1] > e[0]
                    ),
                    inflection=(10**x0, y0) if lo <= x0 <= hi and y_lo <= y0 <= y_hi else None,
                    crossing=(10**xc, float(ref[0]))
                    if row["crossing_status"] in CROSSING_DRAWN and lo <= xc <= hi
                    else None,
                    note=rf"$R^2$ {row['r2']:.2f} · RMSE {row['rmse']:.3f}",
                )
            )
        if len(full_set_counts) != 1:
            raise ValueError(
                f"{concept}: the prevalence needs one rung-0 count U, found {len(full_set_counts)}"
            )
        (u0,) = full_set_counts
        out.append(
            Panel(
                concept=concept,
                title=f"{name} (prev. {100 * u0 / recipe.n_train_images:.1f}%)",
                reference=tuple(map(float, reference)) if math.isfinite(reference[0]) else None,
                series=tuple(series),
            )
        )
    return out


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


def _axes(ax, recipe: Recipe, first_column: bool) -> None:
    lo, hi = recipe.xlim_log10
    ax.set_xscale("log")
    ax.set_xlim(10**lo, 10**hi)
    ax.set_ylim(*recipe.ylim)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=100))  # every decade
    ax.xaxis.set_major_formatter(FuncFormatter(_even_decade))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.grid(True, which="minor", axis="y")
    ax.tick_params(which="minor", length=2.2, color="#999999")
    if not first_column:
        ax.tick_params(axis="y", which="both", labelleft=False)


def _even_decade(value: float, _position: object) -> str:
    """Tick label for every other decade: 10^0, 10^2, ...; the odd decades get grid lines only."""
    e = round(math.log10(value))
    return rf"$\mathdefault{{10^{{{e}}}}}$" if e % 2 == 0 else ""


def _legend(formats: tuple[str, ...]) -> tuple[list, list[str]]:
    real = (Patch(color=REAL, alpha=0.2, lw=0), Line2D([], [], color=REAL, ls=DOTTED, lw=0.9))
    chance = Line2D([], [], color=BLACK, ls=DOTTED, lw=0.9)
    if len(formats) == 1:
        (fmt,) = formats
        colour = FORMAT_COLOUR[fmt]
        handles = [
            Line2D([], [], ls="none", marker="o", ms=7, mfc="#777777", mec="white"),
            Line2D([], [], color=colour, lw=1.4, ls=FORMAT_LINE[fmt]),
            Line2D([], [], ls="none", marker="o", ms=9, mfc=colour, mec="white"),
            Line2D([], [], ls="none", marker="D", ms=8, mfc=colour, mec="white"),
        ]
        return [*handles, real, chance], list(LEGEND)
    point = dict(ls="none", ms=6, mec="none", alpha=0.45)
    handles = [
        (
            Line2D([], [], marker=FORMAT_MARKER[f], mfc=FORMAT_COLOUR[f], **point),
            Line2D([], [], color=FORMAT_COLOUR[f], lw=1.4, ls=FORMAT_LINE[f]),
        )
        for f in formats
    ]
    handles += [
        Line2D([], [], ls="none", marker="o", ms=9, mfc="#777777", mec="white"),
        Line2D([], [], ls="none", marker="D", ms=8, mfc="#777777", mec="white"),
    ]
    return [*handles, real, chance], [FORMAT_LABEL[f] for f in formats] + list(LEGEND[2:])


def _series(ax, s: Series, recipe: Recipe, norm: mcolors.Normalize | None, halo: list) -> None:
    """One format's checkpoints, fit, markers and (coloured by rung only) note."""
    colour, tag = FORMAT_COLOUR[s.format], f"/{s.format}"
    if norm is not None:
        dots = dict(c=s.rung, cmap=CMAP, norm=norm, s=12, lw=0.3, edgecolors="white", alpha=0.8)
        ax.scatter(s.P, s.auroc, zorder=3, gid="checkpoints" + tag, **dots)
    else:
        dots = dict(color=colour, marker=FORMAT_MARKER[s.format], s=8, lw=0, alpha=0.2)
        ax.scatter(s.P, s.auroc, zorder=2.8, gid="checkpoints" + tag, **dots)
    line = dict(color=colour, ls=FORMAT_LINE[s.format])
    ax.plot(*s.fit, lw=1.4, zorder=4, path_effects=halo, gid="fit" + tag, **line)
    for xs, ys in s.extrapolated:
        ax.plot(xs, ys, color=colour, lw=0.85, ls=DOTTED, zorder=3.8, gid="extrapolated" + tag)
    markers = (("inflection", s.inflection, "o", 7.0), ("crossing", s.crossing, "D", 7.5))
    for gid, point, marker, size in markers:
        if point is not None:
            P, y = point
            drop = dict(color=colour, lw=0.6, alpha=0.8, zorder=3.6, gid=f"{gid}_drop{tag}")
            ax.plot([P, P], [recipe.ylim[0], y], **drop)
            mark = dict(marker=marker, ms=size, mfc=colour, mec="white", mew=0.9)
            ax.plot([P], [y], ls="none", zorder=6, gid=gid + tag, **mark)
    if norm is not None:
        ax.text(
            0.03,
            0.04,
            s.note,
            transform=ax.transAxes,
            fontsize=recipe.font_pt,
            color=INK,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#dddddd", "alpha": 0.7},
            zorder=7,
            gid="note" + tag,
        )


def draw(shown: list[Panel], recipe: Recipe) -> Figure:
    """The figure of the plot inputs: a grid of panels and a legend, with a rung colour bar when
    the checkpoints are coloured by rung."""
    by_rung = len(recipe.formats) == 1
    rungs = sorted({int(r) for p in shown for s in p.series for r in s.rung})
    norm = mcolors.Normalize(rungs[0], rungs[-1] if len(rungs) > 1 else rungs[0] + 1)
    halo = [patheffects.Stroke(linewidth=3.0, foreground="white"), patheffects.Normal()]
    with matplotlib.rc_context(style(recipe)):
        fig = Figure(figsize=recipe.size_in, layout="constrained")
        FigureCanvasAgg(fig)
        rows = math.ceil(len(shown) / recipe.columns)
        axes = list(fig.subplots(rows, recipe.columns, squeeze=False).ravel())
        for ax in axes[len(shown) :]:
            ax.set_visible(False)
        axes = axes[: len(shown)]
        for i, (ax, p) in enumerate(zip(axes, shown, strict=True)):
            _axes(ax, recipe, first_column=i % recipe.columns == 0)
            ax.set_gid(p.concept)
            ax.set_title(p.title)
            ax.axhline(richards.FLOOR, color=BLACK, ls=DOTTED, lw=0.9, zorder=2.5, gid="chance")
            if p.reference is not None:
                value, ci_lo, ci_hi = p.reference
                if ci_lo < ci_hi:  # False for a missing interval (NaN)
                    ax.axhspan(ci_lo, ci_hi, color=REAL, alpha=0.1, lw=0, zorder=1.2, gid="ci")
                ax.axhline(value, color=REAL, ls=DOTTED, lw=0.9, zorder=2.6, gid="reference")
            for s in p.series:
                _series(ax, s, recipe, norm if by_rung else None, halo)
        fig.suptitle(recipe.title, fontweight="bold")
        fig.supylabel(Y_LABEL)
        x_label = fig.supxlabel(X_LABEL)
        if by_rung:
            # The bar spans the top of the grid; its label hangs in the space below it.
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
            bar.ax.invert_yaxis()  # rung 0 is the largest set: largest at the top
            label = ["Training Dataset Size", f"(% of all {recipe.n_train_images:,} real images)"]
            label = "\n".join(textwrap.fill(part, 9) for part in label)
            # Starts at the bar's left edge, so it extends over the tick labels' margin, not a
            # panel.
            bar.ax.set_xlabel(
                label, fontsize=recipe.large_font_pt, ha="left", multialignment="center"
            )
            bar.ax.xaxis.set_label_coords(0.0, -0.02)
            bar.outline.set_linewidth(0.8)
        # The legend goes under the shared x label, which the layout's bottom margin would make
        # it overlap: lay the grid out, freeze it, then hang the legend below the label.
        fig.canvas.draw()
        fig.set_layout_engine("none")
        y0 = x_label.get_window_extent().transformed(fig.transFigure.inverted()).y0
        fig.legend(
            *_legend(recipe.formats),
            loc="upper center",
            bbox_to_anchor=(0.5, y0 - 0.008),
            ncol=3,
            frameon=True,
            framealpha=0.9,
            edgecolor="#cccccc",
        )
    return fig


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
