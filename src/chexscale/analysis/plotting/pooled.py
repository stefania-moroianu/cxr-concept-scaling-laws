"""Figures of pooled Richards fits, one curve per format and concept (Figures A and C).

With one format, checkpoints are coloured by rung under a colour bar and each panel notes its fit's
R² and RMSE. With several, each format has its own colour, marker and line style, and there are no
notes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from chexscale.analysis.plotting import common
from chexscale.analysis.plotting.common import CMAP, DOTTED, FORMAT_COLOUR, RUNG_SIZE
from chexscale.analysis.plotting.recipes import Recipe
from chexscale.analysis.scaling.models import richards
from chexscale.core.artifacts import PREDICTIONS, RICHARDS_PARAMETERS

TABLES = ("parameters.csv", "predictions.csv")
FORMAT_LABEL = {"impression": "Impression", "keyword": "Keyword"}
FORMAT_LINE = {"impression": "-", "keyword": (0, (5, 2))}
FORMAT_MARKER = {"impression": "o", "keyword": "s"}
CROSSING_DRAWN = ("within_support", "extrapolated_below_support", "extrapolated_above_support")
LEGEND = (
    "Model Checkpoint",
    "Pooled Richards Fit",
    "Fitted Inflection Point",
    "Fitted Reference Crossing",
    "Real AUROC (95% CI)",
    "Chance",
)


@dataclass(frozen=True)
class Series:
    """One format's checkpoints and fit in a panel. Exposures are raw P (the axis is log scale)."""

    format: str
    P: np.ndarray  # one checkpoint per element
    auroc: np.ndarray
    rung: np.ndarray
    fit: common.Curve  # solid, over the fitted support
    extrapolated: tuple[common.Curve, ...]  # dotted, support to axis edges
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
    """One panel per concept in the recipe, with one series per format."""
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
            fit, extrapolated = common.spans(lambda t, p=p: richards.curve(t, **p), a, b, recipe)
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
                    fit=fit,
                    extrapolated=extrapolated,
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


def _legend(formats: tuple[str, ...]) -> tuple[list, list[str]]:
    if len(formats) == 1:
        (fmt,) = formats
        colour = FORMAT_COLOUR[fmt]
        handles = [
            Line2D([], [], ls="none", marker="o", ms=7, mfc="#777777", mec="white"),
            Line2D([], [], color=colour, lw=1.4, ls=FORMAT_LINE[fmt]),
            Line2D([], [], ls="none", marker="o", ms=9, mfc=colour, mec="white"),
            Line2D([], [], ls="none", marker="D", ms=8, mfc=colour, mec="white"),
        ]
        return [*handles, *common.legend_tail()], list(LEGEND)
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
    labels = [FORMAT_LABEL[f] for f in formats] + list(LEGEND[2:])
    return [*handles, *common.legend_tail()], labels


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
        common.note(ax, s.note, recipe, "note" + tag)


def draw(shown: list[Panel], recipe: Recipe) -> Figure:
    """A grid of panels and a legend, with a rung colour bar when the checkpoints are coloured by
    rung."""
    by_rung = len(recipe.formats) == 1
    rungs = sorted({int(r) for p in shown for s in p.series for r in s.rung})
    norm = mcolors.Normalize(rungs[0], rungs[-1] if len(rungs) > 1 else rungs[0] + 1)
    halo = common.halo()
    with matplotlib.rc_context(common.style(recipe)):
        fig, axes = common.grid(recipe, len(shown))
        for i, (ax, p) in enumerate(zip(axes, shown, strict=True)):
            common.panel_axes(ax, recipe, first_column=i % recipe.columns == 0)
            ax.set_gid(p.concept)
            ax.set_title(p.title)
            common.real_and_chance(ax, p.reference)
            for s in p.series:
                _series(ax, s, recipe, norm if by_rung else None, halo)
        fig.suptitle(recipe.title, fontweight="bold")
        fig.supylabel(common.Y_LABEL)
        x_label = fig.supxlabel(common.X_LABEL)
        if by_rung:
            common.colour_bar(fig, axes, norm, rungs, recipe)
        common.legend_below(fig, x_label, *_legend(recipe.formats), ncol=3)
    return fig
