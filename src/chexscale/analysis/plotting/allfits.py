"""All-fits figures of the KID, coverage and Vendi fits, drawn from a fit of the training rungs.

Each panel shows every checkpoint of one encoder, format, concept and image group, coloured by
rung, and the curve that changes with U at each rung's U: solid over a fitted rung's checkpoints,
dashed over a held-out rung's, and dotted beyond them. The real reference is a band (its 95%
range) and a dotted line for KID and coverage, and the line at 1 for the Vendi ratio. The note
gives R² and RMSE over the fitted and over the held-out checkpoints. The colour bar highlights
the held-out rungs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from chexscale.analysis.plotting import common
from chexscale.analysis.plotting.common import CMAP, DOTTED, RUNG_SIZE
from chexscale.analysis.plotting.recipes import AllFitsRecipe, Recipe
from chexscale.analysis.scaling import distributional
from chexscale.core.artifacts import (
    COVERAGE_PARAMETERS,
    DISTRIBUTIONAL_HELDOUT,
    DISTRIBUTIONAL_PREDICTIONS,
    POWER_LAW_PARAMETERS,
    VENDI_PARAMETERS,
    Contract,
)

TABLES = ("parameters.csv", "predictions.csv", "heldout.csv")
CURVE_ATOL = 1e-9  # in display units: the curves against the stored predictions


@dataclass(frozen=True)
class Metric:
    """How the figure reads and shows the fits of one model."""

    metric: str  # as `distributional` names it
    model: str  # the parameters' model drawn: the curve that changes with U
    parameters: Contract
    scale: float  # display units per unit of the metric
    y_label: str  # {encoder} is the encoder's name
    curve: str  # the curve's name in the legend
    reference: str  # the real reference's label in the legend
    band: bool  # the reference has a 95% range


METRICS = {
    "kid_power_law": Metric(
        "kid",
        "extension",
        POWER_LAW_PARAMETERS,
        1e3,
        "{encoder} KID, Real vs.\nSynthetic CXRs (\N{MULTIPLICATION SIGN}10$^{-3}$)",
        "Power-Law",
        "Real-vs-Real KID (95% Range)",
        band=True,
    ),
    "coverage_richards": Metric(
        "coverage",
        "extension",
        COVERAGE_PARAMETERS,
        1.0,
        "{encoder} Coverage of Real CXRs\nby Synthetic CXRs (Fraction)",
        "Richards",
        "Real-vs-Real Coverage (95% Range)",
        band=True,
    ),
    "vendi_sigmoid": Metric(
        "vendi_ratio",
        "sigmoid",
        VENDI_PARAMETERS,
        1.0,
        "{encoder} Vendi Diversity Ratio\n(Synthetic / Real)",
        "Sigmoid",
        "Real Reference (Ratio = 1)",
        band=False,
    ),
}


@dataclass(frozen=True)
class Curve:
    """The curve at one rung's U."""

    rung: int
    held_out: bool  # dashed over the rung's checkpoints, else solid
    fit: common.Curve  # over the rung's checkpoints
    extrapolated: tuple[common.Curve, ...]  # dotted, from there to the axis edges


@dataclass(frozen=True)
class Panel:
    """Everything one panel shows, in display units."""

    concept: str
    title: str
    reference: tuple[float, float, float] | None  # value, ci_lo, ci_hi
    P: np.ndarray  # one checkpoint per element, in rung order
    value: np.ndarray
    rung: np.ndarray
    curves: tuple[Curve, ...]  # in rung order
    scores: dict[str, tuple[float, float]]  # "fitted", "held_out": R², RMSE
    note: str


@dataclass(frozen=True)
class Shown:
    """The panels and what the whole figure shows."""

    y_label: str
    legend: tuple[str, ...]
    band: bool  # the reference's legend entry shows its range
    rungs: tuple[int, ...]  # every rung, fitted or held out: the colour bar
    held_out: tuple[int, ...]  # dashed, and highlighted on the colour bar
    panels: tuple[Panel, ...]


def scores(value: np.ndarray, fitted: np.ndarray) -> tuple[float, float]:
    """R² and RMSE of the fitted values."""
    res = value - fitted
    r2 = 1.0 - np.sum(res**2) / np.sum((value - value.mean()) ** 2)
    return float(r2), math.sqrt(np.mean(res**2))


def held_out_rungs(panel: Panel) -> tuple[int, ...]:
    return tuple(c.rung for c in panel.curves if c.held_out)


def series_panel(
    where: str,
    concept: str,
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    reference: np.ndarray,
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    scale: float,
    recipe: Recipe,
) -> Panel:
    """One series' panel: its fitted (`train`) and held-out (`test`) checkpoints and the curve
    f(P, U) at each rung's U, in display units (`scale` per unit of f, of the values and of the
    reference: value, ci_lo, ci_hi). Refused: checkpoints or a reference off the recipe's axes, a
    rung without a training-set share, other than one rung-0 U, a curve off the stored
    predictions, and a rung with more than one U."""
    d = pd.concat([train.assign(held_out=False), test.assign(held_out=True)])
    d = d.sort_values("rung", kind="mergesort")
    P = d["P"].to_numpy(dtype=np.float64)
    y = d["value"].to_numpy(dtype=np.float64) * scale
    mu = d["fitted"].to_numpy(dtype=np.float64) * scale
    lo, hi = recipe.xlim_log10
    y_lo, y_hi = recipe.ylim
    with np.errstate(divide="ignore"):
        x = np.log10(P)
    inside = (x >= lo) & (x <= hi) & (y >= y_lo) & (y <= y_hi)
    if not inside.all():
        raise ValueError(f"{where}: {int((~inside).sum())} checkpoint(s) outside the axes")
    unknown = sorted(set(d["rung"]) - set(RUNG_SIZE))
    if unknown:
        raise ValueError(f"{where}: rung(s) {unknown} have no training-set share")
    full_set_counts = set(train.loc[train["rung"] == 0, "U"])
    if len(full_set_counts) != 1:
        raise ValueError(
            f"{where}: the prevalence needs one rung-0 count U, found {len(full_set_counts)}"
        )
    ref = reference * scale
    if math.isfinite(ref[0]) and not y_lo <= ref[0] <= y_hi:
        raise ValueError(f"{where}: the reference {ref[0]:g} is outside the axes")

    gap = float(np.max(np.abs(f(P, d["U"]) * scale - mu)))
    if not gap <= CURVE_ATOL:
        raise ValueError(f"{where}: the curve is {gap:.3g} from the stored predictions")
    curves = []
    for k, g in d.groupby("rung", sort=True):
        if g["U"].nunique() != 1:
            raise ValueError(f"{where}: rung {k} has more than one U")
        U = float(g["U"].iloc[0])
        xg = np.log10(g["P"].to_numpy(dtype=np.float64))
        fit, extrapolated = common.spans(
            lambda t, U=U: f(10**t, np.full_like(t, U)) * scale,
            float(xg.min()),
            float(xg.max()),
            recipe,
        )
        curves.append(Curve(int(k), bool(g["held_out"].iloc[0]), fit, extrapolated))
    test_rows = d["held_out"].to_numpy()
    both = {
        "fitted": scores(y[~test_rows], mu[~test_rows]),
        "held_out": scores(y[test_rows], mu[test_rows]),
    }
    (u0,) = full_set_counts
    return Panel(
        concept=concept,
        title=f"{name} (prev. {100 * u0 / recipe.n_train_images:.1f}%)",
        reference=tuple(map(float, ref)) if math.isfinite(ref[0]) else None,
        P=P,
        value=y,
        rung=d["rung"].to_numpy(),
        curves=tuple(curves),
        scores=both,
        note="\n".join(
            rf"{label} $R^2$ {r2:.2f} · RMSE {rmse:.3f}"
            for label, (r2, rmse) in zip(("Fitted", "Held-out"), both.values(), strict=True)
        ),
    )


def panels(
    parameters: pd.DataFrame,
    predictions: pd.DataFrame,
    heldout: pd.DataFrame,
    recipe: AllFitsRecipe,
) -> Shown:
    """One panel per concept in the recipe, from the fit's parameters and its predictions on the
    fitted and on the held-out rungs."""
    if recipe.model not in METRICS:
        raise ValueError(f"{recipe.name}: no all-fits figure is drawn from {recipe.model} fits")
    if len(recipe.formats) != 1:
        raise ValueError(f"{recipe.name}: the all-fits figure shows one format")
    m = METRICS[recipe.model]
    (fmt,) = recipe.formats
    series = {"encoder": recipe.encoder, "format": fmt, "group": recipe.group}
    params = m.parameters.validate(parameters)
    fitted = DISTRIBUTIONAL_PREDICTIONS.validate(predictions)
    held = DISTRIBUTIONAL_HELDOUT.validate(heldout)
    out, rungs, held_out = [], set(), None

    def rows(table: pd.DataFrame, concept: str) -> pd.DataFrame:
        keep = (table["concept"] == concept) & (table["model"] == m.model)
        for column, value in series.items():
            keep &= table[column] == value
        return table[keep]

    for concept, name in recipe.panels.items():
        where = f"{recipe.encoder}/{fmt}/{concept}/{recipe.group}"
        row, train, test = (rows(t, concept) for t in (params, fitted, held))
        if row.empty or train.empty or test.empty:
            raise ValueError(f"{where}: not in the fit")
        row = row.iloc[0]
        ref = row[["reference", "reference_ci_lo", "reference_ci_hi"]].to_numpy(np.float64)
        f = distributional.curve(m.metric, row, m.model)
        panel = series_panel(where, concept, name, train, test, ref, f, m.scale, recipe)
        these = held_out_rungs(panel)
        if held_out is None:
            held_out = these
        elif these != held_out:
            raise ValueError(f"{where}: held-out rungs {list(these)}, not {list(held_out)}")
        rungs |= set(panel.rung)
        out.append(panel)
    legend = (
        "Model Checkpoint",
        f"{m.curve} Fit (Fitted Rungs)",
        f"{m.curve} Prediction (Held-Out Rungs)",
        m.reference,
    )
    return Shown(
        y_label=m.y_label.replace("{encoder}", common.ENCODER[recipe.encoder]),
        legend=legend,
        band=m.band,
        rungs=tuple(sorted(int(k) for k in rungs)),
        held_out=held_out,
        panels=tuple(out),
    )


def draw_points_and_curves(
    ax, p: Panel, norm: mcolors.Normalize, size: float = 12, alpha: float = 0.8, lw: float = 1.0
) -> None:
    """A panel's checkpoints and its curves over them: solid or dashed lines `lw` wide, dotted
    extrapolations 0.6 as wide."""
    dots = dict(c=p.rung, cmap=CMAP, norm=norm, s=size, lw=0.3, edgecolors="white", alpha=alpha)
    ax.scatter(p.P, p.value, zorder=3, gid="checkpoints", **dots)
    for c in p.curves:  # over the checkpoints
        colour, tag = CMAP(norm(c.rung)), f"/{c.rung}"
        kind, ls = ("prediction", "--") if c.held_out else ("fit", "-")
        ax.plot(*c.fit, color=colour, lw=lw, ls=ls, zorder=3.2, gid=kind + tag)
        for xs, ys in c.extrapolated:
            dotted = dict(color=colour, lw=0.6 * lw, ls=DOTTED, zorder=3.1)
            ax.plot(xs, ys, gid="extrapolated" + tag, **dotted)


def draw(shown: Shown, recipe: AllFitsRecipe) -> Figure:
    """A grid of panels, the rung colour bar and a legend."""
    norm = mcolors.Normalize(shown.rungs[0], shown.rungs[-1])
    with matplotlib.rc_context(common.style(recipe)):
        fig, axes = common.grid(recipe, len(shown.panels))
        for i, (ax, p) in enumerate(zip(axes, shown.panels, strict=True)):
            common.panel_axes(ax, recipe, i % recipe.columns == 0, recipe.yticks)
            ax.set_gid(p.concept)
            ax.set_title(p.title)
            common.real(ax, p.reference)
            draw_points_and_curves(ax, p, norm)
            common.note(ax, p.note, recipe, "note", recipe.note_corner)
        fig.suptitle(recipe.title, fontweight="bold")
        fig.supylabel(shown.y_label)
        x_label = fig.supxlabel(common.X_LABEL)
        bar = common.colour_bar(fig, axes, norm, shown.rungs, recipe)
        labels = common.bold_rungs(bar, shown.held_out)
        handles = [
            Line2D([], [], ls="none", marker="o", ms=6, mfc="#777777", mec="white"),
            Line2D([], [], color="#777777", lw=1.0, ls="-"),
            Line2D([], [], color="#777777", lw=1.0, ls="--"),
            common.real_handle(shown.band),
        ]
        common.legend_below(fig, x_label, handles, shown.legend, ncol=4)
        common.highlight_bar(fig, bar, labels, shown.held_out, norm)
    return fig
