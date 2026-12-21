"""The metrics figure of one concept, drawn from four fits with `--checkpoints train`: (a) its
judge-panel AUROC (the Richards extension), (b) KID, (c) coverage and (d) Vendi ratio of one
encoder and image group.

Each panel shows every checkpoint, coloured by rung, and its fit's curve at each rung's U: solid
over the fitted rungs, dashed over the held-out ones and dotted beyond them, as in the all-fits
figures, with the real reference and a note of R² and RMSE over the fitted and over the held-out
checkpoints. Panel a also shows chance. A vertical line on every panel marks the smallest exposure
at which a drawn AUROC curve reaches the real AUROC.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from chexscale.analysis.plotting import allfits, common
from chexscale.analysis.plotting.common import BLACK, DOTTED
from chexscale.analysis.plotting.recipes import METRICS_PANELS, AllFitsRecipe, MetricsRecipe
from chexscale.analysis.scaling.models import richards_extension
from chexscale.core.artifacts import EXTENSION_PARAMETERS, HELDOUT, PREDICTIONS

FITS = dict(zip(METRICS_PANELS, ("richards_extension", *allfits.METRICS), strict=True))
CHECKPOINTS = "train"  # of each fit
TABLES = ("parameters.csv", "predictions.csv", "heldout.csv")  # of each fit
UP, DOWN = r"$\mathbf{↑}$", r"$\mathbf{↓}$"  # the direction of improvement
TITLES = {
    "auroc": f"Judge-panel AUROC {UP}",
    "kid": f"KID {DOWN} (\N{MULTIPLICATION SIGN}10$^{{\\mathdefault{{-3}}}}$)",
    "coverage": f"Coverage {UP}",
    "vendi": f"Vendi Diversity Ratio {UP}",
}
LETTERS = dict(zip(METRICS_PANELS, "abcd", strict=True))
CROSSING = {"color": "#FFC20A", "lw": 3.4, "alpha": 0.6, "zorder": 1.3}
MARKER_SIZE, MARKER_ALPHA = 12 * 1.6875**2, 0.7  # larger than the all-fits figures' markers
CURVE_LW, REFERENCE_LW = 1.4, 1.6  # the curves; the real reference and chance lines
LEGEND = (
    "Model Checkpoint",
    "Real-AUROC Crossing",
    "Metric Fits",
    "Metric Predictions",
    "Real Reference (95% Range)",
    "Chance (AUROC)",
)


@dataclass(frozen=True)
class Shown:
    """The four panels and what the whole figure shows."""

    x_label: str
    rungs: tuple[int, ...]  # every rung, fitted or held out: the colour bar
    held_out: tuple[int, ...]
    panels: Mapping[str, allfits.Panel]  # auroc, kid, coverage, vendi
    crossing: float | None  # log10 P of the line on every panel; None if no curve crosses


def panel_recipe(recipe: MetricsRecipe, key: str) -> AllFitsRecipe:
    """One panel's recipe, as the all-fits figure reads it."""
    return AllFitsRecipe(
        name=f"{recipe.name}/{key}",
        model=FITS[key],
        checkpoints=CHECKPOINTS,
        formats=(recipe.format,),
        title=TITLES[key],
        panels={recipe.concept: recipe.concept_name},
        n_train_images=recipe.n_train_images,
        columns=recipe.columns,
        size_in=recipe.size_in,
        xlim_log10=recipe.xlim_log10,
        ylim=recipe.ylim[key],
        font_pt=recipe.font_pt,
        large_font_pt=recipe.large_font_pt,
        dpi=recipe.dpi,
        encoder=recipe.encoder,
        group=recipe.group,
        yticks=recipe.yticks[key],
        note_corner=recipe.note_corner[key],
    )


def first_crossing(curves: Iterable[common.Curve], value: float) -> float | None:
    """The smallest log10 P at which one of the curves meets `value`, interpolated linearly
    between the points of its grid; None if none does."""
    best = math.inf
    for P, y in curves:
        x, y = np.log10(P), y - value
        hit = np.flatnonzero((y[:-1] == 0) | (y[:-1] * y[1:] < 0))
        if hit.size:
            i = hit[0]
            xc = x[i] if y[i] == 0 else x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
            best = min(best, float(xc))
    return best if math.isfinite(best) else None


def _auroc(tables: Sequence[pd.DataFrame], recipe: MetricsRecipe) -> allfits.Panel:
    """Panel a, from the Richards extension's fit."""
    parameters, predictions, heldout = tables
    params = EXTENSION_PARAMETERS.validate(parameters)
    fitted = PREDICTIONS.validate(predictions)
    held = HELDOUT.validate(heldout)
    where = f"{recipe.format}/{recipe.concept}"

    def rows(t: pd.DataFrame) -> pd.DataFrame:
        return t[(t["format"] == recipe.format) & (t["concept"] == recipe.concept)]

    row, train, test = map(rows, (params, fitted, held))
    if row.empty or train.empty or test.empty:
        raise ValueError(f"{where}: not in the fit")
    row = row.iloc[0]
    p = {q: float(row[q]) for q in richards_extension.PARAMS}
    U_ref = float(row["U_ref"])
    ref = row[["reference", "reference_ci_lo", "reference_ci_hi"]].to_numpy(np.float64)

    def f(P: np.ndarray, U: np.ndarray) -> np.ndarray:
        return richards_extension.curve_at(P, U, U_ref, **p)

    r = panel_recipe(recipe, "auroc")
    return allfits.series_panel(
        where, recipe.concept, recipe.concept_name, train, test, ref, f, 1.0, r
    )


def panels(fits: Mapping[str, Sequence[pd.DataFrame]], recipe: MetricsRecipe) -> Shown:
    """The four panels, each from its fit's parameters and its predictions on the fitted and on
    the held-out rungs (`fits`: the tables of each panel's fit). The fits must hold out the same
    rungs and show the same checkpoints."""
    shown = {"auroc": _auroc(fits["auroc"], recipe)}
    for key in METRICS_PANELS[1:]:
        (shown[key],) = allfits.panels(*fits[key], panel_recipe(recipe, key)).panels
    a = shown["auroc"]
    held_out = allfits.held_out_rungs(a)
    checkpoints = sorted(zip(a.rung.tolist(), a.P.tolist(), strict=True))
    for key, p in shown.items():
        if allfits.held_out_rungs(p) != held_out:
            raise ValueError(
                f"{recipe.name}: the {key} fit holds out rungs {list(allfits.held_out_rungs(p))}, "
                f"the AUROC fit {list(held_out)}"
            )
        if sorted(zip(p.rung.tolist(), p.P.tolist(), strict=True)) != checkpoints:
            raise ValueError(f"{recipe.name}: the {key} fit shows other checkpoints than AUROC's")
    crossing = None
    if a.reference is not None:
        drawn = [line for c in a.curves for line in (c.fit, *c.extrapolated)]
        crossing = first_crossing(drawn, a.reference[0])
    return Shown(
        x_label=common.X_LABEL.replace("Finding $i$", recipe.concept_name),
        rungs=tuple(sorted({int(k) for k in a.rung})),
        held_out=held_out,
        panels=shown,
        crossing=crossing,
    )


def draw(shown: Shown, recipe: MetricsRecipe) -> Figure:
    """The four panels in two rows, the rung colour bar and a legend."""
    norm = mcolors.Normalize(shown.rungs[0], shown.rungs[-1])
    with matplotlib.rc_context(common.style(recipe)):
        fig, axes = common.grid(recipe, len(shown.panels))
        for ax, (key, p) in zip(axes, shown.panels.items(), strict=True):
            r = panel_recipe(recipe, key)
            common.panel_axes(ax, r, True, r.yticks, every_decade=True)
            ax.set_gid(key)
            ax.set_title(TITLES[key])
            if key == "auroc":
                common.real_and_chance(ax, p.reference, REFERENCE_LW)
            else:
                common.real(ax, p.reference, REFERENCE_LW)
            allfits.draw_points_and_curves(ax, p, norm, MARKER_SIZE, MARKER_ALPHA, CURVE_LW)
            common.note(ax, p.note, r, "note", r.note_corner)
            ax.text(
                -0.05,
                1.05,
                LETTERS[key],
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=recipe.large_font_pt,
                fontweight="bold",
                gid="letter",
            )
            if shown.crossing is not None:
                ax.axvline(10**shown.crossing, gid="crossing", **CROSSING)
        fig.suptitle(recipe.title, fontweight="bold")
        x_label = fig.supxlabel(shown.x_label)
        common.colour_bar(fig, axes, norm, shown.rungs, recipe, label=["Training Dataset Size"])
        grey = "#777777"
        handles = [
            Line2D([], [], ls="none", marker="o", ms=5 * 1.6875, mfc=grey, mec="white"),
            Line2D([], [], **CROSSING),
            Line2D([], [], color=grey, lw=CURVE_LW, ls="-"),
            Line2D([], [], color=grey, lw=CURVE_LW, ls="--"),
            common.real_handle(lw=REFERENCE_LW),
            Line2D([], [], color=BLACK, ls=DOTTED, lw=REFERENCE_LW),
        ]
        labels = list(LEGEND)
        if shown.crossing is None:
            del handles[1], labels[1]
        common.legend_below(fig, x_label, handles, labels, ncol=3)
    return fig
