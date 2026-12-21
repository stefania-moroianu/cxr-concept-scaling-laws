"""The extension's held-out figure, drawn from a fit with `--checkpoints train`.

Each panel shows the checkpoints of the held-out rungs, coloured by rung, and for each held-out
rung the extension curve at that rung's U, dashed over its checkpoints and dotted beyond them. The
note gives R² and RMSE over all the panel's held-out checkpoints. The title and the colour bar
highlight the held-out rungs.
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
from chexscale.analysis.plotting.common import CMAP, DOTTED, RUNG_SIZE
from chexscale.analysis.plotting.recipes import Recipe
from chexscale.analysis.scaling.models import richards_extension as model
from chexscale.core.artifacts import EXTENSION_PARAMETERS, HELDOUT, PREDICTIONS

TABLES = ("parameters.csv", "predictions.csv", "heldout.csv")
SIZES = "{sizes}"  # in the recipe's title: the held-out rungs' training-set shares
LEGEND = ("Model Checkpoint", "Richards Prediction", "Real AUROC (95% CI)", "Chance")
CURVE_ATOL = 1e-9  # the curves against the stored held-out predictions
TITLE_PAD_PT = 1.5  # around a highlighted title share


@dataclass(frozen=True)
class Curve:
    """The extension curve at one held-out rung's U."""

    rung: int
    fit: common.Curve  # dashed, over the rung's checkpoints
    extrapolated: tuple[common.Curve, ...]  # dotted, from there to the axis edges


@dataclass(frozen=True)
class Panel:
    """Everything one panel shows."""

    concept: str
    title: str
    reference: tuple[float, float, float] | None  # value, ci_lo, ci_hi
    P: np.ndarray  # one held-out checkpoint per element
    auroc: np.ndarray
    rung: np.ndarray
    curves: tuple[Curve, ...]  # in rung order
    r2: float  # over the held-out checkpoints
    rmse: float
    note: str


@dataclass(frozen=True)
class Shown:
    """The panels and what the whole figure shows."""

    title: str
    rungs: tuple[int, ...]  # every rung, fitted or held out: the colour bar
    held_out: tuple[int, ...]  # highlighted in the title and on the colour bar
    panels: tuple[Panel, ...]


def _sizes(rungs: tuple[int, ...]) -> list[str]:
    return [RUNG_SIZE[k] for k in rungs]


def panels(
    parameters: pd.DataFrame, predictions: pd.DataFrame, heldout: pd.DataFrame, recipe: Recipe
) -> Shown:
    """One panel per concept in the recipe, from the fit's parameters, its predictions on the
    fitted rungs (for the prevalence and the colour bar) and its held-out predictions."""
    if len(recipe.formats) != 1:
        raise ValueError(f"{recipe.name}: the extension figure shows one format")
    if recipe.title.count(SIZES) != 1 or "\n" in recipe.title:
        raise ValueError(f"{recipe.name}: the title must be one line with {SIZES} once")
    params = EXTENSION_PARAMETERS.validate(parameters)
    fitted = PREDICTIONS.validate(predictions)
    held = HELDOUT.validate(heldout)
    (fmt,) = recipe.formats
    lo, hi = recipe.xlim_log10
    y_lo, y_hi = recipe.ylim
    out, rungs, held_out = [], set(), None
    for concept, name in recipe.panels.items():
        where = f"{fmt}/{concept}"
        row = params[(params["format"] == fmt) & (params["concept"] == concept)]
        train = fitted[(fitted["format"] == fmt) & (fitted["concept"] == concept)]
        d = held[(held["format"] == fmt) & (held["concept"] == concept)]
        if row.empty or train.empty or d.empty:
            raise ValueError(f"{where}: not in the fit")
        row = row.iloc[0]
        P, y, mu = (d[c].to_numpy(dtype=np.float64) for c in ("P", "value", "fitted"))
        with np.errstate(divide="ignore"):
            x = np.log10(P)
        inside = (x >= lo) & (x <= hi) & (y >= y_lo) & (y <= y_hi)
        if not inside.all():
            raise ValueError(f"{where}: {int((~inside).sum())} checkpoint(s) outside the axes")
        unknown = sorted((set(d["rung"]) | set(train["rung"])) - set(RUNG_SIZE))
        if unknown:
            raise ValueError(f"{where}: rung(s) {unknown} have no training-set share")
        rungs |= set(d["rung"]) | set(train["rung"])
        these = tuple(sorted(int(k) for k in set(d["rung"])))
        if held_out is None:
            held_out = these
        elif these != held_out:
            raise ValueError(f"{where}: held-out rungs {list(these)}, not {list(held_out)}")
        full_set_counts = set(train.loc[train["rung"] == 0, "U"])
        if len(full_set_counts) != 1:
            raise ValueError(
                f"{where}: the prevalence needs one rung-0 count U, found {len(full_set_counts)}"
            )
        ref = row[["reference", "reference_ci_lo", "reference_ci_hi"]].to_numpy(np.float64)
        if math.isfinite(ref[0]) and not y_lo <= ref[0] <= y_hi:
            raise ValueError(f"{where}: the reference {ref[0]:g} is outside the axes")

        p = {q: float(row[q]) for q in model.PARAMS}
        U_ref = float(row["U_ref"])
        gap = float(np.max(np.abs(model.curve_at(P, d["U"], U_ref, **p) - mu)))
        if not gap <= CURVE_ATOL:
            raise ValueError(f"{where}: the curve is {gap:.3g} from the held-out predictions")
        curves = []
        for k, g in d.groupby("rung", sort=True):
            if g["U"].nunique() != 1:
                raise ValueError(f"{where}: rung {k} has more than one U")
            z = np.log10(np.float64(g["U"].iloc[0]) / U_ref)
            xg = np.log10(g["P"].to_numpy(dtype=np.float64))
            fit, extrapolated = common.spans(
                lambda t, z=z, p=p: model.curve(t, z, **p), float(xg.min()), float(xg.max()), recipe
            )
            curves.append(Curve(rung=int(k), fit=fit, extrapolated=extrapolated))
        res = y - mu
        rmse = math.sqrt(np.mean(res**2))
        r2 = 1.0 - np.sum(res**2) / np.sum((y - y.mean()) ** 2)
        (u0,) = full_set_counts
        out.append(
            Panel(
                concept=concept,
                title=f"{name} (prev. {100 * u0 / recipe.n_train_images:.1f}%)",
                reference=tuple(map(float, ref)) if math.isfinite(ref[0]) else None,
                P=P,
                auroc=y,
                rung=d["rung"].to_numpy(),
                curves=tuple(curves),
                r2=float(r2),
                rmse=rmse,
                note=rf"Held-out $R^2$ {r2:.2f} · RMSE {rmse:.3f}",
            )
        )
    sizes = _sizes(held_out)
    joined = sizes[0] if len(sizes) == 1 else ", ".join(sizes[:-1]) + " and " + sizes[-1]
    return Shown(
        title=recipe.title.replace(SIZES, joined),
        rungs=tuple(sorted(int(k) for k in rungs)),
        held_out=held_out,
        panels=tuple(out),
    )


def _highlight_title(fig: Figure, title, start: int, shown: Shown, norm) -> None:
    """A box in its rung's colour behind each held-out share in the title, after position start."""
    renderer = fig.canvas.get_renderer()
    text, full = title.get_text(), title.get_window_extent(renderer)
    probe = fig.text(0, 0, "", fontproperties=title.get_fontproperties())

    def width(s: str) -> float:
        probe.set_text(s)
        return probe.get_window_extent(renderer).width

    left = full.x0 + (full.width - width(text)) / 2  # the text is centred in its box
    pad = TITLE_PAD_PT / 72 * fig.dpi
    for k, size in zip(shown.held_out, _sizes(shown.held_out), strict=True):
        start = text.index(size, start) + len(size)
        x1 = left + width(text[:start])
        corners = [(x1 - width(size) - pad, full.y0), (x1 + pad, full.y1)]
        common.box(fig, corners, CMAP(norm(k)), title.get_zorder() - 0.5, f"title_highlight/{k}")
    probe.remove()


def draw(shown: Shown, recipe: Recipe) -> Figure:
    """A grid of panels, the rung colour bar and a legend."""
    norm = mcolors.Normalize(shown.rungs[0], shown.rungs[-1])
    halo = common.halo()
    with matplotlib.rc_context(common.style(recipe)):
        fig, axes = common.grid(recipe, len(shown.panels))
        for i, (ax, p) in enumerate(zip(axes, shown.panels, strict=True)):
            common.panel_axes(ax, recipe, first_column=i % recipe.columns == 0)
            ax.set_gid(p.concept)
            ax.set_title(p.title)
            common.real_and_chance(ax, p.reference)
            dots = dict(c=p.rung, cmap=CMAP, norm=norm, s=18, lw=0.3, edgecolors="white", alpha=0.8)
            ax.scatter(p.P, p.auroc, zorder=3, gid="checkpoints", **dots)
            for c in p.curves:  # under the checkpoints
                colour, tag = CMAP(norm(c.rung)), f"/{c.rung}"
                line = dict(color=colour, lw=1.4, ls="--", path_effects=halo)
                ax.plot(*c.fit, zorder=2.9, gid="prediction" + tag, **line)
                for xs, ys in c.extrapolated:
                    dotted = dict(color=colour, lw=0.85, ls=DOTTED, zorder=2.8)
                    ax.plot(xs, ys, gid="extrapolated" + tag, **dotted)
            common.note(ax, p.note, recipe, "note")
        title = fig.suptitle(shown.title, fontweight="bold")
        fig.supylabel(common.Y_LABEL)
        x_label = fig.supxlabel(common.X_LABEL)
        bar = common.colour_bar(fig, axes, norm, shown.rungs, recipe)
        labels = common.bold_rungs(bar, shown.held_out)
        handles = [
            Line2D([], [], ls="none", marker="o", ms=7, mfc="#777777", mec="white"),
            Line2D([], [], color="#777777", lw=1.4, ls="--"),
            *common.legend_tail(),
        ]
        common.legend_below(fig, x_label, handles, LEGEND, ncol=4)
        _highlight_title(fig, title, recipe.title.index(SIZES), shown, norm)
        common.highlight_bar(fig, bar, labels, shown.held_out, norm)
    return fig
