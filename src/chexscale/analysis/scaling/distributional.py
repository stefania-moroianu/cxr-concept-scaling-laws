"""Fits of a distributional metric (KID, coverage, the Vendi ratio) from contract tables.

Per encoder, format, concept and image group, the metric's model fits a curve that changes with U
and a comparator, with one Huber threshold: `power_law` (extension and benchmark) for KID,
`coverage` (extension and comparator) for coverage, `vendi` (sigmoid and linear comparator) for
the Vendi ratio. Scores on held-out rungs are taken per encoder, group and model, as `heldout`
takes them for one curve per format and concept.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from chexscale.analysis import heldout, select
from chexscale.analysis.scaling.engine import Scale
from chexscale.analysis.scaling.extension import centrings
from chexscale.analysis.scaling.models import coverage, power_law, vendi
from chexscale.analysis.scaling.pooled import COLUMNS, NO_REFERENCE, ORDER, joined, references
from chexscale.core.artifacts import (
    COVERAGE_PARAMETERS,
    DISTRIBUTIONAL_CELLS,
    DISTRIBUTIONAL_HELDOUT,
    DISTRIBUTIONAL_MACRO_RMSE,
    DISTRIBUTIONAL_PREDICTIONS,
    POWER_LAW_PARAMETERS,
    THRESHOLDS,
    VENDI_PARAMETERS,
)

SERIES = ["encoder", "format", "concept", "group"]
SLICE = ["encoder", "group", "model"]
CURVES = {"kid": power_law, "coverage": coverage, "vendi_ratio": vendi}
METRICS = tuple(CURVES)
PARAMETERS = {
    "kid": POWER_LAW_PARAMETERS,
    "coverage": COVERAGE_PARAMETERS,
    "vendi_ratio": VENDI_PARAMETERS,
}
RATIO_REFERENCE = {"value": 1.0, "ci_lo": math.nan, "ci_hi": math.nan}  # real images' own ratio


def _joined(
    checkpoints: pd.DataFrame,
    exposure: pd.DataFrame,
    metric: str,
    encoders: Sequence[str],
    groups: Sequence[str],
) -> pd.DataFrame:
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {list(METRICS)}")
    parts = [
        joined(checkpoints, exposure, metric, e, g, auroc=False) for e in encoders for g in groups
    ]
    return pd.concat(parts, ignore_index=True)


def _z_ranges(data: pd.DataFrame, U_ref: dict[str, float]) -> dict[str, tuple[float, float]]:
    """Per concept, z at the lowest and highest U of its fitted rungs, as the coverage and Vendi
    fits take them: they can differ from the centring's z_lo and z_hi in the last bit."""
    U = data.groupby("concept")["U"]
    lo, hi = U.min(), U.max()
    return {
        c: (float(coverage.z_of(lo[c], u)), float(coverage.z_of(hi[c], u)))
        for c, u in U_ref.items()
    }


def _threshold(scale: Scale | None) -> dict:
    if scale is None:  # nothing was fitted
        return {"s": math.nan, "rule": "none", "delta": math.nan}
    return {"s": scale.s, "rule": scale.rule, "delta": scale.delta}


def fit(
    checkpoints: pd.DataFrame,
    exposure: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    *,
    metric: str = "kid",
    encoders: Sequence[str] = ("biovilt",),
    groups: Sequence[str] = ("neg", "pos"),
    settings: power_law.Settings | coverage.Settings | vendi.Settings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit both models to each encoder, format, concept and group; return (parameters,
    thresholds, predictions).

    Observations are ordered as in `pooled.fit`. U_ref is the concept's, from the U of its fitted
    rungs, shared by the encoders, formats and groups, and so is the z range where the bounds of
    coverage and the Vendi sigmoid apply. Each curve carries its reference from the reference
    table, or 1 for the Vendi ratio. A series that cannot be fitted stops the run, and the error
    names it.
    """
    data = _joined(checkpoints, exposure, metric, encoders, groups)
    centred = centrings(data)
    z_range = _z_ranges(data, {concept: c.U_ref for concept, c in centred.items()})
    refs = {(e, g): references(reference, metric, e, g) for e in encoders for g in groups}
    default = RATIO_REFERENCE if metric == "vendi_ratio" else NO_REFERENCE
    parameters, thresholds, predictions = [], [], []
    for (encoder, fmt, concept, group), d in data.groupby(SERIES, sort=True):
        d = d.sort_values(ORDER, kind="mergesort")
        c = centred[concept]
        try:
            if metric == "kid":
                f = power_law.fit(d["P"], d["U"], d["value"], c.U_ref, settings)
                z_lo, z_hi = c.z_lo, c.z_hi
            else:
                z_lo, z_hi = z_range[concept]
                curves = CURVES[metric]
                f = curves.fit(d["P"], d["U"], d["value"], c.U_ref, (z_lo, z_hi), settings)
        except ValueError as e:
            raise ValueError(f"{encoder}/{fmt}/{concept}/{group}: {e}") from None
        series = {"encoder": encoder, "format": fmt, "concept": concept, "group": group}
        threshold = _threshold(f.scale)
        thresholds.append(series | {"n_obs": len(d)} | threshold)
        x = np.log10(d["P"].to_numpy(dtype=np.float64))
        r = refs[encoder, group].get(concept, default)
        for model, m in f.models.items():
            fitted = m.predict(d["P"], d["U"])
            rmse = float(np.sqrt(np.mean((d["value"].to_numpy() - fitted) ** 2)))
            row = (
                series
                | {
                    "model": model,
                    "n_obs": len(d),
                    "x_min": float(x.min()),
                    "x_max": float(x.max()),
                }
                | {"U_ref": c.U_ref, "z_lo": z_lo, "z_hi": z_hi}
                | {"branch": m.branch, "n_free": m.n_free, **m.params}
                | {"non_estimable": ";".join(m.non_estimable) or None}
                | {"delta": threshold["delta"], "objective": m.objective, "rmse": rmse}
                | {
                    "reference": r["value"],
                    "reference_ci_lo": r["ci_lo"],
                    "reference_ci_hi": r["ci_hi"],
                }
            )
            if metric == "kid":
                row |= {"status": m.best.status, "nfev": m.best.nfev}
                row |= {"selected_start": m.best.index, "n_valid_starts": m.n_valid}
            elif metric == "coverage":
                row |= {"status": m.status, "nfev": m.nfev, "snapped": m.snapped}
                row |= {"retry": f.retries[model]}
                row |= {"unresolved": model == "extension" and f.unresolved}
            else:
                row |= {"P_ref": f.P_ref, "status": m.status, "nfev": m.nfev}
                row |= {"retry": f.retries[model]}
            parameters.append(row)
            predictions.append(
                d[COLUMNS].assign(encoder=encoder, group=group, model=model, fitted=fitted)
            )
    return (
        PARAMETERS[metric].validate(pd.DataFrame(parameters)),
        THRESHOLDS.validate(pd.DataFrame(thresholds)),
        DISTRIBUTIONAL_PREDICTIONS.validate(pd.concat(predictions, ignore_index=True)),
    )


def curve(
    metric: str, row: pd.Series, model: str
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The fitted curve of `model` in a parameters row of `metric`, as a function of exposure P
    and count U."""
    p = {q: float(row[q]) for q in CURVES[metric].PARAMS}
    U_ref = float(row["U_ref"])
    if metric == "kid":
        return lambda P, U: power_law.curve_at(P, U, U_ref, **p)
    if metric == "coverage":
        return lambda P, U: coverage.curve_at(P, U, U_ref, model, **p)
    P_ref = float(row["P_ref"])
    return lambda P, U: vendi.curve_at(P, U, U_ref, P_ref, model, **p)


def predict(
    parameters: pd.DataFrame,
    checkpoints: pd.DataFrame,
    exposure: pd.DataFrame,
    *,
    metric: str = "kid",
    encoders: Sequence[str] = ("biovilt",),
    groups: Sequence[str] = ("neg", "pos"),
) -> pd.DataFrame:
    """Each fitted curve's value at the selected observations, such as those of rungs it was not
    fitted to; ordered as `fit` orders its own."""
    data = _joined(checkpoints, exposure, metric, encoders, groups)
    params = PARAMETERS[metric].validate(parameters).set_index([*SERIES, "model"])
    curves = CURVES[metric]
    predictions = []
    for (encoder, fmt, concept, group), d in data.groupby(SERIES, sort=True):
        d = d.sort_values(ORDER, kind="mergesort")
        for model in curves.MODELS:
            if (encoder, fmt, concept, group, model) not in params.index:
                raise ValueError(f"{encoder}/{fmt}/{concept}/{group}: no {model} in the fit")
            row = params.loc[(encoder, fmt, concept, group, model)]
            fitted = curve(metric, row, model)(d["P"], d["U"])
            predictions.append(
                d[COLUMNS].assign(encoder=encoder, group=group, model=model, fitted=fitted)
            )
    return DISTRIBUTIONAL_PREDICTIONS.validate(pd.concat(predictions, ignore_index=True))


def score(
    fitted: pd.DataFrame, predicted: pd.DataFrame, concepts: Sequence[str] = select.PUBLISHED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The held-out predictions with their support flags, their cells and the MacroRMSE over
    `concepts`, each taken per encoder, group and model as `heldout` takes them."""
    train = DISTRIBUTIONAL_PREDICTIONS.validate(fitted)
    test = DISTRIBUTIONAL_PREDICTIONS.validate(predicted).reset_index(drop=True)
    scored, cells, macro = [], [], []
    slices = dict(list(train.groupby(SLICE, sort=False)))
    for key, t in test.groupby(SLICE, sort=True):
        f = slices.get(key, train.iloc[:0])
        h = heldout.support(f.drop(columns=SLICE), t.drop(columns=SLICE))
        c = heldout.cells(h)
        tag = dict(zip(SLICE, key, strict=True))
        scored.append(h.assign(**tag))
        cells.append(c.assign(**tag))
        macro.append(heldout.macro_rmse(c, concepts).assign(**tag))

    def table(parts: list[pd.DataFrame], order: list[str]) -> pd.DataFrame:
        return pd.concat(parts).sort_values(order, kind="mergesort", ignore_index=True)

    return (
        DISTRIBUTIONAL_HELDOUT.validate(pd.concat(scored).loc[test.index].reset_index(drop=True)),
        DISTRIBUTIONAL_CELLS.validate(table(cells, [*SERIES, "model", "rung"])),
        DISTRIBUTIONAL_MACRO_RMSE.validate(table(macro, ["encoder", "format", "group", "model"])),
    )
