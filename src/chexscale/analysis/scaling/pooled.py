"""Pooled Richards fits from contract tables: one curve per format and concept."""

from __future__ import annotations

import math

import pandas as pd

from chexscale.analysis.scaling.models import richards
from chexscale.core.artifacts import (
    CHECKPOINT_OBSERVATIONS,
    EXPOSURE,
    PREDICTIONS,
    REFERENCE,
    RICHARDS_PARAMETERS,
)

JOIN = ["checkpoint_id", "concept"]
COLUMNS = ["format", "concept", "checkpoint_id", "rung", "U", "P", "value"]  # of the predictions
ORDER = ["rung", "step", "checkpoint_id"]


def joined(
    checkpoints: pd.DataFrame,
    exposure: pd.DataFrame,
    metric: str,
    encoder: str,
    group: str,
    *,
    auroc: bool = True,
) -> pd.DataFrame:
    """The selected observations, each with its exposure. With `auroc`, values must be in [0, 1]."""
    obs = CHECKPOINT_OBSERVATIONS.validate(checkpoints)
    selection = (obs["metric"] == metric) & (obs["encoder"] == encoder) & (obs["group"] == group)
    obs = obs[selection]
    if obs.empty:
        raise ValueError(f"no checkpoint observations for {metric}/{encoder}/{group}")
    outside = ~obs["value"].between(0.0, 1.0)
    if auroc and outside.any():
        example = obs.loc[outside, [*JOIN, "value"]].iloc[0].to_dict()
        raise ValueError(f"{int(outside.sum())} AUROC values outside [0, 1], e.g. {example}")
    data = EXPOSURE.validate(exposure).merge(obs, on=JOIN, how="right", indicator=True)
    unexposed = data["_merge"] != "both"
    if unexposed.any():
        example = data.loc[unexposed, JOIN].iloc[0].to_dict()
        raise ValueError(f"{int(unexposed.sum())} observations have no exposure, e.g. {example}")
    return data


NO_REFERENCE = {"value": math.nan, "ci_lo": math.nan, "ci_hi": math.nan}


def references(
    reference: pd.DataFrame | None, metric: str, encoder: str, group: str
) -> dict[str, dict[str, float]]:
    """Each concept's reference value and interval for the metric, encoder and group."""
    if reference is None:
        return {}
    ref = REFERENCE.validate(reference)
    ref = ref[(ref["metric"] == metric) & (ref["encoder"] == encoder) & (ref["group"] == group)]
    return ref.set_index("concept")[["value", "ci_lo", "ci_hi"]].to_dict("index")


def fit(
    checkpoints: pd.DataFrame,
    exposure: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    *,
    metric: str = "auroc_panel",
    encoder: str = "panel",
    group: str = "all",
    settings: richards.Settings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one curve per format and concept; return (parameters, predictions).

    Each curve's observations are ordered by rung and step, as in the paper's fits, so a rerun
    with the same math libraries reproduces the results to the last bit. Other libraries round
    differently, and weakly determined parameters can then move by ~1e-7 relative. With a
    reference table, each curve's crossing of the reference value is located and classified. A
    curve that cannot be fitted stops the run, and the error names it.
    """
    data = joined(checkpoints, exposure, metric, encoder, group)
    refs = references(reference, metric, encoder, group)
    parameters, predictions = [], []
    for (fmt, concept), d in data.groupby(["format", "concept"], sort=True):
        d = d.sort_values(ORDER, kind="mergesort")
        P = d["P"].to_numpy()
        try:
            f = richards.fit(P, d["value"].to_numpy(), settings)
        except ValueError as e:
            raise ValueError(f"{fmt}/{concept}: {e}") from None
        if f.best is None:
            raise ValueError(f"{fmt}/{concept}: no valid fit from any of {len(f.attempts)} starts")
        r = refs.get(concept, NO_REFERENCE)
        c = f.crossing(r["value"])
        parameters.append(
            {"format": fmt, "concept": concept, "n_obs": len(d)}
            | {"x_min": f.support[0], "x_max": f.support[1], **f.params}
            | {"objective": f.objective, "rmse": f.rmse, "r2": f.r2}
            | {"bound_flags": ";".join(f.bound_flags) or None, "selected_start": f.best.index}
            | {"n_valid_starts": sum(a.valid for a in f.attempts)}
            | {"reference": c.tau, "reference_ci_lo": r["ci_lo"], "reference_ci_hi": r["ci_hi"]}
            | {"crossing_status": c.status, "x_cross": c.x}
        )
        predictions.append(d[COLUMNS].assign(fitted=f.predict(P)))
    return (
        RICHARDS_PARAMETERS.validate(pd.DataFrame(parameters)),
        PREDICTIONS.validate(pd.concat(predictions, ignore_index=True)),
    )


def predict(
    parameters: pd.DataFrame,
    checkpoints: pd.DataFrame,
    exposure: pd.DataFrame,
    *,
    metric: str = "auroc_panel",
    encoder: str = "panel",
    group: str = "all",
) -> pd.DataFrame:
    """Each fitted curve's value at the selected observations, such as those of rungs it was not
    fitted to; ordered as `fit` orders its own."""
    params = RICHARDS_PARAMETERS.validate(parameters).set_index(["format", "concept"])
    data = joined(checkpoints, exposure, metric, encoder, group)
    predictions = []
    for (fmt, concept), d in data.groupby(["format", "concept"], sort=True):
        if (fmt, concept) not in params.index:
            raise ValueError(f"{fmt}/{concept}: not in the fit")
        p = {q: float(params.loc[(fmt, concept), q]) for q in richards.PARAMS}
        d = d.sort_values(ORDER, kind="mergesort")
        predictions.append(d[COLUMNS].assign(fitted=richards.curve_at_exposure(d["P"], **p)))
    return PREDICTIONS.validate(pd.concat(predictions, ignore_index=True))
