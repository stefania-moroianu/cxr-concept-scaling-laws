"""Extension fits from contract tables: one curve per format and concept, centred per concept."""

from __future__ import annotations

import numpy as np
import pandas as pd

from chexscale.analysis.scaling.models import richards_extension as model
from chexscale.analysis.scaling.pooled import COLUMNS, NO_REFERENCE, ORDER, joined, references
from chexscale.core.artifacts import EXTENSION_PARAMETERS, PREDICTIONS


def centrings(data: pd.DataFrame) -> dict[str, model.Centring]:
    """Per concept, from the U of its fitted rungs; the formats of a rung must share U."""
    rungs = data.drop_duplicates(["concept", "rung", "U"]).sort_values(["concept", "rung"])
    differ = rungs.duplicated(["concept", "rung"], keep=False)
    if differ.any():
        example = rungs.loc[differ, ["concept", "rung"]].iloc[0].to_dict()
        raise ValueError(f"U differs between the formats of a rung, e.g. {example}")
    out = {}
    for concept, g in rungs.groupby("concept"):
        try:
            out[concept] = model.Centring.of(g["U"].to_numpy())
        except ValueError as e:
            raise ValueError(f"{concept}: {e}") from None
    return out


def fit(
    checkpoints: pd.DataFrame,
    exposure: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    *,
    metric: str = "auroc_panel",
    encoder: str = "panel",
    group: str = "all",
    settings: model.Settings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one curve per format and concept; return (parameters, predictions).

    Observations are ordered as in `pooled.fit`. Each curve's row carries its concept's reference
    from the reference table, if given, for the figures. A curve that cannot be fitted stops the
    run, and the error names it.
    """
    data = joined(checkpoints, exposure, metric, encoder, group)
    refs = references(reference, metric, encoder, group)
    centred = centrings(data)
    parameters, predictions = [], []
    for (fmt, concept), d in data.groupby(["format", "concept"], sort=True):
        d = d.sort_values(ORDER, kind="mergesort")
        c = centred[concept]
        try:
            f = model.fit(d["P"], d["U"], d["value"], c, settings)
        except ValueError as e:
            raise ValueError(f"{fmt}/{concept}: {e}") from None
        if f.best is None:
            raise ValueError(f"{fmt}/{concept}: no valid fit from any of {len(f.attempts)} starts")
        x = np.log10(f.P)
        r = refs.get(concept, NO_REFERENCE)
        parameters.append(
            {"format": fmt, "concept": concept, "n_obs": len(d)}
            | {"x_min": float(x.min()), "x_max": float(x.max())}
            | {"U_ref": c.U_ref, "z_lo": c.z_lo, "z_hi": c.z_hi}
            | {"branch": f.branch, "H_ref": f.H_ref, **f.params}
            | {"objective": f.objective, "rmse": f.rmse, "saturated": f.saturated}
            | {"bound_flags": ";".join(f.bound_flags) or None, "selected_start": f.best.index}
            | {"n_valid_starts": sum(a.valid for a in f.attempts)}
            | {
                "reference": r["value"],
                "reference_ci_lo": r["ci_lo"],
                "reference_ci_hi": r["ci_hi"],
            }
        )
        predictions.append(d[COLUMNS].assign(fitted=f.predict(d["P"], d["U"])))
    return (
        EXTENSION_PARAMETERS.validate(pd.DataFrame(parameters)),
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
    params = EXTENSION_PARAMETERS.validate(parameters).set_index(["format", "concept"])
    data = joined(checkpoints, exposure, metric, encoder, group)
    predictions = []
    for (fmt, concept), d in data.groupby(["format", "concept"], sort=True):
        if (fmt, concept) not in params.index:
            raise ValueError(f"{fmt}/{concept}: not in the fit")
        row = params.loc[(fmt, concept)]
        p = {q: float(row[q]) for q in model.PARAMS}
        d = d.sort_values(ORDER, kind="mergesort")
        fitted = model.curve_at(d["P"], d["U"], float(row["U_ref"]), **p)
        predictions.append(d[COLUMNS].assign(fitted=fitted))
    return PREDICTIONS.validate(pd.concat(predictions, ignore_index=True))
