"""Pooled fits from contract tables, on a synthetic two-format, two-concept study."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from chexscale.analysis.scaling import pooled
from chexscale.analysis.scaling.models import richards as R
from chexscale.core.artifacts import ContractError

TRUE = {
    "cardiomegaly": {"H": 0.9, "k": 3.0, "x0": 3.8, "nu": 0.7},
    "edema": {"H": 0.8, "k": 2.0, "x0": 3.6, "nu": 2.0},
}
RUNS = {"impression": "imp_k{:02d}", "keyword": "kw_k{:02d}"}
PANEL = {"metric": "auroc_panel", "encoder": "panel", "group": "all"}


def noise(i: int) -> float:
    """Fixed noise in [-0.008, 0.008]: no random generator, so the study never changes."""
    return 0.008 * ((37 * i) % 101 - 50) / 50


def study() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Checkpoint observations and exposure: 4 rungs x 8 checkpoints per format and concept."""
    obs, exposure = [], []
    for fmt, run in RUNS.items():
        for rung in range(4):
            for j in range(8):
                cid, epoch = f"{run.format(rung)}/step_{100 * 2**j}", 0.25 * 2**j
                for c, (concept, p) in enumerate(TRUE.items()):
                    U = 300 * 3**rung // (c + 1)
                    P = round(U * epoch)
                    value = R.curve_at_exposure(np.array([P]), **p)[0] + noise(len(obs))
                    exposure.append(
                        {"checkpoint_id": cid, "concept": concept, "format": fmt}
                        | {"rung": rung, "step": 100 * 2**j, "U": U, "epoch": epoch, "P": P}
                    )
                    obs.append(
                        {"checkpoint_id": cid, "concept": concept, **PANEL, "value": value}
                        | {"value_sd": np.nan, "value_min": value, "value_max": value}
                        | {"n_seeds": 1}
                    )
    return pd.DataFrame(obs), pd.DataFrame(exposure)


def reference() -> pd.DataFrame:
    return pd.DataFrame(
        {"concept": ["cardiomegaly"], **PANEL, "value": [0.8], "ci_lo": [0.78], "ci_hi": [0.82]}
    )


@pytest.fixture(scope="module")
def fitted() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pooled.fit(*study(), reference())


def test_one_curve_per_format_and_concept(fitted) -> None:
    parameters, _ = fitted
    assert list(zip(parameters["format"], parameters["concept"], strict=True)) == [
        (f, c) for f in sorted(RUNS) for c in sorted(TRUE)
    ]
    assert (parameters["n_obs"] == 32).all()
    assert (parameters["n_valid_starts"] > 0).all()


def test_curves_are_recovered(fitted) -> None:
    parameters, _ = fitted
    for row in parameters.itertuples():
        grid = np.linspace(row.x_min, row.x_max, 200)
        got = R.curve(grid, **{p: getattr(row, p) for p in R.PARAMS})
        np.testing.assert_allclose(got, R.curve(grid, **TRUE[row.concept]), atol=0.02)
        assert row.rmse < 0.01


# The fit of study(), pinned so that CI notices any change in the fitted numbers. Change these
# only when the fitting procedure changes on purpose, never to make a test pass. The oldest and
# newest supported numpy and scipy agree to 5e-15; the tolerance is the release tests' 1e-9.
PINNED = {
    ("impression", "cardiomegaly"): {
        "H": 0.9047738111217367,
        "k": 2.8885180855267993,
        "x0": 3.802312824446734,
        "nu": 0.653861206536381,
        "objective": 0.00034122833489817913,
        "x_cross": 4.185193873719031,
    },
    ("impression", "edema"): {
        "H": 0.7912463464815876,
        "k": 2.20237342571879,
        "x0": 3.591388820732256,
        "nu": 2.2520323296227818,
        "objective": 0.00032804767411518987,
    },
    ("keyword", "cardiomegaly"): {
        "H": 0.8976458855970042,
        "k": 3.1019414452400333,
        "x0": 3.798390608636606,
        "nu": 0.7299480984768559,
        "objective": 0.00032384831062458764,
        "x_cross": 4.173003252067657,
    },
    ("keyword", "edema"): {
        "H": 0.8001204044175069,
        "k": 2.080355417499737,
        "x0": 3.621262818066522,
        "nu": 2.099478644759019,
        "objective": 0.0003281351506310404,
    },
}


def test_fit_matches_the_pinned_values(fitted) -> None:
    parameters, _ = fitted
    assert set(zip(parameters["format"], parameters["concept"], strict=True)) == set(PINNED)
    for row in parameters.itertuples():
        for name, want in PINNED[row.format, row.concept].items():
            assert getattr(row, name) == pytest.approx(want, rel=1e-9, abs=0), name


def test_predictions_are_the_curve_at_each_observation(fitted) -> None:
    parameters, predictions = fitted
    obs, _ = study()
    assert len(predictions) == len(obs)
    merged = predictions.merge(obs, on=["checkpoint_id", "concept"], validate="one_to_one")
    np.testing.assert_array_equal(merged["value_x"], merged["value_y"])
    for (fmt, concept), d in predictions.groupby(["format", "concept"]):
        row = parameters[(parameters["format"] == fmt) & (parameters["concept"] == concept)]
        params = {p: row[p].item() for p in R.PARAMS}
        want = R.curve_at_exposure(d["P"].to_numpy(dtype=float), **params)
        np.testing.assert_allclose(d["fitted"], want, rtol=0, atol=1e-15)


def test_crossing_of_the_reference(fitted) -> None:
    parameters, _ = fitted
    for row in parameters.itertuples():
        if row.concept == "cardiomegaly":
            assert row.crossing_status == "within_support"
            assert row.reference == 0.8
            assert row.x_min <= row.x_cross <= row.x_max
            p = {q: getattr(row, q) for q in R.PARAMS}
            assert R.curve(np.array([row.x_cross]), **p)[0] == pytest.approx(0.8, abs=1e-9)
        else:  # no reference value for edema
            assert row.crossing_status == "reference_unavailable"
            assert math.isnan(row.reference)
            assert math.isnan(row.x_cross)


def test_row_order_and_unselected_rows_do_not_change_the_fit(fitted) -> None:
    obs, exposure = study()
    flat = {"value": 0.5, "value_min": 0.5, "value_max": 0.5}
    others = [obs.assign(encoder="other", **flat), obs.assign(group="female", **flat)]
    obs = pd.concat([obs, *others]).sample(frac=1, random_state=0)
    unobserved = exposure.iloc[[0]].assign(concept="pneumonia")  # exposure without an AUROC
    exposure = pd.concat([exposure, unobserved]).sample(frac=1, random_state=1)
    ref = pd.concat([reference(), reference().assign(metric="auprc_panel", value=0.3)])
    again = pooled.fit(obs, exposure, ref)
    pd.testing.assert_frame_equal(again[0], fitted[0], check_exact=True)
    by = ["checkpoint_id", "concept"]
    pd.testing.assert_frame_equal(
        again[1].sort_values(by, ignore_index=True),
        fitted[1].sort_values(by, ignore_index=True),
        check_exact=True,
    )


def test_observation_without_exposure_is_refused() -> None:
    obs, exposure = study()
    with pytest.raises(ValueError, match="1 observations have no exposure"):
        pooled.fit(obs, exposure.iloc[1:])


def test_empty_selection_is_refused() -> None:
    with pytest.raises(ValueError, match="no checkpoint observations for kid/panel/all"):
        pooled.fit(*study(), metric="kid")


def test_run_observations_are_refused() -> None:
    obs, exposure = study()
    run = obs[["checkpoint_id", "concept", *PANEL, "value"]].assign(seed=11)
    with pytest.raises(ContractError, match="checkpoint_observations: missing"):
        pooled.fit(run, exposure)


def test_selected_start_and_valid_starts_are_those_of_the_fit(fitted) -> None:
    parameters, predictions = fitted
    d = predictions[(predictions["format"] == "keyword") & (predictions["concept"] == "edema")]
    f = R.fit(d["P"].to_numpy(), d["value"].to_numpy())
    row = parameters[(parameters["format"] == "keyword") & (parameters["concept"] == "edema")]
    assert row["selected_start"].item() == f.best.index
    assert row["n_valid_starts"].item() == sum(a.valid for a in f.attempts)


def test_auroc_outside_zero_one_is_refused() -> None:
    obs, exposure = study()
    obs.loc[3, ["value", "value_min", "value_max"]] = 1.7
    with pytest.raises(ValueError, match=r"1 AUROC values outside \[0, 1\]"):
        pooled.fit(obs, exposure)


def test_a_curve_that_cannot_be_fitted_is_named() -> None:
    settings = dataclasses.replace(R.Settings(), nu=(1.0, 1.0))  # empty bounds: every start fails
    with pytest.raises(ValueError, match="impression/cardiomegaly: no valid fit from any of 136"):
        pooled.fit(*study(), settings=settings)


def test_predict_gives_the_fitted_values(fitted) -> None:
    parameters, predictions = fitted
    obs, exposure = study()
    got = pooled.predict(parameters, obs.iloc[::-1], exposure.iloc[::-1])  # ordered as fit orders
    pd.testing.assert_frame_equal(got, predictions, check_exact=True)


def test_predict_needs_each_curve(fitted) -> None:
    parameters, _ = fitted
    kept = (parameters["format"] != "keyword") | (parameters["concept"] != "edema")
    with pytest.raises(ValueError, match=r"^keyword/edema: not in the fit$"):
        pooled.predict(parameters[kept], *study())
