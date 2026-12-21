"""KID, coverage and Vendi fits from contract tables, on the synthetic study of test_pooled with
each metric per image group (and, for Vendi, per encoder)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from chexscale.analysis import heldout, select
from chexscale.analysis.scaling import distributional
from chexscale.analysis.scaling.models import coverage as CV
from chexscale.analysis.scaling.models import power_law as PL
from chexscale.analysis.scaling.models import richards_extension as E
from chexscale.analysis.scaling.models import vendi as V
from chexscale.core.artifacts import ContractError
from tests.analysis.test_pooled import noise, study
from tests.analysis.test_power_law import SMALL

SERIES = ["encoder", "format", "concept", "group"]
COVERAGE = {"metric": "coverage", "encoder": "biovilt"}  # of the observations
COVERAGE_TRUE = {  # per group, at U = 1000
    "neg": {"H_ref": 0.45, "k_ref": 2.0, "a": 3.4, "nu": 1.0, "beta_H": 0.3, "beta_k": 0.1}
    | {"beta_x": -0.2},
    "pos": {"H_ref": 0.7, "k_ref": 3.0, "a": 3.0, "nu": 2.0, "beta_H": -0.2, "beta_k": 0.0}
    | {"beta_x": 0.3},
}

TRUE = {  # per group, at U = 1000
    "neg": {"F_ref": 3e-4, "A_ref": 6e-3, "alpha_ref": 0.3, "beta_F": -0.2, "beta_A": 0.3}
    | {"beta_alpha": -0.1},
    "pos": {"F_ref": 0.0, "A_ref": 8e-3, "alpha_ref": 0.35, "beta_F": np.nan, "beta_A": -0.4}
    | {"beta_alpha": 0.2},
}
FLOOR = {"neg": 0.0, "pos": 5e-5}  # subtracted from the curve
KID = {"metric": "kid", "encoder": "biovilt"}


def kid_study() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The AUROC study's checkpoint observations with KID added, its exposure and the KID
    reference. In the pos group KID levels off below 0."""
    auroc, exposure = study()
    obs = []
    for group, p in TRUE.items():
        kid = PL.curve_at(exposure["P"], exposure["U"], 1000.0, **p) - FLOOR[group]
        kid = kid + 2.5e-3 * np.array([noise(i) for i in range(len(exposure))])
        obs.append(
            exposure[["checkpoint_id", "concept"]]
            .assign(**KID, group=group, value=kid)
            .assign(value_sd=np.nan, value_min=kid, value_max=kid, n_seeds=1)
        )
    reference = pd.DataFrame(
        {"concept": ["edema"], **KID, "group": ["pos"]}
        | {"value": [2e-5], "ci_lo": [1e-5], "ci_hi": [4e-5]}
    )
    return pd.concat([auroc, *obs], ignore_index=True), exposure, reference


def kid_fit(*tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return distributional.fit(*tables, settings=SMALL)


@pytest.fixture(scope="module")
def fitted() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return kid_fit(*kid_study())


def test_one_row_per_series_and_model(fitted) -> None:
    parameters, thresholds, predictions = fitted
    series = [
        (f, c, g)
        for f in ("impression", "keyword")
        for c in ("cardiomegaly", "edema")
        for g in ("neg", "pos")
    ]
    assert list(thresholds[SERIES].itertuples(index=False)) == [("biovilt", *s) for s in series]
    keys = parameters[[*SERIES, "model"]].itertuples(index=False)
    assert list(keys) == [("biovilt", *s, m) for s in series for m in PL.MODELS]
    assert (parameters["n_obs"] == 32).all()
    assert len(predictions) == 2 * 32 * len(series)
    assert (predictions["value"] < 0).any()  # unbiased KID can be negative


def test_both_models_share_the_series_threshold(fitted) -> None:
    parameters, thresholds, _ = fitted
    t = thresholds.set_index(SERIES)
    delta = parameters.join(t["delta"].rename("threshold"), on=SERIES)
    assert (delta["delta"] == delta["threshold"]).all()
    assert (thresholds["delta"] == 1.345 * thresholds["s"]).all()
    assert set(thresholds["rule"]) == {"MAD"}


def test_formats_and_groups_share_the_concepts_centring(fitted) -> None:
    parameters, _, _ = fitted
    _, exposure = study()
    for concept, p in parameters.groupby("concept"):
        U = exposure[exposure["concept"] == concept].drop_duplicates("rung").sort_values("rung")
        c = E.Centring.of(U["U"].to_numpy())
        assert (p["U_ref"] == c.U_ref).all()
        assert (p["z_lo"] == c.z_lo).all()
        assert (p["z_hi"] == c.z_hi).all()


def test_the_fits_follow_the_curves(fitted) -> None:
    parameters, _, predictions = fitted
    neg = predictions[(predictions["model"] == "extension") & (predictions["group"] == "neg")]
    true = PL.curve_at(neg["P"], neg["U"], 1000.0, **TRUE["neg"])
    assert np.abs(neg["fitted"] - true).max() < 3e-5
    bench = parameters[parameters["model"] == "benchmark"]
    branch = bench.set_index("group")["branch"]
    assert set(branch["neg"]) == {"interior"}
    assert set(branch["pos"]) == {"zero_floor"}  # the floor is below 0
    assert (bench["F_ref"] == 0).sum() == 4
    assert (bench[["beta_F", "beta_A", "beta_alpha"]] == 0).all().all()


def test_each_curve_carries_its_concepts_and_groups_reference(fitted) -> None:
    parameters, _, _ = fitted
    has = parameters["reference"].notna()
    assert set(parameters.loc[has, "concept"]) == {"edema"}
    assert set(parameters.loc[has, "group"]) == {"pos"}
    assert (parameters.loc[has, "reference_ci_hi"] == 4e-5).all()


def test_predict_gives_the_fitted_values(fitted) -> None:
    parameters, _, predictions = fitted
    obs, exposure, _ = kid_study()
    got = distributional.predict(parameters, obs, exposure)
    pd.testing.assert_frame_equal(got, predictions, check_exact=True)


def test_predict_needs_each_curve(fitted) -> None:
    parameters, _, _ = fitted
    obs, exposure, _ = kid_study()
    dropped = parameters.drop(index=1)  # impression/cardiomegaly/neg benchmark
    match = "biovilt/impression/cardiomegaly/neg: no benchmark in the fit"
    with pytest.raises(ValueError, match=match):
        distributional.predict(dropped, obs, exposure)


def test_scores_are_taken_per_group_and_model() -> None:
    obs, exposure, reference = kid_study()
    train, test = select.split(obs, exposure)
    parameters, _, predictions = kid_fit(*train, reference)
    predicted = distributional.predict(parameters, *test)
    scored, cells, macro = distributional.score(predictions, predicted, ["cardiomegaly", "edema"])
    assert set(scored["rung"]) == {1}
    assert len(scored) == len(predicted)
    assert len(cells) == len(macro) * 2 == 2 * 2 * 2 * 2  # format x concept x group x model
    tags = ["encoder", "group", "model"]
    for (group, model), t in predicted.groupby(["group", "model"]):
        f = predictions[(predictions["group"] == group) & (predictions["model"] == model)]
        h = heldout.support(f.drop(columns=tags), t.drop(columns=tags))
        c = heldout.cells(h)
        m = heldout.macro_rmse(c, ["cardiomegaly", "edema"])
        for got, want in ((scored, h), (cells, c), (macro, m)):
            mine = got[(got["group"] == group) & (got["model"] == model)]
            mine = mine.drop(columns=tags).reset_index(drop=True)
            pd.testing.assert_frame_equal(mine, want.reset_index(drop=True), check_exact=True)


def test_a_series_that_cannot_be_fitted_is_named() -> None:
    obs, exposure, reference = kid_study()
    kid = (obs["metric"] == "kid") & (obs["group"] == "pos") & (obs["concept"] == "edema")
    obs.loc[kid, ["value", "value_min", "value_max"]] = 0.0
    match = r"biovilt/impression/edema/pos: the starts need median \|y\|"
    with pytest.raises(ValueError, match=match):
        kid_fit(obs, exposure, reference)


def test_parameters_list_what_their_branch_leaves_undefined(fitted) -> None:
    parameters, _, _ = fitted
    bad = parameters.copy()
    bad.loc[0, "beta_F"] = np.nan
    with pytest.raises(ContractError, match=r"beta_F.*non_estimable"):
        distributional.POWER_LAW_PARAMETERS.validate(bad)


# --- coverage ------------------------------------------------------------------------------------


def coverage_study() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The AUROC study's checkpoint observations with coverage added, its exposure and the
    coverage reference."""
    auroc, exposure = study()
    obs = []
    for group, p in COVERAGE_TRUE.items():
        cov = CV.curve_at(exposure["P"], exposure["U"], 1000.0, **p)
        cov = np.clip(cov + 2 * np.array([noise(i) for i in range(len(exposure))]), 0.0, 1.0)
        obs.append(
            exposure[["checkpoint_id", "concept"]]
            .assign(**COVERAGE, group=group, value=cov)
            .assign(value_sd=np.nan, value_min=cov, value_max=cov, n_seeds=1)
        )
    reference = pd.DataFrame(
        {"concept": ["edema"], **COVERAGE, "group": ["pos"]}
        | {"value": [0.8], "ci_lo": [0.75], "ci_hi": [0.85]}
    )
    return pd.concat([auroc, *obs], ignore_index=True), exposure, reference


def coverage_fit(*tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return distributional.fit(*tables, metric="coverage")


@pytest.fixture(scope="module")
def coverage_fitted() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return coverage_fit(*coverage_study())


def test_coverage_has_one_row_per_series_and_model(coverage_fitted) -> None:
    parameters, thresholds, predictions = coverage_fitted
    keys = parameters[[*SERIES, "model"]].itertuples(index=False)
    series = thresholds[SERIES].itertuples(index=False)
    assert list(keys) == [(*s, m) for s in series for m in CV.MODELS]
    assert len(parameters) == 2 * 2 * 2 * 2
    assert len(predictions) == 2 * 32 * len(thresholds)
    assert set(parameters["branch"]) == {"interior"}
    assert not parameters["snapped"].any()
    assert not parameters["unresolved"].any()
    assert parameters["retry"].isna().all()
    comparator = parameters[parameters["model"] == "comparator"]
    assert (comparator[["beta_H", "beta_k", "beta_x"]] == 0).all().all()


def test_coverage_models_share_the_threshold_and_the_concepts_z_range(coverage_fitted) -> None:
    parameters, thresholds, _ = coverage_fitted
    t = thresholds.set_index(SERIES)
    delta = parameters.join(t["delta"].rename("threshold"), on=SERIES)
    assert (delta["delta"] == delta["threshold"]).all()
    assert set(thresholds["rule"]) == {"MAD"}
    _, exposure = study()
    for concept, p in parameters.groupby("concept"):
        U = exposure[exposure["concept"] == concept].drop_duplicates("rung").sort_values("rung")
        U_ref = E.Centring.of(U["U"].to_numpy()).U_ref
        assert (p["U_ref"] == U_ref).all()
        assert (p["z_lo"] == CV.z_of(U["U"].min(), U_ref)).all()
        assert (p["z_hi"] == CV.z_of(U["U"].max(), U_ref)).all()


def test_the_coverage_fits_follow_the_curves(coverage_fitted) -> None:
    parameters, _, predictions = coverage_fitted
    for group, p in COVERAGE_TRUE.items():
        ext = predictions[(predictions["model"] == "extension") & (predictions["group"] == group)]
        true = CV.curve_at(ext["P"], ext["U"], 1000.0, **p)
        assert np.abs(ext["fitted"] - true).max() < 0.02, group
    has = parameters["reference"].notna()
    assert set(parameters.loc[has, "concept"]) == {"edema"}
    assert set(parameters.loc[has, "group"]) == {"pos"}


def test_coverage_predict_gives_the_fitted_values(coverage_fitted) -> None:
    parameters, _, predictions = coverage_fitted
    obs, exposure, _ = coverage_study()
    got = distributional.predict(parameters, obs, exposure, metric="coverage")
    pd.testing.assert_frame_equal(got, predictions, check_exact=True)


def test_coverage_that_is_all_zero_is_written_unfitted() -> None:
    obs, exposure, reference = coverage_study()
    zero = (obs["metric"] == "coverage") & (obs["group"] == "neg") & (obs["concept"] == "edema")
    obs.loc[zero, ["value", "value_min", "value_max"]] = 0.0
    parameters, thresholds, predictions = coverage_fit(obs, exposure, reference)
    t = thresholds[(thresholds["concept"] == "edema") & (thresholds["group"] == "neg")]
    assert set(t["rule"]) == {"none"}
    assert t["s"].isna().all()
    assert t["delta"].isna().all()
    p = parameters[(parameters["concept"] == "edema") & (parameters["group"] == "neg")]
    assert set(p["branch"]) == {"zero"}
    assert (p[["H_ref", "objective", "n_free"]] == 0).all().all()
    assert p["delta"].isna().all()
    fitted = predictions.loc[(predictions["concept"] == "edema") & (predictions["group"] == "neg")]
    assert (fitted["fitted"] == 0).all()
    assert (parameters["branch"] == "zero").sum() == 4  # both formats, both models
    assert (parameters["branch"] == "interior").sum() == len(parameters) - 4


def test_a_metric_without_a_model_is_refused() -> None:
    obs, exposure, _ = coverage_study()
    match = r"metric must be one of \['kid', 'coverage', 'vendi_ratio'\]"
    with pytest.raises(ValueError, match=match):
        distributional.fit(
            obs, exposure, metric="auroc_panel", encoders=("panel",), groups=("all",)
        )


# --- the Vendi ratio -----------------------------------------------------------------------------

VENDI_TRUE = {  # per encoder, at U = 1000 and both groups
    "biovilt": {"L": 0.3, "G_ref": 0.6, "k_ref": 2.0, "a": 3.2, "beta_H": 0.3, "beta_k": 0.1}
    | {"beta_x": -0.2},
    "chexzero": {"L": 0.2, "G_ref": 0.5, "k_ref": 1.5, "a": 3.0, "beta_H": -0.2, "beta_k": 0.0}
    | {"beta_x": 0.3},
}
ENCODERS = tuple(VENDI_TRUE)


def vendi_study() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The AUROC study's checkpoint observations with the Vendi ratio of two encoders added, its
    exposure, and a reference table with the real Vendi score (which the ratio divides by)."""
    auroc, exposure = study()
    obs = []
    for (encoder, p), group in itertools.product(VENDI_TRUE.items(), ("neg", "pos")):
        ratio = V.curve_at(exposure["P"], exposure["U"], 1000.0, 1.0, **p)
        ratio = ratio + 2 * np.array([noise(i) for i in range(len(exposure))])
        obs.append(
            exposure[["checkpoint_id", "concept"]]
            .assign(metric="vendi_ratio", encoder=encoder, group=group, value=ratio)
            .assign(value_sd=np.nan, value_min=ratio, value_max=ratio, n_seeds=1)
        )
    reference = pd.DataFrame(
        {"concept": ["edema"], "metric": "vendi", "encoder": "biovilt", "group": ["pos"]}
        | {"value": [7.1], "ci_lo": [np.nan], "ci_hi": [np.nan]}
    )
    return pd.concat([auroc, *obs], ignore_index=True), exposure, reference


VENDI = {"metric": "vendi_ratio", "encoders": ENCODERS}


@pytest.fixture(scope="module")
def vendi_fitted() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return distributional.fit(*vendi_study(), **VENDI)


def test_vendi_has_one_row_per_encoder_series_and_model(vendi_fitted) -> None:
    parameters, thresholds, predictions = vendi_fitted
    keys = parameters[[*SERIES, "model"]].itertuples(index=False)
    series = list(thresholds[SERIES].itertuples(index=False))
    assert list(keys) == [(*s, m) for s in series for m in V.MODELS]
    assert len(series) == 2 * 2 * 2 * 2  # encoder x format x concept x group
    assert set(thresholds["encoder"]) == set(ENCODERS)
    assert len(predictions) == 2 * 32 * len(series)
    assert set(parameters["branch"]) == {"interior"}
    assert parameters["retry"].isna().all()
    assert (parameters["reference"] == 1.0).all()  # not the real Vendi score
    assert parameters["reference_ci_lo"].isna().all()


def test_vendi_models_share_the_threshold_the_concepts_centring_and_P_ref(vendi_fitted) -> None:
    parameters, thresholds, _ = vendi_fitted
    t = thresholds.set_index(SERIES)
    delta = parameters.join(t["delta"].rename("threshold"), on=SERIES)
    assert (delta["delta"] == delta["threshold"]).all()
    _, exposure = study()
    for concept, p in parameters.groupby("concept"):
        U = exposure[exposure["concept"] == concept].drop_duplicates("rung").sort_values("rung")
        U_ref = E.Centring.of(U["U"].to_numpy()).U_ref
        assert (p["U_ref"] == U_ref).all()
        assert (p["z_lo"] == V.z_of(U["U"].min(), U_ref)).all()
        assert (p["z_hi"] == V.z_of(U["U"].max(), U_ref)).all()
    for (fmt, concept), p in parameters.groupby(["format", "concept"]):
        P = exposure.loc[(exposure["format"] == fmt) & (exposure["concept"] == concept), "P"]
        assert p["P_ref"].nunique() == 1  # the same P for both encoders and groups
        assert p["P_ref"].iloc[0] == pytest.approx(10 ** np.mean(np.log10(P)), rel=1e-14)


def test_the_vendi_fits_follow_the_curves(vendi_fitted) -> None:
    parameters, _, predictions = vendi_fitted
    for encoder, p in VENDI_TRUE.items():
        s = predictions[(predictions["model"] == "sigmoid") & (predictions["encoder"] == encoder)]
        true = V.curve_at(s["P"], s["U"], 1000.0, 1.0, **p)
        assert np.abs(s["fitted"] - true).max() < 0.02, encoder
    linear = parameters[parameters["model"] == "linear"]
    assert linear[list(V.SIGMOID)].isna().all().all()
    assert linear[list(V.LINEAR)].notna().all().all()


def test_vendi_predict_gives_the_fitted_values(vendi_fitted) -> None:
    parameters, _, predictions = vendi_fitted
    obs, exposure, _ = vendi_study()
    got = distributional.predict(parameters, obs, exposure, **VENDI)
    pd.testing.assert_frame_equal(got, predictions, check_exact=True)


def test_vendi_scores_are_taken_per_encoder() -> None:
    obs, exposure, reference = vendi_study()
    train, test = select.split(obs, exposure)
    parameters, _, predictions = distributional.fit(*train, reference, **VENDI)
    predicted = distributional.predict(parameters, *test, **VENDI)
    scored, _, macro = distributional.score(predictions, predicted, ["cardiomegaly", "edema"])
    assert len(scored) == len(predicted)
    assert len(macro) == 2 * 2 * 2 * 2  # encoder x format x group x model
    for encoder in ENCODERS:
        one = distributional.score(
            predictions[predictions["encoder"] == encoder],
            predicted[predicted["encoder"] == encoder],
            ["cardiomegaly", "edema"],
        )[2]
        mine = macro[macro["encoder"] == encoder].reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, one, check_exact=True)
