"""Extension fits from contract tables, on the synthetic study of the pooled tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chexscale.analysis.scaling import extension
from chexscale.analysis.scaling.models import richards_extension as E
from tests.analysis.test_pooled import RUNS, TRUE, reference, study


@pytest.fixture(scope="module")
def fitted() -> tuple[pd.DataFrame, pd.DataFrame]:
    return extension.fit(*study(), reference())


def test_one_curve_per_format_and_concept(fitted) -> None:
    parameters, predictions = fitted
    assert list(zip(parameters["format"], parameters["concept"], strict=True)) == [
        (f, c) for f in sorted(RUNS) for c in sorted(TRUE)
    ]
    assert (parameters["n_obs"] == 32).all()
    assert (parameters["n_valid_starts"] > 0).all()
    assert len(predictions) == 4 * 32
    assert (predictions["value"] - predictions["fitted"]).abs().max() < 0.03


def test_each_curve_carries_its_concepts_reference(fitted) -> None:
    parameters, _ = fitted
    columns = ["reference", "reference_ci_lo", "reference_ci_hi"]
    for row in parameters.itertuples():
        got = [getattr(row, c) for c in columns]
        if row.concept == "cardiomegaly":
            assert got == [0.8, 0.78, 0.82]
        else:
            assert np.isnan(got).all()  # edema has no reference


def test_formats_share_the_centring(fitted) -> None:
    """U_ref is the geometric mean of the rungs' U, each rung once, for both formats."""
    parameters, _ = fitted
    _, exposure = study()
    for concept, p in parameters.groupby("concept"):
        U = exposure[exposure["concept"] == concept].groupby("rung")["U"].first()
        c = E.Centring.of(U.to_numpy())
        assert (p["U_ref"] == c.U_ref).all()
        assert (p["z_lo"] == c.z_lo).all()
        assert (p["z_hi"] == c.z_hi).all()


def test_predict_gives_the_fitted_values(fitted) -> None:
    parameters, predictions = fitted
    obs, exposure = study()
    again = extension.predict(parameters, obs.iloc[::-1], exposure)
    pd.testing.assert_frame_equal(again, predictions)


def test_predict_needs_each_curve(fitted) -> None:
    parameters, _ = fitted
    with pytest.raises(ValueError, match="keyword/edema: not in the fit"):
        extension.predict(parameters.iloc[:3], *study())


def test_formats_must_share_U() -> None:
    obs, exposure = study()
    exposure.loc[(exposure["format"] == "keyword") & (exposure["rung"] == 2), "U"] += 1
    exposure["P"] = np.rint(exposure["U"] * exposure["epoch"]).astype(int)
    with pytest.raises(ValueError, match="U differs between the formats of a rung"):
        extension.fit(obs, exposure)


def test_one_rung_is_not_enough() -> None:
    obs, exposure = study()
    keep = exposure.loc[exposure["rung"] == 0, ["checkpoint_id", "concept"]]
    obs = obs.merge(keep, on=["checkpoint_id", "concept"])
    with pytest.raises(ValueError, match="cardiomegaly: the extension needs at least two"):
        extension.fit(obs, exposure)
