"""KID fits against the December KID analysis in the research-artifacts dataset.

`chexscale fit --model kid_power_law --checkpoints train` fits the extension and the benchmark to
the training rungs of each format, concept and image group, and scores the held-out rungs, as the
December analysis did. Run with `make test T="-m release"` (the fit takes a few minutes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chexscale.analysis import heldout, select
from chexscale.analysis.scaling.models import power_law as PL
from chexscale.core.artifacts import (
    DISTRIBUTIONAL_CELLS,
    DISTRIBUTIONAL_HELDOUT,
    DISTRIBUTIONAL_MACRO_RMSE,
    DISTRIBUTIONAL_PREDICTIONS,
    POWER_LAW_PARAMETERS,
    THRESHOLDS,
)
from chexscale.core.io import read_csv
from tests.analysis.test_plotting_allfits import paper_figures

pytestmark = pytest.mark.release

SERIES = ["format", "concept", "group"]
FLAGS = {"in_U_range": "support_U_range", "in_P_range": "support_P_range"}
FLAGS |= {"in_joint_hull": "support_joint_hull"}
# With the locked libraries on Linux the refit reproduces December's to the last bit: every
# threshold, coefficient, objective, branch and selected start. Other math libraries round
# differently. Changing the last bit of every KID value moves the thresholds by up to 1.1e-14
# relative, F_ref by 2.2e-6 relative (A_ref and alpha_ref by 2.1e-7), the betas by 1.3e-6, the
# objectives by 1.4e-13 relative, the fitted and held-out values by 5.3e-10, the cell RMSEs by
# 7.2e-11 and MacroRMSE by 2.6e-12, with the same branches and selected starts. The tolerances
# leave ~10x room.
THRESHOLD_RTOL = 1e-13
PARAM_RTOL = 2e-5  # F_ref, A_ref and alpha_ref
BETA_ATOL = 1e-5
OBJECTIVE_RTOL = 1e-12
CURVE_ATOL = 5e-9  # fitted and held-out values, cell RMSEs and MacroRMSE (KID is ~1e-4 to 1e-2)


@pytest.fixture(scope="module")
def december(artifact) -> Path:
    return artifact("kid_dec06")


@pytest.fixture(scope="module")
def concept(december) -> dict[int, str]:
    """Concept ID by historical label index."""
    g = read_csv(december / "split/groups.csv")
    return dict(zip(g["label_idx"], g["label_key"].str.lower(), strict=True))


@pytest.fixture(scope="module")
def out(train_fit) -> Path:
    """The folder `chexscale fit --model kid_power_law --checkpoints train` wrote."""
    return train_fit("kid_power_law")


def by_series(table: pd.DataFrame, concept: dict[int, str]) -> pd.DataFrame:
    return table.assign(concept=table["label_idx"].map(concept))


def deviation(got: pd.Series, want: pd.Series, relative: bool = False) -> float:
    """The largest difference, relative where `want` is not 0; NaN must meet NaN."""
    got, want = got.to_numpy(dtype=np.float64), want.to_numpy(dtype=np.float64)
    assert (np.isnan(got) == np.isnan(want)).all()
    d = np.abs(got - want)
    if relative:
        d = np.divide(d, np.abs(want), out=d, where=want != 0)
    return float(np.nanmax(d))


def test_every_december_series_is_fitted(out, concept) -> None:
    """All 40 series, Lung collapse included; MacroRMSE leaves it out."""
    parameters = POWER_LAW_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    assert len(parameters) == 2 * 2 * len(concept) * 2
    assert (
        set(parameters["concept"]) == set(concept.values()) == {*select.PUBLISHED, "lung_collapse"}
    )
    assert set(parameters["group"]) == {"neg", "pos"}


def test_thresholds_are_decembers(out, december, concept) -> None:
    ref = by_series(read_csv(december / "calibration/thresholds.csv"), concept)
    got = THRESHOLDS.validate(read_csv(out / "thresholds.csv"))
    m = got.merge(ref, on=SERIES, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 40
    assert (m["n_obs"] == m["n_train"]).all()
    assert (m["rule"] == m["scale_rule"]).all()
    assert deviation(m["delta"], m["delta_raw"], relative=True) <= THRESHOLD_RTOL
    assert deviation(m["s"], m["s_dec"], relative=True) <= THRESHOLD_RTOL


@pytest.mark.parametrize("model", PL.MODELS)
def test_parameters_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / f"fit_{model}/parameters.csv"), concept)
    got = POWER_LAW_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=SERIES, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(ref) == 40
    assert (m["branch"] == m["branch_dec"]).all()
    assert (m["n_free"] == m["n_free_dec"]).all()
    assert (m["selected_start"] == m["selected_attempt"]).all()
    assert (m["n_valid_starts"] == m["n_valid"]).all()
    # No selected branch leaves a coefficient undefined.
    assert m["non_estimable"].isna().all()
    assert m["non_estimable_dec"].isna().all()
    for p in ("F_ref", "A_ref", "alpha_ref"):
        assert deviation(m[p], m[f"{p}_dec"], relative=True) <= PARAM_RTOL, p
    for p in ("beta_F", "beta_A", "beta_alpha"):
        assert deviation(m[p], m[f"{p}_dec"]) <= BETA_ATOL, p
    assert deviation(m["objective"], m["objective_raw"], relative=True) <= OBJECTIVE_RTOL
    assert deviation(m["delta"], m["delta_raw"], relative=True) <= THRESHOLD_RTOL


@pytest.mark.parametrize("model", PL.MODELS)
def test_training_predictions_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / f"fit_{model}/train_predictions.csv"), concept)
    ref["checkpoint_id"] = ref["obs_key"].str.split("|").str[3]
    got = DISTRIBUTIONAL_PREDICTIONS.validate(read_csv(out / "predictions.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=["checkpoint_id", *SERIES], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 6680
    assert (m["value"] == m["kid_obs"]).all()
    assert deviation(m["fitted"], m[f"mu_{model}"]) <= CURVE_ATOL


@pytest.mark.parametrize("model", PL.MODELS)
def test_heldout_predictions_are_decembers(out, december, model) -> None:
    ref = read_csv(december / "predict/heldout_predictions.csv")
    ref = ref.merge(read_csv(december / "split/test_outcomes.csv"), on="obs_key", validate="1:1")
    ref["concept"] = ref["label_key"].str.lower()
    got = DISTRIBUTIONAL_HELDOUT.validate(read_csv(out / "heldout.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=["checkpoint_id", *SERIES], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 2560
    assert (m["rung"] == m["rung_dec"]).all()
    assert (m["U"] == m["U_ir"]).all()
    assert (m["P"] == m["P_fit"]).all()
    assert (m["value"] == m["kid_obs"]).all()
    assert deviation(m["fitted"], m[f"mu_{model}"]) <= CURVE_ATOL
    for flag, theirs in FLAGS.items():
        assert (m[flag] == m[theirs]).all(), flag
    assert (~m["in_joint_hull"]).sum() == 4


@pytest.mark.parametrize("model", PL.MODELS)
def test_cells_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / "scores/cell_metrics.csv"), concept)
    got = DISTRIBUTIONAL_CELLS.validate(read_csv(out / "cells.csv"))
    keys = [*SERIES, "model", "rung"]
    m = got[got["model"] == model].merge(ref, on=keys, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == (ref["model"] == model).sum() == 120
    assert (m["n"] == m["n_dec"]).all()
    assert deviation(m["rmse"], m["rmse_dec"]) <= CURVE_ATOL


def test_macro_rmse(out, december, concept) -> None:
    """December averaged all 10 concepts; the published table averages the 9 of the paper."""
    cells = DISTRIBUTIONAL_CELLS.validate(read_csv(out / "cells.csv"))
    ref = read_csv(december / "scores/summary_metrics.csv").set_index(["model", "format", "group"])
    nine = DISTRIBUTIONAL_MACRO_RMSE.validate(read_csv(out / "macro_rmse.csv"))
    assert len(nine) == len(ref) == 8
    assert (nine["n_cells"] == 27).all()
    theirs = by_series(read_csv(december / "scores/cell_metrics.csv"), concept)
    for (model, fmt, group), c in cells.groupby(["model", "format", "group"]):
        c = c.drop(columns=["encoder", "group", "model"])
        ten = heldout.macro_rmse(c, sorted(concept.values()))
        assert ten["n_cells"].item() == ref.loc[(model, fmt, group), "n_cells"] == 30
        want = ref.loc[(model, fmt, group), "MacroRMSE"]
        assert ten["macro_rmse"].item() == pytest.approx(want, abs=CURVE_ATOL)

        t = theirs[(theirs["model"] == model) & (theirs["format"] == fmt)]
        t = t[t["group"] == group][["format", "concept", "rung", "n", "rmse"]]
        row = nine[(nine["model"] == model) & (nine["format"] == fmt) & (nine["group"] == group)]
        want = heldout.macro_rmse(t)["macro_rmse"].item()
        assert row["macro_rmse"].item() == pytest.approx(want, abs=CURVE_ATOL)


def test_the_paper_figures_are_built_from_the_fit(out) -> None:
    assert len(paper_figures(out, "kid_power_law")) == 4
