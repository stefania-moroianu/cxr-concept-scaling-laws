"""Vendi fits against the December Vendi analysis in the research-artifacts dataset.

`chexscale fit --model vendi_sigmoid --checkpoints train` fits the sigmoid and the linear
comparator to the training rungs of each encoder, format, concept and image group, and scores the
held-out rungs, as the December analysis did. Run with `make test T="-m release"`.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chexscale.analysis import heldout, select
from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import vendi as V
from chexscale.core.artifacts import (
    DISTRIBUTIONAL_CELLS,
    DISTRIBUTIONAL_HELDOUT,
    DISTRIBUTIONAL_MACRO_RMSE,
    DISTRIBUTIONAL_PREDICTIONS,
    THRESHOLDS,
    VENDI_PARAMETERS,
)
from chexscale.core.io import read_csv
from tests.analysis.test_plotting_allfits import paper_figures

pytestmark = pytest.mark.release

SERIES = ["encoder", "format", "concept", "group"]
BRANCHES = {"fitted": "interior", "G_ref=0": "flat"}  # December's names
# December's fits were made with older scipy and numpy (named in its freeze manifest). With the
# locked libraries on Linux the refit reproduces them to: thresholds 1.0e-14 relative; the
# centring exactly; L, G_ref, k_ref and a 6.3e-8 relative, the betas 4.0e-8, the linear
# coefficients 1.5e-9; the objectives 4.5e-12 relative; the fitted values 1.2e-8; the cell RMSEs
# 1.4e-9 and MacroRMSE 4e-11; every branch and retry. Moving every Vendi ratio one rounding step
# (up, down, or in 23 random patterns) moves the same quantities by up to 9.3e-15, 1.0e-7, 7.4e-8,
# 1.2e-9, 6.9e-12, 1.5e-8, 2.9e-9 and 1.4e-10, and changes no branch or retry. The tolerances
# leave ~10x room.
THRESHOLD_RTOL = 1e-13
PARAM_RTOL = 1e-6  # L, G_ref, k_ref and a
BETA_ATOL = 1e-6
LINEAR_ATOL = 2e-8
OBJECTIVE_RTOL = 1e-10
CURVE_ATOL = 2e-7  # fitted and held-out values, cell RMSEs and MacroRMSE
CENTRING_RTOL = 1e-14  # a few rounding steps of log10 and powers of 10


@pytest.fixture(scope="module")
def december(artifact) -> Path:
    return artifact("vendi_sigmoid_dec08")


@pytest.fixture(scope="module")
def concept(december) -> dict[int, str]:
    """Concept ID by historical label index."""
    g = read_csv(december / "split/groups.csv").drop_duplicates("label_idx")
    return dict(zip(g["label_idx"], g["label_key"].str.lower(), strict=True))


@pytest.fixture(scope="module")
def out(train_fit) -> Path:
    """The folder `chexscale fit --model vendi_sigmoid --checkpoints train` wrote."""
    return train_fit("vendi_sigmoid")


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


def parameters(out: Path, model: str) -> pd.DataFrame:
    p = VENDI_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    return p[p["model"] == model]


def test_the_settings_are_decembers(december) -> None:
    """The numbers December's configuration states; its starts and bounds are in words."""
    config = json.loads((december / "freeze/freeze_manifest.json").read_text())["config"]
    s = V.Settings()
    opt, lin = config["optimizer"], config["linear_optimizer"]
    for name, want in (("sigmoid", opt), ("linear", lin)):
        got = s.optimizer if name == "sigmoid" else s.linear_optimizer
        for field in ("method", "x_scale", "ftol", "xtol", "gtol", "max_nfev"):
            assert getattr(got, field) == want[field], (name, field)
    assert s.jacobian == opt["jac"]
    assert s.flat_G == config["warnings"]["G_zero_abs"]
    defaults = inspect.signature(engine.calibrate_delta).parameters
    calibration = {k: defaults[k].default for k in ("huber", "mad", "iqr")}
    c = config["calibration"]
    assert calibration == {"huber": c["huber_constant"], "mad": c["mad_constant"]} | {
        "iqr": c["iqr_constant"]
    }
    assert list(select.HELD_OUT) == config["split"]["test_rungs"]


def test_every_december_series_is_fitted(out, concept) -> None:
    """All 80 series, Lung collapse included; MacroRMSE leaves it out."""
    p = VENDI_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    assert len(p) == 2 * 2 * len(concept) * 2 * 2
    assert set(p["concept"]) == set(concept.values()) == {*select.PUBLISHED, "lung_collapse"}
    assert set(p["encoder"]) == {"biovilt", "chexzero"}
    assert (p["reference"] == 1.0).all()


def test_thresholds_are_decembers(out, december, concept) -> None:
    ref = by_series(read_csv(december / "fit/thresholds.csv"), concept)
    n = by_series(read_csv(december / "split/groups.csv"), concept)[[*SERIES, "n_train"]]
    got = THRESHOLDS.validate(read_csv(out / "thresholds.csv"))
    m = got.merge(ref.merge(n, on=SERIES), on=SERIES, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 80
    assert (m["n_obs"] == m["n_train"]).all()
    assert (m["rule"] == m["delta_rule"]).all()
    assert deviation(m["delta"], m["delta_dec"], relative=True) <= THRESHOLD_RTOL
    assert deviation(m["s"], m["s_scale"], relative=True) <= THRESHOLD_RTOL


def test_the_centring_is_decembers(out, december, concept) -> None:
    """U_ref and the z range of the concept, and P_ref of the series, in every row."""
    ref = by_series(read_csv(december / "split/centering.csv"), concept)
    got = VENDI_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    m = got.merge(ref, on=SERIES, suffixes=("", "_dec"), validate="m:1")
    assert len(m) == len(got) == 160
    assert deviation(m["U_ref"], m["U_ref_dec"], relative=True) <= CENTRING_RTOL
    assert deviation(m["z_lo"], m["z_train_min"], relative=True) <= CENTRING_RTOL
    assert deviation(m["z_hi"], m["z_train_max"], relative=True) <= CENTRING_RTOL
    assert deviation(m["P_ref"], m["P_ref_dec"], relative=True) <= CENTRING_RTOL


def test_sigmoid_parameters_are_decembers(out, december, concept) -> None:
    ref = by_series(read_csv(december / "fit/sigmoid_parameters.csv"), concept)
    m = parameters(out, "sigmoid").merge(ref, on=SERIES, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(ref) == 80
    assert (m["branch"] == m["branch_dec"].map(BRANCHES)).all()
    assert (m["retry"].notna() == m["retry_used"]).all()
    for p in ("L", "G_ref", "k_ref", "a"):
        assert deviation(m[p], m[f"{p}_dec"], relative=True) <= PARAM_RTOL, p
    for p in ("beta_H", "beta_k", "beta_x"):
        assert deviation(m[p], m[f"{p}_dec"]) <= BETA_ATOL, p
    assert deviation(m["objective"], m["objective_huber"], relative=True) <= OBJECTIVE_RTOL
    assert deviation(m["delta"], m["delta_dec"], relative=True) <= THRESHOLD_RTOL


def test_linear_coefficients_are_decembers(out, december, concept) -> None:
    """December reused the BioViL-T comparator of an earlier analysis, fitted the same way."""
    ref = by_series(read_csv(december / "fit/linear_coefficients.csv"), concept)
    m = parameters(out, "linear").merge(ref, on=SERIES, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(ref) == 80
    for p in V.LINEAR:
        assert deviation(m[p], m[f"{p}_dec"]) <= LINEAR_ATOL, p
    assert deviation(m["objective"], m["objective_huber"], relative=True) <= OBJECTIVE_RTOL


def test_branches_and_retries(out) -> None:
    """December's: every sigmoid interior, no retry."""
    p = VENDI_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    assert p["branch"].value_counts().to_dict() == {"interior": 160}
    assert p["retry"].isna().all()


@pytest.mark.parametrize("model", V.MODELS)
def test_training_predictions_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / "predict/train_predictions.csv"), concept)
    obs = read_csv(december / "split/train_observations.csv")[["obs_key", "vendi_ratio"]]
    ref = ref.merge(obs, on="obs_key", validate="1:1")
    got = DISTRIBUTIONAL_PREDICTIONS.validate(read_csv(out / "predictions.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=["checkpoint_id", *SERIES], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 13360
    assert (m["value"] == m["vendi_ratio"]).all()
    assert deviation(m["fitted"], m[f"mu_{model}"]) <= CURVE_ATOL


@pytest.mark.parametrize("model", V.MODELS)
def test_heldout_predictions_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / "predict/heldout_predictions.csv"), concept)
    ref = ref.merge(read_csv(december / "split/test_outcomes.csv"), on="obs_key", validate="1:1")
    got = DISTRIBUTIONAL_HELDOUT.validate(read_csv(out / "heldout.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=["checkpoint_id", *SERIES], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 5120
    assert (m["rung"] == m["rung_dec"]).all()
    assert (m["U"] == m["U_ir"]).all()
    assert (m["P"] == m["P_fit"]).all()
    assert (m["value"] == m["vendi_ratio"]).all()
    assert deviation(m["fitted"], m[f"mu_{model}"]) <= CURVE_ATOL
    assert (~m["in_joint_hull"]).sum() == 8  # the 4 of the coverage fits, for each encoder


@pytest.mark.parametrize("model", V.MODELS)
def test_cells_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / "scores/cell_metrics.csv"), concept)
    got = DISTRIBUTIONAL_CELLS.validate(read_csv(out / "cells.csv"))
    keys = [*SERIES, "model", "rung"]
    m = got[got["model"] == model].merge(ref, on=keys, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == (ref["model"] == model).sum() == 240
    assert (m["n"] == m["n_dec"]).all()
    assert deviation(m["rmse"], m["RMSE"]) <= CURVE_ATOL


def test_macro_rmse_and_verdicts(out, december, concept) -> None:
    """December averaged all 10 concepts and called the sigmoid better, similar or worse at 2 %;
    the published table averages the 9 of the paper."""
    cells = DISTRIBUTIONAL_CELLS.validate(read_csv(out / "cells.csv"))
    ref = read_csv(december / "scores/summary_metrics.csv").set_index(
        ["encoder", "format", "group"]
    )
    nine = DISTRIBUTIONAL_MACRO_RMSE.validate(read_csv(out / "macro_rmse.csv"))
    assert len(nine) == 2 * len(ref) == 16
    assert (nine["n_cells"] == 27).all()
    theirs = by_series(read_csv(december / "scores/cell_metrics.csv"), concept)
    theirs = theirs.rename(columns={"RMSE": "rmse"})
    ten = {}
    for (model, encoder, fmt, group), c in cells.groupby(["model", *SERIES[:2], "group"]):
        c = c.drop(columns=["encoder", "group", "model"])
        macro = heldout.macro_rmse(c, sorted(concept.values()))
        assert macro["n_cells"].item() == 30
        ten[model, encoder, fmt, group] = macro["macro_rmse"].item()
        want = ref.loc[(encoder, fmt, group), f"MacroRMSE_{model}"]
        assert ten[model, encoder, fmt, group] == pytest.approx(want, abs=CURVE_ATOL)

        t = theirs[(theirs["model"] == model) & (theirs["encoder"] == encoder)]
        t = t[(t["format"] == fmt) & (t["group"] == group)]
        row = nine.set_index(["model", *SERIES[:2], "group"]).loc[(model, encoder, fmt, group)]
        want = heldout.macro_rmse(t[["format", "concept", "rung", "n", "rmse"]])
        assert row["macro_rmse"] == pytest.approx(want["macro_rmse"].item(), abs=CURVE_ATOL)
    for (encoder, fmt, group), r in ref.iterrows():
        sigmoid, linear = ten["sigmoid", encoder, fmt, group], ten["linear", encoder, fmt, group]
        similar = abs(sigmoid - linear) <= 0.02 * linear
        verdict = (
            "similar" if similar else "sigmoid better" if sigmoid < linear else "sigmoid worse"
        )
        assert verdict == r["verdict"] == "sigmoid better"


def test_the_paper_figures_are_built_from_the_fit(out) -> None:
    assert len(paper_figures(out, "vendi_sigmoid")) == 8
