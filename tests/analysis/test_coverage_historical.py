"""Coverage fits against the December coverage analysis in the research-artifacts dataset.

`chexscale fit --model coverage_richards --checkpoints train` fits the extension and the
comparator to the training rungs of each format, concept and image group, and scores the held-out
rungs, as the December analysis did. Run with `make test T="-m release"`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chexscale.analysis import heldout, select
from chexscale.analysis.scaling.models import coverage as CV
from chexscale.core.artifacts import (
    COVERAGE_PARAMETERS,
    DISTRIBUTIONAL_CELLS,
    DISTRIBUTIONAL_HELDOUT,
    DISTRIBUTIONAL_MACRO_RMSE,
    DISTRIBUTIONAL_PREDICTIONS,
    THRESHOLDS,
)
from chexscale.core.io import read_csv
from tests.analysis.test_plotting_allfits import paper_figures

pytestmark = pytest.mark.release

SERIES = ["format", "concept", "group"]
FLAGS = {"in_U_range": "support_U_range", "in_P_range": "support_P_range"}
FLAGS |= {"in_joint_hull": "support_joint_hull"}
BRANCHES = {"interior": "interior", "H_ref=1": "ceiling", "H=1": "ceiling"}  # December's names
BRANCHES |= {"H_ref=0": "zero", "H=0": "zero", "zero": "zero"}
COMPARATOR = {"H": "H_ref", "k": "k_ref", "x0": "a"}  # December's names of its coefficients
RETRIED = {  # December's flags for a retry of each model
    "extension": ("preliminary retry used", "extension retry used"),
    "comparator": ("comparator retry used",),
}
UNRESOLVED = "UNRESOLVED: extension training objective worse"
# With the locked libraries on Linux the refit reproduces December's to the last bit: every
# threshold, coefficient, objective, fitted value and flag, and the number of function evaluations;
# the cell RMSEs and MacroRMSE, summed in another order, to 3e-17. Other math libraries round
# differently. Moving every coverage value one rounding step (up, down, or in 23 random patterns)
# usually moves the thresholds by up to 1e-9 relative, H_ref, k_ref, a and nu by 5e-6 relative,
# the betas by 5e-7, the objectives by 6e-10 relative and the fitted values by 3e-8. In one of
# the random patterns the least-squares fit of one series (keyword, pneumonia, pos) stopped
# elsewhere, moving its threshold by 3.8e-5 relative, its coefficients by 6.2e-5 relative and
# its betas by 4.0e-6, its objectives by 1.6e-5 relative and its fitted values by 1.3e-6. No
# branch, snap or retry changed in any of them. The tolerances leave ~10x room over that jump.
# The centring depends on U alone.
THRESHOLD_RTOL = 4e-4
PARAM_RTOL = 6e-4  # H_ref, k_ref, a and nu
BETA_ATOL = 4e-5
OBJECTIVE_RTOL = 2e-4
CURVE_ATOL = 2e-5  # fitted and held-out values, cell RMSEs and MacroRMSE (coverage is in [0, 1])
CENTRING_RTOL = 1e-14  # a few rounding steps of log10 and powers of 10


@pytest.fixture(scope="module")
def december(artifact) -> Path:
    return artifact("coverage_dec06")


@pytest.fixture(scope="module")
def concept(december) -> dict[int, str]:
    """Concept ID by historical label index."""
    g = read_csv(december / "split/groups.csv")
    return dict(zip(g["label_idx"], g["label_key"].str.lower(), strict=True))


@pytest.fixture(scope="module")
def out(train_fit) -> Path:
    """The folder `chexscale fit --model coverage_richards --checkpoints train` wrote."""
    return train_fit("coverage_richards")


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
    parameters = COVERAGE_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    assert len(parameters) == 2 * 2 * len(concept) * 2
    assert (
        set(parameters["concept"]) == set(concept.values()) == {*select.PUBLISHED, "lung_collapse"}
    )
    assert set(parameters["group"]) == {"neg", "pos"}


def test_thresholds_are_decembers(out, december, concept) -> None:
    ref = by_series(read_csv(december / "fit/thresholds.csv"), concept)
    n = by_series(read_csv(december / "split/groups.csv"), concept)[[*SERIES, "n_train"]]
    got = THRESHOLDS.validate(read_csv(out / "thresholds.csv"))
    m = got.merge(ref.merge(n, on=SERIES), on=SERIES, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 40
    assert (m["n_obs"] == m["n_train"]).all()
    assert (m["rule"] == m["delta_rule"]).all()
    assert deviation(m["delta"], m["delta_dec"], relative=True) <= THRESHOLD_RTOL
    assert deviation(m["s"], m["s_scale"], relative=True) <= THRESHOLD_RTOL


def test_the_centring_is_decembers(out, december, concept) -> None:
    """U_ref and the z range of the fitted rungs: the concept's, in every row."""
    ref = by_series(read_csv(december / "split/centering.csv"), concept)
    got = COVERAGE_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    m = got.merge(ref, on="concept", suffixes=("", "_dec"), validate="m:1")
    assert len(m) == len(got) == 80
    assert deviation(m["U_ref"], m["U_ref_dec"], relative=True) <= CENTRING_RTOL
    assert deviation(m["z_lo"], m["z_train_min"], relative=True) <= CENTRING_RTOL
    assert deviation(m["z_hi"], m["z_train_max"], relative=True) <= CENTRING_RTOL


@pytest.mark.parametrize("model", CV.MODELS)
def test_parameters_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / f"fit/{model}_parameters.csv"), concept)
    ref = ref.rename(columns=COMPARATOR if model == "comparator" else {})
    got = COVERAGE_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=SERIES, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(ref) == 40
    assert (m["branch"] == m["branch_dec"].map(BRANCHES)).all()
    assert (m["snapped"] == m["snapped_H"].notna()).all()
    # December kept the flags of both models with the extension.
    extension = by_series(read_csv(december / "fit/extension_parameters.csv"), concept)
    flags = m[SERIES].merge(extension, on=SERIES, validate="1:1")["flags"]
    flags = flags.map(lambda f: f if isinstance(f, str) else "")  # read as NaN where empty
    retried = flags.map(lambda f: any(r in f for r in RETRIED[model])).to_numpy()
    assert (m["retry"].notna().to_numpy() == retried).all()
    unresolved = flags.str.contains(UNRESOLVED).to_numpy() & (model == "extension")
    assert (m["unresolved"].to_numpy() == unresolved).all()
    for p in ("H_ref", "k_ref", "a", "nu"):
        assert deviation(m[p], m[f"{p}_dec"], relative=True) <= PARAM_RTOL, p
    if model == "extension":
        for p in ("beta_H", "beta_k", "beta_x"):
            assert deviation(m[p], m[f"{p}_dec"]) <= BETA_ATOL, p
    assert deviation(m["objective"], m["objective_huber"], relative=True) <= OBJECTIVE_RTOL
    assert deviation(m["delta"], m["delta_dec"], relative=True) <= THRESHOLD_RTOL


def test_branches_snaps_and_retries(out) -> None:
    """December's: every extension inside (0, 1), one comparator snapped onto the ceiling, no
    retry."""
    p = COVERAGE_PARAMETERS.validate(read_csv(out / "parameters.csv")).set_index("model")
    assert p.loc["extension", "branch"].value_counts().to_dict() == {"interior": 40}
    assert p.loc["comparator", "branch"].value_counts().to_dict() == {"interior": 39, "ceiling": 1}
    ceiling = p[p["branch"] == "ceiling"]
    assert ceiling[SERIES].values.tolist() == [["keyword", "no_finding", "pos"]]
    assert p["snapped"].sum() == 1
    assert p["retry"].isna().all()
    assert not p["unresolved"].any()


@pytest.mark.parametrize("model", CV.MODELS)
def test_training_predictions_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / "predict/train_predictions.csv"), concept)
    obs = read_csv(december / "split/train_observations.csv")[["obs_key", "coverage"]]
    ref = ref.merge(obs, on="obs_key", validate="1:1")
    ref["checkpoint_id"] = ref["obs_key"].str.split("|").str[3]
    got = DISTRIBUTIONAL_PREDICTIONS.validate(read_csv(out / "predictions.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=["checkpoint_id", *SERIES], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 6680
    assert (m["value"] == m["coverage"]).all()
    assert deviation(m["fitted"], m[f"mu_{model}"]) <= CURVE_ATOL


@pytest.mark.parametrize("model", CV.MODELS)
def test_heldout_predictions_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / "predict/heldout_predictions.csv"), concept)
    ref = ref.merge(read_csv(december / "split/test_outcomes.csv"), on="obs_key", validate="1:1")
    got = DISTRIBUTIONAL_HELDOUT.validate(read_csv(out / "heldout.csv"))
    got = got[got["model"] == model]
    m = got.merge(ref, on=["checkpoint_id", *SERIES], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 2560
    assert (m["rung"] == m["rung_dec"]).all()
    assert (m["U"] == m["U_ir"]).all()
    assert (m["P"] == m["P_fit"]).all()
    assert (m["value"] == m["coverage"]).all()
    assert deviation(m["fitted"], m[f"mu_{model}"]) <= CURVE_ATOL
    for flag, theirs in FLAGS.items():
        assert (m[flag] == m[theirs]).all(), flag
    assert (~m["in_joint_hull"]).sum() == 4


@pytest.mark.parametrize("model", CV.MODELS)
def test_cells_are_decembers(out, december, concept, model) -> None:
    ref = by_series(read_csv(december / "scores/cell_metrics.csv"), concept)
    got = DISTRIBUTIONAL_CELLS.validate(read_csv(out / "cells.csv"))
    keys = [*SERIES, "model", "rung"]
    m = got[got["model"] == model].merge(ref, on=keys, suffixes=("", "_dec"), validate="1:1")
    assert len(m) == (ref["model"] == model).sum() == 120
    assert (m["n"] == m["n_dec"]).all()
    assert deviation(m["rmse"], m["RMSE"]) <= CURVE_ATOL


def test_macro_rmse(out, december, concept) -> None:
    """December averaged all 10 concepts; the published table averages the 9 of the paper."""
    cells = DISTRIBUTIONAL_CELLS.validate(read_csv(out / "cells.csv"))
    ref = read_csv(december / "scores/summary_metrics.csv").set_index(["format", "group"])
    nine = DISTRIBUTIONAL_MACRO_RMSE.validate(read_csv(out / "macro_rmse.csv"))
    assert len(nine) == 2 * len(ref) == 8
    assert (nine["n_cells"] == 27).all()
    theirs = by_series(read_csv(december / "scores/cell_metrics.csv"), concept)
    theirs = theirs.rename(columns={"RMSE": "rmse"})
    for (model, fmt, group), c in cells.groupby(["model", "format", "group"]):
        c = c.drop(columns=["encoder", "group", "model"])
        ten = heldout.macro_rmse(c, sorted(concept.values()))
        assert ten["n_cells"].item() == 30
        want = ref.loc[(fmt, group), f"MacroRMSE_{model}"]
        assert ten["macro_rmse"].item() == pytest.approx(want, abs=CURVE_ATOL)

        t = theirs[(theirs["model"] == model) & (theirs["format"] == fmt)]
        t = t[t["group"] == group][["format", "concept", "rung", "n", "rmse"]]
        row = nine[(nine["model"] == model) & (nine["format"] == fmt) & (nine["group"] == group)]
        want = heldout.macro_rmse(t)["macro_rmse"].item()
        assert row["macro_rmse"].item() == pytest.approx(want, abs=CURVE_ATOL)


def test_the_paper_figures_are_built_from_the_fit(out) -> None:
    assert len(paper_figures(out, "coverage_richards")) == 4
