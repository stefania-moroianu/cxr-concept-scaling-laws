"""The Richards fit against the historical fits in the research-artifacts dataset.

List the dataset's artifacts in locations.yaml (template: locations.example.yaml) and run
`make test T="-m release"`. `chexscale fit` refits every concept and format from the released
observations, and its outputs are compared with the December fit (same algorithm) and the
October 30 fit behind the paper's figures; with `--checkpoints matched`, with October 30's fit of
the impression checkpoints the keyword runs also reached.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from chexscale import cli
from chexscale.analysis.plotting import pooled
from chexscale.analysis.plotting.recipes import load_recipes
from chexscale.analysis.scaling.models import richards as R
from chexscale.core.artifacts import PREDICTIONS, RICHARDS_PARAMETERS
from chexscale.core.io import read_csv
from tests.conftest import LOCATIONS

pytestmark = pytest.mark.release

FORMATS = ("impression", "keyword")
LABELS = (0, 4, 3, 2, 26, 15, 21, 18, 6, 13)  # the order the historical config lists them
OCT30_STATUS = {
    "in_range": "within_support",
    "extrapolated_high": "extrapolated_above_support",
    "not_attainable": "no_finite_crossing_reference_ge_H",  # the reference is above the plateau
}

# The December fit is the same algorithm, so the refit differs from it only by rounding: another
# libm or LAPACK makes the optimizer stop at a slightly different point where the minimum is flat.
# Changing one last bit in the curve, its Jacobian or the starts moves k and nu of seven curves by
# up to 4.3e-7 relative and the curves by up to 9.7e-9. The objectives agree within 1.9e-13
# relative, and no selected start, bound flag or crossing status changes. The tolerances leave
# ~10x room above that.
DEC_CURVE_ATOL = 1e-7  # fitted curves and predictions
DEC_PARAM_RTOL = 1e-5  # parameters and the values derived from them
DEC_OBJECTIVE_RTOL = 1e-10
DEC_SUMMARY_ATOL = 1e-8  # rmse and r2
# The October 30 fit used other starts and tolerances. k and nu are weakly determined: the fits
# differ by up to 1.5e-5 (k) and 2.9e-5 (nu) relative, the curves by 5.9e-7, the objectives by
# 2.4e-11 relative and r2 by 8.4e-8.
OCT30_CURVE_ATOL = 1e-6
OCT30_PARAM_RTOL = 1e-4
OCT30_OBJECTIVE_RTOL = 1e-9
OCT30_SUMMARY_ATOL = 1e-7


def flags(value: object) -> str:
    return value if isinstance(value, str) else ""


def params(row: pd.Series) -> dict[str, float]:
    return {p: float(row[p]) for p in R.PARAMS}


def curve_diff(a: dict[str, float], b: dict[str, float], support: tuple[float, float]) -> float:
    grid = np.linspace(*support, 400)
    return float(np.max(np.abs(R.curve(grid, **a) - R.curve(grid, **b))))


@pytest.fixture(scope="module")
def december(artifact) -> pd.DataFrame:
    path = artifact("richards_pooled_dec06") / "fit/parameters_landmarks.csv"
    return read_csv(path).set_index(["format", "label_idx"])


@pytest.fixture(scope="module")
def outputs(artifact, tmp_path_factory) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """`chexscale fit` outputs (parameters, predictions) by checkpoint selection."""
    artifact("observations")  # fails unless listed
    out = {}
    for checkpoints in ("all", "matched"):
        folder = tmp_path_factory.mktemp(f"fit_{checkpoints}")
        cmd = ["fit", "--locations", str(LOCATIONS), "--checkpoints", checkpoints]
        assert cli.main([*cmd, "--out", str(folder)]) == 0
        out[checkpoints] = (
            RICHARDS_PARAMETERS.validate(read_csv(folder / "parameters.csv")),
            PREDICTIONS.validate(read_csv(folder / "predictions.csv")),
        )
    return out


@pytest.fixture(scope="module")
def fits(outputs, december) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """The outputs with the historical label index; parameters indexed by format and label."""
    keys = december.reset_index()
    label = dict(zip(keys["label_key"].str.lower(), keys["label_idx"], strict=True))
    out = {}
    for checkpoints, (parameters, predictions) in outputs.items():
        parameters = parameters.assign(label_idx=parameters["concept"].map(label))
        predictions = predictions.assign(label_idx=predictions["concept"].map(label))
        fitted = set(zip(parameters["format"], parameters["label_idx"], strict=True))
        assert fitted == {(fmt, lab) for fmt in FORMATS for lab in LABELS}
        out[checkpoints] = (parameters.set_index(["format", "label_idx"]), predictions)
    return out


@pytest.fixture(scope="module")
def oct30(artifact) -> pd.DataFrame:
    path = artifact("richards_pooled_oct30") / "richards_fit_results.csv"
    return read_csv(path).set_index(["fit_set", "label_idx"])


def test_default_settings_are_the_historical_config(artifact) -> None:
    path = artifact("richards_configs_dec06") / "config_pooled_fresh.json"
    cfg = json.loads(path.read_text())
    s = R.Settings()
    b, o, ms, d = cfg["model"]["bounds"], cfg["optimizer"], cfg["multistart"], cfg["diagnostics"]
    assert [list(s.H), list(s.k), list(s.nu)] == [b["H"], b["k"], b["nu"]]
    assert s.x0_pad_decades == b["x0_pad_decades"]
    assert s.delta == cfg["objective"]["delta"]
    opt = s.optimizer
    assert [opt.method, opt.x_scale, opt.ftol, opt.xtol, opt.gtol, opt.max_nfev] == [
        o["method"], o["x_scale"], o["ftol"], o["xtol"], o["gtol"], o["max_nfev"]
    ]  # fmt: skip
    assert len(s.grids) == 2
    for grid, name in zip(s.grids, ("primary", "check"), strict=True):
        g = ms[name]
        assert [list(grid.H), list(grid.x0_quantiles), list(grid.k), list(grid.nu)] == [
            g["H_quantile"], g["x0_quantiles"], g["k"], g["nu"]
        ]  # fmt: skip
    assert [s.start_margin, s.tie_rtol] == [ms["start_margin"], ms["tie_rtol"]]
    assert [s.bound_rtol, s.reconstruction_tol] == [d["bound_rtol"], d["reconstruction_tol"]]
    assert cfg["formats"] == list(FORMATS)
    assert [lab["idx"] for lab in cfg["labels"]] == list(LABELS)


@pytest.mark.parametrize("label", LABELS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_fit_reproduces_the_december_fit(fits, december, fmt, label) -> None:
    f = fits["all"][0].loc[(fmt, label)]
    ref = december.loc[(fmt, label)]
    got, want = params(f), params(ref)
    assert f["n_obs"] == ref["n_obs"]
    assert curve_diff(got, want, (f["x_min"], f["x_max"])) <= DEC_CURVE_ATOL
    for p in R.PARAMS:
        assert got[p] == pytest.approx(want[p], rel=DEC_PARAM_RTOL)
    assert f["objective"] == pytest.approx(ref["huber_objective"], rel=DEC_OBJECTIVE_RTOL)
    assert f["rmse"] == pytest.approx(ref["rmse"], abs=DEC_SUMMARY_ATOL)
    assert f["r2"] == pytest.approx(ref["r2"], abs=DEC_SUMMARY_ATOL)
    assert flags(f["bound_flags"]) == flags(ref["bound_flags"])
    mu = R.value_at_inflection(got["H"], got["nu"])
    assert mu == pytest.approx(ref["mu_at_inflection"], rel=DEC_PARAM_RTOL)
    slope = R.max_slope_per_decade(got["H"], got["k"], got["nu"])
    assert slope == pytest.approx(ref["max_slope_per_decade"], rel=DEC_PARAM_RTOL)
    assert f["selected_start"] == ref["selected_start_index"]
    assert f["n_valid_starts"] == ref["n_valid_starts"]
    # where the curve reaches the real-image AUROC
    assert f["reference"] == ref["real_reference_auroc"]
    assert f["crossing_status"] == ref["crossing_status"]
    assert f["x_cross"] == pytest.approx(ref["x_cross"], rel=DEC_PARAM_RTOL, nan_ok=True)


def test_predictions_reproduce_the_december_fit(fits, artifact) -> None:
    pred = read_csv(artifact("richards_pooled_dec06") / "fit/observation_predictions.csv")
    got = fits["all"][1]
    assert len(got) == len(pred)
    for (fmt, label), d in got.groupby(["format", "label_idx"]):
        p = pred[(pred["format"] == fmt) & (pred["label_idx"] == label)]
        assert list(p["checkpoint_id"]) == list(d["checkpoint_id"])
        np.testing.assert_allclose(d["fitted"], p["auroc_fitted"], rtol=0, atol=DEC_CURVE_ATOL)


@pytest.mark.parametrize("label", LABELS)
@pytest.mark.parametrize(
    ("checkpoints", "fmt", "fit_set"),
    [
        ("all", "impression", "impression_full"),
        ("all", "keyword", "keyword_full"),
        ("matched", "impression", "impression_matched"),
    ],
)
def test_fit_matches_the_oct30_fit(fits, oct30, checkpoints, fmt, fit_set, label) -> None:
    f = fits[checkpoints][0].loc[(fmt, label)]
    ref = oct30.loc[(fit_set, label)]
    got, want = params(f), params(ref)
    assert f["n_obs"] == ref["n_obs"]
    assert (f["x_min"], f["x_max"]) == pytest.approx((ref["x_min"], ref["x_max"]), abs=1e-12)
    assert curve_diff(got, want, (f["x_min"], f["x_max"])) <= OCT30_CURVE_ATOL
    for p in R.PARAMS:
        assert got[p] == pytest.approx(want[p], rel=OCT30_PARAM_RTOL)
    assert f["objective"] == pytest.approx(ref["robust_cost"], rel=OCT30_OBJECTIVE_RTOL)
    assert f["rmse"] == pytest.approx(ref["rmse"], abs=OCT30_SUMMARY_ATOL)
    assert f["r2"] == pytest.approx(ref["r2"], abs=OCT30_SUMMARY_ATOL)
    assert flags(f["bound_flags"]) == flags(ref["bound_flags"])
    assert f["reference"] == pytest.approx(ref["q_real"], abs=1e-12)
    assert f["crossing_status"] == OCT30_STATUS[ref["threshold_status"]]
    assert f["x_cross"] == pytest.approx(ref["x_real"], rel=OCT30_PARAM_RTOL, nan_ok=True)


def test_matching_keeps_every_keyword_checkpoint(outputs) -> None:
    """Every keyword checkpoint has an impression twin, so the keyword fits are unchanged."""
    for i, table in enumerate(("parameters", "predictions")):
        full, matched = outputs["all"][i], outputs["matched"][i]
        full, matched = (
            t[t["format"] == "keyword"].reset_index(drop=True) for t in (full, matched)
        )
        pd.testing.assert_frame_equal(matched, full, check_exact=True, obj=table)


def test_the_paper_figures_draw_from_the_fits(outputs) -> None:
    recipes = load_recipes(cli.REPO / cli.RECIPES)
    titles = {}
    for name, r in recipes.items():
        if r.model == "richards_pooled":
            shown = pooled.panels(*outputs[r.checkpoints], r)
            pooled.draw(shown, r)
            titles[name] = [p.title for p in shown]
    assert list(titles) == ["figure_a", "figure_c"]
    assert titles["figure_c"] == titles["figure_a"]  # the same prevalences
