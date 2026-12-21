"""Held-out fits against the December extension analysis in the research-artifacts dataset.

`chexscale fit --checkpoints train` fits on the training rungs and scores the held-out rungs, as
the December analysis did for both its models: the pooled Richards curves (its comparator) and
the extension. Run with `make test T="-m release"`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chexscale import cli
from chexscale.analysis import heldout, plotting, select
from chexscale.analysis.plotting.recipes import load_recipes
from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import richards as R
from chexscale.analysis.scaling.models import richards_extension as E
from chexscale.core.artifacts import (
    CELLS,
    EXTENSION_PARAMETERS,
    HELDOUT,
    MACRO_RMSE,
    PREDICTIONS,
    RICHARDS_PARAMETERS,
)
from chexscale.core.io import read_csv
from tests.analysis.test_richards_historical import (
    DEC_CURVE_ATOL,
    DEC_OBJECTIVE_RTOL,
    DEC_PARAM_RTOL,
    curve_diff,
    flags,
    params,
)

pytestmark = pytest.mark.release

FLAGS = ["in_U_range", "in_P_range", "in_joint_hull"]
DECEMBER = {"richards_pooled": "comparator", "richards_extension": "extension"}  # its model names
# The December tolerances hold for the pooled fits: changing the last bit of every observed value
# moves k and nu by up to 8.1e-7 relative, the curves and held-out predictions by 1.2e-8, the
# objectives by 3.4e-13 relative and MacroRMSE by 1.5e-11, with the same starts and bound flags.
# The extension is less well determined. The same change moves its endpoint coordinates by up to
# 1.3e-4, its predictions by 1.2e-6 and its objectives by 1.9e-10 relative, nearly all of it on
# keyword/pneumonia, whose nu is near its upper bound and whose selected start can change.
# December's own near-equivalent starts already differed by up to 6e-6 in their predictions.
# Branches, bound flags and saturation do not change.
EXT_CURVE_ATOL = 1e-5  # predictions, cell RMSEs and MacroRMSE
EXT_PARAM_ATOL = 1e-3  # endpoint coordinates
EXT_OBJECTIVE_RTOL = 2e-9
CURVE_ATOL = {"richards_pooled": DEC_CURVE_ATOL, "richards_extension": EXT_CURVE_ATOL}
# U_ref, z and x are logs and powers of counts, which other math libraries round differently:
# changing the last bit of each log10 and power moves U_ref by up to 2.2e-15 relative and z and x
# by up to 1.3e-15.
CENTRING_TOL = 1e-14


@pytest.fixture(scope="module")
def december(artifact) -> Path:
    return artifact("richards_extension_dec06")


@pytest.fixture(scope="module")
def concept(december) -> dict[int, str]:
    """Concept ID by historical label index."""
    p = read_csv(december / "predictions/heldout_predictions.csv")
    return dict(zip(p["label_idx"], p["label_key"].str.lower(), strict=False))


@pytest.fixture(scope="module")
def out(train_fit) -> dict[str, Path]:
    """The folders `chexscale fit --checkpoints train` wrote, by model."""
    return {model: train_fit(model) for model in DECEMBER}


def by_curve(table: pd.DataFrame, concept: dict[int, str]) -> pd.DataFrame:
    return table.assign(concept=table["label_idx"].map(concept)).set_index(["format", "concept"])


def test_the_split_is_decembers(artifact, out) -> None:
    path = artifact("richards_configs_dec06") / "extension_heldout/extension_config.json"
    split = json.loads(path.read_text())["split"]
    assert tuple(split["test_rungs"]) == select.HELD_OUT
    for folder in out.values():
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["held_out_rungs"] == split["test_rungs"]


def test_the_pooled_fit_is_decembers_comparator(out, december, concept) -> None:
    ref = by_curve(read_csv(december / "fit_comparator/parameters.csv"), concept)
    got = RICHARDS_PARAMETERS.validate(read_csv(out["richards_pooled"] / "parameters.csv"))
    assert len(got) == len(ref) == 20
    for f in got.itertuples():
        r = ref.loc[(f.format, f.concept)]
        mine, want = params(f._asdict()), params(r)
        assert f.n_obs == r["n_train"]
        assert curve_diff(mine, want, (f.x_min, f.x_max)) <= DEC_CURVE_ATOL
        for p in R.PARAMS:
            assert mine[p] == pytest.approx(want[p], rel=DEC_PARAM_RTOL)
        assert f.objective == pytest.approx(r["train_objective"], rel=DEC_OBJECTIVE_RTOL)
        assert flags(f.bound_flags) == flags(r["bound_flags"])
        assert f.selected_start == r["selected_attempt"]


def test_the_extension_is_decembers(out, december, concept) -> None:
    ref = by_curve(read_csv(december / "fit_extension/parameters.csv"), concept)
    centring = by_curve(read_csv(december / "split/centering_bounds.csv"), concept)
    saturated = by_curve(read_csv(december / "diagnostics/extension_diagnostics.csv"), concept)
    got = EXTENSION_PARAMETERS.validate(read_csv(out["richards_extension"] / "parameters.csv"))
    assert len(got) == len(ref) == 20
    settings = E.Settings()
    for f in got.itertuples():
        r, c = ref.loc[(f.format, f.concept)], centring.loc[(f.format, f.concept)]
        assert f.U_ref == pytest.approx(c["U_ref"], rel=CENTRING_TOL, abs=0)
        ranges = [c[k] for k in ("z_lo", "z_hi", "x_train_min", "x_train_max")]
        assert [f.z_lo, f.z_hi, f.x_min, f.x_max] == pytest.approx(ranges, abs=CENTRING_TOL)
        assert (f.n_obs, f.branch, f.n_valid_starts) == (r["n_train"], r["branch"], r["n_valid"])
        assert f.objective == pytest.approx(r["train_objective"], rel=EXT_OBJECTIVE_RTOL)
        assert f.saturated == saturated.loc[(f.format, f.concept), "plateau_saturated"]

        names = E.INTERIOR if f.branch == "interior" else E.CEILING
        nat = {p: getattr(f, p) for p in E.PARAMS}
        mine = E.from_natural(nat, f.branch, E.Centring(f.U_ref, f.z_lo, f.z_hi))
        want = np.array([r[f"ep_{n}"] for n in names])
        kept = slice(2, None) if f.saturated else slice(None)  # u is not determined
        np.testing.assert_allclose(mine[kept], want[kept], rtol=0, atol=EXT_PARAM_ATOL)
        lower, upper = E.bounds(f.branch, np.array([f.x_min, f.x_max]), settings)
        mask = np.array(r["active_mask"].split(";"), dtype=int)
        decembers = engine.bound_flags(names, want, lower, upper, mask, settings.bound_rtol)
        assert flags(f.bound_flags) == ";".join(decembers)


def test_the_extension_fits_decembers_training_points(out, december, concept) -> None:
    keys = read_csv(december / "split/train_observations.csv")[["obs_key", "checkpoint_id"]]
    ref = read_csv(december / "fit_extension/train_predictions.csv")
    ref = ref.merge(keys, on="obs_key", validate="1:1")
    ref["concept"] = ref["label_idx"].map(concept)
    got = PREDICTIONS.validate(read_csv(out["richards_extension"] / "predictions.csv"))
    m = got.merge(ref, on=["checkpoint_id", "concept"], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 3340
    assert (m["value"] == m["auroc_obs"]).all()
    np.testing.assert_allclose(m["fitted"], m["mu"], rtol=0, atol=EXT_CURVE_ATOL)


@pytest.mark.parametrize("model", DECEMBER)
def test_heldout_predictions_are_decembers(out, december, model) -> None:
    ref = read_csv(december / "predictions/heldout_predictions.csv")
    ref = ref.merge(read_csv(december / "split/test_outcomes.csv"), on="obs_key")
    ref["concept"] = ref["label_key"].str.lower()
    got = HELDOUT.validate(read_csv(out[model] / "heldout.csv"))
    m = got.merge(ref, on=["checkpoint_id", "concept"], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 1280
    assert (m["format"] == m["format_dec"]).all()
    assert (m["rung"] == m["rung_dec"]).all()
    assert (m["U"] == m["U_ir"]).all()
    assert (m["P"] == m["P_fit"]).all()
    assert (m["value"] == m["auroc_obs"]).all()
    mu = m[f"mu_{DECEMBER[model]}"]
    np.testing.assert_allclose(m["fitted"], mu, rtol=0, atol=CURVE_ATOL[model])
    for flag in FLAGS:
        assert (m[flag] == m[f"{flag}_dec"]).all(), flag
    assert (~m["in_joint_hull"]).sum() == 2  # the only held-out points outside the training hull


def december_cells(december: Path, concept: dict[int, str], model: str) -> pd.DataFrame:
    c = read_csv(december / "scores/cell_metrics.csv")
    c = c[c["model"] == DECEMBER[model]]
    return pd.DataFrame(
        {"format": c["format"], "concept": c["label_idx"].map(concept), "rung": c["rung"]}
        | {"n": c["n"], "rmse": c["rmse"]}
    )


@pytest.mark.parametrize("model", DECEMBER)
def test_cells_are_decembers(out, december, concept, model) -> None:
    ref = december_cells(december, concept, model)
    got = CELLS.validate(read_csv(out[model] / "cells.csv"))
    m = got.merge(ref, on=["format", "concept", "rung"], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 60
    assert (m["n"] == m["n_dec"]).all()
    np.testing.assert_allclose(m["rmse"], m["rmse_dec"], rtol=0, atol=CURVE_ATOL[model])


@pytest.mark.parametrize("model", DECEMBER)
def test_macro_rmse(out, december, concept, model) -> None:
    """December averaged all 10 concepts (0.0434 for the comparator and 0.0433 for the extension,
    in the impression format); the default is the published 9."""
    atol = CURVE_ATOL[model]
    cells = CELLS.validate(read_csv(out[model] / "cells.csv"))
    ten = heldout.macro_rmse(cells, sorted(set(concept.values())))
    ref = read_csv(december / "scores/summary_metrics.csv")
    ref = ref[ref["model"] == DECEMBER[model]].set_index("format")
    assert list(ten["n_cells"]) == [30, 30]
    for r in ten.itertuples():
        assert r.macro_rmse == pytest.approx(ref.loc[r.format, "macro_rmse"], abs=atol)

    nine = MACRO_RMSE.validate(read_csv(out[model] / "macro_rmse.csv"))
    want = heldout.macro_rmse(december_cells(december, concept, model))
    assert list(nine["n_cells"]) == [27, 27]
    np.testing.assert_allclose(nine["macro_rmse"], want["macro_rmse"], rtol=0, atol=atol)


def test_the_extension_figure_shows_decembers_inputs(out, december, concept, artifact) -> None:
    """The paper's held-out extension figure, rebuilt from its own inputs: the held-out
    checkpoints, each held-out rung's curve from December's parameter functions, the notes from
    its predictions and the real AUROC of its pooled fit."""
    recipe = load_recipes(cli.REPO / cli.RECIPES)["extension_heldout"]
    figure = plotting.extension
    folder = out["richards_extension"]
    shown = figure.panels(*(read_csv(folder / name) for name in figure.TABLES), recipe)
    assert shown.title == (
        "Extended Richards Curve Predictions for Held-Out Runs on 50%, 6.25% and 0.78% "
        "Training Datasets"
    )
    assert shown.held_out == select.HELD_OUT
    assert shown.rungs == tuple(range(11))

    def impression(path: str, root: Path = december) -> pd.DataFrame:
        return by_curve(read_csv(root / path), concept).loc["impression"]

    scored = impression("scores/heldout_scored.csv")
    functions = impression("grids/parameter_functions.csv")
    fits = impression("fit_extension/parameters.csv")
    landmarks = impression("fit/parameters_landmarks.csv", artifact("richards_pooled_dec06"))
    assert [p.concept for p in shown.panels] == list(select.PUBLISHED)
    for panel in shown.panels:
        d = scored.loc[panel.concept]
        assert sorted(zip(panel.rung, panel.P, panel.auroc, strict=True)) == sorted(
            zip(d["rung"], d["P_fit"], d["auroc_obs"], strict=True)
        )
        res = d["auroc_obs"] - d["mu_extension"]
        r2 = 1 - (res**2).sum() / ((d["auroc_obs"] - d["auroc_obs"].mean()) ** 2).sum()
        rmse = np.sqrt((res**2).mean())
        assert panel.r2 == pytest.approx(r2, abs=10 * EXT_CURVE_ATOL)
        assert panel.rmse == pytest.approx(rmse, abs=EXT_CURVE_ATOL)
        # The closest rounding boundary is 2.7e-5 away (the pneumonia RMSE).
        assert panel.note == f"Held-out $R^2$ {r2:.2f} · RMSE {rmse:.3f}"
        f, nu = functions.loc[panel.concept].set_index("rung"), fits.loc[panel.concept, "nu"]
        for c in panel.curves:
            H, k, x0 = (f.loc[c.rung, q] for q in ("ext_H", "ext_k", "ext_x0"))
            x = np.log10(d.loc[d["rung"] == c.rung, "P_fit"].to_numpy(dtype=np.float64))
            ends = np.log10(c.fit[0][[0, -1]])
            np.testing.assert_allclose(ends, [x.min(), x.max()], rtol=0, atol=1e-12)
            for P, y in (c.fit, *c.extrapolated):
                want = R.curve(np.log10(P), H, k, x0, nu)
                np.testing.assert_allclose(y, want, rtol=0, atol=EXT_CURVE_ATOL)
        lm = landmarks.loc[panel.concept]
        columns = ["real_reference_auroc", "real_reference_ci_lo", "real_reference_ci_hi"]
        assert panel.reference == tuple(lm[columns])
