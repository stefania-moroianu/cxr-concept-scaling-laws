"""Held-out scores against the December extension analysis in the research-artifacts dataset.

`chexscale fit --checkpoints train` fits the pooled Richards curves on the training rungs and
scores them on the held-out rungs, as the December analysis did for its comparator. Run with
`make test T="-m release"`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chexscale import cli
from chexscale.analysis import heldout, select
from chexscale.analysis.scaling.models import richards as R
from chexscale.core.artifacts import CELLS, HELDOUT, MACRO_RMSE, RICHARDS_PARAMETERS
from chexscale.core.io import read_csv
from tests.analysis.test_richards_historical import (
    DEC_CURVE_ATOL,
    DEC_OBJECTIVE_RTOL,
    DEC_PARAM_RTOL,
    curve_diff,
    flags,
    params,
)
from tests.conftest import LOCATIONS

pytestmark = pytest.mark.release

FLAGS = ["in_U_range", "in_P_range", "in_joint_hull"]
# The December tolerances hold here too: changing the last bit of every observed value moves k and
# nu of these fits by up to 8.1e-7 relative, the curves and held-out predictions by 1.2e-8, the
# objectives by 3.4e-13 relative and MacroRMSE by 1.5e-11, with the same starts and bound flags.


@pytest.fixture(scope="module")
def december(artifact) -> Path:
    return artifact("richards_extension_dec06")


@pytest.fixture(scope="module")
def concept(december) -> dict[int, str]:
    """Concept ID by historical label index."""
    p = read_csv(december / "predictions/heldout_predictions.csv")
    return dict(zip(p["label_idx"], p["label_key"].str.lower(), strict=False))


@pytest.fixture(scope="module")
def out(artifact, tmp_path_factory) -> Path:
    """The folder `chexscale fit --checkpoints train` wrote."""
    artifact("observations")  # fails unless listed
    folder = tmp_path_factory.mktemp("fit_train")
    cmd = ["fit", "--locations", str(LOCATIONS), "--checkpoints", "train", "--out", str(folder)]
    assert cli.main(cmd) == 0
    return folder


def test_the_split_is_decembers(artifact, out) -> None:
    path = artifact("richards_configs_dec06") / "extension_heldout/extension_config.json"
    split = json.loads(path.read_text())["split"]
    assert tuple(split["test_rungs"]) == select.HELD_OUT
    assert json.loads((out / "manifest.json").read_text())["held_out_rungs"] == split["test_rungs"]


def test_the_fit_is_decembers_comparator(out, december, concept) -> None:
    ref = read_csv(december / "fit_comparator/parameters.csv")
    ref = ref.assign(concept=ref["label_idx"].map(concept)).set_index(["format", "concept"])
    got = RICHARDS_PARAMETERS.validate(read_csv(out / "parameters.csv"))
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


def test_heldout_predictions_are_decembers(out, december) -> None:
    ref = read_csv(december / "predictions/heldout_predictions.csv")
    ref = ref.merge(read_csv(december / "split/test_outcomes.csv"), on="obs_key")
    ref["concept"] = ref["label_key"].str.lower()
    got = HELDOUT.validate(read_csv(out / "heldout.csv"))
    m = got.merge(ref, on=["checkpoint_id", "concept"], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 1280
    assert (m["format"] == m["format_dec"]).all()
    assert (m["rung"] == m["rung_dec"]).all()
    assert (m["U"] == m["U_ir"]).all()
    assert (m["P"] == m["P_fit"]).all()
    assert (m["value"] == m["auroc_obs"]).all()
    np.testing.assert_allclose(m["fitted"], m["mu_comparator"], rtol=0, atol=DEC_CURVE_ATOL)
    for flag in FLAGS:
        assert (m[flag] == m[f"{flag}_dec"]).all(), flag
    assert (~m["in_joint_hull"]).sum() == 2  # the only held-out points outside the training hull


def test_cells_are_decembers(out, december, concept) -> None:
    ref = read_csv(december / "scores/cell_metrics.csv")
    ref = ref[ref["model"] == "comparator"].assign(concept=lambda t: t["label_idx"].map(concept))
    got = CELLS.validate(read_csv(out / "cells.csv"))
    m = got.merge(ref, on=["format", "concept", "rung"], suffixes=("", "_dec"), validate="1:1")
    assert len(m) == len(got) == len(ref) == 60
    assert (m["n"] == m["n_dec"]).all()
    np.testing.assert_allclose(m["rmse"], m["rmse_dec"], rtol=0, atol=DEC_CURVE_ATOL)


def test_macro_rmse(out, december, concept) -> None:
    """December averaged all 10 concepts (0.0434 for impression); the default is the published 9."""
    cells = CELLS.validate(read_csv(out / "cells.csv"))
    ten = heldout.macro_rmse(cells, sorted(set(concept.values())))
    ref = read_csv(december / "scores/summary_metrics.csv")
    ref = ref[ref["model"] == "comparator"].set_index("format")
    assert list(ten["n_cells"]) == [30, 30]
    for r in ten.itertuples():
        assert r.macro_rmse == pytest.approx(ref.loc[r.format, "macro_rmse"], abs=DEC_CURVE_ATOL)

    nine = MACRO_RMSE.validate(read_csv(out / "macro_rmse.csv"))
    dec_cells = read_csv(december / "scores/cell_metrics.csv")
    dec_cells = dec_cells[dec_cells["model"] == "comparator"]
    dec_cells = pd.DataFrame(
        {"format": dec_cells["format"], "concept": dec_cells["label_idx"].map(concept)}
        | {"rung": dec_cells["rung"], "n": dec_cells["n"], "rmse": dec_cells["rmse"]}
    )
    want = heldout.macro_rmse(dec_cells)
    assert list(nine["n_cells"]) == [27, 27]
    np.testing.assert_allclose(nine["macro_rmse"], want["macro_rmse"], rtol=0, atol=DEC_CURVE_ATOL)
