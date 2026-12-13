"""The released observation tables against the frozen inputs of the December fits.

Needs the `observations`, `richards_pooled_dec06` and `panel_real_reference_test` artifacts in
locations.yaml.
"""

from __future__ import annotations

import pandas as pd
import pytest

from chexscale.core.artifacts import (
    CHECKPOINT_OBSERVATIONS,
    EXPOSURE,
    REFERENCE,
    RUN_OBSERVATIONS,
)
from chexscale.core.io import read_csv
from chexscale.observations import KEY, aggregate

pytestmark = pytest.mark.release

# frozen_observations.csv column -> released column
FROZEN = {
    "checkpoint_id": "checkpoint_id",
    "concept": "concept",
    "format": "format",
    "rung": "rung",
    "step": "step",
    "U_ir": "U",
    "epoch_recorded": "epoch",
    "P_fit": "P",
    "auroc_obs": "value",
    "auroc_seed_sd": "value_sd",
    "auroc_seed_min": "value_min",
    "auroc_seed_max": "value_max",
    "n_seeds": "n_seeds",
}


@pytest.fixture(scope="module")
def tables(artifact) -> dict[str, pd.DataFrame]:
    folder = artifact("observations")
    return {
        c.name: c.validate(read_csv(folder / f"{c.name}.csv"))
        for c in (RUN_OBSERVATIONS, CHECKPOINT_OBSERVATIONS, EXPOSURE, REFERENCE)
    }


def test_checkpoint_table_is_the_seed_average(tables) -> None:
    got = aggregate(tables["run_observations"])
    want = tables["checkpoint_observations"].sort_values(KEY, ignore_index=True)
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_tables_equal_the_frozen_december_inputs(tables, artifact) -> None:
    frozen = read_csv(artifact("richards_pooled_dec06") / "frozen/frozen_observations.csv")
    frozen = frozen[frozen["included"]].assign(concept=frozen["label_key"].str.lower())
    want = frozen[list(FROZEN)].rename(columns=FROZEN)
    auroc = tables["checkpoint_observations"].query("metric == 'auroc_panel'")
    key = ["checkpoint_id", "concept"]
    got = tables["exposure"].merge(auroc, on=key, how="outer", indicator=True)
    assert (got.pop("_merge") == "both").all()  # every exposure row has an observation and back
    got = got[want.columns].sort_values(key, ignore_index=True)
    want = want.sort_values(key, ignore_index=True)
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_reference_is_the_real_test_panel_auroc(tables, artifact) -> None:
    real = read_csv(artifact("panel_real_reference_test") / "panel_real_test.csv")
    want = pd.DataFrame(
        {"concept": real["label_name"].str.lower(), "value": real["auroc_panel"]}
        | {"ci_lo": real["auroc_panel_ci_lo"], "ci_hi": real["auroc_panel_ci_hi"]}
    )
    panel = "metric == 'auroc_panel' and encoder == 'panel' and group == 'all'"
    got = tables["reference"].query(panel)[want.columns]
    pd.testing.assert_frame_equal(
        got.sort_values("concept", ignore_index=True),
        want.sort_values("concept", ignore_index=True),
        check_exact=True,
    )
    assert set(got["concept"]) == set(tables["checkpoint_observations"]["concept"])
