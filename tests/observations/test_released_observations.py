"""The released observation tables against the frozen inputs of the December fits.

Needs the `observations`, `richards_pooled_dec06`, `panel_real_reference_test`, `kid_dec06`,
`coverage_dec06` and `vendi_sigmoid_dec08` artifacts in locations.yaml.
"""

from __future__ import annotations

import numpy as np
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
JOIN = ["checkpoint_id", "concept"]
SERIES_KEY = ["metric", "encoder", "group"]
# The reference metric of each observed one; for the Vendi ratio, the real Vendi it divides by.
REFERENCE_OF = {
    "auroc_panel": "auroc_panel",
    "kid": "kid",
    "coverage": "coverage",
    "vendi_ratio": "vendi",
}
SERIES = [("auroc_panel", "panel", "all")] + [
    (m, e, g)
    for m in ("kid", "coverage", "vendi_ratio")
    for e in ("biovilt", "chexzero")
    for g in ("pos", "neg")
]
NULL_BAND = ("realreal_null_median_m", "realreal_null_lo", "realreal_null_hi")
# Each distributional metric's December fit: its artifact, its frozen table, and that table's
# columns of the checkpoint value, the seeds' values (in the order of `seeds`) and the reference.
DECEMBER = {
    "kid": ("kid_dec06", "frozen_kid_observations", "kid_obs", "kid_seed_values", NULL_BAND),
    "coverage": (
        "coverage_dec06",
        "frozen_coverage_observations",
        "coverage",
        "cov_seed_values",
        NULL_BAND,
    ),
    "vendi_ratio": (
        "vendi_sigmoid_dec08",
        "frozen_vendi_observations",
        "vendi_ratio",
        "vendi_ratio_seed_values",
        ("vendi_real_m", None, None),
    ),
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
    got = tables["exposure"].merge(auroc, on=JOIN, how="outer", indicator=True)
    assert (got.pop("_merge") == "both").all()  # every exposure row has an observation and back
    got = got[want.columns].sort_values(JOIN, ignore_index=True)
    want = want.sort_values(JOIN, ignore_index=True)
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


def test_every_series_covers_every_exposed_checkpoint(tables) -> None:
    exposed = tables["exposure"][JOIN].sort_values(JOIN, ignore_index=True)
    series = tables["checkpoint_observations"].groupby(SERIES_KEY)
    assert sorted(series.groups) == sorted(SERIES)
    for name, rows in series:
        got = rows[JOIN].sort_values(JOIN, ignore_index=True)
        pd.testing.assert_frame_equal(got, exposed, obj=str(name))
    references = tables["reference"].groupby(SERIES_KEY)
    assert sorted(references.groups) == sorted((REFERENCE_OF[m], e, g) for m, e, g in SERIES)
    for name, rows in references:
        assert sorted(rows["concept"]) == sorted(exposed["concept"].unique()), name


@pytest.mark.parametrize("metric", DECEMBER)
def test_distributional_tables_equal_the_frozen_december_inputs(metric, tables, artifact) -> None:
    folder, name, value, seed_values, (ref, lo, hi) = DECEMBER[metric]
    frozen = read_csv(artifact(folder) / f"frozen/{name}.csv")
    frozen["concept"] = frozen["label_key"].str.lower()
    if "encoder" not in frozen:  # fitted on BioViL-T only
        frozen["encoder"] = "biovilt"
    key = [*JOIN, "encoder", "group"]
    want = pd.DataFrame(
        {k: frozen[k] for k in key}
        | {"U": frozen["U_ir"], "P": frozen["P_fit"], "value": frozen[value]}
        | {"n_seeds": frozen["n_seeds"], "reference": frozen[ref]}
        | {"ci_lo": frozen[lo] if lo else np.nan, "ci_hi": frozen[hi] if hi else np.nan}
    )
    encoders = frozen["encoder"].unique()
    obs = tables["checkpoint_observations"]
    obs = obs[(obs["metric"] == metric) & obs["encoder"].isin(encoders)]
    references = tables["reference"]
    references = references[references["metric"] == REFERENCE_OF[metric]]
    references = references.drop(columns="metric").rename(columns={"value": "reference"})
    got = obs.merge(tables["exposure"], on=JOIN, validate="many_to_one")
    got = got.merge(references, on=["concept", "encoder", "group"], validate="many_to_one")
    pd.testing.assert_frame_equal(
        got[want.columns].sort_values(key, ignore_index=True),
        want.sort_values(key, ignore_index=True),
        check_exact=True,
    )

    seeds = frozen.assign(
        seed=frozen["seeds"].str.split("|"), value=frozen[seed_values].str.split(";")
    ).explode(["seed", "value"])
    want = seeds[key].assign(seed=seeds["seed"].map(int), value=seeds["value"].map(float))
    run = tables["run_observations"]
    got = run[(run["metric"] == metric) & run["encoder"].isin(encoders)][want.columns]
    pd.testing.assert_frame_equal(
        got.sort_values([*key, "seed"], ignore_index=True),
        want.sort_values([*key, "seed"], ignore_index=True),
        check_exact=True,
    )
