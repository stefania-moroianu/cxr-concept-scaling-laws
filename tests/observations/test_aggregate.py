from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chexscale.core.artifacts import ContractError
from chexscale.observations import aggregate


def run(rows: list[tuple]) -> pd.DataFrame:
    cols = ["checkpoint_id", "seed", "concept", "metric", "encoder", "group", "value"]
    return pd.DataFrame(rows, columns=cols)


def test_seeds_are_averaged_per_checkpoint() -> None:
    out = aggregate(
        run(
            [
                ("k01/step_9", 7, "edema", "auroc_panel", "panel", "all", 0.70),
                ("k00/step_9", 5, "edema", "auroc_panel", "panel", "all", 0.60),
                ("k00/step_9", 6, "edema", "auroc_panel", "panel", "all", 0.66),
                ("k00/step_9", 7, "edema", "auroc_panel", "panel", "all", 0.69),
            ]
        )
    )
    assert list(out["checkpoint_id"]) == ["k00/step_9", "k01/step_9"]
    first, second = out.iloc[0], out.iloc[1]
    assert first["value"] == np.mean([0.60, 0.66, 0.69])
    assert first["value_sd"] == np.std([0.60, 0.66, 0.69], ddof=1)
    assert (first["value_min"], first["value_max"], first["n_seeds"]) == (0.60, 0.69, 3)
    assert (second["value"], second["value_min"], second["value_max"]) == (0.70, 0.70, 0.70)
    assert np.isnan(second["value_sd"])
    assert second["n_seeds"] == 1


@pytest.mark.parametrize(
    ("column", "other"),
    [("concept", "cardiomegaly"), ("metric", "kid"), ("encoder", "biovilt"), ("group", "pos")],
)
def test_rows_differing_beyond_the_seed_stay_apart(column: str, other: str) -> None:
    base = ("k00/step_9", 5, "edema", "auroc_panel", "panel", "all", 0.6)
    t = run([base, base]).assign(seed=[5, 6])
    t.loc[1, column] = other
    out = aggregate(t)
    assert len(out) == 2
    assert set(out["n_seeds"]) == {1}


def test_input_must_be_run_observations() -> None:
    t = run([("k00/step_9", 5, "edema", "auroc_panel", "panel", "all", 0.6)])
    with pytest.raises(ContractError, match="run_observations: missing column"):
        aggregate(t.drop(columns="seed"))
