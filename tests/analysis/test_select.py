"""Checkpoint selections, on the synthetic two-format study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chexscale.analysis import select
from chexscale.core.artifacts import ContractError
from tests.analysis.test_pooled import study


def without(obs: pd.DataFrame, exposure: pd.DataFrame, gone: pd.Series):
    """The study without the exposure rows `gone` and their observations."""
    pairs = pd.MultiIndex.from_frame(exposure.loc[gone, select.JOIN])
    return obs[~pd.MultiIndex.from_frame(obs[select.JOIN]).isin(pairs)], exposure[~gone]


def unreached(e: pd.DataFrame) -> pd.Series:
    """Rung 3 past step 1600, and edema at rung 1, step 400."""
    late = (e["rung"] == 3) & (e["step"] > 1600)
    return late | ((e["rung"] == 1) & (e["step"] == 400) & (e["concept"] == "edema"))


def test_formats_that_reached_the_same_checkpoints_keep_them_all() -> None:
    obs, exposure = study()
    got_obs, got_exposure = select.matched(obs, exposure)
    pd.testing.assert_frame_equal(got_obs, obs, check_exact=True)
    pd.testing.assert_frame_equal(got_exposure, exposure, check_exact=True)


def test_only_what_every_format_reached_is_kept() -> None:
    obs, exposure = study()
    obs, exposure = without(obs, exposure, (exposure["format"] == "keyword") & unreached(exposure))
    got_obs, got_exposure = select.matched(obs, exposure)
    want_obs, want_exposure = without(
        obs, exposure, (exposure["format"] == "impression") & unreached(exposure)
    )
    assert len(got_exposure) == 128 - 2 * 7  # 3 steps x 2 concepts + 1, from each format
    pd.testing.assert_frame_equal(got_exposure, want_exposure, check_exact=True)
    pd.testing.assert_frame_equal(got_obs, want_obs, check_exact=True)


def test_twins_must_be_the_same_checkpoint() -> None:
    obs, exposure = study()
    other = (exposure["format"] == "keyword") & (exposure["rung"] == 2)
    other &= exposure["concept"] == "cardiomegaly"
    exposure.loc[other, "U"] += 1  # a different subset under the same rung
    exposure.loc[other, "P"] = np.rint(exposure["U"] * exposure["epoch"]).astype(int)[other]
    with pytest.raises(
        ValueError, match=r"^8 matched checkpoint\(s\) differ .*, e\.g\. rung 2, step 100, cardio"
    ):
        select.matched(obs, exposure)


def test_tables_are_validated() -> None:
    obs, exposure = study()
    with pytest.raises(ContractError, match=r"exposure: missing column\(s\) \['P'\]"):
        select.matched(obs, exposure.drop(columns="P"))
    with pytest.raises(ContractError, match=r"checkpoint_observations: missing column"):
        select.matched(obs.drop(columns="value"), exposure)


def test_split_holds_out_whole_rungs() -> None:
    obs, exposure = study()
    (train_obs, train), (test_obs, test) = select.split(obs, exposure, held_out=(1, 3))
    assert (set(train["rung"]), set(test["rung"])) == ({0, 2}, {1, 3})
    both = pd.concat([train, test]).sort_index()
    pd.testing.assert_frame_equal(both, exposure, check_exact=True)
    for o, e in ((train_obs, train), (test_obs, test)):
        assert sorted(zip(o["checkpoint_id"], o["concept"], strict=True)) == sorted(
            zip(e["checkpoint_id"], e["concept"], strict=True)
        )
    with pytest.raises(ValueError, match=r"^no checkpoints at the held-out rungs \[7\]$"):
        select.split(obs, exposure, held_out=(7,))
