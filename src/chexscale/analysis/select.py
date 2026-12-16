"""Selections: which checkpoints a fit uses, and which concepts a score covers."""

from __future__ import annotations

import pandas as pd

from chexscale.core.artifacts import CHECKPOINT_OBSERVATIONS, EXPOSURE

CHECKPOINTS = ("all", "matched", "train")
HELD_OUT = (1, 4, 7)  # the rungs `train` leaves out of the fit, to predict and score
# The concepts the paper reports, in its panel order. Lung collapse is fitted but not reported.
PUBLISHED = (
    "no_finding",
    "simple_pleural_effusion",
    "atelectasis",
    "cardiomegaly",
    "edema",
    "simple_pneumothorax",
    "pulmonary_congestion",
    "pneumonia",
    "emphysema",
)
JOIN = ["checkpoint_id", "concept"]
TWIN = ["rung", "step", "concept"]


def _observed(obs: pd.DataFrame, exp: pd.DataFrame) -> pd.DataFrame:
    """The observation rows of the exposure rows' checkpoints and concepts."""
    return obs[pd.MultiIndex.from_frame(obs[JOIN]).isin(pd.MultiIndex.from_frame(exp[JOIN]))]


def matched(
    observations: pd.DataFrame, exposure: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The observation and exposure rows at the rungs, steps and concepts every format reached.

    Formats are then compared on the same checkpoints: a format trained for more steps keeps only
    the steps the others share. Twins must have the same U, epoch and P: the same rung's images at
    the same step. Anything else is a different checkpoint under the same key, and is refused.
    """
    exp = EXPOSURE.validate(exposure)
    exp = exp[exp.groupby(TWIN)["format"].transform("nunique") == exp["format"].nunique()]
    differ = exp.groupby(TWIN)[["U", "epoch", "P"]].nunique().gt(1).any(axis=1)
    if differ.any():
        rung, step, concept = differ[differ].index[0]
        raise ValueError(
            f"{int(differ.sum())} matched checkpoint(s) differ in U, epoch or P between formats, "
            f"e.g. rung {rung}, step {step}, {concept}"
        )
    return _observed(CHECKPOINT_OBSERVATIONS.validate(observations), exp), exp


def split(
    observations: pd.DataFrame, exposure: pd.DataFrame, held_out: tuple[int, ...] = HELD_OUT
) -> tuple[tuple[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]:
    """(observations, exposure) of the training rungs, then of the held-out rungs. A rung is on
    one side whole: every checkpoint, concept and format of it."""
    obs, exp = CHECKPOINT_OBSERVATIONS.validate(observations), EXPOSURE.validate(exposure)
    test = exp["rung"].isin(held_out)
    if not test.any():
        raise ValueError(f"no checkpoints at the held-out rungs {list(held_out)}")
    train, test = exp[~test], exp[test]
    return (_observed(obs, train), train), (_observed(obs, test), test)
