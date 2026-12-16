"""Checkpoint selections: which checkpoints a fit uses."""

from __future__ import annotations

import pandas as pd

from chexscale.core.artifacts import CHECKPOINT_OBSERVATIONS, EXPOSURE

CHECKPOINTS = ("all", "matched")
JOIN = ["checkpoint_id", "concept"]
TWIN = ["rung", "step", "concept"]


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
    obs = CHECKPOINT_OBSERVATIONS.validate(observations)
    kept = pd.MultiIndex.from_frame(obs[JOIN]).isin(pd.MultiIndex.from_frame(exp[JOIN]))
    return obs[kept], exp
