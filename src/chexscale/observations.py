"""From run observations (one row per seed) to the checkpoint observations the fits read."""

from __future__ import annotations

import numpy as np
import pandas as pd

from chexscale.core.artifacts import CHECKPOINT_OBSERVATIONS, RUN_OBSERVATIONS

KEY = ["checkpoint_id", "concept", "metric", "encoder", "group"]


def aggregate(run: pd.DataFrame) -> pd.DataFrame:
    """Average each checkpoint's seeds.

    Gives the mean, the standard deviation (ddof=1; missing for one seed), the min, the max and
    `n_seeds`. Seeds are generation replicates of one trained checkpoint, not independent runs.
    Rows are sorted by key, with checkpoint IDs as text: that is not training order.
    """
    run = RUN_OBSERVATIONS.validate(run)
    rows = []
    for key, g in run.groupby(KEY, sort=True):
        v = g["value"].to_numpy()
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
        rows.append((*key, float(np.mean(v)), sd, float(v.min()), float(v.max()), len(v)))
    out = pd.DataFrame(rows, columns=CHECKPOINT_OBSERVATIONS.names)
    return CHECKPOINT_OBSERVATIONS.validate(out)
