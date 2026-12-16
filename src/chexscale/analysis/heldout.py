"""Scores of a fit on rungs it was not fitted to (`chexscale fit --checkpoints train`)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

from chexscale.analysis import select
from chexscale.core.artifacts import CELLS, HELDOUT, MACRO_RMSE, PREDICTIONS

HULL_TOL = 1e-12  # points this close to the hull's boundary count as inside


def support(fitted: pd.DataFrame, heldout: pd.DataFrame) -> pd.DataFrame:
    """The held-out predictions, flagged by whether each lies within the fitted observations of
    its format and concept: in their range of log10 U, in their range of log10 P, and in the
    convex hull of their (log10 U, log10 P). Collinear fitted points have no hull; the two ranges
    stand in for it."""
    train, test = PREDICTIONS.validate(fitted), PREDICTIONS.validate(heldout)
    if (train["P"] <= 0).any() or (test["P"] <= 0).any():
        raise ValueError("support needs P > 0: log10 P is undefined at zero exposure")
    flags = []
    for (fmt, concept), d in test.groupby(["format", "concept"], sort=False):
        t = train[(train["format"] == fmt) & (train["concept"] == concept)]
        if t.empty:
            raise ValueError(f"{fmt}/{concept}: no fitted observations")
        tu, tx = np.log10(t["U"].to_numpy(float)), np.log10(t["P"].to_numpy(float))
        u, x = np.log10(d["U"].to_numpy(float)), np.log10(d["P"].to_numpy(float))
        in_u = (u >= tu.min()) & (u <= tu.max())
        in_x = (x >= tx.min()) & (x <= tx.max())
        points = np.column_stack([tu, tx])
        if np.linalg.matrix_rank(points - points.mean(axis=0)) >= 2:
            hull = Delaunay(points).find_simplex(np.column_stack([u, x]), tol=HULL_TOL) >= 0
        else:
            hull = in_u & in_x
        flags.append(
            pd.DataFrame(
                {"in_U_range": in_u, "in_P_range": in_x, "in_joint_hull": hull}, index=d.index
            )
        )
    return HELDOUT.validate(test.join(pd.concat(flags)))


def cells(heldout: pd.DataFrame) -> pd.DataFrame:
    """The held-out error of each format, concept and rung: n observations and their RMSE."""
    h = HELDOUT.validate(heldout)
    squared = (h["value"] - h["fitted"]) ** 2
    g = squared.groupby([h["format"], h["concept"], h["rung"]], sort=True)
    return CELLS.validate(pd.DataFrame({"n": g.size(), "rmse": np.sqrt(g.mean())}).reset_index())


def macro_rmse(cells: pd.DataFrame, concepts: Sequence[str] = select.PUBLISHED) -> pd.DataFrame:
    """Per format, the root mean square of the cell RMSEs over the concepts and every held-out
    rung. Each cell counts once, whatever its number of observations."""
    c = CELLS.validate(cells)
    if c.empty:
        raise ValueError("no held-out cells")
    for fmt, have in c.groupby("format")["concept"].unique().items():
        missing = sorted(set(concepts) - set(have))
        if missing:
            raise ValueError(f"{fmt} has no held-out cells for {missing}")
    c = c[c["concept"].isin(concepts)]
    g = (c["rmse"] ** 2).groupby(c["format"], sort=True)
    out = pd.DataFrame({"n_cells": g.size(), "macro_rmse": np.sqrt(g.mean())}).reset_index()
    return MACRO_RMSE.validate(out)
