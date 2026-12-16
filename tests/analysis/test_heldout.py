"""Held-out scores: support flags, cells and MacroRMSE, on small hand-made tables."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from chexscale.analysis import heldout


def table(points: list[tuple[int, int]], concept: str = "cardiomegaly", **columns) -> pd.DataFrame:
    """A predictions table with one row per (U, P)."""
    return pd.DataFrame(
        {"format": "impression", "concept": concept}
        | {"checkpoint_id": [f"r{i}/step_{P}" for i, (_, P) in enumerate(points)], "rung": 0}
        | {"U": [U for U, _ in points], "P": [P for _, P in points], "value": 0.6, "fitted": 0.5}
        | columns
    )


# In (log10 U, log10 P) the fitted points span the quadrilateral (2, 1), (2, 3), (3, 3), (3, 5).
FITTED = table([(100, 10), (100, 100), (100, 1000), (1000, 1000), (1000, 10**4), (1000, 10**5)])


def test_support_flags_ranges_and_hull() -> None:
    test = table([(316, 1000), (316, 10), (10, 100), (100, 10)])
    got = heldout.support(FITTED, test)
    pd.testing.assert_frame_equal(got[list(test.columns)], test)
    assert list(got["in_U_range"]) == [True, True, False, True]
    assert list(got["in_P_range"]) == [True, True, True, True]
    # The second is in both ranges but below the hull; the last is its corner.
    assert list(got["in_joint_hull"]) == [True, False, False, True]


def test_collinear_points_use_the_two_ranges() -> None:
    fitted = table([(100, 10), (100, 100), (100, 1000)])
    got = heldout.support(fitted, table([(100, 50), (200, 50), (100, 5000)]))
    assert list(got["in_joint_hull"]) == [True, False, False]


def test_support_refuses_what_it_cannot_place() -> None:
    with pytest.raises(ValueError, match="support needs P > 0"):
        heldout.support(FITTED, table([(316, 0)]))
    with pytest.raises(ValueError, match=r"^impression/edema: no fitted observations$"):
        heldout.support(FITTED, table([(316, 1000)], concept="edema"))


def cells_table(fmt: str = "impression") -> pd.DataFrame:
    return pd.DataFrame(
        {"format": fmt, "concept": ["cardiomegaly"] * 2 + ["edema"] * 2, "rung": [1, 4, 1, 4]}
        | {"n": [25, 1, 20, 3], "rmse": [0.1, 0.3, 0.2, 0.4]}
    )


def test_cells_are_the_rmse_per_format_concept_and_rung() -> None:
    points = [(316, 1000), (316, 2000), (316, 3000), (500, 1000)]
    scored = heldout.support(FITTED, table(points, fitted=[0.4, 0.7, 0.6, 0.5]))
    got = heldout.cells(scored.assign(rung=[1, 1, 1, 4]))
    assert list(got["rung"]) == [1, 4]
    assert list(got["n"]) == [3, 1]
    assert got["rmse"].tolist() == pytest.approx([math.sqrt((0.2**2 + 0.1**2) / 3), 0.1])


def test_macro_rmse_weighs_each_cell_once() -> None:
    cells = pd.concat([cells_table(), cells_table("keyword").assign(rmse=0.5)])
    got = heldout.macro_rmse(cells, ["cardiomegaly", "edema"])
    assert list(got["format"]) == ["impression", "keyword"]
    assert list(got["n_cells"]) == [4, 4]
    assert got["macro_rmse"].tolist() == pytest.approx([math.sqrt(0.075), 0.5])
    one = heldout.macro_rmse(cells, ["cardiomegaly"])
    assert one["macro_rmse"].tolist() == pytest.approx([math.sqrt(0.05), 0.5])


def test_macro_rmse_needs_every_concept() -> None:
    with pytest.raises(ValueError, match=r"^impression has no held-out cells for \['pneumonia'\]$"):
        heldout.macro_rmse(cells_table(), ["cardiomegaly", "pneumonia"])
    with pytest.raises(ValueError, match=r"impression has no held-out cells for \['atelectasis', "):
        heldout.macro_rmse(cells_table())  # the published concepts by default
    with pytest.raises(ValueError, match=r"^no held-out cells$"):
        heldout.macro_rmse(cells_table().iloc[:0])
