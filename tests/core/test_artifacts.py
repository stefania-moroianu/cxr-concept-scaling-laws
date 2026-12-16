from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chexscale.core.artifacts import (
    CELLS,
    CHECKPOINT_OBSERVATIONS,
    EXPOSURE,
    HELDOUT,
    MACRO_RMSE,
    PREDICTIONS,
    REFERENCE,
    RICHARDS_PARAMETERS,
    RUN_OBSERVATIONS,
    Contract,
    ContractError,
)
from chexscale.core.io import read_csv

PANEL = {"concept": "cardiomegaly", "metric": "auroc_panel", "encoder": "panel", "group": "all"}


def run_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"checkpoint_id": ["k00/step_94", "k00/step_94", "k01/step_94"], "seed": [11, 12, 11]}
        | PANEL
        | {"value": [0.60, 0.1 + 0.2, 1 / 3]}
    )


def checkpoint_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"checkpoint_id": ["k00/step_94", "k01/step_94"]}
        | PANEL
        | {
            "value": [0.45, 1 / 3],
            "value_sd": [np.std([0.60, 0.30], ddof=1), np.nan],
            "value_min": [0.30, 1 / 3],
            "value_max": [0.60, 1 / 3],
            "n_seeds": [2, 1],
        }
    )


def exposure_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "checkpoint_id": ["k00/step_94", "k00/step_94", "k01/step_94"],
            "concept": ["cardiomegaly", "edema", "cardiomegaly"],
            "format": ["impression"] * 3,
            "rung": [0, 0, 1],
            "step": [94, 94, 94],
            "U": [1000, 8, 2003],
            "epoch": [0.25, 0.25, 0.125],
            "P": [250, 2, 250],  # 2003 * 0.125 = 250.375
        }
    )


def reference_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"concept": ["cardiomegaly", "edema"], "metric": "auroc_panel", "encoder": "panel"}
        | {"group": "all", "value": [0.86, 0.85], "ci_lo": [0.83, np.nan], "ci_hi": [0.89, np.nan]}
    )


def parameters_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "format": ["impression", "keyword"],
            "concept": ["cardiomegaly"] * 2,
            "n_obs": [231, 231],
            "x_min": [2.1, 2.1],
            "x_max": [6.3, 6.3],
            "H": [0.92, 1.0],
            "k": [1.7, 2.2],
            "x0": [4.1, 3.9],
            "nu": [0.5, 3.0],
            "objective": [0.01, 0.02],
            "rmse": [0.03, 0.04],
            "r2": [0.95, 0.9],
            "bound_flags": ["nu_lower;H_upper", np.nan],
            "selected_start": [17, 3],
            "n_valid_starts": [136, 135],
            "reference": [0.86, np.nan],
            "reference_ci_lo": [0.83, np.nan],
            "reference_ci_hi": [0.89, np.nan],
            "crossing_status": ["within_support", "reference_unavailable"],
            "x_cross": [5.2, np.nan],
        }
    )


def predictions_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"format": "impression", "concept": "cardiomegaly"}
        | {"checkpoint_id": ["k00/step_94", "k01/step_94"], "rung": [0, 1], "U": [2000, 1000]}
        | {"P": [250, 0]}
        | {"value": [0.6, 1 / 3], "fitted": [0.58, 0.5]}
    )


def heldout_table() -> pd.DataFrame:
    return predictions_table().assign(
        P=[250, 125], in_U_range=[True, False], in_P_range=[True, True], in_joint_hull=False
    )


def cells_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"format": "impression", "concept": ["cardiomegaly", "edema"], "rung": [1, 1]}
        | {"n": [25, 20], "rmse": [0.031, 0.053]}
    )


def macro_rmse_table() -> pd.DataFrame:
    return pd.DataFrame(
        {"format": ["impression", "keyword"], "n_cells": [27, 27], "macro_rmse": [0.043, 0.052]}
    )


TABLES: list[tuple[Contract, Callable[[], pd.DataFrame]]] = [
    (RUN_OBSERVATIONS, run_table),
    (CHECKPOINT_OBSERVATIONS, checkpoint_table),
    (EXPOSURE, exposure_table),
    (REFERENCE, reference_table),
    (RICHARDS_PARAMETERS, parameters_table),
    (PREDICTIONS, predictions_table),
    (HELDOUT, heldout_table),
    (CELLS, cells_table),
    (MACRO_RMSE, macro_rmse_table),
]
IDS = [c.name for c, _ in TABLES]


@pytest.mark.parametrize(("contract", "make"), TABLES, ids=IDS)
def test_good_table_passes_unchanged(contract: Contract, make) -> None:
    table = make()
    shuffled = table[table.columns[::-1]]
    out = contract.validate(shuffled)
    assert list(out.columns) == contract.names
    pd.testing.assert_frame_equal(out, table)
    pd.testing.assert_frame_equal(shuffled, table[table.columns[::-1]])  # input untouched


@pytest.mark.parametrize(("contract", "make"), TABLES, ids=IDS)
def test_csv_round_trip_is_exact(contract: Contract, make, tmp_path: Path) -> None:
    make().to_csv(tmp_path / "t.csv", index=False)
    pd.testing.assert_frame_equal(contract.validate(read_csv(tmp_path / "t.csv")), make())


def test_integer_values_are_accepted_as_floats() -> None:
    t = run_table().assign(value=[1, 0, 1])
    assert RUN_OBSERVATIONS.validate(t)["value"].dtype == np.float64


def test_missing_column_is_named() -> None:
    with pytest.raises(ContractError, match=r"checkpoint_observations: missing .*'n_seeds'"):
        CHECKPOINT_OBSERVATIONS.validate(checkpoint_table().drop(columns="n_seeds"))


def test_unexpected_column_is_named() -> None:
    with pytest.raises(ContractError, match=r"run_observations: unexpected .*'unit_tag'"):
        RUN_OBSERVATIONS.validate(run_table().assign(unit_tag="x"))


def test_repeated_column_is_named() -> None:
    t = pd.concat([run_table(), run_table()[["value"]]], axis=1)
    with pytest.raises(ContractError, match=r"run_observations: repeated column\(s\) \['value'\]"):
        RUN_OBSERVATIONS.validate(t)


def test_infinite_value_is_refused() -> None:
    with pytest.raises(ContractError, match="column 'value': infinite"):
        RUN_OBSERVATIONS.validate(run_table().assign(value=[0.5, np.inf, 0.5]))


def test_empty_optional_column_is_float() -> None:
    t = checkpoint_table().iloc[[1]].assign(value_sd=[None])
    assert CHECKPOINT_OBSERVATIONS.validate(t)["value_sd"].dtype == np.float64


def test_empty_optional_text_column_survives_csv(tmp_path: Path) -> None:
    t = parameters_table().assign(bound_flags=None)
    t.to_csv(tmp_path / "t.csv", index=False)  # an all-empty column reads back as float
    out = RICHARDS_PARAMETERS.validate(read_csv(tmp_path / "t.csv"))
    pd.testing.assert_frame_equal(out, RICHARDS_PARAMETERS.validate(t), check_exact=True)
    assert out["bound_flags"].isna().all()


def test_text_columns_get_one_dtype() -> None:
    want = RUN_OBSERVATIONS.validate(run_table())
    for concept in (pd.Categorical(["cardiomegaly"] * 3), np.array(["cardiomegaly"] * 3, object)):
        got = RUN_OBSERVATIONS.validate(run_table().assign(concept=concept))
        pd.testing.assert_frame_equal(got, want, check_exact=True)


@pytest.mark.parametrize(("contract", "make"), TABLES, ids=IDS)
def test_empty_table_validates(contract: Contract, make, tmp_path: Path) -> None:
    want = contract.validate(make()).dtypes
    make().iloc[:0].to_csv(tmp_path / "t.csv", index=False)  # header only: every column is object
    for empty in (make().iloc[:0], read_csv(tmp_path / "t.csv")):
        pd.testing.assert_series_equal(contract.validate(empty).dtypes, want)


def test_integers_that_would_change_are_refused() -> None:
    seeds = np.array([2**63 + 5, 12, 11], dtype=np.uint64)
    with pytest.raises(ContractError, match="'seed': value"):
        RUN_OBSERVATIONS.validate(run_table().assign(seed=seeds))
    with pytest.raises(ContractError, match="'value': integer value"):
        RUN_OBSERVATIONS.validate(run_table().assign(value=[2**53 + 1, 0, 1]))


def test_run_table_is_not_a_checkpoint_table() -> None:
    with pytest.raises(ContractError, match="missing column"):
        CHECKPOINT_OBSERVATIONS.validate(run_table())


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("step", ["375.0", "94", "94"], "column 'step': expected int"),
        ("step", [94.0, 94.0, 94.0], "column 'step': expected int"),
        ("rung", [True, True, False], "column 'rung': expected int"),
        ("U", [1000, None, 2003], "column 'U': 1 missing value"),
        ("concept", [1, 2, 3], "column 'concept': expected strings"),
        ("concept", ["Cardiomegaly", "edema", "Cardiomegaly"], "'Cardiomegaly'"),
    ],
)
def test_bad_values_are_named(column: str, values: list, message: str) -> None:
    with pytest.raises(ContractError, match=f"exposure: .*{message}"):
        EXPOSURE.validate(exposure_table().assign(**{column: values}))


@pytest.mark.parametrize("values", [[1, 0], ["True", "False"], [True, None]])
def test_flags_must_be_bools(values: list) -> None:
    with pytest.raises(ContractError, match="heldout: column 'in_P_range': "):
        HELDOUT.validate(heldout_table().assign(in_P_range=values))


def test_duplicate_key_is_refused() -> None:
    t = run_table().assign(seed=11)
    with pytest.raises(ContractError, match="rows share a key"):
        RUN_OBSERVATIONS.validate(t)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"n_seeds": [2, 0]}, "'n_seeds': values below 1"),
        ({"value_sd": [0.2, 0.0]}, "'value_sd': must be missing exactly"),
        ({"value_sd": [np.nan, np.nan]}, "'value_sd': must be missing exactly"),
        ({"value_max": [0.60, 0.5]}, "must equal 'value' where n_seeds == 1"),
        ({"value_min": [0.70, 1 / 3]}, "min above max"),
        ({"value": [0.70, 1 / 3]}, r"'value': outside \[value_min, value_max\]"),
        ({"value_sd": [-0.2, np.nan]}, "'value_sd': negative"),
    ],
)
def test_replicate_summary_is_consistent(changes: dict, message: str) -> None:
    with pytest.raises(ContractError, match=message):
        CHECKPOINT_OBSERVATIONS.validate(checkpoint_table().assign(**changes))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"U": [1000, 0, 2003], "P": [250, 0, 250]}, "'U': values below 1"),
        ({"epoch": [-0.25, -0.25, 0.125], "P": [-250, -2, 250]}, "'epoch': negative"),
        ({"P": [250, 2, 251]}, r"'P': must equal round\(U \* epoch\)"),
        ({"U": [1000, 1, 2003], "P": [250, 0, 250]}, "'P': U \\* epoch > 0 rounds to 0"),
        ({"rung": [0, 1, 1]}, r"\['rung'\]: differ between rows of one checkpoint"),
    ],
)
def test_exposure_is_consistent(changes: dict, message: str) -> None:
    with pytest.raises(ContractError, match=message):
        EXPOSURE.validate(exposure_table().assign(**changes))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"ci_lo": [0.90, np.nan]}, "lower bound above upper bound"),
        ({"ci_hi": [np.nan, np.nan]}, "one is missing without the other"),
    ],
)
def test_reference_interval_is_consistent(changes: dict, message: str) -> None:
    with pytest.raises(ContractError, match=f"reference: .*{message}"):
        REFERENCE.validate(reference_table().assign(**changes))


def test_epoch_zero_is_zero_exposure() -> None:
    t = exposure_table().assign(epoch=[0.0, 0.0, 0.125], P=[0, 0, 250])
    assert (EXPOSURE.validate(t)["P"] == [0, 0, 250]).all()


def test_exposure_checkpoints_are_one_per_rung_and_step() -> None:
    t = exposure_table()
    extra = t.iloc[[0]].assign(checkpoint_id="k00_resumed/step_94")
    with pytest.raises(ContractError, match="several checkpoints share one format, rung and step"):
        EXPOSURE.validate(pd.concat([t, extra]))


def test_exposure_U_is_fixed_per_rung_and_concept() -> None:
    t = exposure_table()
    later = t.iloc[[0]].assign(checkpoint_id="k00/step_188", step=188, epoch=0.5, U=999, P=500)
    with pytest.raises(ContractError, match="'U': differs between checkpoints of one rung"):
        EXPOSURE.validate(pd.concat([t, later]))
