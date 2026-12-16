"""Contracts for the tables that pass between stages: columns, keys and invariants.

`Contract.validate` returns the table with its columns in contract order and canonical dtypes, or
raises `ContractError` naming the table and the field. It never changes a value.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api import types

_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*")
_STR = pd.Series(["x"]).dtype  # pandas' default string dtype: object before pandas 3, str from 3
_EXACT_INT = 2**53  # float64 holds every integer up to this magnitude exactly

_Check = Callable[[pd.DataFrame], str | None]


class ContractError(ValueError):
    """A table does not satisfy its contract."""


@dataclass(frozen=True)
class Column:
    name: str
    kind: Literal["str", "int", "float", "bool"]
    nullable: bool = False


@dataclass(frozen=True)
class Contract:
    name: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]
    checks: tuple[_Check, ...] = ()

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.columns]

    def validate(self, table: pd.DataFrame) -> pd.DataFrame:
        repeated = sorted({str(c) for c in table.columns[table.columns.duplicated()]})
        if repeated:
            raise ContractError(f"{self.name}: repeated column(s) {repeated}")
        missing = [n for n in self.names if n not in table.columns]
        if missing:
            raise ContractError(f"{self.name}: missing column(s) {missing}")
        extra = [str(c) for c in table.columns if c not in self.names]
        if extra:
            raise ContractError(f"{self.name}: unexpected column(s) {extra}")
        out = table[self.names].copy()
        for col in self.columns:
            try:
                out[col.name] = _coerce(out[col.name], col)
            except ContractError as e:
                raise ContractError(f"{self.name}: column {col.name!r}: {e}") from None
        dup = out.duplicated(list(self.key), keep=False)
        if dup.any():
            first = out.loc[dup, list(self.key)].iloc[0].to_dict()
            raise ContractError(f"{self.name}: {int(dup.sum())} rows share a key, e.g. {first}")
        for check in self.checks:
            problem = check(out)
            if problem:
                raise ContractError(f"{self.name}: {problem}")
        return out


def _coerce(s: pd.Series, col: Column) -> pd.Series:
    n_null = int(s.isna().sum())
    if n_null and not col.nullable:
        raise ContractError(f"{n_null} missing value(s)")
    if col.kind == "str":
        if not all(isinstance(v, str) for v in s.dropna()):
            raise ContractError(f"expected strings, got dtype {s.dtype}")
        # One dtype and one missing marker (NaN), whether the table was built or read from CSV,
        # where an empty column reads as float.
        s = s.astype(object)
        return s.where(s.notna(), np.nan).astype(_STR)
    if col.kind == "bool":
        if len(s) and not types.is_bool_dtype(s):
            raise ContractError(f"expected bool, got dtype {s.dtype}")
        return s.astype(bool)
    if n_null == len(s):  # an empty table, or e.g. value_sd when every checkpoint has one seed
        return s.astype("int64" if col.kind == "int" else "float64")
    numeric = types.is_integer_dtype(s) or (col.kind == "float" and types.is_float_dtype(s))
    if types.is_bool_dtype(s) or not numeric:
        raise ContractError(f"expected {col.kind}, got dtype {s.dtype}")
    if types.is_unsigned_integer_dtype(s) and (s > np.iinfo(np.int64).max).any():
        raise ContractError("value(s) above the int64 range")
    if (
        col.kind == "float"
        and types.is_integer_dtype(s)
        and ((s > _EXACT_INT) | (s < -_EXACT_INT)).any()
    ):
        raise ContractError("integer value(s) too large to store exactly as float")
    s = s.astype("int64" if col.kind == "int" else "float64")
    if np.isinf(s).any():
        raise ContractError("infinite value(s)")
    return s


def _identifiers(*names: str) -> _Check:
    def check(t: pd.DataFrame) -> str | None:
        for name in names:
            bad = sorted({v for v in t[name] if not _IDENTIFIER.fullmatch(v)})
            if bad:
                return f"column {name!r}: {bad[:3]} are not lower-case identifiers"
        return None

    return check


def _replicates(t: pd.DataFrame) -> str | None:
    n = t["n_seeds"]
    if (n < 1).any():
        return "column 'n_seeds': values below 1"
    single = n == 1
    if (t["value_sd"].notna() == single).any():
        return "column 'value_sd': must be missing exactly where n_seeds == 1"
    same = (t["value"] == t["value_min"]) & (t["value"] == t["value_max"])
    if (single & ~same).any():
        return "columns 'value_min', 'value_max': must equal 'value' where n_seeds == 1"
    if (t["value_min"] > t["value_max"]).any():
        return "columns 'value_min', 'value_max': min above max"
    slack = 1e-12 * np.maximum(1.0, t["value"].abs())  # a mean of equal values can round past them
    if ((t["value"] < t["value_min"] - slack) | (t["value"] > t["value_max"] + slack)).any():
        return "column 'value': outside [value_min, value_max]"
    if (t["value_sd"] < 0).any():
        return "column 'value_sd': negative values"
    return None


def _interval(t: pd.DataFrame) -> str | None:
    lo, hi = t["ci_lo"], t["ci_hi"]
    if (lo.isna() != hi.isna()).any():
        return "columns 'ci_lo', 'ci_hi': one is missing without the other"
    if (lo > hi).any():
        return "columns 'ci_lo', 'ci_hi': lower bound above upper bound"
    return None


def _exposure(t: pd.DataFrame) -> str | None:
    if (t["U"] < 1).any():
        return "column 'U': values below 1"
    if (t["epoch"] < 0).any():
        return "column 'epoch': negative values"
    if (t["P"] != np.rint(t["U"] * t["epoch"])).any():
        return "column 'P': must equal round(U * epoch)"
    if ((t["P"] == 0) & (t["epoch"] > 0)).any():
        return "column 'P': U * epoch > 0 rounds to 0; such a row is not zero exposure"
    per_checkpoint = t.groupby("checkpoint_id")[["format", "rung", "step", "epoch"]].nunique()
    varying = [c for c in per_checkpoint if (per_checkpoint[c] > 1).any()]
    if varying:
        return f"column(s) {varying}: differ between rows of one checkpoint"
    if (t.groupby(["format", "rung", "step"])["checkpoint_id"].nunique() > 1).any():
        return "column 'checkpoint_id': several checkpoints share one format, rung and step"
    if (t.groupby(["format", "rung", "concept"])["U"].nunique() > 1).any():
        return "column 'U': differs between checkpoints of one rung and concept"
    return None


# One row per generation replicate: a checkpoint's metric for one concept, from one seed. `encoder`
# is the image representation the metric is computed in (`panel` for the judge panel) and `group`
# the images it covers (`pos`, `neg` or `all`).
RUN_OBSERVATIONS = Contract(
    name="run_observations",
    columns=(
        Column("checkpoint_id", "str"),
        Column("seed", "int"),
        Column("concept", "str"),
        Column("metric", "str"),
        Column("encoder", "str"),
        Column("group", "str"),
        Column("value", "float"),
    ),
    key=("checkpoint_id", "seed", "concept", "metric", "encoder", "group"),
    checks=(_identifiers("concept", "metric", "encoder", "group"),),
)

# One row per checkpoint: the mean over its seeds. value_sd uses ddof=1 and is missing for one seed.
CHECKPOINT_OBSERVATIONS = Contract(
    name="checkpoint_observations",
    columns=(
        Column("checkpoint_id", "str"),
        Column("concept", "str"),
        Column("metric", "str"),
        Column("encoder", "str"),
        Column("group", "str"),
        Column("value", "float"),
        Column("value_sd", "float", nullable=True),
        Column("value_min", "float"),
        Column("value_max", "float"),
        Column("n_seeds", "int"),
    ),
    key=("checkpoint_id", "concept", "metric", "encoder", "group"),
    checks=(_identifiers("concept", "metric", "encoder", "group"), _replicates),
)

# Training exposure of each concept at each checkpoint: U positive training images of the concept
# in the checkpoint's subset, seen `epoch` times, give P = round(U * epoch) presentations. U is
# fixed per rung and concept (the subset does not change during training), and P = 0 only at
# epoch 0. Each format, rung and step is one checkpoint.
EXPOSURE = Contract(
    name="exposure",
    columns=(
        Column("checkpoint_id", "str"),
        Column("concept", "str"),
        Column("format", "str"),
        Column("rung", "int"),
        Column("step", "int"),
        Column("U", "int"),
        Column("epoch", "float"),
        Column("P", "int"),
    ),
    key=("checkpoint_id", "concept"),
    checks=(_identifiers("concept", "format"), _exposure),
)

# The real-image value of a metric per concept: the level a concept's synthetic curve is compared
# with. ci_lo and ci_hi bound its confidence interval.
REFERENCE = Contract(
    name="reference",
    columns=(
        Column("concept", "str"),
        Column("metric", "str"),
        Column("encoder", "str"),
        Column("group", "str"),
        Column("value", "float"),
        Column("ci_lo", "float", nullable=True),
        Column("ci_hi", "float", nullable=True),
    ),
    key=("concept", "metric", "encoder", "group"),
    checks=(_identifiers("concept", "metric", "encoder", "group"), _interval),
)

# One fitted Richards curve per format and concept. x_min and x_max are the observed log10 P
# range; x_cross is where the curve reaches `reference`, classified by crossing_status.
RICHARDS_PARAMETERS = Contract(
    name="richards_parameters",
    columns=(
        Column("format", "str"),
        Column("concept", "str"),
        Column("n_obs", "int"),
        Column("x_min", "float"),
        Column("x_max", "float"),
        Column("H", "float"),
        Column("k", "float"),
        Column("x0", "float"),
        Column("nu", "float"),
        Column("objective", "float"),
        Column("rmse", "float"),
        Column("r2", "float"),
        Column("bound_flags", "str", nullable=True),
        Column("selected_start", "int"),
        Column("n_valid_starts", "int"),
        Column("reference", "float", nullable=True),
        Column("reference_ci_lo", "float", nullable=True),
        Column("reference_ci_hi", "float", nullable=True),
        Column("crossing_status", "str"),
        Column("x_cross", "float", nullable=True),
    ),
    key=("format", "concept"),
    checks=(_identifiers("format", "concept"),),
)

# A fitted curve's value at observations, usually those it was fitted to.
PREDICTIONS = Contract(
    name="predictions",
    columns=(
        Column("format", "str"),
        Column("concept", "str"),
        Column("checkpoint_id", "str"),
        Column("rung", "int"),
        Column("U", "int"),
        Column("P", "int"),
        Column("value", "float"),
        Column("fitted", "float"),
    ),
    key=("checkpoint_id", "concept"),
    checks=(_identifiers("format", "concept"),),
)

# A fitted curve's value at each observation of the rungs it was not fitted to, and whether the
# observation lies within the fitted ones of its format and concept: in their range of log10 U, in
# their range of log10 P, and in the convex hull of their (log10 U, log10 P).
HELDOUT = Contract(
    name="heldout",
    columns=(
        *PREDICTIONS.columns,
        Column("in_U_range", "bool"),
        Column("in_P_range", "bool"),
        Column("in_joint_hull", "bool"),
    ),
    key=PREDICTIONS.key,
    checks=PREDICTIONS.checks,
)

# The held-out error of each format, concept and held-out rung: n observations and their RMSE.
CELLS = Contract(
    name="cells",
    columns=(
        Column("format", "str"),
        Column("concept", "str"),
        Column("rung", "int"),
        Column("n", "int"),
        Column("rmse", "float"),
    ),
    key=("format", "concept", "rung"),
    checks=(_identifiers("format", "concept"),),
)

# Per format: the root mean square of the cell RMSEs over the scored concepts and held-out rungs.
MACRO_RMSE = Contract(
    name="macro_rmse",
    columns=(Column("format", "str"), Column("n_cells", "int"), Column("macro_rmse", "float")),
    key=("format",),
    checks=(_identifiers("format"),),
)
