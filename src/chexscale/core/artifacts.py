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


def _power_law_branches(t: pd.DataFrame) -> str | None:
    bad = sorted(set(t["branch"]) - {"interior", "zero_floor", "zero_amplitude", "zero_both"})
    if bad:
        return f"column 'branch': {bad[:3]} are not power-law branches"
    listed = t["non_estimable"].fillna("").str.split(";")
    for name in ("alpha_ref", "beta_F", "beta_A", "beta_alpha"):
        if (t[name].isna() != listed.map(lambda names, n=name: n in names)).any():
            return f"column {name!r}: must be missing exactly where non_estimable lists it"
    return None


def _coverage_branches(t: pd.DataFrame) -> str | None:
    bad = sorted(set(t["model"]) - {"extension", "comparator"})
    if bad:
        return f"column 'model': {bad[:3]} are neither extension nor comparator"
    bad = sorted(set(t["branch"]) - {"interior", "ceiling", "zero"})
    if bad:
        return f"column 'branch': {bad[:3]} are not coverage branches"
    H, branch = t["H_ref"], t["branch"]
    inside = (H > 0) & (H < 1)
    if not np.where(branch == "zero", H == 0, np.where(branch == "ceiling", H == 1, inside)).all():
        return "column 'H_ref': must be 0 on the zero branch, 1 on the ceiling, inside (0, 1) else"
    listed = t["non_estimable"].fillna("").str.split(";")
    for name in ("k_ref", "a", "nu", "beta_H", "beta_k", "beta_x"):
        if (t[name].isna() != listed.map(lambda names, n=name: n in names)).any():
            return f"column {name!r}: must be missing exactly where non_estimable lists it"
    comparator = t[t["model"] == "comparator"]
    if (comparator[["beta_H", "beta_k", "beta_x"]] != 0).any(axis=None):
        return "the comparator's betas must be 0"
    if comparator["unresolved"].any():
        return "column 'unresolved': only an extension can be unresolved"
    if (t["snapped"] & (branch == "interior")).any():
        return "column 'snapped': a snapped H_ref is 0 or 1"
    return None


_SIGMOID = ("L", "G_ref", "k_ref", "a", "beta_H", "beta_k", "beta_x")
_LINEAR = ("aL", "bL", "cL", "dL")


def _vendi_models(t: pd.DataFrame) -> str | None:
    bad = sorted(set(t["model"]) - {"sigmoid", "linear"})
    if bad:
        return f"column 'model': {bad[:3]} are neither sigmoid nor linear"
    sigmoid, linear = t[t["model"] == "sigmoid"], t[t["model"] == "linear"]
    if sigmoid[list(_LINEAR)].notna().any(axis=None):
        return "columns aL to dL: must be missing on the sigmoid's rows"
    if linear[list(_SIGMOID)].notna().any(axis=None) or linear[list(_LINEAR)].isna().any(axis=None):
        return "the linear comparator's rows: aL to dL only"
    bad = sorted(set(sigmoid["branch"]) - {"interior", "flat"}) + sorted(
        set(linear["branch"]) - {"interior"}
    )
    if bad:
        return f"column 'branch': {bad[:3]} are not branches of their model"
    G = sigmoid["G_ref"]
    if G.isna().any() or sigmoid["L"].isna().any():
        return "columns 'L' and 'G_ref': must be given on the sigmoid's rows"
    if ((G == 0) != (sigmoid["branch"] == "flat")).any():
        return "column 'G_ref': must be 0 on the flat branch, positive else"
    listed = t["non_estimable"].fillna("").str.split(";")
    for name in ("k_ref", "a", "beta_H", "beta_k", "beta_x"):
        missing = listed[sigmoid.index].map(lambda names, n=name: n in names)
        if (sigmoid[name].isna() != missing).any():
            return f"column {name!r}: must be missing exactly where non_estimable lists it"
    if linear["non_estimable"].notna().any():
        return "column 'non_estimable': the linear comparator has none"
    return None


def _thresholds(t: pd.DataFrame) -> str | None:
    none = t["rule"] == "none"
    if (t["s"].isna() != none).any() or (t["delta"].isna() != none).any():
        return "columns 's' and 'delta': must be missing exactly where rule is 'none'"
    return None


def _branches(t: pd.DataFrame) -> str | None:
    bad = sorted(set(t["branch"]) - {"interior", "ceiling"})
    if bad:
        return f"column 'branch': {bad[:3]} are neither interior nor ceiling"
    for name in ("h", "beta_H"):
        if (t[name].isna() != (t["branch"] == "ceiling")).any():
            return f"column {name!r}: must be missing exactly on the ceiling branch"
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
# with, or for `vendi` the real images' Vendi score that the Vendi ratio divides by. ci_lo and
# ci_hi bound its interval: the bootstrap CI of the panel AUROC, the 2.5th and 97.5th percentiles
# of real-vs-real draws for KID and coverage, none for Vendi.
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

# One extension curve per format and concept: the U-dependent Richards curve of
# `richards_extension`, centred at U_ref, with z = log10(U / U_ref) in [z_lo, z_hi] on the fitted
# rungs. `saturated`: the plateau is 1 to within 1.4e-11 at an end of that range, and h and
# beta_H are not determined. The reference columns are the concept's, as in RICHARDS_PARAMETERS.
EXTENSION_PARAMETERS = Contract(
    name="extension_parameters",
    columns=(
        Column("format", "str"),
        Column("concept", "str"),
        Column("n_obs", "int"),
        Column("x_min", "float"),
        Column("x_max", "float"),
        Column("U_ref", "float"),
        Column("z_lo", "float"),
        Column("z_hi", "float"),
        Column("branch", "str"),
        Column("H_ref", "float"),
        Column("h", "float", nullable=True),
        Column("k_ref", "float"),
        Column("a", "float"),
        Column("nu", "float"),
        Column("beta_H", "float", nullable=True),
        Column("beta_k", "float"),
        Column("beta_x", "float"),
        Column("objective", "float"),
        Column("rmse", "float"),
        Column("saturated", "bool"),
        Column("bound_flags", "str", nullable=True),
        Column("selected_start", "int"),
        Column("n_valid_starts", "int"),
        Column("reference", "float", nullable=True),
        Column("reference_ci_lo", "float", nullable=True),
        Column("reference_ci_hi", "float", nullable=True),
    ),
    key=("format", "concept"),
    checks=(_identifiers("format", "concept"), _branches),
)

# One curve per encoder, format, concept, image group and model of `power_law`: the extension, or
# the benchmark (every beta 0), centred at U_ref, with z = log10(U / U_ref) in [z_lo, z_hi] on the
# fitted rungs. A zero floor (F_ref = 0) or amplitude (A_ref = 0) is a branch of its own, with
# n_free free parameters; the coefficients it leaves undefined are missing and listed in
# non_estimable. Both models of a series share the Huber threshold delta. status and nfev are
# scipy's. The reference columns are the concept's and group's, as in RICHARDS_PARAMETERS.
POWER_LAW_PARAMETERS = Contract(
    name="power_law_parameters",
    columns=(
        Column("encoder", "str"),
        Column("format", "str"),
        Column("concept", "str"),
        Column("group", "str"),
        Column("model", "str"),
        Column("n_obs", "int"),
        Column("x_min", "float"),
        Column("x_max", "float"),
        Column("U_ref", "float"),
        Column("z_lo", "float"),
        Column("z_hi", "float"),
        Column("branch", "str"),
        Column("n_free", "int"),
        Column("F_ref", "float"),
        Column("A_ref", "float"),
        Column("alpha_ref", "float", nullable=True),
        Column("beta_F", "float", nullable=True),
        Column("beta_A", "float", nullable=True),
        Column("beta_alpha", "float", nullable=True),
        Column("non_estimable", "str", nullable=True),
        Column("delta", "float"),
        Column("objective", "float"),
        Column("rmse", "float"),
        Column("status", "int"),
        Column("nfev", "int"),
        Column("selected_start", "int"),
        Column("n_valid_starts", "int"),
        Column("reference", "float", nullable=True),
        Column("reference_ci_lo", "float", nullable=True),
        Column("reference_ci_hi", "float", nullable=True),
    ),
    key=("encoder", "format", "concept", "group", "model"),
    checks=(_identifiers("encoder", "format", "concept", "group", "model"), _power_law_branches),
)

# One curve per encoder, format, concept, image group and model of `coverage`: the extension, or
# the comparator (its H, k and x0 in H_ref, k_ref and a, every beta 0), centred at U_ref, with
# z = log10 U - log10 U_ref in [z_lo, z_hi] on the fitted rungs. H_ref = 1 (branch `ceiling`) and
# H_ref = 0 (branch `zero`) leave coefficients undefined: they are missing and listed in
# non_estimable; n_free counts the coefficients the curve depends on. `snapped`: H_ref was moved
# onto 0 or 1 after the fit. `retry`: why the retry start was used, if it was. `unresolved`: the
# extension's objective still exceeds the comparator's after the retry. Both models of a series
# share the Huber threshold delta, missing (with the objective 0) where every training value is 0
# and nothing was fitted. status and nfev are scipy's. The reference columns are as in
# POWER_LAW_PARAMETERS.
COVERAGE_PARAMETERS = Contract(
    name="coverage_parameters",
    columns=(
        Column("encoder", "str"),
        Column("format", "str"),
        Column("concept", "str"),
        Column("group", "str"),
        Column("model", "str"),
        Column("n_obs", "int"),
        Column("x_min", "float"),
        Column("x_max", "float"),
        Column("U_ref", "float"),
        Column("z_lo", "float"),
        Column("z_hi", "float"),
        Column("branch", "str"),
        Column("n_free", "int"),
        Column("H_ref", "float"),
        Column("k_ref", "float", nullable=True),
        Column("a", "float", nullable=True),
        Column("nu", "float", nullable=True),
        Column("beta_H", "float", nullable=True),
        Column("beta_k", "float", nullable=True),
        Column("beta_x", "float", nullable=True),
        Column("non_estimable", "str", nullable=True),
        Column("delta", "float", nullable=True),
        Column("objective", "float"),
        Column("rmse", "float"),
        Column("status", "int"),
        Column("nfev", "int"),
        Column("snapped", "bool"),
        Column("retry", "str", nullable=True),
        Column("unresolved", "bool"),
        Column("reference", "float", nullable=True),
        Column("reference_ci_lo", "float", nullable=True),
        Column("reference_ci_hi", "float", nullable=True),
    ),
    key=("encoder", "format", "concept", "group", "model"),
    checks=(_identifiers("encoder", "format", "concept", "group", "model"), _coverage_branches),
)

# One curve per encoder, format, concept, image group and model of `vendi`: the sigmoid (L to
# beta_x, centred at U_ref, with z = log10 U - log10 U_ref in [z_lo, z_hi] on the fitted rungs), or
# the linear comparator (aL to dL, in log10 P - log10 P_ref and z); each model's row leaves the
# other's coefficients missing. G_ref = 0 (branch `flat`) leaves coefficients of the sigmoid
# undefined: they are missing and listed in non_estimable; n_free counts the coefficients the curve
# depends on. Both models of a series share the Huber threshold delta. `retry`: why the retry start
# was used, if it was. status and nfev are scipy's. The reference is 1, the real images' own ratio.
VENDI_PARAMETERS = Contract(
    name="vendi_parameters",
    columns=(
        Column("encoder", "str"),
        Column("format", "str"),
        Column("concept", "str"),
        Column("group", "str"),
        Column("model", "str"),
        Column("n_obs", "int"),
        Column("x_min", "float"),
        Column("x_max", "float"),
        Column("U_ref", "float"),
        Column("z_lo", "float"),
        Column("z_hi", "float"),
        Column("P_ref", "float"),
        Column("branch", "str"),
        Column("n_free", "int"),
        Column("L", "float", nullable=True),
        Column("G_ref", "float", nullable=True),
        Column("k_ref", "float", nullable=True),
        Column("a", "float", nullable=True),
        Column("beta_H", "float", nullable=True),
        Column("beta_k", "float", nullable=True),
        Column("beta_x", "float", nullable=True),
        Column("aL", "float", nullable=True),
        Column("bL", "float", nullable=True),
        Column("cL", "float", nullable=True),
        Column("dL", "float", nullable=True),
        Column("non_estimable", "str", nullable=True),
        Column("delta", "float"),
        Column("objective", "float"),
        Column("rmse", "float"),
        Column("status", "int"),
        Column("nfev", "int"),
        Column("retry", "str", nullable=True),
        Column("reference", "float"),
        Column("reference_ci_lo", "float", nullable=True),
        Column("reference_ci_hi", "float", nullable=True),
    ),
    key=("encoder", "format", "concept", "group", "model"),
    checks=(_identifiers("encoder", "format", "concept", "group", "model"), _vendi_models),
)

# The Huber threshold of each encoder, format, concept and image group: delta = 1.345 s, with s the
# scale of the residuals of a least-squares fit by `rule` (MAD, else IQR, else RMS), or none (s and
# delta missing) where nothing was fitted.
THRESHOLDS = Contract(
    name="thresholds",
    columns=(
        Column("encoder", "str"),
        Column("format", "str"),
        Column("concept", "str"),
        Column("group", "str"),
        Column("n_obs", "int"),
        Column("s", "float", nullable=True),
        Column("rule", "str"),
        Column("delta", "float", nullable=True),
    ),
    key=("encoder", "format", "concept", "group"),
    checks=(_identifiers("encoder", "format", "concept", "group"), _thresholds),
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


def _distributional(contract: Contract, name: str) -> Contract:
    """`contract` with each row's encoder first, and its image group and model after its format and
    concept."""
    at = max(contract.names.index(n) for n in ("format", "concept") if n in contract.names) + 1
    columns = (*contract.columns[:at], Column("group", "str"), Column("model", "str"))
    return Contract(
        name=name,
        columns=(Column("encoder", "str"), *columns, *contract.columns[at:]),
        key=("encoder", *contract.key, "group", "model"),
        checks=(*contract.checks, _identifiers("encoder", "group", "model")),
    )


# PREDICTIONS, HELDOUT, CELLS and MACRO_RMSE of fits with several encoders, image groups and models
# (`chexscale fit --model kid_power_law`, `coverage_richards` or `vendi_sigmoid`).
DISTRIBUTIONAL_PREDICTIONS = _distributional(PREDICTIONS, "distributional_predictions")
DISTRIBUTIONAL_HELDOUT = _distributional(HELDOUT, "distributional_heldout")
DISTRIBUTIONAL_CELLS = _distributional(CELLS, "distributional_cells")
DISTRIBUTIONAL_MACRO_RMSE = _distributional(MACRO_RMSE, "distributional_macro_rmse")
