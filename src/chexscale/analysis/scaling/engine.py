"""Robust multistart least squares, shared by the scaling models.

A model supplies residual and Jacobian functions, box bounds and a list of starts. The engine
runs `scipy.optimize.least_squares` with a Huber loss from every start, keeps every attempt, and
selects one. No randomness: the same inputs give the same attempts in the same order.

The objective of an attempt is recomputed from its final parameters as the sum of Huber losses
(plus any constant the model adds, such as residuals that do not depend on the parameters). It
equals scipy's `cost` for `loss="huber", f_scale=delta`. With `loss="linear"` it is half the sum
of squared residuals, scipy's `cost` for `loss="linear"`.

The Jacobian is either a function of the parameters or a finite-difference scheme name
(`"2-point"`, `"3-point"`), passed to scipy unchanged. `calibrate_delta` sets the Huber
threshold from preliminary residuals, and `start_retry` fits from one start with at most one
retry.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

Vector = Callable[[np.ndarray], np.ndarray]
Jacobian = Vector | Literal["2-point", "3-point"]
Loss = Literal["huber", "linear"]


def huber_loss(e: np.ndarray, delta: float) -> np.ndarray:
    """Elementwise Huber loss: e^2/2 within delta, delta*|e| - delta^2/2 beyond it."""
    a = np.abs(np.asarray(e, dtype=np.float64))
    return np.where(a <= delta, 0.5 * a * a, delta * a - 0.5 * delta * delta)


@dataclass(frozen=True)
class Optimizer:
    """Settings passed to `scipy.optimize.least_squares`."""

    method: str = "trf"
    x_scale: str | float = "jac"
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    max_nfev: int = 5000


@dataclass(frozen=True, eq=False)
class Attempt:
    """One least-squares run from one start. Failed runs keep NaN parameters and objective.

    `status` and `nfev` are scipy's (`status` is -99 when scipy raised). `cond_jac` is the
    condition number of the column-normalised Jacobian at the solution, a diagnostic only.
    """

    index: int
    init: np.ndarray
    params: np.ndarray
    objective: float
    success: bool
    active_mask: np.ndarray
    status: int = 0
    nfev: int = 0
    cond_jac: float = math.nan

    @property
    def valid(self) -> bool:
        return bool(
            self.success and np.isfinite(self.objective) and np.all(np.isfinite(self.params))
        )


def condition_number(jac: np.ndarray) -> float:
    """Condition number of `jac` after scaling each column to unit norm (inf if singular, NaN
    if it cannot be computed)."""
    try:
        j = np.asarray(jac, dtype=np.float64)
        j = j / np.maximum(np.linalg.norm(j, axis=0), 1e-300)
        sv = np.linalg.svd(j, compute_uv=False)
    except (ValueError, np.linalg.LinAlgError):
        return math.nan
    return math.inf if sv[-1] == 0 else float(sv[0] / sv[-1])


def run_multistart(
    residuals: Vector,
    jacobian: Jacobian,
    starts: Sequence[np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    delta: float | None,
    optimizer: Optimizer,
    constant: float = 0.0,
    *,
    loss: Loss = "huber",
) -> list[Attempt]:
    """Fit from every start, in order. `constant` is added to every objective.

    `loss="huber"` uses threshold `delta`; `loss="linear"` ignores `delta`, which may be None.
    """
    if loss == "huber":
        robust = {"loss": "huber", "f_scale": delta}
    elif loss == "linear":
        robust = {"loss": "linear"}
    else:
        raise ValueError(f"unknown loss {loss!r}")
    options = {
        "method": optimizer.method,
        **robust,
        "x_scale": optimizer.x_scale,
        "ftol": optimizer.ftol,
        "xtol": optimizer.xtol,
        "gtol": optimizer.gtol,
        "max_nfev": optimizer.max_nfev,
    }
    attempts = []
    for index, q0 in enumerate(starts):
        try:
            res = least_squares(residuals, q0, jac=jacobian, bounds=(lower, upper), **options)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            nan = np.full(len(q0), np.nan)
            failed = Attempt(index, q0, nan, np.nan, False, np.zeros(len(q0), dtype=int), -99)
            attempts.append(failed)
            continue
        if loss == "huber":
            objective = float(np.sum(huber_loss(residuals(res.x), delta))) + constant
        else:
            e = np.asarray(residuals(res.x), dtype=np.float64)
            objective = 0.5 * float(np.sum(e * e)) + constant
        attempts.append(
            Attempt(
                index=index,
                init=q0,
                params=res.x,
                objective=objective,
                success=bool(res.success),
                active_mask=np.asarray(res.active_mask, dtype=int),
                status=int(res.status),
                nfev=int(res.nfev),
                cond_jac=condition_number(res.jac),
            )
        )
    return attempts


@dataclass(frozen=True)
class Scale:
    """A robust residual scale and the Huber threshold derived from it.

    `rule` names the estimate used: `MAD`, else `IQR` if the MAD is zero, else `RMS` if the IQR
    is also zero, else `degenerate` (`s` and `delta` NaN).
    """

    delta: float
    s: float
    rule: Literal["MAD", "IQR", "RMS", "degenerate"]
    median: float
    mad: float
    s_mad: float
    s_iqr: float
    s_rms: float


def calibrate_delta(
    residuals: np.ndarray,
    *,
    huber: float = 1.345,
    mad: float = 1.4826022185,
    iqr: float = 1.3489795004,
) -> Scale:
    """Huber threshold `huber * s` from residuals of a preliminary fit.

    `s` is the first positive, finite one of `mad * median(|e - median(e)|)`,
    `(q75 - q25) / iqr` and `sqrt(mean(e^2))`. Scaling the residuals scales `delta` only up to
    rounding, so calibrate on the units the final fit uses.
    """
    e = np.asarray(residuals, dtype=np.float64)
    med = float(np.median(e))
    raw_mad = float(np.median(np.abs(e - med)))
    s_mad = mad * raw_mad
    q75, q25 = np.quantile(e, [0.75, 0.25])
    s_iqr = float((q75 - q25) / iqr)
    s_rms = float(np.sqrt(np.mean(e * e)))
    for rule, s in (("MAD", s_mad), ("IQR", s_iqr), ("RMS", s_rms)):
        if math.isfinite(s) and s > 0:
            return Scale(huber * s, s, rule, med, raw_mad, s_mad, s_iqr, s_rms)
    return Scale(math.nan, math.nan, "degenerate", med, raw_mad, s_mad, s_iqr, s_rms)


@dataclass(frozen=True)
class Retry:
    """The second start of `start_retry`, with its own optimizer settings if not None."""

    start: np.ndarray
    optimizer: Optimizer | None = None


@dataclass(frozen=True)
class RetryResult:
    """Attempts in call order (main, then retry if one ran), the adopted attempt or None, and
    the reason the retry ran or None."""

    attempts: list[Attempt]
    best: Attempt | None
    reason: str | None


def start_retry(
    residuals: Vector,
    jacobian: Jacobian,
    main: np.ndarray,
    retry: Retry,
    lower: np.ndarray,
    upper: np.ndarray,
    delta: float | None,
    optimizer: Optimizer,
    *,
    loss: Loss = "huber",
    constant: float = 0.0,
    acceptable: Callable[[Attempt], bool] = lambda a: a.valid,
    needs_retry: Callable[[Attempt], str | None] | None = None,
    finish: Callable[[Attempt], Attempt] | None = None,
) -> RetryResult:
    """Fit from `main`, and from `retry.start` only if `needs_retry` returns a reason.

    The default trigger is `"invalid first fit"` when the main fit is not `acceptable`. The retry
    is adopted if it is acceptable and the main fit is not, or has a higher objective. Otherwise
    the main fit is kept if acceptable, else `best` is None. The retry attempt has index 1.
    `finish`, if given, replaces each attempt as soon as it is fitted, before it is judged: a
    model's own last step, such as moving a parameter onto a bound.
    """

    def fit(start: np.ndarray, opt: Optimizer) -> Attempt:
        (attempt,) = run_multistart(
            residuals, jacobian, [start], lower, upper, delta, opt, constant, loss=loss
        )
        return attempt if finish is None else finish(attempt)

    first = fit(main, optimizer)
    if needs_retry is None:
        reason = None if acceptable(first) else "invalid first fit"
    else:
        reason = needs_retry(first)
    if reason is None:
        return RetryResult([first], first if acceptable(first) else None, None)
    second = fit(retry.start, retry.optimizer or optimizer)
    second = dataclasses.replace(second, index=1)
    if acceptable(second) and (not acceptable(first) or second.objective < first.objective):
        best = second
    elif acceptable(first):
        best = first
    else:
        best = None
    return RetryResult([first, second], best, reason)


def select(
    attempts: Sequence[Attempt],
    tie_rtol: float,
    *,
    key: Callable[[Attempt], tuple] | None = None,
    valid: Callable[[Attempt], bool] | None = None,
) -> Attempt | None:
    """The valid attempt with the lowest objective, or None.

    Objectives within `tie_rtol * |fmin|` of the minimum `fmin` count as ties, broken by the
    smallest `key` (default: the start index). Without the tolerance, floating-point noise of
    ~1e-12 decides which of several near-identical solutions is reported. Tied solutions can
    still differ slightly (~1e-7 in the fitted curve). If `fmin` is 0, only objectives of exactly
    0 tie. `valid` replaces `Attempt.valid` as the filter.
    """
    is_valid = valid if valid is not None else (lambda a: a.valid)
    pool = [a for a in attempts if is_valid(a)]
    if not pool:
        return None
    fmin = min(a.objective for a in pool)
    tied = [a for a in pool if a.objective - fmin <= tie_rtol * abs(fmin)]
    return min(tied, key=key if key is not None else (lambda a: a.index))


def bound_flags(
    names: Sequence[str],
    params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    active_mask: np.ndarray,
    rtol: float,
) -> list[str]:
    """`<name>_lower` / `<name>_upper` per parameter at a bound, or within rtol of its range if
    the range is finite."""
    flags = []
    for name, p, lo, hi, active in zip(names, params, lower, upper, active_mask, strict=True):
        tol = rtol * (hi - lo) if np.isfinite(hi - lo) else 0.0
        if active == -1 or p - lo <= tol:
            flags.append(f"{name}_lower")
        elif active == 1 or hi - p <= tol:
            flags.append(f"{name}_upper")
    return flags
