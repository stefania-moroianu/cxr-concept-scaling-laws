"""Robust multistart least squares, shared by the scaling models.

A model supplies residual and Jacobian functions, box bounds and a list of starts. The engine
runs `scipy.optimize.least_squares` with a Huber loss from every start, keeps every attempt, and
selects one. No randomness: the same inputs give the same attempts in the same order.

The objective of an attempt is recomputed from its final parameters as the sum of Huber losses
(plus any constant the model adds, such as residuals that do not depend on the parameters). It
equals scipy's `cost` for `loss="huber", f_scale=delta`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

Vector = Callable[[np.ndarray], np.ndarray]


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
    """One least-squares run from one start. Failed runs keep NaN parameters and objective."""

    index: int
    init: np.ndarray
    params: np.ndarray
    objective: float
    success: bool
    message: str
    active_mask: np.ndarray

    @property
    def valid(self) -> bool:
        return bool(
            self.success and np.isfinite(self.objective) and np.all(np.isfinite(self.params))
        )


def run_multistart(
    residuals: Vector,
    jacobian: Vector,
    starts: Sequence[np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    delta: float,
    optimizer: Optimizer,
    constant: float = 0.0,
) -> list[Attempt]:
    """Fit from every start, in order. `constant` is added to every objective."""
    options = {
        "method": optimizer.method,
        "loss": "huber",
        "f_scale": delta,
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
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            nan = np.full(len(q0), np.nan)
            message = f"{type(exc).__name__}: {exc}"
            attempts.append(
                Attempt(index, q0, nan, np.nan, False, message, np.zeros(len(q0), dtype=int))
            )
            continue
        attempts.append(
            Attempt(
                index=index,
                init=q0,
                params=res.x,
                objective=float(np.sum(huber_loss(residuals(res.x), delta))) + constant,
                success=bool(res.success),
                message=str(res.message),
                active_mask=np.asarray(res.active_mask, dtype=int),
            )
        )
    return attempts


def select(attempts: Sequence[Attempt], tie_rtol: float) -> Attempt | None:
    """The valid attempt with the lowest objective, or None.

    Objectives within `tie_rtol` (relative) of the minimum count as ties, broken by the lower
    start index. Without the tolerance, floating-point noise of ~1e-12 decides which of several
    near-identical solutions is reported. Tied solutions can still differ slightly (~1e-7 in the
    fitted curve).
    """
    pool = [a for a in attempts if a.valid]
    if not pool:
        return None
    fmin = min(a.objective for a in pool)
    tied = [a for a in pool if a.objective - fmin <= tie_rtol * abs(fmin)]
    return min(tied, key=lambda a: a.index)


def bound_flags(
    names: Sequence[str],
    params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    active_mask: np.ndarray,
    rtol: float,
) -> list[str]:
    """`<name>_lower` / `<name>_upper` per parameter at a bound, or within rtol of its range."""
    flags = []
    for name, p, lo, hi, active in zip(names, params, lower, upper, active_mask, strict=True):
        tol = rtol * (hi - lo)
        if active == -1 or p - lo <= tol:
            flags.append(f"{name}_lower")
        elif active == 1 or hi - p <= tol:
            flags.append(f"{name}_upper")
    return flags
