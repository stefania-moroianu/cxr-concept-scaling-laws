"""The Vendi ratio as a logistic curve of exposure whose amplitude, steepness and inflection change
with U (the Vendi fits), and a linear comparator.

    mu = L + G(U) expit(k(U) (x - x0(U))),    x = log10 P
    z = log10 U - log10 U_ref
    G(U) = G_ref exp(beta_H z),    k(U) = k_ref exp(beta_k z),    x0(U) = a + beta_x z

U and U_ref are as in `richards_extension`. The floor L >= 0 does not change with U, and the
plateau is L + G(U). G_ref = 0 (branch `flat`) makes the curve the constant L, and k_ref, a and
the betas are undefined (NaN). The comparator is linear in xL = log10 P - log10 P_ref, z and their
product, with P_ref the geometric mean of the fitted P of the series:

    mu = aL + bL xL + cL z + dL xL z

Each series is fitted three times: the comparator by ordinary least squares, whose residuals set
the Huber threshold, then the comparator (from the least-squares solution) and the sigmoid, both
with that threshold, each from one start with at most one retry. The sigmoid is fitted in
endpoint coordinates (L, G_ref, beta_H, ln k and x0 at the lowest and highest training z), with
ln k and x0 affine in z, so that box bounds on the endpoints bound k and x0 over the whole training
range of U, and with a finite-difference Jacobian. A G_ref that ends at or below
`Settings.flat_G` is set to 0.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from chexscale.analysis.scaling.engine import (
    Attempt,
    Optimizer,
    Retry,
    RetryResult,
    Scale,
    calibrate_delta,
    huber_loss,
    start_retry,
)

SIGMOID = ("L", "G_ref", "k_ref", "a", "beta_H", "beta_k", "beta_x")
LINEAR = ("aL", "bL", "cL", "dL")
PARAMS = (*SIGMOID, *LINEAR)  # each model leaves the other's missing
MODELS = ("sigmoid", "linear")
BRANCHES = ("interior", "flat")
UNDEFINED = {
    "sigmoid": {"interior": (), "flat": ("k_ref", "a", "beta_H", "beta_k", "beta_x")},
    "linear": {"interior": ()},
}
N_FREE = {"sigmoid": {"interior": 7, "flat": 1}, "linear": {"interior": 4}}


# --- the curves ----------------------------------------------------------------------------------


def curve(
    x: np.ndarray,
    z: np.ndarray,
    L: float,
    G_ref: float,
    k_ref: float,
    a: float,
    beta_H: float,
    beta_k: float,
    beta_x: float,
) -> np.ndarray:
    """The sigmoid's mu at log10 exposure x and z; exactly L where G_ref is 0."""
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    if G_ref == 0:
        return np.full_like(x, L)
    G = G_ref * np.exp(beta_H * z)
    k = k_ref * np.exp(beta_k * z)
    x0 = a + beta_x * z
    return L + G * expit(k * (x - x0))


def design(xL: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The comparator's columns: 1, xL, z and xL z."""
    xL, z = np.asarray(xL, dtype=np.float64), np.asarray(z, dtype=np.float64)
    return np.column_stack([np.ones_like(xL), xL, z, xL * z])


def linear(xL: np.ndarray, z: np.ndarray, aL: float, bL: float, cL: float, dL: float) -> np.ndarray:
    """The comparator's mu at centred log10 exposure xL and z."""
    return design(xL, z) @ np.array([aL, bL, cL, dL], dtype=np.float64)


def z_of(U: np.ndarray, U_ref: float) -> np.ndarray:
    return np.log10(np.asarray(U, dtype=np.float64)) - np.log10(U_ref)


def curve_at(
    P: np.ndarray, U: np.ndarray, U_ref: float, P_ref: float, model: str = "sigmoid", **params
) -> np.ndarray:
    """mu of `model` at exposure P > 0 and count U; each model ignores the other's parameters."""
    P = np.asarray(P, dtype=np.float64)
    if not (P > 0).all():
        raise ValueError("the Vendi curves need P > 0")
    x, z = np.log10(P), z_of(U, U_ref)
    if model == "linear":
        return linear(x - np.log10(P_ref), z, *(params[n] for n in LINEAR))
    return curve(x, z, *(params[n] for n in SIGMOID))


# --- coordinates ---------------------------------------------------------------------------------


def to_natural(q: np.ndarray, z_lo: float, z_hi: float) -> dict[str, float]:
    """The sigmoid's coefficients from (L, G_ref, beta_H, ln k(z_lo), ln k(z_hi), x0(z_lo),
    x0(z_hi))."""
    L, G_ref, beta_H, lk_lo, lk_hi, x_lo, x_hi = (float(v) for v in q)
    dz = z_hi - z_lo
    beta_k, beta_x = (lk_hi - lk_lo) / dz, (x_hi - x_lo) / dz
    k_ref = float(np.exp(lk_lo - beta_k * z_lo))
    nat = {"L": L, "G_ref": G_ref, "k_ref": k_ref, "a": x_lo - beta_x * z_lo}
    return nat | {"beta_H": beta_H, "beta_k": beta_k, "beta_x": beta_x}


def from_natural(nat: dict[str, float], z_lo: float, z_hi: float) -> np.ndarray:
    lk = math.log(nat["k_ref"])
    q = [nat["L"], nat["G_ref"], nat["beta_H"], lk + nat["beta_k"] * z_lo]
    q += [
        lk + nat["beta_k"] * z_hi,
        nat["a"] + nat["beta_x"] * z_lo,
        nat["a"] + nat["beta_x"] * z_hi,
    ]
    return np.array(q, dtype=np.float64)


# --- settings and starts -------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """Fit settings; the defaults are the paper's. The sigmoid's k is bounded in the given range
    at both ends of the training z range, x0 within the fitted log10 P range padded by
    `x0_pad_decades`, and L and G_ref below by 0. Starts: L at the `start_quantiles[0]` of y, G_ref
    the distance to its `start_quantiles[1]` (`start_G` if not positive), every beta 0; k =
    `start_k` and x0 at the middle of the log10 P range, or for the retry k = `retry_k` and x0 the
    median log10 P. The comparator is fitted with `linear_optimizer`, and retried from the same
    start with `linear_retry`."""

    k: tuple[float, float] = (0.1, 25.0)
    x0_pad_decades: float = 1.0
    optimizer: Optimizer = field(
        default_factory=lambda: Optimizer(ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=2000)
    )
    jacobian: str = "3-point"
    start_quantiles: tuple[float, float] = (0.05, 0.95)
    start_G: float = 1e-3
    start_k: float = 2.0
    retry_k: float = 1.0
    flat_G: float = 1e-10
    linear_optimizer: Optimizer = field(
        default_factory=lambda: Optimizer(
            x_scale=1.0, ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=200
        )
    )
    linear_retry: Optimizer = field(
        default_factory=lambda: Optimizer(ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=2000)
    )


def start(x: np.ndarray, y: np.ndarray, settings: Settings, retry: bool = False) -> np.ndarray:
    """The sigmoid's main start, or its retry, in endpoint coordinates (before clipping)."""
    L0 = float(np.quantile(y, settings.start_quantiles[0]))
    G0 = float(np.quantile(y, settings.start_quantiles[1]) - L0)
    if not G0 > 0:
        G0 = settings.start_G
    if retry:
        k0, x0 = settings.retry_k, float(np.median(x))
    else:
        k0, x0 = settings.start_k, float(0.5 * (x.min() + x.max()))
    return np.array([L0, G0, 0.0, np.log(k0), np.log(k0), x0, x0])


def bounds(x: np.ndarray, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = float(np.min(x)) - settings.x0_pad_decades, float(np.max(x)) + settings.x0_pad_decades
    lnk = (np.log(settings.k[0]), np.log(settings.k[1]))
    lower = [0.0, 0.0, -np.inf, lnk[0], lnk[0], lo, lo]
    upper = [np.inf, np.inf, np.inf, lnk[1], lnk[1], hi, hi]
    return np.array(lower), np.array(upper)


# --- the fit -------------------------------------------------------------------------------------


def flatten(
    residuals: Callable[[np.ndarray], np.ndarray], delta: float, settings: Settings
) -> Callable[[Attempt], Attempt]:
    """The step after each sigmoid fit: a G_ref at or below `flat_G` is set to 0, and the
    objective recomputed."""

    def finish(a: Attempt) -> Attempt:
        if not (np.isfinite(a.params).all() and a.params[1] <= settings.flat_G):
            return a
        q = a.params.copy()
        q[1] = 0.0
        objective = float(np.sum(huber_loss(residuals(q), delta)))
        return dataclasses.replace(a, params=q, objective=objective)

    return finish


@dataclass(frozen=True, eq=False)
class ModelFit:
    """One model's fit to one series: the main attempt and the retry if one ran."""

    model: str
    U_ref: float
    P_ref: float
    z_lo: float
    z_hi: float
    result: RetryResult

    @property
    def best(self) -> Attempt:
        return self.result.best

    @property
    def branch(self) -> str:
        return "flat" if self.model == "sigmoid" and self.best.params[1] == 0.0 else "interior"

    @property
    def n_free(self) -> int:
        return N_FREE[self.model][self.branch]

    @property
    def non_estimable(self) -> tuple[str, ...]:
        return UNDEFINED[self.model][self.branch]

    @property
    def retry(self) -> str | None:
        """Why the retry start was used, or None."""
        return self.result.reason

    @property
    def params(self) -> dict[str, float]:
        out = dict.fromkeys(PARAMS, math.nan)
        if self.model == "linear":
            out |= dict(zip(LINEAR, (float(v) for v in self.best.params), strict=True))
        else:
            out |= to_natural(self.best.params, self.z_lo, self.z_hi)
        return out | dict.fromkeys(self.non_estimable, math.nan)

    @property
    def objective(self) -> float:
        return self.best.objective

    @property
    def status(self) -> int:
        return self.best.status

    @property
    def nfev(self) -> int:
        return self.best.nfev

    def predict(self, P: np.ndarray, U: np.ndarray) -> np.ndarray:
        return curve_at(P, U, self.U_ref, self.P_ref, self.model, **self.params)


@dataclass(frozen=True, eq=False)
class VendiFit:
    """The Huber threshold that the least-squares comparator's residuals give, P_ref, and the
    sigmoid and the comparator fitted with that threshold."""

    scale: Scale
    P_ref: float
    sigmoid: ModelFit
    linear: ModelFit

    @property
    def models(self) -> dict[str, ModelFit]:
        return {"sigmoid": self.sigmoid, "linear": self.linear}

    @property
    def retries(self) -> dict[str, str | None]:
        return {m: f.retry for m, f in self.models.items()}


def fit(
    P: np.ndarray,
    U: np.ndarray,
    y: np.ndarray,
    U_ref: float,
    z_range: tuple[float, float],
    settings: Settings | None = None,
) -> VendiFit:
    """Fit one series. `z_range` is the training range of z for the concept, where the bounds on
    k and x0 apply. A fit is valid with finite parameters and objective and scipy status >= 1;
    within the bounds, k and x0 then meet their constraints and the fitted values are finite.
    A rank-deficient comparator, least-squares residuals that are all 0, or a model with no valid
    fit after its retry raise ValueError."""
    settings = settings or Settings()
    P, U, y = (np.asarray(v, dtype=np.float64) for v in (P, U, y))
    if P.ndim != 1 or not P.shape == U.shape == y.shape:
        raise ValueError("P, U and y must be 1-D arrays of the same length")
    if not (np.isfinite(P).all() and (P > 0).all()):
        raise ValueError("the Vendi curves need finite P > 0")
    if not (np.isfinite(U).all() and (U > 0).all()):
        raise ValueError("the Vendi curves need finite U > 0")
    if not np.isfinite(y).all():
        raise ValueError("the Vendi ratio must be finite")
    z_lo, z_hi = (float(v) for v in z_range)
    if not z_hi > z_lo:
        raise ValueError("the sigmoid needs at least two different U")
    x, z = np.log10(P), z_of(U, U_ref)
    log_P_ref = float(np.mean(x))
    X = design(x - log_P_ref, z)
    ols, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        raise ValueError(f"the linear comparator is rank-deficient ({rank} of {X.shape[1]})")
    scale = calibrate_delta(y - X @ ols)
    if scale.rule == "degenerate":
        raise ValueError("the least-squares residuals are all zero: no Huber threshold")
    J = -X
    infinite = np.full(X.shape[1], np.inf)
    lin = start_retry(
        lambda t: y - X @ t,
        lambda t: J,
        ols,
        Retry(ols, settings.linear_retry),
        -infinite,
        infinite,
        scale.delta,
        settings.linear_optimizer,
    )

    def residuals(q: np.ndarray) -> np.ndarray:
        return y - curve(x, z, **to_natural(q, z_lo, z_hi))

    lower, upper = bounds(x, settings)
    sig = start_retry(
        residuals,
        settings.jacobian,
        np.clip(start(x, y, settings), lower, upper),
        Retry(np.clip(start(x, y, settings, retry=True), lower, upper)),
        lower,
        upper,
        scale.delta,
        settings.optimizer,
        finish=flatten(residuals, scale.delta, settings),
    )
    for model, result in (("linear", lin), ("sigmoid", sig)):
        if result.best is None:
            raise ValueError(f"no valid {model} fit after one retry")
    P_ref = float(10**log_P_ref)
    fits = {
        m: ModelFit(m, U_ref, P_ref, z_lo, z_hi, r) for m, r in (("sigmoid", sig), ("linear", lin))
    }
    return VendiFit(scale, P_ref, fits["sigmoid"], fits["linear"])
