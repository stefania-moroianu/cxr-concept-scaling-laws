"""Coverage as a Richards curve of exposure with floor 0, whose plateau, steepness and inflection
change with U (the coverage fits).

    mu = H(U) [1 + nu exp(-k(U) (x - x0(U)))]^(-1/nu),    x = log10 P
    z = log10 U - log10 U_ref
    H(U) = expit(logit H_ref + beta_H z),    k(U) = k_ref exp(beta_k z),    x0(U) = a + beta_x z

U and U_ref are as in `richards_extension`. H(U) stays in [0, 1]. The comparator is the same curve
with no U dependence, H [1 + nu exp(-k (x - x0))]^(-1/nu); in tables its H, k and x0 are H_ref,
k_ref and a, and its betas are 0. H_ref = 1 (branch `ceiling`) makes H(U) = 1 for every U, and
beta_H is undefined; H_ref = 0 (branch `zero`) makes the curve 0, and k_ref, a, nu and the betas
are undefined (NaN).

The extension is fitted in endpoint coordinates (H_ref, beta_H, ln k and x0 at the lowest and
highest training z, nu), with ln k and x0 affine in z, so that box bounds on the endpoints bound
k and x0 over the whole training range of U; the comparator in (H, k, x0, nu). Both use a
finite-difference Jacobian, and each fit runs from one start with at most one retry.

Each series is fitted three times: a least-squares fit of the extension, whose residuals set the
Huber threshold, then the comparator and the extension (from the least-squares solution), both
with that threshold. An H that ends within `Settings.snap_distance` of 0 or 1, or at the bound,
is moved onto it if the objective does not rise by more than `Settings.snap_rtol` relative.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from chexscale.analysis.scaling.engine import (
    Attempt,
    Loss,
    Optimizer,
    Retry,
    RetryResult,
    Scale,
    calibrate_delta,
    start_retry,
)

PARAMS = ("H_ref", "k_ref", "a", "nu", "beta_H", "beta_k", "beta_x")
MODELS = ("extension", "comparator")
BRANCHES = ("interior", "ceiling", "zero")
UNDEFINED = {
    "extension": {
        "interior": (),
        "ceiling": ("beta_H",),
        "zero": ("k_ref", "a", "nu", "beta_H", "beta_k", "beta_x"),
    },
    "comparator": {"interior": (), "ceiling": (), "zero": ("k_ref", "a", "nu")},
}
N_FREE = {  # coefficients the curve depends on
    "extension": {"interior": 7, "ceiling": 5, "zero": 0},
    "comparator": {"interior": 4, "ceiling": 3, "zero": 0},
}


# --- the curve -----------------------------------------------------------------------------------


def richards(x: np.ndarray, H: np.ndarray, k: np.ndarray, x0: np.ndarray, nu: float) -> np.ndarray:
    """H [1 + nu exp(-k (x - x0))]^(-1/nu), evaluated in logs; 0 where H is not positive."""
    H = np.asarray(H, dtype=np.float64)
    with np.errstate(divide="ignore"):
        out = H * np.exp(-np.logaddexp(0.0, np.log(nu) - k * (x - x0)) / nu)
    return np.where(H > 0, out, 0.0)


def plateau(z: np.ndarray, H_ref: float, beta_H: float) -> np.ndarray:
    """H(U); constant where H_ref is 0 or 1, whatever beta_H."""
    z = np.asarray(z, dtype=np.float64)
    if H_ref <= 0:
        return np.zeros_like(z)
    if H_ref >= 1:
        return np.ones_like(z)
    return expit(np.log(H_ref) - np.log1p(-H_ref) + beta_H * z)


def curve(
    x: np.ndarray,
    z: np.ndarray,
    H_ref: float,
    k_ref: float,
    a: float,
    nu: float,
    beta_H: float,
    beta_k: float,
    beta_x: float,
) -> np.ndarray:
    """The extension's mu at log10 exposure x and z."""
    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    if H_ref <= 0:
        return np.zeros_like(x)
    H = plateau(z, H_ref, beta_H)
    return richards(x, H, k_ref * np.exp(beta_k * z), a + beta_x * z, nu)


def comparator(x: np.ndarray, H: float, k: float, x0: float, nu: float) -> np.ndarray:
    """The comparator's mu at log10 exposure x."""
    x = np.asarray(x, dtype=np.float64)
    if H <= 0:
        return np.zeros_like(x)
    return richards(x, H, k, x0, nu)


def z_of(U: np.ndarray, U_ref: float) -> np.ndarray:
    return np.log10(np.asarray(U, dtype=np.float64)) - np.log10(U_ref)


def curve_at(
    P: np.ndarray, U: np.ndarray, U_ref: float, model: str = "extension", **params: float
) -> np.ndarray:
    """mu of `model` at exposure P > 0 and count U; the comparator ignores U and the betas."""
    P = np.asarray(P, dtype=np.float64)
    if not (P > 0).all():
        raise ValueError("the coverage curve needs P > 0")
    x = np.log10(P)
    if model == "comparator":
        return comparator(x, params["H_ref"], params["k_ref"], params["a"], params["nu"])
    p = dict(params)
    if math.isnan(p["beta_H"]) and p["H_ref"] in (0.0, 1.0):
        p["beta_H"] = 0.0  # does not enter the curve
    return curve(x, z_of(U, U_ref), **p)


# --- coordinates ---------------------------------------------------------------------------------


def to_natural(q: np.ndarray, z_lo: float, z_hi: float) -> dict[str, float]:
    """The extension's coefficients from (H_ref, beta_H, ln k(z_lo), ln k(z_hi), nu, x0(z_lo),
    x0(z_hi))."""
    H_ref, beta_H, lk_lo, lk_hi, nu, x_lo, x_hi = (float(v) for v in q)
    dz = z_hi - z_lo
    beta_k = (lk_hi - lk_lo) / dz
    beta_x = (x_hi - x_lo) / dz
    k_ref = float(np.exp(lk_lo - beta_k * z_lo))
    nat = {"H_ref": H_ref, "k_ref": k_ref, "a": x_lo - beta_x * z_lo, "nu": nu}
    return nat | {"beta_H": beta_H, "beta_k": beta_k, "beta_x": beta_x}


def from_natural(nat: dict[str, float], z_lo: float, z_hi: float) -> np.ndarray:
    lk = math.log(nat["k_ref"])
    q = [nat["H_ref"], nat["beta_H"], lk + nat["beta_k"] * z_lo, lk + nat["beta_k"] * z_hi]
    q += [nat["nu"], nat["a"] + nat["beta_x"] * z_lo, nat["a"] + nat["beta_x"] * z_hi]
    return np.array(q, dtype=np.float64)


# --- settings and starts -------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """Fit settings; the defaults are the paper's. k and nu are bounded in the given ranges (k at
    both ends of the training z range), x0 within the fitted log10 P range padded by
    `x0_pad_decades`, H in [0, 1]. Starts: H at the `start_H_quantile` of y, clipped to
    `start_H`; nu = `start_nu`, every beta 0; k = `start_k` and x0 at the centre of the first of
    `start_bins` quantile bins of x whose median y reaches H / 2 (else the median x), or for the
    retry k = `retry_k` and x0 the median x. A Huber extension whose objective exceeds the
    comparator's times (1 + `worse_rtol`) (plus `worse_atol`) is retried, and left `unresolved`
    if the retry does not fix it."""

    k: tuple[float, float] = (0.1, 25.0)
    nu: tuple[float, float] = (0.1, 10.0)
    x0_pad_decades: float = 1.0
    optimizer: Optimizer = field(
        default_factory=lambda: Optimizer(ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=2000)
    )
    jacobian: str = "3-point"
    start_H_quantile: float = 0.95
    start_H: tuple[float, float] = (0.02, 0.98)
    start_k: float = 2.0
    retry_k: float = 1.0
    start_nu: float = 1.0
    start_bins: int = 10
    snap_distance: float = 1e-6
    snap_rtol: float = 1e-8
    worse_rtol: float = 1e-6
    worse_atol: float = 1e-15


def start(x: np.ndarray, y: np.ndarray, settings: Settings, retry: bool = False) -> tuple:
    """(H, k, x0, nu) of the main start, or of the retry."""
    H0 = float(np.clip(np.quantile(y, settings.start_H_quantile), *settings.start_H))
    x0 = float(np.median(x))
    if retry:
        return H0, settings.retry_k, x0, settings.start_nu
    edges = np.quantile(x, np.linspace(0, 1, settings.start_bins + 1))
    for lo, hi in itertools.pairwise(edges):
        m = (x >= lo) & (x <= hi)
        if m.any() and np.median(y[m]) >= H0 / 2:
            x0 = float(0.5 * (lo + hi))
            break
    return H0, settings.start_k, x0, settings.start_nu


def start_coordinates(model: str, s: tuple) -> np.ndarray:
    H0, k0, x0, nu0 = s
    if model == "comparator":
        return np.array([H0, k0, x0, nu0])
    return np.array([H0, 0.0, np.log(k0), np.log(k0), nu0, x0, x0])


def bounds(model: str, x: np.ndarray, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = float(np.min(x)) - settings.x0_pad_decades, float(np.max(x)) + settings.x0_pad_decades
    (k_lo, k_hi), (nu_lo, nu_hi) = settings.k, settings.nu
    if model == "comparator":
        return np.array([0.0, k_lo, lo, nu_lo]), np.array([1.0, k_hi, hi, nu_hi])
    lnk = (np.log(k_lo), np.log(k_hi))
    lower = [0.0, -np.inf, lnk[0], lnk[0], nu_lo, lo, lo]
    upper = [1.0, np.inf, lnk[1], lnk[1], nu_hi, hi, hi]
    return np.array(lower), np.array(upper)


# --- the fit -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Data:
    x: np.ndarray
    z: np.ndarray
    y: np.ndarray
    z_lo: float
    z_hi: float

    def residuals(self, model: str) -> Callable[[np.ndarray], np.ndarray]:
        if model == "comparator":
            return lambda q: self.y - comparator(self.x, *q)
        return lambda q: self.y - curve(self.x, self.z, **to_natural(q, self.z_lo, self.z_hi))


def objective(e: np.ndarray, loss: Loss, delta: float | None) -> float:
    """Half the sum of squares, or the sum of Huber losses (as the paper's coverage fit summed
    them; `engine.huber_loss` rounds differently in the last bit)."""
    e = np.asarray(e, dtype=np.float64)
    if loss == "linear":
        return 0.5 * float(e @ e)
    a = np.abs(e)
    return float(np.sum(np.where(a <= delta, 0.5 * e * e, delta * (a - 0.5 * delta))))


def snap(
    residuals: Callable[[np.ndarray], np.ndarray],
    loss: Loss,
    delta: float | None,
    settings: Settings,
) -> Callable[[Attempt], Attempt]:
    """The step after each fit: H moves onto 0 or 1 if it is within `snap_distance` of it or at
    the bound, unless that raises the objective by more than `snap_rtol` relative; the objective
    is recomputed."""

    def finish(a: Attempt) -> Attempt:
        if not np.isfinite(a.params).all():
            return a
        q = a.params.copy()
        o = objective(residuals(q), loss, delta)
        for b, side in ((0.0, -1), (1.0, 1)):
            if abs(q[0] - b) <= settings.snap_distance or a.active_mask[0] == side:
                qs = q.copy()
                qs[0] = b
                o_snap = objective(residuals(qs), loss, delta)
                if np.isfinite(o_snap) and o_snap <= o * (1 + settings.snap_rtol) + 1e-300:
                    q, o = qs, o_snap
        return dataclasses.replace(a, params=q, objective=o)

    return finish


@dataclass(frozen=True, eq=False)
class ModelFit:
    """One model's fit to one series: the main attempt and the retry if one ran, or None where
    nothing was fitted (training values all 0)."""

    model: str
    U_ref: float
    z_lo: float
    z_hi: float
    result: RetryResult | None

    @property
    def best(self) -> Attempt | None:
        return None if self.result is None else self.result.best

    @property
    def branch(self) -> str:
        H = 0.0 if self.result is None else float(self.best.params[0])
        return "zero" if H == 0.0 else "ceiling" if H == 1.0 else "interior"

    @property
    def n_free(self) -> int:
        return N_FREE[self.model][self.branch]

    @property
    def non_estimable(self) -> tuple[str, ...]:
        return UNDEFINED[self.model][self.branch]

    @property
    def snapped(self) -> bool:
        """H was moved onto 0 or 1 after the fit."""
        return self.result is not None and self.branch != "interior"

    @property
    def retry(self) -> str | None:
        """Why the retry start was used, or None."""
        return None if self.result is None else self.result.reason

    @property
    def params(self) -> dict[str, float]:
        if self.result is None:
            nat = dict.fromkeys(PARAMS, 0.0)
        elif self.model == "comparator":
            H, k, x0, nu = (float(v) for v in self.best.params)
            nat = {"H_ref": H, "k_ref": k, "a": x0, "nu": nu}
            nat |= {"beta_H": 0.0, "beta_k": 0.0, "beta_x": 0.0}
        else:
            nat = to_natural(self.best.params, self.z_lo, self.z_hi)
        return nat | dict.fromkeys(self.non_estimable, math.nan)

    @property
    def objective(self) -> float:
        return 0.0 if self.result is None else self.best.objective

    @property
    def status(self) -> int:
        return 0 if self.result is None else self.best.status

    @property
    def nfev(self) -> int:
        return 0 if self.result is None else self.best.nfev

    def predict(self, P: np.ndarray, U: np.ndarray) -> np.ndarray:
        return curve_at(P, U, self.U_ref, self.model, **self.params)


@dataclass(frozen=True, eq=False)
class CoverageFit:
    """The least-squares fit, the Huber threshold its residuals give, and the extension and the
    comparator fitted with it. Where the training values are all 0, nothing is fitted: both
    curves are 0 and there is no threshold (`least_squares` and `scale` are None).
    `unresolved`: the extension's objective still exceeds the comparator's after the retry."""

    least_squares: ModelFit | None
    scale: Scale | None
    extension: ModelFit
    comparator: ModelFit
    unresolved: bool

    @property
    def models(self) -> dict[str, ModelFit]:
        return {"extension": self.extension, "comparator": self.comparator}

    @property
    def retries(self) -> dict[str, str | None]:
        """Why each model was retried, or None; the extension's include its least-squares fit."""
        ls = self.least_squares
        reasons = [f"least squares: {ls.retry}"] if ls is not None and ls.retry else []
        reasons += [self.extension.retry] if self.extension.retry else []
        return {"extension": "; ".join(reasons) or None, "comparator": self.comparator.retry}


def fit(
    P: np.ndarray,
    U: np.ndarray,
    y: np.ndarray,
    U_ref: float,
    z_range: tuple[float, float],
    settings: Settings | None = None,
) -> CoverageFit:
    """Fit one series. `z_range` is the training range of z for the concept, where the bounds on
    k and x0 apply. A fit is valid with finite parameters and objective and scipy status >= 1.
    A model that has no valid fit after its retry, or a least-squares fit whose residuals are all
    0, raises ValueError."""
    settings = settings or Settings()
    P, U, y = (np.asarray(v, dtype=np.float64) for v in (P, U, y))
    if P.ndim != 1 or not P.shape == U.shape == y.shape:
        raise ValueError("P, U and y must be 1-D arrays of the same length")
    if not (np.isfinite(P).all() and (P > 0).all()):
        raise ValueError("the coverage curve needs finite P > 0")
    if not (np.isfinite(U).all() and (U > 0).all()):
        raise ValueError("the coverage curve needs finite U > 0")
    if not (np.isfinite(y).all() and ((y >= 0) & (y <= 1)).all()):
        raise ValueError("coverage must be finite and in [0, 1]")
    z_lo, z_hi = (float(v) for v in z_range)
    if not z_hi > z_lo:
        raise ValueError("the extension needs at least two different U")
    if (y == 0).all():
        none = {m: ModelFit(m, U_ref, z_lo, z_hi, None) for m in MODELS}
        return CoverageFit(None, None, none["extension"], none["comparator"], False)
    x = np.log10(P)
    d = _Data(x, z_of(U, U_ref), y, z_lo, z_hi)
    main, retry = start(x, y, settings), start(x, y, settings, retry=True)

    def one(
        model: str,
        first: np.ndarray,
        loss: Loss,
        delta: float | None,
        needs_retry: Callable[[Attempt], str | None] | None = None,
    ) -> ModelFit:
        residuals = d.residuals(model)
        lower, upper = bounds(model, x, settings)
        result = start_retry(
            residuals,
            settings.jacobian,
            first,
            Retry(start_coordinates(model, retry)),
            lower,
            upper,
            delta,
            settings.optimizer,
            loss=loss,
            needs_retry=needs_retry,
            finish=snap(residuals, loss, delta, settings),
        )
        if result.best is None:
            name = "least-squares" if loss == "linear" else model
            raise ValueError(f"no valid {name} fit after one retry")
        return ModelFit(model, U_ref, z_lo, z_hi, result)

    ls = one("extension", start_coordinates("extension", main), "linear", None)
    scale = calibrate_delta(d.residuals("extension")(ls.best.params))
    if scale.rule == "degenerate":
        raise ValueError("the least-squares residuals are all zero: no Huber threshold")
    cmp = one("comparator", start_coordinates("comparator", main), "huber", scale.delta)

    def worse(a: Attempt) -> bool:
        limit = cmp.objective * (1 + settings.worse_rtol) + settings.worse_atol
        return a.valid and a.objective > limit

    def needs_retry(a: Attempt) -> str | None:
        if not a.valid:
            return "invalid first fit"
        return "worse than comparator" if worse(a) else None

    ext = one("extension", ls.best.params.copy(), "huber", scale.delta, needs_retry)
    return CoverageFit(ls, scale, ext, cmp, worse(ext.best))
