"""Richards curve of judge-panel AUROC against positive-label exposure, pooled over rungs.

    mu(x) = 0.5 + (H - 0.5) [1 + nu exp(-k (x - x0))]^(-1/nu),    x = log10 P

H is the upper asymptote, k the steepness per decade of exposure, x0 the inflection point and
nu the asymmetry (nu = 1 is the logistic). The lower asymptote is fixed at chance, 0.5. One
curve is fitted per concept and conditioning format, to checkpoint-level observations.

Stable evaluation: with z = -k (x - x0), log(1 + nu e^z) = logaddexp(0, log nu + z), so nothing
overflows at either tail, and mu = 0.5 + (H - 0.5) exp(-L / nu). As x -> -inf, mu -> 0.5, which
is also the value used for zero exposure (P = 0).

Inflection: d2mu/dx2 = -(H - 0.5) k^2 e^z u^(-1/nu - 2) (1 - e^z) with u = 1 + nu e^z, which is
zero only at x = x0 for every nu > 0.

Crossing of a reference value tau in (0.5, H): with q = (tau - 0.5) / (H - 0.5) and
a = -nu ln q > 0, x = x0 - (ln(e^a - 1) - ln nu) / k.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from chexscale.analysis.scaling.engine import (
    Attempt,
    Optimizer,
    bound_flags,
    huber_loss,
    run_multistart,
    select,
)

FLOOR = 0.5
PARAMS = ("H", "k", "x0", "nu")


# --- the curve -----------------------------------------------------------------------------------


def curve(x: np.ndarray, H: float, k: float, x0: float, nu: float) -> np.ndarray:
    """mu at log10 exposure x."""
    x = np.asarray(x, dtype=np.float64)
    z = -k * (x - x0)
    L = np.logaddexp(0.0, math.log(nu) + z)
    return FLOOR + (H - FLOOR) * np.exp(-L / nu)


def curve_at_exposure(P: np.ndarray, H: float, k: float, x0: float, nu: float) -> np.ndarray:
    """mu at raw exposure P; P = 0 gives the limit 0.5 exactly."""
    P = np.asarray(P, dtype=np.float64)
    out = np.full(P.shape, FLOOR, dtype=np.float64)
    pos = P > 0
    out[pos] = curve(np.log10(P[pos]), H, k, x0, nu)
    return out


def jacobian(x: np.ndarray, H: float, k: float, x0: float, nu: float) -> np.ndarray:
    """d mu / d(H, k, x0, nu), shape (n, 4).

    With s = ln nu + z, L = log(1 + e^s), g = exp(-L / nu) and w = expit(s):
    dmu/dH = g, dmu/dk = (H - 0.5) g w (x - x0) / nu, dmu/dx0 = -(H - 0.5) g w k / nu,
    dmu/dnu = (H - 0.5) g (L - w) / nu^2.
    """
    x = np.asarray(x, dtype=np.float64)
    z = -k * (x - x0)
    s = math.log(nu) + z
    L = np.logaddexp(0.0, s)
    g = np.exp(-L / nu)
    w = expit(s)
    a = H - FLOOR
    return np.column_stack(
        [g, a * g * w * (x - x0) / nu, -a * g * w * k / nu, a * g * (L - w) / nu**2]
    )


def value_at_inflection(H: float, nu: float) -> float:
    return FLOOR + (H - FLOOR) * (1.0 + nu) ** (-1.0 / nu)


def max_slope_per_decade(H: float, k: float, nu: float) -> float:
    """dmu/dx at the inflection, the curve's steepest point."""
    return (H - FLOOR) * k * (1.0 + nu) ** (-1.0 / nu - 1.0)


def _log_expm1(a: float) -> float:
    """log(e^a - 1) for a > 0, stable at both ends."""
    if a > 30.0:
        return a + math.log1p(-math.exp(-a))
    return math.log(math.expm1(a))


def crossing(tau: float, H: float, k: float, x0: float, nu: float) -> float:
    """log10 exposure at which mu equals tau, for 0.5 < tau < H; NaN otherwise."""
    if not (np.isfinite(tau) and FLOOR < tau < H):
        return math.nan
    q = (tau - FLOOR) / (H - FLOOR)
    log_q = math.log1p(q - 1.0) if q > 0.5 else math.log(q)
    a = -nu * log_q
    if not a > 0:
        return math.nan
    return float(x0 - (_log_expm1(a) - math.log(nu)) / k)


@dataclass(frozen=True)
class Crossing:
    """Where a fitted curve reaches a reference value, such as the real-image AUROC."""

    status: str
    tau: float
    x: float = math.nan
    reconstruction_error: float = math.nan  # |mu(x) - tau|


def classify_crossing(
    tau: float, params: Sequence[float], support: tuple[float, float], tol: float
) -> Crossing:
    H, k, x0, nu = params
    if not np.isfinite(tau):
        return Crossing("reference_unavailable", tau)
    if tau <= FLOOR:
        return Crossing("reference_at_or_below_lower_asymptote", tau)
    if tau >= H:
        return Crossing("no_finite_crossing_reference_ge_H", tau)
    x = crossing(tau, H, k, x0, nu)
    if not np.isfinite(x):
        return Crossing("inversion_failed", tau)
    error = float(abs(curve(np.array([x]), H, k, x0, nu)[0] - tau))
    if x < support[0]:
        status = "extrapolated_below_support"
    elif x > support[1]:
        status = "extrapolated_above_support"
    else:
        status = "within_support"
    if not error <= tol:
        status += "|reconstruction_mismatch"
    return Crossing(status, tau, x, error)


# --- settings ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """A start grid. Each H entry is a quantile of the observed AUROC, or "midpoint_to_1" for
    halfway between its 0.95 quantile and 1. x0 starts are quantiles of the observed log10 P."""

    H: tuple[float | str, ...]
    x0_quantiles: tuple[float, ...]
    k: tuple[float, ...]
    nu: tuple[float, ...]


@dataclass(frozen=True)
class Settings:
    """Fit settings.

    The defaults are `richards_configs_dec06/config_pooled_fresh.json`; they reproduce each curve
    of `richards_pooled_oct30`, the fit behind the paper's figures, to within 1e-6.
    """

    H: tuple[float, float] = (0.5001, 1.0)
    k: tuple[float, float] = (0.1, 25.0)
    nu: tuple[float, float] = (0.1, 10.0)
    x0_pad_decades: float = 1.0  # x0 lies within the observed log10 P range, padded by this
    delta: float = 0.05  # Huber threshold
    optimizer: Optimizer = field(default_factory=Optimizer)
    grids: tuple[Grid, ...] = (
        Grid((0.95,), (0.2, 0.4, 0.6, 0.8), (1.5, 6.0), (0.5, 2.0)),
        Grid((0.95, "midpoint_to_1"), (0.1, 0.3, 0.5, 0.7, 0.9), (0.5, 3.0, 12.0),
             (0.15, 1.0, 3.0, 8.0)),
    )  # fmt: skip
    start_margin: float = 1e-6  # starts are kept this fraction of each range inside the bounds
    tie_rtol: float = 1e-9
    bound_rtol: float = 1e-4
    reconstruction_tol: float = 1e-9


def bounds(x: np.ndarray, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds on (H, k, x0, nu); x0 bounds come from positive exposures only."""
    pad = settings.x0_pad_decades
    lower = np.array(
        [settings.H[0], settings.k[0], float(np.min(x)) - pad, settings.nu[0]], dtype=np.float64
    )
    upper = np.array(
        [settings.H[1], settings.k[1], float(np.max(x)) + pad, settings.nu[1]], dtype=np.float64
    )
    return lower, upper


def _start_H(spec: float | str, y: np.ndarray) -> float:
    if spec == "midpoint_to_1":
        return 0.5 * (float(np.quantile(y, 0.95)) + 1.0)
    return float(np.quantile(y, float(spec)))


def starts(
    x: np.ndarray, y: np.ndarray, settings: Settings, lower: np.ndarray, upper: np.ndarray
) -> list[np.ndarray]:
    """Deterministic starts, grid by grid, in loop order H, x0, k, nu, clipped inside the bounds."""
    margin = settings.start_margin * (upper - lower)
    out = []
    for grid in settings.grids:
        for h in grid.H:
            h0 = _start_H(h, y)
            for q in grid.x0_quantiles:
                x0 = float(np.quantile(x, q))
                for k in grid.k:
                    for nu in grid.nu:
                        q0 = np.array([h0, float(k), x0, float(nu)], dtype=np.float64)
                        out.append(np.clip(q0, lower + margin, upper - margin))
    return out


# --- the fit -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RichardsFit:
    P: np.ndarray
    y: np.ndarray
    settings: Settings
    lower: np.ndarray
    upper: np.ndarray
    attempts: list[Attempt]
    best: Attempt | None  # None when no start gave a valid fit
    zero_objective: float  # the part of the objective from zero-exposure observations

    @property
    def params(self) -> dict[str, float]:
        if self.best is None:
            raise ValueError("no valid fit")
        return dict(zip(PARAMS, (float(v) for v in self.best.params), strict=True))

    @property
    def support(self) -> tuple[float, float]:
        """Observed log10 P range over positive exposures."""
        x = np.log10(self.P[self.P > 0])
        return float(np.min(x)), float(np.max(x))

    @property
    def objective(self) -> float:
        return self.best.objective if self.best is not None else math.nan

    def predict(self, P: np.ndarray) -> np.ndarray:
        return curve_at_exposure(P, **self.params)

    @property
    def residuals(self) -> np.ndarray:
        return self.y - self.predict(self.P)

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.residuals**2)))

    @property
    def r2(self) -> float:
        """NaN when y is constant: its spread is then only rounding noise."""
        ss_tot = float(np.sum((self.y - np.mean(self.y)) ** 2))
        noise = self.y.size * (4 * np.finfo(np.float64).eps * float(np.max(np.abs(self.y)))) ** 2
        return 1.0 - float(np.sum(self.residuals**2)) / ss_tot if ss_tot > noise else math.nan

    @property
    def bound_flags(self) -> list[str]:
        if self.best is None:
            return []
        return bound_flags(
            PARAMS,
            self.best.params,
            self.lower,
            self.upper,
            self.best.active_mask,
            self.settings.bound_rtol,
        )

    @property
    def mu_at_inflection(self) -> float:
        p = self.params
        return value_at_inflection(p["H"], p["nu"])

    @property
    def max_slope_per_decade(self) -> float:
        p = self.params
        return max_slope_per_decade(p["H"], p["k"], p["nu"])

    def crossing(self, tau: float) -> Crossing:
        if self.best is None:
            raise ValueError("no valid fit")
        return classify_crossing(
            tau, self.best.params, self.support, self.settings.reconstruction_tol
        )


def fit(P: np.ndarray, y: np.ndarray, settings: Settings | None = None) -> RichardsFit:
    """Fit one curve to exposures P and AUROCs y from every start; select the lowest objective.

    Zero exposures stay in the data at mu = 0.5 (zero gradient): they add the same constant to
    every start's objective and enter the residual summaries. They change no start's solution, but
    the tie window of `select` is relative to the whole objective, so a large constant can change
    which of several near-tied starts is reported.
    """
    settings = settings or Settings()
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if P.ndim != 1 or P.shape != y.shape:
        raise ValueError("P and y must be 1-D arrays of the same length")
    if not np.isfinite(P).all() or (P < 0).any():
        raise ValueError("P must be finite and non-negative")
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    pos = P > 0
    if not pos.any():
        raise ValueError("no observation with positive exposure")
    x, y_pos = np.log10(P[pos]), y[pos]
    lower, upper = bounds(x, settings)
    zero_objective = float(np.sum(huber_loss(y[~pos] - FLOOR, settings.delta)))
    attempts = run_multistart(
        lambda q: curve(x, *q) - y_pos,
        lambda q: jacobian(x, *q),
        starts(x, y_pos, settings, lower, upper),
        lower,
        upper,
        settings.delta,
        settings.optimizer,
        constant=zero_objective,
    )
    best = select(attempts, settings.tie_rtol)
    return RichardsFit(P, y, settings, lower, upper, attempts, best, zero_objective)
