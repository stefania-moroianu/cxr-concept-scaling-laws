"""The extension: a Richards curve whose plateau, steepness and inflection change with U.

    mu = 0.5 + (H(U) - 0.5) [1 + nu exp(-k(U) (x - x0(U)))]^(-1/nu),    x = log10 P
    z = log10(U / U_ref)
    H(U) = 0.5 + 0.5 expit(h + beta_H z),    k(U) = k_ref exp(beta_k z),    x0(U) = a + beta_x z

U is the concept's number of unique positive training images in the rung, and U_ref the geometric
mean of the training rungs' U, shared by the formats. H_ref = H(U_ref). With every beta zero, the
curve is the pooled Richards curve. On the ceiling branch H(U) = 1 for every U, and h and beta_H
are undefined (NaN).

The fit runs in endpoint coordinates: the values of u = h + beta_H z, ln k and x0 at the lowest
and highest training z, and nu. Each of u, ln k and x0 is affine in z, so bounds on its two
endpoints bound it over the whole training range of U, and the map to the natural parameters is
linear and one to one. u has no upper bound. Above u = 25 the plateau at that end is 1 to within
1.4e-11, and h and beta_H are not determined: such fits are flagged as saturated.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, logit

from chexscale.analysis.scaling.engine import (
    Attempt,
    Optimizer,
    bound_flags,
    run_multistart,
    select,
)
from chexscale.analysis.scaling.models import richards

FLOOR = richards.FLOOR
PARAMS = ("h", "k_ref", "a", "nu", "beta_H", "beta_k", "beta_x")
INTERIOR = ("u_lo", "u_hi", "lnk_lo", "lnk_hi", "x0_lo", "x0_hi", "nu")  # endpoint coordinates
CEILING = INTERIOR[2:]
SATURATION = 25.0
START_H = (0.5002, 0.9999)  # interior starts keep H_ref inside this range


# --- the curve -----------------------------------------------------------------------------------


def curve(
    x: np.ndarray,
    z: np.ndarray,
    h: float,
    k_ref: float,
    a: float,
    nu: float,
    beta_H: float,
    beta_k: float,
    beta_x: float,
) -> np.ndarray:
    """mu at log10 exposure x and z = log10(U / U_ref); h = NaN is the ceiling branch."""
    z = np.asarray(z, dtype=np.float64)
    H = np.ones_like(z) if math.isnan(h) else FLOOR + 0.5 * expit(h + beta_H * z)
    return richards.curve(x, H, k_ref * np.exp(beta_k * z), a + beta_x * z, nu)


@dataclass(frozen=True)
class Centring:
    """U_ref and the training range [z_lo, z_hi] of z = log10(U / U_ref), shared by the formats
    of a concept."""

    U_ref: float
    z_lo: float
    z_hi: float

    @classmethod
    def of(cls, U: Sequence[float]) -> Centring:
        """From the training rungs' U, one value per rung in rung order."""
        U = np.asarray(U, dtype=np.float64)
        if not (np.isfinite(U).all() and (U > 0).all()):
            raise ValueError("U must be finite and positive")
        U_ref = float(10 ** np.mean(np.log10(U)))
        z = np.log10(U / U_ref)
        if not z.max() > z.min():
            raise ValueError("the extension needs at least two different U")
        return cls(U_ref, float(z.min()), float(z.max()))

    def z(self, U: np.ndarray) -> np.ndarray:
        return np.log10(np.asarray(U, dtype=np.float64) / self.U_ref)


def curve_at(P: np.ndarray, U: np.ndarray, U_ref: float, **params: float) -> np.ndarray:
    """mu at raw exposure P > 0 and count U."""
    P = np.asarray(P, dtype=np.float64)
    if not (P > 0).all():
        raise ValueError("the extension needs P > 0")
    z = np.log10(np.asarray(U, dtype=np.float64) / U_ref)
    return curve(np.log10(P), z, **params)


# --- endpoint coordinates ------------------------------------------------------------------------


def to_natural(q: np.ndarray, branch: str, c: Centring) -> dict[str, float]:
    dz = c.z_hi - c.z_lo
    if branch == "interior":
        u_lo, u_hi, lk_lo, lk_hi, x_lo, x_hi, nu = q
        beta_H = (u_hi - u_lo) / dz
        h = u_lo - beta_H * c.z_lo
    else:
        lk_lo, lk_hi, x_lo, x_hi, nu = q
        beta_H = h = math.nan
    beta_k = (lk_hi - lk_lo) / dz
    ln_k_ref = lk_lo - beta_k * c.z_lo
    beta_x = (x_hi - x_lo) / dz
    a = x_lo - beta_x * c.z_lo
    values = (h, math.exp(ln_k_ref), a, nu, beta_H, beta_k, beta_x)
    return dict(zip(PARAMS, (float(v) for v in values), strict=True))


def from_natural(nat: dict[str, float], branch: str, c: Centring) -> np.ndarray:
    lk = math.log(nat["k_ref"])
    q = [lk + nat["beta_k"] * c.z_lo, lk + nat["beta_k"] * c.z_hi]
    q += [nat["a"] + nat["beta_x"] * c.z_lo, nat["a"] + nat["beta_x"] * c.z_hi, nat["nu"]]
    if branch == "interior":
        q = [nat["h"] + nat["beta_H"] * c.z_lo, nat["h"] + nat["beta_H"] * c.z_hi, *q]
    return np.array(q, dtype=np.float64)


def endpoint_curve(
    q: np.ndarray, x: np.ndarray, w: np.ndarray, branch: str
) -> tuple[np.ndarray, np.ndarray]:
    """mu and its Jacobian in endpoint coordinates, at w = (z - z_lo) / (z_hi - z_lo).

    With A = H - 0.5, s = ln nu - k (x - x0), L = log(1 + e^s), g = exp(-L / nu) and
    ws = expit(s): mu = 0.5 + A g, dmu/dk = A g ws (x - x0) / nu, dmu/dx0 = -A g ws k / nu,
    dmu/dnu = A g (L - ws) / nu^2, and each endpoint gets its share (1 - w or w).
    """
    if branch == "interior":
        u_lo, u_hi, lk_lo, lk_hi, x_lo, x_hi, nu = q
        u = (1 - w) * u_lo + w * u_hi
        A = 0.5 * expit(u)
        dA_du = A * expit(-u)
    else:
        lk_lo, lk_hi, x_lo, x_hi, nu = q
        A = np.full_like(x, 0.5)
    k = np.exp((1 - w) * lk_lo + w * lk_hi)
    d = x - ((1 - w) * x_lo + w * x_hi)
    s = math.log(nu) - k * d
    L = np.logaddexp(0.0, s)
    g = np.exp(-L / nu)
    ws = expit(s)
    dmu_dk = A * g * ws * d / nu
    dmu_dlnk = dmu_dk * k
    dmu_dx0 = -A * g * ws * k / nu
    cols = [] if branch == "ceiling" else [g * dA_du * (1 - w), g * dA_du * w]
    cols += [dmu_dlnk * (1 - w), dmu_dlnk * w, dmu_dx0 * (1 - w), dmu_dx0 * w]
    cols.append(A * g * (L - ws) / nu**2)
    return FLOOR + A * g, np.column_stack(cols)


# --- settings ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """Starts in natural parameters. a starts are quantiles of the observed log10 P. effects are
    (beta_H, beta_k, beta_x) on the interior branch and (beta_k, beta_x) on the ceiling. H_ref
    (interior only) is read as `richards.Grid.H`."""

    k_ref: tuple[float, ...]
    a_quantiles: tuple[float, ...]
    nu: tuple[float, ...]
    effects: tuple[tuple[float, ...], ...]
    H_ref: tuple[float | str, ...] = ()


@dataclass(frozen=True)
class Settings:
    """Fit settings. The defaults are `richards_configs_dec06/extension_heldout/
    extension_config.json`. H's upper bound, 1, is reached only on the ceiling branch."""

    H: tuple[float, float] = (0.5001, 1.0)
    k: tuple[float, float] = (0.1, 25.0)
    nu: tuple[float, float] = (0.1, 10.0)
    x0_pad_decades: float = 1.0
    delta: float = 0.05
    optimizer: Optimizer = field(default_factory=lambda: Optimizer(max_nfev=20000))
    interior: Grid = Grid(
        k_ref=(1.5, 6.0),
        a_quantiles=(0.25, 0.5, 0.75),
        nu=(0.5, 2.0),
        effects=(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.3, 0.0),
            (0.0, -0.3, 0.0), (0.0, 0.0, 0.75), (0.0, 0.0, -0.75),
        ),
        H_ref=(0.95, "midpoint_to_1"),
    )  # fmt: skip
    ceiling: Grid = Grid(
        k_ref=(1.5, 6.0),
        a_quantiles=(0.25, 0.5, 0.75),
        nu=(0.5, 2.0),
        effects=((0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.0, 0.75), (0.0, -0.75)),
    )
    start_margin: float = 1e-6  # starts are kept this fraction of each range inside the bounds
    tie_rtol: float = 1e-9
    bound_rtol: float = 1e-4


def bounds(branch: str, x: np.ndarray, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Bounds on the endpoint coordinates; x0 lies within the observed log10 P range, padded."""
    pad = settings.x0_pad_decades
    lnk = (math.log(settings.k[0]), math.log(settings.k[1]))
    lower = [lnk[0]] * 2 + [float(np.min(x)) - pad] * 2 + [settings.nu[0]]
    upper = [lnk[1]] * 2 + [float(np.max(x)) + pad] * 2 + [settings.nu[1]]
    if branch == "interior":
        lower = [float(logit(2 * settings.H[0] - 1))] * 2 + lower
        upper = [math.inf] * 2 + upper
    return np.array(lower, dtype=np.float64), np.array(upper, dtype=np.float64)


def _inside(q: np.ndarray, lower: np.ndarray, upper: np.ndarray, margin: float) -> np.ndarray:
    span = np.where(np.isfinite(upper - lower), upper - lower, 1.0)
    top = np.where(np.isfinite(upper), upper - margin * span, np.inf)
    return np.minimum(np.maximum(q, lower + margin * span), top)


def starts(
    branch: str,
    x: np.ndarray,
    y: np.ndarray,
    c: Centring,
    settings: Settings,
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[np.ndarray]:
    """Deterministic starts in loop order H_ref, k_ref, a, nu, effects, moved inside the bounds."""
    grid = settings.interior if branch == "interior" else settings.ceiling
    if branch == "interior":
        hs = [min(max(richards.start_H(s, y), START_H[0]), START_H[1]) for s in grid.H_ref]
        hs = [float(logit(2 * H - 1)) for H in hs]
    else:
        hs = [math.nan]
    out = []
    for h in hs:
        for k in grid.k_ref:
            for qa in grid.a_quantiles:
                a = float(np.quantile(x, qa))
                for nu in grid.nu:
                    for effect in grid.effects:
                        beta_H, beta_k, beta_x = effect if branch == "interior" else (0.0, *effect)
                        nat = {"h": h, "k_ref": k, "a": a, "nu": nu, "beta_H": beta_H}
                        nat |= {"beta_k": beta_k, "beta_x": beta_x}
                        q = from_natural(nat, branch, c)
                        out.append(_inside(q, lower, upper, settings.start_margin))
    return out


# --- the fit -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ExtensionFit:
    P: np.ndarray
    U: np.ndarray
    y: np.ndarray
    centring: Centring
    settings: Settings
    bounds: dict[str, tuple[np.ndarray, np.ndarray]]
    attempts: list[Attempt]  # interior starts first, then the ceiling's
    best: Attempt | None  # None when no start gave a valid fit

    @property
    def branch(self) -> str:
        if self.best is None:
            raise ValueError("no valid fit")
        return "interior" if len(self.best.params) == len(INTERIOR) else "ceiling"

    @property
    def params(self) -> dict[str, float]:
        return to_natural(self.best.params, self.branch, self.centring)

    @property
    def H_ref(self) -> float:
        h = self.params["h"]
        return 1.0 if math.isnan(h) else float(FLOOR + 0.5 * expit(h))

    @property
    def objective(self) -> float:
        return self.best.objective if self.best is not None else math.nan

    def predict(self, P: np.ndarray, U: np.ndarray) -> np.ndarray:
        return curve_at(P, U, self.centring.U_ref, **self.params)

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean((self.y - self.predict(self.P, self.U)) ** 2)))

    @property
    def saturated(self) -> bool:
        """The plateau is 1 to within 1.4e-11 at an end of the training U range."""
        return self.branch == "interior" and bool(max(self.best.params[:2]) > SATURATION)

    @property
    def bound_flags(self) -> list[str]:
        names = INTERIOR if self.branch == "interior" else CEILING
        lower, upper = self.bounds[self.branch]
        a = self.best
        return bound_flags(names, a.params, lower, upper, a.active_mask, self.settings.bound_rtol)


def fit(
    P: np.ndarray, U: np.ndarray, y: np.ndarray, c: Centring, settings: Settings | None = None
) -> ExtensionFit:
    """Fit one curve from every start of both branches; select the lowest objective."""
    settings = settings or Settings()
    P, U, y = (np.asarray(v, dtype=np.float64) for v in (P, U, y))
    if P.ndim != 1 or not P.shape == U.shape == y.shape:
        raise ValueError("P, U and y must be 1-D arrays of the same length")
    if not (np.isfinite(P).all() and (P > 0).all()):
        raise ValueError("the extension needs finite P > 0")
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    x = np.log10(P)
    w = (c.z(U) - c.z_lo) / (c.z_hi - c.z_lo)
    found, attempts = {}, []
    for branch in ("interior", "ceiling"):
        lower, upper = found[branch] = bounds(branch, x, settings)
        offset = len(attempts)
        attempts += [
            dataclasses.replace(a, index=a.index + offset)
            for a in run_multistart(
                lambda q, b=branch: endpoint_curve(q, x, w, b)[0] - y,
                lambda q, b=branch: endpoint_curve(q, x, w, b)[1],
                starts(branch, x, y, c, settings, lower, upper),
                lower,
                upper,
                settings.delta,
                settings.optimizer,
            )
        ]
    best = select(attempts, settings.tie_rtol)
    return ExtensionFit(P, U, y, c, settings, found, attempts, best)
