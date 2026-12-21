"""A power law in exposure whose floor, amplitude and exponent change with U (the KID fits).

    mu = F(U) + A(U) P^(-alpha(U))
    z = log10 U - log10 U_ref
    F(U) = F_ref exp(beta_F z),  A(U) = A_ref exp(beta_A z),  alpha(U) = alpha_ref exp(beta_alpha z)

U and U_ref are as in `richards_extension`. The benchmark has every beta 0: the same curve
F + A P^(-alpha) at every U. F_ref and A_ref are at least 0, alpha_ref is positive and the betas
are free. F = 0 and A = 0 are branches of their own, with fewer free parameters; there the
coefficients that do not enter the curve are undefined (NaN).

The fit runs on y times `Settings.response_factor`, in phi = (ln F_ref, beta_F, c_A, beta_A,
ln alpha_ref, beta_alpha) with c_A = ln A_ref - alpha_ref Lbar and Lbar the mean ln P of the
fitted observations: one to one with the natural parameters, with c_A and alpha_ref not nearly
collinear. There are no bounds. Every reported number is in the units of y.

Each series is fitted three times, each time from every start of every branch: a least-squares
fit of the extension, whose residuals set the Huber threshold, then the extension (also from the
least-squares solution) and the benchmark, both with that threshold.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from chexscale.analysis.scaling.engine import (
    Attempt,
    Loss,
    Optimizer,
    Scale,
    calibrate_delta,
    huber_loss,
    run_multistart,
    select,
)

PARAMS = ("F_ref", "A_ref", "alpha_ref", "beta_F", "beta_A", "beta_alpha")
MODELS = ("extension", "benchmark")
BRANCHES = ("interior", "zero_floor", "zero_amplitude", "zero_both")
# Free coordinates of phi on each branch.
FREE = {
    "extension": {
        "interior": (0, 1, 2, 3, 4, 5),
        "zero_floor": (2, 3, 4, 5),
        "zero_amplitude": (0, 1),
        "zero_both": (),
    },
    "benchmark": {
        "interior": (0, 2, 4),
        "zero_floor": (2, 4),
        "zero_amplitude": (0,),
        "zero_both": (),
    },
}
TERMS = {  # (floor, amplitude) in the curve
    "interior": (True, True),
    "zero_floor": (False, True),
    "zero_amplitude": (True, False),
    "zero_both": (False, False),
}
UNDEFINED = {
    "interior": (),
    "zero_floor": ("beta_F",),
    "zero_amplitude": ("alpha_ref", "beta_A", "beta_alpha"),
    "zero_both": ("alpha_ref", "beta_F", "beta_A", "beta_alpha"),
}
LOG_CLIP = 700.0  # exponents are clipped here; a fit that reaches it is not valid


def non_estimable(model: str, branch: str) -> tuple[str, ...]:
    """The coefficients a branch leaves undefined; the benchmark's betas are 0 on every branch."""
    names = UNDEFINED[branch]
    return names if model == "extension" else tuple(n for n in names if n == "alpha_ref")


def branch_of(model: str, n_free: int) -> str:
    return next(b for b, free in FREE[model].items() if len(free) == n_free)


def tie_key(a: Attempt) -> tuple[int, int]:
    """Among tied attempts: fewer free parameters, then the earlier start."""
    return len(a.params), a.index


# --- the curve -----------------------------------------------------------------------------------


def curve_at(
    P: np.ndarray,
    U: np.ndarray,
    U_ref: float,
    F_ref: float,
    A_ref: float,
    alpha_ref: float,
    beta_F: float,
    beta_A: float,
    beta_alpha: float,
) -> np.ndarray:
    """mu at exposure P > 0 and count U. A zero floor or amplitude leaves out its coefficients."""
    P, U = np.asarray(P, dtype=np.float64), np.asarray(U, dtype=np.float64)
    if not (P > 0).all():
        raise ValueError("the power law needs P > 0")
    z = np.log10(U) - np.log10(U_ref)
    mu = np.zeros(np.broadcast(z, P).shape)
    if F_ref > 0:
        mu = mu + F_ref * np.exp(beta_F * z)
    if A_ref > 0:
        mu = mu + A_ref * np.exp(beta_A * z - alpha_ref * np.exp(beta_alpha * z) * np.log(P))
    return mu


def phi_curve(
    phi: np.ndarray,
    z: np.ndarray,
    lnP: np.ndarray,
    Lbar: float,
    branch: str,
    jacobian: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """mu, its Jacobian in the six coordinates of phi (None without `jacobian`), and the number
    of exponents clipped at LOG_CLIP.

    With R = exp(c_A + beta_A z - alpha(U) ln P + alpha_ref Lbar), the reducible term:
    dR/dc_A = R, dR/dbeta_A = z R, dR/dln alpha_ref = R (alpha_ref Lbar - alpha(U) ln P) and
    dR/dbeta_alpha = -R alpha(U) z ln P. Where R is clipped, its derivatives are 0.
    """
    lnF, bF, cA, bA, lna, bal = (float(v) for v in phi)
    floor, amplitude = TERMS[branch]
    mu = np.zeros(z.shape[0])
    J = np.zeros((z.shape[0], 6)) if jacobian else None
    clipped = 0
    with np.errstate(over="ignore", invalid="ignore"):
        if floor:
            gF = lnF + bF * z
            clipped += int(np.count_nonzero(gF > LOG_CLIP))
            Fz = np.exp(np.minimum(gF, LOG_CLIP))
            mu += Fz
            if J is not None:
                J[:, 0] = Fz
                J[:, 1] = z * Fz
        if amplitude:
            a = math.exp(min(lna, LOG_CLIP))
            az = a * np.exp(np.minimum(bal * z, LOG_CLIP))
            g = cA + bA * z - (az * lnP - a * Lbar)
            over = g > LOG_CLIP
            clipped += int(np.count_nonzero(over))
            R = np.exp(np.minimum(g, LOG_CLIP))
            mu += R
            if J is not None:
                Rj = np.where(over, 0.0, R)
                J[:, 2] = Rj
                J[:, 3] = z * Rj
                J[:, 4] = Rj * (-(az * lnP) + a * Lbar)
                J[:, 5] = Rj * (-az * z * lnP)
    return mu, J, clipped


# --- coordinates ---------------------------------------------------------------------------------


def full(q: np.ndarray, model: str, branch: str) -> np.ndarray:
    """phi from a branch's free coordinates; the others are 0."""
    phi = np.zeros(6)
    free = FREE[model][branch]
    if free:
        phi[np.asarray(free)] = q
    return phi


def to_natural(phi: np.ndarray, branch: str, Lbar: float, model: str) -> dict[str, float]:
    lnF, bF, cA, bA, lna, bal = (float(v) for v in phi)
    floor, amplitude = TERMS[branch]
    nat = dict.fromkeys(PARAMS, 0.0)
    if floor:
        nat["F_ref"] = math.exp(lnF) if lnF < LOG_CLIP else math.inf
        nat["beta_F"] = bF
    if amplitude:
        a = math.exp(lna)
        lnA = cA + a * Lbar
        nat |= {"A_ref": math.exp(lnA) if lnA < LOG_CLIP else math.inf, "alpha_ref": a}
        nat |= {"beta_A": bA, "beta_alpha": bal}
    if model == "benchmark":
        nat |= {"beta_F": 0.0, "beta_A": 0.0, "beta_alpha": 0.0}
    return nat | dict.fromkeys(non_estimable(model, branch), math.nan)


def from_natural(nat: dict[str, float], branch: str, Lbar: float, model: str) -> np.ndarray:
    """The free coordinates of phi."""
    floor, amplitude = TERMS[branch]
    phi = np.zeros(6)
    if floor:
        phi[:2] = math.log(nat["F_ref"]), nat["beta_F"]
    if amplitude:
        a = nat["alpha_ref"]
        phi[2:] = math.log(nat["A_ref"]) - a * Lbar, nat["beta_A"], math.log(a), nat["beta_alpha"]
    return phi[list(FREE[model][branch])]


# --- settings and starts -------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """Starts: F at multiples of q10, the 10th percentile of y (0.1 median |y| if q10 <= 0);
    alpha; and the reducible term at Lbar at multiples of the gap between the median m50 of y and
    F (0.25 m50 at least; 0.5 median |y| if m50 <= 0)."""

    F: tuple[float, ...]
    alpha: tuple[float, ...]
    reducible: tuple[float, ...]


@dataclass(frozen=True)
class Settings:
    """Fit settings; the defaults are the paper's. The `extra` grid is added to the final fits of
    both models. Effects are (beta_F, beta_A, beta_alpha) on the extension's interior branch and
    (beta_A, beta_alpha) on its zero-floor branch. On the zero-amplitude branch F starts at
    multiples of the median of y (or of median |y| if that is not positive)."""

    optimizer: Optimizer = field(
        default_factory=lambda: Optimizer(ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=20000)
    )
    response_factor: float = 1000.0
    tie_rtol: float = 1e-9
    extension: Grid = Grid(F=(0.2, 0.8), alpha=(0.1, 0.3, 0.7, 1.5), reducible=(0.5, 2.0))
    benchmark: Grid = Grid(
        F=(0.2, 0.5, 0.8),
        alpha=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5),
        reducible=(0.5, 1.0, 2.0),
    )
    extra: Grid = Grid(
        F=(0.05, 0.5, 1.0), alpha=(0.05, 0.2, 0.5, 1.0, 2.5), reducible=(0.25, 1.0, 4.0)
    )
    effects: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, -0.5, 0.0),
        (0.0, 0.0, 0.3), (0.0, 0.0, -0.3), (0.5, -0.5, 0.3), (-0.5, 0.5, -0.3),
    )  # fmt: skip
    floor_effects: tuple[tuple[float, float], ...] = (
        (0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.3), (0.0, -0.3),
    )  # fmt: skip
    amplitude_F: tuple[float, ...] = (0.5, 1.0, 1.5)
    amplitude_beta_F: tuple[float, ...] = (0.0, 0.5, -0.5)


def starts(
    model: str, y: np.ndarray, settings: Settings, extra: bool = False
) -> list[tuple[str, np.ndarray]]:
    """(branch, free coordinates) in fitting order: interior, zero floor, then (unless `extra`)
    zero amplitude and zero both."""
    y = np.asarray(y, dtype=np.float64)
    q10, m50 = float(np.quantile(y, 0.10)), float(np.median(y))
    mabs = float(np.median(np.abs(y)))
    if not mabs > 0:
        raise ValueError("the starts need median |y| > 0")
    q10 = q10 if q10 > 0 else 0.1 * mabs

    def gap(F: float) -> float:
        return max(m50 - F, 0.25 * m50) if m50 > 0 else 0.5 * mabs

    grid = settings.extra if extra else getattr(settings, model)
    ext = model == "extension"
    out = []
    for f, a, r in itertools.product(grid.F, grid.alpha, grid.reducible):
        F = f * q10
        cA = math.log(r * gap(F))
        if ext:
            out += [
                ("interior", np.array([math.log(F), bF, cA, bA, math.log(a), bal]))
                for bF, bA, bal in settings.effects
            ]
        else:
            out.append(("interior", np.array([math.log(F), cA, math.log(a)])))
    for a, r in itertools.product(grid.alpha, grid.reducible):
        cA = math.log(r * gap(0.0))
        if ext:
            out += [
                ("zero_floor", np.array([cA, bA, math.log(a), bal]))
                for bA, bal in settings.floor_effects
            ]
        else:
            out.append(("zero_floor", np.array([cA, math.log(a)])))
    if not extra:
        level = m50 if m50 > 0 else mabs
        betas = settings.amplitude_beta_F if ext else (None,)
        for f, bF in itertools.product(settings.amplitude_F, betas):
            lnF = math.log(f * level)
            out.append(("zero_amplitude", np.array([lnF, bF] if ext else [lnF])))
        out.append(("zero_both", np.empty(0)))
    return out


# --- the fit -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Data:
    """A series on the fit's scale: y times the response factor, z, ln P and its mean Lbar."""

    y: np.ndarray
    z: np.ndarray
    lnP: np.ndarray
    Lbar: float

    def curve(self, q: np.ndarray, model: str, branch: str, jacobian: bool = True) -> tuple:
        return phi_curve(full(q, model, branch), self.z, self.lnP, self.Lbar, branch, jacobian)


def _run(
    model: str,
    branch: str,
    qs: list[np.ndarray],
    d: _Data,
    loss: Loss,
    delta: float | None,
    optimizer: Optimizer,
) -> list[Attempt]:
    """Fit from each start of one branch. With no free coordinates the curve is 0."""
    free = list(FREE[model][branch])
    if not free:
        e = -d.y
        obj = float(np.sum(huber_loss(e, delta))) if loss == "huber" else 0.5 * float(np.sum(e * e))
        empty = np.empty(0)
        return [
            Attempt(i, empty, empty, obj, True, empty.astype(int), 1, 1) for i in range(len(qs))
        ]
    inf = np.full(len(free), np.inf)
    with np.errstate(over="ignore", invalid="ignore"):  # far from the data, costs overflow
        return run_multistart(
            lambda q: d.curve(q, model, branch, jacobian=False)[0] - d.y,
            lambda q: d.curve(q, model, branch)[1][:, free],
            qs,
            -inf,
            inf,
            delta,
            optimizer,
            loss=loss,
        )


def _attempts(
    model: str,
    starts: list[tuple[str, np.ndarray]],
    d: _Data,
    loss: Loss,
    delta: float | None,
    optimizer: Optimizer,
) -> list[Attempt]:
    """Fit from every start, numbered in start order."""
    out: list[Attempt] = []
    for branch, group in itertools.groupby(starts, key=lambda s: s[0]):
        qs = [q for _, q in group]
        got = _run(model, branch, qs, d, loss, delta, optimizer)
        out += [dataclasses.replace(a, index=a.index + len(out)) for a in got]
    return out


@dataclass(frozen=True, eq=False)
class ModelFit:
    """One model's fit to one series. Objectives are in the units of y squared."""

    model: str
    U_ref: float
    Lbar: float
    factor: float  # the response factor the fit ran with
    attempts: list[Attempt]
    best: Attempt | None  # None when no start gave a valid fit
    n_valid: int

    @property
    def branch(self) -> str:
        if self.best is None:
            raise ValueError("no valid fit")
        return branch_of(self.model, len(self.best.params))

    @property
    def n_free(self) -> int:
        return len(FREE[self.model][self.branch])

    @property
    def phi(self) -> np.ndarray:
        return full(self.best.params, self.model, self.branch)

    @property
    def params(self) -> dict[str, float]:
        nat = to_natural(self.phi, self.branch, self.Lbar, self.model)
        return nat | {"F_ref": nat["F_ref"] / self.factor, "A_ref": nat["A_ref"] / self.factor}

    @property
    def non_estimable(self) -> tuple[str, ...]:
        return non_estimable(self.model, self.branch)

    @property
    def objective(self) -> float:
        return self.best.objective / self.factor**2

    def predict(self, P: np.ndarray, U: np.ndarray) -> np.ndarray:
        return curve_at(P, U, self.U_ref, **self.params)


@dataclass(frozen=True, eq=False)
class PowerLawFit:
    """The least-squares fit, the Huber threshold its residuals give (in the units of y), and the
    extension and benchmark fitted with it."""

    least_squares: ModelFit
    scale: Scale
    extension: ModelFit
    benchmark: ModelFit

    @property
    def models(self) -> dict[str, ModelFit]:
        return {"extension": self.extension, "benchmark": self.benchmark}


def fit(
    P: np.ndarray, U: np.ndarray, y: np.ndarray, U_ref: float, settings: Settings | None = None
) -> PowerLawFit:
    """Fit one series. Valid attempts end with finite parameters and objective, scipy status
    >= 1 and no clipped exponent. The lowest objective wins; objectives within `tie_rtol` of it
    are ties, won by the branch with fewer free parameters, then the earlier start."""
    settings = settings or Settings()
    P, U, y = (np.asarray(v, dtype=np.float64) for v in (P, U, y))
    if P.ndim != 1 or not P.shape == U.shape == y.shape:
        raise ValueError("P, U and y must be 1-D arrays of the same length")
    if not (np.isfinite(P).all() and (P > 0).all()):
        raise ValueError("the power law needs finite P > 0")
    if not (np.isfinite(U).all() and (U > 0).all()):
        raise ValueError("the power law needs finite U > 0")
    if not np.isfinite(y).all():
        raise ValueError("y must be finite")
    factor = settings.response_factor
    lnP = np.log(P)
    d = _Data(y * factor, np.log10(U) - np.log10(U_ref), lnP, float(np.mean(lnP)))

    def one(model: str, starts: list, loss: Loss, delta: float | None, name: str) -> ModelFit:
        attempts = _attempts(model, starts, d, loss, delta, settings.optimizer)
        ok = [
            a.valid and d.curve(a.params, model, branch_of(model, len(a.params)), False)[2] == 0
            for a in attempts
        ]
        best = select(
            [a for a, v in zip(attempts, ok, strict=True) if v],
            settings.tie_rtol,
            key=tie_key,
        )
        if best is None:
            raise ValueError(f"no valid {name} fit from any of {len(attempts)} starts")
        return ModelFit(model, U_ref, d.Lbar, factor, attempts, best, sum(ok))

    ls = one("extension", starts("extension", d.y, settings), "linear", None, "least-squares")
    scale = calibrate_delta(
        (d.y - d.curve(ls.best.params, "extension", ls.branch, False)[0]) / factor
    )
    if scale.rule == "degenerate":
        raise ValueError("the least-squares residuals are all zero: no Huber threshold")
    fits = {}
    for model in MODELS:
        s = starts(model, d.y, settings) + starts(model, d.y, settings, extra=True)
        if model == "extension":
            s.append((ls.branch, ls.best.params.copy()))
        fits[model] = one(model, s, "huber", scale.delta * factor, model)
    return PowerLawFit(ls, scale, fits["extension"], fits["benchmark"])
