"""The KID power law: its curve, coordinates, Jacobian, starts, tie rule and fit, on synthetic
data."""

from __future__ import annotations

import collections
import math

import numpy as np
import pytest

from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import power_law as PL

U_REF = 800.0
TRUE = {  # in the units of y
    "F_ref": 2e-4,
    "A_ref": 5e-3,
    "alpha_ref": 0.3,
    "beta_F": 0.4,
    "beta_A": -0.3,
    "beta_alpha": 0.2,
}
# Few starts, so that a fit takes a fraction of a second.
SMALL = PL.Settings(
    extension=PL.Grid(F=(0.5,), alpha=(0.3,), reducible=(1.0,)),
    benchmark=PL.Grid(F=(0.5,), alpha=(0.1, 0.3), reducible=(1.0,)),
    extra=PL.Grid(F=(0.5,), alpha=(0.7,), reducible=(1.0,)),
    effects=((0.0, 0.0, 0.0), (0.5, -0.5, 0.3)),
    floor_effects=((0.0, 0.0),),
    amplitude_F=(1.0,),
    amplitude_beta_F=(0.0,),
)
BRANCHES = [(m, b) for m in PL.MODELS for b in PL.BRANCHES]


def grid() -> tuple[np.ndarray, np.ndarray]:
    """Exposures and counts: each rung's U at 10 exposures spanning 2.5 decades."""
    U = np.repeat([100.0, 400.0, 1600.0, 6400.0], 10)
    P = np.round(U * np.tile(np.logspace(-1, 1.5, 10), 4))
    return P, U


def noise(n: int, size: float) -> np.ndarray:
    """Fixed noise in [-size, size]: no random generator, so the data never change."""
    return size * ((37 * np.arange(n)) % 101 - 50) / 50


def natural(model: str, branch: str) -> dict[str, float]:
    """TRUE on a branch, on the fit's scale (times 1000)."""
    nat = TRUE | {"F_ref": 0.2, "A_ref": 5.0}
    if model == "benchmark":
        nat |= {"beta_F": 0.0, "beta_A": 0.0, "beta_alpha": 0.0}
    floor, amplitude = PL.TERMS[branch]
    nat |= {} if floor else {"F_ref": 0.0}
    nat |= {} if amplitude else {"A_ref": 0.0}
    return nat | dict.fromkeys(PL.non_estimable(model, branch), math.nan)


def coordinates() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    P, U = grid()
    lnP = np.log(P)
    return P, U, np.log10(U) - np.log10(U_REF), float(np.mean(lnP))


# --- the curve -----------------------------------------------------------------------------------


def test_the_benchmark_does_not_depend_on_U() -> None:
    flat = TRUE | {"beta_F": 0.0, "beta_A": 0.0, "beta_alpha": 0.0}
    P = np.full(4, 500.0)
    mu = PL.curve_at(P, np.array([10.0, 100.0, 1e3, 1e4]), U_REF, **flat)
    np.testing.assert_array_equal(mu, np.full(4, mu[0]))
    assert mu[0] == pytest.approx(2e-4 + 5e-3 * 500.0**-0.3, rel=1e-14)


def test_a_zero_floor_or_amplitude_leaves_out_its_coefficients() -> None:
    P, U = grid()
    no_floor = TRUE | {"F_ref": 0.0, "beta_F": math.nan}
    want = PL.curve_at(P, U, U_REF, **TRUE) - 2e-4 * np.exp(0.4 * np.log10(U / U_REF))
    np.testing.assert_allclose(PL.curve_at(P, U, U_REF, **no_floor), want, rtol=1e-12)
    no_amplitude = TRUE | {"A_ref": 0.0, "alpha_ref": math.nan, "beta_A": math.nan}
    no_amplitude |= {"beta_alpha": math.nan}
    want = 2e-4 * np.exp(0.4 * np.log10(U / U_REF))
    np.testing.assert_allclose(PL.curve_at(P, U, U_REF, **no_amplitude), want, rtol=1e-14)


@pytest.mark.parametrize(("model", "branch"), BRANCHES)
def test_the_fit_coordinates_give_the_natural_curve(model: str, branch: str) -> None:
    P, U, z, Lbar = coordinates()
    nat = natural(model, branch)
    q = PL.from_natural(nat, branch, Lbar, model)
    assert len(q) == len(PL.FREE[model][branch])
    phi = PL.full(q, model, branch)
    back = PL.to_natural(phi, branch, Lbar, model)
    for p in PL.PARAMS:
        assert back[p] == pytest.approx(nat[p], rel=1e-13, abs=1e-15, nan_ok=True), p
    np.testing.assert_allclose(PL.from_natural(back, branch, Lbar, model), q, rtol=1e-13)
    mu, _, clipped = PL.phi_curve(phi, z, np.log(P), Lbar, branch)
    np.testing.assert_allclose(mu, PL.curve_at(P, U, U_REF, **nat), rtol=1e-13, atol=0)
    assert clipped == 0


@pytest.mark.parametrize(("model", "branch"), [mb for mb in BRANCHES if mb[1] != "zero_both"])
def test_the_jacobian_is_the_central_difference(model: str, branch: str) -> None:
    P, _, z, Lbar = coordinates()
    lnP = np.log(P)
    free = list(PL.FREE[model][branch])
    q = PL.from_natural(natural(model, branch), branch, Lbar, model)
    J = PL.phi_curve(PL.full(q, model, branch), z, lnP, Lbar, branch)[1][:, free]
    for j in range(len(q)):
        step = 1e-6 * max(1.0, abs(q[j]))
        up, dn = q.copy(), q.copy()
        up[j] += step
        dn[j] -= step
        mu = [PL.phi_curve(PL.full(v, model, branch), z, lnP, Lbar, branch)[0] for v in (up, dn)]
        np.testing.assert_allclose(J[:, j], (mu[0] - mu[1]) / (2 * step), rtol=1e-6, atol=1e-9)


def test_clipped_exponents_are_counted_and_have_no_slope() -> None:
    z = coordinates()[2]
    lnP = np.zeros_like(z)
    phi = np.array([0.0, 0.0, 690.0, 20.0, 0.0, 0.0])  # c_A + beta_A z passes 700 at high z
    mu, J, clipped = PL.phi_curve(phi, z, lnP, 0.0, "zero_floor")
    over = 690.0 + 20.0 * z > PL.LOG_CLIP
    assert 0 < clipped == over.sum() < len(z)
    assert (J[over, 2:] == 0).all()
    assert (J[~over, 2] > 0).all()
    assert np.isfinite(mu).all()


# --- starts and selection ------------------------------------------------------------------------


def test_the_start_grids() -> None:
    y = np.linspace(0.1, 2.0, 50)
    s = PL.Settings()
    counts = {  # interior, zero floor, zero amplitude, zero both
        ("extension", False): (144, 40, 9, 1),
        ("extension", True): (405, 75),
        ("benchmark", False): (72, 24, 3, 1),
        ("benchmark", True): (45, 15),
    }
    for (model, extra), want in counts.items():
        got = PL.starts(model, y, s, extra=extra)
        assert collections.Counter(b for b, _ in got) == dict(zip(PL.BRANCHES, want, strict=False))
        assert [b for b, _ in got] == sorted((b for b, _ in got), key=PL.BRANCHES.index)
        assert all(len(q) == len(PL.FREE[model][b]) for b, q in got)
    q10, m50 = np.quantile(y, 0.1), np.median(y)
    first = PL.starts("extension", y, s)[0][1]
    F = 0.2 * q10
    want = [math.log(F), 0.0, math.log(0.5 * max(m50 - F, 0.25 * m50)), 0.0, math.log(0.1), 0.0]
    np.testing.assert_allclose(first, want, rtol=1e-15)


def test_starts_fall_back_when_the_quantiles_are_not_positive() -> None:
    y = np.array([-3.0, -2.0, -1.0, 0.5, 1.0])  # q10 and the median are negative
    s = PL.Settings()
    (_, q), *_ = PL.starts("benchmark", y, s)
    mabs = 1.0
    F = 0.2 * 0.1 * mabs
    np.testing.assert_allclose(q, [math.log(F), math.log(0.5 * 0.5 * mabs), math.log(0.05)])
    zero_amplitude = [q for b, q in PL.starts("benchmark", y, s) if b == "zero_amplitude"]
    np.testing.assert_allclose(zero_amplitude[0], [math.log(0.5 * mabs)])
    with pytest.raises(ValueError, match=r"median \|y\| > 0"):
        PL.starts("extension", np.array([0.0, 0.0, 0.0, 1.0]), s)


def attempt(index: int, n_free: int, objective: float) -> engine.Attempt:
    z = np.zeros(n_free)
    return engine.Attempt(index, z, z, objective, True, z.astype(int), 1, 1)


def test_ties_go_to_fewer_free_parameters_then_the_earlier_start() -> None:
    attempts = [attempt(0, 6, 1.0), attempt(1, 4, 1.0 + 5e-10), attempt(2, 4, 1.0 + 1e-10)]
    assert engine.select(attempts, 1e-9, key=PL.tie_key).index == 1
    attempts.append(attempt(3, 2, 1.0 + 2e-9))  # not a tie
    assert engine.select(attempts, 1e-9, key=PL.tie_key).index == 1
    assert PL.branch_of("extension", 4) == "zero_floor"
    assert PL.branch_of("benchmark", 2) == "zero_floor"


# --- the fit -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fitted() -> PL.PowerLawFit:
    P, U = grid()
    y = PL.curve_at(P, U, U_REF, **TRUE) + noise(len(P), 2e-6)
    return PL.fit(P, U, y, U_REF, SMALL)


def test_the_fit_recovers_the_extension(fitted) -> None:
    f = fitted.extension
    assert (f.branch, f.n_free, f.non_estimable) == ("interior", 6, ())
    for p in PL.PARAMS:
        assert f.params[p] == pytest.approx(TRUE[p], rel=0.02), p
    P, U = grid()
    np.testing.assert_allclose(f.predict(P, U), PL.curve_at(P, U, U_REF, **TRUE), atol=3e-6)
    assert f.objective == pytest.approx(f.best.objective / 1e6, rel=1e-15)
    assert f.objective < fitted.benchmark.objective


def test_each_fit_runs_from_every_start_in_order(fitted) -> None:
    n = {"least_squares": 5, "extension": 5 + 3 + 1, "benchmark": 6 + 2}
    for name, count in n.items():
        f = getattr(fitted, name)
        assert [a.index for a in f.attempts] == list(range(count))
        assert f.n_valid == count
    ls = fitted.least_squares
    last = fitted.extension.attempts[-1]  # started from the least-squares solution
    np.testing.assert_array_equal(last.init, ls.best.params)


def test_the_threshold_comes_from_the_least_squares_residuals(fitted) -> None:
    P, U = grid()
    y = PL.curve_at(P, U, U_REF, **TRUE) + noise(len(P), 2e-6)
    e = y - fitted.least_squares.predict(P, U)
    want = engine.calibrate_delta(e)
    assert fitted.scale.rule == "MAD"
    assert fitted.scale.delta == pytest.approx(want.delta, rel=1e-9)
    assert fitted.scale.delta == pytest.approx(1.345 * fitted.scale.s, rel=1e-15)


def test_a_floor_below_zero_is_fitted_on_the_zero_floor_branch() -> None:
    P, U = grid()
    flat = TRUE | {"F_ref": 0.0, "beta_F": math.nan, "beta_A": 0.0, "beta_alpha": 0.0}
    y = PL.curve_at(P, U, U_REF, **flat) - 2e-5 + noise(len(P), 2e-6)
    f = PL.fit(P, U, y, U_REF, SMALL).benchmark
    assert (f.branch, f.n_free, f.params["F_ref"]) == ("zero_floor", 2, 0.0)
    interior = [a.objective for a in f.attempts if a.valid and len(a.params) == 3]
    assert min(interior) >= f.best.objective * (1 - SMALL.tie_rtol)


@pytest.mark.parametrize(
    ("P", "U", "y", "message"),
    [
        ([0.0, 10.0], [30.0, 300.0], [0.6, 0.7], "P > 0"),
        ([10.0, 20.0], [0.0, 300.0], [0.6, 0.7], "U > 0"),
        ([10.0, 10.0], [30.0], [0.6, 0.7], "same length"),
        ([10.0, 20.0], [30.0, 300.0], [0.6, np.nan], "y must be finite"),
    ],
)
def test_fit_refuses_bad_input(P: list, U: list, y: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PL.fit(np.array(P), np.array(U), np.array(y), U_REF, SMALL)


def test_curve_at_needs_positive_exposure() -> None:
    with pytest.raises(ValueError, match="P > 0"):
        PL.curve_at(np.array([0.0]), np.array([30.0]), U_REF, **TRUE)
