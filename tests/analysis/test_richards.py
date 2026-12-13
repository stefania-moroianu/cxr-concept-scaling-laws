"""Richards curve maths, the multistart engine and the fit, on synthetic data."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.special import expit

from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import richards as R

TRUE = {"H": 0.9, "k": 3.0, "x0": 4.0, "nu": 0.7}
X = np.linspace(2.5, 6.0, 141)
NUS = [0.1, 0.7, 3.0, 10.0]


# --- the curve -----------------------------------------------------------------------------------


@pytest.mark.parametrize("nu", [*NUS, 1.0])
def test_stable_curve_matches_the_formula(nu: float) -> None:
    p = TRUE | {"nu": nu}
    direct = 0.5 + (p["H"] - 0.5) * (1 + nu * np.exp(-p["k"] * (X - p["x0"]))) ** (-1 / nu)
    np.testing.assert_allclose(R.curve(X, **p), direct, rtol=0, atol=1e-14)


def test_nu_one_is_the_logistic() -> None:
    p = TRUE | {"nu": 1.0}
    logistic = 0.5 + (p["H"] - 0.5) * expit(p["k"] * (X - p["x0"]))
    np.testing.assert_allclose(R.curve(X, **p), logistic, rtol=0, atol=1e-15)


def test_asymptotes_and_zero_exposure() -> None:
    assert R.curve(np.array([-50.0]), **TRUE)[0] == 0.5
    assert R.curve(np.array([50.0]), **TRUE)[0] == pytest.approx(TRUE["H"], abs=1e-15)
    np.testing.assert_array_equal(R.curve_at_exposure(np.array([0.0, 0.0]), **TRUE), [0.5, 0.5])


@pytest.mark.parametrize("nu", NUS)
def test_jacobian_matches_central_differences(nu: float) -> None:
    q = np.array([TRUE["H"], TRUE["k"], TRUE["x0"], nu])
    J = R.jacobian(X, *q)
    for j in range(4):
        h = 1e-6 * max(1.0, abs(q[j]))
        up, down = q.copy(), q.copy()
        up[j] += h
        down[j] -= h
        numeric = (R.curve(X, *up) - R.curve(X, *down)) / (2 * h)
        np.testing.assert_allclose(J[:, j], numeric, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("nu", NUS)
def test_x0_is_the_inflection(nu: float) -> None:
    p = TRUE | {"nu": nu}
    x0 = p["x0"]
    assert R.curve(np.array([x0]), **p)[0] == pytest.approx(
        R.value_at_inflection(p["H"], nu), abs=1e-15
    )
    h = 1e-5
    lo, _, hi = R.curve(np.array([x0 - h, x0, x0 + h]), **p)
    slope = R.max_slope_per_decade(p["H"], p["k"], nu)
    assert (hi - lo) / (2 * h) == pytest.approx(slope, rel=1e-6)

    def second_difference(x: float, e: float = 1e-3) -> float:
        a, b, c = R.curve(np.array([x - e, x, x + e]), **p)
        return a - 2 * b + c

    assert second_difference(x0 - 0.05) > 0 > second_difference(x0 + 0.05)


@pytest.mark.parametrize("tau", [0.5 + 1e-7, 0.6, 0.75, TRUE["H"] - 1e-7])
@pytest.mark.parametrize("nu", NUS)
def test_crossing_inverts_the_curve(tau: float, nu: float) -> None:
    p = TRUE | {"nu": nu}
    x = R.crossing(tau, **p)
    assert R.curve(np.array([x]), **p)[0] == pytest.approx(tau, abs=1e-12)


@pytest.mark.parametrize("tau", [0.4, 0.5, TRUE["H"], 0.95, math.nan])
def test_no_crossing_outside_the_open_range(tau: float) -> None:
    assert math.isnan(R.crossing(tau, **TRUE))


def test_crossing_statuses() -> None:
    q, support = tuple(TRUE.values()), (3.0, 5.0)

    def status(tau: float, s: tuple[float, float] = support) -> str:
        return R.classify_crossing(tau, q, s, 1e-9).status

    assert status(math.nan) == "reference_unavailable"
    assert status(0.5) == "reference_at_or_below_lower_asymptote"
    assert status(0.95) == "no_finite_crossing_reference_ge_H"
    assert status(0.7) == "within_support"
    assert status(0.7, (4.5, 5.0)) == "extrapolated_below_support"
    assert status(0.7, (2.0, 3.0)) == "extrapolated_above_support"
    assert R.classify_crossing(0.7, q, support, 1e-9).reconstruction_error <= 1e-9


# --- the engine ----------------------------------------------------------------------------------


def test_huber_sum_is_scipy_cost() -> None:
    rng = np.random.default_rng(0)
    y = R.curve(X, **TRUE) + rng.normal(0, 0.05, X.size)  # residuals on both sides of delta
    res = least_squares(
        lambda q: R.curve(X, *q) - y, np.array([0.85, 2.0, 4.2, 1.0]),
        loss="huber", f_scale=0.05, max_nfev=5,
    )  # fmt: skip
    assert float(np.sum(engine.huber_loss(res.fun, 0.05))) == pytest.approx(res.cost, rel=1e-12)


def _attempt(index: int, objective: float, success: bool = True) -> engine.Attempt:
    return engine.Attempt(
        index, np.zeros(2), np.zeros(2), objective, success, "", np.zeros(2, dtype=int)
    )


def test_select_breaks_ties_by_start_index_in_any_order() -> None:
    attempts = [_attempt(0, 1.0 + 5e-10), _attempt(1, 1.0), _attempt(2, 1.0 + 1e-6)]
    for order in itertools.permutations(attempts):
        assert engine.select(order, tie_rtol=1e-9).index == 0
    assert engine.select(attempts, tie_rtol=0.0).index == 1


def test_select_skips_invalid_attempts() -> None:
    attempts = [_attempt(0, 0.5, success=False), _attempt(1, 2.0), _attempt(2, 1.0)]
    assert engine.select(attempts, 1e-9).index == 2
    assert engine.select(attempts[:1], 1e-9) is None


def test_bound_flags() -> None:
    lo, hi = np.array([0.0, 0.0]), np.array([1.0, 10.0])
    names = ("a", "b")
    assert engine.bound_flags(names, np.array([5e-5, 5.0]), lo, hi, np.zeros(2), 1e-4) == [
        "a_lower"
    ]
    assert engine.bound_flags(names, np.array([0.5, 5.0]), lo, hi, np.array([0, 1]), 1e-4) == [
        "b_upper"
    ]


# --- the fit -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261213)
    P = np.repeat(np.round(10 ** np.linspace(3.0, 5.5, 12)), 4)  # 12 exposures x 4 checkpoints
    return P, R.curve_at_exposure(P, **TRUE) + rng.normal(0, 0.01, P.size)


@pytest.fixture(scope="module")
def fitted(data: tuple[np.ndarray, np.ndarray]) -> R.RichardsFit:
    return R.fit(*data)


def test_fit_recovers_the_curve(fitted: R.RichardsFit) -> None:
    grid = np.linspace(*fitted.support, 200)
    np.testing.assert_allclose(R.curve(grid, **fitted.params), R.curve(grid, **TRUE), atol=0.01)
    assert fitted.rmse < 0.02
    assert fitted.r2 > 0.95


def test_fit_objective_starts_and_bounds(fitted: R.RichardsFit) -> None:
    assert fitted.objective == pytest.approx(
        float(np.sum(engine.huber_loss(fitted.residuals, 0.05))), rel=1e-12
    )
    assert len(fitted.attempts) == 136
    for a in fitted.attempts:
        assert np.all(a.init > fitted.lower)
        assert np.all(a.init < fitted.upper)
        if a.valid:
            assert np.all((a.params >= fitted.lower) & (a.params <= fitted.upper))


def test_zero_exposure_adds_a_constant_only(
    data: tuple[np.ndarray, np.ndarray], fitted: R.RichardsFit
) -> None:
    P, y = data
    with_zeros = R.fit(np.r_[P, 0.0, 0.0], np.r_[y, 0.52, 0.47])
    assert with_zeros.zero_objective == pytest.approx(0.5 * (0.02**2 + 0.03**2))
    np.testing.assert_array_equal(with_zeros.best.params, fitted.best.params)
    assert with_zeros.objective == pytest.approx(fitted.objective + with_zeros.zero_objective)
    assert with_zeros.predict(np.array([0.0]))[0] == 0.5


def test_starts_use_the_midpoint_to_one_and_stay_inside_the_bounds() -> None:
    P = np.repeat(10 ** np.linspace(3.0, 5.0, 5), 4)
    x, y = np.log10(P), np.linspace(0.6, 0.8, P.size)
    lo, hi = R.bounds(x, R.Settings())
    H = {round(float(s[0]), 12) for s in R.starts(x, y, R.Settings(), lo, hi)}
    assert {0.79, round(0.5 * (float(np.quantile(y, 0.95)) + 1.0), 12)} == H
    clipped = R.starts(x, np.ones_like(y), R.Settings(), lo, hi)  # quantile H start of 1.0
    assert all(np.all(s > lo) and np.all(s < hi) for s in clipped)


@pytest.mark.parametrize(
    ("P", "y", "message"),
    [
        ([1e3, np.nan, 1e5], [0.6, 0.7, 0.8], "P must be finite and non-negative"),
        ([1e3, -1.0, 1e5], [0.6, 0.7, 0.8], "P must be finite and non-negative"),
        ([1e3, 1e4, 1e5], [0.6, np.inf, 0.8], "y must be finite"),
        ([0.0, 0.0], [0.5, 0.5], "no observation with positive exposure"),
        ([1e3, 1e4], [0.6, 0.7, 0.8], "same length"),
    ],
)
def test_fit_refuses_bad_input(P: list, y: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        R.fit(np.array(P), np.array(y))


def test_without_a_valid_start_every_summary_says_so() -> None:
    P = np.repeat(10 ** np.linspace(3.0, 5.0, 5), 4)
    f = R.fit(P, R.curve_at_exposure(P, **TRUE), R.Settings(nu=(1.0, 1.0)))  # empty nu range
    assert f.best is None
    assert math.isnan(f.objective)
    for get in (lambda: f.params, lambda: f.rmse, lambda: f.crossing(0.7)):
        with pytest.raises(ValueError, match="no valid fit"):
            get()


def test_r2_is_undefined_for_constant_y() -> None:
    P = np.repeat(10 ** np.linspace(3.0, 5.0, 5), 4)
    assert math.isnan(R.fit(P, np.full(P.size, 0.7)).r2)
