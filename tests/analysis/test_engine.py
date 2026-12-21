"""The multistart engine: delta calibration, linear loss, finite-difference Jacobians, retries and
selection, on synthetic data."""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest
from scipy.optimize import least_squares

from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import richards as R

TRUE = np.array([0.9, 3.0, 4.0, 0.7])
X = np.linspace(2.5, 6.0, 141)
LO = np.array([0.5, 0.01, 0.0, 0.05])
HI = np.array([1.0, 50.0, 10.0, 10.0])
START = np.array([0.85, 2.0, 4.2, 1.0])
DELTA = 0.05
OPT = engine.Optimizer()


@pytest.fixture(scope="module")
def y() -> np.ndarray:
    rng = np.random.default_rng(0)
    return R.curve(X, *TRUE) + rng.normal(0, 0.02, X.size)


def _residuals(y: np.ndarray):
    return lambda q: R.curve(X, *q) - y


def _jacobian(q: np.ndarray) -> np.ndarray:
    return R.jacobian(X, *q)


def _scipy(fun, jac, q0, opt: engine.Optimizer, **loss) -> object:
    return least_squares(
        fun, q0, jac=jac, bounds=(LO, HI), method=opt.method, x_scale=opt.x_scale,
        ftol=opt.ftol, xtol=opt.xtol, gtol=opt.gtol, max_nfev=opt.max_nfev, **loss,
    )  # fmt: skip


# --- Attempt -------------------------------------------------------------------------------------


def test_attempt_positional_construction_keeps_working() -> None:
    a = engine.Attempt(0, np.zeros(2), np.zeros(2), 1.0, True, np.zeros(2, dtype=int))
    assert (a.status, a.nfev) == (0, 0)
    assert math.isnan(a.cond_jac)
    assert a.valid


# --- calibrate_delta -----------------------------------------------------------------------------


def test_calibrate_delta_uses_the_mad() -> None:
    e = np.random.default_rng(1).normal(0, 0.3, 101)
    scale = engine.calibrate_delta(e)
    assert scale.rule == "MAD"
    assert scale.delta == 1.345 * (1.4826022185 * np.median(np.abs(e - np.median(e))))
    assert scale.s == scale.s_mad


def test_calibrate_delta_falls_back_to_the_iqr() -> None:
    e = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, -3.0])  # q75 = 0.5, q25 = 0, exact in binary
    scale = engine.calibrate_delta(e)
    assert (scale.rule, scale.mad) == ("IQR", 0.0)
    assert scale.s == 0.5 / 1.3489795004
    assert scale.delta == 1.345 * scale.s


def test_calibrate_delta_falls_back_to_the_rms() -> None:
    scale = engine.calibrate_delta(np.array([0.0] * 9 + [1.0]))
    assert (scale.rule, scale.s_mad, scale.s_iqr) == ("RMS", 0.0, 0.0)
    assert scale.s == math.sqrt(0.1)


def test_calibrate_delta_degenerate() -> None:
    scale = engine.calibrate_delta(np.zeros(5))
    assert scale.rule == "degenerate"
    assert math.isnan(scale.delta)
    assert math.isnan(scale.s)


def test_calibrate_delta_scales_only_up_to_rounding() -> None:
    e = np.random.default_rng(2).normal(0, 0.3, 100)
    c = 1e-3
    assert engine.calibrate_delta(c * e).delta == pytest.approx(
        c * engine.calibrate_delta(e).delta, rel=1e-15
    )


# --- loss and Jacobian ---------------------------------------------------------------------------


def test_linear_loss_objective_is_scipy_cost(y: np.ndarray) -> None:
    fun = _residuals(y)
    (a,) = engine.run_multistart(fun, _jacobian, [START], LO, HI, None, OPT, loss="linear")
    res = _scipy(fun, _jacobian, START, OPT, loss="linear")
    assert a.valid
    np.testing.assert_array_equal(a.params, res.x)
    assert a.objective == pytest.approx(res.cost, rel=1e-12)


def test_huber_default_matches_scipy(y: np.ndarray) -> None:
    fun = _residuals(y)
    (a,) = engine.run_multistart(fun, _jacobian, [START], LO, HI, DELTA, OPT)
    res = _scipy(fun, _jacobian, START, OPT, loss="huber", f_scale=DELTA)
    np.testing.assert_array_equal(a.params, res.x)
    assert a.objective == pytest.approx(res.cost, rel=1e-12)
    assert (a.status, a.nfev) == (res.status, res.nfev)


def test_unknown_loss_is_rejected(y: np.ndarray) -> None:
    with pytest.raises(ValueError, match="unknown loss"):
        engine.run_multistart(_residuals(y), _jacobian, [START], LO, HI, DELTA, OPT, loss="l1")


def test_finite_difference_jacobian_matches_the_analytic_fit(y: np.ndarray) -> None:
    fun = _residuals(y)
    (exact,) = engine.run_multistart(fun, _jacobian, [START], LO, HI, DELTA, OPT)
    (fd,) = engine.run_multistart(fun, "3-point", [START], LO, HI, DELTA, OPT)
    assert exact.valid
    assert fd.valid
    np.testing.assert_allclose(fd.params, exact.params, rtol=0, atol=1e-6)
    res = _scipy(fun, "3-point", START, OPT, loss="huber", f_scale=DELTA)
    assert math.isfinite(fd.cond_jac)
    assert fd.cond_jac == engine.condition_number(res.jac)
    assert fd.nfev > 0


def test_condition_number_formula() -> None:
    j = np.array([[1.0, 0.0], [0.0, 1e-3], [0.0, 0.0]])
    assert engine.condition_number(j) == 1.0  # column scaling removes the 1e-3
    j = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-6]])
    jn = j / np.linalg.norm(j, axis=0)
    assert engine.condition_number(j) == pytest.approx(np.linalg.cond(jn), rel=1e-6)
    assert engine.condition_number(np.array([[1.0, 0.0], [0.0, 0.0]])) == math.inf


# --- start_retry ---------------------------------------------------------------------------------


def test_start_retry_valid_main_needs_no_retry(y: np.ndarray) -> None:
    out = engine.start_retry(
        _residuals(y), _jacobian, START, engine.Retry(TRUE), LO, HI, DELTA, OPT
    )
    assert len(out.attempts) == 1
    assert out.reason is None
    assert out.best is out.attempts[0]


def test_start_retry_after_non_finite_residuals(y: np.ndarray) -> None:
    def fun(q: np.ndarray) -> np.ndarray:
        return np.full(X.size, np.nan) if q[3] > 5 else R.curve(X, *q) - y

    main = np.array([0.85, 2.0, 4.2, 8.0])
    out = engine.start_retry(fun, _jacobian, main, engine.Retry(START), LO, HI, DELTA, OPT)
    first, second = out.attempts
    assert out.reason == "invalid first fit"
    assert first.status == -99
    assert not first.valid
    assert (second.index, out.best) == (1, second)
    assert second.valid


def test_start_retry_custom_trigger_adopts_only_a_better_retry(y: np.ndarray) -> None:
    fun = _residuals(y)
    loose = engine.Optimizer(ftol=0.5, xtol=0.5, gtol=0.5)
    always = lambda a: "worse than comparator"  # noqa: E731
    far = np.array([0.6, 1.0, 5.0, 2.0])

    better = engine.start_retry(
        fun, _jacobian, far, engine.Retry(far, OPT), LO, HI, DELTA, loose, needs_retry=always
    )
    first, second = better.attempts
    assert first.valid
    assert second.objective < first.objective
    assert better.best is second
    assert better.reason == "worse than comparator"

    worse = engine.start_retry(
        fun, _jacobian, far, engine.Retry(far, loose), LO, HI, DELTA, OPT, needs_retry=always
    )
    first, second = worse.attempts
    assert second.valid
    assert second.objective > first.objective
    assert worse.best is first


def test_start_retry_judges_each_attempt_after_finish(y: np.ndarray) -> None:
    """`finish` runs on each attempt before the trigger and the adoption see it."""
    calls = []

    def finish(a: engine.Attempt) -> engine.Attempt:
        calls.append(a.index)
        if len(calls) > 1:
            return a
        params = a.params.copy()
        params[0] = 1.0  # moves the main fit onto H = 1, at a cost
        return dataclasses.replace(a, params=params, objective=a.objective + 1.0)

    trigger = lambda a: "on H = 1" if a.params[0] == 1.0 else None  # noqa: E731
    out = engine.start_retry(
        _residuals(y), _jacobian, START, engine.Retry(START), LO, HI, DELTA, OPT,
        needs_retry=trigger, finish=finish,
    )  # fmt: skip
    first, second = out.attempts
    assert calls == [0, 0]  # the retry is numbered 1 after its finish
    assert first.params[0] == 1.0
    assert out.reason == "on H = 1"
    assert second.index == 1
    assert second.objective == pytest.approx(first.objective - 1.0, rel=1e-12)
    assert out.best is second


def test_start_retry_with_nothing_acceptable(y: np.ndarray) -> None:
    out = engine.start_retry(
        _residuals(y), _jacobian, START, engine.Retry(TRUE), LO, HI, DELTA, OPT,
        acceptable=lambda a: False,
    )  # fmt: skip
    assert len(out.attempts) == 2
    assert out.best is None
    assert out.reason == "invalid first fit"


def test_start_retry_optimizer_override_reaches_scipy(y: np.ndarray) -> None:
    out = engine.start_retry(
        _residuals(y), _jacobian, START, engine.Retry(START, OPT), LO, HI, DELTA,
        engine.Optimizer(max_nfev=1),
    )  # fmt: skip
    first, second = out.attempts
    assert not first.valid
    assert first.nfev <= 1
    assert out.best is second
    assert second.nfev > 1


def test_start_retry_linear_loss_accepts_no_delta(y: np.ndarray) -> None:
    out = engine.start_retry(
        _residuals(y), _jacobian, START, engine.Retry(TRUE), LO, HI, None, OPT, loss="linear"
    )
    res = _scipy(_residuals(y), _jacobian, START, OPT, loss="linear")
    assert out.best.objective == pytest.approx(res.cost, rel=1e-12)


# --- select --------------------------------------------------------------------------------------


def _attempt(index: int, objective: float, success: bool = True) -> engine.Attempt:
    return engine.Attempt(
        index, np.zeros(2), np.zeros(2), objective, success, np.zeros(2, dtype=int)
    )


def test_select_tie_key_prefers_fewest_free_in_any_order() -> None:
    attempts = [_attempt(0, 1.0), _attempt(1, 1.0 + 5e-10), _attempt(2, 1.0 + 2e-10)]
    n_free = {0: 4, 1: 2, 2: 3}
    for order in itertools.permutations(attempts):
        best = engine.select(order, 1e-9, key=lambda a: (n_free[a.index], a.index))
        assert best.index == 1
    assert engine.select(attempts, 1e-9).index == 0


def test_select_valid_predicate_excludes_the_lowest() -> None:
    attempts = [_attempt(0, 0.5), _attempt(1, 2.0), _attempt(2, 1.0)]
    assert engine.select(attempts, 1e-9, valid=lambda a: a.valid and a.index != 0).index == 2
    assert engine.select(attempts, 1e-9, valid=lambda a: False) is None


def test_select_zero_minimum_ties_only_exact_zeros() -> None:
    attempts = [_attempt(0, 1e-310), _attempt(1, 0.0), _attempt(2, 0.0)]
    assert engine.select(attempts, 1e-9).index == 1
