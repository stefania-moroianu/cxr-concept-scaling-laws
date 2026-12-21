"""The Vendi models: the sigmoid and its linear comparator, coordinates, starts, the threshold,
the flat branch, retries and fit, on synthetic data."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import vendi as V

U_REF = 800.0
TRUE = {"L": 0.3, "G_ref": 0.7, "k_ref": 2.5, "a": 2.8, "beta_H": 0.4, "beta_k": -0.2}
TRUE |= {"beta_x": 0.3}
RUNGS = (100.0, 400.0, 1600.0, 6400.0)
Z_RANGE = (float(V.z_of(RUNGS[0], U_REF)), float(V.z_of(RUNGS[-1], U_REF)))


def grid() -> tuple[np.ndarray, np.ndarray]:
    """Exposures and counts: each rung's U at 12 exposures spanning 2.5 decades."""
    U = np.repeat(RUNGS, 12)
    P = np.round(U * np.tile(np.logspace(-1, 1.5, 12), len(RUNGS)))
    return P, U


def noise(n: int, size: float) -> np.ndarray:
    """Fixed noise in [-size, size]: no random generator, so the data never change."""
    return size * ((37 * np.arange(n)) % 101 - 50) / 50


def series(size: float = 0.01, **params: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    P, U = grid()
    return P, U, V.curve_at(P, U, U_REF, 1.0, **(TRUE | params)) + noise(len(P), size)


@pytest.fixture(scope="module")
def fitted() -> V.VendiFit:
    P, U, y = series()
    return V.fit(P, U, y, U_REF, Z_RANGE)


# --- the curves ----------------------------------------------------------------------------------


def test_the_sigmoid_rises_from_its_floor_to_its_plateau() -> None:
    z = np.array([-1.0, 0.0, 1.0])
    G = TRUE["G_ref"] * np.exp(TRUE["beta_H"] * z)
    low, high = V.curve(np.full(3, -20.0), z, **TRUE), V.curve(np.full(3, 30.0), z, **TRUE)
    np.testing.assert_allclose(low, TRUE["L"], rtol=1e-12)
    np.testing.assert_allclose(high, TRUE["L"] + G, rtol=1e-12)
    x0 = TRUE["a"] + TRUE["beta_x"] * z
    np.testing.assert_allclose(V.curve(x0, z, **TRUE), TRUE["L"] + G / 2, rtol=1e-14)


def test_a_flat_sigmoid_is_its_floor() -> None:
    flat = dict.fromkeys(V.SIGMOID, math.nan) | {"L": 0.4, "G_ref": 0.0}
    np.testing.assert_array_equal(V.curve(np.linspace(1, 6, 5), np.zeros(5), **flat), 0.4)


def test_the_comparator_is_linear_in_xL_z_and_their_product() -> None:
    xL, z = np.linspace(-2.0, 2.0, 9), np.linspace(1.0, -1.0, 9)
    c = {"aL": 0.5, "bL": 0.2, "cL": -0.1, "dL": 0.03}
    want = c["aL"] + c["bL"] * xL + c["cL"] * z + c["dL"] * xL * z
    np.testing.assert_allclose(V.linear(xL, z, **c), want, rtol=1e-14)
    P, U = 10 ** (xL + 3.5), U_REF * 10**z
    p = dict.fromkeys(V.SIGMOID, math.nan) | c  # ignores the sigmoid's
    got = V.curve_at(P, U, U_REF, 10**3.5, "linear", **p)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_the_curves_need_positive_exposure() -> None:
    with pytest.raises(ValueError, match="P > 0"):
        V.curve_at(np.array([0.0, 10.0]), np.array([5.0, 5.0]), U_REF, 1.0, **TRUE)


# --- coordinates, starts and bounds --------------------------------------------------------------


def test_the_fit_coordinates_give_the_natural_curve() -> None:
    q = V.from_natural(TRUE, *Z_RANGE)
    back = V.to_natural(q, *Z_RANGE)
    for name, value in TRUE.items():
        assert back[name] == pytest.approx(value, rel=1e-13, abs=1e-15), name
    k = TRUE["k_ref"] * np.exp(TRUE["beta_k"] * np.array(Z_RANGE))
    np.testing.assert_allclose(np.exp(q[3:5]), k, rtol=1e-14)
    np.testing.assert_allclose(q[5:], TRUE["a"] + TRUE["beta_x"] * np.array(Z_RANGE), rtol=1e-14)


def test_bounds_hold_L_G_k_and_x0_at_both_ends() -> None:
    x = np.log10(grid()[0])
    lower, upper = V.bounds(x, V.Settings())
    np.testing.assert_array_equal(lower[:2], 0.0)
    assert np.isinf(upper[:3]).all()  # L, G_ref, beta_H
    assert lower[2] == -np.inf
    np.testing.assert_allclose(np.exp(lower[3:5]), 0.1, rtol=1e-15)
    np.testing.assert_allclose(np.exp(upper[3:5]), 25.0, rtol=1e-15)
    np.testing.assert_array_equal(lower[5:], x.min() - 1.0)
    np.testing.assert_array_equal(upper[5:], x.max() + 1.0)


def test_the_starts() -> None:
    P, _, y = series()
    x = np.log10(P)
    L0, G0 = np.quantile(y, 0.05), np.quantile(y, 0.95) - np.quantile(y, 0.05)
    main = V.start(x, y, V.Settings())
    assert main[2] == 0.0
    assert (main[0], main[1]) == (L0, pytest.approx(G0, rel=1e-15))
    np.testing.assert_array_equal(main[3:5], np.log(2.0))
    np.testing.assert_array_equal(main[5:], 0.5 * (x.min() + x.max()))
    retry = V.start(x, y, V.Settings(), retry=True)
    np.testing.assert_array_equal(retry[3:5], 0.0)
    np.testing.assert_array_equal(retry[5:], np.median(x))
    assert V.start(x, np.full(len(x), 0.6), V.Settings())[1] == 1e-3  # no spread


# --- the fit -------------------------------------------------------------------------------------


def test_a_synthetic_sigmoid_is_recovered(fitted) -> None:
    s = fitted.sigmoid
    assert (s.branch, s.n_free, s.retry, s.non_estimable) == ("interior", 7, None, ())
    assert s.status >= 1
    for name in ("L", "G_ref", "k_ref", "a"):
        assert s.params[name] == pytest.approx(TRUE[name], rel=0.05), name
    for name in ("beta_H", "beta_k", "beta_x"):
        assert s.params[name] == pytest.approx(TRUE[name], abs=0.05), name
    assert all(math.isnan(s.params[n]) for n in V.LINEAR)
    lin = fitted.linear
    assert (lin.branch, lin.n_free, lin.retry) == ("interior", 4, None)
    assert all(math.isnan(lin.params[n]) for n in V.SIGMOID)
    assert fitted.retries == {"sigmoid": None, "linear": None}


def test_the_threshold_and_the_comparator_start_from_least_squares(fitted) -> None:
    P, U, y = series()
    x, z = np.log10(P), V.z_of(U, U_REF)
    assert fitted.P_ref == pytest.approx(10 ** np.mean(x), rel=1e-15)
    X = V.design(x - np.mean(x), z)
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    assert fitted.scale == engine.calibrate_delta(y - X @ ols)
    np.testing.assert_array_equal(fitted.linear.result.attempts[0].init, ols)


def test_the_objectives_are_the_huber_losses_at_the_fitted_curves(fitted) -> None:
    P, U, y = series()
    for m in fitted.models.values():
        e = y - m.predict(P, U)
        want = float(np.sum(engine.huber_loss(e, fitted.scale.delta)))
        assert m.objective == pytest.approx(want, rel=1e-12), m.model


def test_a_G_ref_at_the_flat_limit_is_set_to_0() -> None:
    P, U, y = series()
    x, z = np.log10(P), V.z_of(U, U_REF)
    settings = V.Settings()

    def residuals(q):
        return y - V.curve(x, z, **V.to_natural(q, *Z_RANGE))

    finish = V.flatten(residuals, 0.1, settings)
    for G, flat in ((1e-11, True), (settings.flat_G, True), (1e-9, False)):
        q = V.from_natural(TRUE | {"G_ref": G}, *Z_RANGE)
        a = engine.Attempt(0, q, q, 1.0, True, np.zeros(7, dtype=int), 2, 9)
        out = finish(a)
        assert (out.params[1] == 0.0) == flat
        want = float(np.sum(engine.huber_loss(residuals(out.params), 0.1))) if flat else 1.0
        assert out.objective == want


def test_the_flat_branch_leaves_coefficients_undefined() -> None:
    q = V.from_natural(TRUE | {"G_ref": 0.0}, *Z_RANGE)
    a = engine.Attempt(0, q, q, 1.0, True, np.zeros(7, dtype=int), 2, 9)
    m = V.ModelFit("sigmoid", U_REF, 1.0, *Z_RANGE, engine.RetryResult([a], a, None))
    assert (m.branch, m.n_free) == ("flat", 1)
    assert [p for p in V.SIGMOID if math.isnan(m.params[p])] == list(m.non_estimable)
    assert m.non_estimable == ("k_ref", "a", "beta_H", "beta_k", "beta_x")
    P, U = grid()
    np.testing.assert_array_equal(m.predict(P, U), TRUE["L"])


def test_an_invalid_sigmoid_fit_is_retried_from_the_retry_start(monkeypatch) -> None:
    real = V.start

    def start(x, y, settings, retry=False):  # a main start the residuals cannot be taken at
        return real(x, y, settings, retry) if retry else np.full(7, np.nan)

    monkeypatch.setattr(V, "start", start)
    P, U, y = series()
    f = V.fit(P, U, y, U_REF, Z_RANGE)
    assert f.retries == {"sigmoid": "invalid first fit", "linear": None}
    first, second = f.sigmoid.result.attempts
    assert (first.status, second.index) == (-99, 1)
    lower, upper = V.bounds(np.log10(P), V.Settings())
    want = np.clip(real(np.log10(P), y, V.Settings(), retry=True), lower, upper)
    np.testing.assert_array_equal(second.init, want)
    assert f.sigmoid.best is second


def test_an_invalid_comparator_fit_is_retried_with_its_retry_settings() -> None:
    one = engine.Optimizer(x_scale=1.0, ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=1)
    f = V.fit(*series(), U_REF, Z_RANGE, V.Settings(linear_optimizer=one))
    assert f.retries == {"sigmoid": None, "linear": "invalid first fit"}
    first, second = f.linear.result.attempts
    assert not first.valid
    assert second.valid
    np.testing.assert_array_equal(first.init, second.init)  # the same start


def test_a_fit_that_fails_after_its_retry_raises() -> None:
    few = V.Settings(optimizer=dataclasses.replace(V.Settings().optimizer, max_nfev=1))
    with pytest.raises(ValueError, match="no valid sigmoid fit after one retry"):
        V.fit(*series(), U_REF, Z_RANGE, few)


def test_a_rank_deficient_comparator_raises() -> None:
    _, U, y = series()
    with pytest.raises(ValueError, match=r"rank-deficient \(3 of 4\)"):
        V.fit(U * 3.0, U, y, U_REF, Z_RANGE)  # log10 P and log10 U move together


def test_residuals_that_are_all_zero_give_no_threshold(monkeypatch) -> None:
    monkeypatch.setattr(V, "calibrate_delta", lambda e: engine.calibrate_delta(np.zeros(3)))
    with pytest.raises(ValueError, match="no Huber threshold"):
        V.fit(*series(), U_REF, Z_RANGE)


@pytest.mark.parametrize(
    ("change", "message"),
    [({"y": np.nan}, "must be finite"), ({"P": 0.0}, "P > 0"), ({"U": -1.0}, "U > 0")],
)
def test_bad_input_is_refused(change: dict, message: str) -> None:
    data = dict(zip(("P", "U", "y"), series(), strict=True))
    for name, value in change.items():
        data[name] = data[name].copy()
        data[name][3] = value
    with pytest.raises(ValueError, match=message):
        V.fit(data["P"], data["U"], data["y"], U_REF, Z_RANGE)


def test_shapes_and_the_z_range_are_checked() -> None:
    P, U, y = series()
    with pytest.raises(ValueError, match="same length"):
        V.fit(P, U, y[:-1], U_REF, Z_RANGE)
    with pytest.raises(ValueError, match="two different U"):
        V.fit(P, U, y, U_REF, (0.5, 0.5))
