"""The coverage model: its curve, coordinates, starts, H snap, retries and fit, on synthetic
data."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import coverage as CV

U_REF = 800.0
TRUE = {"H_ref": 0.6, "k_ref": 2.5, "a": 2.8, "nu": 1.5, "beta_H": 0.4, "beta_k": -0.2}
TRUE |= {"beta_x": 0.3}
RUNGS = (100.0, 400.0, 1600.0, 6400.0)
Z_RANGE = (float(CV.z_of(RUNGS[0], U_REF)), float(CV.z_of(RUNGS[-1], U_REF)))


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
    mu = CV.curve_at(P, U, U_REF, **(TRUE | params))
    return P, U, np.clip(mu + noise(len(P), size), 0.0, 1.0)


@pytest.fixture(scope="module")
def fitted() -> CV.CoverageFit:
    P, U, y = series()
    return CV.fit(P, U, y, U_REF, Z_RANGE)


# --- the curve -----------------------------------------------------------------------------------


def test_the_comparator_is_the_extension_without_U_dependence() -> None:
    x, z = np.linspace(0.5, 6.0, 12), np.linspace(-2.0, 2.0, 12)
    flat = TRUE | {"beta_H": 0.0, "beta_k": 0.0, "beta_x": 0.0}
    want = CV.comparator(x, TRUE["H_ref"], TRUE["k_ref"], TRUE["a"], TRUE["nu"])
    np.testing.assert_allclose(CV.curve(x, z, **flat), want, rtol=1e-14, atol=0)
    P = 10**x
    got = CV.curve_at(P, np.full(12, 5.0), U_REF, "comparator", **TRUE)  # ignores U and betas
    np.testing.assert_array_equal(got, want)


def test_the_curve_rises_from_0_to_its_plateau() -> None:
    z = np.array([-1.0, 0.0, 1.0])
    H = CV.plateau(z, TRUE["H_ref"], TRUE["beta_H"])
    assert H[1] == pytest.approx(TRUE["H_ref"], rel=1e-15)
    assert ((H > 0) & (H < 1)).all()
    assert (np.diff(H) > 0).all()
    p = {q: TRUE[q] for q in CV.PARAMS}
    low, high = CV.curve(np.full(3, -20.0), z, **p), CV.curve(np.full(3, 30.0), z, **p)
    np.testing.assert_allclose(low, 0.0, atol=1e-12)
    np.testing.assert_allclose(high, H, rtol=1e-12)
    x0 = TRUE["a"] + TRUE["beta_x"] * z
    nu = TRUE["nu"]
    np.testing.assert_allclose(CV.curve(x0, z, **p), H * (1 + nu) ** (-1 / nu), rtol=1e-14)


def test_the_plateau_is_constant_on_the_boundary_branches() -> None:
    P, U = grid()
    np.testing.assert_array_equal(CV.plateau(np.linspace(-2, 2, 5), 1.0, math.nan), 1.0)
    np.testing.assert_array_equal(CV.plateau(np.linspace(-2, 2, 5), 0.0, math.nan), 0.0)
    ceiling = TRUE | {"H_ref": 1.0, "beta_H": math.nan}
    want = CV.curve_at(P, U, U_REF, **(ceiling | {"beta_H": 0.0}))
    np.testing.assert_array_equal(CV.curve_at(P, U, U_REF, **ceiling), want)
    zero = dict.fromkeys(CV.PARAMS, math.nan) | {"H_ref": 0.0}
    np.testing.assert_array_equal(CV.curve_at(P, U, U_REF, **zero), 0.0)
    np.testing.assert_array_equal(CV.curve_at(P, U, U_REF, "comparator", **zero), 0.0)


def test_the_curve_needs_positive_exposure() -> None:
    with pytest.raises(ValueError, match="P > 0"):
        CV.curve_at(np.array([0.0, 10.0]), np.array([100.0, 100.0]), U_REF, **TRUE)


# --- coordinates, bounds and starts --------------------------------------------------------------


def test_the_fit_coordinates_give_the_natural_curve() -> None:
    q = CV.from_natural(TRUE, *Z_RANGE)
    back = CV.to_natural(q, *Z_RANGE)
    for p in CV.PARAMS:
        assert back[p] == pytest.approx(TRUE[p], rel=1e-13, abs=1e-15), p
    np.testing.assert_allclose(CV.from_natural(back, *Z_RANGE), q, rtol=1e-13)
    P, U, y = series()
    d = CV._Data(np.log10(P), CV.z_of(U, U_REF), y, *Z_RANGE)
    want = y - CV.curve_at(P, U, U_REF, **TRUE)
    np.testing.assert_allclose(d.residuals("extension")(q), want, rtol=0, atol=1e-14)
    k = TRUE["k_ref"] * np.exp(TRUE["beta_k"] * np.array(Z_RANGE))
    np.testing.assert_allclose(q[2:4], np.log(k), rtol=1e-14)  # ln k at the two ends


def test_bounds_hold_k_nu_and_x0_at_both_ends() -> None:
    x = np.array([2.0, 3.0, 5.0])
    settings = CV.Settings(k=(0.2, 20.0), nu=(0.5, 5.0), x0_pad_decades=0.5)
    lower, upper = CV.bounds("extension", x, settings)
    np.testing.assert_array_equal(lower, [0, -np.inf, np.log(0.2), np.log(0.2), 0.5, 1.5, 1.5])
    np.testing.assert_array_equal(upper, [1, np.inf, np.log(20.0), np.log(20.0), 5.0, 5.5, 5.5])
    lower, upper = CV.bounds("comparator", x, CV.Settings())
    np.testing.assert_array_equal(lower, [0.0, 0.1, 1.0, 0.1])
    np.testing.assert_array_equal(upper, [1.0, 25.0, 6.0, 10.0])


def test_the_starts() -> None:
    x = np.linspace(1.0, 5.5, 10)  # one point per quantile bin
    y = np.array([0.0, 0.0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.7, 0.7])
    settings = CV.Settings()
    H0 = float(np.quantile(y, 0.95))
    edges = np.quantile(x, np.linspace(0, 1, 11))
    main = CV.start(x, y, settings)
    assert main == (H0, 2.0, 0.5 * (edges[5] + edges[6]), 1.0)  # bin 5 holds x = 3.5, y = 0.5
    assert CV.start(x, y, settings, retry=True) == (H0, 1.0, float(np.median(x)), 1.0)
    assert CV.start(x, np.full(10, 0.999), settings)[0] == 0.98  # H is clipped
    assert CV.start(x, np.zeros(10), settings)[2] == np.median(x)  # no bin reaches 0.02 / 2
    q = CV.start_coordinates("extension", main)
    np.testing.assert_array_equal(q, [H0, 0.0, np.log(2.0), np.log(2.0), 1.0, main[2], main[2]])
    np.testing.assert_array_equal(CV.start_coordinates("comparator", main), main)


# --- the fit -------------------------------------------------------------------------------------


def test_a_synthetic_extension_is_recovered(fitted) -> None:
    P, U, _ = series()
    true = CV.curve_at(P, U, U_REF, **TRUE)
    ext, cmp = fitted.extension, fitted.comparator
    assert np.abs(ext.predict(P, U) - true).max() < 0.01
    assert (ext.branch, cmp.branch) == ("interior", "interior")
    assert (ext.n_free, cmp.n_free) == (7, 4)
    assert (ext.snapped, cmp.snapped, fitted.unresolved) == (False, False, False)
    assert fitted.retries == {"extension": None, "comparator": None}
    assert ext.objective < cmp.objective
    assert fitted.scale.delta == 1.345 * fitted.scale.s
    assert ext.params["beta_H"] == pytest.approx(TRUE["beta_H"], abs=0.15)
    assert ext.params["beta_x"] == pytest.approx(TRUE["beta_x"], abs=0.1)
    assert ext.params["H_ref"] == pytest.approx(TRUE["H_ref"], abs=0.03)
    assert {cmp.params[b] for b in ("beta_H", "beta_k", "beta_x")} == {0.0}
    # The extension's Huber fit starts from the least-squares solution.
    assert ext.result.attempts[0].init is not fitted.least_squares.best.params
    np.testing.assert_array_equal(ext.result.attempts[0].init, fitted.least_squares.best.params)


def test_the_objectives_are_the_losses_at_the_fitted_curves(fitted) -> None:
    P, U, y = series()
    delta = fitted.scale.delta
    for m in fitted.models.values():
        e = y - m.predict(P, U)
        assert m.objective == pytest.approx(float(np.sum(engine.huber_loss(e, delta))), rel=1e-12)
    e = y - fitted.least_squares.predict(P, U)
    assert fitted.least_squares.objective == pytest.approx(0.5 * float(e @ e), rel=1e-12)


def test_H_snaps_onto_the_ceiling() -> None:
    """Coverage that reaches 1 and stays there: H ends at its bound and is moved onto it."""
    P, U = grid()
    mu = CV.curve_at(P, U, U_REF, **(TRUE | {"H_ref": 1.0, "beta_H": math.nan, "a": 2.5}))
    y = np.clip(1.05 * mu + noise(len(P), 0.005), 0.0, 1.0)
    f = CV.fit(P, U, y, U_REF, Z_RANGE)
    for m in f.models.values():
        assert (m.branch, m.snapped) == ("ceiling", True), m.model
        assert m.params["H_ref"] == 1.0
    assert math.isnan(f.extension.params["beta_H"])
    assert f.extension.non_estimable == ("beta_H",)
    assert f.comparator.non_estimable == ()
    assert (f.extension.n_free, f.comparator.n_free) == (5, 3)


def test_snap_moves_H_only_if_the_objective_does_not_rise() -> None:
    x = np.linspace(1.0, 5.0, 30)
    y = CV.comparator(x, 1.0, 2.0, 3.0, 1.0)

    def residuals(q: np.ndarray) -> np.ndarray:
        return y - CV.comparator(x, *q)

    finish = CV.snap(residuals, "huber", 0.05, CV.Settings())
    near = engine.Attempt(0, np.zeros(4), np.array([1 - 5e-7, 2.0, 3.0, 1.0]), 1.0, True,
                          np.zeros(4, dtype=int), 2)  # fmt: skip
    got = finish(near)
    assert got.params[0] == 1.0
    assert got.objective == 0.0
    assert near.params[0] == 1 - 5e-7  # the attempt itself is not changed
    # Within reach of 1, but 1 fits worse: H stays.
    y = CV.comparator(x, 1 - 5e-7, 2.0, 3.0, 1.0)
    got = finish(near)
    assert got.params[0] == 1 - 5e-7
    assert got.objective == 0.0
    # At the lower bound by scipy's active mask, and 0 is no worse.
    y = np.zeros(30)
    low = dataclasses.replace(near, params=np.array([0.2, 2.0, 3.0, 1.0]),
                              active_mask=np.array([-1, 0, 0, 0]))  # fmt: skip
    assert finish(low).params[0] == 0.0
    failed = dataclasses.replace(near, params=np.full(4, np.nan), objective=np.nan)
    assert finish(failed) is failed


def _fake_comparator(monkeypatch, objective) -> None:
    """Replace the comparator's objective with objective(its own)."""
    real = CV.start_retry

    def start_retry(residuals, jacobian, main, retry, *args, **kwargs):
        out = real(residuals, jacobian, main, retry, *args, **kwargs)
        if len(main) == 4:
            best = dataclasses.replace(out.best, objective=objective(out.best.objective))
            out = engine.RetryResult(out.attempts, best, out.reason)
        return out

    monkeypatch.setattr(CV, "start_retry", start_retry)


def test_an_extension_worse_than_the_comparator_is_retried_and_flagged(monkeypatch) -> None:
    _fake_comparator(monkeypatch, lambda o: 0.0)
    P, U, y = series()
    f = CV.fit(P, U, y, U_REF, Z_RANGE)
    assert f.extension.retry == "worse than comparator"
    _, second = f.extension.result.attempts
    retry = CV.start(np.log10(P), y, CV.Settings(), retry=True)
    np.testing.assert_array_equal(second.init, CV.start_coordinates("extension", retry))
    assert f.unresolved
    assert f.retries == {"extension": "worse than comparator", "comparator": None}


@pytest.mark.parametrize(("factor", "retried"), [(1 + 5e-7, False), (1 + 2e-6, True)])
def test_worse_means_beyond_the_relative_tolerance(monkeypatch, fitted, factor, retried) -> None:
    """The comparator's objective is set just below the extension's (1e-6 relative)."""
    _fake_comparator(monkeypatch, lambda o: fitted.extension.objective / factor)
    P, U, y = series()
    f = CV.fit(P, U, y, U_REF, Z_RANGE)
    assert (f.extension.retry is not None) == retried
    assert f.unresolved == retried  # the retry starts elsewhere and ends no better


def test_a_least_squares_retry_is_reported_with_the_extension(monkeypatch) -> None:
    real = CV.start_retry

    def start_retry(*args, loss, **kwargs):
        out = real(*args, loss=loss, **kwargs)
        reason = "invalid first fit" if loss == "linear" else out.reason
        return engine.RetryResult(out.attempts, out.best, reason)

    monkeypatch.setattr(CV, "start_retry", start_retry)
    f = CV.fit(*series(), U_REF, Z_RANGE)
    assert f.retries == {"extension": "least squares: invalid first fit", "comparator": None}


def test_all_zero_coverage_is_the_zero_branch() -> None:
    P, U = grid()
    f = CV.fit(P, U, np.zeros(len(P)), U_REF, Z_RANGE)
    assert f.least_squares is None
    assert f.scale is None
    assert not f.unresolved
    for m in f.models.values():
        assert (m.branch, m.n_free, m.snapped, m.retry) == ("zero", 0, False, None)
        assert (m.objective, m.status, m.nfev) == (0.0, 0, 0)
        assert m.params["H_ref"] == 0.0
        assert all(math.isnan(m.params[p]) for p in m.non_estimable)
        np.testing.assert_array_equal(m.predict(P, U), 0.0)
    assert f.comparator.params["beta_k"] == 0.0


def test_boundary_branches_leave_coefficients_undefined() -> None:
    def at(model: str, params: list[float]) -> CV.ModelFit:
        a = engine.Attempt(0, np.zeros(len(params)), np.array(params), 1.0, True,
                           np.zeros(len(params), dtype=int), 2, 9)  # fmt: skip
        return CV.ModelFit(model, U_REF, *Z_RANGE, engine.RetryResult([a], a, None))

    P, U = grid()
    zero = at("comparator", [0.0, 2.0, 3.0, 1.5])
    assert (zero.branch, zero.n_free, zero.snapped) == ("zero", 0, True)
    assert [p for p in CV.PARAMS if math.isnan(zero.params[p])] == ["k_ref", "a", "nu"]
    np.testing.assert_array_equal(zero.predict(P, U), 0.0)
    q = CV.from_natural(TRUE | {"H_ref": 1.0}, *Z_RANGE)
    ceiling = at("extension", list(q))
    assert (ceiling.branch, ceiling.n_free, ceiling.nfev) == ("ceiling", 5, 9)
    assert math.isnan(ceiling.params["beta_H"])
    want = CV.curve_at(P, U, U_REF, **(TRUE | {"H_ref": 1.0}))
    np.testing.assert_allclose(ceiling.predict(P, U), want, rtol=1e-13)


def test_a_fit_that_fails_after_its_retry_raises() -> None:
    few = CV.Settings(optimizer=engine.Optimizer(max_nfev=1))
    with pytest.raises(ValueError, match="no valid least-squares fit after one retry"):
        CV.fit(*series(), U_REF, Z_RANGE, few)


def test_residuals_that_are_all_zero_give_no_threshold(monkeypatch) -> None:
    monkeypatch.setattr(CV, "calibrate_delta", lambda e: engine.calibrate_delta(np.zeros(3)))
    with pytest.raises(ValueError, match="no Huber threshold"):
        CV.fit(*series(), U_REF, Z_RANGE)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"y": 1.5}, r"in \[0, 1\]"),
        ({"y": np.nan}, r"in \[0, 1\]"),
        ({"P": 0.0}, "P > 0"),
        ({"U": -1.0}, "U > 0"),
    ],
)
def test_bad_input_is_refused(change: dict, message: str) -> None:
    data = dict(zip(("P", "U", "y"), series(), strict=True))
    for name, value in change.items():
        data[name] = data[name].copy()
        data[name][3] = value
    with pytest.raises(ValueError, match=message):
        CV.fit(data["P"], data["U"], data["y"], U_REF, Z_RANGE)


def test_shapes_and_the_z_range_are_checked() -> None:
    P, U, y = series()
    with pytest.raises(ValueError, match="same length"):
        CV.fit(P, U, y[:-1], U_REF, Z_RANGE)
    with pytest.raises(ValueError, match="two different U"):
        CV.fit(P, U, y, U_REF, (0.5, 0.5))
