"""The extension's curve, endpoint coordinates, starts and fit."""

from __future__ import annotations

import math

import numpy as np
import pytest

from chexscale.analysis.scaling import engine
from chexscale.analysis.scaling.models import richards as R
from chexscale.analysis.scaling.models import richards_extension as E

C = E.Centring.of([30.0, 300.0, 3000.0, 30000.0])
TRUE = {"h": 1.2, "k_ref": 3.0, "a": 3.6, "nu": 0.8, "beta_H": 0.6, "beta_k": -0.2, "beta_x": 0.3}
CEIL = TRUE | {"h": math.nan, "beta_H": math.nan}


def grid() -> tuple[np.ndarray, np.ndarray]:
    """Exposures and counts: each rung's U at 10 exposures spanning 3 decades."""
    U = np.repeat([30.0, 300.0, 3000.0, 30000.0], 10)
    P = np.round(U * np.tile(np.logspace(-1, 2, 10), 4))
    return P, U


def test_centring() -> None:
    assert C.U_ref == pytest.approx(948.6832980505138, rel=1e-15)
    assert (C.z_lo, C.z_hi) == pytest.approx((-1.5, 1.5), rel=1e-14)
    with pytest.raises(ValueError, match="at least two different U"):
        E.Centring.of([50.0, 50.0])
    with pytest.raises(ValueError, match="finite and positive"):
        E.Centring.of([0.0, 50.0])


def test_without_effects_it_is_the_pooled_curve() -> None:
    x, z = np.linspace(1, 6, 50), np.linspace(-2, 2, 50)
    flat = TRUE | {"beta_H": 0.0, "beta_k": 0.0, "beta_x": 0.0}
    H_ref = E.FLOOR + 0.5 * float(1 / (1 + math.exp(-flat["h"])))
    want = R.curve(x, H_ref, flat["k_ref"], flat["a"], flat["nu"])
    np.testing.assert_allclose(E.curve(x, z, **flat), want, rtol=0, atol=1e-15)


def test_ceiling_plateau_is_one() -> None:
    x, z = np.linspace(1, 9, 50), np.linspace(-2, 2, 50)
    k, x0 = CEIL["k_ref"] * np.exp(CEIL["beta_k"] * z), CEIL["a"] + CEIL["beta_x"] * z
    want = R.curve(x, np.ones(50), k, x0, CEIL["nu"])
    np.testing.assert_array_equal(E.curve(x, z, **CEIL), want)
    assert E.curve(np.array([40.0]), np.array([0.0]), **CEIL)[0] == 1.0


@pytest.mark.parametrize(("branch", "nat"), [("interior", TRUE), ("ceiling", CEIL)])
def test_endpoints_round_trip(branch: str, nat: dict) -> None:
    q = E.from_natural(nat | {"beta_H": 0.0} if branch == "ceiling" else nat, branch, C)
    assert len(q) == len(E.INTERIOR if branch == "interior" else E.CEILING)
    back = E.to_natural(q, branch, C)
    for p in E.PARAMS:
        assert back[p] == pytest.approx(nat[p], rel=1e-13, abs=1e-14, nan_ok=True)


@pytest.mark.parametrize(("branch", "nat"), [("interior", TRUE), ("ceiling", CEIL)])
def test_endpoint_curve_and_its_jacobian(branch: str, nat: dict) -> None:
    P, U = grid()
    x, z = np.log10(P), C.z(U)
    w = (z - C.z_lo) / (C.z_hi - C.z_lo)
    q = E.from_natural(nat | {"beta_H": 0.0} if branch == "ceiling" else nat, branch, C)
    mu, J = E.endpoint_curve(q, x, w, branch)
    np.testing.assert_allclose(mu, E.curve(x, z, **nat), rtol=0, atol=1e-15)
    for j in range(len(q)):
        step = 1e-6 * max(1.0, abs(q[j]))
        up, dn = q.copy(), q.copy()
        up[j] += step
        dn[j] -= step
        fd = E.endpoint_curve(up, x, w, branch)[0] - E.endpoint_curve(dn, x, w, branch)[0]
        np.testing.assert_allclose(J[:, j], fd / (2 * step), rtol=1e-6, atol=1e-9)


def test_starts_are_the_grid_inside_the_bounds() -> None:
    P, U = grid()
    x, y = np.log10(P), E.curve_at(P, U, C.U_ref, **TRUE)
    s = E.Settings()
    for branch, n in (("interior", 168), ("ceiling", 60)):
        lower, upper = E.bounds(branch, x, s)
        q = E.starts(branch, x, y, C, s, lower, upper)
        assert len(q) == n
        assert all(((v > lower) & (v < upper)).all() for v in q)
    lower, upper = E.bounds("interior", x, s)
    first = E.starts("interior", x, y, C, s, lower, upper)[0]
    h = E.to_natural(first, "interior", C)["h"]
    assert E.FLOOR + 0.5 / (1 + math.exp(-h)) == pytest.approx(np.quantile(y, 0.95), rel=1e-12)


def test_starts_outside_the_bounds_are_moved_inside() -> None:
    """With z in [-3, 3], beta_x = 0.75 puts x0 at the low end 2.25 decades below a: outside."""
    x, y = np.linspace(3.0, 4.0, 20), np.linspace(0.6, 0.9, 20)
    s = E.Settings()
    lower, upper = E.bounds("interior", x, s)
    q = np.array(E.starts("interior", x, y, E.Centring(1000.0, -3.0, 3.0), s, lower, upper))
    assert ((q > lower) & (q < upper)).all()
    x0_lo = E.INTERIOR.index("x0_lo")
    margin = s.start_margin * (upper[x0_lo] - lower[x0_lo])
    assert q[:, x0_lo].min() == pytest.approx(lower[x0_lo] + margin, rel=1e-12)


def test_bound_flags_skip_the_open_end() -> None:
    lo, hi = np.array([0.0, 0.0]), np.array([np.inf, 1.0])
    at = engine.bound_flags(("u", "v"), np.array([1e9, 0.5]), lo, hi, np.zeros(2), 1e-4)
    assert at == []
    at = engine.bound_flags(("u", "v"), np.array([0.0, 0.5]), lo, hi, np.zeros(2), 1e-4)
    assert at == ["u_lower"]


@pytest.fixture(scope="module")
def fitted() -> E.ExtensionFit:
    P, U = grid()
    return E.fit(P, U, E.curve_at(P, U, C.U_ref, **TRUE), C)


def test_fit_recovers_the_curve(fitted) -> None:
    assert fitted.branch == "interior"
    assert not fitted.saturated
    for p in E.PARAMS:
        assert fitted.params[p] == pytest.approx(TRUE[p], rel=1e-5), p
    assert fitted.objective < 1e-20
    assert fitted.rmse < 1e-10
    assert fitted.H_ref == pytest.approx(E.FLOOR + 0.5 / (1 + math.exp(-TRUE["h"])), rel=1e-9)
    assert len(fitted.attempts) == 228
    assert [a.index for a in fitted.attempts] == list(range(228))
    assert fitted.bound_flags == []


def test_a_plateau_at_one_is_fitted_on_the_ceiling_or_saturated() -> None:
    """Both branches fit noiseless data with H = 1 to rounding error, so the math library's
    rounding decides which is selected."""
    P, U = grid()
    y = E.curve_at(P, U, C.U_ref, **CEIL)
    f = E.fit(P, U, y, C)
    np.testing.assert_allclose(f.predict(P, U), y, rtol=0, atol=1e-12)
    if f.branch == "ceiling":
        assert math.isnan(f.params["h"])
        assert math.isnan(f.params["beta_H"])
        assert f.H_ref == 1.0
        assert not f.saturated
    else:
        assert f.saturated
    ceiling = [a for a in f.attempts if a.valid and len(a.params) == len(E.CEILING)]
    got = E.to_natural(min(ceiling, key=lambda a: a.objective).params, "ceiling", C)
    for p in ("k_ref", "a", "nu", "beta_k", "beta_x"):
        assert got[p] == pytest.approx(CEIL[p], rel=1e-6), p


@pytest.mark.parametrize(
    ("P", "U", "y", "message"),
    [
        ([0.0, 10.0], [30.0, 300.0], [0.6, 0.7], "P > 0"),
        ([10.0, 10.0], [30.0], [0.6, 0.7], "same length"),
        ([10.0, 20.0], [30.0, 300.0], [0.6, np.nan], "y must be finite"),
    ],
)
def test_fit_refuses_bad_input(P: list, U: list, y: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        E.fit(np.array(P), np.array(U), np.array(y), C)


def test_curve_at_needs_positive_exposure() -> None:
    with pytest.raises(ValueError, match="P > 0"):
        E.curve_at(np.array([0.0]), np.array([30.0]), C.U_ref, **TRUE)
