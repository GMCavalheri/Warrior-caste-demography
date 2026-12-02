"""Siler life table: closed forms against quadrature and root-finding."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad

from warriorcaste import mortality as M


def test_cumulative_hazard_is_the_integral_of_the_hazard():
    s = M.STANDARD.scaled(1.7)
    for x in [0.5, 5.0, 20.0, 60.0, 90.0]:
        exact, _ = quad(lambda y: float(s.hazard(y)), 0, x, epsabs=1e-13, epsrel=1e-13)
        assert s.cumulative_hazard(x) == pytest.approx(exact, rel=1e-10)


def test_constant_hazard_has_life_expectancy_one_over_rate():
    # With the infant and senescent terms off, survival is exponential: e0 = 1 / a2.
    s = M.Siler(a1=0.0, b1=1.0, a2=0.04, a3=0.0, b3=0.1)
    assert M.life_expectancy(s, upper=2000) == pytest.approx(25.0, rel=1e-10)
    assert M.remaining_life_expectancy(s, 30.0, upper=2000) == pytest.approx(25.0, rel=1e-9)


def test_annual_survival_is_the_ratio_of_survivorships():
    s = M.STANDARD
    p = s.annual_survival(80)
    a = np.arange(81)
    np.testing.assert_allclose(p, s.survivorship(a[1:]) / s.survivorship(a[:-1]), rtol=1e-12)


@pytest.mark.parametrize("e0", [20.0, M.E0_STANDARD_CD_WEST_M4, 30.0, 45.0, 60.0])
def test_level_for_e0_hits_the_target(e0):
    s = M.siler_for_e0(e0)
    assert M.life_expectancy(s) == pytest.approx(e0, abs=1e-8)
    k = M.level_for_e0(e0)
    assert k == pytest.approx(s.a1 / M.STANDARD.a1, rel=1e-6)  # table against root-finding


def test_vectorised_survival_matches_the_scalar_life_table():
    p = M.annual_survival_for_e0(np.array([25.3, 40.0]), 80)
    for row, e0 in zip(p, [25.3, 40.0], strict=True):
        np.testing.assert_allclose(row, M.siler_for_e0(e0).annual_survival(80), rtol=1e-5)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        M.Siler(-0.1, 1.0, 0.01, 0.001, 0.1)
    with pytest.raises(ValueError):
        M.siler_for_e0(2.0)
    with pytest.raises(ValueError):
        M.level_for_e0(500.0)


@settings(max_examples=30, deadline=None)
@given(st.floats(0.3, 3.0), st.floats(1.01, 2.0))
def test_more_mortality_means_shorter_lives(k, factor):
    s = M.STANDARD.scaled(k)
    assert M.life_expectancy(s.scaled(factor)) < M.life_expectancy(s)
