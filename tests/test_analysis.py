"""Threshold quantities against independent oracles."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from warriorcaste import analysis
from warriorcaste.model import Demography, Scenario, constant, project

from conftest import two_class


def one_class(sons=3.0, war=0.01):
    dem, scen = two_class(sons=sons, war=war)
    d1 = Demography(dem.survival[:, :1], dem.fertility[:, :1], np.eye(1), dem.war_exposure[:1])
    return d1, Scenario(scen.start, scen.war)


def test_lambda_is_the_long_run_growth_of_the_projection():
    # One class, 2000 years: the transient has died out to well below 1e-9.
    dem, scen = one_class()
    scen = Scenario(scen.start, constant(0.01, 1, 2000))
    M = analysis.projection_matrix(dem, scen)
    d = analysis.dominant(M)
    n0 = np.ones(dem.shape)
    traj = project(dem, scen, n0, keep_accounts=False)
    total = traj.n.sum(axis=(2, 3))[0]
    assert total[-1] / total[-2] == pytest.approx(d.lam, rel=1e-9)
    shape = traj.n[0, -1].reshape(-1) / total[-1]
    np.testing.assert_allclose(shape, d.w, atol=1e-9)


def test_euler_lotka_root_is_log_lambda_for_one_class():
    dem, scen = one_class()
    M = analysis.projection_matrix(dem, scen)
    l = analysis.cohort_survivorship(dem, scen, 0)
    r = analysis.euler_lotka_r(l, dem.fertility[0, 0])
    assert r == pytest.approx(analysis.dominant(M).r, abs=1e-10)


def test_ngm_r0_is_the_lifetime_sum_of_l_times_m():
    dem, scen = one_class()
    F, T = analysis.split_matrix(dem, scen)
    l = analysis.cohort_survivorship(dem, scen, 0)
    assert analysis.net_reproduction(F, T) == pytest.approx(
        np.sum(l * dem.fertility[0, 0]), rel=1e-10
    )


def test_ngm_r0_for_a_caste_that_loses_members_to_an_inferior_class():
    # Citizens' sons are citizens; the R0 of the citizen class is its own l(a) m(a) sum,
    # with demotion counted as a loss (inferiors cannot reproduce citizens).
    dem, scen = two_class()
    no_return = Scenario(scen.start, scen.war, scen.flows[:2])
    F, T = analysis.split_matrix(dem, no_return)
    l = analysis.cohort_survivorship(dem, no_return, 0)
    r0_citizens = np.sum(l * dem.fertility[0, 0])
    r0_inferiors = np.sum(analysis.cohort_survivorship(dem, no_return, 1) * dem.fertility[0, 1])
    assert analysis.net_reproduction(F, T) == pytest.approx(
        max(r0_citizens, r0_inferiors), rel=1e-10
    )


@settings(max_examples=25, deadline=None)
@given(st.floats(1.0, 6.0), st.floats(0.0, 0.08))
def test_lambda_exceeds_one_exactly_when_r0_does(sons, war):
    dem, scen = one_class(sons=sons, war=war)
    F, T = analysis.split_matrix(dem, scen)
    r0 = analysis.net_reproduction(F, T)
    lam = analysis.dominant(F + T).lam
    assert (lam > 1) == (r0 > 1) or abs(r0 - 1) < 1e-9


def test_elasticities_sum_to_one():
    dem, scen = two_class()
    E = analysis.elasticities(analysis.projection_matrix(dem, scen))
    assert E.sum() == pytest.approx(1.0, abs=1e-10)
    assert E.min() >= -1e-12


def test_damping_ratio_exceeds_one():
    dem, scen = one_class()
    assert analysis.damping_ratio(analysis.projection_matrix(dem, scen)) > 1.0


def test_recovery_time_closed_form():
    assert analysis.recovery_time(1.01, 0.0) == 0.0
    assert analysis.recovery_time(1.01, 1 / 3) == pytest.approx(np.log(1.5) / np.log(1.01))
    assert analysis.recovery_time(0.99, 0.1) == float("inf")
    with pytest.raises(ValueError):
        analysis.recovery_time(1.01, 1.0)


def test_threshold_and_log_derivative():
    assert analysis.threshold(lambda x: x**2, 4.0, 0.0, 5.0) == pytest.approx(2.0)
    assert np.isnan(analysis.threshold(lambda x: x**2, -1.0, 0.0, 5.0))
    assert analysis.log_derivative(lambda x: 7 * x**3, 2.0) == pytest.approx(3.0, rel=1e-8)


def test_critical_war_hazard_sets_r0_to_one():
    def r0(w):
        dem, scen = one_class(sons=5.0, war=w)
        return analysis.net_reproduction(*analysis.split_matrix(dem, scen))

    w_star = analysis.threshold(r0, 1.0, 0.0, 0.2)
    assert r0(w_star) == pytest.approx(1.0, abs=1e-9)
