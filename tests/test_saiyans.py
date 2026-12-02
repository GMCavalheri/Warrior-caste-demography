"""The Saiyan pyramid: thresholds hit their targets; the royal line against its closed form."""

import numpy as np
import pytest

from warriorcaste import saiyans as Y

BASE = Y.Saiyans()


def test_replacement_sons_give_r0_one_and_lambda_one():
    s = BASE.with_(sons=Y.replacement_sons(BASE))
    assert Y.r0(s) == pytest.approx(1.0, rel=1e-10)
    assert Y.lam(s) == pytest.approx(1.0, abs=1e-10)


def test_critical_war_hazard():
    s = BASE.with_(sons=8.0)
    w = Y.critical_war(s)
    assert Y.r0(s.with_(war=w)) == pytest.approx(1.0, abs=1e-9)
    assert np.isnan(Y.critical_war(BASE.with_(sons=0.1)))


@pytest.mark.parametrize("population", [1_000, 10_000])
def test_mid_class_targets(population):
    s = BASE.with_(sons=Y.replacement_sons(BASE))
    q = Y.birth_share_for(population, s=s)
    assert Y.mid_count(s.with_(q=q, rho=0.0), population) == pytest.approx(10.0, rel=1e-8)
    r = Y.promotion_for(population, s=s)
    assert Y.mid_count(s.with_(q=0.0, rho=r), population) == pytest.approx(10.0, rel=1e-8)
    assert Y.stable_classes(s).sum() == pytest.approx(1.0)


def test_sigma_threshold():
    assert Y.sigma_threshold(0.5) == pytest.approx(0.0, abs=1e-12)
    assert Y.sigma_threshold(0.0013498980316301) == pytest.approx(3.0, rel=1e-9)


@pytest.mark.slow
def test_royal_line_without_heirs_matches_the_closed_form():
    h, T = 0.05, 40
    p = Y.royal_line_extinction(h, T, np.random.default_rng(1), n=200_000)
    exact = (1 - np.exp(-h * np.arange(T + 1))) ** 2
    se = np.sqrt(exact * (1 - exact) / 200_000)
    assert np.all(np.abs(p - exact) <= 4 * se + 1e-12)


def test_heirs_lower_the_extinction_risk():
    rng = np.random.default_rng(2)
    none = Y.royal_line_extinction(0.05, 30, rng, n=20_000)
    heirs = Y.royal_line_extinction(0.05, 30, rng, heir_rate=0.05, n=20_000)
    assert heirs[-1] < none[-1]


def test_survivor_arithmetic():
    assert Y.survivors(10_000, 0.001) == pytest.approx(10.0)
    assert Y.implied_off_world(10_000, 6) == pytest.approx(0.0006)
    assert Y.p_all_male(6) == pytest.approx(1 / 64)
