"""The Sparta scenario: bookkeeping, events and monotone levers."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from warriorcaste import analysis
from warriorcaste import sparta as S

P = S.Params.of(n0=8000.0, e0=25.3, sons=3.5, war=0.03, quake=0.2, demotion=0.003)


def test_starting_census_has_n0_adult_citizens_and_no_inferiors():
    dem, scen, n0 = S.build(P)
    assert n0[0, S.CITIZEN, 20:].sum() == pytest.approx(8000.0, rel=1e-12)
    assert n0[0, S.INFERIOR].sum() == 0.0


def test_starting_census_is_stationary_cohort_survivorship():
    dem, scen, n0 = S.build(P)
    l = analysis.cohort_survivorship(dem, scen, S.CITIZEN)
    np.testing.assert_allclose(n0[0, S.CITIZEN] / n0[0, S.CITIZEN, 0], l, rtol=1e-12)


def test_where_the_men_went_balances_the_citizen_body():
    traj = S.run(P)
    f = S.where_the_men_went(traj, -480, -330)
    start = traj.at(-480, S.CITIZEN, 0, S.N_AGES - 1)
    end = traj.at(-330, S.CITIZEN, 0, S.N_AGES - 1)
    exits = sum(v for k, v in f.items() if k not in ("births", "inflow"))
    np.testing.assert_allclose(end - start, f["births"] + f["inflow"] - exits, rtol=1e-10)
    assert 0.0 < S.war_share(f)[0] < 1.0


def test_leuctra_takes_four_hundred_men_aged_20_to_54():
    traj = S.run(P)
    i = traj.index(-371)
    assert traj.accounts["event:leuctra"][0, i, S.CITIZEN] == pytest.approx(400.0)


def test_war_intensity_calendar_covers_every_year():
    years = np.arange(S.START, S.END)
    w = S.war_intensity(years)
    assert np.all((w > 0) & (w <= 1))
    assert S.war_intensity([-431])[0] == 1.0


def test_log_likelihood_is_finite_for_a_batch():
    p = S.Params.of(n0=[7000.0, 9000.0], e0=25.3, sons=3.0, war=0.02, quake=0.1, demotion=0.004)
    ll = S.log_likelihood(p)
    assert ll.shape == (2,) and np.all(np.isfinite(ll))


def test_params_round_trip_and_take():
    m = P.matrix()
    assert S.Params.from_matrix(m).matrix().tolist() == m.tolist()
    assert P.take([0]).batch == 1


def test_no_war_no_loss_of_status_grows_at_lambda():
    p = S.Params.of(n0=8000.0, e0=25.3, sons=3.5, war=0.0, quake=0.0, demotion=0.0)
    lev = S.Levers(start=S.START - 1, battles=0.0)
    traj = S.run(p, lev, end=-100)
    dem, scen, _ = S.build(p, lev, end=-100)
    lam = analysis.dominant(analysis.projection_matrix(dem, scen)).lam
    total = traj.count([0, 1], 0, S.N_AGES - 1)[0]
    assert total[-1] / total[-2] == pytest.approx(lam, rel=1e-6)


@settings(max_examples=15, deadline=None)
@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_more_war_never_means_more_citizens(a, b):
    lo, hi = sorted((a, b))
    n_lo = S.citizens(S.run(P, S.Levers(war=lo, battles=lo), keep_accounts=False))
    n_hi = S.citizens(S.run(P, S.Levers(war=hi, battles=hi), keep_accounts=False))
    assert np.all(n_hi <= n_lo + 1e-9)


@settings(max_examples=15, deadline=None)
@given(st.floats(0.0, 300.0), st.floats(0.0, 300.0))
def test_more_enfranchisement_never_means_fewer_citizens(a, b):
    lo, hi = sorted((a, b))
    n_lo = S.citizens(S.run(P, S.Levers(enfranchise=lo), keep_accounts=False))
    n_hi = S.citizens(S.run(P, S.Levers(enfranchise=hi), keep_accounts=False))
    assert np.all(n_hi >= n_lo - 1e-9)


def test_one_off_enfranchisement_adds_its_men():
    base = S.run(P, keep_accounts=False)
    plus = S.run(P, S.Levers(one_off=((-370, 4000.0),)), keep_accounts=False)
    # the 4,000 join at age 20 during 370 and are counted at 21 in the census of 369
    gained = plus.at(-369, S.CITIZEN, 21, 21) - base.at(-369, S.CITIZEN, 21, 21)
    assert gained[0] == pytest.approx(4000.0)
