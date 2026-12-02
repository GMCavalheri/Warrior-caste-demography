"""The binomial twin: its mean is the deterministic step."""

import numpy as np
import pytest

from warriorcaste import stochastic
from warriorcaste.model import Event, Inflow, Scenario, constant, step

from conftest import two_class


@pytest.mark.slow
def test_mean_of_the_stochastic_step_is_the_deterministic_step(rng):
    B = 4000
    dem, scen = two_class(batch=B, n_steps=2)
    n0 = np.zeros(dem.shape, dtype=np.int64)
    n0[:, 0, 20:60] = 30
    n0[:, 1, 20:60] = 10
    draws = stochastic.step(dem, scen, n0, 0, rng).sum(axis=2)  # (B, K) next-year class totals
    expected = step(dem, scen, n0.astype(float), 0)[0].sum(axis=1)
    se = draws.std(axis=0, ddof=1) / np.sqrt(B)
    assert np.all(np.abs(draws.mean(axis=0) - expected) < 4 * se)  # 4 standard errors


def test_a_battle_takes_whole_men(rng):
    dem, scen = two_class(batch=3, n_steps=1)
    events = (
        Event("battle", -500, 0, 20, 59, count=np.array([100.0, 100.0, 10_000.0])),
        Event("quake", -500, 0, 7, 29, fraction=np.full(3, 0.5)),
    )
    scen = Scenario(
        -500, constant(0.0, 3, 1), (), events, (Inflow("in", 0, 20, constant(3.0, 3, 1)),)
    )
    n0 = np.zeros(dem.shape, dtype=np.int64)
    n0[:, 0, 20:60] = 50
    traj = stochastic.project(dem, scen, n0, rng)
    assert traj.dtype == np.int64 and np.all(traj >= 0)
    after = traj[:, 1, 0, 21:61].sum(axis=1)  # aged a year
    assert np.all(after <= 2000 - 100 + 3)
    assert after[2] <= 3  # everyone at risk fell; only the 3 newcomers remain


def test_stochastic_rounding_is_unbiased(rng):
    x = np.full(200_000, 2.3)
    r = stochastic.round_census(x, rng)
    assert set(np.unique(r)) <= {2, 3}
    assert r.mean() == pytest.approx(2.3, abs=4 * 0.46 / np.sqrt(len(x)))
