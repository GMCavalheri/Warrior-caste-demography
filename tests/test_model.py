"""The projection: conservation, events, and agreement with the projection matrix."""

import numpy as np
import pytest

from warriorcaste import analysis
from warriorcaste.model import Demography, Event, Inflow, Scenario, constant, project, step

from conftest import two_class


def census(dem, rng):
    B, K, A = dem.shape
    return rng.uniform(0, 100, size=(B, K, A))


def test_a_step_is_the_projection_matrix(caste, rng):
    dem, scen = caste
    n = census(dem, rng)
    M = analysis.projection_matrix(dem, scen, b=0, i=0)
    expected = M @ n[0].reshape(-1)
    got = step(dem, scen, n.copy(), 0)[0].reshape(-1)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_a_step_with_mixed_birth_classes_is_the_projection_matrix(rng):
    dem, scen = two_class(birth_mix=0.2)
    n = census(dem, rng)
    M = analysis.projection_matrix(dem, scen)
    np.testing.assert_allclose(
        step(dem, scen, n.copy(), 0)[0].reshape(-1), M @ n[0].reshape(-1), rtol=1e-10
    )


def with_extras(dem, scen):
    B = dem.shape[0]
    events = (
        Event("battle", -490, 0, 20, 59, count=np.full(B, 300.0)),
        Event("quake", -480, 0, 7, 29, fraction=np.full(B, 0.2)),
    )
    inflow = (Inflow("enfranchise", 0, 20, constant(25.0, B, scen.n_steps)),)
    return Scenario(scen.start, scen.war, scen.flows, events, inflow)


def test_every_man_is_accounted_for(caste, rng):
    dem, scen = caste
    scen = with_extras(dem, scen)
    traj = project(dem, scen, census(dem, rng))
    acc = traj.accounts
    total = traj.n.sum(axis=(2, 3))
    change = np.diff(total, axis=1)
    flows = (
        acc["births"]
        + acc["inflow"]
        - acc["deaths_background"]
        - acc["deaths_war"]
        - acc["deaths_event"]
        - acc["deaths_old_age"]
    ).sum(axis=2)
    np.testing.assert_allclose(change, flows, rtol=1e-10, atol=1e-8)


def test_each_class_balances_with_its_transfers(caste, rng):
    dem, scen = caste
    scen = with_extras(dem, scen)
    traj = project(dem, scen, census(dem, rng))
    acc = traj.accounts
    moves = sum(acc[k] for k in acc if k.startswith("flow_in:")) - sum(
        acc[k] for k in acc if k.startswith("flow_out:")
    )
    per_class = (
        acc["births"]
        + acc["inflow"]
        + moves
        - acc["deaths_background"]
        - acc["deaths_war"]
        - acc["deaths_event"]
        - acc["deaths_old_age"]
    )
    np.testing.assert_allclose(
        np.diff(traj.n.sum(axis=3), axis=1), per_class, rtol=1e-10, atol=1e-8
    )


def test_a_battle_takes_its_count_and_no_more(caste, rng):
    dem, scen = caste
    scen = with_extras(dem, scen)
    traj = project(dem, scen, census(dem, rng))
    i = traj.index(-490)
    assert traj.accounts["event:battle"][0, i, 0] == pytest.approx(300.0)
    tiny = np.zeros(dem.shape)
    tiny[:, 0, 30] = 50.0  # only 50 men at risk
    lean = Scenario(
        -490, constant(0.0, 1, 2), (), (Event("battle", -490, 0, 20, 59, count=np.array([300.0])),)
    )
    out = project(dem, lean, tiny)
    # all the men still alive after the year's background deaths fall, and no more
    assert out.accounts["deaths_event"][0, 0, 0] == pytest.approx(50.0 * dem.survival[0, 0, 30])


def test_trajectory_lookups(caste, rng):
    dem, scen = caste
    traj = project(dem, scen, census(dem, rng))
    assert traj.at(-500, 0, 0, 79)[0] == pytest.approx(traj.n[0, 0, 0].sum())
    assert traj.count([0, 1], 0, 79).shape == (1, scen.n_steps + 1)
    assert traj.flow_total("births", -500, -490).shape == (1, 2)
    with pytest.raises(ValueError):
        traj.index(-1000)


def test_inconsistent_inputs_are_rejected(caste):
    dem, scen = caste
    with pytest.raises(ValueError):
        Event("bad", -480, 0, 20, 59)
    with pytest.raises(ValueError):
        Demography(dem.survival, dem.fertility[:, :1], dem.birth_class, dem.war_exposure)
    with pytest.raises(ValueError):
        Demography(dem.survival, dem.fertility, np.ones((2, 2)), dem.war_exposure)
    with pytest.raises(ValueError):
        Demography(dem.survival, dem.fertility, dem.birth_class, dem.war_exposure[:, :10])
    with pytest.raises(ValueError):
        project(dem, scen, np.zeros((3, 2, 80)))
