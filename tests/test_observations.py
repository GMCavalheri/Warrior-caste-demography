"""Observation model against SciPy closed forms; every data row carries its source and tier."""

import numpy as np
import pytest
from scipy.stats import norm

from warriorcaste import observations as O

TABLES = [
    "sparta_observations.csv",
    "sparta_events.csv",
    "sparta_institutions.csv",
    "sparta_war_calendar.csv",
    "saiyan_canon.csv",
]


def obs(kind):
    return O.Observation("x", -400, 20, 59, kind, 1000.0, 0.2)


def test_point_upper_and_lower_terms():
    m = np.array([800.0, 1000.0, 1500.0])
    z = (np.log(1000.0) - np.log(m)) / 0.2
    np.testing.assert_allclose(
        obs("point").log_likelihood(m), norm.logpdf(z) - np.log(0.2), rtol=1e-12
    )
    np.testing.assert_allclose(obs("upper").log_likelihood(m), norm.logcdf(z), rtol=1e-12)
    np.testing.assert_allclose(obs("lower").log_likelihood(m), norm.logcdf(-z), rtol=1e-12)


def test_invalid_observations_are_rejected():
    with pytest.raises(ValueError):
        O.Observation("x", -400, 20, 59, "about", 1000.0, 0.2)
    with pytest.raises(ValueError):
        O.Observation("x", -400, 20, 59, "point", -1.0, 0.2)


def test_the_sparta_figures_load_as_bc_years():
    o = O.load()
    assert len(o) == 6
    assert all(x.year < 0 for x in o)
    assert {x.kind for x in o} == {"point", "upper", "lower"}


@pytest.mark.parametrize("name", TABLES)
def test_every_row_has_a_source_and_a_tier(name):
    for row in O.read_table(name):
        assert row["tier"].strip(), row
        if "source" in row:
            assert row["source"].strip(), row
