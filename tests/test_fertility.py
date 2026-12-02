"""Fertility schedule: totals in closed form."""

import numpy as np
import pytest

from warriorcaste import fertility as F


def test_reference_marriage_gives_the_completed_sons():
    m = F.schedule(3.0, 80)
    assert F.lifetime_sons(m) == pytest.approx(3.0, rel=1e-12)
    assert np.all(m[:30] == 0)


def test_earlier_marriage_adds_whole_years_of_fertility():
    g = F.age_pattern(80)
    m = F.schedule(3.0, 80, marriage_age=20)
    expected = 3.0 * g[20:].sum() / g[30:].sum()
    assert F.lifetime_sons(m) == pytest.approx(expected, rel=1e-12)
    # g = 1 at ages 20-40 (21 years), then (60 - a) / 20 for 41-59 (sum 9.5)
    assert expected == pytest.approx(3.0 * (21 + 9.5) / (11 + 9.5))


def test_schedule_broadcasts_over_a_batch():
    m = F.schedule(np.array([2.0, 4.0]), 80, marriage_age=np.array([30, 25]))
    assert m.shape == (2, 80)
    assert m[1, 25] > 0 and m[0, 25] == 0


def test_negative_sons_are_rejected():
    with pytest.raises(ValueError):
        F.schedule(-1.0, 80)
