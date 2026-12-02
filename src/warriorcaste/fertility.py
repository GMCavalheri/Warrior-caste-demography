"""Male fertility: sons born per man per year, by age.

The model is one-sex and male, because every Spartan count is a count of men; women enter
only through this schedule. A married man of age ``a`` fathers ``f * g(a)`` sons a year,
where ``g`` is a fixed age pattern (1 up to age 40, then falling linearly to 0 at 60, as
wives age and remarriage thins out; an assumption) and ``f`` is a fitted scale. Before the
marriage age he fathers none.

The scale is reported as *completed sons*: the sons of a man who marries at the reference
age (30) and survives to 60. Lowering the marriage age then adds whole years of fertility,
which is how the "earlier marriage" lever works.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

REFERENCE_MARRIAGE_AGE = 30
PLATEAU_END = 40
LAST_AGE = 60


def age_pattern(
    n_ages: int, plateau_end: int = PLATEAU_END, last_age: int = LAST_AGE
) -> FloatArray:
    """g(a): 1 up to ``plateau_end``, linear to 0 at ``last_age``, 0 after."""
    a = np.arange(n_ages, dtype=float)
    g = np.clip((last_age - a) / (last_age - plateau_end), 0.0, 1.0)
    return np.asarray(g, dtype=float)


def schedule(
    completed_sons: ArrayLike,
    n_ages: int,
    marriage_age: ArrayLike = REFERENCE_MARRIAGE_AGE,
    plateau_end: int = PLATEAU_END,
    last_age: int = LAST_AGE,
) -> FloatArray:
    """m(a) = sons per man-year at each age, shape ``(*batch, n_ages)``.

    ``completed_sons`` and ``marriage_age`` broadcast against each other (one value per
    model run in a batch). ``plateau_end`` and ``last_age`` stretch the age pattern for a
    longer-lived people (the Saiyans' "long youth").
    """
    sons = np.asarray(completed_sons, dtype=float)
    marry = np.asarray(marriage_age, dtype=float)
    if np.any(sons < 0):
        raise ValueError("completed sons must be non-negative")
    g = age_pattern(n_ages, plateau_end, last_age)
    per_year = sons / g[REFERENCE_MARRIAGE_AGE:].sum()
    a = np.arange(n_ages, dtype=float)
    married = a >= marry[..., None]
    return np.asarray(per_year[..., None] * g * married, dtype=float)


def lifetime_sons(m: ArrayLike) -> FloatArray:
    """Sons of a man who survives every year of the schedule (sum over ages)."""
    return np.asarray(np.sum(np.asarray(m, dtype=float), axis=-1), dtype=float)
