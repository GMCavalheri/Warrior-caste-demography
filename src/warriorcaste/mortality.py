"""Background mortality: the Siler competing-hazards model and its life table.

The Siler hazard has three parts, one for each phase of life:

    h(x) = a1 exp(-b1 x)  +  a2  +  a3 exp(b3 x)
           infant/child      constant   senescence

Its cumulative hazard has a closed form, so survivorship and one-year survival
probabilities are exact. A single *level* factor ``k`` multiplies all three parts; it is
chosen to hit a target life expectancy at birth (e0), which is how the model's prior on
ancient mortality (Coale-Demeny Model West Males level 4, e0 = 25.3, the table Scheidel
2003 uses for Spartans and helots) enters.

The default shape (``STANDARD``) is an assumption: at e0 = 25.3 about 36 % die before
age 5 and 54 % before age 20, of the same order as model life tables for high-mortality
populations. Only its level is fitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad, simpson
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Siler:
    """Siler hazard ``a1 e^(-b1 x) + a2 + a3 e^(b3 x)`` (rates per year, x in years)."""

    a1: float
    b1: float
    a2: float
    a3: float
    b3: float

    def __post_init__(self) -> None:
        if min(self.a1, self.b1, self.a2, self.a3, self.b3) < 0 or self.b1 == 0 or self.b3 == 0:
            raise ValueError("Siler parameters must be non-negative, with b1 and b3 positive")

    def hazard(self, x: ArrayLike) -> FloatArray:
        x = np.asarray(x, dtype=float)
        return np.asarray(
            self.a1 * np.exp(-self.b1 * x) + self.a2 + self.a3 * np.exp(self.b3 * x), dtype=float
        )

    def cumulative_hazard(self, x: ArrayLike) -> FloatArray:
        """H(x) = integral of h from 0 to x, in closed form."""
        x = np.asarray(x, dtype=float)
        return np.asarray(
            self.a1 / self.b1 * (1.0 - np.exp(-self.b1 * x))
            + self.a2 * x
            + self.a3 / self.b3 * np.expm1(self.b3 * x),
            dtype=float,
        )

    def survivorship(self, x: ArrayLike) -> FloatArray:
        """l(x) = P(alive at exact age x) = exp(-H(x))."""
        return np.exp(-self.cumulative_hazard(x))

    def scaled(self, k: float) -> Siler:
        """The same shape with every hazard multiplied by ``k`` (a mortality level)."""
        return Siler(self.a1 * k, self.b1, self.a2 * k, self.a3 * k, self.b3)

    def annual_survival(self, n_ages: int) -> FloatArray:
        """p(a) = l(a+1) / l(a) for a = 0 .. n_ages-1 (exact, from the closed form)."""
        a = np.arange(n_ages + 1, dtype=float)
        H = self.cumulative_hazard(a)
        return np.exp(-np.diff(H))


STANDARD = Siler(a1=0.351, b1=1.70, a2=0.0129, a3=0.000164, b3=0.0727)
"""Default high-mortality shape (an assumption; only its level is fitted)."""

E0_STANDARD_CD_WEST_M4 = 25.3
"""Coale-Demeny Model West Males level 4, e0 (Scheidel 2003, n. 9)."""


def life_expectancy(s: Siler, upper: float = 300.0) -> float:
    """e0 = integral of l(x) dx, by adaptive quadrature."""
    value, _ = quad(lambda x: float(s.survivorship(x)), 0.0, upper, limit=200)
    return float(value)


def remaining_life_expectancy(s: Siler, age: float, upper: float = 300.0) -> float:
    """e(x) = integral of l(y) from x on, divided by l(x)."""
    value, _ = quad(lambda y: float(s.survivorship(y)), age, upper, limit=200)
    return float(value / s.survivorship(age))


def siler_for_e0(e0: float, shape: Siler = STANDARD) -> Siler:
    """The level of ``shape`` whose life expectancy at birth is ``e0`` (root-finding)."""
    if not 5.0 <= e0 <= 90.0:
        raise ValueError("e0 must lie between 5 and 90 years")
    k = brentq(lambda k: life_expectancy(shape.scaled(k)) - e0, 1e-3, 50.0, xtol=1e-12)
    return shape.scaled(float(k))


@lru_cache(maxsize=8)
def _level_table(shape: Siler) -> tuple[FloatArray, FloatArray]:
    """e0 against log level on a fine grid, for fast vectorised inversion."""
    log_k = np.linspace(np.log(0.05), np.log(20.0), 2001)
    x = np.linspace(0.0, 300.0, 6001)
    H = np.asarray(shape.cumulative_hazard(x))
    l = np.exp(-np.exp(log_k)[:, None] * H[None, :])
    e0 = np.asarray(simpson(l, x=x, axis=1), dtype=float)
    return e0[::-1].copy(), log_k[::-1].copy()  # increasing e0


def level_for_e0(e0: ArrayLike, shape: Siler = STANDARD) -> FloatArray:
    """Vectorised inverse of e0(k), by interpolation on a fine log grid.

    Agrees with :func:`siler_for_e0` to about 1e-6 in k (tested); used inside the sampler,
    where a root-find per walker would dominate the run time.
    """
    e0_grid, log_k = _level_table(shape)
    e = np.asarray(e0, dtype=float)
    if np.any((e < e0_grid[0]) | (e > e0_grid[-1])):
        raise ValueError("e0 outside the tabulated range of this shape")
    return np.asarray(np.exp(np.interp(e, e0_grid, log_k)), dtype=float)


def annual_survival_for_e0(e0: ArrayLike, n_ages: int, shape: Siler = STANDARD) -> FloatArray:
    """One-year survival p(a), shape ``(*e0.shape, n_ages)``, at the level giving each e0."""
    k = level_for_e0(e0, shape)
    a = np.arange(n_ages + 1, dtype=float)
    dH = np.diff(np.asarray(shape.cumulative_hazard(a)))
    return np.exp(-k[..., None] * dH)
