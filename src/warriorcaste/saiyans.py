"""The Saiyans: Toriyama's pyramid run through the warrior-caste engine.

Canon (``saiyan_canon.csv``, tier-labelled) gives almost no numbers: almost everyone is
low-class, there are about ten mid-class warriors, and the elite is King Vegeta and
Prince Vegeta. Rank is set at birth by innate battle power and a warrior whose power rises
a lot can be promoted. Saiyans naturally outlive humans but many die in battle, they have
little idea of family, and low-class infants are sent off-world. The total population has
no source; it is scanned, never assumed.

Everything else here is an assumption, chosen to express those statements:

* natural life expectancy 60 (longer than any ancient human population) with a
  reproductive span stretched to age 80 ("long youth");
* few families: ``sons`` completed sons per man is a free parameter, scanned;
* war hazard ``war`` from age 16 to 79; mid-class warriors face half of it;
* infants on pod missions (ages 1-5) face an extra hazard ``pods``;
* class at birth: innate power is lognormal, and the top share ``q`` of births are
  mid-class; promotion low -> mid at hazard ``rho`` from age 16.

The royal line is two people, so it is simulated person by person, not as a compartment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from . import analysis
from . import fertility as fert
from .model import Demography, Flow, Scenario, constant
from .mortality import annual_survival_for_e0

FloatArray = NDArray[np.float64]

LOW, MID = 0, 1
N_AGES = 100
ADULT = 16
NATURAL_E0 = 60.0
PLATEAU_END, LAST_AGE = 60, 80
POD_AGES = (1, 5)


@dataclass(frozen=True)
class Saiyans:
    """Assumed Saiyan rates (one parameter set)."""

    sons: float = 1.5
    war: float = 0.03
    pods: float = 0.05
    q: float = 0.001  # share of births in the mid class
    rho: float = 0.0  # promotion hazard low -> mid
    e0: float = NATURAL_E0
    mid_exposure: float = 0.5

    def build(self, n_steps: int = 1) -> tuple[Demography, Scenario]:
        surv = annual_survival_for_e0(np.array([self.e0]), N_AGES)
        survival = np.repeat(surv[:, None, :], 2, axis=1)
        m = fert.schedule(np.array([self.sons]), N_AGES, plateau_end=PLATEAU_END, last_age=LAST_AGE)
        fertility = np.repeat(m[:, None, :], 2, axis=1)
        birth = np.array([[1 - self.q, 1 - self.q], [self.q, self.q]])
        expo = np.zeros((2, N_AGES))
        expo[LOW, ADULT:] = 1.0
        expo[MID, ADULT:] = self.mid_exposure
        # pod missions: an extra hazard on infants of both classes, folded into survival
        pod = np.ones(N_AGES)
        pod[POD_AGES[0] : POD_AGES[1] + 1] = np.exp(-self.pods)
        survival = survival * pod[None, None, :]
        dem = Demography(survival, fertility, birth, expo)
        flows = (Flow("promotion", LOW, MID, ADULT, N_AGES - 1, constant(self.rho, 1, n_steps)),)
        return dem, Scenario(0, constant(self.war, 1, n_steps), flows)

    def with_(self, **changes: float) -> Saiyans:
        return Saiyans(**{**self.__dict__, **changes})


def r0(s: Saiyans) -> float:
    dem, scen = s.build()
    return analysis.net_reproduction(*analysis.split_matrix(dem, scen))


def lam(s: Saiyans) -> float:
    dem, scen = s.build()
    return analysis.dominant(analysis.projection_matrix(dem, scen)).lam


def replacement_sons(s: Saiyans) -> float:
    """Completed sons per man that make R0 = 1 (R0 is proportional to sons)."""
    return s.sons / r0(s)


def critical_war(s: Saiyans, hi: float = 0.5) -> float:
    """War hazard at which R0 = 1 (nan if R0 < 1 even in peace)."""
    return analysis.threshold(lambda w: r0(s.with_(war=w)), 1.0, 0.0, hi)


def stable_classes(s: Saiyans) -> FloatArray:
    """Shares of (low, mid) in the stable population, all ages."""
    dem, scen = s.build()
    w = analysis.dominant(analysis.projection_matrix(dem, scen)).w.reshape(2, N_AGES)
    return np.asarray(w.sum(axis=1), dtype=float)


def mid_count(s: Saiyans, population: float) -> float:
    """Expected mid-class warriors in a stable population of ``population`` (all ages)."""
    return float(population * stable_classes(s)[MID])


def birth_share_for(population: float, mid: float = 10.0, s: Saiyans | None = None) -> float:
    """Share of births born mid-class that gives ``mid`` mid-class warriors (no promotion)."""
    base = (s or Saiyans()).with_(rho=0.0)
    return analysis.threshold(lambda q: mid_count(base.with_(q=q), population), mid, 0.0, 0.5)


def promotion_for(population: float, mid: float = 10.0, s: Saiyans | None = None) -> float:
    """Promotion hazard that alone (no mid-class births) gives ``mid`` mid-class warriors."""
    base = (s or Saiyans()).with_(q=0.0)
    return analysis.threshold(lambda r: mid_count(base.with_(rho=r), population), mid, 0.0, 0.5)


def sigma_threshold(q: float) -> float:
    """How many standard deviations of log innate power above the mean the mid-class cut is."""
    return float(norm.isf(q))


def royal_line_extinction(
    hazard: float, years: int, rng: np.random.Generator, heir_rate: float = 0.0, n: int = 100_000
) -> FloatArray:
    """P(no male royal left) by each year 0..years, by Monte Carlo.

    Two royals at the start; each dies with ``hazard`` a year; while a royal lives, new heirs
    are born at ``heir_rate`` a year (a Poisson process). With ``heir_rate = 0`` the exact
    answer is (1 - e^(-h t))^2, which the tests compare against.
    """
    alive = np.full(n, 2, dtype=np.int64)
    out = np.empty(years + 1)
    out[0] = 0.0
    p_die = -np.expm1(-hazard)
    for t in range(1, years + 1):
        alive = alive - rng.binomial(alive, p_die)
        if heir_rate > 0:
            alive = alive + np.where(alive > 0, rng.poisson(heir_rate, n), 0)
        out[t] = np.mean(alive == 0)
    return out


def survivors(population: float, off_world: float) -> float:
    """Expected Saiyans who escape a blast that kills everyone on the planet."""
    return population * off_world


def implied_off_world(population: float, known: int) -> float:
    """Off-world share implied by ``known`` canon survivors."""
    return known / population


def p_all_male(k: int, female_share: float = 0.5) -> float:
    """Chance that ``k`` survivors picked at random are all men."""
    return float((1 - female_share) ** k)
