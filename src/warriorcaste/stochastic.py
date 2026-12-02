"""The binomial-chain twin of :mod:`warriorcaste.model`: whole men, random fates.

Same step, same order, same rates; every proportion becomes a random draw:

* sons ~ Poisson(sum_a m(a) n(a)), split among child classes multinomially;
* background and war survival ~ Binomial(n, p);
* an event with a count removes that many men (or all at risk) by a multivariate
  hypergeometric draw over ages; a fraction is a Binomial thinning;
* each flow moves Binomial(n, p) men;
* inflows are rounded to whole men.

Without capped events the expected next census equals the deterministic step (all
operations are linear thinnings), which the tests check against Monte Carlo standard errors.
Demographic noise is negligible for thousands of men and decisive for a dozen, which is
the point of having both.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .model import Demography, Scenario

IntArray = NDArray[np.int64]


def step(
    dem: Demography, scen: Scenario, n: IntArray, i: int, rng: np.random.Generator
) -> IntArray:
    """One stochastic year for every run in the batch; ``n`` is (B, K, A) integers."""
    year = scen.start + i
    B, K, A = n.shape
    sons = rng.poisson(np.einsum("bka,bka->bk", dem.fertility, n))
    births = np.zeros((B, K), dtype=np.int64)
    for c in range(K):
        births += rng.multinomial(sons[:, c], dem.birth_class[:, c])

    alive = rng.binomial(n, dem.survival)
    alive = rng.binomial(alive, np.exp(-scen.war[:, i, None, None] * dem.war_exposure[None]))

    for ev in scen.events:
        if ev.year != year:
            continue
        sl = slice(ev.age_min, ev.age_max + 1)
        pool = alive[:, ev.cls, sl]
        if ev.fraction is not None:
            alive[:, ev.cls, sl] -= rng.binomial(pool, np.clip(ev.fraction, 0, 1)[:, None])
        else:
            assert ev.count is not None
            for b in range(B):
                k = int(min(round(float(ev.count[b])), pool[b].sum()))
                if k > 0:
                    alive[b, ev.cls, sl] -= rng.multivariate_hypergeometric(pool[b], k)

    for fl in scen.flows:
        sl = slice(fl.age_min, fl.age_max + 1)
        moved = rng.binomial(alive[:, fl.src, sl], fl.probability(i)[:, None])
        alive[:, fl.src, sl] -= moved
        alive[:, fl.dst, sl] += moved

    for inf in scen.inflows:
        alive[:, inf.cls, inf.age] += np.rint(inf.per_year[:, i]).astype(np.int64)

    new = np.empty_like(alive)
    new[:, :, 1:] = alive[:, :, :-1]
    new[:, :, 0] = births
    return new


def project(
    dem: Demography, scen: Scenario, n0: IntArray, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Census counts ``n[b, t, c, a]`` for every year of the scenario."""
    B, K, A = dem.shape
    T = scen.n_steps
    out = np.empty((B, T + 1, K, A), dtype=np.int64)
    n = np.asarray(n0, dtype=np.int64).copy()
    out[:, 0] = n
    for i in range(T):
        n = step(dem, scen, n, i, rng)
        out[:, i + 1] = n
    return out


def round_census(n: NDArray[np.float64], rng: np.random.Generator) -> IntArray:
    """Integer census from expected counts, by unbiased stochastic rounding."""
    base = np.floor(n)
    return (base + (rng.random(n.shape) < (n - base))).astype(np.int64)
