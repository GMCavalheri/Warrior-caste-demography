"""Fitting the Sparta model: priors, rival hypotheses, MAP, profiles, posterior, evidence.

Parameters are sampled on an unconstrained scale ``u``:

    u = (log n0, e0, log sons, log war, logit quake, log demotion)

with independent normal priors on ``u`` (lognormal or logit-normal on the natural scale):

    log n0      ~ N(log 9,000, 0.5)    Scheidel/Figueira: 8,000-9,000 adult men at the peak
    e0          ~ N(25.3, 3)           Coale-Demeny West Males level 4 (Scheidel 2003)
    log sons    ~ N(log 3, 0.5)        completed sons of a man married at 30 (assumption)
    log war     ~ N(log 0.01, 1)       1 % a year in full war, ages 20-59 (assumption)
    logit quake ~ N(logit 0.15, 1)     share of the young killed c. 464 (assumption)
    log demot.  ~ N(log 0.005, 1)      0.5 % of citizens a year lose status (assumption)

The **rival hypotheses** switch causes off by pinning parameters at negligible values:

* ``attrition``     war only: no demotion, no earthquake losses;
* ``status``        loss of citizenship only: no war hazard (documented battles stay);
* ``reproduction``  Doran (2011): no war hazard, no demotion; the earthquake shock and
  fertility do the work;
* ``full``          all causes free.

Documented battle losses are data and stay in every hypothesis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import emcee
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from . import sparta as S
from .observations import Observation

FloatArray = NDArray[np.float64]

U_NAMES = ("log_n0", "e0", "log_sons", "log_war", "logit_quake", "log_demotion")
PRIOR_MEAN = np.array([np.log(9000.0), 25.3, np.log(3.0), np.log(0.01), logit(0.15), np.log(0.005)])
PRIOR_SD = np.array([0.5, 3.0, 0.5, 1.0, 1.0, 1.0])
E0_BOUNDS = (15.0, 45.0)
OFF = {"log_war": np.log(1e-8), "logit_quake": logit(1e-8), "log_demotion": np.log(1e-8)}

HYPOTHESES: dict[str, dict[str, float]] = {
    "full": {},
    "attrition": {"logit_quake": OFF["logit_quake"], "log_demotion": OFF["log_demotion"]},
    "status": {"log_war": OFF["log_war"], "logit_quake": OFF["logit_quake"]},
    "reproduction": {"log_war": OFF["log_war"], "log_demotion": OFF["log_demotion"]},
}


def to_params(u: ArrayLike) -> S.Params:
    """Natural-scale parameters from unconstrained rows u (B, 6)."""
    u = np.atleast_2d(np.asarray(u, dtype=float))
    return S.Params.of(
        n0=np.exp(u[:, 0]),
        e0=u[:, 1],
        sons=np.exp(u[:, 2]),
        war=np.exp(u[:, 3]),
        quake=expit(u[:, 4]),
        demotion=np.exp(u[:, 5]),
    )


def to_u(p: S.Params) -> FloatArray:
    return np.column_stack(
        [np.log(p.n0), p.e0, np.log(p.sons), np.log(p.war), logit(p.quake), np.log(p.demotion)]
    )


@dataclass(frozen=True)
class Model:
    """A hypothesis: which components of u are free, and the values of the pinned ones."""

    name: str
    fixed: dict[str, float]
    obs: tuple[Observation, ...]
    prior_scale: float = 1.0  # multiplies every prior sd (prior-sensitivity runs)

    @classmethod
    def of(
        cls, name: str, obs: tuple[Observation, ...] | None = None, prior_scale: float = 1.0
    ) -> Model:
        return cls(name, HYPOTHESES[name], S.observations() if obs is None else obs, prior_scale)

    @property
    def free(self) -> tuple[int, ...]:
        return tuple(j for j, k in enumerate(U_NAMES) if k not in self.fixed)

    @property
    def dim(self) -> int:
        return len(self.free)

    def full_u(self, z: ArrayLike) -> FloatArray:
        """Expand free coordinates z (B, d) to full u (B, 6)."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        u = np.tile(PRIOR_MEAN, (z.shape[0], 1))
        for k, v in self.fixed.items():
            u[:, U_NAMES.index(k)] = v
        u[:, list(self.free)] = z
        return u

    def log_prior(self, z: ArrayLike) -> FloatArray:
        z = np.atleast_2d(np.asarray(z, dtype=float))
        mu, sd = PRIOR_MEAN[list(self.free)], self.prior_scale * PRIOR_SD[list(self.free)]
        lp = np.sum(-0.5 * ((z - mu) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi)), axis=1)
        e0 = self.full_u(z)[:, 1]
        return np.where((e0 > E0_BOUNDS[0]) & (e0 < E0_BOUNDS[1]), lp, -np.inf)

    def log_likelihood(self, z: ArrayLike) -> FloatArray:
        u = self.full_u(z)
        ok = (u[:, 1] > E0_BOUNDS[0]) & (u[:, 1] < E0_BOUNDS[1])
        out = np.full(u.shape[0], -np.inf)
        if ok.any():
            out[ok] = S.log_likelihood(to_params(u[ok]), self.obs)
        return out

    def log_posterior(self, z: ArrayLike) -> FloatArray:
        lp = self.log_prior(z)
        out = np.full(lp.shape, -np.inf)
        ok = np.isfinite(lp)
        if ok.any():
            out[ok] = lp[ok] + self.log_likelihood(np.atleast_2d(z)[ok])
        return out

    def prior_draws(self, n: int, rng: np.random.Generator) -> FloatArray:
        mu, sd = PRIOR_MEAN[list(self.free)], self.prior_scale * PRIOR_SD[list(self.free)]
        z = mu + sd * rng.standard_normal((n, self.dim))
        if 1 in self.free:
            e0j = self.free.index(1)
            z[:, e0j] = np.clip(z[:, e0j], E0_BOUNDS[0] + 1e-6, E0_BOUNDS[1] - 1e-6)
        return np.asarray(z, dtype=float)


@dataclass(frozen=True)
class Optimum:
    z: FloatArray
    value: float
    n_starts: int


def maximise(f: Callable[[FloatArray], float], starts: FloatArray, maxiter: int = 4000) -> Optimum:
    """Best Nelder-Mead result over several starting points."""
    best: tuple[float, FloatArray] | None = None
    for x0 in starts:
        res = minimize(  # type: ignore[call-overload]
            lambda x: -f(x),
            x0,
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-8},
        )
        if np.isfinite(res.fun) and (best is None or -res.fun > best[0]):
            best = (-float(res.fun), np.asarray(res.x, dtype=float))
    if best is None:
        raise RuntimeError("no start gave a finite objective")
    return Optimum(z=best[1], value=best[0], n_starts=len(starts))


def fit_map(model: Model, rng: np.random.Generator, n_starts: int = 8) -> Optimum:
    """Maximum a posteriori estimate, multi-start from the best of many prior draws."""
    pool = model.prior_draws(2000, rng)
    lp = model.log_posterior(pool)
    starts = pool[np.argsort(lp)[::-1][:n_starts]]
    return maximise(lambda z: float(model.log_posterior(z)[0]), starts)


def fit_mle(model: Model, rng: np.random.Generator, n_starts: int = 8) -> Optimum:
    """Maximum likelihood (priors dropped, e0 kept within its bounds)."""
    pool = model.prior_draws(2000, rng)
    ll = model.log_likelihood(pool)
    starts = pool[np.argsort(ll)[::-1][:n_starts]]
    return maximise(lambda z: float(model.log_likelihood(z)[0]), starts)


def profile(
    model: Model, start: FloatArray, coord: int, grid: ArrayLike, maxiter: int = 1500
) -> FloatArray:
    """Profile log-likelihood: at each value of free coordinate ``coord``, maximise the rest.

    The grid is walked outwards from the point nearest ``start`` in both directions; each
    point is optimised from two starts (the neighbour's optimum and ``start`` itself), so a
    poor local optimum at one point does not propagate along the walk.
    """
    others = [j for j in range(model.dim) if j != coord]
    g = np.asarray(grid, dtype=float)
    home = np.asarray(start, dtype=float)[others]
    out = np.empty(len(g))
    centre = int(np.argmin(np.abs(g - start[coord])))
    for direction in (range(centre, len(g)), range(centre, -1, -1)):
        x0 = home
        for k in direction:

            def f(x: FloatArray, v: float = float(g[k])) -> float:
                z = np.empty(model.dim)
                z[coord] = v
                z[others] = x
                return float(model.log_likelihood(z)[0])

            opt = maximise(f, np.array([x0, home]), maxiter=maxiter)
            x0 = opt.z
            out[k] = opt.value if k != centre or direction.step == 1 else max(out[k], opt.value)
    return out


@dataclass(frozen=True)
class Posterior:
    model: Model
    samples: FloatArray  # free coordinates, (S, d)
    log_post: FloatArray
    acceptance: float
    autocorr: FloatArray

    @property
    def u(self) -> FloatArray:
        return self.model.full_u(self.samples)

    @property
    def params(self) -> S.Params:
        return to_params(self.u)


def sample(
    model: Model,
    start: FloatArray,
    seed: int,
    n_walkers: int = 32,
    n_steps: int = 3000,
    burn: int = 1000,
    thin: int = 10,
) -> Posterior:
    """Affine-invariant ensemble MCMC (emcee), vectorised over walkers, fixed seed."""
    rng = np.random.default_rng(seed)
    p0 = start + 1e-3 * rng.standard_normal((n_walkers, model.dim))
    sampler = emcee.EnsembleSampler(n_walkers, model.dim, model.log_posterior, vectorize=True)
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(p0, n_steps, progress=False)
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    lp = sampler.get_log_prob(discard=burn, thin=thin, flat=True)
    tau = sampler.get_autocorr_time(discard=burn, quiet=True)
    return Posterior(
        model,
        np.asarray(chain),
        np.asarray(lp),
        float(np.mean(sampler.acceptance_fraction)),
        np.asarray(tau),
    )


def log_evidence(
    model: Model, n: int, rng: np.random.Generator, batch: int = 500
) -> tuple[float, float]:
    """log p(data | hypothesis) by simple Monte Carlo over the prior, with its standard error.

    Bayes factors between hypotheses are differences of these; they depend on the priors,
    which is stated wherever they are reported.
    """
    ll = np.concatenate(
        [model.log_likelihood(model.prior_draws(batch, rng)) for _ in range(n // batch)]
    )
    m = len(ll)
    logz = float(logsumexp(ll) - np.log(m))
    w = np.exp(ll - logsumexp(ll))
    ess = 1.0 / np.sum(w**2)
    return logz, float(np.sqrt(max(1.0 / ess - 1.0 / m, 0.0)))


def expected_posterior_sd(
    target: ArrayLike,
    candidate: ArrayLike,
    log_sd: float,
    rng: np.random.Generator,
    n_rep: int = 400,
) -> float:
    """Pre-posterior analysis: expected posterior sd of ``target`` after observing ``candidate``.

    Both are evaluated on the same posterior samples. A datum y = candidate(theta*) e^(sd eps)
    is simulated from a random sample theta*, the samples are reweighted by its likelihood,
    and the weighted sd of the target is averaged over replications.
    """
    t = np.asarray(target, dtype=float)
    g = np.log(np.maximum(np.asarray(candidate, dtype=float), 1e-9))
    sds = []
    for _ in range(n_rep):
        s = rng.integers(len(t))
        y = g[s] + log_sd * rng.standard_normal()
        lw = -0.5 * ((y - g) / log_sd) ** 2
        w = np.exp(lw - logsumexp(lw))
        mean = np.sum(w * t)
        sds.append(np.sqrt(np.sum(w * (t - mean) ** 2)))
    return float(np.mean(sds))
