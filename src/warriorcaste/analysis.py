"""Threshold quantities of the caste: projection matrix, growth rate, R0, elasticities.

With the rates of one year held fixed (no events, no inflows), a step of
:func:`warriorcaste.model.step` is linear: ``n(t+1) = M n(t)``. ``M`` is a block Leslie
matrix over (class, age), built here entry by entry from the box diagram. The tests check
that ``M @ n`` equals a model step to 1e-10, so the two constructions guard each other.

From ``M``:

* the dominant eigenvalue ``lambda`` (growth factor per year) with its stable structure
  ``w`` and reproductive values ``v``;
* the net reproduction number ``R0`` from the next-generation matrix: split
  ``M = F + T`` into births ``F`` and survival/transition ``T``; then
  ``R0 = rho(F (I - T)^-1)``, sons per son over a lifetime. ``lambda > 1`` exactly when
  ``R0 > 1``;
* elasticities ``e_ij = (m_ij / lambda) v_i w_j / <v, w>``, which sum to one and say which
  entries of the life cycle the growth rate is most sensitive to, proportionally.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from .model import Demography, Scenario

FloatArray = NDArray[np.float64]


def _survival_block(dem: Demography, scen: Scenario, b: int, i: int, a: int) -> FloatArray:
    """K x K matrix taking the men of age ``a`` to their class one year later (before ageing)."""
    K = dem.shape[1]
    keep = dem.survival[b, :, a] * np.exp(-scen.war[b, i] * dem.war_exposure[:, a])
    S = np.diag(keep)
    for fl in scen.flows:
        if fl.age_min <= a <= fl.age_max:
            p = float(-np.expm1(-fl.hazard[b, i]))
            F = np.eye(K)
            F[fl.src, fl.src] -= p
            F[fl.dst, fl.src] += p
            S = F @ S
    return S


def split_matrix(
    dem: Demography, scen: Scenario, b: int = 0, i: int = 0
) -> tuple[FloatArray, FloatArray]:
    """Births ``F`` and survival/transitions ``T`` of run ``b`` at step ``i``; ``M = F + T``.

    The state is flattened as ``index = class * A + age``.
    """
    _, K, A = dem.shape
    F = np.zeros((K * A, K * A))
    T = np.zeros((K * A, K * A))
    for c in range(K):
        for child in range(K):
            F[child * A, c * A : (c + 1) * A] = dem.birth_class[child, c] * dem.fertility[b, c]
    for a in range(A - 1):
        S = _survival_block(dem, scen, b, i, a)
        for c in range(K):
            for c2 in range(K):
                T[c2 * A + a + 1, c * A + a] = S[c2, c]
    return F, T


def class_block(M: FloatArray, cls: int, n_ages: int) -> FloatArray:
    """The sub-matrix of one class (rows and columns of its ages).

    For a class that nobody re-enters once they leave (Spartiates: demoted men and their sons
    never return), this block alone governs the class: its eigenvalue is the class's own
    growth factor and its next-generation matrix gives the class's own R0, whatever the
    other classes do.
    """
    sl = slice(cls * n_ages, (cls + 1) * n_ages)
    return np.asarray(M[sl, sl], dtype=float)


def projection_matrix(dem: Demography, scen: Scenario, b: int = 0, i: int = 0) -> FloatArray:
    """The block Leslie matrix ``M`` of run ``b`` at step ``i`` (events and inflows excluded)."""
    F, T = split_matrix(dem, scen, b, i)
    return F + T


@dataclass(frozen=True)
class Dominant:
    """Dominant eigenvalue ``lam``, stable structure ``w`` (sums to 1), reproductive values."""

    lam: float
    w: FloatArray
    v: FloatArray

    @property
    def r(self) -> float:
        """Intrinsic rate of increase, per year."""
        return float(np.log(self.lam))


def dominant(M: FloatArray) -> Dominant:
    """Perron root of a non-negative matrix, with its right and left eigenvectors."""
    vals, right = np.linalg.eig(M)
    k = int(np.argmax(vals.real))
    lam = float(vals[k].real)
    w = np.abs(right[:, k].real)
    w = w / w.sum()
    valsT, left = np.linalg.eig(M.T)
    kT = int(np.argmin(np.abs(valsT - lam)))
    v = np.abs(left[:, kT].real)
    v = v / (v @ w)
    return Dominant(lam=lam, w=w, v=v)


def damping_ratio(M: FloatArray) -> float:
    """lambda_1 / |lambda_2|: how fast a disturbed age structure returns to the stable one."""
    mags = np.sort(np.abs(np.linalg.eigvals(M)))[::-1]
    return float(mags[0] / mags[1]) if mags[1] > 0 else float("inf")


def elasticities(M: FloatArray) -> FloatArray:
    """e_ij = (m_ij / lambda) v_i w_j / <v, w>; they sum to one."""
    d = dominant(M)
    return np.asarray(M * np.outer(d.v, d.w) / (d.lam * (d.v @ d.w)), dtype=float)


def net_reproduction(F: FloatArray, T: FloatArray) -> float:
    """R0 = spectral radius of the next-generation matrix F (I - T)^-1."""
    n = T.shape[0]
    K = F @ np.linalg.inv(np.eye(n) - T)
    return float(np.max(np.abs(np.linalg.eigvals(K))))


def cohort_survivorship(
    dem: Demography, scen: Scenario, cls: int, b: int = 0, i: int = 0
) -> FloatArray:
    """l(a): P(a son born into ``cls`` is alive *and still in that class* at age a)."""
    A = dem.shape[2]
    l = np.ones(A)
    for a in range(A - 1):
        l[a + 1] = l[a] * _survival_block(dem, scen, b, i, a)[cls, cls]
    return l


def euler_lotka_r(l: ArrayLike, m: ArrayLike) -> float:
    """Root r of  sum_a exp(-r (a+1)) l(a) m(a) = 1.

    The ``a + 1`` is this model's timing: sons born in year t are first counted, at age 0,
    in the census of year t + 1.
    """
    l = np.asarray(l, dtype=float)
    m = np.asarray(m, dtype=float)
    a = np.arange(len(l)) + 1.0

    def f(r: float) -> float:
        return float(np.sum(np.exp(-r * a) * l * m) - 1.0)

    return float(brentq(f, -1.0, 1.0, xtol=1e-14))


def recovery_time(lam: float, loss: float) -> float:
    """Years for geometric growth at ``lam`` to make good the loss of a share ``loss``."""
    if not 0.0 <= loss < 1.0:
        raise ValueError("loss must be in [0, 1)")
    if loss == 0.0:
        return 0.0
    if lam <= 1.0:
        return float("inf")
    return float(np.log(1.0 / (1.0 - loss)) / np.log(lam))


def threshold(f: Callable[[float], float], target: float, lo: float, hi: float) -> float:
    """The x in [lo, hi] where a monotone f(x) crosses ``target`` (nan if it does not)."""
    flo, fhi = f(lo) - target, f(hi) - target
    if flo * fhi > 0:
        return float("nan")
    return float(brentq(lambda x: f(x) - target, lo, hi, xtol=1e-12))


def log_derivative(f: Callable[[float], float], x: float, h: float = 1e-4) -> float:
    """d ln f / d ln x by central differences on the log scale."""
    up, down = f(x * np.exp(h)), f(x * np.exp(-h))
    return float((np.log(up) - np.log(down)) / (2 * h))
