"""What would it have taken for Sparta to survive? Levers, a survival test and frontiers.

**Survival** is defined before looking at any result: Sparta survives if it can still put
the Plataea army in the field, at least ``THRESHOLD = 5,000`` Spartiates of levy age
(20-59), in every year from 400 to 250 BC. A lever "saves Sparta" when at least 90 % of the
posterior draws survive. The validation script repeats the analysis at 3,000 and 7,000
men to show how much the answers depend on that choice.

**Levers** (:class:`warriorcaste.sparta.Levers`):

* ``enfranchise``  admit outsiders (perioikoi, freed helots, mothakes) as citizens at 20;
* ``war``          fight less: scale the war hazard *and* the documented battle losses;
* ``fertility``    more sons per man (a change in customs, whole run);
* ``marriage``     marry younger (customs, whole run);
* ``demotion``     stop stripping citizens who cannot pay their mess dues.

Policy levers act from 478 BC, the first year after the Persian invasion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import analysis
from . import sparta as S

FloatArray = NDArray[np.float64]

THRESHOLD = 5000.0
WINDOW = (-400, -250)
END = -250
TARGET = 0.9


@dataclass(frozen=True)
class Lever:
    """A one-dimensional lever: how to build Levers from x, its range and its direction."""

    name: str
    label: str
    make: Callable[[float], S.Levers]
    history: float
    lo: float
    hi: float
    helps_upward: bool  # True if larger x helps survival


LEVERS: dict[str, Lever] = {
    "enfranchise": Lever(
        "enfranchise",
        "outsiders admitted per year",
        lambda x: S.Levers(enfranchise=x),
        0.0,
        0.0,
        600.0,
        True,
    ),
    "war": Lever(
        "war",
        "war deaths, share of history",
        lambda x: S.Levers(war=x, battles=x),
        1.0,
        0.0,
        1.0,
        False,
    ),
    "fertility": Lever(
        "fertility",
        "sons per man, multiple of fitted",
        lambda x: S.Levers(fertility=x),
        1.0,
        1.0,
        3.0,
        True,
    ),
    "marriage": Lever(
        "marriage",
        "men's marriage age",
        lambda x: S.Levers(marriage_age=x),
        30.0,
        16.0,
        30.0,
        False,
    ),
    "demotion": Lever(
        "demotion",
        "loss of status, share of history",
        lambda x: S.Levers(demotion=x),
        1.0,
        0.0,
        1.0,
        False,
    ),
}


def levy(
    params: S.Params, levers: S.Levers, end: int = END
) -> tuple[NDArray[np.int64], FloatArray]:
    """Census years and Spartiates of levy age (B, T + 1) under the given levers."""
    traj = S.run(params, levers, end=end, keep_accounts=False)
    return traj.years, S.citizens(traj, S.LEVY)


def survives(
    years: NDArray[np.int64],
    men: FloatArray,
    threshold: float = THRESHOLD,
    window: tuple[int, int] = WINDOW,
) -> NDArray[np.bool_]:
    """For each run, whether the levy stays at or above ``threshold`` through ``window``."""
    sel = (years >= window[0]) & (years <= window[1])
    return np.asarray(np.all(men[:, sel] >= threshold, axis=1))


def success(
    params: S.Params,
    levers: S.Levers,
    threshold: float = THRESHOLD,
    window: tuple[int, int] = WINDOW,
) -> float:
    """Share of the parameter draws in which Sparta survives."""
    years, men = levy(params, levers)
    return float(np.mean(survives(years, men, threshold, window)))


def required(
    params: S.Params,
    lever: Lever,
    target: float = TARGET,
    threshold: float = THRESHOLD,
    window: tuple[int, int] = WINDOW,
    iterations: int = 30,
) -> float:
    """Smallest move of one lever (from history) that makes ``success >= target``.

    Bisection on the lever's range, valid because success is monotone in each lever (more
    citizens in never means fewer out, a property the tests check). Returns nan if even the
    end of the range does not reach the target.
    """

    def ok(x: float) -> bool:
        return success(params, lever.make(x), threshold, window) >= target

    best = lever.hi if lever.helps_upward else lever.lo
    if not ok(best):
        return float("nan")
    a, b = (lever.history, best)  # a fails (or is history), b succeeds
    if ok(a):
        return float(a)
    for _ in range(iterations):
        mid = 0.5 * (a + b)
        if ok(mid):
            b = mid
        else:
            a = mid
    return float(b)


def grid(
    params: S.Params,
    make: Callable[[float, float], S.Levers],
    xs: FloatArray,
    ys: FloatArray,
    threshold: float = THRESHOLD,
) -> FloatArray:
    """Success probability over a two-lever grid, shape (len(ys), len(xs))."""
    out = np.empty((len(ys), len(xs)))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            out[i, j] = success(params, make(float(x), float(y)), threshold)
    return out


def regime_lambda(params: S.Params, levers: S.Levers, year: int, b: int = 0) -> float:
    """Growth factor of the citizen body under the rates of one calendar year."""
    dem, scen, _ = S.build(params.take([b]), levers)
    M = analysis.projection_matrix(dem, scen, 0, year - scen.start)
    return analysis.dominant(analysis.class_block(M, S.CITIZEN, S.N_AGES)).lam


def regime_r0(params: S.Params, levers: S.Levers, year: int, b: int = 0) -> float:
    """Sons per son (citizen class) under the rates of one calendar year."""
    dem, scen, _ = S.build(params.take([b]), levers)
    F, T = analysis.split_matrix(dem, scen, 0, year - scen.start)
    return analysis.net_reproduction(
        analysis.class_block(F, S.CITIZEN, S.N_AGES), analysis.class_block(T, S.CITIZEN, S.N_AGES)
    )
