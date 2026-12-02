"""The warrior-caste projection: men by class and single year of age, one year at a time.

State ``n[b, c, a]``: run ``b`` of a batch, class ``c``, age ``a = 0 .. A-1``. Every run in a
batch shares the class structure but has its own rates, so a whole ensemble of parameter
sets (sampler walkers, posterior draws, counterfactual grids) advances in one array
operation per year.

One step, from the census at the start of year t to the census at the start of t + 1:

1. **Births** from the men alive at the census: ``sons[b, c] = sum_a m[b, c, a] n[b, c, a]``,
   sent to child classes by ``birth_class`` (columns sum to one).
2. **Background death**: survival ``p[b, c, a]`` (Siler life table).
3. **War death**: survival ``exp(-w[b, t] * exposure[c, a])``.
4. **Events** of year t (battles, the earthquake): an absolute count spread over the ages
   at risk in proportion to their numbers, or a fraction of them.
5. **Flows** between classes (agoge failure, demotion, promotion), each a hazard over an
   age band, applied in the order listed.
6. **Inflows** from outside the caste (enfranchisement).
7. **Ageing**: everyone moves up a year; the oldest age class dies; newborns enter age 0.

Every arrow in this list is one term of the box diagram in ``docs/model.md`` and one entry
of the projection matrix in :mod:`warriorcaste.analysis`, which reproduces a step exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Flow:
    """Men moving from class ``src`` to ``dst`` at a per-year hazard ``hazard[b, t]``."""

    name: str
    src: int
    dst: int
    age_min: int
    age_max: int
    hazard: FloatArray

    def probability(self, i: int) -> FloatArray:
        """P(moving during step i), shape (B,)."""
        return -np.expm1(-self.hazard[:, i])


@dataclass(frozen=True)
class Event:
    """A one-off loss in ``year``: ``count[b]`` men, or ``fraction[b]`` of those at risk."""

    name: str
    year: int
    cls: int
    age_min: int
    age_max: int
    count: FloatArray | None = None
    fraction: FloatArray | None = None

    def __post_init__(self) -> None:
        if (self.count is None) == (self.fraction is None):
            raise ValueError("an event needs exactly one of count or fraction")


@dataclass(frozen=True)
class Inflow:
    """``per_year[b, t]`` men joining class ``cls`` at age ``age`` from outside the caste."""

    name: str
    cls: int
    age: int
    per_year: FloatArray


@dataclass(frozen=True)
class Demography:
    """Time-invariant rates. Arrays carry a leading batch axis B."""

    survival: FloatArray  # (B, K, A) background one-year survival
    fertility: FloatArray  # (B, K, A) sons per man-year
    birth_class: FloatArray  # (K, K) child class x parent class, columns sum to 1
    war_exposure: FloatArray  # (K, A) relative exposure to the war hazard

    def __post_init__(self) -> None:
        B, K, A = self.survival.shape
        if self.fertility.shape != (B, K, A):
            raise ValueError("fertility must have the same shape as survival")
        if self.birth_class.shape != (K, K) or not np.allclose(self.birth_class.sum(0), 1.0):
            raise ValueError("birth_class must be K x K with columns summing to one")
        if self.war_exposure.shape != (K, A):
            raise ValueError("war_exposure must be K x A")

    @property
    def shape(self) -> tuple[int, int, int]:
        B, K, A = self.survival.shape
        return B, K, A


@dataclass(frozen=True)
class Scenario:
    """What happens year by year: war hazard, flows, events and inflows over ``n_steps``."""

    start: int  # calendar year of the first census (negative = BC)
    war: FloatArray  # (B, T)
    flows: tuple[Flow, ...] = ()
    events: tuple[Event, ...] = ()
    inflows: tuple[Inflow, ...] = ()

    @property
    def n_steps(self) -> int:
        return int(self.war.shape[1])

    @property
    def years(self) -> NDArray[np.int64]:
        """Census years, start .. start + T (T + 1 values)."""
        return np.arange(self.start, self.start + self.n_steps + 1)


ACCOUNTS = (
    "births",
    "deaths_background",
    "deaths_war",
    "deaths_event",
    "deaths_old_age",
    "inflow",
)


@dataclass
class Trajectory:
    """Census counts ``n[b, t, c, a]`` and the flows ``accounts[name][b, t, c]`` of each step."""

    years: NDArray[np.int64]
    n: FloatArray
    accounts: dict[str, FloatArray] = field(default_factory=dict)

    def index(self, year: int) -> int:
        i = int(year - self.years[0])
        if not 0 <= i < len(self.years):
            raise ValueError(f"year {year} outside the projection")
        return i

    def count(self, cls: int | Sequence[int], age_min: int, age_max: int) -> FloatArray:
        """Men of the given class(es) and ages, every census: shape (B, T + 1)."""
        c = [cls] if isinstance(cls, int) else list(cls)
        return np.asarray(self.n[:, :, c, age_min : age_max + 1].sum(axis=(2, 3)), dtype=float)

    def at(self, year: int, cls: int | Sequence[int], age_min: int, age_max: int) -> FloatArray:
        """Men of the given class(es) and ages at one census: shape (B,)."""
        return self.count(cls, age_min, age_max)[:, self.index(year)]

    def flow_total(self, name: str, first: int, last: int) -> FloatArray:
        """An account summed over the steps starting in years first .. last-1: shape (B, K)."""
        i, j = self.index(first), self.index(last)
        return np.asarray(self.accounts[name][:, i:j].sum(axis=1), dtype=float)


def _remove(pool: FloatArray, event: Event) -> FloatArray:
    """Men removed by an event from ``pool`` (B, ages), spread in proportion to numbers."""
    if event.fraction is not None:
        return np.asarray(pool * np.clip(event.fraction, 0.0, 1.0)[:, None], dtype=float)
    assert event.count is not None
    total = pool.sum(axis=1)
    taken = np.minimum(event.count, total)
    share = np.divide(taken, total, out=np.zeros_like(total), where=total > 0)
    return np.asarray(pool * share[:, None], dtype=float)


def step(
    dem: Demography,
    scen: Scenario,
    n: FloatArray,
    i: int,
    accounts: dict[str, FloatArray] | None = None,
) -> FloatArray:
    """Advance the census ``n`` (B, K, A) by one year (step ``i`` of the scenario)."""
    year = scen.start + i
    acc: dict[str, FloatArray] = {}

    sons = np.einsum("bka,bka->bk", dem.fertility, n)
    births = sons @ dem.birth_class.T
    acc["births"] = births

    n1 = n * dem.survival
    acc["deaths_background"] = (n - n1).sum(axis=2)

    n2 = n1 * np.exp(-scen.war[:, i, None, None] * dem.war_exposure[None])
    acc["deaths_war"] = (n1 - n2).sum(axis=2)

    lost = np.zeros(n.shape[:2])
    for ev in scen.events:
        if ev.year != year:
            continue
        sl = slice(ev.age_min, ev.age_max + 1)
        removed = _remove(n2[:, ev.cls, sl], ev)
        n2[:, ev.cls, sl] -= removed
        lost[:, ev.cls] += removed.sum(axis=1)
        if accounts is not None:
            key = f"event:{ev.name}"
            accounts.setdefault(key, np.zeros((n.shape[0], scen.n_steps, n.shape[1])))
            accounts[key][:, i, ev.cls] += removed.sum(axis=1)
    acc["deaths_event"] = lost

    for fl in scen.flows:
        sl = slice(fl.age_min, fl.age_max + 1)
        moved = n2[:, fl.src, sl] * fl.probability(i)[:, None]
        n2[:, fl.src, sl] -= moved
        n2[:, fl.dst, sl] += moved
        out = np.zeros(n.shape[:2])
        out[:, fl.src] = moved.sum(axis=1)
        inn = np.zeros(n.shape[:2])
        inn[:, fl.dst] = moved.sum(axis=1)
        acc[f"flow_out:{fl.name}"] = out
        acc[f"flow_in:{fl.name}"] = inn

    added = np.zeros(n.shape[:2])
    for inf in scen.inflows:
        n2[:, inf.cls, inf.age] += inf.per_year[:, i]
        added[:, inf.cls] += inf.per_year[:, i]
    acc["inflow"] = added

    new = np.empty_like(n2)
    new[:, :, 1:] = n2[:, :, :-1]
    new[:, :, 0] = births
    acc["deaths_old_age"] = n2[:, :, -1]

    if accounts is not None:
        for key, value in acc.items():
            accounts.setdefault(key, np.zeros((n.shape[0], scen.n_steps, n.shape[1])))
            accounts[key][:, i] = value
    return new


def project(
    dem: Demography, scen: Scenario, n0: FloatArray, keep_accounts: bool = True
) -> Trajectory:
    """Run the scenario from the census ``n0`` (B, K, A)."""
    B, K, A = dem.shape
    if n0.shape != (B, K, A) or scen.war.shape[0] != B:
        raise ValueError("n0, the demography and the scenario must share the batch shape")
    T = scen.n_steps
    out = np.empty((B, T + 1, K, A))
    out[:, 0] = n0
    accounts: dict[str, FloatArray] | None = {} if keep_accounts else None
    n = np.array(n0, dtype=float)
    for i in range(T):
        n = step(dem, scen, n, i, accounts)
        out[:, i + 1] = n
    return Trajectory(years=scen.years, n=out, accounts=accounts or {})


def constant(value: float | FloatArray, batch: int, n_steps: int) -> FloatArray:
    """A (B, T) schedule holding a scalar or a per-run (B,) value."""
    v = np.asarray(value, dtype=float)
    return np.asarray(np.broadcast_to(v.reshape(-1, 1), (batch, n_steps)).copy(), dtype=float)
