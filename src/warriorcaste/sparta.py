"""Sparta, 500-244 BC: the warrior-caste model with Spartan classes, wars and events.

Classes: ``CITIZEN`` (Spartiates, the homoioi) and ``INFERIOR`` (hypomeiones: men born
Spartiate who lost the status, by failing the agoge or by no longer paying their mess
dues). Sons of citizens are born citizens; sons of inferiors are born inferiors.

Six parameters per run, fitted in :mod:`warriorcaste.calibration`:

* ``n0``        Spartiate men aged 20+ in 500 BC;
* ``e0``        background life expectancy at birth (Siler level);
* ``sons``      completed sons of a man married at 30 who lives to 60;
* ``war``       war-death hazard per year of full-intensity war, ages 20-59;
* ``quake``     share of boys and young men (7-29) killed in the earthquake of c. 464;
* ``demotion``  yearly hazard that an adult citizen loses his status (doubled after the
  loss of Messenia in 369, an assumption).

Fixed assumptions (labelled in ``docs/model.md``): 5 % fail the agoge at 20; inferiors face
half the citizens' war exposure; the documented battle losses in ``sparta_events.csv``;
the war-intensity calendar in ``sparta_war_calendar.csv``; Sparta stationary (r = 0) in
500 BC, as in Scheidel's model life table, so the starting age structure is the cohort
survivorship.

Counterfactual :class:`Levers` change customs (fertility, marriage age) over the whole run
and policy (war, battle losses, demotion, enfranchisement) from ``Levers.start``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import fertility as fert
from .model import Demography, Event, Flow, Inflow, Scenario, Trajectory, project
from .mortality import annual_survival_for_e0
from .observations import Observation, load, read_table

FloatArray = NDArray[np.float64]

CITIZEN, INFERIOR = 0, 1
N_AGES = 80
START = -500
END = -244
LEVY = (20, 59)
ADULT = (20, N_AGES - 1)
AGOGE_AGE = 19  # the transition at the end of age 19 decides status at 20
AGOGE_FAIL = 0.05
INFERIOR_EXPOSURE = 0.5
MESSENIA_YEAR = -369
MESSENIA_FACTOR = 2.0
QUAKE_YEAR = -464
QUAKE_AGES = (7, 29)
NAMES = ("n0", "e0", "sons", "war", "quake", "demotion")


@dataclass(frozen=True)
class Params:
    """One value per run for each of the six fitted parameters (arrays of shape (B,))."""

    n0: FloatArray
    e0: FloatArray
    sons: FloatArray
    war: FloatArray
    quake: FloatArray
    demotion: FloatArray

    @classmethod
    def of(cls, **values: ArrayLike) -> Params:
        arrays = {k: np.atleast_1d(np.asarray(values[k], dtype=float)) for k in NAMES}
        B = max(a.size for a in arrays.values())
        return cls(**{k: np.broadcast_to(a, (B,)).copy() for k, a in arrays.items()})

    @classmethod
    def from_matrix(cls, x: ArrayLike) -> Params:
        """From an array (B, 6) in the order of ``NAMES`` (natural scale)."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return cls(**{k: x[:, j].copy() for j, k in enumerate(NAMES)})

    def matrix(self) -> FloatArray:
        return np.column_stack([getattr(self, k) for k in NAMES])

    @property
    def batch(self) -> int:
        return int(self.n0.size)

    def take(self, idx: ArrayLike) -> Params:
        return Params(**{k: getattr(self, k)[idx] for k in NAMES})


@dataclass(frozen=True)
class Levers:
    """Counterfactual changes. Multipliers of 1, the historical marriage age and no
    enfranchisement reproduce history."""

    start: int = -478
    war: float = 1.0  # multiplies the war hazard of the calendar
    battles: float = 1.0  # multiplies the documented battle losses
    fertility: float = 1.0  # multiplies completed sons (customs: whole run)
    marriage_age: float = float(fert.REFERENCE_MARRIAGE_AGE)  # customs: whole run
    demotion: float = 1.0  # multiplies the demotion hazard
    enfranchise: float = 0.0  # outsiders admitted per year at age 20
    one_off: tuple[tuple[int, float], ...] = field(default_factory=tuple)  # (year, men aged 20)

    def with_(self, **changes: object) -> Levers:
        return replace(self, **changes)  # type: ignore[arg-type]


HISTORY = Levers()


def war_intensity(years: ArrayLike) -> FloatArray:
    """Relative war intensity (0-1) of each calendar year, from the calendar table."""
    y = np.asarray(years)
    out = np.zeros(y.shape)
    for row in read_table("sparta_war_calendar.csv"):
        start, end = -int(row["start_bc"]), -int(row["end_bc"])
        out[(y >= start) & (y <= end)] = float(row["intensity"])
    return out


def battles() -> list[tuple[str, int, float, int, int]]:
    """Documented battle losses used in the model: (name, year, Spartiates lost, ages)."""
    out = []
    for row in read_table("sparta_events.csv"):
        if row["used"] == "yes" and row["kind"] == "battle":
            out.append(
                (
                    row["id"],
                    -int(row["year_bc"]),
                    float(row["spartiates_lost"]),
                    int(row["age_min"]),
                    int(row["age_max"]),
                )
            )
    return out


def observations() -> tuple[Observation, ...]:
    return load("sparta_observations.csv")


def _exposure() -> FloatArray:
    e = np.zeros((2, N_AGES))
    e[CITIZEN, LEVY[0] : LEVY[1] + 1] = 1.0
    e[INFERIOR, LEVY[0] : LEVY[1] + 1] = INFERIOR_EXPOSURE
    return e


def build(
    p: Params, levers: Levers = HISTORY, start: int = START, end: int = END
) -> tuple[Demography, Scenario, FloatArray]:
    """Demography, scenario and starting census for a batch of parameter sets."""
    B, A = p.batch, N_AGES
    years = np.arange(start, end)
    T = len(years)
    after = years >= levers.start

    surv = annual_survival_for_e0(p.e0, A)
    survival = np.repeat(surv[:, None, :], 2, axis=1)
    m = fert.schedule(p.sons * levers.fertility, A, levers.marriage_age)
    fertility = np.repeat(m[:, None, :], 2, axis=1)
    dem = Demography(survival, fertility, np.eye(2), _exposure())

    intensity = war_intensity(years) * np.where(after, levers.war, 1.0)
    war = p.war[:, None] * intensity[None, :]

    demote = p.demotion[:, None] * np.where(years >= MESSENIA_YEAR, MESSENIA_FACTOR, 1.0)
    demote = demote * np.where(after, levers.demotion, 1.0)[None, :]
    agoge = np.full((B, T), -np.log1p(-AGOGE_FAIL))
    flows = (
        Flow("agoge", CITIZEN, INFERIOR, AGOGE_AGE, AGOGE_AGE, agoge),
        Flow("demotion", CITIZEN, INFERIOR, ADULT[0], ADULT[1], demote),
    )

    events = [Event("earthquake", QUAKE_YEAR, CITIZEN, *QUAKE_AGES, fraction=p.quake.copy())]
    for name, year, lost, a0, a1 in battles():
        scale = levers.battles if year >= levers.start else 1.0
        events.append(Event(name, year, CITIZEN, a0, a1, count=np.full(B, lost * scale)))

    inflows = []
    if levers.enfranchise > 0:
        inflows.append(
            Inflow(
                "enfranchise",
                CITIZEN,
                LEVY[0],
                np.where(after, levers.enfranchise, 0.0)[None, :] * np.ones((B, 1)),
            )
        )
    for k, (year, count) in enumerate(levers.one_off):
        per = np.where(years == year, count, 0.0)[None, :] * np.ones((B, 1))
        inflows.append(Inflow(f"one_off_{k}", CITIZEN, LEVY[0], per))

    scen = Scenario(start, war, tuple(flows), tuple(events), tuple(inflows))
    n0 = starting_census(p, dem, scen)
    return dem, scen, n0


def starting_census(p: Params, dem: Demography, scen: Scenario) -> FloatArray:
    """Stationary age structure (r = 0) under the first year's rates, scaled to ``n0`` men 20+.

    Citizens follow their cohort survivorship (including agoge failure and demotion);
    inferiors start empty, so every inferior in the run was made during it.
    """
    B, K, A = dem.shape
    keep = dem.survival[:, CITIZEN] * np.exp(-scen.war[:, :1] * dem.war_exposure[CITIZEN][None])
    for fl in scen.flows:
        if fl.src == CITIZEN:
            band = np.zeros(A)
            band[fl.age_min : fl.age_max + 1] = 1.0
            keep = keep * (1.0 - band[None, :] * fl.probability(0)[:, None])
    l = np.concatenate([np.ones((B, 1)), np.cumprod(keep[:, :-1], axis=1)], axis=1)
    scale = p.n0 / l[:, ADULT[0] :].sum(axis=1)
    n0 = np.zeros((B, K, A))
    n0[:, CITIZEN] = l * scale[:, None]
    return n0


def run(
    p: Params,
    levers: Levers = HISTORY,
    start: int = START,
    end: int = END,
    keep_accounts: bool = True,
) -> Trajectory:
    dem, scen, n0 = build(p, levers, start, end)
    return project(dem, scen, n0, keep_accounts=keep_accounts)


def log_likelihood(p: Params, obs: tuple[Observation, ...] | None = None) -> FloatArray:
    """Sum of the observation log-likelihoods for each run, shape (B,)."""
    obs = observations() if obs is None else obs
    traj = run(p, keep_accounts=False)
    total = np.zeros(p.batch)
    for o in obs:
        total += o.log_likelihood(traj.at(o.year, CITIZEN, o.age_min, o.age_max))
    return total


def citizens(traj: Trajectory, ages: tuple[int, int] = ADULT) -> FloatArray:
    """Spartiate men in an age band, every census: (B, T + 1)."""
    return traj.count(CITIZEN, *ages)


def where_the_men_went(
    traj: Trajectory, first: int = -480, last: int = -330
) -> dict[str, FloatArray]:
    """Entries and exits of the citizen class over [first, last), each of shape (B,)."""
    acc = traj.accounts
    i, j = traj.index(first), traj.index(last)

    def total(key: str) -> FloatArray:
        return np.asarray(acc[key][:, i:j, CITIZEN].sum(axis=1), dtype=float)

    battles_ = sum(
        (total(k) for k in acc if k.startswith("event:") and k != "event:earthquake"),
        start=np.zeros(traj.n.shape[0]),
    )
    return {
        "births": total("births"),
        "inflow": total("inflow"),
        "deaths_background": total("deaths_background") + total("deaths_old_age"),
        "deaths_war": total("deaths_war"),
        "deaths_battles": battles_,
        "deaths_earthquake": total("event:earthquake"),
        "agoge_failure": total("flow_out:agoge"),
        "demotion": total("flow_out:demotion"),
    }


def war_share(flows: dict[str, FloatArray]) -> FloatArray:
    """Share of the 'abnormal' exits (war, battles, earthquake, loss of status) due to war."""
    war = flows["deaths_war"] + flows["deaths_battles"]
    other = flows["deaths_earthquake"] + flows["agoge_failure"] + flows["demotion"]
    return np.asarray(war / np.maximum(war + other, 1e-12), dtype=float)
