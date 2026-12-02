"""How the ancient figures enter the likelihood: point estimates, upper and lower bounds.

Each figure is a statement about the number of Spartiate men in an age band in one year.
Its error is multiplicative (a lognormal with ``log_sd`` chosen by source quality), so:

* ``point``  ("about 8,000"):  log y ~ Normal(log N, sd), a density;
* ``upper``  ("not even 1,000"): P(log y_true < log value) = Phi((log value - log N) / sd);
* ``lower``  ("5,000 marched to Plataea"): Phi((log N - log value) / sd).

Bounds are censored observations: dropping them, or treating "fewer than 1,000" as
"1,000", would throw away or distort exactly what the sources say (the same mistake
Project A1 studies with exploding scouters).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import resources

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import log_ndtr

FloatArray = NDArray[np.float64]
KINDS = ("point", "upper", "lower")


@dataclass(frozen=True)
class Observation:
    id: str
    year: int  # negative = BC
    age_min: int
    age_max: int
    kind: str
    value: float
    log_sd: float
    source: str = ""
    tier: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.value <= 0 or self.log_sd <= 0:
            raise ValueError("value and log_sd must be positive")

    def log_likelihood(self, model: ArrayLike) -> FloatArray:
        """log p(figure | model count), vectorised over model counts."""
        m = np.maximum(np.asarray(model, dtype=float), 1e-9)
        z = (np.log(self.value) - np.log(m)) / self.log_sd
        if self.kind == "point":
            return np.asarray(-0.5 * z**2 - np.log(self.log_sd * np.sqrt(2 * np.pi)), dtype=float)
        if self.kind == "upper":
            return np.asarray(log_ndtr(z), dtype=float)
        return np.asarray(log_ndtr(-z), dtype=float)


def load(name: str = "sparta_observations.csv") -> tuple[Observation, ...]:
    """Observations from a packaged CSV (years given BC become negative)."""
    text = resources.files("warriorcaste.data").joinpath(name).read_text(encoding="utf-8")
    rows = csv.DictReader(text.splitlines())
    return tuple(
        Observation(
            id=r["id"],
            year=-int(r["year_bc"]),
            age_min=int(r["age_min"]),
            age_max=int(r["age_max"]),
            kind=r["kind"],
            value=float(r["value"]),
            log_sd=float(r["log_sd"]),
            source=r["source"],
            tier=r["tier"],
        )
        for r in rows
    )


def read_table(name: str) -> list[dict[str, str]]:
    """Any packaged CSV as a list of dicts."""
    text = resources.files("warriorcaste.data").joinpath(name).read_text(encoding="utf-8")
    return list(csv.DictReader(text.splitlines()))
