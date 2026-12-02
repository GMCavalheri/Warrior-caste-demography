"""Shared fixtures: small two-class demographies with known structure."""

from __future__ import annotations

import numpy as np
import pytest

from warriorcaste import fertility as fert
from warriorcaste.model import Demography, Flow, Scenario, constant
from warriorcaste.mortality import annual_survival_for_e0

A = 80


def two_class(
    batch: int = 1,
    sons: float = 3.0,
    e0: float = 25.3,
    war: float = 0.01,
    demote: float = 0.004,
    n_steps: int = 50,
    birth_mix: float = 0.0,
):
    """Citizens (0) and inferiors (1), births mostly into the parent's class."""
    surv = annual_survival_for_e0(np.full(batch, e0), A)
    survival = np.repeat(surv[:, None, :], 2, axis=1)
    m = fert.schedule(np.full(batch, sons), A)
    fertility = np.repeat(m[:, None, :], 2, axis=1)
    birth = np.array([[1 - birth_mix, birth_mix], [birth_mix, 1 - birth_mix]])
    expo = np.zeros((2, A))
    expo[0, 20:60] = 1.0
    expo[1, 20:60] = 0.5
    dem = Demography(survival, fertility, birth, expo)
    flows = (
        Flow("agoge", 0, 1, 19, 19, constant(-np.log(0.95), batch, n_steps)),
        Flow("demotion", 0, 1, 20, 79, constant(demote, batch, n_steps)),
        Flow("promotion", 1, 0, 20, 40, constant(0.002, batch, n_steps)),
    )
    scen = Scenario(-500, constant(war, batch, n_steps), flows)
    return dem, scen


@pytest.fixture
def caste():
    return two_class()


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
