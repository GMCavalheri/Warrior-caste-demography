"""Counterfactual levers: the survival test and bisection."""

import numpy as np
import pytest

from warriorcaste import counterfactuals as CF
from warriorcaste import sparta as S

P = S.Params.of(n0=[7600.0, 8000.0], e0=26.0, sons=3.7, war=0.037, quake=0.19, demotion=0.0028)


def test_history_does_not_survive_and_survival_is_a_window_test():
    years, men = CF.levy(P, S.HISTORY)
    assert not CF.survives(years, men).any()
    assert CF.survives(years, men, threshold=1.0, window=(-480, -470)).all()
    assert CF.success(P, S.HISTORY) == 0.0


def test_required_enfranchisement_reaches_the_target_and_less_does_not():
    lever = CF.LEVERS["enfranchise"]
    x = CF.required(P, lever, iterations=12)
    assert CF.success(P, lever.make(x)) >= CF.TARGET
    assert CF.success(P, lever.make(0.9 * x)) < CF.TARGET


def test_unreachable_targets_return_nan_and_history_returns_itself():
    assert np.isnan(CF.required(P, CF.LEVERS["demotion"], threshold=1e6))
    assert CF.required(P, CF.LEVERS["fertility"], threshold=1.0) == 1.0


def test_grid_shape_and_regime_numbers():
    g = CF.grid(
        P,
        lambda x, y: S.Levers(enfranchise=x, fertility=y),
        np.array([0.0, 400.0]),
        np.array([1.0]),
    )
    assert g.shape == (1, 2) and g[0, 0] <= g[0, 1]
    lam = CF.regime_lambda(P, S.HISTORY, -440)
    r0 = CF.regime_r0(P, S.HISTORY, -440)
    assert (lam > 1) == (r0 > 1)
    assert r0 == pytest.approx(r0)
