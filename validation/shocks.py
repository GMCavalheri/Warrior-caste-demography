"""Phase 5: shocks and small numbers. Why small elites can't absorb shocks.

    uv run python validation/shocks.py        (needs validation/results/posterior_draws.csv)

1. Leuctra replayed under the posterior: the share of the levy lost, and whether peace
   alone could ever have made it good.
2. The echo: one loss of a third of the fighting men in a caste growing at 0, 1 and 2 % a
   year.
3. The scale experiment: the stochastic twin, stationary castes of 250 to 80,000 men, hit
   by battles whose size is set by the enemy (absolute) or scaled to the caste (proportional).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from warriorcaste import analysis, plotting, stochastic
from warriorcaste import counterfactuals as CF
from warriorcaste import sparta as S
from warriorcaste.model import Demography, Event, Scenario, constant, project

import common

SEED = 371
SIZES = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 80000]
BATTLE_RATE = 1 / 8  # one pitched battle every eight years on average (assumption)
YEARS = 150
REPS = 300
LOSSES = np.array([300.0, 91.0, 53.0, 150.0, 125.0, 400.0])  # sparta_events.csv
REGIME_WAR = 0.3  # calendar intensity of Hellenistic Sparta


def stationary_caste(median: S.Params, growth: float = 1.0) -> tuple[Demography, float, tuple]:
    """Posterior-median Spartan rates, fertility rescaled so the citizen block grows at ``growth``."""
    dem, scen, _ = S.build(median)
    war = float(median.war[0] * REGIME_WAR)
    flows = scen.flows

    def lam(f: float) -> float:
        d = Demography(dem.survival, dem.fertility * f, dem.birth_class, dem.war_exposure)
        sc = Scenario(
            0,
            constant(war, 1, 1),
            tuple(
                fl.__class__(fl.name, fl.src, fl.dst, fl.age_min, fl.age_max, fl.hazard[:, :1])
                for fl in flows
            ),
        )
        return analysis.dominant(
            analysis.class_block(analysis.projection_matrix(d, sc), 0, S.N_AGES)
        ).lam

    f = analysis.threshold(lam, growth, 0.2, 10.0)
    d = Demography(dem.survival, dem.fertility * f, dem.birth_class, dem.war_exposure)
    return d, war, flows


def scenario_for(
    dem: Demography, war: float, flows: tuple, batch: int, years: int, events: tuple = ()
) -> tuple[Demography, Scenario]:
    B = batch
    d = Demography(
        np.repeat(dem.survival, B, 0),
        np.repeat(dem.fertility, B, 0),
        dem.birth_class,
        dem.war_exposure,
    )
    fl = tuple(
        f.__class__(f.name, f.src, f.dst, f.age_min, f.age_max, np.full((B, years), f.hazard[0, 0]))
        for f in flows
    )
    return d, Scenario(0, constant(war, B, years), fl, events)


def stable_census(dem: Demography, war: float, flows: tuple, adults: float) -> np.ndarray:
    d, sc = scenario_for(dem, war, flows, 1, 1)
    w = analysis.dominant(analysis.class_block(analysis.projection_matrix(d, sc), 0, S.N_AGES)).w
    n = np.zeros((2, S.N_AGES))
    n[0] = w * adults / w[20:].sum()
    return n


def main() -> None:
    plotting.use_style()
    draws = S.Params.from_matrix(common.load_draws())
    B = draws.batch
    sections = []

    # 1. Leuctra replay
    tr = S.run(draws, keep_accounts=False)
    levy = tr.at(-371, S.CITIZEN, 20, 54)
    share = 400.0 / levy
    peace = S.Levers(start=-370, war=0.0, battles=0.0)
    lam = np.array([CF.regime_lambda(draws, peace, -360, b) for b in range(B)])
    rec = np.array(
        [
            analysis.recovery_time(float(l), float(min(s, 0.99)))
            for l, s in zip(lam, share, strict=True)
        ]
    )
    finite = rec[np.isfinite(rec)]
    sections.append(
        (
            "Leuctra, replayed under the posterior",
            common.table(
                ["quantity", "posterior"],
                [
                    ["Spartiates 20-54 just before the battle", common.interval(levy)],
                    ["share of them killed (400 men)", common.interval(share)],
                    [
                        "growth factor in total peace after 369 BC (no war at all)",
                        common.interval(lam, 3),
                    ],
                    [
                        "P(the loss is never made good, even in total peace)",
                        common.sig(float(np.mean(~np.isfinite(rec))), 2),
                    ],
                    [
                        "years to make it good, when possible",
                        common.interval(finite) if len(finite) else "never",
                    ],
                ],
            )
            + "\nAristotle's verdict (Politics 1270a): the state 'did not succeed in enduring a single blow, "
            "but perished owing to the smallness of its population'. For comparison, Thucydides (2.13) "
            "gives Athens 13,000 hoplites in the field and 16,000 more in garrisons in 431 BC: the same "
            "400 dead would have been under 1.5 % of them.\n",
        )
    )

    # 2. the echo
    median = S.Params.from_matrix(np.median(common.load_draws(), axis=0, keepdims=True))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    rows = []
    for growth, color in zip([1.0, 1.01, 1.02], plotting.SERIES, strict=False):
        dem, war, flows = stationary_caste(median, growth)
        n0 = stable_census(dem, war, flows, 1000.0)[None]
        T = 100
        loss = Event("battle", 10, 0, 20, 54, fraction=np.array([1 / 3]))
        d, sc = scenario_for(dem, war, flows, 1, T, (loss,))
        d0, sc0 = scenario_for(dem, war, flows, 1, T)
        hit = S.citizens(project(d, sc, n0, keep_accounts=False))[0]
        base = S.citizens(project(d0, sc0, n0, keep_accounts=False))[0]
        rel = hit / base
        ax.plot(
            np.arange(T + 1), rel, color=color, label=f"growth {100 * (growth - 1):.0f} % a year"
        )
        back = np.nonzero(hit >= base[10])[0]
        back = back[back > 10]
        rows.append(
            [
                f"{100 * (growth - 1):.0f} %",
                round(float(rel[40]), 3),
                round(float(rel[100]), 3),
                int(back[0] - 10) if len(back) else "never",
            ]
        )
    ax.axvline(10, color=plotting.INK_SECONDARY, lw=0.8, ls=":")
    ax.set_xlabel("years")
    ax.set_ylabel("men 20+, relative to the same caste unhit")
    ax.set_title("One battle that kills a third of the fighting men")
    ax.legend()
    fig.savefig(common.FIGURES / "echo.png")
    plt.close(fig)
    sections.append(
        (
            "The echo of a single loss",
            common.table(
                [
                    "caste growth",
                    "relative size 30 years on",
                    "100 years on",
                    "years to regain the pre-battle size",
                ],
                rows,
            )
            + "\nPosterior-median Spartan rates, fertility rescaled to the stated growth. A caste that only "
            "replaces itself never regains a loss: the dead men's missing sons are missing for ever. "
            "Recovery needs growth, and growth needs a surplus of sons the Spartan regime did not have.\n",
        )
    )

    # 3. scale experiment
    rng = np.random.default_rng(SEED)
    dem, war, flows = stationary_caste(median, 1.0)
    rows = []
    res: dict[str, list[float]] = {"absolute": [], "proportional": []}
    for size in SIZES:
        n_stable = stable_census(dem, war, flows, float(size))
        row = [size]
        for kind in ("absolute", "proportional"):
            happen = rng.random((YEARS, REPS)) < BATTLE_RATE
            sizes = rng.choice(LOSSES, size=(YEARS, REPS))
            if kind == "proportional":
                sizes = sizes * size / 8000.0
            events = tuple(
                Event(f"b{t}", t, 0, 20, 59, count=np.where(happen[t], sizes[t], 0.0))
                for t in range(YEARS)
            )
            d, sc = scenario_for(dem, war, flows, REPS, YEARS, events)
            n0 = stochastic.round_census(np.repeat(n_stable[None], REPS, 0), rng)
            traj = stochastic.project(d, sc, n0, rng)
            levy = traj[:, :, 0, 20:60].sum(axis=2)
            halved = np.any(levy < 0.5 * levy[:, :1], axis=1)
            final = traj[:, -1, 0, 20:].sum(axis=1) / traj[:, 0, 0, 20:].sum(axis=1)
            res[kind].append(float(np.mean(halved)))
            row += [common.sig(float(np.mean(halved)), 2), common.sig(float(np.median(final)), 2)]
        rows.append(row)
    mvc = next((s for s, p in zip(SIZES, res["absolute"], strict=True) if p <= 0.1), None)
    sections.append(
        (
            "The scale experiment: the same battles against castes of different sizes",
            common.table(
                [
                    "men 20+ at start",
                    "absolute: P(levy halves)",
                    "absolute: median final / start",
                    "proportional: P(levy halves)",
                    "proportional: median final / start",
                ],
                rows,
            )
            + f"\nStochastic twin, {REPS} runs per cell, {YEARS} years, posterior-median rates with "
            f"fertility set for zero growth, background war at Hellenistic intensity. A battle happens in "
            f"a year with probability {BATTLE_RATE:g}; its Spartiate dead are drawn from the six documented "
            "battles (absolute) or the same losses scaled to the caste as if it had 8,000 men "
            f"(proportional). Smallest caste with at most a 10 % chance of halving under absolute "
            f"battles: {mvc if mvc else 'none in the range'} men.\n",
        )
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(
        SIZES,
        res["absolute"],
        "o-",
        color=plotting.SPARTA,
        label="battles sized by the enemy (absolute)",
    )
    ax.plot(
        SIZES,
        res["proportional"],
        "s-",
        color=plotting.ORANGE,
        label="battles scaled to the caste (proportional)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("men aged 20+ at the start")
    ax.set_ylabel(f"P(levy halves within {YEARS} years)")
    ax.set_title("Small castes can't absorb shocks the enemy sizes")
    ax.legend(loc="center right")
    fig.savefig(common.FIGURES / "scale.png")
    plt.close(fig)

    common.write_result("shocks", "Phase 5: shocks and small numbers", sections, script="shocks")


if __name__ == "__main__":
    main()
