"""Phase 7: Toriyama's Saiyan pyramid run through the warrior-caste engine.

    uv run python validation/saiyans.py      (needs validation/results/posterior_draws.csv)

Canon gives the pyramid and a few qualitative statements (``saiyan_canon.csv``); every rate
here is an assumption, stated in ``warriorcaste.saiyans``. The population is scanned.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from warriorcaste import analysis, plotting
from warriorcaste import saiyans as Y
from warriorcaste import sparta as S

import common

SEED = 737
POPULATIONS = [1_000, 3_000, 10_000, 30_000]
KNOWN = [
    ("manga: Vegeta, Nappa, Raditz, Kakarot", 4),
    ("+ Broly and Paragus (Super: Broly)", 6),
    ("+ Tarble (2008 special)", 7),
]


def sparta_r0(median: S.Params, sons: float, war: float) -> float:
    """Citizen R0 with Sparta's fitted mortality, given sons and a full-war hazard, no demotion."""
    p = S.Params.of(n0=8000.0, e0=float(median.e0[0]), sons=sons, war=war, quake=0.0, demotion=0.0)
    dem, scen, _ = S.build(p)
    F, T = analysis.split_matrix(dem, scen, 0, -431 - scen.start)
    A = S.N_AGES
    return analysis.net_reproduction(analysis.class_block(F, 0, A), analysis.class_block(T, 0, A))


def main() -> None:
    plotting.use_style()
    median = S.Params.from_matrix(np.median(common.load_draws(), axis=0, keepdims=True))
    base = Y.Saiyans()
    sections = []

    rows = []
    for war in [0.01, 0.02, 0.03, 0.05]:
        rows.append(
            [
                war,
                round(Y.replacement_sons(base.with_(war=war, pods=0.0)), 2),
                round(Y.replacement_sons(base.with_(war=war)), 2),
                round(3.0 / sparta_r0(median, 3.0, war), 2),
            ]
        )
    sections.append(
        (
            "How many sons does a Saiyan need? (completed sons for R0 = 1)",
            common.table(
                [
                    "war hazard per year",
                    "Saiyans, no pod losses",
                    "Saiyans, pods 5 %/yr at ages 1-5",
                    f"Spartiates (fitted e0 {float(median.e0[0]):.1f})",
                ],
                rows,
            )
            + "\nSaiyans: natural e0 60 and fertility to 80 ('long youth'), war from 16; Spartiates: war "
            "20-59, 5 % agoge failure, no demotion. Long youth cuts the sons needed by a third to a "
            "half at low war hazards, less as war rises; a people with 'little concept of family' that "
            "loses 3 % of its fighters a year and some of its infants on pod missions still needs about "
            "five sons per man to stand still.\n",
        )
    )

    rows = []
    for sons in [1.5, 2.0, 3.0, 5.0]:
        wy = Y.critical_war(base.with_(sons=sons))
        ws = analysis.threshold(lambda w, sons=sons: sparta_r0(median, sons, w), 1.0, 0.0, 0.5)
        rows.append(
            [
                sons,
                "none" if np.isnan(wy) else f"{100 * wy:.2f} %",
                "none" if np.isnan(ws) else f"{100 * ws:.2f} %",
            ]
        )
    sections.append(
        (
            "The war a caste can bear (hazard at which R0 = 1)",
            common.table(["completed sons", "Saiyans (pods 5 %)", "Spartiates"], rows)
            + "\n'none': the caste shrinks even in peace.\n",
        )
    )

    s1 = base.with_(sons=Y.replacement_sons(base))
    rows = []
    for N in POPULATIONS:
        q = Y.birth_share_for(N, s=s1)
        rho = Y.promotion_for(N, s=s1)
        low_adults = N * float(np.sum(_adult_share(s1.with_(q=0.0, rho=rho))))
        rows.append(
            [
                N,
                common.sig(q, 2),
                f"1 in {round(1 / q):,}",
                round(Y.sigma_threshold(q), 2),
                common.sig(rho, 2),
                common.sig(rho * low_adults, 2),
            ]
        )
    sections.append(
        (
            "Toriyama's pyramid: about 10 mid-class warriors in a population of N",
            common.table(
                [
                    "population N",
                    "mid-class share of births",
                    "that is",
                    "cut in sd of log power",
                    "promotion hazard alone",
                    "promotions a year",
                ],
                rows,
            )
            + "\nA stationary population (sons set for R0 = 1 at 3 % war). Either the mid class is born, "
            "a cut more than three standard deviations above the mean in a population of 10,000, or it is "
            "made by promotion, which can then happen only about once every three years in the whole "
            "people. Bardock, 'in the upper ranks' of the low class and never promoted, is the expected "
            "case, not bad luck.\n",
        )
    )

    rng = np.random.default_rng(SEED)
    rows = []
    for h in [0.01, 0.03, 0.05]:
        for heirs in [0.0, 0.05]:
            p = Y.royal_line_extinction(h, 50, rng, heir_rate=heirs, n=100_000)
            rows.append(
                [h, heirs, common.sig(p[10], 2), common.sig(p[25], 2), common.sig(p[50], 2)]
            )
    sections.append(
        (
            "Decapitation: a two-person royal line",
            common.table(
                [
                    "death hazard per royal",
                    "heirs born per year",
                    "P(no royal) by 10 years",
                    "by 25",
                    "by 50",
                ],
                rows,
            )
            + "\nMonte Carlo, 100,000 lines each (the no-heir case is checked against (1 - e^(-h t))^2 in the "
            "tests). At 3 % a year, a hazard of the order Sparta's fit gives its fighting men, the line "
            "has about a 28 % chance of ending within 25 years and 60 % within 50; at 5 % it is an even "
            "chance within 25 years. A steady supply of heirs lowers those odds by a quarter to a half; "
            "it does not remove them.\n",
        )
    )

    rows = []
    for label, k in KNOWN:
        rows.append(
            [
                label,
                k,
                *(f"{Y.implied_off_world(N, k):.2%}" for N in POPULATIONS),
                common.sig(Y.p_all_male(k), 2),
            ]
        )
    sections.append(
        (
            "Planet Vegeta: one blast",
            common.table(
                [
                    "known survivors",
                    "k",
                    *(f"off-world share if N = {N:,}" for N in POPULATIONS),
                    "P(all male if random)",
                ],
                rows,
            )
            + "\nEvery known survivor is male, so no pure-Saiyan population could be refounded: minimum "
            "viable population zero, whatever the rates. If survivors had been a random draw of the "
            "people, an all-male set of six would have had a 1.6 % chance; it was not random: they were "
            "soldiers on missions. Saiyan descent continued only through hybrids (Gohan, Trunks, Goten), "
            "a canon fact outside this model.\n",
        )
    )

    # figure: R0 surfaces
    wars = np.linspace(0.0, 0.08, 33)
    sons = np.linspace(0.5, 8.0, 31)
    Ry = np.array([[Y.r0(base.with_(war=w, sons=s)) for w in wars] for s in sons])
    Rs = np.array([[sparta_r0(median, s, w) for w in wars] for s in sons])
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    cs = ax.contourf(
        wars * 100,
        sons,
        Ry,
        levels=[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5],
        cmap=plotting.SEQUENTIAL,
        extend="max",
    )
    ax.contour(wars * 100, sons, Ry, levels=[1.0], colors=plotting.SAIYANS, linewidths=2)
    ax.contour(
        wars * 100, sons, Rs, levels=[1.0], colors=plotting.SPARTA, linewidths=2, linestyles="--"
    )
    ax.plot([], [], color=plotting.SAIYANS, label="Saiyans: R0 = 1")
    ax.plot([], [], color=plotting.SPARTA, ls="--", label="Spartiates: R0 = 1")
    fig.colorbar(cs, ax=ax, label="Saiyan R0 (sons per son)")
    ax.set_xlabel("war-death hazard of fighting men (% a year)")
    ax.set_ylabel("completed sons per man")
    ax.set_title("Above the line a caste grows; below it, it dies out")
    ax.legend(loc="upper left")
    fig.savefig(common.FIGURES / "saiyan_r0.png")
    plt.close(fig)

    # figure: a century of attrition against one blast
    draws = S.Params.from_matrix(common.load_draws())
    tr = S.run(draws, keep_accounts=False)
    adult = S.citizens(tr)
    i0 = tr.index(-480)
    rel = adult[:, i0:] / adult[:, i0 : i0 + 1]
    t = np.arange(rel.shape[1])
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.fill_between(
        t, *np.percentile(rel, [5, 95], axis=0), color=plotting.SPARTA, alpha=0.25, lw=0
    )
    ax.plot(
        t,
        np.median(rel, axis=0),
        color=plotting.SPARTA,
        label="Sparta from 480 BC (fitted, 90 % band)",
    )
    for N, ls in [(1_000, ":"), (10_000, "-")]:
        y = np.where(t < 6, 1.0, 6 / N)
        ax.plot(
            t,
            y,
            color=plotting.SAIYANS,
            ls=ls,
            drawstyle="steps-post",
            label=f"Saiyans from Age 731, N = {N:,}: six known survivors after 737",
        )
    ax.set_yscale("log")
    ax.set_xlabel("years from the start of the decline")
    ax.set_ylabel("share of the starting fighting men")
    ax.set_title("A century and a half of attrition, or one blast")
    ax.legend(fontsize=8, loc="center right")
    fig.savefig(common.FIGURES / "saiyans_vs_sparta.png")
    plt.close(fig)

    common.write_result("saiyans", "Phase 7: the Saiyans", sections, script="saiyans")


def _adult_share(s: Y.Saiyans) -> np.ndarray:
    """Share of the stable population that is low-class and 16 or older."""
    dem, scen = s.build()
    w = analysis.dominant(analysis.projection_matrix(dem, scen)).w.reshape(2, Y.N_AGES)
    return np.asarray(w[Y.LOW, Y.ADULT :], dtype=float)


if __name__ == "__main__":
    main()
