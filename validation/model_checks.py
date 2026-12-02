"""Phase 2: the core model. Life table, replacement fertility, R0, critical war hazard, elasticities.

    uv run python validation/model_checks.py

Uses the prior means of the Sparta parameters as a reference caste; nothing here is fitted.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from warriorcaste import analysis, fertility, mortality, plotting
from warriorcaste import sparta as S

import common

YEAR_WAR, YEAR_PEACE = -431, -440  # full war (intensity 1.0) and the Thirty Years' Peace (0.1)
REF = dict(n0=9000.0, e0=25.3, sons=3.0, war=0.01, quake=0.15, demotion=0.005)


def r0(e0: float, sons: float, war: float, demotion: float = 0.0, year: int = YEAR_WAR) -> float:
    p = S.Params.of(**{**REF, "e0": e0, "sons": sons, "war": war, "demotion": demotion})
    dem, scen, _ = S.build(p)
    F, T = analysis.split_matrix(dem, scen, 0, year - scen.start)
    A = S.N_AGES
    return analysis.net_reproduction(analysis.class_block(F, 0, A), analysis.class_block(T, 0, A))


def main() -> None:
    plotting.use_style()
    sections = []

    # Life table of the reference mortality level
    rows = []
    for e0 in [20.0, mortality.E0_STANDARD_CD_WEST_M4, 30.0, 35.0]:
        s = mortality.siler_for_e0(e0)
        rows.append(
            [
                e0,
                *(round(float(s.survivorship(x)), 3) for x in (1, 5, 20, 30, 60)),
                round(mortality.remaining_life_expectancy(s, 20), 1),
            ]
        )
    sections.append(
        (
            "Life tables at four levels of the Siler shape",
            common.table(["e0", "l(1)", "l(5)", "l(20)", "l(30)", "l(60)", "e(20)"], rows)
            + "\nAt Scheidel's level (e0 = 25.3) about half of all sons die before 20 and an adult of 20 "
            "can expect about 30 more years, before any war.\n",
        )
    )

    # Fertility schedule
    m = fertility.schedule(3.0, S.N_AGES)
    sections.append(
        (
            "Fertility schedule",
            common.table(
                [
                    "completed sons",
                    "marriage age",
                    "sons per man-year, 30-40",
                    "lifetime sons if he lives to 60",
                ],
                [
                    [3.0, 30, round(float(m[30]), 4), round(float(fertility.lifetime_sons(m)), 3)],
                    [
                        3.0,
                        20,
                        round(float(fertility.schedule(3.0, S.N_AGES, 20)[30]), 4),
                        round(
                            float(fertility.lifetime_sons(fertility.schedule(3.0, S.N_AGES, 20))), 3
                        ),
                    ],
                ],
            ),
        )
    )

    # Replacement fertility: completed sons that give R0 = 1 (R0 is proportional to sons)
    e0s = [20.0, 25.3, 30.0, 35.0]
    wars = [0.0, 0.01, 0.02, 0.04, 0.08]
    rows = []
    for e0 in e0s:
        rows.append([e0, *(round(3.0 / r0(e0, 3.0, w), 2) for w in wars)])
    sections.append(
        (
            "How many sons does a Spartiate need? (completed sons for R0 = 1)",
            common.table(["e0", *(f"war {w:g}/yr" for w in wars)], rows)
            + "\nRows: background life expectancy. Columns: the war-death hazard of a full-war year, ages "
            "20-59. 5 % fail the agoge; no demotion. A man who marries at 30 and lives to 60 must father "
            "this many sons for the caste to replace itself.\n",
        )
    )

    # Critical war hazard
    rows = []
    for sons in [2.5, 3.0, 3.5, 4.0, 5.0]:
        w = analysis.threshold(lambda x, sons=sons: r0(25.3, sons, x), 1.0, 0.0, 0.5)
        rows.append([sons, "none (R0 < 1 in peace)" if np.isnan(w) else round(w, 4)])
    sections.append(
        (
            "Critical war hazard (R0 = 1) at e0 = 25.3",
            common.table(["completed sons", "war hazard w* per year"], rows),
        )
    )

    # Elasticities of lambda at the reference caste, by part of the life cycle
    p = S.Params.of(**REF)
    dem, scen, _ = S.build(p)
    rows = []
    for name, year in [("peace (440 BC)", YEAR_PEACE), ("full war (431 BC)", YEAR_WAR)]:
        M = analysis.class_block(
            analysis.projection_matrix(dem, scen, 0, year - scen.start), S.CITIZEN, S.N_AGES
        )
        E = analysis.elasticities(M)
        fert = E[0, :].sum()
        surv = E[1:, :]  # entry (a+1, a): survival from age a
        rows.append(
            [
                name,
                round(analysis.dominant(M).lam, 4),
                round(fert, 3),
                round(surv[:, :20].sum(), 3),
                round(surv[:, 20:30].sum(), 3),
                round(surv[:, 30:60].sum(), 3),
                round(surv[:, 60:].sum(), 3),
            ]
        )
    sections.append(
        (
            "Where lambda is sensitive: elasticities of the citizen life cycle",
            common.table(
                [
                    "regime",
                    "lambda",
                    "fertility",
                    "survival 0-19",
                    "survival 20-29",
                    "survival 30-59",
                    "survival 60+",
                ],
                rows,
            )
            + "\nElasticities of the citizen block (they sum to one). Fertility as a whole weighs "
            "1 / (generation time); each single year of survival before fathering weighs the same, "
            "so the twenty years of boyhood carry twenty times the weight of fertility. Old age "
            "carries none.\n",
        )
    )

    # Lever derivatives of lambda
    rows = []
    for name, year in [("peace (440 BC)", YEAR_PEACE), ("full war (431 BC)", YEAR_WAR)]:

        def lam(year: int = year, **kw: float) -> float:
            q = S.Params.of(**{**REF, **kw})
            d, sc, _ = S.build(q)
            M = analysis.projection_matrix(d, sc, 0, year - sc.start)
            return analysis.dominant(analysis.class_block(M, S.CITIZEN, S.N_AGES)).lam

        rows.append(
            [name]
            + [
                round(analysis.log_derivative(lambda x, k=k: lam(**{k: x}), REF[k]), 4)
                for k in ("sons", "war", "demotion")
            ]
        )
    sections.append(
        (
            "d ln lambda / d ln parameter",
            common.table(["regime", "sons", "war hazard", "demotion hazard"], rows)
            + "\nlambda is R0 spread over a generation: d ln lambda / d ln sons is 1 / (generation time), "
            "so the first column implies a generation of about 40 years. The war column is small in "
            "peace because the calendar's war intensity is low then.\n",
        )
    )

    # Figure: replacement sons over e0 and war hazard
    e_grid = np.linspace(20, 40, 41)
    w_grid = np.linspace(0, 0.08, 33)
    Z = np.array([[3.0 / r0(e, 3.0, w) for e in e_grid] for w in w_grid])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    cs = ax.contourf(
        e_grid,
        w_grid * 100,
        Z,
        levels=[2, 3, 4, 5, 6, 8, 10, 15],
        cmap=plotting.SEQUENTIAL,
        extend="both",
    )
    ax.contour(e_grid, w_grid * 100, Z, levels=[3, 4, 5], colors=plotting.INK, linewidths=0.8)
    fig.colorbar(cs, ax=ax, label="completed sons needed for R0 = 1")
    ax.set_xlabel("background life expectancy at birth, e0 (years)")
    ax.set_ylabel("war-death hazard in a full-war year (% a year)")
    ax.set_title("How many sons does a Spartiate need?")
    ax.axvline(25.3, color=plotting.INK_SECONDARY, lw=1, ls="--")
    ax.annotate(
        "Model West M4",
        (25.3, 7.4),
        xytext=(5, 0),
        textcoords="offset points",
        color=plotting.INK_SECONDARY,
        fontsize=8,
    )
    fig.savefig(common.FIGURES / "replacement_sons.png")
    plt.close(fig)

    common.write_result("model", "Phase 2: the core model", sections, script="model_checks")


if __name__ == "__main__":
    main()
