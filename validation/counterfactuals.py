"""Phase 6: what would it have taken for Sparta to survive?

    uv run python validation/counterfactuals.py   (needs validation/results/posterior_draws.csv)

Survival (fixed before looking): at least 5,000 Spartiates aged 20-59, the Plataea army,
in every year from 400 to 250 BC, in at least 90 % of posterior draws. Repeated at 3,000
and 7,000 men to show how the answers move with that choice.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from warriorcaste import counterfactuals as CF
from warriorcaste import plotting
from warriorcaste import sparta as S

import common

N_GRID_DRAWS = 200


def fmt_lever(name: str, x: float) -> str:
    if np.isnan(x):
        return "not enough on its own"
    return {
        "enfranchise": f"{x:.0f} men a year",
        "war": f"{100 * x:.0f} % of historical war deaths",
        "fertility": f"x {x:.2f} sons",
        "marriage": f"marry at {x:.1f}",
        "demotion": f"{100 * x:.0f} % of historical demotion",
    }[name]


def main() -> None:
    plotting.use_style()
    all_draws = S.Params.from_matrix(common.load_draws())
    draws = all_draws.take(
        np.arange(0, all_draws.batch, all_draws.batch // N_GRID_DRAWS)[:N_GRID_DRAWS]
    )
    sections = []

    hist = CF.success(draws, S.HISTORY)
    rows = []
    needed: dict[str, float] = {}
    for name, lever in CF.LEVERS.items():
        row = [name, lever.label]
        for thr in (3000.0, CF.THRESHOLD, 7000.0):
            x = CF.required(draws, lever, threshold=thr, iterations=14)
            if thr == CF.THRESHOLD:
                needed[name] = x
            row.append(fmt_lever(name, x))
        rows.append(row)
    sections.append(
        (
            "One lever at a time: the smallest move that saves Sparta",
            f"History: Sparta survives in {hist:.0%} of {draws.batch} posterior draws.\n\n"
            + common.table(
                ["lever", "unit", "survive at 3,000 men", "at 5,000 (main)", "at 7,000"], rows
            )
            + "\nCustoms levers (sons, marriage age) act over the whole run; policy levers from 478 BC. "
            "'Not enough on its own' means even the end of the lever's range (no war at all, no demotion "
            "at all) leaves fewer than 90 % of draws surviving.\n",
        )
    )

    # historical anchors
    med = float(np.median(draws.sons))
    anchors = [
        [
            "Cleomenes III's 4,000, enrolled at once in 370 BC",
            f"{CF.success(draws, S.Levers(one_off=((-370, 4000.0),))):.0%}",
        ],
        [
            "the same 4,000 in 400 BC",
            f"{CF.success(draws, S.Levers(one_off=((-400, 4000.0),))):.0%}",
        ],
        [
            "4,000 in 400 BC and 4,000 in 330 BC",
            f"{CF.success(draws, S.Levers(one_off=((-400, 4000.0), (-330, 4000.0)))):.0%}",
        ],
        [
            "no war deaths at all after 478 BC (no war hazard, no battles)",
            f"{CF.success(draws, S.Levers(war=0.0, battles=0.0)):.0%}",
        ],
    ]
    sections.append(
        (
            "Historical anchors",
            common.table(["counterfactual", "share of draws that survive"], anchors)
            + f"\nAristotle's three-son law (Politics 1270b) rewarded fathers of three sons. The fitted "
            f"completed sons (posterior median {med:.2f}) already exceed three for a man who lives to 60; "
            f"the multiplier above (x {needed['fertility']:.2f}) would mean about {med * needed['fertility']:.1f}. "
            "The binding constraint was not the willingness of survivors to father sons but how few "
            "sons survived to father anyone.\n",
        )
    )

    # elasticity ranking at the posterior median, citizen block, 431 BC rates
    median = S.Params.from_matrix(np.median(common.load_draws(), axis=0, keepdims=True))
    base = CF.regime_lambda(median, S.HISTORY, -431)
    rows = []
    for name, lev in [
        ("sons (x 1.1)", S.Levers(fertility=1.1)),
        ("war deaths (x 0.9)", S.Levers(war=0.9)),
        ("demotion (x 0.9)", S.Levers(demotion=0.9)),
        ("marriage age (30 to 29)", S.Levers(marriage_age=29.0)),
    ]:
        lam = CF.regime_lambda(median, lev, -431)
        rows.append([name, round(base, 4), round(lam, 4), round(100 * (lam - base), 3)])
    sections.append(
        (
            "Which lever moves the growth rate most? (posterior median, rates of 431 BC)",
            common.table(["10 % move", "lambda before", "lambda after", "change, % a year"], rows),
        )
    )

    # two-lever frontiers
    xs = np.linspace(0, 300, 13)
    ys = np.linspace(0, 1, 11)
    g1 = CF.grid(draws, lambda x, y: S.Levers(enfranchise=x, war=y, battles=y), xs, ys)
    fx = np.linspace(1.0, 2.0, 11)
    fy = np.linspace(0, 1, 11)
    g2 = CF.grid(draws, lambda x, y: S.Levers(fertility=x, demotion=y), fx, fy)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (gx, gy, G, xl, yl) in zip(
        axes,
        [
            (xs, ys * 100, g1, "outsiders admitted per year", "war deaths, % of history"),
            (fx, fy * 100, g2, "sons per man, multiple of fitted", "demotion, % of history"),
        ],
        strict=True,
    ):
        cs = ax.contourf(gx, gy, G, levels=np.linspace(0, 1, 11), cmap=plotting.SEQUENTIAL)
        ax.contour(gx, gy, G, levels=[0.9], colors=plotting.ORANGE, linewidths=2)
        ax.plot(gx[0], gy[-1], "o", color=plotting.INK, ms=7, clip_on=False, zorder=5)
        ax.annotate(
            "history", (gx[0], gy[-1]), xytext=(6, -12), textcoords="offset points", fontsize=8
        )
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    fig.colorbar(cs, ax=axes, label="share of posterior draws in which Sparta survives")
    axes[0].set_title("Open the door, or fight less")
    axes[1].set_title("More sons, or stop demoting")
    fig.suptitle("Survival frontiers (orange: 90 % of draws survive)", y=1.02)
    fig.savefig(common.FIGURES / "frontiers.png")
    plt.close(fig)
    sections.append(
        (
            "Two levers at once",
            "Grids of success over (enfranchisement, war) and (fertility, demotion): "
            "`docs/figures/frontiers.png`. Selected cells:\n\n"
            + common.table(
                ["outsiders per year", "war deaths 100 %", "50 %", "0 %"],
                [
                    [int(x), *(f"{g1[np.argmin(abs(ys - y)), j]:.0%}" for y in (1.0, 0.5, 0.0))]
                    for j, x in enumerate(xs)
                    if j % 2 == 0
                ],
            )
            + "\n"
            + common.table(
                ["sons multiple", "demotion 100 %", "50 %", "0 %"],
                [
                    [
                        round(float(x), 1),
                        *(f"{g2[np.argmin(abs(fy - y)), j]:.0%}" for y in (1.0, 0.5, 0.0)),
                    ]
                    for j, x in enumerate(fx)
                    if j % 2 == 0
                ],
            ),
        )
    )

    # paths under each single lever
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    _, men = CF.levy(draws, S.HISTORY)
    years = np.arange(S.START, CF.END + 1)
    ax.plot(years, np.median(men, axis=0), color=plotting.INK_SECONDARY, label="history")
    for (name, x), color in zip(needed.items(), plotting.SERIES, strict=False):
        if np.isnan(x):
            continue
        _, m = CF.levy(draws, CF.LEVERS[name].make(x))
        ax.plot(years, np.median(m, axis=0), color=color, label=f"{name}: {fmt_lever(name, x)}")
    ax.axhline(CF.THRESHOLD, color=plotting.INK, ls="--", lw=1)
    ax.axvspan(CF.WINDOW[0], CF.WINDOW[1], color=plotting.GRID, alpha=0.3, lw=0)
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc))
    ax.set_ylabel("Spartiates aged 20-59 (posterior median)")
    ax.set_title("What it would have taken: each lever on its own")
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(common.FIGURES / "levers.png")
    plt.close(fig)

    common.write_result(
        "counterfactuals", "Phase 6: what it would have taken", sections, script="counterfactuals"
    )


if __name__ == "__main__":
    main()
