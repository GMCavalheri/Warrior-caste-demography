"""Phase 3: Sparta run forward with hand-set parameters (the prior means), 500-244 BC.

    uv run python validation/forward.py

Nothing is fitted yet: this is the model's first guess, compared with the ancient figures,
plus the flow accounting of where the men went and the helot ratio it implies.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from warriorcaste import plotting
from warriorcaste import sparta as S

import common

HAND = dict(n0=9000.0, e0=25.3, sons=3.0, war=0.01, quake=0.15, demotion=0.005)
HELOTS_20_50 = (19_630.0, 62_006.0)  # Scheidel 2003, Table 9.4 extremes
MESSENIA_SHARE = 0.5  # assumption: share of the helots lost with Messenia in 369


def main() -> None:
    plotting.use_style()
    p = S.Params.of(**HAND)
    traj = S.run(p)
    sections = []

    rows = []
    for o in S.observations():
        model = float(traj.at(o.year, S.CITIZEN, o.age_min, o.age_max)[0])
        rows.append(
            [
                o.id,
                -o.year,
                f"{o.age_min}-{o.age_max}",
                o.kind,
                o.value,
                round(model),
                round(float(o.log_likelihood(model)), 2),
            ]
        )
    sections.append(
        (
            "Hand-set run against the ancient figures",
            f"Parameters: {', '.join(f'{k} = {v:g}' for k, v in HAND.items())} (the prior means).\n\n"
            + common.table(
                ["figure", "year BC", "ages", "kind", "value", "model", "log-lik"], rows
            ),
        )
    )

    f = S.where_the_men_went(traj, -480, -330)
    start = float(traj.at(-480, S.CITIZEN, 0, S.N_AGES - 1)[0])
    end = float(traj.at(-330, S.CITIZEN, 0, S.N_AGES - 1)[0])
    rows = [[k.replace("_", " "), round(float(v[0]))] for k, v in f.items()]
    adult0 = float(traj.at(-480, S.CITIZEN, *S.ADULT)[0])
    adult1 = float(traj.at(-330, S.CITIZEN, *S.ADULT)[0])
    rate = (adult1 / adult0) ** (1 / 150) - 1
    sections.append(
        (
            "Where the men went, 480-330 BC (all citizen males, every age)",
            common.table(["flow", "men"], rows)
            + f"\nCitizens of all ages: {round(start)} in 480 BC, {round(end)} in 330 BC. "
            f"Men aged 20+: {round(adult0)} to {round(adult1)}, a net change of {100 * rate:.2f} % a year. "
            f"War's share of the abnormal exits (war, battles, earthquake, loss of status): "
            f"{float(S.war_share(f)[0]):.2f}.\n",
        )
    )

    # helot ratio
    years = traj.years
    men_20_50 = S.citizens(traj, (20, 50))[0]
    helots = np.where(years >= S.MESSENIA_YEAR, 1 - MESSENIA_SHARE, 1.0)
    lo = HELOTS_20_50[0] * helots / men_20_50
    hi = HELOTS_20_50[1] * helots / men_20_50
    rows = [
        [
            -y,
            round(float(men_20_50[traj.index(y)])),
            round(float(lo[traj.index(y)]), 1),
            round(float(hi[traj.index(y)]), 1),
        ]
        for y in (-479, -431, -371, -368, -330, -244)
    ]
    sections.append(
        (
            "Adult male helots per Spartiate (ages 20-50)",
            common.table(["year BC", "Spartiates 20-50", "helots per Spartiate, low", "high"], rows)
            + "\nHelot men 20-50: Scheidel's Table 9.4 extremes, held constant, halved after the loss of "
            "Messenia (an assumption). Herodotus' seven per Spartiate at Plataea sits inside the band.\n",
        )
    )

    # figures
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(years, S.citizens(traj)[0], color=plotting.SPARTA, label="Spartiates, 20+")
    ax.plot(
        years,
        traj.count(S.INFERIOR, *S.ADULT)[0],
        color=plotting.ORANGE,
        label="inferiors (hypomeiones), 20+",
    )
    for o in S.observations():
        marker = {"point": "o", "upper": "v", "lower": "^"}[o.kind]
        ax.plot(o.year, o.value, marker, color=plotting.INK, ms=7, zorder=5)
    ax.plot(
        [],
        [],
        "o",
        color=plotting.INK,
        label="ancient figure as stated, some for ages 20-59 (o about, v at most, ^ at least)",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc))
    ax.set_ylabel("men")
    ax.set_title("Hand-set run (prior means), before any fitting")
    ax.legend(loc="upper right")
    fig.savefig(common.FIGURES / "forward_run.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.fill_between(
        years, lo, hi, color=plotting.SPARTA, alpha=0.25, lw=0, label="Scheidel's range"
    )
    ax.axhline(7, color=plotting.INK_SECONDARY, ls="--", lw=1)
    ax.annotate(
        "Herodotus: 7 at Plataea",
        (-470, 7),
        xytext=(0, 4),
        textcoords="offset points",
        color=plotting.INK_SECONDARY,
        fontsize=8,
    )
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc))
    ax.set_ylabel("adult male helots per Spartiate")
    ax.set_title("The garrison problem: helots per Spartiate (hand-set run)")
    ax.legend(loc="upper left")
    fig.savefig(common.FIGURES / "helot_ratio.png")
    plt.close(fig)

    common.write_result(
        "forward", "Phase 3: Sparta run forward, before fitting", sections, script="forward"
    )


if __name__ == "__main__":
    main()
