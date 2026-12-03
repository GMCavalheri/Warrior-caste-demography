"""Phase 4: fit the Sparta model to the ancient figures and ask what the data can tell apart.

    uv run python validation/calibrate.py          (about an hour)
    uv run python validation/calibrate.py --quick  (CI smoke run, a few minutes)

1. Four rival hypotheses: MAP, maximum likelihood, AIC/BIC and Monte Carlo evidence.
2. The full model's posterior (emcee, 32 walkers x 8,000 steps, seeded), its summaries and
   the posterior-predictive band: the headline figure ``docs/figures/sparta_decline.png``.
3. Profile likelihoods of the four cause parameters (identifiability).
4. Which single extra datum would shrink the uncertainty most (pre-posterior analysis).
5. Prior sensitivity: the same posterior with every prior sd doubled.
6. 400 thinned posterior draws saved for the later phases.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from warriorcaste import analysis, plotting
from warriorcaste import calibration as C
from warriorcaste import sparta as S

import common

SEED = 2026
N_DRAWS = 400
QUICK = "--quick" in sys.argv[1:]
"""CI smoke run: every step at a fraction of the length; writes calibration_quick.md only."""


def n(full: int, quick: int) -> int:
    return quick if QUICK else full


LABELS = {
    "n0": "Spartiates 20+ in 500 BC",
    "e0": "life expectancy at birth",
    "sons": "completed sons",
    "war": "war hazard (full war, per year)",
    "quake": "share of the young killed c. 464",
    "demotion": "demotion hazard (per year)",
}


def peace_r0(p: S.Params) -> np.ndarray:
    """Citizen R0 under the rates of 440 BC (Thirty Years' Peace), one per draw."""
    out = np.empty(p.batch)
    dem, scen, _ = S.build(p)
    i = -440 - scen.start
    for b in range(p.batch):
        F, T = analysis.split_matrix(dem, scen, b, i)
        out[b] = analysis.net_reproduction(
            analysis.class_block(F, 0, S.N_AGES), analysis.class_block(T, 0, S.N_AGES)
        )
    return out


def derived(p: S.Params, chunk: int = 250) -> dict[str, np.ndarray]:
    """Quantities computed from trajectories, for every draw."""
    keys = [
        "war_share",
        "adult_330",
        "levy_371",
        "adult_440",
        "adult_400",
        "inferior_400",
        "war_dead_pw",
        "young_share_400",
    ]
    out: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for s in range(0, p.batch, chunk):
        q = p.take(np.arange(s, min(s + chunk, p.batch)))
        tr = S.run(q)
        f = S.where_the_men_went(tr, -480, -330)
        out["war_share"].append(S.war_share(f))
        out["adult_330"].append(tr.at(-330, 0, *S.ADULT))
        out["levy_371"].append(tr.at(-371, 0, 20, 54))
        out["adult_440"].append(tr.at(-440, 0, *S.ADULT))
        out["adult_400"].append(tr.at(-400, 0, *S.ADULT))
        out["inferior_400"].append(tr.at(-400, 1, *S.ADULT))
        pw = S.where_the_men_went(tr, -431, -404)
        out["war_dead_pw"].append(pw["deaths_war"] + pw["deaths_battles"])
        out["young_share_400"].append(tr.at(-400, 0, 20, 29) / tr.at(-400, 0, 20, 59))
    return {k: np.concatenate(v) for k, v in out.items()}


def verdict(rows: list[list[object]]) -> str:
    """One sentence on which hypotheses the evidence ratios rule out (below 1/10)."""
    out = [str(r[0]) for r in rows if float(r[-1]) < 0.1]  # type: ignore[arg-type]
    kept = [str(r[0]) for r in rows if float(r[-1]) >= 0.1]  # type: ignore[arg-type]
    if not out:
        return "With six figures, three of them bounds, no hypothesis is ruled out.\n"
    return (
        f"Real evidence against: {', '.join(out)}. Still standing, and not separable from each "
        f"other with these figures: {', '.join(kept)}.\n"
    )


def main() -> None:
    plotting.use_style()
    rng = np.random.default_rng(SEED)
    obs = S.observations()
    sections = []

    # 1. hypotheses
    rows, maps = [], {}
    for name in C.HYPOTHESES:
        model = C.Model.of(name, obs)
        m = C.fit_map(model, rng, n_starts=n(4, 1))
        mle = C.fit_mle(model, rng, n_starts=n(4, 1))
        logz, se = C.log_evidence(model, n(20_000, 1_000), rng)
        k, n_obs = model.dim, len(obs)
        maps[name] = C.to_params(model.full_u(m.z))
        rows.append(
            [
                name,
                k,
                round(mle.value, 2),
                round(2 * k - 2 * mle.value, 1),
                round(k * np.log(n_obs) - 2 * mle.value, 1),
                round(logz, 2),
                round(se, 2),
            ]
        )
    best = max(r[5] for r in rows)
    for r in rows:
        r.append(round(float(np.exp(r[5] - best)), 2))
    sections.append(
        (
            "Rival hypotheses",
            common.table(
                [
                    "hypothesis",
                    "free parameters",
                    "max log-lik",
                    "AIC",
                    "BIC",
                    "log evidence",
                    "se",
                    "evidence relative to best",
                ],
                rows,
            )
            + "\n*attrition*: war only. *status*: loss of citizenship only (documented battles stay). "
            "*reproduction*: Doran (2011), the earthquake shock and too few sons, no war hazard, no "
            "demotion. *full*: all causes. Evidence is the average likelihood over the prior (20,000 "
            "draws); a ratio below about 1/10 would count as real evidence against a hypothesis. "
            + verdict(rows),
        )
    )
    rows = [
        [name, *(common.sig(float(getattr(p, k)[0]), 3) for k in S.NAMES)]
        for name, p in maps.items()
    ]
    sections.append(("MAP estimates by hypothesis", common.table(["hypothesis", *S.NAMES], rows)))

    # 2. full posterior
    full = C.Model.of("full", obs)
    start = C.fit_map(full, rng, n_starts=n(4, 1)).z
    post = C.sample(
        full, start, seed=SEED, n_walkers=32, n_steps=n(8000, 300), burn=n(2000, 100), thin=n(20, 5)
    )
    P = post.params
    prior = C.to_params(
        full.full_u(full.prior_draws(len(post.samples), np.random.default_rng(SEED + 1)))
    )
    rows = [
        [k, LABELS[k], common.interval(getattr(prior, k)), common.interval(getattr(P, k))]
        for k in S.NAMES
    ]
    sections.append(
        (
            "Full model: prior and posterior (median, 5th to 95th percentile)",
            common.table(["parameter", "meaning", "prior", "posterior"], rows)
            + f"\n{len(post.samples)} draws (32 walkers, 8,000 steps, 2,000 burn-in, thinned by 20); "
            f"mean acceptance {post.acceptance:.2f}; integrated autocorrelation times "
            f"{', '.join(f'{common.sig(float(t), 2):g}' for t in post.autocorr)} steps.\n",
        )
    )

    idx = np.linspace(0, len(post.samples) - 1, N_DRAWS).round().astype(int)
    draws = P.take(idx)
    if not QUICK:
        common.save_draws(draws.matrix(), S.NAMES)
    d = derived(draws)
    r0 = peace_r0(draws)
    rows = [
        ["Spartiates 20+ in 440 BC", common.interval(d["adult_440"])],
        ["Spartiates 20-54 before Leuctra (371 BC)", common.interval(d["levy_371"])],
        ["Spartiates 20+ in 330 BC", common.interval(d["adult_330"])],
        ["citizen R0 in peace (rates of 440 BC)", common.interval(r0)],
        ["P(R0 < 1 even in peace)", common.sig(float(np.mean(r0 < 1)), 2)],
        ["war's share of abnormal exits, 480-330 BC", common.interval(d["war_share"])],
    ]
    sections.append(
        ("Posterior of derived quantities", common.table(["quantity", "posterior"], rows))
    )

    # posterior predictive figure
    tr = S.run(draws, keep_accounts=False)
    years = tr.years
    adult = S.citizens(tr)
    q = np.percentile(adult, [5, 25, 50, 75, 95], axis=0)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.fill_between(years, q[0], q[4], color=plotting.SPARTA, alpha=0.18, lw=0, label="90 % band")
    ax.fill_between(years, q[1], q[3], color=plotting.SPARTA, alpha=0.35, lw=0, label="50 % band")
    ax.plot(years, q[2], color=plotting.SPARTA, label="posterior median, Spartiates 20+")
    for o in obs:
        i = tr.index(o.year)
        ratio = float(np.median(adult[:, i] / tr.at(o.year, 0, o.age_min, o.age_max)))
        y = o.value * ratio
        marker = {"point": "o", "upper": "v", "lower": "^"}[o.kind]
        if o.kind == "point":
            err = [[y - y * np.exp(-o.log_sd)], [y * np.exp(o.log_sd) - y]]
            ax.errorbar(
                o.year, y, yerr=err, fmt=marker, color=plotting.INK, ms=6, capsize=3, zorder=5
            )
        else:
            ax.plot(o.year, y, marker, color=plotting.INK, ms=8, zorder=5)
    ax.plot([], [], "o", color=plotting.INK, label="ancient figure: o about, v at most, ^ at least")
    for name, year in [
        ("Thermopylae", -480),
        ("earthquake", -464),
        ("Peloponnesian War", -431),
        ("Leuctra, Messenia lost", -371),
    ]:
        ax.axvline(year, color=plotting.INK_SECONDARY, lw=0.7, ls=":")
        ax.annotate(
            name,
            (year, 10500),
            rotation=90,
            va="top",
            ha="right",
            fontsize=7,
            color=plotting.INK_SECONDARY,
        )
    ax.set_ylim(0, 11000)
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc))
    ax.set_ylabel("Spartiate men aged 20+")
    ax.set_title("Sparta's decline: fitted model against the ancient figures")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(common.FIGURES / "sparta_decline.png")
    plt.close(fig)
    cover = []
    for o in obs:
        v = tr.at(o.year, 0, o.age_min, o.age_max)
        lo, hi = np.percentile(v, [5, 95])
        inside = (
            (lo <= o.value <= hi)
            if o.kind == "point"
            else (
                np.median(v) <= o.value * np.exp(2 * o.log_sd)
                if o.kind == "upper"
                else np.median(v) >= o.value * np.exp(-2 * o.log_sd)
            )
        )
        cover.append(
            [
                o.id,
                o.kind,
                o.value,
                round(float(np.median(v))),
                f"{round(float(lo))} to {round(float(hi))}",
                "yes" if inside else "no",
            ]
        )
    sections.append(
        (
            "Posterior predictive check, figure by figure",
            common.table(
                ["figure", "kind", "value", "model median", "model 90 % band", "consistent"], cover
            )
            + "\nA point figure is consistent if it lies inside the 90 % band; a bound if the median "
            "respects it within two of its log-sds.\n",
        )
    )

    # hypotheses figure
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for (name, p), color in zip(maps.items(), plotting.SERIES, strict=False):
        t = S.run(p, keep_accounts=False)
        ax.plot(t.years, S.citizens(t)[0], color=color, label=name)
    for o in obs:
        ax.plot(
            o.year,
            o.value,
            {"point": "o", "upper": "v", "lower": "^"}[o.kind],
            color=plotting.INK,
            ms=6,
            zorder=5,
        )
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc))
    ax.set_ylabel("Spartiate men aged 20+")
    ax.set_title("Four explanations, one set of figures (MAP of each hypothesis)")
    ax.legend(title="hypothesis")
    fig.savefig(common.FIGURES / "hypotheses.png")
    plt.close(fig)

    # 3. profiles
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
    rows = []
    for ax, (coord, name) in zip(
        axes, [(2, "sons"), (3, "war"), (4, "quake"), (5, "demotion")], strict=True
    ):
        z0 = post.samples[np.argmax(post.log_post)]
        span = {2: 0.6, 3: 2.5, 4: 3.0, 5: 3.0}[coord]
        grid = np.linspace(z0[coord] - span, z0[coord] + span, n(9, 3))
        prof = C.profile(full, z0, coord, grid, maxiter=800)
        nat = {2: np.exp, 3: np.exp, 4: lambda x: 1 / (1 + np.exp(-x)), 5: np.exp}[coord](grid)
        drop = prof - prof.max()
        ax.plot(nat, drop, "o-", color=plotting.SPARTA)
        ax.axhline(-1.92, color=plotting.INK_SECONDARY, ls="--", lw=1)
        ax.set_xscale("log" if coord != 2 else "linear")
        ax.set_xlabel(name)
        ok = nat[drop >= -1.92]
        rows.append(
            [
                name,
                common.sig(float(ok.min()), 2),
                common.sig(float(ok.max()), 2),
                common.sig(float(nat.min()), 2),
                common.sig(float(nat.max()), 2),
            ]
        )
    axes[0].set_ylabel("profile log-lik (drop from max)")
    fig.suptitle("Profile likelihoods: what six figures can and cannot pin down", y=1.03)
    fig.savefig(common.FIGURES / "profiles.png")
    plt.close(fig)
    sections.append(
        (
            "Profile likelihoods (95 % interval: drop of 1.92)",
            common.table(
                ["parameter", "interval low", "interval high", "grid low", "grid high"], rows
            )
            + "\nAn interval that reaches the edge of the grid means the data alone do not bound that "
            "parameter: the other parameters can compensate for it. That is the identifiability "
            "problem in one table.\n",
        )
    )

    # 4. which extra datum?
    sub = post.params.take(np.linspace(0, len(post.samples) - 1, n(2000, 200)).round().astype(int))
    dd = derived(sub)
    r0_sub = peace_r0(sub)
    candidates = [
        ("Spartiates 20+ in 440 BC", dd["adult_440"], 0.15),
        ("Spartiates 20+ in 400 BC", dd["adult_400"], 0.15),
        ("inferiors (hypomeiones) 20+ in 400 BC", dd["inferior_400"], 0.3),
        ("Spartiate war dead, 431-404 BC", dd["war_dead_pw"], 0.3),
        ("men 20-29 as a share of 20-59 in 400 BC", dd["young_share_400"], 0.1),
    ]
    erng = np.random.default_rng(SEED + 2)
    base_ws, base_r0 = float(np.std(dd["war_share"])), float(np.std(r0_sub))
    rows = []
    for label, g, sd in candidates:
        a = C.expected_posterior_sd(dd["war_share"], g, sd, erng)
        b = C.expected_posterior_sd(r0_sub, g, sd, erng)
        rows.append([label, sd, common.sig(a / base_ws, 2), common.sig(b / base_r0, 2)])
    sections.append(
        (
            "Which one extra figure would help most?",
            common.table(
                [
                    "candidate figure",
                    "its log-sd",
                    "war share: sd after / before",
                    "peace R0: sd after / before",
                ],
                rows,
            )
            + f"\nPre-posterior analysis on 2,000 posterior draws: simulate the figure from a random "
            f"draw, reweight, average the posterior sd over 400 replications. Current posterior sd: "
            f"war share {common.sig(base_ws, 2):g}, peace R0 {common.sig(base_r0, 2):g}. Smaller is better.\n",
        )
    )

    # 5. prior sensitivity
    wide = C.Model.of("full", obs, prior_scale=2.0)
    post_w = C.sample(
        wide,
        start,
        seed=SEED + 3,
        n_walkers=32,
        n_steps=n(5000, 300),
        burn=n(1500, 100),
        thin=n(20, 5),
    )
    Pw = post_w.params
    dw = derived(Pw.take(np.linspace(0, len(post_w.samples) - 1, N_DRAWS).round().astype(int)))
    rows = [[k, common.interval(getattr(P, k)), common.interval(getattr(Pw, k))] for k in S.NAMES]
    rows.append(["war share", common.interval(d["war_share"]), common.interval(dw["war_share"])])
    rows.append(
        [
            "Spartiates 20+ in 330 BC",
            common.interval(d["adult_330"]),
            common.interval(dw["adult_330"]),
        ]
    )
    sections.append(
        (
            "Prior sensitivity: every prior sd doubled",
            common.table(
                ["quantity", "posterior (base priors)", "posterior (priors twice as wide)"], rows
            )
            + "\nWhere the two columns differ, the answer comes from the prior, not from the figures.\n",
        )
    )

    common.write_result(
        "calibration_quick" if QUICK else "calibration",
        "Phase 4: fitting Sparta's decline" + (" (quick CI run)" if QUICK else ""),
        sections,
        script="calibrate",
    )


if __name__ == "__main__":
    main()
