"""Generate and execute the demo notebooks, one per lesson, from the cell sources below.

    uv run python notebooks/build_notebooks.py           # write and execute all notebooks
    uv run python notebooks/build_notebooks.py --check   # execute in memory only (CI)

Keeping the sources here, instead of hand-editing .ipynb JSON, makes the notebooks reviewable
in diffs. Every notebook runs in seconds: the posterior comes from the committed draws in
``validation/results/posterior_draws.csv``, and the headline numbers live in
``validation/results/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent

SETUP = """\
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from warriorcaste import analysis, plotting
from warriorcaste import sparta as S

plotting.use_style()
rng = np.random.default_rng(1)"""

DRAWS = """\
draws = S.Params.from_matrix(np.loadtxt("../validation/results/posterior_draws.csv", delimiter=",", skiprows=1))
print(draws.batch, "posterior draws")"""

Cell = tuple[str, str]


def intro(n: int, title: str, lesson: str, text: str) -> Cell:
    return ("md", f"# {n:02d} · {title}\n\n{text} See [Lesson {n:02d}](../docs/lessons/{lesson}).")


NOTEBOOKS: dict[str, list[Cell]] = {
    "01_boxes_and_flows.ipynb": [
        intro(
            1,
            "Boxes and flows for a caste",
            "01-boxes-and-flows.md",
            "Build the two-class Spartan caste, take one step, and check it against the projection matrix.",
        ),
        ("code", SETUP),
        (
            "code",
            """\
p = S.Params.of(n0=9000, e0=25.3, sons=3.0, war=0.01, quake=0.15, demotion=0.005)
dem, scen, n0 = S.build(p)
print("classes x ages:", dem.shape[1:], " years:", scen.n_steps)
print("men 20+ at the start:", n0[0, 0, 20:].sum().round())""",
        ),
        ("md", "A step of the model and the block Leslie matrix built entry by entry must agree."),
        (
            "code",
            """\
from warriorcaste.model import step
M = analysis.projection_matrix(dem, scen, 0, 0)
n1 = step(dem, scen, n0.copy(), 0)
print("max difference:", np.abs(M @ n0[0].ravel() - n1[0].ravel()).max())""",
        ),
        (
            "code",
            """\
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(n0[0, 0], label="citizens at the census of 500 BC")
ax.set_xlabel("age"); ax.set_ylabel("men"); ax.legend()
plt.show()""",
        ),
    ],
    "02_how_many_sons.ipynb": [
        intro(
            2,
            "How many sons does a Spartiate need?",
            "02-how-many-sons.md",
            "R0 from the next-generation matrix, the replacement number of sons and the critical war hazard.",
        ),
        ("code", SETUP),
        (
            "code",
            """\
def citizen_r0(sons, war, e0=25.3):
    p = S.Params.of(n0=9000, e0=e0, sons=sons, war=war, quake=0.0, demotion=0.0)
    dem, scen, _ = S.build(p)
    F, T = analysis.split_matrix(dem, scen, 0, -431 - scen.start)  # a full-war year
    A = S.N_AGES
    return analysis.net_reproduction(analysis.class_block(F, 0, A), analysis.class_block(T, 0, A))

for war in [0.0, 0.01, 0.02, 0.04]:
    print(f"war {war:.2f}/yr: replacement needs {3.0 / citizen_r0(3.0, war):.2f} completed sons")""",
        ),
        (
            "code",
            """\
w_star = analysis.threshold(lambda w: citizen_r0(5.0, w), 1.0, 0.0, 0.5)
print(f"with 5 sons per man, the caste can bear a war hazard of {100 * w_star:.2f} % a year")""",
        ),
    ],
    "03_where_the_men_went.ipynb": [
        intro(
            3,
            "Where the men went",
            "03-where-the-men-went.md",
            "Run Sparta forward with hand-set parameters and account for every man who left the citizen body.",
        ),
        ("code", SETUP),
        (
            "code",
            """\
p = S.Params.of(n0=9000, e0=25.3, sons=3.0, war=0.01, quake=0.15, demotion=0.005)
traj = S.run(p)
flows = S.where_the_men_went(traj, -480, -330)
for k, v in flows.items():
    print(f"{k:>18}: {v[0]:8.0f}")
print("war's share of the abnormal exits:", S.war_share(flows)[0].round(2))""",
        ),
        (
            "code",
            """\
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(traj.years, S.citizens(traj)[0], label="Spartiates 20+")
ax.plot(traj.years, traj.count(S.INFERIOR, *S.ADULT)[0], label="inferiors 20+")
for o in S.observations():
    ax.plot(o.year, o.value, {"point": "o", "upper": "v", "lower": "^"}[o.kind], color="k")
ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc)); ax.legend()
plt.show()""",
        ),
    ],
    "04_fitting_with_bounds.ipynb": [
        intro(
            4,
            "Fitting a decline to six figures, three of them bounds",
            "04-fitting-with-bounds.md",
            "The observation model, one MAP fit, and the posterior band from the committed draws.",
        ),
        ("code", SETUP),
        (
            "code",
            """\
for o in S.observations():
    print(f"{-o.year} BC  {o.kind:>5}  {o.value:6.0f}  ages {o.age_min}-{o.age_max}  sd {o.log_sd}  [{o.tier}]")""",
        ),
        (
            "code",
            """\
from warriorcaste import calibration as C
model = C.Model.of("full")
opt = C.fit_map(model, rng, n_starts=1)
print({k: float(v[0]).__round__(4) for k, v in zip(S.NAMES, C.to_params(model.full_u(opt.z)).matrix().T)})""",
        ),
        ("code", DRAWS),
        (
            "code",
            """\
traj = S.run(draws, keep_accounts=False)
q = np.percentile(S.citizens(traj), [5, 50, 95], axis=0)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.fill_between(traj.years, q[0], q[2], alpha=0.3, lw=0, label="90 % band")
ax.plot(traj.years, q[1], label="posterior median")
ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc)); ax.legend()
plt.show()""",
        ),
    ],
    "05_what_the_figures_cannot_say.ipynb": [
        intro(
            5,
            "What six figures cannot say",
            "05-what-the-figures-cannot-say.md",
            "Four rival explanations fit the same figures; the posterior shows which parameters trade off.",
        ),
        ("code", SETUP),
        (
            "code",
            """\
from warriorcaste import calibration as C
for name in C.HYPOTHESES:
    m = C.Model.of(name)
    opt = C.fit_mle(m, rng, n_starts=1)
    print(f"{name:>12}: {m.dim} free parameters, max log-likelihood {opt.value:6.2f}")""",
        ),
        ("code", DRAWS),
        (
            "code",
            """\
fig, ax = plt.subplots(figsize=(5, 4))
ax.scatter(draws.war * 100, draws.sons, s=8, alpha=0.5)
ax.set_xscale("log"); ax.set_xlabel("war hazard (% a year, full war)"); ax.set_ylabel("completed sons")
ax.set_title("More war needs more sons: a ridge, not a point")
plt.show()
print("correlation of log war and log sons:", np.corrcoef(np.log(draws.war), np.log(draws.sons))[0, 1].round(2))""",
        ),
    ],
    "06_small_elites_and_shocks.ipynb": [
        intro(
            6,
            "Why small elites can't absorb shocks",
            "06-small-elites-and-shocks.md",
            "Leuctra's share of the levy under the posterior, and the same battle against castes of different sizes.",
        ),
        ("code", SETUP),
        ("code", DRAWS),
        (
            "code",
            """\
traj = S.run(draws, keep_accounts=False)
levy = traj.at(-371, S.CITIZEN, 20, 54)
share = 400 / levy
print("share of the levy killed at Leuctra: median", np.median(share).round(2),
      " 90 %:", np.percentile(share, [5, 95]).round(2))""",
        ),
        (
            "code",
            """\
for men in [1000, 8000, 30000]:
    print(f"a caste of {men:>6} fighting men loses {400 / men:6.1%} to Leuctra's 400 dead")""",
        ),
    ],
    "07_what_it_would_have_taken.ipynb": [
        intro(
            7,
            "What it would have taken",
            "07-what-it-would-have-taken.md",
            "The survival test and the lever that saves Sparta, on a subset of posterior draws.",
        ),
        ("code", SETUP),
        ("code", DRAWS),
        (
            "code",
            """\
from warriorcaste import counterfactuals as CF
sub = draws.take(np.arange(0, draws.batch, 8))
print("history survives in", CF.success(sub, S.HISTORY), "of draws")
x = CF.required(sub, CF.LEVERS["enfranchise"], iterations=10)
print(f"admitting {x:.0f} outsiders a year from 478 BC saves Sparta in 90 % of draws")""",
        ),
        (
            "code",
            """\
years, hist = CF.levy(sub, S.HISTORY)
_, saved = CF.levy(sub, S.Levers(enfranchise=x))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(years, np.median(hist, 0), label="history")
ax.plot(years, np.median(saved, 0), label=f"{x:.0f} new citizens a year")
ax.axhline(CF.THRESHOLD, color="k", ls="--", lw=1)
ax.xaxis.set_major_formatter(FuncFormatter(plotting.bc)); ax.legend()
plt.show()""",
        ),
    ],
    "08_the_saiyans.ipynb": [
        intro(
            8,
            "The Saiyans",
            "08-the-saiyans.md",
            "Toriyama's pyramid in the same engine: replacement, the mid class, the royal line, one blast.",
        ),
        ("code", SETUP),
        (
            "code",
            """\
from warriorcaste import saiyans as Y
base = Y.Saiyans()
print("sons a Saiyan needs to replace himself at 3 % war a year:", round(Y.replacement_sons(base), 2))
s1 = base.with_(sons=Y.replacement_sons(base))
for N in [1000, 10000]:
    q = Y.birth_share_for(N, s=s1)
    print(f"N = {N:>6}: 10 mid-class warriors means 1 birth in {1 / q:,.0f} ({Y.sigma_threshold(q):.2f} sd)")""",
        ),
        (
            "code",
            """\
p = Y.royal_line_extinction(0.03, 50, rng, n=20000)
print("P(no royal left) after 10, 25, 50 years at 3 % a year:", p[[10, 25, 50]].round(2))
print("P(six random survivors all male):", Y.p_all_male(6))""",
        ),
    ],
}


def build(name: str, cells: list[Cell]) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nb.cells = [
        nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
        for kind, src in cells
    ]
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"{Path(name).stem}-{i}"
    NotebookClient(
        nb,
        timeout=900,
        kernel_name="python3",
        record_timing=False,  # no timestamps: rebuilds are byte-identical
        resources={"metadata": {"path": str(HERE)}},
    ).execute()
    return nb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="execute without writing")
    ap.add_argument("names", nargs="*", help="notebooks to build (default: all)")
    args = ap.parse_args()
    for name in args.names or list(NOTEBOOKS):
        print(f"== {name}", flush=True)
        nb = build(name, NOTEBOOKS[name])
        if not args.check:
            nbformat.write(nb, HERE / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
