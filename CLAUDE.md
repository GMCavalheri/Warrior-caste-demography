# CLAUDE.md

Warrior-caste demography: an age- and class-structured model of a hereditary warrior caste
(births, background and war deaths, events, promotion and demotion between classes), fitted
to Sparta's decline from about 8,000 citizens to under 1,000, with counterfactuals for what
would have saved it, and Toriyama's Saiyan pyramid run through the same engine.
Plan: `D2-warrior-caste-demography-PLAN.md` (tick the phase checkboxes as phases land).
Origin: Project D2 and Lesson 2 of the "Dragon Ball Saiyans and Freeza Empire" ideas report;
roadmap stages S3 (compartmental models) and S4 (fitting, identifiability, uncertainty).

## Commands
- `uv sync` — install (Python ≥ 3.11; CI runs 3.11, 3.12 and 3.13)
- `uv run pytest --cov` — tests with the 90 % coverage gate (`-m "not slow"` skips the
  Monte Carlo and MCMC tests)
- `uv run ruff check .` and `uv run ruff format --check .` — lint/format
- `uv run mypy` — strict type check of `src/`
- `uv run python validation/<script>.py` — regenerate one phase's tables
  (`validation/results/`) and figures (`docs/figures/`); `validation/run_all.py` runs them all
  (about half an hour; `--skip-calibration` reuses the committed posterior draws)
- `uv run python notebooks/build_notebooks.py` — regenerate and execute the notebooks

## Layout
- `src/warriorcaste/` — single package:
  `mortality` (Siler life table, e0 level), `fertility` (sons per man-year),
  `model` (batched age × class projection, events, flows, inflows, accounts),
  `stochastic` (binomial twin), `analysis` (projection matrix, λ, R0 by next-generation
  matrix, Euler–Lotka, elasticities), `observations` (point/upper/lower likelihood),
  `sparta` (classes, calendar, events, levers), `calibration` (priors, hypotheses, MAP,
  profiles, emcee, evidence, pre-posterior), `counterfactuals` (survival test, levers,
  frontiers), `saiyans` (pyramid, royal line, Planet Vegeta), `plotting`.
- `src/warriorcaste/data/` — CSV tables; every row carries a source and a tier.
- `tests/` — pytest + Hypothesis. `validation/` — one script per phase, `results/` tables,
  `results/posterior_draws.csv` (written by `calibrate.py`, read by the later phases).
- `docs/` — `model.md`, `sources.md`, `scope.md`, `report.md`,
  `what-it-would-have-taken.md`, `saiyans.md`; `docs/lessons/` is the course (keep its numbers
  in sync with `validation/results/`). `notebooks/` — one executed demo per lesson.

## Conventions
- Years are integers, negative for BC (`-480` = 480 BC); a census is taken at the start of a
  year and an event of year t happens during the step from t to t + 1.
- Ages 0–79 (Saiyans 0–99); the levy is 20–59 (Xen. *Hell.* 6.4.17).
- Arrays carry a leading batch axis: one row per parameter set (walkers, posterior draws,
  grid cells). Keep new code batched.
- Spartiate λ and R0 come from the citizen block (`analysis.class_block`), because demoted
  men never return.
- Simulations take a seeded `numpy.random.Generator`; emcee is seeded through its
  `random_state`. Monte Carlo and MCMC numbers in `validation/results/` are rounded to 2
  significant figures.

## Scope (public repo)
- Ancient figures from public-domain translations, linked row by row; modern work cited, not
  reproduced. Dragon Ball statements tagged by canon tier; no art or text reproduced.
- Every number carries a tier: ancient testimony, author's arithmetic, modern estimate,
  canon tier, assumption or background knowledge. See `docs/scope.md`.
- Never mention the author's employer, day job or a target employer in any file, commit
  message or doc.

## Docs (GitHub-rendered math)
- Display equations go in ```` ```math ```` fences.
- Inline `$...$` is processed as Markdown first: no `\,` or `\;`, no `\\` row breaks, and no
  `_` right after `}` `)` `]`. `tests/test_docs.py` guards this.

## Testing rules
- Every test asserts against a closed form, an independent oracle (quadrature, root-finding,
  the projection matrix against a model step, Monte Carlo standard errors) or a value
  computed by hand in a comment.
- Never loosen a tolerance to make a failing test pass without explaining why.
- Properties that must hold for every parameter set (more war never raises N, more
  enfranchisement never lowers it, λ > 1 exactly when R0 > 1) are Hypothesis tests.

## Workflow
- Commit small logical changes directly to `main`; push after ruff, mypy and pytest pass,
  each run as its own command (no pipes: a pipe hides the exit code). Stage explicit paths.
