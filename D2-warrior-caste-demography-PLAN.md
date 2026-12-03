# PLAN.md — D2: Warrior-caste demography: Sparta and the Saiyans

## Overview
A demographic modelling project about a question from *Dragon Ball Z* and from Greek history: why can't a small hereditary warrior caste survive its own wars? Sparta's citizen body fell from about 8,000 men around 480 BC to fewer than 1,000 by Aristotle's day, the decline he called *oliganthrōpia*. Toriyama's Saiyans were a caste of almost all low-class warriors under about ten mid-class officers and a two-person royal elite, and one blast ended them. This project builds one age- and class-structured model of a warrior caste, fits it to Sparta's sparse figures, asks what would have kept Sparta alive, and then runs the Saiyan pyramid through the same engine.

Source: Project D2 and Lesson 2 of `ideas/reports/Dragon Ball Saiyans and Freeza Empire.md`. Roadmap stages: [S3] compartmental models and [S4] fitting, identifiability and uncertainty, from the Mathematical Modeling Roadmap.

## Objective
Build a tested, compartmental model of a hereditary warrior caste with births, background and battle deaths, a minimum age of service, and promotion and demotion between classes. Calibrate it to Sparta's decline and to Leuctra's losses, with honest uncertainty. Then answer three questions:
1. **Where did the men go?** How much of the decline came from war, low fertility and loss of status?
2. **What would it have taken for Sparta to survive?** Which levers could have done it, and how hard would each have had to be pulled?
3. **What does Toriyama's pyramid imply?** Is it a stable demography, and how exposed is it to shocks?

## Why This Project
- Lesson 2's claim, that a caste which ranks people at birth, fights constantly and has few families "has no reserve", is a quantitative claim. It deserves a model, not just an analogy.
- Sparta is a good calibration problem precisely because the data are poor. About six figures in 300 years, several of them bounds ("fewer than 1,000", "5,000 sent to Plataea"), make it a textbook case of censored observations and weak identifiability, the core skills of Stage 4.
- The historians' debate maps onto rival models. Doran stresses attrition from constant war. Hodkinson stresses loss of citizenship when men could no longer pay their mess dues. Others stress late marriage and few sons, or the earthquake of c. 464 BC. The model can show how far the data can tell them apart.

## Knowledge Covered
1. **Compartments and flows [S3].** A box diagram of the caste (age × class), each arrow one term, and an annual projection.
2. **Threshold quantities [S3].** Block-Leslie matrix, growth rate λ, Euler–Lotka r, net reproduction R0 by the next-generation matrix, and the critical war mortality at which R0 = 1.
3. **Sensitivity [S3/S4].** Elasticities of λ to fertility, adult survival and demotion: which lever matters most.
4. **Fitting with censored data [S4].** An observation model for point estimates, upper bounds and lower bounds; multi-start MAP; profile likelihood; an ensemble-MCMC posterior with posterior-predictive bands.
5. **Identifiability and model choice [S4].** Rival historical hypotheses as constrained models, compared with AIC/BIC and posterior checks, and the one extra measurement that would most shrink the uncertainty (the Stage 4 checkpoint).
6. **Small numbers and shocks.** A stochastic (binomial-chain) twin of the model, recovery after Leuctra, and the probability that castes of different sizes fall below a field-army threshold.
7. **Counterfactuals.** Survival frontiers across enfranchisement, war intensity, fertility, demotion and marriage age.
8. **Fiction as a model input.** Running Toriyama's canon, labelled by tier, through the same engine.

## Prerequisites / Background
- Roadmap Stages 1–3 (difference equations, compartments, R0 and next-generation matrices).
- Basic Bayesian inference and MCMC, as in `bayesian-small-fleet-reliability`.
- Lesson 2 and Lesson 4 of the Dragon Ball report.

## Data / Dataset
Open access only (decided at planning; the Brill book is not used):
- **Spartan figures:** Timothy Doran's open-access Berkeley dissertation on Spartan *oliganthrōpia* (eScholarship item `3pk467b6`); Walter Scheidel, "Helot numbers: a simplified model", and Thomas Figueira, "The demography of the Spartan helots" (both open at Harvard CHS); the ancient texts in public-domain translation (Perseus): Herodotus, Thucydides, Xenophon's *Hellenica*, Aristotle's *Politics*, Plutarch's *Lycurgus*, *Agis* and *Cleomenes*.
- **Candidate observations, to verify in Phase 0:** about 8,000 men c. 480 (Hdt 7.234); 5,000 Spartiates and 35,000 helots at Plataea, 479 (Hdt 9.10, 9.28); a scholarly estimate for 418 from Thucydides' account of Mantinea (Thuc. 5.68); 700 present and about 400 killed at Leuctra, 371 (Xen. *Hell.* 6.4.15); fewer than 1,000 (Arist. *Pol.* 1270a); about 700 c. 244 (Plut. *Agis* 5); 4,000 enrolled by Cleomenes III, 227 (Plut. *Cleom.* 11). The report flagged that "about 1,200 Spartiates in 371" has no source yet; Phase 0 resolves it.
- **Demographic priors:** a Siler mortality model calibrated to the life-expectancy range used for ancient populations (Coale–Demeny West, e0 ≈ 20–35; to verify against Scheidel).
- **Saiyan canon:** Toriyama's 2014 Q&A (the pyramid, long youth and short lives, few families, rank by innate power, promotion), the guidebook timeline (Age 720–737) and the survivors, each labelled by tier (Toriyama Q&A, manga, guidebook, film, fan estimate). Total population has no source; "about 10,000" is unverified, so it is scanned, never assumed.
- Every row of every CSV carries its source and its tier (ancient testimony, modern estimate, canon tier, or the author's assumption).

## Tech Stack
- Python ≥ 3.11 with uv; NumPy, SciPy, Matplotlib
- emcee for the posterior. The model is a black-box annual simulator with 6–8 parameters, so a gradient-free ensemble sampler fits it directly. PyMC would need the projection rewritten in pytensor for no gain at this size.
- pytest, Hypothesis, ruff, mypy (strict), GitHub Actions CI; notebooks generated by `notebooks/build_notebooks.py`

## The Model
State `n[c, a, t]`: males by class `c`, single-year age `a = 0…79`, year `t`. It's a one-sex male model, because every Spartan count is of men; women enter only through the per-man fertility schedule (a stated assumption). Each annual step:
1. **Background death.** Siler hazard `h(a) = a1·e^(−b1·a) + a2 + a3·e^(b3·a)`.
2. **War death.** Hazard `w(t)·exposure(a)` on ages 20–59, the levy "forty years from manhood" (Xen. *Hell.* 6.4.17). `w(t)` is a scale parameter times a period calendar (peace; the Peloponnesian War 431–404; the Corinthian War 395–387; the Theban wars 378–362). Discrete events remove counts: Thermopylae, Plataea, Sphacteria, Leuctra, and the c. 464 earthquake as a fraction of the young.
3. **Status flows.** Failing the agoge at 20 → *hypomeiones*. An adult demotion hazard for unpaid mess dues, rising as land per citizen falls; the loss of Messenia in 370/369 is a land shock. Promotion inflow (*mothakes*, *neodamodeis*) as an optional count per year.
4. **Births.** Sons = Σₐ n[citizen, a]·f(a), entering at age 0.
5. **Ageing.**

Helots are an exogenous context module (7–15 per citizen, from Scheidel and Figueira): they give the helot:citizen ratio over time and set land per citizen. They are not fitted.

The Saiyans use the same engine with classes low, mid and elite. Class at birth comes from a log-normal innate-power draw against thresholds; promotion is a hazard (power growth); the elite is a hereditary royal line simulated individually, because two people are not a compartment.

## Repository Structure
```
warrior-caste-demography/
  src/warriorcaste/
    mortality.py        Siler hazard, life table, e0
    fertility.py        age schedule of sons per man
    model.py            age × class projection: Params, Event, step(), project()
    stochastic.py       binomial-chain twin for small numbers
    analysis.py         Leslie λ, Euler–Lotka, R0 (NGM), elasticities, return time, flow accounting
    observations.py     point, upper-bound and lower-bound observation model
    calibration.py      likelihood, priors, MAP, profile likelihood, emcee posterior
    sparta.py           Sparta scenario, war calendar, events
    counterfactuals.py  survival criterion, lever grids, frontiers
    saiyans.py          birth class, promotion, royal line, Planet Vegeta
    plotting.py
    data/               sourced CSVs (observations, events, institutions, Saiyan canon)
  tests/
  validation/           one script per phase; results/ tables
  notebooks/            build_notebooks.py and one executed notebook per lesson
  docs/                 model.md, sources.md, scope.md, lessons/, report.md,
                        what-it-would-have-taken.md, saiyans.md, figures/
```

## Execution Plan
- [x] **Phase 0 — Sources and data.** Read the open sources and build `sparta_observations.csv` (year, quantity, value, type point/upper/lower, ancient source, modern source, tier), `sparta_events.csv` (battles, earthquake, Messenia, the Sphacteria captives, Cinadon as qualitative), `sparta_institutions.csv` (marriage ages, Aristotle's three- and four-son law, years of service) and `saiyan_canon.csv`. Write `docs/sources.md` and `docs/scope.md`.
- [x] **Phase 1 — Scaffold.** git, pyproject, CLAUDE.md, CI, LICENSE, README stub, package with a smoke test; green locally.
- [x] **Phase 2 — Core model [S3].** Mortality, fertility, projection and analysis; the box diagram in `docs/model.md`; R0 and the critical war mortality; elasticities. Lessons 01 "Boxes and flows for a caste" and 02 "How many sons does a Spartiate need?".
- [x] **Phase 3 — Sparta forward runs.** Hand-set parameters, 500–200 BC; flow accounting of the −1.9 %/yr ("where the men went"); helot ratio plot. Lesson 03.
- [x] **Phase 4 — Calibration [S4].** Synthetic recovery test; censored observation model; multi-start MAP, profile likelihood and emcee posterior; rival hypotheses (attrition, demotion, low fertility, earthquake) compared; the most informative extra datum. Headline figure `docs/figures/sparta_decline.png`: observations by type, posterior median and 50/90 % bands, events annotated. Lessons 04–05.
- [x] **Phase 5 — Shocks and small numbers.** Leuctra replayed under the posterior; the stochastic twin on castes of 1k, 8k and 80k; probability of falling below a field-army threshold; a minimum viable caste. Lesson 06 "Why small elites can't absorb shocks".
- [x] **Phase 6 — Counterfactuals.** Survival defined up front (≥ 5,000 citizens of service age through 250 BC, and surviving a Leuctra-sized shock with P ≥ 0.9) and checked for robustness. Levers: enfranchisement (Cleomenes's 4,000 as an anchor), fighting less, more sons (was Aristotle's law big enough?), ending demotion, earlier marriage. Two-lever survival frontiers across the posterior and an elasticity ranking. `docs/what-it-would-have-taken.md`. Lesson 07.
- [x] **Phase 7 — The Saiyans.** The power threshold that gives about ten mid-class warriors out of N (N scanned 1k–30k); whether the pyramid is a steady state; R0 and bearable war mortality; decapitation risk of a two-person royal line; Planet Vegeta's survivors and their viability, with hybrids as a tier-labelled canon question. Comparison figure: a century of attrition against one blast. `docs/saiyans.md`. Lesson 08.
- [x] **Phase 8 — Documentation and publishing.** `docs/report.md`, README with the headline figure, notebooks built and checked, links back to the ideas report (Lesson 2 and the F1 essay). Publish to GitHub only after the author's OK.

## Validation Strategy
- Siler e0 and life-table functions against numerical integration; Leslie λ against the long-run growth of `project()`; Euler–Lotka r by independent root-finding; NGM R0 against Σ l(a)m(a) in the one-class case. Exact results at tolerance 1e-10.
- Flow conservation every step: Δn = births − deaths − demotions + promotions.
- The stochastic twin's mean against the deterministic model, within a stated multiple of the Monte Carlo standard error.
- Calibration recovers known parameters from synthetic data; censored likelihood terms against SciPy closed forms.
- Hypothesis properties: more war mortality never raises N; more enfranchisement never lowers N; λ rises with fertility.
- All runs seeded; results in `validation/results/` rounded to 2 significant figures.

## Deliverables
- A public repository with a tested, documented warrior-caste model
- A fitted Sparta model with posterior uncertainty and a plot of the decline
- One page: what it would have taken for Sparta to survive
- A Saiyan chapter running Toriyama's pyramid through the model
- Lessons 01–08 with executed notebooks

## Portfolio Differentiators
- A real calibration problem on sparse, censored historical data, where the honest answer includes what the data cannot say.
- Historians' arguments turned into testable rival models.
- A memorable hook (Sparta and the Saiyans) for a serious method that transfers to any small, closed population: specialist workforces, rare-skill teams, endangered species.

## Ground Rules (from the report)
- Label every claim by tier: ancient testimony, modern estimate, canon tier, or assumption.
- Original analysis only: no reproduced manga pages or translations beyond short attributed quotes.
- Understanding, not instruction.

## Possible Extensions
- A two-sex version with female mortality and marriage markets.
- Rome as a contrast case: an open citizenship that absorbed Cannae.
- Feed the results into the F1 Portuguese essay "Mais de 8 mil" (the Saiyans and Sparta).
- Link Phase 7 to D1 (the mercenary contract game): how many Saiyans Freeza could afford to lose.

## Outcome and deviations
- **Done-when met:** the fitted model (`validation/results/calibration.md`), the plot of the decline (`docs/figures/sparta_decline.png`) and the page on what it would have taken (`docs/what-it-would-have-taken.md`), plus the Saiyan chapter (`docs/saiyans.md`) and Lessons 01-08.
- **Sources:** Doran's dissertation could be read only as its abstract (eScholarship refuses automated PDF access) and Figueira's chapter not at all; both enter through the abstract and Scheidel's citations. The abstract attributes the decline to reproductive customs after the 460s earthquake, not to war attrition as the original brief said; the brief is corrected in `docs/sources.md`.
- **The 418 BC and 371 BC figures** are the author's arithmetic on Thucydides and Xenophon (an upper bound and a point), labelled as such; the brief's untraced "1,200 Spartiates in 371" is reconstructed this way.
- **Survival criterion** fixed before running: 5,000 Spartiates aged 20-59 every year 400-250 BC in at least 90 % of posterior draws; repeated at 3,000 and 7,000.
- **MCMC** run at 32 walkers x 8,000 steps after a first 3,000-step run showed autocorrelation times of 100-280 steps; about 700 effective draws.
