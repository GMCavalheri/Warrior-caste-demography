# Warrior-caste demography: Sparta and the Saiyans

[![CI](https://github.com/GMCavalheri/Warrior-caste-demography/actions/workflows/ci.yml/badge.svg)](https://github.com/GMCavalheri/Warrior-caste-demography/actions/workflows/ci.yml)

Why can't a small hereditary warrior caste survive its own wars? Sparta's citizen body fell
from about 8,000 men around 480 BC to "not even a thousand" in Aristotle's day. Toriyama's
Saiyans were almost all low-class warriors under about ten officers and a royal elite of two,
and one blast ended them.

This repository builds **one age- and class-structured model of a warrior caste**, fits it to
Sparta's six surviving figures with honest uncertainty, asks **what it would have taken for
Sparta to survive**, and runs the Saiyan pyramid through the same engine.

![Sparta's decline: fitted model against the ancient figures](docs/figures/sparta_decline.png)

## Headline results

* **Sparta was not replacing itself even in peace.** Fitted citizen R0 in the Thirty Years'
  Peace: 0.84 (90 %: 0.68 to 1.3), below one in 80 % of posterior draws. At ancient mortality a
  Spartiate who lived to 60 needed almost four sons just to stand still.
* **The figures cannot name the cause.** Loss of citizenship alone is the one explanation the
  evidence counts against (1/30). War attrition, Doran's reproduction story and the full model
  cannot be told apart from six totals. The missing figure that would settle most of it is a
  count of Spartiate war dead in the Peloponnesian War, not another headcount.
* **Small elites can't absorb shocks the enemy sizes.** Leuctra took 30 % of the levy and, even
  in permanent peace, would never have been made good in 76 % of draws. Battles of the size
  Sparta actually fought halve any caste below about 4,000 men within 150 years.
* **What would have saved Sparta:** admitting about **180 outsiders a year** as citizens from
  478 BC, or about 70 % more sons per man, or men marrying at 22. Fighting less or ending
  demotion would only have slowed the decline, and a one-off enrolment like Cleomenes III's
  4,000 never works. [The one-page answer.](docs/what-it-would-have-taken.md)
* **The Saiyans** need about five sons per man at 3 % war deaths a year; ten mid-class warriors
  among 10,000 is a 3.15-sigma birth cut; a two-man royal line has an even chance of ending
  within 25 years at a 5 % death risk. [The chapter.](docs/saiyans.md)

Full write-up: [`docs/report.md`](docs/report.md).

## The course

Eight lessons, each with an executed notebook ([index](docs/lessons/README.md)):
boxes and flows · how many sons a Spartiate needs · where the men went · fitting with bounds ·
what six figures cannot say · why small elites can't absorb shocks · what it would have taken ·
the Saiyans.

## Quickstart

```bash
uv sync
uv run pytest --cov                               # 109 tests, 90 % coverage gate
uv run python validation/run_all.py               # every table and figure (about an hour)
uv run python notebooks/build_notebooks.py        # the eight notebooks
```

```python
from warriorcaste import sparta as S

p = S.Params.of(n0=7700, e0=26, sons=3.5, war=0.026, quake=0.21, demotion=0.0024)
traj = S.run(p)
print(S.citizens(traj)[0, traj.index(-371)])  # Spartiates 20+ just before Leuctra
print(S.war_share(S.where_the_men_went(traj)))  # war's share of the abnormal exits
```

## What is in the box

| Module | What it does |
|---|---|
| `mortality` | Siler life table with closed-form survival; the level that gives a target e0 |
| `fertility` | sons per man-year by age; marriage age as a lever |
| `model` | batched age x class projection: births, deaths, war, events, flows, inflows, accounts |
| `stochastic` | the binomial twin (whole men, random fates) |
| `analysis` | block Leslie matrix, λ, R0 by next-generation matrix, Euler-Lotka, elasticities |
| `observations` | point, upper- and lower-bound likelihood terms |
| `sparta` | classes, war calendar, battles, the earthquake, Messenia, counterfactual levers |
| `calibration` | priors, rival hypotheses, MAP, profiles, emcee, evidence, pre-posterior analysis |
| `counterfactuals` | the survival test, lever bisection, two-lever frontiers |
| `saiyans` | the pyramid, the royal line, Planet Vegeta |

## Sources and tiers

Every number in [`src/warriorcaste/data/`](src/warriorcaste/data/) carries its source and a
tier: ancient testimony (Herodotus, Thucydides, Xenophon, Aristotle, Plutarch, Diodorus, all
checked in public-domain translations), the author's arithmetic on it, a modern estimate
(Scheidel 2003; Doran 2011, abstract only), a Dragon Ball canon tier, an assumption, or
background knowledge. See [`docs/sources.md`](docs/sources.md),
[`docs/model.md`](docs/model.md) and [`docs/scope.md`](docs/scope.md).

## Engineering

* Every test checks against a closed form or an independent oracle: a model step against the
  projection matrix built entry by entry (1e-10), λ against long-run growth, Euler-Lotka and
  the NGM R0 against $\sum l(a) m(a)$, the stochastic twin against Monte Carlo standard errors,
  censored terms against SciPy. Hypothesis checks the monotone properties the counterfactuals
  rely on.
* Strict mypy, ruff, a 90 % coverage gate, CI on Python 3.11-3.13. CI reruns every phase after
  the fit from the committed posterior draws and checks the results reproduce exactly, and
  executes every notebook.
* Seeded throughout; Monte Carlo and MCMC outputs rounded to two significant figures.

## Origin

Project D2 of a study of the Saiyans and Freeza's empire in *Dragon Ball Z* (Lesson 2: a caste
ranked at birth, where almost everyone is low-class), tagged with stages S3 and S4 of a
mathematical-modelling roadmap. The plan is
[`D2-warrior-caste-demography-PLAN.md`](D2-warrior-caste-demography-PLAN.md).

Dragon Ball is the work of Akira Toriyama, Bird Studio, Shueisha and Toei; this repository
analyses statements about it and reproduces no art or text. MIT licence for the code.
