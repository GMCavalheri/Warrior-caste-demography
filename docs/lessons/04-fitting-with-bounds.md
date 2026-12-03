# Lesson 04 · Fitting a decline to six figures, three of them bounds

**Stage S4. Skill: an honest observation model, MAP, MCMC and posterior-predictive checks.**

## The data are statements, not measurements

Six ancient statements about Spartiate men
([`sparta_observations.csv`](../../src/warriorcaste/data/sparta_observations.csv)):

| year BC | statement | kind | ages | log-sd |
|---|---|---|---|---|
| 480 | Sparta, "a city of about eight thousand men" (Hdt 7.234) | about | 20+ | 0.15 |
| 479 | 5,000 Spartiates marched to Plataea (Hdt 9.10) | at least | 20-59 | 0.05 |
| 418 | front rank 448, eight deep, the oldest and youngest sixth at home (Thuc 5.64, 5.68): about 4,300 Lacedaemonian hoplites, perioikoi included | at most | 20-59 | 0.15 |
| 371 | some 700 Spartiates in four of six morai, called up to 35 years past the minimum age (Xen 6.4.15, 6.4.17): about 1,050 aged 20-54 | about | 20-54 | 0.25 |
| c. 330 | "not even a thousand" (Aristotle, *Politics* 1270a) | at most | 20+ | 0.10 |
| c. 244 | "not more than seven hundred" families (Plutarch, *Agis* 5) | about | 20+ | 0.30 |

Two are the author's arithmetic on a testimony (418, 371), and are labelled so. The "about
1,200 Spartiates in 371" that the project brief could not trace turns out to be this kind
of inference, not a testimony.

Errors are multiplicative. "About" is a lognormal density; "at most" and "at least" are
censored terms, $\Phi((\log v - \log N)/\sigma)$ and its mirror
(`warriorcaste.observations`). Treating "not even a thousand" as "a thousand" would invent
precision the source never had; dropping it would throw the source away.

## Fitting

Six parameters (men in 500 BC, life expectancy, completed sons, war hazard, earthquake share,
demotion hazard) with weakly informative priors ([`calibration.py`](../../src/warriorcaste/calibration.py)).
Multi-start Nelder-Mead finds the MAP; `emcee` (32 walkers, 8,000 steps, 2,000 burn-in, seeded,
batched over walkers so one likelihood call advances 16 Spartas at once) samples the
posterior. Integrated autocorrelation times are 130-280 steps, so the 9,600 kept draws are
worth about 700 independent ones: enough for medians and 90 % bands, which is all that is
reported.

## Results ([`validation/results/calibration.md`](../../validation/results/calibration.md))

| parameter | prior | posterior |
|---|---|---|
| Spartiates 20+ in 500 BC | 9,100 (4,000 to 21,000) | 7,700 (6,400 to 9,600) |
| life expectancy at birth | 25 (20 to 30) | 26 (21 to 31) |
| completed sons | 3 (1.3 to 6.8) | 3.5 (2.4 to 5.8) |
| war hazard, full war | 1 % (0.19 to 5.1 %) | 2.6 % (0.43 to 7.7 %) |
| earthquake share of the young | 15 % (3.5 to 49 %) | 21 % (4.2 to 60 %) |
| demotion hazard | 0.5 % (0.10 to 2.7 %) | 0.24 % (0.064 to 0.76 %) |

The figures move the starting size, double the war hazard and halve the demotion hazard; they
barely move life expectancy or the earthquake. Derived: the citizen R0 in peace (rates of
440 BC) is 0.84 (0.68 to 1.3), below one in 80 % of draws. **Sparta was not replacing itself
even in peacetime.**

![Sparta's decline](../figures/sparta_decline.png)

## Checking the fit

Five of the six figures are consistent with the posterior predictive distribution. The
exception is Plutarch's 700 for c. 244 BC, just above the 90 % band (312 to 684): the model
would rather end a little lower. Plutarch counts families, a century later than the next
figure, and "not more than" reads as a ceiling, so this is not alarming; but it is reported,
not hidden.

## Exercise

Refit treating Plutarch's 700 as "at most" rather than "about". Which parameters move?

Notebook: [`04_fitting_with_bounds.ipynb`](../../notebooks/04_fitting_with_bounds.ipynb).
