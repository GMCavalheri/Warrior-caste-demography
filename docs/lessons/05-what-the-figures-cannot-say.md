# Lesson 05 · What six figures cannot say

**Stage S4. Skill: identifiability, model comparison, and choosing the next measurement.**

## Four explanations

Historians disagree about why Sparta ran out of men. Each explanation is a constrained version
of the model ([`calibration.HYPOTHESES`](../../src/warriorcaste/calibration.py)):

* **attrition**: war alone (no demotion, no earthquake losses);
* **status**: loss of citizenship alone, the idea associated with Hodkinson (no war hazard;
  the documented battles stay, because they are data);
* **reproduction**: Doran (2011), whose abstract argues that Spartiate reproductive customs
  could not recover from the earthquake of the 460s (no war hazard, no demotion);
* **full**: all of them.

| hypothesis | free | max log-lik | AIC | log evidence | evidence vs best |
|---|---|---|---|---|---|
| full | 6 | 1.73 | 8.5 | -5.22 | 0.59 |
| attrition | 4 | 1.73 | 4.5 | -4.70 | 1 |
| status | 4 | -1.57 | 11.1 | -8.27 | 0.03 |
| reproduction | 4 | 1.25 | 5.5 | -5.84 | 0.32 |

Evidence is the likelihood averaged over the prior (20,000 draws), so it rewards a hypothesis
for predicting the figures before it was tuned to them. **Loss of status alone is the one
explanation the figures count against** (a ratio of 1/30): even at its best it fits the six
figures worst, with a maximum log-likelihood 3.3 below the others. Attrition, Doran's reproduction story and the full
model all fit, within a factor of three of each other. That is not a verdict.

![Four explanations](../figures/hypotheses.png)

## Why: a ridge, not a peak

Profile likelihoods ([`profiles.png`](../figures/profiles.png)) fix one parameter and
optimise the others. Completed sons and the earthquake share are flat across their whole
grids, and the war hazard is flat from 0.3 % to 26 % a year: the figures cannot tell more
war plus more sons from less war plus fewer sons. Only demotion is bounded, above, at about
1.2 % a year. This is structural: six numbers about *totals* cannot separate the *causes* of
a decline, because every cause just removes men.

![Profile likelihoods](../figures/profiles.png)

## The prior is doing work

Doubling every prior sd moves the war hazard's median from 2.6 % to 5.7 % a year and completed
sons from 3.5 to 4.5, while the men in 500 BC and the men in 330 BC barely move. War's share of
the abnormal exits (war, battles, earthquake, loss of status) between 480 and 330 BC is
0.67 (0.36 to 0.86) with the base priors and 0.74 (0.32 to 0.92) with wide ones. The size of
the decline comes from the figures; its causes come partly from the priors.

## Which figure would settle it?

Pre-posterior analysis: simulate a candidate figure from a posterior draw, reweight the
posterior by it, and average the resulting posterior sd.

| candidate figure | war share: sd after / before | peace R0: sd after / before |
|---|---|---|
| Spartiates 20+ in 440 BC | 0.96 | 0.99 |
| Spartiates 20+ in 400 BC | 1.00 | 1.00 |
| inferiors (hypomeiones) 20+ in 400 BC | 0.99 | 0.93 |
| **Spartiate war dead, 431-404 BC** | **0.63** | **0.50** |
| men 20-29 as a share of 20-59 in 400 BC | 0.90 | 0.54 |

Another headcount would add almost nothing. A count of the Peloponnesian War's Spartiate dead
would cut the uncertainty about war's share by a third and about peacetime R0 by half; an age
structure (how young the levy was) would also halve the R0 uncertainty. **The next thing worth
finding is not how many Spartans there were, but how many died, and how old the living were.**

## Exercise

Add the candidate "war dead 431-404" as a sixth figure at the posterior median and refit.
Does attrition pull away from reproduction?

Notebook: [`05_what_the_figures_cannot_say.ipynb`](../../notebooks/05_what_the_figures_cannot_say.ipynb).
