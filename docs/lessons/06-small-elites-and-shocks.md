# Lesson 06 · Why small elites can't absorb shocks

**Stages S3-S5. Skill: transients, demographic noise, and the difference between absolute and
proportional shocks.**

## Leuctra, replayed

Under the posterior, about 1,300 Spartiates aged 20-54 (1,100 to 1,600) were alive just before
Leuctra; the 400 dead were 30 % of them (25 to 38 %). Suppose Sparta had made peace for ever
in 369 BC: no war hazard, no battles. Its citizen body would still have grown at a factor of
0.995 a year (0.99 to 1.01), so in 76 % of posterior draws the loss would **never** have been
made good, and where it could, it would have taken about 110 years. Aristotle saw it: the
state "did not succeed in enduring a single blow, but perished owing to the smallness of its
population" (*Politics* 1270a). Athens, with 13,000 hoplites in the field and 16,000 more in
garrisons in 431 BC (Thucydides 2.13), would have lost under 1.5 % to the same 400 dead.

## The echo

Kill a third of the men aged 20-54 in a caste with posterior-median Spartan rates, its
fertility rescaled to grow at 0, 1 or 2 % a year
([`shocks.md`](../../validation/results/shocks.md)):

| growth | size vs. unhit, 30 years on | 100 years on | years to regain the pre-battle size |
|---|---|---|---|
| 0 % | 0.82 | 0.85 | never |
| 1 % | 0.82 | 0.86 | 16 |
| 2 % | 0.82 | 0.86 | 10 |

A caste that merely replaces itself never regains a loss, because the dead men's unborn sons
are missing for ever. Even a growing caste stays about 15 % smaller than it would have been,
a century later. Recovery needs growth, and growth needs a surplus of sons that Sparta, with a
peacetime R0 of about 0.84, did not have.

![The echo of a single loss](../figures/echo.png)

## Size matters when the enemy sets the size of the battle

The scale experiment uses the stochastic twin (whole men, random fates): stationary castes of
250 to 80,000 men with posterior-median rates, 150 years, a pitched battle in a given year
with probability 1/8. Its Spartiate dead are either drawn from the six documented battles
(**absolute**: the enemy decides) or scaled to the caste as if it had 8,000 men
(**proportional**).

| men 20+ at start | absolute: P(levy halves in 150 years) | proportional |
|---|---|---|
| 1,000 | 1.00 | 0.01 |
| 2,000 | 0.98 | 0.01 |
| 4,000 | 0.59 | 0.00 |
| 8,000 | 0.00 | 0.00 |
| 32,000 | 0.00 | 0.00 |

With proportional losses size hardly matters: every caste ends at about three quarters of its
start, and demographic noise only begins to show at 250 men. With absolute losses, the battles
a Greek city of the time actually fought destroy any caste below about 4,000 men and leave one
of 8,000 or more almost untouched. That is the mechanism behind "small elites can't absorb
shocks": **the size of a war is set by the enemy, not by you**, so the smaller the caste the
larger the share each battle takes. Sparta began at about 8,000, the edge of safety, and its
own R0 then walked it down into the zone where every battle hurts.

![The scale experiment](../figures/scale.png)

## Exercise

Rerun the scale experiment with the caste growing at 1 % a year. Where does the minimum viable
size move?

Notebook: [`06_small_elites_and_shocks.ipynb`](../../notebooks/06_small_elites_and_shocks.ipynb).
