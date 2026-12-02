# Lesson 02 · How many sons does a Spartiate need?

**Stage S3. Skill: threshold quantities, R0 and the next-generation matrix.**

## R0 for a caste

Split the projection matrix into births $F$ and survival with transitions $T$. A son's
expected lifetime in each (class, age) is $(I - T)^{-1}$, so the sons he leaves are
$F (I - T)^{-1}$ and

```math
R_0 = \rho\left(F (I - T)^{-1}\right).
```

The caste grows exactly when $R_0 > 1$. Demoted men never come back, so Sparta's own $R_0$
comes from the citizen block alone; for one class it is $\sum_a l(a) m(a)$, which the
tests check.

## The replacement table

Completed sons (for a man married at 30 who lives to 60) needed for $R_0 = 1$, in a year of
full war ([`validation/results/model.md`](../../validation/results/model.md)):

| e0 | no war | 1 % a year | 2 % | 4 % | 8 % |
|---|---|---|---|---|---|
| 20 | 5.09 | 6.13 | 7.36 | 10.49 | 20.41 |
| 25.3 | 3.73 | 4.52 | 5.44 | 7.79 | 15.29 |
| 30 | 3.03 | 3.68 | 4.44 | 6.38 | 12.59 |

At Scheidel's mortality level (e0 = 25.3) a Spartiate who survived to 60 needed almost four
sons just to stand still in peace, because about half of all sons died before 20 and only
about a third were alive at 30, the age the model has men marry. Add a 2 % a year war
hazard and he needs five and a half. Aristotle's law rewarding three sons (*Politics* 1270b)
set the bar below replacement.

![Replacement sons](../figures/replacement_sons.png)

## The critical war hazard

With completed sons fixed, the war hazard at which $R_0 = 1$ is the war the caste can bear
forever. At e0 = 25.3: none at all with 3.5 sons or fewer, 0.36 % a year with 4, 1.55 % with 5.

## Where the growth rate is sensitive

Elasticities of the citizen block sum to one. Fertility as a whole weighs about 0.025, which
is one over the generation time (about 40 years). Each single year of survival before a man
fathers anyone weighs the same 0.025, so the twenty years of boyhood together weigh 0.5,
twenty times fertility. A caste that loses boys and young men is hit where it is most
sensitive. That is what an earthquake that killed the youths in the gymnasium (Plutarch,
*Cimon* 16) and a war that killed men of 20-29 did.

## Exercise

Lower the marriage age to 20 and recompute the replacement table. Why does it help more at
e0 = 20 than at e0 = 35?

Notebook: [`02_how_many_sons.ipynb`](../../notebooks/02_how_many_sons.ipynb).
