# Lesson 03 · Where the men went

**Stage S3. Skill: running a model forward and keeping the books.**

## A first guess

Before fitting anything, run the model with the prior means: 9,000 men aged 20+ in 500 BC,
e0 = 25.3, three completed sons, a 1 % war hazard in years of full war, 15 % of the young
killed in the earthquake, a 0.5 % demotion hazard. The war calendar, the documented battles
and the loss of Messenia are in. Results:
[`validation/results/forward.md`](../../validation/results/forward.md).

| figure | year BC | value | model |
|---|---|---|---|
| Herodotus 7.234 (about) | 480 | 8,000 | 9,000 |
| Herodotus 9.10 (at least, 20-59) | 479 | 5,000 | 7,527 |
| Thucydides 5.68 (at most, 20-59) | 418 | 4,300 | 3,405 |
| Xenophon 6.4.15 (about, 20-54) | 371 | 1,050 | 1,785 |
| Aristotle 1270a (at most) | 330 | 1,000 | 1,167 |
| Plutarch, *Agis* 5 (about) | 244 | 700 | 441 |

Not bad for a guess, and wrong in a useful way: too many men around Leuctra, too few at the
end.

![Forward run](../figures/forward_run.png)

## The books

Every step records births, deaths by cause, battle losses, flows and inflows by class, and a
test checks that they balance to $10^{-10}$. Between 480 and 330 BC this run bore 36,016
citizen sons, lost 40,501 men to ordinary death, 2,943 to war, 1,119 in battles, 859 in the
earthquake, 1,016 at the agoge and 3,061 to demotion. Men aged 20+ fell from 9,000 to 1,167,
1.35 % a year. The headline: **ordinary death and too few sons account for most of the
loss**. War, battles, the earthquake and demotion together took about 9,000 men; without
them the caste would still have shrunk, because R0 was below one even in peace.

## The garrison problem

Scheidel's carrying-capacity range for adult male helots (19,630-62,006 aged 20-50), held
fixed and halved after Messenia, against the model's Spartiates of the same ages: about 3 to
9 helots per Spartiate at Plataea (Herodotus says 7), 12 to 38 by Leuctra, 30 to 95 by 244 BC.

![Helot ratio](../figures/helot_ratio.png)

## Exercise

Change the war calendar so the Peloponnesian War has intensity 0.5. Which rows of the books
move, and by how much?

Notebook: [`03_where_the_men_went.ipynb`](../../notebooks/03_where_the_men_went.ipynb).
