# Lesson 08 · The Saiyans

**Skill: running a fitted engine on a fictional input, and keeping canon and assumption apart.**

## What canon gives

Toriyama's 2014 Q&A (tier: Toriyama Q&A, [`saiyan_canon.csv`](../../src/warriorcaste/data/saiyan_canon.csv)):
almost all Saiyans are low-class; there are "only about 10 mid-class warriors"; the elite is
King Vegeta and Prince Vegeta; rank is set by innate latent battle power, and a warrior whose
power rises a lot can be promoted. Saiyans naturally outlive humans, but many die in battle;
they have little concept of family. The manga adds that low-class infants are sent by pod to
weak planets. Nothing gives a population; "about 10,000" circulates without a source, so the
population is scanned from 1,000 to 30,000.

Every rate below is an assumption chosen to express those statements (`warriorcaste.saiyans`):
natural life expectancy 60 and fertility to age 80 ("long youth"), a war hazard from 16, an
extra 5 % a year for infants on pod missions (ages 1-5), mid-class warriors at half the war
exposure.

## Results ([`validation/results/saiyans.md`](../../validation/results/saiyans.md))

**Long youth helps, few families don't.** At 3 % war deaths a year a Saiyan who lives through
his fathering years needs about 5.1 sons to replace himself (4.0 without pod losses). A
Spartiate at the fitted mortality would need 6.3. Long youth buys a third to a half off the
bill, less as war rises; it does not make a people with "little concept of family"
sustainable. With two sons per man there is no war hazard at all at which the Saiyans hold
their numbers.

**The pyramid is a three-sigma cut.** In a stationary population of 10,000, ten mid-class
warriors means one birth in about 1,245 clears the bar: a cut 3.15 standard deviations above
the mean of log innate power (2.41 for 1,000 people, 3.46 for 30,000). If the mid class were
made by promotion instead, promotions could happen only about once every three years in the
whole people. Bardock, "in the upper ranks" of the low class and never promoted, is the
expected case.

**Two royals are not an elite, they are a risk.** A two-man royal line whose members die at
3 % a year ends within 25 years with probability 0.28 and within 50 with 0.60; at 5 % it is
an even chance within 25 years. A steady supply of heirs lowers those odds by a quarter to a
half; it does not remove them.

**One blast.** Four known survivors in the manga (Vegeta, Nappa, Raditz, Kakarot), six with
*Super: Broly*'s Broly and Paragus, seven with Tarble: an off-world share of 0.06 % if there
were 10,000 Saiyans. All are male, so no pure-Saiyan population could be refounded, whatever
the rates. If six survivors had been a random draw of the people, an all-male set would have
had a 1.6 % chance; they were not random, they were soldiers on missions. Saiyan descent went
on only through hybrids, a canon fact outside the model.

![Saiyan R0](../figures/saiyan_r0.png)

![Attrition or one blast](../figures/saiyans_vs_sparta.png)

## Sparta and the Saiyans

Sparta needed a century and a half to run out of men; the Saiyans needed one afternoon. The
model says these are the same failure at different speeds: a caste whose R0 sits at or below
one has no reserve, so a shock, slow or sudden, is never made good. What differs is only the
size of the shock relative to the caste.

## Exercise

Make the mid class fight at full exposure instead of half. How does the birth share needed
for ten mid-class warriors change, and why?

Notebook: [`08_the_saiyans.ipynb`](../../notebooks/08_the_saiyans.ipynb).
