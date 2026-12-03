# The Saiyans: Toriyama's pyramid in a demographic model

*Chapter summary. The full treatment, with assumptions and exercises, is
[Lesson 08](lessons/08-the-saiyans.md); the numbers are in
[`validation/results/saiyans.md`](../validation/results/saiyans.md).*

Canon gives a shape, not numbers. Toriyama (2014 Q&A): almost all Saiyans are low-class,
"only about 10 mid-class warriors", an elite of two (King and Prince Vegeta), rank set at
birth by innate battle power, promotion possible, long natural lives cut short by battle,
little concept of family. No source gives a population, so it is scanned from 1,000 to 30,000.
Every rate is an assumption, labelled in `warriorcaste.saiyans`.

What the engine fitted to Sparta says when the Saiyan statements go in:

1. **Long youth is not enough.** At 3 % war deaths a year a Saiyan needs about 5 sons to
   replace himself (a Spartiate at the fitted mortality, 6.3). With two sons per man no war
   hazard at all is sustainable. A warrior people with "little concept of family" is a people
   in decline.
2. **The mid class is a three-sigma club.** Ten mid-class warriors among 10,000 means one
   birth in about 1,245 clears the bar, 3.15 standard deviations above the mean of log innate
   power; if they were made by promotion instead, a promotion could happen only about once
   every three years. Bardock's career is the expected one.
3. **A two-person elite is a coin toss over a generation.** At a 5 % yearly death risk the
   royal line has an even chance of ending within 25 years; heirs reduce the risk by a quarter
   to a half.
4. **One blast, no recovery.** Six or seven known survivors, all male: an off-world share of
   about 0.06 % for 10,000 Saiyans, and a pure-Saiyan population that cannot be refounded at
   any rate. The line continued only through hybrids.

Sparta lost its men over a century and a half and the Saiyans in a day, but the model sees one
failure: a caste with R0 at or below one has no reserve, so no shock is ever made good.

![Attrition or one blast](figures/saiyans_vs_sparta.png)
