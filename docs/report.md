# Report: warrior-caste demography, Sparta and the Saiyans

## Question

Why can't a small hereditary warrior caste survive its own wars? Sparta's citizen body fell
from about 8,000 men around 480 BC to "not even a thousand" in Aristotle's day, the decline he
called *oliganthrōpia*. Toriyama's Saiyans were almost all low-class warriors under about ten
officers and a royal elite of two, and one blast ended them. This project builds one
age- and class-structured model of a warrior caste, fits it to Sparta's figures with honest
uncertainty, asks what would have kept Sparta alive, and runs the Saiyan pyramid through the
same engine.

## Method

* **Model** ([`model.md`](model.md)). Men by class (citizen, demoted) and single year of age;
  annual steps of births, Siler background mortality, an age-specific war hazard on a period
  calendar, documented battles and the c. 464 BC earthquake as events, agoge failure and
  demotion as flows, outsiders as inflows. A step is a block Leslie matrix; λ, R0 (by the
  next-generation matrix), Euler-Lotka, elasticities and a binomial stochastic twin come with
  it. Arrays are batched over parameter sets.
* **Data** ([`sources.md`](sources.md)). Six Spartan figures, each checked against a
  public-domain translation: Herodotus 7.234 and 9.10, Thucydides 5.64/5.68, Xenophon,
  *Hellenica* 6.4.15/17, Aristotle, *Politics* 1270a, Plutarch, *Agis* 5. Two are the author's
  arithmetic on a testimony and labelled so; three are bounds. Documented battle losses come
  from Herodotus, Thucydides and Xenophon. The mortality prior is Scheidel's (Model West Males
  level 4, e0 = 25.3).
* **Fitting** ([`calibration.py`](../src/warriorcaste/calibration.py)). Lognormal point terms
  and censored bounds; six parameters; multi-start MAP; emcee (32 walkers x 8,000 steps);
  profile likelihoods; Monte Carlo evidence for four rival hypotheses; pre-posterior analysis
  of candidate extra figures; a prior-sensitivity rerun.

## Results

**1. The fit.** Posterior medians (90 % intervals): 7,700 Spartiate men aged 20+ in 500 BC
(6,400 to 9,600), life expectancy at birth 26 (21 to 31), 3.5 completed sons per man married
at 30 who lives to 60 (2.4 to 5.8), a war-death hazard of 2.6 % a year in years of full war
(0.43 to 7.7 %), 21 % of the young killed in the earthquake (4 to 60 %), a demotion hazard of
0.24 % a year (0.06 to 0.76 %). Five of the six figures sit inside the posterior predictive
band; Plutarch's 700 for c. 244 BC is just above it.

![Sparta's decline](figures/sparta_decline.png)

**2. Sparta was not replacing itself even in peace.** The citizen R0 under the rates of the
Thirty Years' Peace is 0.84 (0.68 to 1.3), below one in 80 % of draws. At ancient mortality
about half of all sons died before 20; a Spartiate who lived to 60 needed almost four sons to
stand still in peace and five and a half at a 2 % war hazard ([Lesson 02](lessons/02-how-many-sons.md)).

**3. The figures cannot name the cause.** Loss of citizenship alone is the one explanation the
evidence counts against (1/30 of the best). War attrition, Doran's reproduction story and the
full model fit within a factor of three of each other. The profile likelihoods of sons, war
hazard and earthquake share are flat across wide ranges: six totals cannot separate causes
that all just remove men. Doubling the prior widths moves the war hazard's median from 2.6 %
to 5.7 %, so the causes come partly from the priors; the size of the decline does not. The
one figure worth finding is a count of Spartiate war dead in the Peloponnesian War: it would
cut the posterior uncertainty about war's share by a third and about peacetime R0 by half.
Another headcount would add almost nothing ([Lesson 05](lessons/05-what-the-figures-cannot-say.md)).

**4. Small elites can't absorb shocks the enemy sizes.** Leuctra killed 30 % of the levy;
even in permanent peace afterwards the loss is never made good in 76 % of draws. A caste that
only replaces itself never regains a loss. In the stochastic twin, battles sized like Sparta's
real ones halve any caste below about 4,000 men within 150 years and leave one of 8,000 or
more almost untouched; scaled to the caste, the same battles do equal damage at every size
([Lesson 06](lessons/06-small-elites-and-shocks.md)).

![Scale experiment](figures/scale.png)

**5. What it would have taken.** To field the Plataea army (5,000 men of levy age) through
400-250 BC in 90 % of draws: admit about **178 outsiders a year** as citizens from 478 BC, or
have **x 1.69 sons**, or **marry at 22**. Ending war deaths alone (24 % of draws survive) or
ending demotion alone (0 %) is not enough, and a one-off enrolment of 4,000, Cleomenes III's
remedy, never works because it changes the level, not the growth rate. Combinations are
cheaper: 100 outsiders a year with half the war deaths survives in every draw
([the one-page answer](what-it-would-have-taken.md)).

![Survival frontiers](figures/frontiers.png)

**6. The Saiyans.** Long youth halves the sons a Saiyan needs at low war hazards, but at 3 % a
year he still needs about five; ten mid-class warriors among 10,000 is a 3.15-sigma birth cut;
a two-person royal line has an even chance of ending within 25 years at a 5 % death risk; the
all-male survivors of Planet Vegeta could not refound a pure population. Sparta's slow
attrition and the Saiyans' single blast are one failure at two speeds
([chapter](saiyans.md)).

## What is new here, and what is not

Not new: the decline itself, the ancient figures, Leslie matrices, next-generation R0,
censored likelihoods and ensemble MCMC are standard. Sparta's *oliganthrōpia* has a large
literature (Doran, Hodkinson, Figueira, Scheidel, Cartledge), most of it not read here beyond
what [`sources.md`](sources.md) lists.

What this repository adds: the rival explanations put side by side as constrained versions of
one fitted model, with evidence ratios; an explicit statement that the surviving figures
cannot separate them, and which missing figure would; counterfactual levers evaluated over the
whole posterior with the success test fixed in advance; and the scale experiment that shows
why "small" is the operative word.

## Limitations

* One sex. Women, marriage markets and inheritance by daughters (Aristotle's two-fifths of the
  land) enter only through a fertility schedule.
* The war calendar, the Spartiate share of mixed casualty figures, the agoge failure rate and
  the effect of losing Messenia are assumptions.
* Doran's dissertation could be read only as its abstract; Figueira's chapter not at all.
* Outsiders admitted in the counterfactuals take Spartiate rates and cost nothing politically.
  In Sparta the political cost was the whole point.
* The MCMC chain is about 21 to 46 autocorrelation times long per walker, about 700 effective
  draws; medians and 90 % bands are reported to two significant figures for that reason.

## Reproduce

```bash
uv sync
uv run pytest --cov
uv run python validation/run_all.py
uv run python notebooks/build_notebooks.py
```
