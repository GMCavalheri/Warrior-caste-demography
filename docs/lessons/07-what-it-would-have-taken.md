# Lesson 07 · What it would have taken

**Stage S8 preview. Skill: counterfactuals over a posterior, with the success test fixed first.**

## Decide what "survive" means before you look

A counterfactual answer is only as honest as its test. This one is written down in
[`counterfactuals.py`](../../src/warriorcaste/counterfactuals.py) before any result:
at least 5,000 Spartiates aged 20-59 (the Plataea army) in every year from 400 to 250 BC, in at
least 90 % of posterior draws. The validation script repeats everything at 3,000 and 7,000 men,
so a reader can see how much the answer depends on the choice.

## Search the lever, not the story

Each lever is one number (outsiders admitted a year, a multiple of war deaths, of sons, of
demotion, a marriage age). Survival is monotone in each lever, a property the Hypothesis tests
check for war and enfranchisement, so bisection finds the smallest move that passes. Two-lever
grids map the frontier where 90 % of draws survive. Running every evaluation over the whole
batch of 200 posterior draws at once makes a grid of 143 cells take seconds.

## What came out

The answer is on its own page: [What would it have taken for Sparta to survive?](../what-it-would-have-taken.md).
In one line: admit about 180 outsiders a year, or have about 70 % more sons, or marry at 22;
fighting less or ending demotion slows the decline but cannot stop it alone, and a one-off
enrolment like Cleomenes's 4,000 never works, because it changes the level, not the growth rate.

## What this kind of answer is worth

The levers are answers for the whole posterior, which still contains both "war killed them"
and "they never had enough sons" (Lesson 05). That is a strength: a lever that works across
all the stories the data allow is robust to not knowing which one is true. It is also a limit.
The model has no politics, so admitting outsiders costs nothing in it; in Sparta it would have
cost the homoioi their identity, which is the real reason it was not done.

## Exercise

Make enfranchisement start in 404 BC, after the Peloponnesian War, instead of 478 BC. How many
outsiders a year does survival now take?

Notebook: [`07_what_it_would_have_taken.ipynb`](../../notebooks/07_what_it_would_have_taken.ipynb).
