# Lesson 01 · Boxes and flows for a caste

**Stage S3. Skill: turning a flow diagram into equations, and equations into a matrix.**

## The question

A warrior caste is a population with rules about who belongs. Before asking why Sparta
shrank, write down every way a man can enter or leave the citizen body. If an arrow is
missing from the diagram, no amount of fitting will put it back.

## The diagram

Two boxes, citizens and inferiors, each split into single years of age 0-79
([`model.md`](../model.md) draws it). Into the citizens: sons of citizens, and, in the
counterfactuals, outsiders admitted at 20. Out of the citizens: background death, war
death, battles and the earthquake, failing the agoge at 20, and demotion for unpaid mess
dues. Every arrow is one line of `warriorcaste.model.step`, applied in a fixed order.

## The equations are a matrix

Hold one year's rates fixed and a step is linear: $n(t+1) = M n(t)$. Row 0 of each class
block holds fertility, the sub-diagonal holds survival, and the off-diagonal blocks hold
the flows between classes. `analysis.projection_matrix` builds $M$ entry by entry from the
diagram; the tests check that $M n$ equals a model step to $10^{-10}$. Two independent
constructions of the same thing, each catching the other's mistakes, is the cheapest test
there is.

## Choices that matter

* **Men only.** Every Spartan figure counts men, so women enter only through the number of
  sons a man fathers at each age.
* **A census at the start of each year.** An event of year t happens between the census of
  t and t + 1. Sons born during a year are first counted at age 0 a year later, which puts
  a factor $\lambda^{-(a+1)}$, not $\lambda^{-a}$, in the Euler-Lotka equation.
* **Batches.** Every array has a leading axis for the parameter set, so 32 sampler walkers
  or 400 posterior draws advance in one array operation a year. Sparta's 256 years take
  about 0.06 seconds for 32 parameter sets.

## Exercise

Add a third class, *mothakes* (boys of non-Spartiate birth raised in the agoge), who become
citizens at 20 with some probability. Which matrix entries change? Check your answer with
the step-against-matrix test.

Notebook: [`01_boxes_and_flows.ipynb`](../../notebooks/01_boxes_and_flows.ipynb).
