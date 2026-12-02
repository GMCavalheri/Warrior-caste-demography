# The model

## Boxes and flows

Men only, by class and single year of age 0-79, counted at a census at the start of each
year. Two classes for Sparta: **citizens** (Spartiates, the *homoioi*) and **inferiors**
(*hypomeiones*, born Spartiate but no longer full citizens).

```
                 sons born to citizens                       sons born to inferiors
                        │                                             │
                        ▼                                             ▼
 outsiders ──►  ┌───────────────────┐  agoge failure at 20   ┌───────────────────┐
 admitted at 20 │     CITIZENS      │ ─────────────────────► │     INFERIORS     │
                │  ages 0 ... 79    │  demotion (mess dues)  │  ages 0 ... 79    │
                └───────────────────┘ ─────────────────────► └───────────────────┘
                  │      │      │                               │      │
       background │  war │      │ battles, earthquake           │      │
          death   ▼      ▼      ▼                               ▼      ▼
```

Each arrow is one term of a step (`warriorcaste.model.step`), in this order:

1. **Births**, from the men alive at the census: sons of class $c$ are
   $\sum_a m_c(a) n_c(a)$, assigned to child classes by a fixed matrix (Sparta: a son
   takes his father's class).
2. **Background death**: one-year survival $p(a)$ from a Siler life table.
3. **War death**: survival $e^{-w(t) x_c(a)}$, with exposure $x$ = 1 for citizens aged
   20-59 and 0.5 for inferiors of those ages.
4. **Events**: a battle removes its documented count from ages 20-59 (Leuctra 20-54) in
   proportion to their numbers; the earthquake removes a fitted share of ages 7-29.
5. **Flows**: agoge failure moves 5 % of citizens at the end of age 19; demotion moves adult
   citizens at hazard $d(t)$.
6. **Inflows** (counterfactuals only): outsiders join the citizens at age 20.
7. **Ageing**; men of 79 die; newborns enter age 0.

With one year's rates held fixed, a step is a matrix: $n(t+1) = M n(t)$ with $M$ a block
Leslie matrix (`warriorcaste.analysis.projection_matrix`). The tests check that $M n$ equals a
model step to $10^{-10}$, so the two constructions check each other.

## Threshold quantities

Split $M = F + T$ into births $F$ and survival with transitions $T$. Then

```math
R_0 = \rho\left(F (I - T)^{-1}\right)
```

is the number of sons a son leaves over his life, and the growth factor $\lambda$ (the
dominant eigenvalue of $M$) exceeds one exactly when $R_0$ does. Demoted men and their sons
never return to the citizen class, so the citizens' own $\lambda$ and $R_0$ come from the
citizen block of $M$ alone (`analysis.class_block`).

For one class, $R_0 = \sum_a l(a) m(a)$, and the intrinsic rate $r = \ln\lambda$ solves the
Euler-Lotka equation in this model's timing (sons are first counted at age 0 a year after
birth):

```math
\sum_a e^{-r(a+1)} l(a) m(a) = 1
```

Elasticities $e_{ij} = (m_{ij}/\lambda) v_i w_j/\langle v, w\rangle$ sum to one; the
critical war hazard $w^{\ast}$ solves $R_0(w^{\ast}) = 1$.

## Parameters

| Parameter | Meaning | How it is set |
|---|---|---|
| $n_0$ | Spartiate men 20+ in 500 BC | fitted; prior median 9,000 (Scheidel/Figueira: 8,000-9,000) |
| $e_0$ | life expectancy at birth (Siler level) | fitted; prior N(25.3, 3), Model West Males level 4 |
| sons | completed sons of a man married at 30 who lives to 60 | fitted; prior median 3 |
| $w$ | war-death hazard in a year of full war, ages 20-59 | fitted; prior median 1 % a year |
| quake | share of ages 7-29 killed c. 464 BC | fitted; prior median 15 % |
| $d$ | demotion hazard of adult citizens | fitted; prior median 0.5 % a year |

## Fixed assumptions

| Assumption | Value | Why |
|---|---|---|
| Siler shape | $a_1$ = 0.351, $b_1$ = 1.70, $a_2$ = 0.0129, $a_3$ = 0.000164, $b_3$ = 0.0727 | high-mortality shape; only its level is fitted |
| fertility age pattern | 1 to age 40, linear to 0 at 60 | wives age; remarriage thins out |
| marriage age (men) | 30 | modern consensus (background knowledge) |
| agoge failure | 5 % at 20 | small; not separable from fertility in the data |
| inferiors' war exposure | half the citizens' | they fought, less often |
| loss of Messenia (369) | demotion hazard doubled | the land behind many kleroi was lost |
| war-intensity calendar | 0.1 to 1.0 by period | `sparta_war_calendar.csv`, author's assumption |
| Spartiate share of mixed casualty figures | prisoners' share (Sphacteria), half (Mantinea, Lechaeum) | `sparta_events.csv` |
| starting structure | stationary (r = 0) in 500 BC | as in Scheidel's life table |
| one sex | men only; women through the fertility schedule | every Spartan figure counts men |

## The stochastic twin

`warriorcaste.stochastic` takes the same step with whole men: Poisson births, binomial
survival and flows, and battles drawn without replacement over ages. Its mean is the
deterministic step (tested); its spread matters for small castes and decides everything for
a two-man royal line.
