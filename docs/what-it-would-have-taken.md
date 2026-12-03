# What would it have taken for Sparta to survive?

*One page. Every number comes from [`validation/results/counterfactuals.md`](../validation/results/counterfactuals.md),
computed over 200 posterior draws of the fitted model ([Lesson 04](lessons/04-fitting-with-bounds.md)).*

**The test, fixed before looking at any result.** Sparta survives if it can still field the
army it sent to Plataea, at least **5,000 Spartiates aged 20-59, in every year from 400 to 250
BC**, in at least 90 % of the posterior draws. Policy changes start in 478 BC, the year after
the Persian invasion; changes in custom (sons per man, marriage age) apply throughout.

**History fails it in every draw.** The fitted citizen body was not replacing itself even in
peace (R0 about 0.84), so it shrank between wars as well as in them.

## One lever at a time

| lever | smallest move that passes the test | to keep 3,000 men | to keep 7,000 |
|---|---|---|---|
| **Open the door**: admit outsiders (perioikoi, freed helots, *mothakes*) as citizens at 20 | **178 a year** | 94 | 263 |
| **More sons** per man | **x 1.69** (about 5.8 completed sons instead of 3.5) | x 1.47 | x 1.91 |
| **Marry younger** | **at 22** instead of 30 | 24 | 20 |
| **Fight less**: cut war deaths and battle losses | not enough on its own, even at zero | not enough | not enough |
| **Stop demotion** for unpaid mess dues | not enough on its own, even at zero | not enough | not enough |

Ending every war death after 478 BC saves Sparta in only 24 % of draws, and ending demotion
alone in none. The wars and the mess-dues rule made the decline faster, but they were not what
made it inevitable. **The citizen body was too small a pool to refill itself.** The only single
moves that work either add men from outside or add sons from within.

## Things Sparta actually tried, or was advised to

* **Aristotle's three-son law** (*Politics* 1270b) rewarded fathers of three sons with freedom
  from military service. The fitted Spartiate who lived to 60 already had about 3.5 sons. The
  problem was not fathers' willingness but how few sons lived to father anyone: survival is
  needed through twenty years of boyhood, and the model needs about 5.8 sons per surviving man,
  not three.
* **Cleomenes III's 4,000 new citizens** (Plutarch, *Cleomenes* 11), enrolled at once: as a
  one-off in 370 BC, in 400 BC, or twice (400 and 330 BC), it saves Sparta in **0 %** of draws.
  A transfusion raises the level but not the growth rate. The caste then shrinks again from a
  higher start.
* **The early kings**, says Aristotle (*Politics* 1270a), admitted foreigners, "with the
  result that dearth of population did not occur in those days". That is the lever that works.

## Two levers together

Combinations are cheaper than either lever alone (see the figure below):

* **100 new citizens a year with half the war deaths**: survives in 100 % of draws (with full
  war deaths, 28 %).
* **50 new citizens a year with no war deaths**: 66 %.
* **x 1.8 sons**: 98 % whether or not demotion continues. Ending demotion only matters near the
  edge: at x 1.6 sons it lifts survival from 60 % to 85 %.

![Survival frontiers](figures/frontiers.png)

![Each lever on its own](figures/levers.png)

## Which lever has the most leverage?

With the rates of 431 BC at the posterior median (growth factor 0.986 a year), a 10 % move in
each lever changes the annual growth rate by: more sons +0.24 points, marriage a year earlier
+0.18, fewer war deaths +0.12, less demotion +0.01. Growth is mostly a matter of how many boys
are born and survive to father sons. Demotion, the most-discussed mechanism in the modern
literature, is the weakest lever in this model: the figures bound it at under about 1.2 % a
year, and at that size it removes too few men to matter.

## The answer

Sparta could have survived by doing what the early kings did, according to Aristotle: **admit
about 180 outsiders a year as full citizens**. That is roughly 2 % of the citizen body of
480 BC each year, about one new man for every 40 Spartiates. Halving its war losses would have
brought that under 100 a year. A once-for-all enrolment, Cleomenes's remedy, comes too late and fixes the
wrong thing. Within its own rules, the alternative was a family regime Sparta never had: men
marrying at 22, or about 70 % more sons per man. Fighting less and stopping demotion would have
slowed the decline, but neither, on its own, would have stopped it.

*Caveats.* The model is fitted to six figures and cannot tell war attrition from Doran's
reproduction story ([Lesson 05](lessons/05-what-the-figures-cannot-say.md)); the levers are
answers for that whole posterior, not for one story. Outsiders are assumed to join at 20 with
Spartiate rates from then on. The war calendar, the casualty shares and the Messenia effect are
assumptions ([`model.md`](model.md)).
