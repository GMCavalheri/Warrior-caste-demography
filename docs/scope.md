# Scope and ground rules

This repository is a **demographic modelling** project. It asks one question: why can't a
small hereditary warrior caste survive its own wars? It answers that with Sparta, where
there are ancient figures to fit, and then with Toriyama's Saiyans, where there are only
statements.

## What is modelled

* **Spartiate men, 500-244 BC.** The model counts men by class (citizen or demoted) and
  single year of age. Every figure it is fitted to comes from an ancient text, read in a
  public-domain translation and linked row by row in
  [`sparta_observations.csv`](../src/warriorcaste/data/sparta_observations.csv).
* **Assumptions, labelled.** Rates the sources don't give (the war-intensity calendar, the
  Spartiate share of mixed casualty figures, the agoge failure rate, the effect of losing
  Messenia) are the author's assumptions. Each is marked `assumption` in its table and listed
  in [`model.md`](model.md).
* **The Saiyans as a thought experiment.** Canon statements are tagged by tier (Toriyama Q&A,
  manga, guidebook, canon film, background knowledge, fan estimate) in
  [`saiyan_canon.csv`](../src/warriorcaste/data/saiyan_canon.csv). Every Saiyan rate is an
  assumption, and the population, which has no source, is scanned rather than assumed.

## Ground rules

* **Label every claim by tier.** Ancient testimony, the author's arithmetic on it, a modern
  estimate, a canon tier, or an assumption. A number without a tier is a bug.
* **Original analysis only.** Ancient texts are quoted in short phrases from public-domain
  translations. Dragon Ball characters and story belong to Bird Studio, Shueisha and Toei;
  this repository analyses statements about them and reproduces no art or text.
* **Understanding, not instruction.** This is a model of why castes fail, not advice on
  running one.
* **What the sources could not give.** Doran's 2011 dissertation could only be read as its
  abstract (the PDF blocks automated access) and Figueira's chapter could not be read at all.
  Their arguments enter through the abstract and through Scheidel's citations of Figueira,
  and are labelled that way.

## What is not claimed

* No claim that the model recovers *the* cause of Sparta's decline. Its main result is that
  the surviving figures cannot separate the rival causes (Lesson 05).
* No claim about real Saiyan numbers. There are none.
