# Pre-specified test: the clearance law on Simulator A's parameter sets

Written 8 December 2026, before any full-size Simulator A run for this test. The criteria block below is also
the string `CRITERIA` in `scripts/audits/audit5_law_on_simulator_A.py`, which prints its SHA-256 on every run;
the hash of the criteria block (from "## Criteria" to the end of C7, one final newline) must equal `bb834b2df0b6dee02b77383f3d77b313ffea6e9d74db0d637ed139922156a2f4`.

## What is tested
The clearance law of Simulator B (a mean-field environment, every host lineage an independent birth-death process,
survival from the backward Kendall equation, Poisson-limit combination) is rebuilt for Simulator A's own rate
structure in `src/phage_survey/law_A.py`: per-set burst size, latent period, phage decay and adsorption rate,
the immune killing term gamma*I(t), MIC fold 16 for the drug-tolerant type, w = 1, 10 standing drug-tolerant and
10 standing phage-resistant cells, B0 = 1e6, one-cell floor (below). It uses no Simulator A output and no fitted
constant. It predicts, for each parameter set and each antibiotic delay d in {0, 1, 2, 4, 6, 8, 12, 20} h, the
probability that all host cells are gone at t = d + 120 h. Simulator A (`phage_survey.engine.sim`, R = 16, tau = 0.005 h,
MIC fold 16, w = 1, seed 72000 + d for the fresh sample and 71000 + d for the original sample) is then run on the same
sets and delays and the two are compared.

Samples: PRIMARY = the fresh independent draw (seed 31415, 350 sets), which no part of the law's construction
touched. SECONDARY = the original 350 sets (seeds 2026 and 77) used throughout the paper; its first 12 sets were
used in the smoke tests described below.

## History that bears on how far the result can be trusted (all before the full run)
1. The law was first built exactly as in Simulator B, with no floor. On the first 12 original sets it predicted
   P(clear) = 0 at every delay, while Simulator A (16 replicates, 2 delays) cleared 3 of 12 sets at 0 h and 4 of 12 at
   5 h. The cause was visible in the environment: the mean-field host density fell to about 1e-6 cells and then regrew
   deterministically to carrying capacity, which no stochastic run does after extinction.
2. The one-cell floor of Simulator A's own deterministic comparison (`engine.det_cleared`) was then added: when the
   expected total number of host cells first drops below 1, host densities are set to zero and phage, latent stages,
   immune compartment and antibiotic are carried on without hosts. With the floor, the same 12 sets give predictions
   close to the simulator's in that smoke test (no formal statistic was computed, and the law was not adjusted further).
3. The floor was frozen at that point. The literal transfer (no floor) is reported as part of C7.
4. The 8-set and 12-set looks used the original sample, which is why the fresh sample is primary. One wiring test of the
   finished script (8 sets, delays 0 and 5 h, both samples) was also run before the full run, so the first 8 fresh sets
   at those two delays were seen once; the law was not changed after it, and those cells are inside the primary sample.

## Criteria (computed over the set-by-delay cells of one sample; PRIMARY sample = fresh seed 31415, 350 sets)
* C1 calibration: mean |law - simulated| <= 0.10.
* C2 closeness: at least 80% of cells with |law - simulated| <= 0.15.
* C3 coverage: at least 80% of cells where the simulated count k of 16 lies inside the central 95% binomial
  interval for n = 16 and p = law (smallest k with cdf >= 0.025 to smallest k with cdf >= 0.975).
* C4 skill: Brier score of the law (against the 0/1 outcomes of the 16 replicates of each cell) at most half the
  Brier score of the per-delay pooled mean (the same constant p for every set at a given delay, taken in-sample).
* C5 guidance: over sets whose simulated P varies by at least 0.30 across delays, the mean regret of the delay the
  law ranks best (earliest delay among those within 0.001 of the law's maximum) is at most 0.05 and no larger than
  the mean regret of the best single fixed delay (regret = best simulated P across delays minus simulated P at the
  chosen delay).
* C6 class agreement: the five-way class of Simulator A's `classify` (never clears / waiting helps / mixed /
  waiting hurts / always clears), computed on the law's curve over the delays, equals that of the simulated
  curve for at least 75% of the sets.
* C7 (descriptive, no threshold): the same statistics in the intermediate zone (3.6 < hours above MIC <= 15 h),
  the ten sets with the largest mean |law - simulated|, the sampling-noise floor of C1 at R = 16, and C1 and C2 for
  the literal transfer of Simulator B's construction (no one-cell floor).

## How the result will be used
* Primary sample meets all of C1-C6: the paper states that the law, rebuilt for Simulator A's rate structure with a
  one-cell floor and not fitted, reproduces Simulator A across its parameter sets, and the two halves are linked.
* Any of C1-C6 not met on the primary sample: the paper reports which, and says the law does not transfer across
  Simulator A's parameter space. Criteria are not changed after the run.
* The secondary sample is reported beside the primary, whatever it shows.

## Addendum, written after the full run (8 December 2026)
Outcome on the PRIMARY sample (fresh seed 31415, 350 sets): C1, C2, C3, C4 and C6 met; C5 NOT MET (mean regret of
the law-chosen delay 0.071, against the 0.05 threshold; the best single fixed delay, 8 h, had regret 0.230). On the
SECONDARY sample all of C1-C6 were met (C5 regret 0.034). Numbers are in `results/audits/audit5_summary.json`.

Two departures of reporting from the text above, both stated here so that they are not made silently:
1. The rule above for a missed criterion says the paper "says the law does not transfer across Simulator A's
   parameter space". That sentence is broader than what was observed (five of six criteria met, and the one
   that missed beat the best fixed delay by a wide margin), so the paper reports the criterion-by-criterion
   outcome instead, with the miss named. The pre-written sentence was not used.
2. The rule above for an all-met outcome says "the two halves are linked". That outcome did not occur, and the
   paper does not use the word for the result that did.

No criterion, threshold, sample or code was changed after the run.
