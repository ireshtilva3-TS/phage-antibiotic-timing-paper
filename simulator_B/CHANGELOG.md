# Changelog

## 1.2.2 (2026-12-07)

Adds to `phage-clearing-chain/`: the post-hoc mean-state baseline (`results/baseline/baseline_meanstate.csv`), the timing of the chain against the simulator (`results/timing/timing_table.csv`), the script that produces both (`code/bench_and_scan.py`) and a note describing them (`design/NOTE_posthoc_baseline_and_timing.md`). These are not pre-registered and no test was re-scored. Also fixes the N31 cell-file hash in `phage-clearing-chain/README.md` (it now shows the first 16 characters like the other rows), regenerates `phage-clearing-chain/CHECKSUMS.sha256` (the README entry no longer matched since 1.2.1), and lets `.gitignore` keep the archived result tables. The `phagetiming` package itself is unchanged (`__version__` stays 1.0.0).

## 1.2.1 (2026-12-07) 

Fills in the paper reference in phage-clearing-chain/README.md. No code or data changes.

## 1.2.0 (2026-12-06)

Adds the code of every Colab notebook cell in `phage-clearing-chain/notebook-code/` (with the text each cell printed), the printed scoring of N31, an updated `phage-clearing-chain/README.md`, and corrects the citation metadata (`CITATION.cff` now cites the concept DOI 10.5281/zenodo.24658169, which always resolves to the latest version). The `phagetiming` package itself is unchanged (`__version__` stays 1.0.0).

## 1.1.0 (2026-12-06)

Adds `phage-clearing-chain/`: the pre-registered tests N29 to N32 of the paper (closure, draws, exact tail law and the whole chain against a tau-leaping simulator), their design texts and fingerprints, the 60-condition data file, result tables and a README. The `phagetiming` package is unchanged.

## 1.0.0 (2026-11-29)

First packaged release. The simulator, mean-field model, clearance law, window edges and dosing rule of
the study's analysis notebooks, refactored into a documented Python package with regression tests that
reproduce the notebook code exactly, input validation, a command-line interface, examples, a law-versus-simulation validation script,
a model description and a continuous-integration workflow.

## Development history (before packaging)

The model was developed in dated analysis notebooks before it was packaged. Milestones:

* **2026-08-24 to 2026-09-24**: first phage-antibiotic models in Colab notebooks.
* **2026-10-02 to 2026-10-12**: main model notebook; deterministic phage-antibiotic-host model and first
  stochastic simulator.
* **2026-10-15**: stochastic simulation of drug-tolerant and phage-resistant subpopulations; timing maps.
* **2026-10-18**: growth-dependent T4 adsorption, burst size and latent period (Nabergoj et al. 2018);
  lower window edge at phage take-off minus 1.1 h; cross-checks against an exact (Gillespie) simulator at
  reduced scale; time-step checks.
* **2026-10-19**: semi-analytic clearance law from birth-death (Kendall) lineage survival in the mean-field
  environment.
* **2026-10-25**: analysis of narrow delay bands where the law and the simulator disagree (replay and clamp
  experiments on the phage path).
* **2026-10-28 to 2026-11-04**: equivalence of the solver with a published closed form; volume scaling;
  comparisons with published experiments.
* **2026-11-25 to 2026-11-27**: control time, upper window edge and the combined dosing rule, tested on
  freshly drawn conditions with predictions fixed before simulation.
* **2026-11-27 to 2026-11-29**: volume scaling and state-conditioned analyses of the narrow delay bands.
