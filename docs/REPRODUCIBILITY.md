# Reproducibility map

For every Result, Table and Figure of the manuscript: which code produces it, how long that takes, where the
archived output is, and how far it has been checked **in this repository**. Read the status column as a
statement of what was actually done, not of what is expected to work.

Timing anchors (2 CPU cores, Python 3.13): Simulator A, 350 sets at R = 16 and one delay takes about 53 s;
three delays about 160 s. The audit scripts take 30–45 s per delay. The Simulator B local runners take hours.

## Status codes

| Code | Meaning |
|---|---|
| **FULL** | Rerun at full size here and compared with the output printed in the original notebooks (or with the paper): identical or within the printed rounding. |
| **SMOKE** | Runs end to end with `--smoke` (2 replicates, 3 h, 6 sets) so the wiring and seeds are exercised; not compared with the printed full-size output. The engine and seeds are the notebooks' own (engine code checked token by token against notebook cell 72). |
| **ARCHIVE** | Only the notebook code and its printed output are kept (PDF or `notebook-code/`); there is no packaged script. |
| **CSV** | Numbers recomputed from archived result tables, no simulation. |

## Simulator A (survey): Results 1–8

The step names in `src/phage_survey/drivers.py` (`R3_…` to `R6_…`) come from the numbering of the original
notebooks, not from the paper's Result numbers. The table gives both.

| Paper | Content | Code | Output / archive | Status |
|---|---|---|---|---|
| Engine, all of A | tau-leaping engine, 350-set sampler | `src/phage_survey/engine.py`; `scripts/verify_engine.py` | `results/engine_verification.csv` | **FULL** (12 of 12 printed numbers: set counts 136, 128 and 350; the two fixed-set validation lines; median control times at three adsorption multipliers; the Spearman 0.97 and −0.10 h proxy-check numbers; the two Table 2 anchor cells at MIC fold 16) |
| Parameter sets | 350 original (seeds 2026, 77) and 350 fresh (seed 31415) | `sample_params` | `data/parameter_sets_*.csv` | **FULL** (136 and 128 intermediate-zone sets, as in the paper) |
| Result 1, Fig 2c–d numbers | deterministic vs stochastic classification over 350 × 5 delays | `R3_global`, `R3b_det_vs_stoch`, `R3c_replication` | `results/survey/` | **FULL** for `R3_global` (category shares, run 1 / run 2 table, bootstrap intervals and the threshold sweep identical to the printed output); `R3b`, `R3c` **SMOKE** |
| Result 1, Fig 2a–c | single-parameter-set trajectories and delay scan | notebook cells (M2 single-set scans) | `survey_simulator/…pdf` | **ARCHIVE** |
| Result 2 | structural features added one at a time to one set | notebook cells (M2) | `survey_simulator/…pdf` | **ARCHIVE** |
| Result 3, Fig 3 | two failure routes, knock-outs | `R4_route_share`, `R4_knockouts`, `R4_founders`, `R4_structure` | `results/survey/` | **SMOKE** |
| Result 4, Fig 4, S2 Table | MIC fold and *w* | `R5_w_sweep`, `R5_fine_w`, `R5_robust`, `R5_decision_grid`, `R5_contrasts_regret` | `results/survey/` | **SMOKE** |
| Result 5, Fig 5 | adsorption rate and best delay | `R6_robust`, `R6_phi_test` | `results/survey/` | **SMOKE** |
| Result 6, Table 2, Fig 6 | control-time rule, out of sample | `R6_control_bins`, `R6_rule_test`, `R6_proxy_check` | `results/survey/` | **FULL** for `R6_rule_test` at MIC fold 16 (all six rows and every interval identical to the printed table) and for the proxy check; `R6_control_bins` **SMOKE** |
| Result 6, S3 Table | five other cues | `scripts/audits/audit2_rule_vs_observables.py` | `results/audits/` | **FULL** (all rows identical to S3 Table) |
| Result 7, Table 3 | rule under three added mechanisms | `scripts/audits/audit3_model_form.py`, `audit3b_cue_by_form.py`, `audit3c_load_back_oos.py` | `results/audits/` | **FULL** for `audit3` and `audit3b`, rerun with one MIC fold for every row (this produced the corrected Table 3; see the next section); `audit3c` not rerun |
| Result 7, S4 Table | collateral sensitivity and immunity | `scripts/audits/audit4_immune_collateral.py`, `audit4b_immune_cues.py` | `results/audits/` | **FULL** for `audit4` (tables A–G identical to the archived print); `audit4b` not rerun |
| Result 8 | simulator audit | `scripts/audits/audit1_simulator_audit.py` | `results/audits/` | not rerun at full size |
| Result 13, Table 7, S7 Text/Table | the extinction law rebuilt for Simulator A's rate structure, compared with Simulator A on 350 fresh + 350 original sets at 8 delays | `src/phage_survey/law_A.py`; `scripts/audits/audit5_law_on_simulator_A.py`; `docs/PREREG_law_on_simulator_A.md`; `scripts/make_colab_cell.py` | `results/audits/audit5_summary.json`, `results/audits/audit5_cells.csv` | **FULL** at full size, once, on Google Colab (about 1.3 h on 2 cores), outcome 5 of 6 criteria met on the primary sample (C5 not met), 6 of 6 on the secondary sample. The verdicts and the numbers quoted in the paper (C1-C5, signed error, regret shares) are recomputed from the archived per-cell table by `scripts/check_paper_numbers.py` (**CSV**); C6 is taken from the summary file; the full run was not repeated a second time; criteria and hash fixed in advance; unit tests in `tests/test_law_A.py` |

The seven audit scripts were recovered from the PDF listing of the notebooks (not from a clean source file),
so line wraps were repaired by hand. Each one parses (pyflakes) and every name resolves. `audit4` reproduces its
archived output exactly, which is the only direct evidence that the recovery is faithful; the others are
unverified in that sense.

### Full-size reruns, and what they found

Rerun at full size on 2 cores while building this repository, each compared with the output printed in the
notebooks: `R3_global` (5 min), `R6_rule_test` (10 min), `audit2` (1 min on cached cells), `audit3` and
`audit3b` (25 min), `audit4` (4 min). The other steps were checked by smoke run only.

The comparison found four errors in the first version of the manuscript. All are corrected in the paper and in the
code; none changes a headline conclusion, but one weakens a secondary claim.

1. **MIC fold of the rule test (Table 2).** The manuscript said 8×. The original notebook cell called
   `simulate_batch_w` without `mic_fold_ar`, whose default was 16, so the test ran at 16×. Rerunning the original
   simulator code reproduces the printed 0.38 and 0.30 (fixed 0 h, ×3, w = 1 and 0) at 16× (0.3804, 0.2998) and not at
   8× (0.3936, 0.3428). The packaged driver had first inherited the 8× label; it now uses `MIC_RULE = 16`. Consequence:
   the rule was tested on new parameter sets and new adsorption multipliers but **not** at a new MIC fold, which the
   manuscript had claimed. The paper now says so. The same test at 8× (run it with the environment variable `PHAGE_MIC_RULE=8`; cache files carry the fold in their names, so the two folds do not mix) gives a pooled
   difference of +0.09 (+0.06 to +0.12), reported in the paper as a rerun.
2. **Table 3 mixed two folds.** The three model-form variants were simulated at 8× but the "as specified" row was read
   from cached rule-test cells simulated at 16×. `audit3_model_form.py` now runs every row at 16×. The corrected rule
   minus best fixed delay is +0.08 (as specified), +0.09, +0.01 and +0.02 (the archived mixed table had +0.08, +0.10,
   +0.02, +0.03). The archived variant rows are reproduced exactly at 8× (checked for the burst-boosting variant: 0.734,
   0.638 at 6 h, +0.10 [+0.07, +0.13]). The paper's statement that the rule's advantage "grew" when the drug raised
   burst size is no longer supported and was removed.
3. **"The one cue that kept its advantage in all four forms."** In both the archived and the corrected output,
   1.5 times the control time also keeps an interval above zero in all four forms (+0.06 to +0.07), next to load
   back to inoculum (+0.07 in each). The paper now says two cues.
4. **Table 2 caption** gave the w = 0 pooled interval as +0.05 to +0.12; the printed output and S3 Table give +0.05 to +0.11.

## Simulator B (reference simulator, extinction law, chain): Results 9–12

| Paper | Content | Code | Output / archive | Status |
|---|---|---|---|---|
| Package | `phagetiming` v1.2.2 (package `__version__` 1.0.0): extinction law, simulator, CLI | `simulator_B/src/phagetiming/` | `simulator_B/tests/` | **FULL**: 46 tests pass (about 8 s) |
| Result 9, Table 4 | extinction-law checks | `simulator_B/validation/law_vs_simulation.py`; notebook steps 78–90 | `simulator_B/phage-clearing-chain/notebook-code/` | validation script runs; steps 78–90 are **ARCHIVE** |
| Result 10 | dead zones, spread of the early state | notebook steps 78–90 | `notebook-code/` | **ARCHIVE** |
| Result 11, Tables 5–6, Fig 9 | chain tests N29, N30, N32 | `simulator_B/phage-clearing-chain/code/` (design fingerprints in its README) | `phage-clearing-chain/results/n29,n30,n32` | **CSV**: `scripts/check_paper_numbers.py` recomputes 25 numbers, 25 PASS |
| Result 11, N31 | fourth chain test | `code/run_n31_local.py` | printed summary only | **not checkable**: the per-cell table was not archived |
| Result 12 | two published delay experiments not reproduced | notebook code (retrodiction) | `notebook-code/` | **ARCHIVE** |

Re-running the chain tests from scratch (`run_n29_local.py` and the others) is a multi-hour job on a laptop;
that was not done for this repository. The archived CSVs are the original outputs.

## Figures

Figures 1–10 are in `paper/`. Figs 2–6 were drawn in the original notebooks and came into the manuscript as
images; this repository does **not** contain scripts that redraw them. The numbers they show are produced by
the steps above.

## What is not reproducible here

* Nothing from the laboratory: there is none.
* The Simulator A single-set scans (Results 1–2, Fig 2) exist only as notebook code and printed output.
* The Simulator B notebook-era analyses (steps 78–90, Results 9, 10, 12) exist only as archived code and output.
* The N31 per-cell table.
* The extinction law's link test on Simulator A (Result 13) is reproducible from the files listed above, but it is model against model only; no laboratory data exist. The law did not meet all pre-specified criteria on the fresh sample (C5 not met), and it is pessimistic at early delays. The remaining open check is laboratory validation, which this repository cannot provide.

## Seeds and determinism

All seeds are fixed in the code (`src/phage_survey/drivers.py`; seeds are of the form base + delay). The
simulators draw Poisson numbers from `numpy.random.default_rng`; results are reproducible for a given numpy
version and may differ in the last digits across numpy versions. Pin the versions in `requirements.txt` to
reproduce printed numbers.
