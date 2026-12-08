# Post-hoc additions to the archive (not pre-registered)

Two analyses were added after the pre-registered tests N29 to N32 had been run and scored. They have no registered criteria, thresholds or stated probabilities, and nothing in N29 to N32 was re-scored or changed because of them. Both use the archived code (`code/cell6prep_sim5.py` and the definitions in `code/step90n30_cell.py`) and are produced by `code/bench_and_scan.py`.

## 1. Mean-state baseline (Part C)

Question: how much does the spread of the 4 h state (the closure and the log-normal draws) add, compared with applying the exact tail law to the single mean-field 4 h state?

Method: for each cell of the archived N30 table (`results/n30/step90n30_cells.csv`), the tail law p = exp(-M) was evaluated at the mean-field 4 h state with no draws. The difference from the simulated clearing fraction is `E_meanstate`; the chain's difference is `E_chain`.

Result file: `results/baseline/baseline_meanstate.csv` (26 cells; columns `cid, delay_h, p_meanstate, p_chain, ybar, informative, E_meanstate, E_chain`). Over the 25 informative cells: mean |E| 0.1287 for the mean-state baseline against 0.0205 for the chain; largest |E| 0.5431; the baseline is closer than the chain in 4 of 25 cells.

## 2. Computing time (Part A)

Question: how long does one clearing probability take with the chain compared with simulating wells?

Method: condition 3 (cid 3), antibiotic delay 4.00 h, volume m = 1, one CPU core, after a warm-up that excludes compilation time. The chain used 1000 log-normal draws. The simulator was timed on 20 wells at each of two steps (tau 0.005 h and the reference 0.00015625 h) and scaled to 700 wells.

Result file: `results/timing/timing_table.csv`. One cell, one machine (a Colab session), not optimised; times scaled from 20 wells are estimates.

The file `timing_table.csv` was transcribed by hand from the table the run printed (the run's own output file was not kept); values are as printed, to six decimals. The column `p` of the two simulator rows is the clearing fraction of the 20 timing wells (0.05 and 0.15) and is not a usable estimate; it is not used in the paper. The run also printed: wells needed for a simulated standard error of 0.005 at p = 0.269: 7859; wells needed to see a clearing probability of 0.001 at all (about 3 cleared wells): 3000. The run used the version of `bench_and_scan.py` before Part C was added; Part A is the same code.
