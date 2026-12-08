# N29 design v2 (cell built, NOT run) — 3 Dec 2026

**Design fingerprint (printed by the cell): 0ccf501117c23fe4.** Cell file step90n29_cell.py, sha256 prefix 503df2c55f3fb914. This replaces the earlier draft (fingerprint 63bd78c5fb41b764), which was never run.

## What changed from the draft, and why
Building the cell showed that clearing is very steep in delay: a closure-only scan (no reference wells) of the closed-mean clearing at d* ± 0.05 and ± 0.10 h swung between 0 and 1 in most conditions. With only d* ± 0.10 h I could not be sure of enough informative cells. So the design is now 12 conditions x 4 offsets (−0.10, −0.05, +0.05, +0.10 h) = 48 cells, 700 reference wells and 700 draws per arm per cell, and Q0 needs at least 15 of the 48 cells informative. P2 (max |diff| ≤ 0.12) is now over all 48 cells, so I lowered its probability from 0.50 to 0.40.

## Probabilities
Q0 0.80, P1 0.60, P2 0.40, P3 0.65, P4 0.55. All four passing about 0.12.

## What it tests and what it does not
Tests: whether the rule (log-normal draws where Gaussian discards more than 5% of draws, otherwise Gaussian) predicts the clearing level of simulated states at delays it was not built on. Does not test the tail law (reference and draws share it).

## Looks at reference clearing at new delays before the run (disclosed in the cell header)
3-cell smoke test (30 wells: cid 3 at 4.00 h 0.29, 4.20 h 1.00; cid 11 at 1.80 h 0.00); 200-well timing runs (cid 25 3.55 h 0.73, 3.65 h 0.51; cid 41 3.25 h 0.48; cid 44 2.00 h 0.44). Small, and a handful of the 48 cells. Everything from N27 was seen, including the log-normal column; the rule is in-sample at the N27 delays, out of sample at these.

## Cost
Simulation about 20 min, tails about 100,800 at 0.045 s each in my sandbox (about 1.3 h); allow 2–4 h on Colab. Resumable.

## How to run
Colab: run Cell 6-PREP first, then the cell. It needs step45_predictions.csv in the Drive folder, like N27. Files it writes: step90n29_k<k>_c<cid>_run.npz, step90n29_draws.csv, step90n29_cells.csv, step90n29_criteria.csv.
Mac queue: run_n29_local.py sits next to the other runners (copy step90n29_cell.py beside it). Not added to the queue; say so and I will add a line.

Copy the DESIGN FINGERPRINT the cell prints and check it equals 0ccf501117c23fe4 before you read any scoring.
