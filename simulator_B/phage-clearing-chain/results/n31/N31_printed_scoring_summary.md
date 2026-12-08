# N31 (m = 1/8): scoring as printed by the run

The per-cell result tables of N31 (`step90n31_cells.csv`, `step90n31_criteria.csv`, `step90n31_tails.csv`) were written on a local computer and are not in this release. This file records the scoring the run printed, copied from the author's run record, so that the numbers quoted in the paper can be traced. The cell is `code/step90n31_cell.py` (SHA-256 `c92f9aecd76ae10286b7b2d8a57380adc1c9dcea203144f13914d1d869a19292`); `run_n31_local.py` re-creates the tables (seeds are fixed).

Run: 185.1 min, 30 cells (24 main + 6 control) x 700 wells, 72 h, tau 0.00015625 h, seed block 9990000-9999999. Design fingerprint 88a438b9daee7cfe (matched the registered value); state fingerprint b6d0ce028b626fae. Scored exactly as printed; nothing re-scored.

| Criterion | Stated P | Outcome | Value (limit) |
|---|---|---|---|
| Q0 | 0.80 | PASS | sim5t = sim5; 0 failed tails; 26 informative cells (need 15) |
| S1 | 0.65 | PASS | 24 of 24 main cells have simulated clearing in [0.05, 0.95] |
| S2 | 0.60 | PASS | 6 of 6 controls within 0.10 |
| E1 | 0.50 | PASS | mean abs E = 0.0298 (limit 0.05) |
| E2 | 0.45 | PASS | max abs E = 0.1061 (limit 0.15) |
| E3 | 0.55 | PASS | mean E = -0.0040 (limit 0.03) |
| T1 | 0.60 | PASS | mean abs D = 0.0160 (limit 0.03) |
| T2 | 0.50 | PASS | exactly 3 cells with abs z > 3 (limit 3): cid 25 @3.6 h (control, D -0.053, z -7.8); cid 40 @1.35 h (D -0.087, z -7.0); cid 41 @3.2 h (D -0.023, z -3.7) |
| T3 | 0.60 | PASS | mean within-cell AUC 0.912 over 26 cells (limit 0.75) |

9 of 9 PASS; Brier sum 1.647 against a stated-probability sum of 5.25.

Other printed values: mean abs E by arm: Gaussian 0.0815, log-normal 0.0311, rule C 0.0298; pooled reliability of the per-well tail-law probability over informative cells: predicted 0.590, observed 0.584, Brier 0.0704. Cells with abs E above 0.05: cid 3 @3.85 h (+0.054), cid 11 @1.85 h (-0.066), cid 32 @2.95 h (+0.058), cid 40 @1.35 h (-0.106).

Disclosed before the run: a 3-cell, 30-well smoke test (cid 3 at 3.85 and 4.0 h: chain 0.21 and 0.76, 30 wells 0.53 and 0.77; cid 7 control) and the progress lines and 4 h state fingerprint of the run itself, but no outcome.
