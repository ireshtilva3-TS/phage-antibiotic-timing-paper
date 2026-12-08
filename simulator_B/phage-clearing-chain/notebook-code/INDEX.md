# Index of the Colab notebook code (Publication improvements.ipynb)

Every code cell of the notebook, in notebook order, as written, joined in `ALL_CELLS.py` under a header line `NOTEBOOK CELL n`; `ALL_OUTPUTS.txt` holds the text printed by each cell when it ran on Colab (images omitted), under the same cell numbers. Cell numbers are positions in the notebook, starting at 0.

Not every cell is a pre-registered test. Exploratory cells were written and run before the criteria of the later tests were fixed; only the cells with a stated design fingerprint (N29 onward in this repository's `design/` folder) are pre-registered in the sense of the paper. Cells 25, 34 and 63 are the same simulator cell (Cell 6-PREP) pasted again at the start of a session.

| Cell | Title (first header line) | Code bytes | Output bytes |
|---|---|---|---|
| 0 | Fit of the model to the published Torres-Barcelo 2014 phage-streptomycin data, model A (published experimental data from a figshare file; exploratory, before the pre-registered tests) | 14918 | 4603 |
| 1 | Cross-validated fit to the same published data, models A and B (exploratory) | 15176 | 4449 |
| 2 | Inspection of the downloaded Torres-Barcelo 2014 data file (exploratory) | 1928 | 6863 |
| 3 | Cross-validated fit to the same published data, model C (exploratory) | 15823 | 3530 |
| 4 | Resistance-removal variants of the fitted model against the published arms (exploratory) | 1377 | 2943 |
| 5 | Cross-validated fit to the same published data, model D (exploratory) | 15883 | 4913 |
| 6 | STEP 20: robustness of the regime map. Step 19's weak-drug map re-run with 3 independent replicate blocks, a FALLING-adsorption arm, a corrected classifier, and | 18949 | 11706 |
| 7 | STEP 78 (Phase 1 of the PLOS Comp Bio plan): IS THE V3.1 CONTROL-TIME RULE THE SAME QUANTITY AS THE LOWER EDGE, AND DOES THE EXTINCTION LAW SAY WHEN THE RULE FA | 21037 | 24247 |
| 8 | STEP 79 (Phase 1, second test): THE BOUNDARY TEST | 15796 | 22708 |
| 9 | STEP 80 (Phase 1, ANALYSIS ONLY, no new simulation): A ONE-PARAMETER WINDOW RULE | 6033 | 2502 |
| 10 | STEP 81 (Phase 1): SEALED TEST OF THE WINDOW RULE | 13808 | 22024 |
| 11 | STEP 82 (Phase 1, closing tests): SEALED TEST OF THE LAW'S BOUNDARY (L) AND OF THE NARROWEST WINDOWS (N) | 17743 | 9568 |
| 12 | STEP 82 (Phase 1, closing tests): SEALED TEST OF THE LAW'S BOUNDARY (L) AND OF THE NARROWEST WINDOWS (N) | 17742 | 26503 |
| 13 | STEP 83 (Phase 1 follow-up): SEALED TEST OF AN EARLIER OFFSET IN THE NARROWEST WINDOWS | 12540 | 11895 |
| 14 | STEP 84 (Phase 3): PLATE-EXPERIMENT POWER, PILOT-FIRST CHECK AND DECISION-RULE ERROR RATES | 14208 | 9984 |
| 15 | STEP 85 (Phase 3): RULE AMENDMENT FOR CENSORED ARMS + INDEPENDENT REPLICATES UNDER PLATE EFFECTS | 13490 | 8471 |
| 16 | STEP 86 (Phase 1 close): SEALED TEST OF THE COMPLETE COMBINED WINDOW RULE | 16458 | 26713 |
| 17 | PHASE 4, STEP A: manifest and archive of all result files (reads files only; no simulation) | 4315 | 126696 |
| 18 | STEP 87A (Stage 1 of the dead-zone programme): READ-ONLY ANALYSIS OF THE STEP 57 PER-WELL RECORDS | 10585 | 4803 |
| 19 | STEP 87B (Stage 0): ARE THE DEAD ZONES REAL OR A TIME-STEP ARTEFACT? (EXPLORATORY, POST HOC, MODEL-INTERNAL, NO REAL DATA) | 6356 | 1920 |
| 20 | STEP 87B (Stage 0), SCORING-ONLY RE-RUN (fixes dtype bug in zdiff; no simulation; criteria unchanged) | 1468 | 511 |
| 21 | STEP 87C (Stage 1b): FULL TRAJECTORIES IN THE DEAD ZONES AND A TEST OF ONE SHARED "CLOCK-OFFSET" CURVE (EXPLORATORY, POST HOC, MODEL-INTERNAL, NO REAL DATA) | 18161 | 4250 |
| 22 | STEP 87D (Stage 1c): READ-ONLY. Is the outcome already determined by the state of the well at 12 h? (EXPLORATORY, POST HOC, SECOND ANALYSIS OF THE STEP 87C DATA | 6257 | 2677 |
| 23 | STEP 88A: tau-dependence of the dead-zone edges + Euler "twin" of the simulator. Deterministic, no random numbers. | 5968 | 1570 |
| 24 | STEP 88B: dead-zone edges at tau = 0.000625 h against the sealed predictions of Step 88A. Exploratory, model-internal. | 4819 | 1643 |
| 25 | Cell 6-PREP (same as cell 63) | 6391 | 130 |
| 26 | STEP 89: IS THE "DEAD ZONE" THE LAW'S MATHEMATICS, ITS DETERMINISTIC ENVIRONMENT, PHAGE NOISE, OR THE TAU-LEAPING STEP? Step 88 certified that in conditions 19  | 35573 | 5937 |
| 27 | Google Drive mount (3 lines) | 60 | 129 |
| 28 | STEP 90: DOES THE DEAD ZONE SCALE WITH VOLUME, AND WHICH SOURCE OF FAILURE CARRIES IT? (tau-leaping sim5, properly scaled volumes) | 11445 | 5047 |
| 29 | STEP 90-N1: WHAT DOES THE LAW SAY FOR THE STEP 90 CELLS, INCLUDING THE WILD-TYPE-ONLY ARMS? (NO SIMULATION: the Step 56 law only; the simulator counts of Step 9 | 16542 | 4209 |
| 30 | STEP 90-N1b: IS THE LAW'S COLLAPSE IN THE WILD-TYPE ARMS REAL OR NUMERICAL, AND WHAT IN THE MEAN-FIELD ENVIRONMENT CAUSES IT? (NO SIMULATION: the Step 56 law on | 14006 | 14790 |
| 31 | STEP 90-N1c: THE BLOOM-CONDITIONED LAW. DOES CORRECTING THE ENVIRONMENT OF THE SENSITIVE SURVIVORS REMOVE THE LAW'S NON-MONOTONICITY AND EXPLAIN THE DEAD ZONES? | 17650 | 5187 |
| 32 | STEP 90-N3: TRAJECTORY ANATOMY OF THE DEAD ZONES. WHEN AND HOW DO THE SIMULATED WELLS CLEAR, AND DOES THE LAW SURVIVE IF EACH WELL IS ALLOWED ITS OWN PHAGE PATH | 39938 | 17964 |
| 33 | STEP 90-N3b: WHEN IS THE WELL-TO-WELL VARIATION OF THE PHAGE PATH CREATED, AND IS IT LEAKAGE? CAUSAL TRUNCATION OF THE PATH-RESOLVED LAW (no new simulation, no  | 20110 | 7824 |
| 34 | Cell 6-PREP (same as cell 63) | 6391 | 130 |
| 35 | STEP 90-N5: COUPLING-CUTOFF INTERVENTION. IN THE CLEAN (WILD-TYPE-ONLY) ARM, WHEN IN TIME DOES THE FEEDBACK BETWEEN THE SURVIVING HOSTS AND THE FREE PHAGE CREAT | 27954 | 10340 |
| 36 | STEP 90-N6: OWN-PATH, SHUFFLED-PATH AND MEDIAN-PATH REPLAY WITH FRESH HOST RANDOMNESS. IS THE EXTRA CLEARING OF THE CLEAN (WILD-TYPE-ONLY) ARM CAUSED BY THE WEL | 33128 | 16352 |
| 37 | STEP 90-N6b: CLEAN REPLICATE OF STEP 90-N6 (own-path, shuffled-path and median-path replay with fresh host randomness) WITH THE INTERPOLATION-OFFSET FAULT FIXED | 38035 | 17994 |
| 38 | STEP 90-N7: A STATE-CONDITIONED LAW. IF EACH WELL IS STARTED, IN THE LAW'S OWN DETERMINISTIC (MEAN-FIELD) HOST-PHAGE EQUATIONS, FROM ITS OWN SIMULATED STATE AT  | 28976 | 7360 |
| 39 | STEP 90-N7b: WHERE DOES THE STATE INFORMATION ENTER? THE N7 STATE-CONDITIONED LAW STARTED FROM EARLIER AND EARLIER STATES (1, 2, 3, 4, 5 AND, AS A REPRODUCTION  | 26969 | 9009 |
| 40 | STEP 90-N8: SEALED HYBRID TEST ON FRESH SIMULATIONS. STOCHASTIC STAGE TO 4 H, THEN THE LAW'S OWN DETERMINISTIC TAIL FROM EACH WELL'S STATE (wild-type arm; 8 new | 40342 | 6727 |
| 41 | STEP 90-N9: ARE THE N8 WELL-LEVEL PREDICTIONS RELIABLE PROBABILITIES? (law only: NO simulation, NO random numbers; reads the stored N8 files) | 15175 | 4251 |
| 42 | STEP 90-N10: DOES THE N9 BIAS SHRINK WITH LATER START? A FRESH-SIMULATION TEST OF THE "RANDOM ENVIRONMENT AFTER THE START" (JENSEN) CANDIDATE (wild-type arm; th | 43832 | 10829 |
| 43 | STEP 90-N11: IS THE N10 BIAS A TAU-LEAPING STEP-SIZE EFFECT? A LAW-ONLY, NO-RANDOM-NUMBER TEST WITH THE EXACT EXTINCTION RECURSION OF THE SIMULATOR'S OWN COUNT  | 36332 | 6379 |
| 44 | STEP 90-N12: IS THE N10 BIAS A STEP-SIZE (TAU-LEAPING) ARTEFACT OF THE SIMULATOR? A FRESH SIMULATION AT TAU 0.00125 h (4 x FINER THAN N10), SCORED WITH THE UNCH | 45507 | 6488 |
| 45 | STEP 90-N13: DOES THE SIMULATED CLEARING IN THE CONDITION-19 DEAD ZONE DEPEND ON THE TAU-LEAPING STEP? A FRESH FOUR-STEP LADDER (tau 0.005, 0.0025, 0.00125, 0.0 | 19311 | 7278 |
| 46 | STEP 90-N14: DOES THE STEP-SIZE EFFECT MOVE THE ZONE EDGES, OR CHANGE THE WHOLE CLEARING CURVE? A DELAY SCAN AT TWO TAU-LEAPING STEPS (0.005 AND 0.00125 h) ACRO | 26399 | 11815 |
| 47 | STEP 90-N15: HAS THE DEAD-ZONE POSITION CONVERGED AS THE TAU-LEAPING STEP IS MADE FINER? A FOUR-STEP LADDER (0.005, 0.0025, 0.00125, 0.000625 h) OF DELAY SCANS  | 28113 | 22378 |
| 48 | STEP 90-N16: DOES THE HYBRID PREDICTOR (SIMULATED 4 h STATE + THE LAW'S DETERMINISTIC TAIL) PLACE THE DEAD ZONE WHERE THE FINE-STEP SIMULATOR PUTS IT? A SCAN OF | 42583 | 10347 |
| 49 | STEP 90-N17 (writes step90n17_table.csv; header comment not in the cell text) | 48301 | 33093 |
| 50 | STEP 90-N18 (writes step90n18_states.csv; header comment not in the cell text) | 54845 | 31695 |
| 51 | STEP 90 N19 PILOT: HOW MANY EVENTS DOES AN EXACT (GILLESPIE) SIMULATION OF THE FIRST 4 h HAVE TO PROCESS? | 12826 | 6266 |
| 52 | STEP 90 N19b: HOW FAST IS THE EXACT (GILLESPIE) SIMULATOR ON THE REAL WELLS? A SPEED BENCHMARK, NOT A TEST | 11674 | 2901 |
| 53 | STEP 90 N19: IS THE tau -> 0 LIMIT OF TAU-LEAPING THE SAME AS THE EXACT (GILLESPIE) PROCESS, FOR THE FIRST 4 h OF CONDITION 19? | 21930 | 10697 |
| 54 | STEP 90 N20 PILOT: HOW MANY EVENTS DOES THE LATE PHASE (4 h -> 72 h) HAVE, AND WHERE DOES IT BECOME SMALL ENOUGH FOR AN EXACT (GILLESPIE) CHECK? | 14661 | 14317 |
| 55 | STEP 90 N20: DOES THE EXACT (GILLESPIE) PROCESS STILL MATCH THE tau -> 0 LIMIT OF TAU-LEAPING AT 8, 12 AND 24 h (CONDITION 19, m 1/8, DELAY 0.98 h), AND WHAT DO | 33044 | 11290 |
| 56 | STEP 90 N21: A CLOSED EARLY-PHASE MODEL OF THE STATE AT 4 h (CONDITION 19, m 1/8, DELAY 0.98 h, WILD-TYPE ARM): MEAN, SPREAD AND THE CLEARING PROBABILITY WITHOU | 32312 | 8369 |
| 57 | STEP 90-N8b: THE SEALED STATE-CONDITIONED HYBRID TEST (N8), REPEATED ON THE FULL ARM (phage-resistant founders, drug-adapted starters, mutation) ON FRESH SIMULA | 39628 | 8088 |
| 58 | STEP 90-N22 = candidate (f), STAGE 1: can a cheap state-to-p MAP reproduce the exact-tail probabilities of N8b? | 21787 | 8407 |
| 59 | STEP 90-N23 = candidate (g) N1d: law v2 against law v1 on the Step 86 random-condition sets (retrodiction, NO new simulation, NO fitted constant) | 22736 | 716 |
| 60 | STEP 90-N23 = candidate (g) N1d: law v2 against law v1 on the Step 86 random-condition sets (retrodiction, NO new simulation, NO fitted constant) | 23502 | 8429 |
| 61 | STEP 90-N24 (writes step90n24_states.csv; header comment not in the cell text) | 31928 | 8446 |
| 62 | STEP 90-N27: condition scan and selection feeding the N29 cells (writes step90n27_*.csv) | 42010 | 36348 |
| 63 | Cell 6-PREP: the simulator sim5 and literature tables, with the original comments. code/cell6prep_sim5.py has the same code without comments and without the final print | 6391 | 130 |
| 64 | STEP 90-N29: pre-registered test, closure and draws vs simulated 4 h states (seeds 9970000-9979999). Also in this repository as code/step90n29_cell.py (identical except one trailing blank line) | 33652 | 23764 |
| 65 | STEP 90-N30: pre-registered test, exact tail law on each simulated well (seeds 9980000-9989999). Also in this repository as code/step90n30_cell.py (identical except one trailing blank line) | 36206 | 21484 |
| 66 | STEP 90-N32: pre-registered whole-chain test at m 1/4 (seeds 10000000-10009999). Also in this repository as code/step90n32_cell.py (byte-identical, SHA-256 05561c9d...) | 41386 | 30064 |
