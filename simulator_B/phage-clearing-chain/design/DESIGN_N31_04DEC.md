# DESIGN N31 (4 Dec 2026): held-out volume test (m = 1/8) of the whole parameter-only chain
Status: FROZEN before any real N31 well was simulated. Cell: step90n31_cell.py, sha256 c92f9aecd76ae10286b7b2d8a57380adc1c9dcea203144f13914d1d869a19292 (40,286 B; not stored in the project for lack of space, it is in kit31 on the Desktop and in chat).
Fingerprints (sandbox build, no simulation): DESIGN 88a438b9daee7cfe3c00f34c32d9cb5ac3b0db63609217ad12918c63cb997e70; criteria text sha256 4a6a56008a5d745074aed7a281cb786a90d65d24f1fef28a56ca2a9565c1b0dd; NK = 30 cells. The run must print DESIGN FINGERPRINT 88a438b9daee7cfe first.
Seeds: block 9990000-9999999 (scan draws 9990000+; simulation 9996000+10k; draws 9997000+10k and +5; smoke 9998000/9998500+10k; Q0 9999990). Next free block >= 10000000.
Run: kit31 on the Mac (queue_n31.sh, resumable), about 3-4 h (~4 min simulation per cell plus ~2 min draws and tails), 30 cells x 700 wells.

## Cell table (blind selection from the no-simulation scan; pC = scan value at 100+100 draws, rule-C arm)
| cid | delay h | kind | p_scan (arm) |
|---|---|---|---|
| 7 | 2.20 | control | 1.000 (A) |
| 12 | 3.25 | control | 0.993 (B) |
| 13 | 2.50 | control | 0.996 (A) |
| 15 | 3.15 | control | 0.962 (A) |
| 25 | 3.60 | control | 0.929 (B) |
| 44 | 2.05 | control | 0.908 (B) |
| 3 | 3.85 | main | 0.364 (B) |
| 3 | 4.00 | main | 0.637 (B) |
| 3 | 4.05 | main | 0.632 (B) |
| 11 | 1.80 | main | 0.173 (A) |
| 11 | 1.85 | main | 0.397 (A) |
| 11 | 1.90 | main | 0.635 (A) |
| 18 | 4.10 | main | 0.830 (A) |
| 18 | 4.15 | main | 0.890 (A) |
| 19 | 0.90 | main | 0.663 (A) |
| 19 | 0.95 | main | 0.294 (A) |
| 19 | 1.00 | main | 0.164 (A) |
| 23 | 3.65 | main | 0.899 (A) |
| 23 | 3.70 | main | 0.573 (A) |
| 23 | 3.75 | main | 0.199 (A) |
| 32 | 2.95 | main | 0.458 (A) |
| 32 | 3.00 | main | 0.354 (A) |
| 32 | 3.05 | main | 0.608 (A) |
| 40 | 1.30 | main | 0.623 (A) |
| 40 | 1.35 | main | 0.818 (A) |
| 40 | 1.40 | main | 0.613 (A) |
| 41 | 3.20 | main | 0.830 (B) |
| 41 | 3.25 | main | 0.732 (B) |
| 41 | 3.30 | main | 0.804 (B) |
| 55 | 0.70 | main | 0.194 (A) |
(24 main, 6 control. Conditions 19 and 41 were simulated before at m 1/8 in STEP 90 / N8 / N8b / N10, so they are not blind on the outcome side; cid 19 delays 0.90-1.00 and cid 41 delays 3.20-3.30 are in the table.)

## Disclosures before the run
- Everything in N8, N8b, N21, N25b, N27, N29, N30 (see the criteria text below).
- Selection scan (predictions only, no simulated well): run in two parts; two slow conditions stalled the closure (budget 120 s per call), so the scan was resumed with a 12 s closure budget per call for the remaining 24 conditions. A condition whose closure exceeded 12 s in the scan would have been left out of selection; the real cell uses the 120 s budget, and the selected cells are all fast.
- Smoke test (3 cells, 30 wells, seeds 9998000/9998500 outside the design; cid 3 delay 3.85 and 4.00 main, cid 7 delay 2.2 control). I SAW these smoke outcomes before the real run: cid 3 d 3.85: p_C 0.208 (arm B; A 0.010, B 0.208), simulated ybar 0.533 (16 of 30 cleared), tail-law pbar 0.522; cid 3 d 4.00: p_C 0.756 (A 0.546), ybar 0.767, pbar 0.668; cid 7 d 2.2: p_C 0.9999, ybar 1.000. With 30 wells the SE is about 0.09, so cid 3 at 3.85 (E = +0.33) is a large but noisy signal that the closure at m 1/8 may under-predict for cid 3. This changes nothing in the cell or criteria (frozen; fingerprint unchanged), and the real run uses 700 wells and different seeds. It does mean my own pass probability for E1/E2/E3 should be read as somewhat lower than the 0.50/0.45/0.55 written before the smoke look; the stated probabilities in the criteria are NOT edited and will be scored as written.
- Smoke code paths: AUC is NaN when fewer than 20 wells in a class (as designed); one RuntimeWarning (covariance not positive semidefinite) in the closure of the control cell, handled by the cell.

## Pre-registered text (verbatim, as printed by the cell)
STEP 90-N31: DOES THE WHOLE PARAMETER-ONLY CHAIN (CLOSURE, DRAWS, EXACT TAIL LAW) PREDICT 72 h CLEARING AT A SMALLER WELL VOLUME (m 1/8) THAT NONE OF N27-N30 TESTED, FOR CELLS CHOSEN FROM THE PREDICTIONS ALONE?
WHY: N27, N29 and N30 all used the full volume (m 1) and the wild-type arm. The dead zone depends strongly on volume (STEP 90: condition 19 clears about 0.2 at m 1/8 where it clears about 0 at m 1; condition 41 clears 0.85 at m 1/8 against 0.21 at m 1), and at a smaller volume the 4 h counts are about 8 times smaller, which is where a Gaussian closure should be weakest. A predictive law has to get this right. Here the cells are not taken from earlier simulated results: the closure picks them (a no-simulation scan, below), so the test is blind on the selection side as well as on the clearing side.
SELECTION (done before any N31 simulation; no simulated well was used; the scan table is saved and its numbers are in the cell): for each of the 56 in-domain conditions of step45_predictions.csv at m 1/8 (volume of every well one eighth of the table value, counts scaled with it), the decision delay d* is the grid delay (0.3 to 4.5 h in 0.3 h steps, then 10 more at 0.05 h around the best) whose closed-mean clearing probability is closest to 0.5 (the N27 rule). At d* and d* -0.10, -0.05, +0.05, +0.10 h the chain prediction p_scan was computed with 100 Gaussian and 100 log-normal draws (rule C: log-normal where more than 5% of raw Gaussian draws have a component <= 0, else Gaussian). MAIN cells: delays with p_scan in [0.10, 0.90], at most 3 per condition (those closest to 0.5), at most 30 cells overall (closest to 0.5 first); the scan found 29 such cells in 9 conditions, 24 are kept after the 3-per-condition rule. CONTROL cells: 6 cells from conditions that have no main cell, each the one delay of its condition with p_scan outside the main band that lies closest to 0.5, the six conditions with the smallest such distance, one cell per condition (they test whether the selection misses clearing the chain called 0 or 1). The cell table (cid, delay, p_scan, kind) is part of the design fingerprint. The 56 conditions and the scan rule are fixed here; nothing was chosen after seeing a simulated outcome.
DESIGN (fixed now). Each cell: 700 wells at m 1/8, wild-type arm, simulated to 72 h with the project's sim5 at tau 0.00015625 (recording twin sim5t: the 4 h state is recorded, the random stream is unchanged), fresh seeds. The chain prediction p_C of a cell is computed from the parameters only (closure to 4 h, 700 Gaussian and 700 log-normal draws, rule C, exact tail law 4-72 h, p = exp(-M); a draw or well with no sensitive cell counts as cleared). Every simulated well's own 4 h state also goes through the exact tail law: p_w; per cell pbar = mean p_w, ybar = mean of the simulated 72 h outcome (1 = no bacterium alive), D = ybar - pbar, SE = sqrt(sum p_w (1 - p_w)) / n, z = D / SE, within-cell AUC where at least 20 cleared and 20 failed wells exist; E = ybar - p_C. Informative cell = p_C (700 draws) in [0.05, 0.95] (defined on the predicted side, from the parameters only), any kind. Wells whose tail solve fails are dropped from that cell and counted.
SCALE: 30 cells x 700 wells x 72 h (about 4 min per cell in my sandbox) plus about 2 min of draws and tails per cell; allow about 3-4 h on the Mac queue, resumable.
WHAT I HAD ALREADY SEEN (disclosed): everything in N8, N8b, N21, N25b, N27, N29 and N30, including the simulated clearing of conditions 19 and 41 at m 1/8, 1/4 and 1 in STEP 90 and N8/N8b/N10 (so conditions 19 and 41 are not blind in this respect, and their d* at m 1/8 may fall near delays already simulated; any such cell is listed in the design document); the m 1 d* values of N27; and the selection scan itself (the closed-mean decision delays and the p_scan values at m 1/8, which are predictions, not outcomes, and which fix the cell table). One check of the closure and tail law at m 1/8 for condition 41 at 3.0 and 3.34 h (closed mean p 1.000 and 0.549; 100-draw mean p 0.983 and 0.665) was run before the scan to time the code, and condition 41 appears in the scan. No N31 well outcome has been seen. A small smoke test (3 cells, 30 wells, seeds outside the design) is run before delivery and what I saw of it is disclosed in the results document.
CRITERIA AND STATED PROBABILITIES (written before any N31 simulation; failures are not re-scored; the thresholds below are fixed and not changed after the results):
  Q0 [0.80] code and data: (i) sim5t equals sim5 at m 1/8 and tau 0.00015625 (6 wells, 0.5 h, condition 41, delay 3.34, seed 9999990) and the 4 h state of a 4 h run equals that of a 5 h run; (ii) all cells have the designed wells, BA = BV = BAV = 0 at 4 h, finite non-negative states, and every well with no bacteria at 4 h is cleared at 72 h; (iii) the closure solved with its mean-field and PSD checks in every cell; (iv) seeds distinct and inside the block 9996000-9999999; (v) at most 2% failed tails; (vi) at least 15 informative cells.
  S1 [0.65] blind selection finds the zone: at least 70% of the main cells have simulated clearing ybar in [0.05, 0.95].
  S2 [0.60] controls: all but at most one of the control cells (at least 4 needed) have |ybar - p_C| <= 0.10.
  E1 [0.50] end-to-end level at the new volume: mean |ybar - p_C| over informative cells <= 0.05 (N29 at m 1: 0.016; N30 at m 1: 0.021).
  E2 [0.45] end-to-end worst cell: max |ybar - p_C| over informative cells <= 0.15 (N29: 0.066; N30: 0.079).
  E3 [0.55] no net bias: |mean of E over informative cells| <= 0.03.
  T1 [0.60] tail law at the new volume: mean |D| over informative cells <= 0.03 (N30 at m 1: 0.011).
  T2 [0.50] at most 3 informative cells have |z| > 3.
  T3 [0.60] per-well information: mean within-cell AUC >= 0.75 over informative cells that qualify (at least 8 such cells are needed, else FAIL).
CORRELATION (stated now): E1, E2 and E3 are largely one event (the size of the closure-and-draw error at small counts); T1, T2 and T3 are largely one event (the size of the tail-law error at m 1/8, where N8b found small negative D in condition 41 at m 1); S1 depends on E1 through the width of the zone; S2 is nearly independent of the rest. The chance that E1 to E3 all pass is about 0.30, that T1 to T3 all pass about 0.35, and that all nine pass about 0.05. Noise alone (700 wells, SE about 0.015 per mid-clearing cell) gives mean |E| of about 0.012.
MEANING FIXED IN ADVANCE: Q0 FAIL -> stop, nothing interpreted. E1 and E3 PASS and S1 PASS -> the parameter-only chain, with cells found by the closure alone, predicts 72 h clearing at m 1/8 within 0.05 on average and without net bias in the wild-type arm: the chain generalises across volume inside this simulator. E1 FAIL with T1 PASS -> the error sits in the closure-and-draw step at small counts (arms A, B and C are reported for each cell); E1 PASS with T1 FAIL -> the tail law degrades at small volume and the end-to-end agreement is partly cancellation; E1 and T1 both FAIL -> the chain does not carry over to m 1/8 and the N27-N30 results are limited to m 1. S1 FAIL -> the closed-mean decision delay or the chain scan does not locate the zone at this volume (list the cells). S2 FAIL -> the chain misses clearing where it predicted 0 or 1 (list the cells, direction of the error). T3 PASS -> the per-well state carries information beyond the cell mean at m 1/8.
LIMITS (stated now): wild-type arm; one new volume (m 1/8); cells chosen by the chain itself, so nothing is said about conditions where the chain predicts 0 or 1 beyond the control cells; both the 4 h states and the 72 h outcomes come from the same tau-leaping simulator at the finest step (a residual first-order step dependence), so a gap between that simulator and the exact process is not tested; the outcome is no bacterium alive at 72 h; no outside data and no wet-lab data; novelty is not tested here.
