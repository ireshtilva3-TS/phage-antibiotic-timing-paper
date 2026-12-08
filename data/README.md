# data

The study uses no external or laboratory data. Every input is generated from fixed seeds.

* `parameter_sets_original_350.csv`: the 350 parameter sets of the survey (150 from seed 2026, 200 from seed 77),
  regenerated with `phage_survey.engine.sample_params`. `intermediate_zone` marks the 136 sets with
  3.6 < half_life x log2(A) <= 15 h of exposure above the MIC.
* `parameter_sets_fresh_350.csv`: a fresh independent draw (seed 31415), of which 128 sets are in the
  intermediate zone; used for the out-of-sample test of the control-time rule (Table 2).

Result tables of Simulator B (chain tests N29, N30, N32) are archived in
`simulator_B/phage-clearing-chain/results/`.
