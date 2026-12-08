# survey_simulator: archive of the original Colab notebooks

`Simulator_A_notebooks_code_and_outputs.pdf` is a listing of every notebook cell (code) with its printed
output, in run order, as the notebooks were run in Google Colab. It is the primary record of the Simulator A
analyses. It contains the tau-leaping engine, the 350-set parameter draw (seeds 2026 and 77), the fresh
128-set sample (seed 31415), the grids and knock-outs, the control-time rule and cue comparisons, and the
audit scripts.

This is a **listing**, not a library. The packaged, tested version of the engine and of the analysis steps is in
`src/phage_survey/` (the engine is token-identical to notebook cell 72). Where the listing and the package
differ, the package is what the tests exercise; the listing is what produced the printed numbers.

The single-parameter-set scans behind Results 1 and 2 (Fig 2) exist only here.
