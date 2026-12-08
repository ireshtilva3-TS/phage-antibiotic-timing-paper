# phage-clearing-chain

Code, pre-registered test designs and result tables for the paper

> Predicting the clearing of phage-and-antibiotic-treated bacterial wells from the model parameters alone: a pre-registered, simulator-internal test of a closure and exact-tail-law chain.

Paper: Tilva I. Predicting phage–antibiotic well clearing from model parameters alone: a pre-registered, simulator-internal test of a moment-closure and exact tail-law chain (submitted to PLOS Computational Biology, 2026). Author: Iresh Tilva (ORCID 0009-0002-6547-9377). Archive: see the Zenodo DOI in CITATION.cff and in the repository's About box.

## What this is

A parameter-only chain that predicts the probability that a small culture is cleared when a phage dose is followed by an antibiotic after a delay:

1. mean-field ODE to 4 h;
2. second-order moment closure of the 4 h state (sensitive cells, infected cells, free phage);
3. Gaussian or log-normal draws from that state (rule C switches to log-normal where more than 5% of Gaussian draws are non-positive);
4. exact tail law p = exp(-M), from Kendall's backward survival equation solved along the mean-field path from each drawn state.

The chain is tested against a tau-leaping simulator of the same equations (`sim5`, in `code/cell6prep_sim5.py`). **All agreement is with a simulator of the same equations. No laboratory data are used.**


This folder sits inside the `phage-timing-model` repository, which also holds the separate `phagetiming` package (`src/phagetiming`). The pre-registered tests here were run with the cell files in `code/` (simulator `sim5` from `cell6prep_sim5.py`), not through the package. The closure (N21), the Gaussian / log-normal draws with rule C and the test cells exist only in this folder.

## Layout

| Folder | Contents |
|---|---|
| `code/` | `cell6prep_sim5.py` (simulator and literature tables, run first); `step90n29_cell.py` … `step90n32_cell.py` (the pre-registered test cells, unchanged from the versions that ran); `run_n29/30/31/32_local.py` (runners); `setup_env.sh`; `bench_and_scan.py` (post-hoc timing and mean-state baseline, not a registered test) |
| `data/` | `step45_predictions.csv`: the 60 Latin-hypercube conditions (seed 4500) used by every test |
| `design/` | Pre-registration texts for N29, N30, N31, N32 (criteria, thresholds, stated probabilities, fingerprints); `NOTE_posthoc_baseline_and_timing.md` (describes the two post-hoc analyses, which are not registered) |
| `notebook-code/` | All Colab notebook code cells in order, with printed output, and an index |
| `results/` | Per-cell and per-criterion tables for N29, N30 (with per-well tails) and N32 (cells, criteria, per-well tails); the printed scoring of N31; `baseline/baseline_meanstate.csv` and `timing/timing_table.csv` (post-hoc, see below) |
| `CHECKSUMS.sha256` | SHA-256 of every file in this repository |

## Requirements

Python 3.9+ with `numpy`, `pandas`, `scipy`, `numba` (`pip install -r requirements.txt`, or `./code/setup_env.sh` to make a local virtual environment in `.venv`).

## Running

Local (no Colab, no Google Drive), from `code/`:

```
python3 run_n30_local.py --smoke   # about 7 minutes, 3 cells x 30 wells, results not meaningful
python3 run_n30_local.py           # about 2-3 h; resumable: run again after any interruption
python3 run_n31_local.py           # about 3-4 h; resumable
python3 run_n32_local.py           # about 4-6 h; resumable
python3 run_n29_local.py
```

Outputs go to `runs/`. In Colab, run `cell6prep_sim5.py` first in the same session, put `step45_predictions.csv` in the output folder, and then paste the test cell.

Every cell prints its design fingerprint before any simulated well is read. A correct run of N30 prints a fingerprint starting `b895ba42deb6fd65`; N31 starts `88a438b9daee7cfe`; N29 starts `0ccf501117c23fe4`; N32 starts `b9fc891d1b8e308f`. Runs use the seed blocks below, so results are reproducible.

## Tests and seed blocks

| Test | Question | Volume m | Seeds | Cell file SHA-256 (first 16) |
|---|---|---|---|---|
| N29 | Closure and draws against states from simulated wells | 1 | 9970000-9979999 | 503df2c55f3fb914 |
| N30 | Tail law applied to each simulated well; whole chain | 1 | 9980000-9989999 | b4b884af37544090 |
| N31 | Whole chain, blind to outcomes | 1/8 | 9990000-9999999 | c92f9aecd76ae102 |
| N32 | Whole chain, blind to outcomes | 1/4 | 10000000-10009999 | 05561c9d6b55298f |

## Pre-registration

For every test the cell list, criteria, thresholds, the author's stated probability that each criterion would pass, and a SHA-256 fingerprint of the design were fixed before any simulated well was read. Failed criteria were not re-scored. See `design/`.

## Notebook code

`notebook-code/` holds every code cell of the Colab notebook the work was run in (`ALL_CELLS.py`, one section per cell), the text each cell printed (`ALL_OUTPUTS.txt`) and `INDEX.md`, which lists the cells. Cells 0 to 5 are earlier, exploratory fits of the model to published experimental data (Torres-Barcelo 2014); they are not part of the pre-registered tests and are not used by the paper's chain. Cells 6 to 60 are the exploratory and development steps (including the closure, N21, in cell 56). Cells 64, 65 and 66 are the cells of N29, N30 and N32 as they ran on Colab; `code/` holds the same code; the N29 and N30 files there end with one extra blank line, and N32 is byte-identical.

## Known gaps in this release

- N31 per-cell result tables (`step90n31_cells.csv`, `_criteria.csv`, `_tails.csv`) are not included: they were written on a local computer and could not be recovered. `results/n31/N31_printed_scoring_summary.md` gives the scoring as printed. Running `code/run_n31_local.py` regenerates the tables (seeds are fixed).
- The N32 scoring table printed by its cell listed the N31 stated probabilities instead of the N32 ones registered in the design text. Thresholds were identical and no outcome changed. The Brier sum was recomputed with the registered probabilities.
- The runners `run_n29/30/31/32_local.py` are conveniences for running without Colab; the test cells themselves are unmodified.
- `code/cell6prep_sim5.py` is the simulator cell without comments; the notebook copy (`notebook-code/ALL_CELLS.py`, cell 63) has the same code plus comments and a final print line.

## Post-hoc additions (not pre-registered)

Added in version 1.2.2, after all four tests were scored: a mean-state baseline (the tail law applied to the single mean-field 4 h state, without the closure or draws) for the 26 cells of N30, and a timing of the chain against the simulator for one cell. Both come from `code/bench_and_scan.py`, which loads the archived definitions and does not run the tests. They have no registered criteria and no result was re-scored because of them. Method and numbers are in `design/NOTE_posthoc_baseline_and_timing.md`; data in `results/baseline/` and `results/timing/`. `results/timing/timing_table.csv` was transcribed from the printed output of the run (see the note). Reproduce from the repository root with `python phage-clearing-chain/code/bench_and_scan.py` (writes to `bench_out/`; timings depend on the machine).

## Licence

MIT, see `LICENSE`.
