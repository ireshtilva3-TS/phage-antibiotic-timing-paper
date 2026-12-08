# phagetiming

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24658169.svg)](https://doi.org/10.5281/zenodo.24658169)

**Stochastic and semi-analytic models of phage-antibiotic dosing order and timing.**

When a lytic phage and an antibiotic are combined, *when* the antibiotic is added can decide whether a
bacterial population is eradicated. Added too early, the drug removes the hosts the phage needs to multiply.
Added too late, phage-resistant cells have time to grow. `phagetiming` models this trade-off in a well-mixed
culture and provides:

* a vectorised **tau-leaping simulator** of phage, antibiotic and four host types (wild type, drug-tolerant,
  phage-resistant, double), with growth-dependent phage adsorption, burst size and latent period;
* a **mean-field model** and the phage **take-off** and **control** times;
* a **semi-analytic clearance law** that predicts the probability of eradication without simulation, from
  birth-death (Kendall) lineage survival in the mean-field environment;
* the **dosing window** (lower and upper edge) and a **dosing rule** that picks an antibiotic delay inside it;
* a Latin hypercube **sampler** of the parameter space used in the study.

The model and its assumptions are described in [`docs/MODEL.md`](docs/MODEL.md).

## Installation

Requires Python 3.10 or later. Tested on Linux with the versions in `requirements-tested.txt`; the included GitHub Actions workflow also runs the tests on macOS and Windows.

```bash
pip install .            # numpy and scipy only
pip install ".[fast]"    # adds numba: recommended, the clearance law is much faster with it
pip install ".[test]"    # to run the tests
```

## Quick start

```python
import phagetiming as pt

cond = pt.Condition(kmax=2.5, t_half=3.0, dose_xMIC=3.0, sigma=2.0, g=0.9, hill=2.0,
                    founders=10, vol_mL=10.0, B0_per_mL=1e6, moi=1e-4, mu=1e-8)

rec = pt.window_rule(cond)                 # where is the window, and when to dose?
print(rec.summary())

for r in pt.clearance_law(cond, [0.0, rec.recommended_delay_h, 12.0]):
    print(r.delay_h, r.p_clear)            # predicted probability of clearing

for r in pt.simulate_wells(cond, [0.0, rec.recommended_delay_h, 12.0], wells=100, seed=1):
    print(r.delay_h, r.cleared, r.wells, r.interval())   # stochastic check with a 95% CI
```

Run time: a 72 h simulation of 100 wells takes from seconds to minutes. The clearance law takes seconds per
delay with numba (the first call in a session also compiles the kernels).

## Command line

The same functions are available without writing Python; results are written as CSV.

```bash
phagetiming window --example
phagetiming law --example --delays 0,2,4,8
phagetiming simulate --example --delays 0,4 --wells 100 --seed 1 --out sim.csv
phagetiming window --conditions my_conditions.csv --out windows.csv   # one condition per row
```

Parameters can also be given one by one (`--kmax 2.5 --t-half 3 ...`); `phagetiming <command> --help`
lists them.

## Examples

| Script | What it does |
|---|---|
| `examples/01_quickstart.py` | window, law and simulation for one condition |
| `examples/02_delay_scan.py` | clearing against antibiotic delay, law vs simulation (CSV + figure) |
| `examples/03_parameter_space.py` | window rule over Latin hypercube samples of the parameter space (CSV) |

Set `PHAGETIMING_QUICK=1` to run any example as a few-second smoke test.

## Main functions

| Function | Returns |
|---|---|
| `Condition(...)` | one culture: drug, phage, host and resistance parameters (validated) |
| `sample_conditions(n, seed)` | Latin hypercube sample of the study's parameter space |
| `simulate_wells(cond, delays, wells, seed)` | cleared wells per delay (`ClearanceResult`, with Wilson CI) |
| `tau_leap(P, delay, ...)` | the low-level simulator, final counts per well |
| `trajectory(cond, delay)` | mean-field time course |
| `phage_times(cond)` | phage take-off and control times |
| `clearance_law(cond, delays)` | predicted clearing probability per delay (`LawResult`) |
| `refined_edge(cond)` | upper edge of the dosing window |
| `window_rule(cond)` | window edges and recommended antibiotic delay (`WindowRecommendation`) |

## Reproducibility

* Every stochastic result is determined by its integer seed. `tau_leap` keeps the order of random draws of
  the code used in the study, so the same seed gives the same wells on any machine with the same numpy
  version (numpy's `default_rng`, PCG64).
* `tests/reference_study_code.py` holds the functions as they were used in the study's analysis notebooks.
  `tests/test_regression.py` checks that the package returns identical numbers (simulator arrays equal,
  clearance law to 1e-12, window edges and the parameter sampler exactly).
* `tests/test_theory.py` checks the backward Kendall solver against the closed-form survival of a linear
  birth-death process and other basic properties; `tests/test_api.py` and `tests/test_cli.py` cover
  input validation, determinism, edge cases and the command line. Every option of the simulator is checked
  against the study code.
* `validation/law_vs_simulation.py` compares the clearance law with the stochastic simulator on conditions
  drawn from the parameter space and reports how often the law falls inside the simulator's 95% interval.

```bash
python -m pytest
```

## Pre-registered tests of the closure and exact-tail-law chain

The folder [`phage-clearing-chain/`](phage-clearing-chain/) holds the code, pre-registered design texts, data and results of the tests N29 to N32 reported in the accompanying paper, and the code of the Colab notebook cells they came from. It also holds two post-hoc analyses (a mean-state baseline and a timing of the chain against the simulator) that are not part of the pre-registered tests. It is separate from the `phagetiming` package: the tests ran with the cell files in that folder, not through the package. See its README.

## Limitations

All results are statements about the model; it has not been fitted to or validated against laboratory
data. The phage parameters are those of T4 on *E. coli* K-12. The clearance law can be wrong in narrow bands
of antibiotic delay where the stochastic simulator clears far fewer wells; see
[`docs/MODEL.md`](docs/MODEL.md#known-limitations).

## Citation

If you use this software, please cite it:

> Tilva, I. (2026). *phagetiming: stochastic and semi-analytic models of phage-antibiotic dosing order and
> timing* (Version 1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24658169 (concept DOI, always the latest version; each version also has its own DOI)

Machine-readable metadata are in [`CITATION.cff`](CITATION.cff).

## Licence

MIT; see [`LICENSE`](LICENSE).
