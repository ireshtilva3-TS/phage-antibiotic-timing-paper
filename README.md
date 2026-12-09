# phage-antibiotic-timing-paper

Reproducibility repository for

> Iresh Tilva. **When to add the antibiotic after phage: mechanisms, a control-time rule and a calculable
> clearing probability in stochastic models.** Manuscript prepared for submission to *PLOS Computational Biology*.

The paper is computational only. Every result is a property of two stochastic simulators of one
four-type bacterium–phage–antibiotic model. There is **no laboratory data**, and the paper makes no claim
that the results hold in real bacteria or patients. This repository lets a reader rerun, check and reuse
the code behind each number.

## The two simulators

| | Simulator A (survey) | Simulator B (T4 / *E. coli*-type, "sim5") |
|---|---|---|
| Used for | Results 1–8: mechanisms, window, failure routes, MIC fold and *w*, control-time rule, audit | Results 9–12: extinction law, dead zones, clearing chain, two published experiments |
| Model | B, BAR, BVR, BAVR; free phage, Erlang-4 latent stages, decaying Hill-type drug, immune compartment, collateral sensitivity σ | same four types, no immune compartment, T4-type parameters |
| Method | tau-leaping, τ = 0.005 h, R = 16 replicates per set | tau-leaping, τ = 0.00015625 h, 700 wells per cell; exact tail law |
| Parameter sets | 350 draws (seeds 2026 and 77) plus a fresh independent draw (seed 31415) | named scenarios |
| Code here | `src/phage_survey/` (packaged, tested) | `simulator_B/` (the `phagetiming` release v1.2.2; the package's own `__version__` is 1.0.0) and `simulator_B/phage-clearing-chain/` |

**The two simulators are separate implementations of one four-type model, not one pipeline.** The extinction law was rebuilt for Simulator A and tested on its parameter sets as a pre-specified link test (Result 13; criteria in `docs/PREREG_law_on_simulator_A.md`, fixed before the run). On the fresh sample it met 5 of its 6 scored criteria and missed one, the regret criterion C5; on the original sample it met all 6. The test is model against model only; no laboratory data are involved.

## Quick start

```bash
git clone https://github.com/ireshtilva3-TS/phage-antibiotic-timing-paper
cd phage-antibiotic-timing-paper
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . -e "simulator_B[test]"

make test          # ~1 min: engine tests + smoke run of all 17 survey steps + paper-number check
make verify        # ~30 s: Simulator A engine against numbers printed in the original notebooks (12/12 rows)
make check         # recompute the Simulator B numbers in Tables 5, 6 and the text from archived CSVs and the Result 13 link test (54 PASS, 2 not checkable)
```

Tested with Python 3.13, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, numba 0.68.1. Two CPU cores are enough.

## What is in the repository

```
src/phage_survey/        Simulator A engine (engine.py) and the analysis steps behind Results 3-8 (drivers.py)
scripts/run_survey.py    command-line runner for the 17 survey steps (--list, --smoke, --all)
scripts/verify_engine.py reproduces printed notebook numbers (writes results/engine_verification.csv)
scripts/check_paper_numbers.py  recomputes Simulator B numbers quoted in the paper (results/paper_number_check.csv)
scripts/audits/          the seven audit scripts behind Result 8 (recovered from the notebook listing, see docs)
data/                    the 350 + 350 parameter sets as CSV, regenerated from the seeds
simulator_B/             phagetiming release v1.2.2 (extinction law, simulator, CLI, 46 tests) and phage-clearing-chain/
survey_simulator/        PDF listing of the original Colab notebooks with their printed outputs
paper/                   manuscript, Supporting Information, combined PDF, cover letter
tests/                   pytest suite for Simulator A and the paper-number check
docs/REPRODUCIBILITY.md  map from every Result, Table and Figure to its script, runtime and verification status
```

## What is reproducible, and how far

`docs/REPRODUCIBILITY.md` gives the full table. In short:

* **Verified at full size:** the Simulator A engine against 12 printed notebook numbers (including the two Table 2
  anchor cells); `R3_global`; `R6_rule_test` (every Table 2 row and interval); `audit2` (S3 Table); `audit3`/`audit3b`
  (rerun with one MIC fold for every row, which produced the corrected Table 3); `audit4` (all seven printed
  tables identical); the link test of Result 13 (law rebuilt for Simulator A), run once at full size on Google Colab with its summary and per-cell table archived in `results/audits/` and its numbers recomputed by `scripts/check_paper_numbers.py`; the 46 Simulator B tests; 25 Simulator B numbers in Tables 5 and 6 recomputed from archived
  CSVs. See "Full-size reruns, and what they found" in `docs/REPRODUCIBILITY.md`. That rerun also found and
  corrected four errors in the first manuscript draft (MIC fold of the rule test, a mixed-fold Table 3, an
  inaccurate "one cue" sentence, and a caption typo); the files in `paper/` are the corrected ones.
* **Verified by smoke run only:** the remaining survey steps run end to end with a reduced setting, and use
  the same engine code and seeds as the notebooks. Full-size reruns take hours (see runtimes).
* **Archived, not packaged:** Results 9, 10 and 12 were produced in notebook steps 78–90 that are archived
  as code and output in `simulator_B/phage-clearing-chain/notebook-code/`. The N31 per-cell table is not archived.
* **Not reproducible here:** nothing in the paper depends on external data. Figures 2–6 were drawn in the
  original notebooks; the manuscript PDFs in `paper/` contain the final images, and there are no scripts that redraw them.

## Citing

See `CITATION.cff`. This repository is archived at Zenodo; the concept DOI 10.5281/zenodo.24989475 always resolves to the latest release (<https://doi.org/10.5281/zenodo.24989475>), and each release has its own version DOI. Simulator B is archived separately at Zenodo, DOI 10.5281/zenodo.24658169
(<https://github.com/ireshtilva3-TS/phage-timing-model>).

## A note on the word "pre-registered"

Some archived files, notebook outputs and the `simulator_B/` README use the word "pre-registered" for tests whose criteria, thresholds and probabilities were written down, hashed and printed before the simulation was run. In every case this registration was **self-administered**: the hashes were printed in the run output and archived with the code, but the texts were not lodged with an independent registry or timestamping service. The manuscript therefore says "pre-specified". Archived notebook text is kept verbatim and is not edited.

## Licence

MIT. See `LICENSE`.

## Author

Iresh Tilva, independent researcher, Ahmedabad, India. ORCID 0009-0002-6547-9377. ireshtilva3@gmail.com.
An AI assistant (Claude, Anthropic) was used to help draft the literature review and to debug code.
