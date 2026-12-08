# Targets assume the environment of requirements.txt and `pip install -e . -e "simulator_B[test]"`.
PY ?= python3
export PHAGE_CACHE ?= $(CURDIR)/phage_cache

.PHONY: test test-slow test-B verify check smoke survey audits clean

test:          ## engine tests, smoke run of all 17 survey steps, paper-number check (~1 min)
	$(PY) -m pytest -q

test-slow:     ## adds the full 350-set row (~3 min)
	$(PY) -m pytest -q --runslow

test-B:        ## Simulator B (phagetiming) test suite, 46 tests
	cd simulator_B && PYTHONPATH=src $(PY) -m pytest -q

verify:        ## Simulator A engine against numbers printed in the original notebooks (~30 s)
	$(PY) scripts/verify_engine.py

check:         ## recompute Simulator B numbers quoted in Tables 5-6 and text from archived CSVs
	$(PY) scripts/check_paper_numbers.py

smoke:         ## wiring test of every survey step with 2 replicates, 3 h, 6 sets
	$(PY) scripts/run_survey.py --smoke --all

survey:        ## FULL survey, all steps in paper order (many hours on 2 cores)
	$(PY) scripts/run_survey.py --all

audits:        ## the Result 8 audit scripts, e.g. make audits (hours); run singly: python scripts/audits/audit4_immune_collateral.py
	for f in scripts/audits/audit*.py; do echo "== $$f"; $(PY) $$f; done

clean:
	rm -rf phage_cache results/survey results/survey_smoke .pytest_cache
