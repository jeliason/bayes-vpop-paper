PY ?= .venv/bin/python
export MPLCONFIGDIR ?= /tmp/bayes-vpop-matplotlib

.PHONY: check-pdac-inputs test paper-results paper-macros check-paper-sync paper-pdf supporting-pdf check-paper-ready test-paper
.PHONY: chase-response-pdf

# All four figures and all numerical macros share the same artifact snapshot.
paper-results:
	$(PY) -m tools.compare_small_samplers
	$(PY) -m tools.build_manuscript_results --figures

paper-macros:
	$(PY) -m tools.build_manuscript_results

check-paper-sync:
	$(PY) -m tools.build_manuscript_results --check

supporting-pdf: check-paper-sync
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error supporting.tex

paper-pdf: supporting-pdf
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

chase-response-pdf: paper-pdf
	cd notes && latexmk -pdf -interaction=nonstopmode -halt-on-error chase_response.tex

check-paper-ready: check-pdac-inputs check-paper-sync
	$(PY) -m tools.build_manuscript_results --check --ready

test-paper:
	$(PY) -m unittest discover -s tests -p 'test_manuscript_results.py'

test:
	$(PY) -m unittest discover -s tests
	$(PY) -m unittest discover -s ../bayes-vpop/tests

check-pdac-inputs:
	$(PY) -m tools.pdac_bundle check --profile inputs

# The PDAC bundle is separate from the synthetic-benchmark artifact release.
.PHONY: check-pdac-release pdac-fit
check-pdac-release:
	$(PY) -m tools.pdac_bundle check --profile all

pdac-fit: check-pdac-inputs
	$(PY) model_reduced.py
