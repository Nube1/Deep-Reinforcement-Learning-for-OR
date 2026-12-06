# Reproduce the two papers.  Experiment identifiers: experiments.yaml
#
#   make pdfA / make pdfB        build the papers from the committed results
#   make paperA / make paperB    regenerate the generated sections and fast results
#   make paperA-full             rerun A2-A4 as well (needs raw bars in data/, see README)
#   make test                    run the tests
#   make supp                    build the anonymous supplementary material of both papers (after pdfA, pdfB)
PY ?= python3

.PHONY: list test paperA paperA-full paperB pdfA pdfB supp

list:
	$(PY) scripts/run_experiment.py

test:
	$(PY) -m pytest -q tests

# ---------------- Paper A: tail risk of execution costs
paperA:
	$(PY) scripts/run_experiment.py A1
	$(PY) scripts/paperA_robustness.py
	$(PY) scripts/make_market_section.py papers/A A
	$(PY) scripts/make_paperA_robustness_section.py papers/A

paperA-full:
	$(PY) scripts/run_experiment.py A2
	$(PY) scripts/run_experiment.py A3
	$(PY) scripts/run_experiment.py A4
	$(MAKE) paperA

pdfA:
	mkdir -p papers/A/figures && cp figures/*.pdf papers/A/figures/
	cd papers/A && pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main

# ---------------- Paper B: execution games and learning benchmarks
paperB:
	$(PY) scripts/run_experiment.py B1
	$(PY) scripts/run_experiment.py B6
	$(PY) scripts/run_experiment.py B7
	$(PY) scripts/make_paperB_learning_section.py papers/B

supp:
	$(PY) scripts/make_supplements.py
	mkdir -p papers/A/figures/long papers/B/figures/long && cp figures/*.pdf papers/A/figures/ && cp figures/*.pdf papers/B/figures/ && cp figures/long/*.pdf papers/A/figures/long/ && cp figures/long/*.pdf papers/B/figures/long/
	cd papers/A && pdflatex -interaction=nonstopmode supplement && pdflatex -interaction=nonstopmode supplement
	cd papers/B && pdflatex -interaction=nonstopmode supplement && pdflatex -interaction=nonstopmode supplement

pdfB:
	mkdir -p papers/B/figures && cp figures/*.pdf papers/B/figures/
	cd papers/B && pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
