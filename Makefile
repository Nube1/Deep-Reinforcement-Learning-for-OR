# Reproduce the two papers.  Experiment identifiers: experiments.yaml
PY ?= python3

.PHONY: paperA paperB pdfA pdfB list

list:
	$(PY) scripts/run_experiment.py

# ---------------- Paper A: tail risk of execution costs
paperA:
	$(PY) scripts/run_experiment.py A1
	$(PY) scripts/run_experiment.py A2
	$(PY) scripts/run_experiment.py A3
	$(PY) scripts/run_experiment.py A4
	$(PY) scripts/make_market_section.py papers/A A
	$(PY) scripts/make_paperA_robustness_section.py papers/A

pdfA:
	mkdir -p papers/A/figures && cp figures/*.pdf papers/A/figures/
	cd papers/A && pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main

# ---------------- Paper B: execution games and learning benchmarks
paperB:
	$(PY) scripts/run_experiment.py B1
	$(PY) scripts/run_experiment.py B3
	$(PY) scripts/run_experiment.py B4
	$(PY) scripts/run_experiment.py B6
	$(PY) scripts/run_experiment.py B7
	$(PY) scripts/make_paperB_learning_section.py papers/B

pdfB:
	mkdir -p papers/B/figures && cp figures/*.pdf papers/B/figures/
	cd papers/B && pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
