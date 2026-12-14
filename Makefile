PYTHON ?= .venv/bin/python
LATEXMK = latexmk -pdf -interaction=nonstopmode -outdir=build

.PHONY: help setup data test notebooks experiments data-understanding feature-selection feature-engineering explainability privacy paper slides guide clean clean-models

help:
	@echo "make setup                create .venv and install the package"
	@echo "make data                 download the TLC trip records into data/"
	@echo "make test                 run the unit tests"
	@echo "make experiments          run all experiments -> artifacts/tables/"
	@echo "make notebooks            re-execute notebooks/ on the saved results"
	@echo "make paper                build the paper -> latex/paper.pdf"
	@echo "make slides               build the slides -> slides/slides.pdf"
	@echo "make guide                build the guide -> docs/guide.pdf (explains the paper in depth)"
	@echo "make clean                remove LaTeX build output"
	@echo "make clean-models         remove cached models (after changing features/parameters)"

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -e ".[test,notebooks]"

data:
	$(PYTHON) scripts/download_data.py

test:
	$(PYTHON) -m pytest -q tests

notebooks:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

experiments: data-understanding feature-selection feature-engineering explainability privacy

data-understanding:
	$(PYTHON) scripts/run_data_understanding.py

feature-selection:
	$(PYTHON) scripts/run_feature_selection.py

feature-engineering:
	$(PYTHON) scripts/run_feature_engineering.py

explainability:
	$(PYTHON) scripts/run_explainability.py

privacy:
	$(PYTHON) scripts/run_privacy.py

paper:
	cd latex && $(LATEXMK) main.tex
	cp latex/build/main.pdf latex/paper.pdf

slides:
	cd slides && $(LATEXMK) slides.tex
	cp slides/build/slides.pdf slides/slides.pdf

guide:
	cd docs && $(LATEXMK) guide.tex
	cp docs/build/guide.pdf docs/guide.pdf

clean:
	rm -rf latex/build slides/build docs/build

clean-models:
	rm -rf artifacts/models
