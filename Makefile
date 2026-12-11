.PHONY: install results figures notebooks test all clean

PYTHON ?= python

install:      ## install the package with notebook and test extras
	$(PYTHON) -m pip install -e ".[dev]"

results:      ## recompute every number (models, situations, strategies) -> data/processed/results.pkl
	$(PYTHON) -m coupon_acceptance.results

figures:      ## render report and slide figures from the cached results
	$(PYTHON) -m coupon_acceptance.plots.report
	$(PYTHON) -m coupon_acceptance.plots.slides

notebooks:    ## re-execute the notebooks in place
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:         ## fast checks on data cleaning and person-grouped splits
	$(PYTHON) -m pytest -q

all: results figures notebooks

clean:
	rm -rf data/processed/*.pkl .pytest_cache
