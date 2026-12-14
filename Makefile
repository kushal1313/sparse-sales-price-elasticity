PY ?= python
export PYTHONPATH := $(CURDIR)

.PHONY: install test quick sweep report app api rees46 docker clean

install:            ## install dependencies (CPU torch)
	pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

test:               ## unit tests incl. leakage tests
	$(PY) -m pytest -q tests

quick:              ## ~3 min smoke run of the whole pipeline (writes to artifacts_quick/, full results untouched)
	$(PY) -m elasticity.cli sweep --quick

sweep:              ## full experiment: 5 sparsity levels x 7 models (~45-60 min on a laptop CPU)
	$(PY) -m elasticity.cli sweep

report:             ## figures + RESULTS.md from saved results
	$(PY) -m elasticity.cli report

app:                ## dashboard on http://localhost:8501
	streamlit run app/dashboard.py

api:                ## REST API on http://localhost:8000/docs
	uvicorn api.main:app --host 0.0.0.0 --port 8000

rees46:             ## real-data run, needs data/rees46/2019-Nov.csv
	$(PY) -m elasticity.cli rees46 --csv data/rees46/2019-Nov.csv

docker:
	docker compose up --build

clean:
	rm -rf artifacts/models artifacts/results artifacts/figures artifacts/demo
