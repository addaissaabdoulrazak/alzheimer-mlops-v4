PYTHON ?= python
OUT ?= mlops-runtime/run-synthetic
TRACKING_URI ?= http://127.0.0.1:5000

.PHONY: test test-private check synthetic experimental import-history stage up down
check:
	$(PYTHON) -m compileall -q mlops alzheimer_gnn/alzheimer_gnn
	docker compose config -q

test:
	$(PYTHON) -m pytest -q tests/mlops alzheimer_gnn/tests -m "not private"

test-private:
	$(PYTHON) -m pytest -q tests/mlops alzheimer_gnn/tests

synthetic:
	$(PYTHON) -m mlops.pipeline --mode synthetique --out "$(OUT)" --tracking-uri "$(TRACKING_URI)"

experimental:
	$(PYTHON) -m mlops.pipeline --mode experimental --out "$(OUT)" --tracking-uri "$(TRACKING_URI)"

import-history:
	$(PYTHON) -m mlops.pipeline --mode import-historique --tracking-uri "$(TRACKING_URI)"

stage:
	$(PYTHON) -m mlops.stage

up:
	docker compose up --build -d

down:
	docker compose down
