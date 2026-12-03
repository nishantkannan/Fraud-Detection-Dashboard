PY := .venv/bin/python

.PHONY: setup test train quick dashboard build

setup:            ## create the virtualenv and install everything
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	cd dashboard && npm install

test:             ## data and pipeline checks
	$(PY) -m pytest -q

train:            ## full run: writes reports/metrics.json and the dashboard's report
	$(PY) -m fraud_detection.train

quick:            ## smoke test with fewer bootstrap samples
	$(PY) -m fraud_detection.train --quick

dashboard:        ## run the dashboard locally
	cd dashboard && npm run dev

build:            ## static build of the dashboard in dashboard/dist
	cd dashboard && npm run build
