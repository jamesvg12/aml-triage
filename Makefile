# The pipeline as a program (Entry 2, Sessions 5-6). Recipes start with a TAB.
# One version, in one place: pyproject.toml.
VERSION := $(shell python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
IMAGE ?= aml-triage
GIT_SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)
SPLIT ?= forward

.PHONY: install lint test validate gate ci freeze split-random train register champion card show drift mlflow build version

install:
	python3 -m pip install -r requirements.txt
	python3 -m pip install --no-deps -e ".[dev]"
lint:
	ruff check src tests scripts
test:
	pytest -q
validate:
	aml-validate
gate:
	aml-gate --split $(SPLIT)

# The whole pipeline, in order. make stops at the first command that exits non-zero.
ci: lint test validate gate

# Print the holdout start and SHA-256 to paste into config.yaml (once).
freeze:
	aml-gate --fingerprint
# The random split, tracked, for the random-vs-forward comparison.
split-random:
	aml-gate --split random --track

# ---- MLflow (Session 6). Start the server first: make mlflow
mlflow:
	docker compose up -d db mlflow
# Track one run; TRAIN_START=YYYY-MM-DD overrides the training window for this run.
train:
	aml-gate --track $(if $(TRAIN_START),--train-start $(TRAIN_START))
# Track, then register that same run (refused unless it passed the gate on committed code).
register: train
	aml-registry register
# Move the champion: make champion V=2. A rollback is the same command with the older version.
champion:
	aml-registry alias champion $(V)
	aml-registry show
card:
	aml-registry card $(V) docs/model_card.md
show:
	aml-registry show
drift:
	python3 scripts/drift.py --track

build:
	docker build -t $(IMAGE):$(VERSION) -t $(IMAGE):$(VERSION)-$(GIT_SHA) .
version:
	@echo $(VERSION)
