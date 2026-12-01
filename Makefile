PY ?= .venv/bin/python
N ?= 10

.PHONY: setup models data smoke test lint baselines router summary app heldout heldout-think train-runs
setup:            ## create venv and install deps
	python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
models:           ## pull all Ollama models
	for m in qwen3:0.6b qwen3:4b qwen3:4b-instruct qwen3:8b llama3.2:3b nomic-embed-text; do ollama pull $$m; done
data:             ## build benchmark mix + retrieval index
	$(PY) -m bench.datasets --n 50 && $(PY) -m scripts.build_index
smoke:            ## end-to-end check against local Ollama
	$(PY) -m scripts.smoke_test
test:             ## offline unit tests (no Ollama / API needed)
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check .
baselines:        ## fast fixed-pipeline baselines (N items per type)
	for s in fixed:S fixed:M fixed:L fixed:L+rag; do $(PY) -m bench.run --system $$s --per-type $(N); done
router:
	$(PY) -m bench.run --system router --per-type $(N)
summary:
	$(PY) -m bench.run --summary
heldout:          ## held-out evaluation (items 11+ per type, never tuned on) - ~1.5 h
	for s in fixed:S fixed:M fixed:L fixed:L+rag; do $(PY) -m bench.run --split heldout --system $$s; done
	$(PY) -m bench.run --split heldout --system router --no-cloud
	$(PY) -m bench.run --split heldout --summary
heldout-think:    ## reasoning-always baseline on held-out - ~3 h, run overnight
	$(PY) -m bench.run --split heldout --system fixed:L+think
train-runs:       ## fixed:S/M/L on the estimator train split, then train data/estimator.pkl - ~40 min
	for s in fixed:S fixed:M fixed:L; do $(PY) -m bench.run --split train --system $$s; done
	$(PY) -m scripts.train_estimator
app:
	.venv/bin/streamlit run app.py
