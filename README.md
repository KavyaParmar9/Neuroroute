# NeuroRoute

**Self-optimizing AI inference: every query gets its own computational path.**

Most AI systems send every input through one fixed model. NeuroRoute estimates how hard each query is and
builds a per-query execution plan, choosing which model to run, whether to reason, retrieve, call a tool or
verify, and how much latency/cost budget to spend. It then checks its confidence and escalates or stops.

> Built for **SpectoV National Hackathon 2026 (SNH'26)**, AI track, challenge **SNH-AI-02 · NeuroRoute**.

```
Input ─► Complexity Estimator ─► Plan (model/tool graph) ─► Execute ─► Confidence check ─► Escalate │ Stop
```

| Query | Route chosen | Latency |
|---|---|---|
| `What is 17*23?` | calculator tool, no model | ~0 ms |
| `What is the capital of Japan?` | qwen3:0.6b (CPU) | 0.3 s |
| Grade-school word problem | qwen3:4b-instruct, escalates with reasoning if unsure | ~8 s |
| Medical / legal / financial question | qwen3:8b + independent verifier, may escalate to DeepSeek | longer, verified |

*(Measured on a laptop with no discrete GPU. Benchmark results below.)*

## Features

- **Complexity estimator**: interpretable features → task type, difficulty, risk, retrieval need; a learned
  version predicts the cheapest tier likely to answer correctly.
- **Dynamic plan per query**: tool use, retrieval, model tier, reasoning on/off, verification, budgets.
- **Confidence estimation**: format checks, truncation, hedging, tier prior, cross-family verifier.
- **Automatic escalation**: S → M → L → XL → XXL with budget-aware stopping.
- **Cost & latency tracking**: real API prices (peak/off-peak) and *shadow prices* for local models; every
  call logged with latency, tokens, cost and CPU temperature.
- **Benchmark vs. fixed pipelines**: GSM8K, MMLU, SQuAD, arithmetic, small talk and high-risk questions,
  auto-graded, cached and resumable.
- **Dashboard**: live routing trace and cost/latency/accuracy plots (Streamlit).

## Model tiers

| Tier | Model | Runs on | Role |
|---|---|---|---|
| tool | Python calculator | CPU | pure arithmetic |
| S | `qwen3:0.6b` | CPU | small talk, short facts |
| M | `qwen3:4b-instruct` / `qwen3:4b` (reasoning) | local GPU/CPU | moderate questions, RAG |
| L | `qwen3:8b` | local GPU/CPU | hard reasoning |
| V | `llama3.2:3b` | local GPU/CPU | verifier (different model family) |
| XL | `deepseek-flash` | DeepSeek API | escalation |
| XXL | `deepseek-v4-pro` | DeepSeek API | high-risk escalation |
| embed | `nomic-embed-text` | local | retrieval |

All local models are free via [Ollama](https://ollama.com). The DeepSeek tiers are optional. Without a key
the router stays local.

## Quickstart

```bash
git clone <your-repo-url> && cd neuroroute
make setup          # venv + dependencies
make models         # pull Ollama models (~13 GB)
cp .env.example .env   # optional: add DEEPSEEK_API_KEY
make data           # build benchmark + retrieval index
make smoke          # end-to-end check
make app            # dashboard at http://localhost:8501
```

<details><summary>Without make</summary>

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
source .venv/bin/activate
python -m bench.datasets --n 50 && python -m scripts.build_index
python -m scripts.smoke_test
streamlit run app.py
```
</details>

## Benchmarking

```bash
python -m bench.run --system fixed:S --per-type 10      # fixed pipeline baselines
python -m bench.run --system fixed:L+rag --per-type 10
python -m bench.run --system fixed:L+think --per-type 10
python -m bench.run --system router --per-type 10       # NeuroRoute
python -m bench.run --summary                           # comparison table
```

**Held-out evaluation.** Items 1–10 of each type are the *dev* set used while tuning. Everything after
that is held out and gives the reported results:

```bash
make heldout          # all fast systems on the held-out split (~1.5 h)
make heldout-think    # reasoning-always baseline (~3 h)
python -m bench.run --split heldout --summary
```

System names: `router`, or `fixed:<TIER>[+think][+rag][+verify]`. Runs resume where they stopped, and model
responses are cached in `data/cache.sqlite`, so re-runs cost no time or API budget. Compare systems on the
same `--per-type`.

## Results

**Preliminary (Dec 1):** 55 graded queries (10 per type: arithmetic, GSM8K, MMLU, SQuAD, plus small talk
and high-risk), deterministic decoding (temperature 0, seed 42), local models only. Laptop with Intel Arc
iGPU, thermally throttled. Cost uses placeholder shadow prices.

| System | Accuracy | Mean latency | Median latency | Shadow cost / 1k queries |
|---|---|---|---|---|
| fixed:S (0.6B) | 38.2% | 0.96 s | 0.62 s | $0.0035 |
| fixed:M (4B) | 69.1% | 8.30 s | 2.04 s | $0.0172 |
| fixed:L (8B) | 74.5% | 5.84 s | 2.15 s | $0.0192 |
| fixed:L+rag (8B + retrieval always) | 80.0% | 8.78 s | 5.35 s | $0.0736 |
| fixed:L+think (8B + reasoning always) | 74.5% | 64.44 s | 50.71 s | $0.1638 |
| **NeuroRoute** | **90.9%** | **6.99 s** | **3.80 s** | **$0.0250** |

| Task type | fixed:L | fixed:L+rag | fixed:L+think | NeuroRoute |
|---|---|---|---|---|
| arithmetic | 100% | 80% | 90% (96 s) | 100% (calculator, 0 s) |
| math (GSM8K) | 90% | 90% | 100% (83 s) | 100% |
| multiple choice (MMLU) | 60% | 60% | 60% | 70% |
| reading (SQuAD) | 10% | 90% | 10% | 80% |
| high-risk | 100% | 62.5% | 100% | 100% |

Reasoning on every query costs 9.2x NeuroRoute's mean latency for lower accuracy (74.5% vs 90.9%): it spends
~96 s on arithmetic the calculator answers instantly. Retrieving on every query helps reading questions but distracts the model elsewhere (high-risk 62.5%,
arithmetic 80%). NeuroRoute's retrieval probe searches only when the best passage scores high enough, and passages are read
by the 8B model.
Reasoning is its own escalation step (4B → 8B → 8B + reasoning → cloud), and two models agreeing on an
answer counts as confidence. The hardest GSM8K item now resolves on 8B without reasoning (103 s, was 174 s).
These numbers come from the set used during development. Final
numbers will come from a held-out set.

## Project structure

```
neuroroute/
├── neuroroute/          core library
│   ├── complexity.py    complexity estimator (heuristic + learned)
│   ├── planner.py       per-query execution plan, fixed baselines
│   ├── router.py        execute → confidence → escalate/stop, execution trace
│   ├── confidence.py    confidence signals + verifier
│   ├── clients.py       Ollama + DeepSeek client (cache, rate limit, cost)
│   ├── infra.py         config, SQLite store, rate limiter, pricing, telemetry
│   ├── retrieval.py     dense retrieval
│   └── tools.py         safe calculator
├── bench/               benchmark build, grading, runner
├── scripts/             smoke test, index builder
├── tests/               offline unit tests (no Ollama needed)
├── docs/architecture.md design + hardware notes
├── app.py               Streamlit dashboard
├── config.yaml          tiers, prices, rate limits, budgets
└── Makefile
```

See [docs/architecture.md](docs/architecture.md) for the design.

## Configuration

All tiers, prices, rate limits and spend caps live in [`config.yaml`](config.yaml). The DeepSeek tier has a
hard spend cap (`max_spend_usd`, default $5) and a daily call cap. Calls past either are refused.

## Development

```bash
make test    # offline unit tests
make lint    # ruff
```

## License

[MIT](LICENSE)
