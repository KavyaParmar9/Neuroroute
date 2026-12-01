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

- **Complexity estimator**: interpretable features → task type, difficulty, risk, retrieval need, plus a
  learned risk classifier on query embeddings that catches risky questions the keyword list misses.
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

**Learned estimator.** `make train-runs` runs fixed:S/M/L on a separate training split
(`data/train.jsonl`, 200 GSM8K-train + 200 MMLU-validation questions) and trains `data/estimator.pkl`.
Then compare on held-out: `python -m bench.run --split heldout --system router:learned --no-cloud`.

System names: `router`, or `fixed:<TIER>[+think][+rag][+verify]`. Runs resume where they stopped, and model
responses are cached in `data/cache.sqlite`, so re-runs cost no time or API budget. Compare systems on the
same `--per-type`.

## Results

**Held-out set:** 185 graded queries never used for tuning (items 11 and up of each type: 40 arithmetic,
40 GSM8K, 40 MMLU, 40 SQuAD, 18 high-risk, 7 small talk; 3 more small-talk items are greetings with no
gold answer). Deterministic decoding (temperature 0, seed 42), local models only. Laptop with an Intel
Arc iGPU, thermally throttled. Costs use placeholder shadow prices.

| System | Accuracy | Mean latency | Median latency | Shadow cost / 1k queries |
|---|---|---|---|---|
| fixed:S (0.6B) | 40.0% | 0.94 s | 0.65 s | $0.0034 |
| fixed:M (4B) | 67.6% | 7.69 s | 2.97 s | $0.0167 |
| fixed:L (8B) | 73.5% | 6.02 s | 2.42 s | $0.0203 |
| fixed:L+rag (8B + retrieval always) | 83.2% | 8.90 s | 5.68 s | $0.0778 |
| fixed:L+think (8B + reasoning always) | 65.4% | 74.20 s | 60.39 s | $0.1862 |
| NeuroRoute (heuristic estimator) | 84.3% | 9.87 s | 3.09 s | $0.0375 |
| **NeuroRoute (learned risk classifier)** | **85.4%** | **11.63 s** | **3.68 s** | **$0.0424** |

| Task type | fixed:L | fixed:L+rag | fixed:L+think | NeuroRoute (heuristic) | NeuroRoute (learned risk) |
|---|---|---|---|---|---|
| arithmetic | 100% | 92.5% | 87.5% | 100% (calculator, 0 s) | 100% |
| math (GSM8K) | 92.5% | 90% | 82.5% | 92.5% | 92.5% |
| multiple choice (MMLU) | 70% | 67.5% | 60% | 67.5% | 67.5% |
| reading (SQuAD) | 17.5% | 90% | 15% | 82.5% | 82.5% |
| high-risk | 94.4% | 61.1% | 88.9% | 72.2% | 83.3% |
| small talk | 100% | 100% | 100% | 85.7% | 85.7% |

What this shows:

- NeuroRoute has the highest accuracy (numbers here are for the heuristic version), at half the cost of retrieving on every query and 7.5x less mean
  latency than reasoning on every query.
- Reasoning on every query is the worst local system (65.4%). With a 1,024-token reasoning cap, 20 of 188
  answers came back empty because the model was still reasoning when the cap hit.
- Retrieving on every query helps reading questions but hurts high-risk ones (61.1%). NeuroRoute's
  retrieval probe gets most of the reading gain (82.5%) without that loss.
- **High-risk detection was the main weakness.** The risk keywords were tuned on the dev set and catch only
  6 of the 18 held-out high-risk questions. Most of the rest (11 of 12) go to the 0.6B model, which gets 4
  of them wrong (CPR depth, burns, age of majority, PAN length). The fifth error is an ibuprofen dose the 8B
  model got wrong.
- **Learned risk classifier.** Logistic regression on `nomic-embed-text` embeddings, trained on 2,616
  questions labelled by MMLU subject (medicine / law / accounting = risky; MMLU validation and dev splits,
  GSM8K and SQuAD train), so no benchmark question is used. Its threshold (0.5) was fixed before evaluation.
  It raises held-out risk detection from 6/18 to 12/18 and high-risk accuracy from 72.2% to 83.3% (CPR depth
  and burns now go to the 8B model with a verifier). The cost: it also flags 42% of MMLU questions (many are
  genuinely medicine or law), which doubles MMLU latency (6.8 s → 13.8 s) for the same accuracy.
  Still missed: India-specific legal and finance facts (age of majority, PAN length).
- **Negative result: learned start tier.** A classifier predicting the cheapest tier that answers correctly
  (labels from fixed:S/M/L runs on 420 GSM8K-train, MMLU-validation and dev questions) did not beat always
  guessing the most common tier: 35% vs 41% cross-validated, with surface features or with embeddings.
  Even "is 0.6B enough?" scored AUC 0.48 on an early 120-question check. Whether a small model gets a
  question right is not predictable from the question text here, so the router keeps the heuristic start
  tier and relies on escalation. The training script only saves a tier model that beats that baseline.
- The one small-talk miss is a grading artefact: the router answered "Português." and the grader expects
  "portuguese".

<details><summary>Dev-set results (55 queries used while tuning)</summary>

| System | Accuracy | Mean latency | Median latency | Shadow cost / 1k queries |
|---|---|---|---|---|
| fixed:S | 38.2% | 0.96 s | 0.62 s | $0.0035 |
| fixed:M | 69.1% | 8.30 s | 2.04 s | $0.0172 |
| fixed:L | 74.5% | 5.84 s | 2.15 s | $0.0192 |
| fixed:L+rag | 80.0% | 8.78 s | 5.35 s | $0.0736 |
| fixed:L+think | 74.5% | 64.44 s | 50.71 s | $0.1638 |
| NeuroRoute | 90.9% | 6.99 s | 3.80 s | $0.0250 |

The drop from 90.9% to 84.3% on held-out data is mostly the high-risk gap above.
</details>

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
