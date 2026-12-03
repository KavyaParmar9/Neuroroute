# NeuroRoute

**Self-optimizing AI inference: every query gets its own computational path.**

Most AI systems send every input through one fixed model. NeuroRoute estimates how hard each query is and
builds a per-query execution plan, choosing which model to run, whether to reason, retrieve, call a tool or
verify, and how much latency/cost budget to spend. It then checks its confidence and escalates or stops.

> Built for **SpectoV National Hackathon 2026 (SNH'26)**, AI track, challenge **SNH-AI-02 · NeuroRoute**.
>
> **Website with results and recorded routing traces: <https://neuroroute-opal.vercel.app/>**

```
Input ─► Complexity Estimator ─► Plan (model/tool graph) ─► Execute ─► Confidence check ─► Escalate │ Stop
```

| Query | Route chosen | Latency |
|---|---|---|
| `What is 17*23?` | calculator tool, no model | ~0 ms |
| Grade-school word problem | gpt-oss-20b (Groq) | ~0.6 s |
| Multiple-choice / medical / legal / financial question | gpt-oss-120b (Groq), the strongest tier | ~0.7 s |
| Question answerable from the document index | retrieval, then gpt-oss-120b reads the passages | ~3 s |
| Any of the above with the cloud off or out of quota | local ladder: qwen3 4B → 8B → 8B + reasoning, verifier for high-risk | ~2-30 s |
| Question about an image | qwen3-vl:4b vision model (text models never see the image) | ~16 s |
| Spoken question (audio file) | whisper speech-to-text, then routed like typed text | +1.7 s |

*(Measured on a laptop with no discrete GPU. Benchmark results below.)*

## Features

- **Complexity estimator**: interpretable features → task type, difficulty, risk, retrieval need, plus a
  learned risk classifier on query embeddings that catches risky questions the keyword list misses.
- **Dynamic plan per query**: tool use, retrieval, model tier, reasoning on/off, verification, budgets.
- **Vision and audio**: an attached image routes to a vision-language model; an audio question is
  transcribed (faster-whisper) and then routed like text, so spoken arithmetic still reaches the calculator.
- **Confidence estimation**: format checks, truncation, hedging, tier prior, cross-family verifier.
- **Automatic escalation**: S → M → L → XL → XXL with budget-aware stopping; if the cloud is unavailable or
  out of quota, the query continues on the local ladder.
- **Cost & latency tracking**: API list prices (logged as shadow cost on Groq's free plan) and *shadow prices* for local models; every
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
| XL | `openai/gpt-oss-20b` | Groq API (free plan) | escalation |
| XXL | `openai/gpt-oss-120b` | Groq API (free plan) | high-risk escalation |
| VS / VL | `qwen3-vl:2b-instruct` / `qwen3-vl:4b-instruct` | local GPU | vision (router uses VL, see results) |
| asr | faster-whisper `small` | CPU | speech-to-text |
| embed | `nomic-embed-text` | local | retrieval |

All local models are free via [Ollama](https://ollama.com). The Groq tiers are optional. Without a key
the router stays local.

## Quickstart

```bash
git clone <your-repo-url> && cd neuroroute
make setup          # venv + dependencies
make models         # pull Ollama models (~18 GB)
cp .env.example .env   # optional: add GROQ_API_KEY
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

**Multimodal.** `make mm` builds the image and audio sets (`python -m bench.multimodal`; needs `espeak-ng`
for the test audio) and runs the vision baselines and the router. All items are held out; design choices
used the separate validation images and spoken dev items (`--split mm-dev`).

**Learned estimator.** `make train-runs` runs fixed:S/M/L on a separate training split
(`data/train.jsonl`, 200 GSM8K-train + 200 MMLU-validation questions) and trains `data/estimator.pkl`.
Then compare on held-out: `python -m bench.run --split heldout --system router:learned --no-cloud`.

System names: `router`, or `fixed:<TIER>[+think][+rag][+verify]`. Runs resume where they stopped, and model
responses are cached in `data/cache.sqlite`, so re-runs cost no time or API budget. Compare systems on the
same `--per-type`.

## Results

**Held-out set:** 185 graded queries never used for tuning (items 11 and up of each type: 40 arithmetic,
40 GSM8K, 40 MMLU, 40 SQuAD, 18 high-risk, 7 small talk; 3 more small-talk items are greetings with no
gold answer). Deterministic decoding (temperature 0, seed 42). Laptop with an Intel Arc iGPU, thermally
throttled.

**Shadow cost** = what the same tokens would cost on a hosted API: OpenRouter's live list on 2026-12-02 for
local tiers (none of the exact local models has a live hosted endpoint, so each tier is priced as the nearest
listed model by size and modality, see `config.yaml`), Groq's list price for the cloud tiers (free plan, so
$0 was actually spent). Hosted small models sit at a price floor, so per-token prices are not ordered by
model size: the 0.6B tier is priced above the 8B one.

![Held-out accuracy vs latency and vs shadow cost](docs/img/frontier.svg)

*(`python -m scripts.plot_frontier` regenerates the chart from the saved runs.)*

**Local models only:**

| System | Accuracy | Mean latency | Median latency | Shadow cost / 1k queries |
|---|---|---|---|---|
| fixed:S (0.6B) | 40.0% | 0.94 s | 0.65 s | $0.0135 |
| fixed:M (4B) | 67.6% | 7.69 s | 2.97 s | $0.0123 |
| fixed:L (8B) | 73.5% | 6.02 s | 2.42 s | $0.0072 |
| fixed:L+rag (8B + retrieval always) | 83.2% | 8.90 s | 5.68 s | $0.0363 |
| fixed:L+think (8B + reasoning always) | 65.4% | 74.20 s | 60.39 s | $0.0513 |
| NeuroRoute (heuristic estimator) | 84.3% | 9.87 s | 3.04 s | $0.0191 |
| **NeuroRoute (learned risk classifier)** | **85.4%** | **11.64 s** | **3.70 s** | **$0.0212** |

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
- The one small-talk miss: asked which language is spoken in Brazil, the 0.6B model answered "Português."
  (the language's own name) instead of "Portuguese".

### With cloud tiers (held-out)

Quality-first routing: arithmetic → calculator, small talk → 0.6B, images → local vision model, everything
else starts in the cloud on Groq's free plan (multiple-choice and high-risk on `gpt-oss-120b`, the rest on
`gpt-oss-20b`; retrieved passages are read by `gpt-oss-120b`). The per-type choice was made on the train and
dev splits (see [docs/progress.md](docs/progress.md), Day 2), then held-out was run once.

| System | Accuracy | Mean latency | Median latency | Shadow cost / 1k queries |
|---|---|---|---|---|
| NeuroRoute, local only (learned risk) | 85.4% | 11.64 s | 3.70 s | $0.0212 |
| **NeuroRoute, cloud allowed (learned risk)** | **89.2%** | **1.07 s** | **0.56 s** | **$0.0585** |

| Task type | Local only | Cloud allowed |
|---|---|---|
| arithmetic | 100% | 100% (calculator) |
| math (GSM8K) | 92.5%, 31.0 s | 95%, 0.6 s |
| multiple choice (MMLU) | 67.5%, 13.8 s | 80%, 0.6 s |
| reading (SQuAD) | 82.5%, 5.4 s | 77.5%, 3.3 s |
| high-risk | 83.3%, 7.9 s | 100%, 0.7 s |
| small talk | 85.7% | 85.7% (same local 0.6B) |

- On this laptop the cloud is both faster and more accurate, so routing to it is a quality *and* latency
  win; the cost is real money on a paid plan (shadow $0.06 per 1k queries at Groq list prices) and the free
  plan's daily quota.
- Reading is the one regression: `gpt-oss` paraphrases ("contact-less ticketing" for "smart ticketing") where
  the gold is an exact span. Not yet tuned (needs a non-held-out SQuAD set).
- The grader now maps typographic characters to ASCII (`gpt-oss` writes non-breaking hyphens) and treats a
  hyphen between letters as a space; re-applied to every saved run, it changed 4 answers, all from cloud runs.
- **Confidence calibration.** Local router: ECE 0.067, AUROC 0.78 (0.71 on model answers, calculator
  excluded): its confidence separates right from wrong answers. Cloud router: ECE 0.063 but AUROC 0.43 on
  model answers: `gpt-oss` on Groq returns no token probabilities, so its confidence is only a per-tier prior,
  right on average but blind to individual answers. A candidate signal, measured on the train split: reasoning
  length. Short reasoning means right 91-98% of the time, the longest quarter 72-86% (AUROC 0.75-0.90 across
  XL/XXL, MCQ/math). Not yet used by the router.
- Still to run (needs the next day's free quota): fixed:XL and fixed:XXL baselines on held-out, the
  strongest fixed pipelines to compare against.

### Multimodal (held-out)

**Images:** 40 ScienceQA test questions that come with an image (diagram, map, chart, photo). The question,
hint and options stay as text, so a text-only model can partly answer without the image; the text-only
baseline measures what the image adds.

| System | Accuracy | Mean latency |
|---|---|---|
| fixed:L, text only (image withheld) | 70.0% | 1.3 s |
| fixed:VS (`qwen3-vl:2b-instruct`) | 85.0% | 12.6 s |
| fixed:VL (`qwen3-vl:4b-instruct`) | 95.0% | 15.8 s |
| **NeuroRoute (image → VL)** | **95.0%** | **15.8 s** |

- Seeing the image adds 25 points over text only.
- **Negative result: a 2B → 4B vision ladder.** Each image costs ~1,100 input tokens and encoding them
  dominates latency, so the 2B model is only ~3 s faster than the 4B. On the 40 validation images, the
  best ladder setting (escalate when the 2B's probability for its answer letter is below 0.95) scored 87.5%
  at 14.8 s; the 4B alone scored 92.5% at 15.9 s. The router therefore sends images straight to the 4B.
  The ladder code stays (escalation on the model's own answer probability, read from Ollama logprobs).

**Audio:** the 95 gradable held-out arithmetic, small-talk, high-risk and GSM8K questions read aloud by
`espeak-ng` (a robotic synthetic voice, harder than a human speaker). The 10 bracketed arithmetic
expressions are left out because spoken without brackets they mean something else.

| Task | Spoken, whisper `base` | Spoken, whisper `small` | Same questions typed | Spoken, `small`, cloud allowed |
|---|---|---|---|---|
| arithmetic (30) | 53.3% | 90.0% | 100% | 90.0% |
| small talk (7) | 57.1% | 71.4% | 85.7% | 71.4% |
| math, GSM8K (40) | 60.0% | 82.5% | 92.5% | 87.5% |
| high-risk (18) | 61.1% | 83.3% | 83.3% | 100% |
| **all (95)** | **57.9%** | **84.2%** | **92.6%** | **89.5%** (2.6 s mean vs 19.4 s local) |

The first three columns are local only. Arithmetic and small talk are unchanged with the cloud on (calculator
and the local 0.6B either way).

- The remaining gap is transcription: `base` heard "butter on a burn" as "murder on a burn" and "306" as
  "3006". The model was chosen on 39 separate spoken dev clips: word error rate `base` 12.1% (0.7 s/clip),
  `small` 7.9% (1.7 s), `large-v3-turbo` 6.9% (6.7 s).
- **Negative result: escalating transcription** from `base` to a larger model when `base` is unsure. To
  catch 9 of its 10 bad dev transcripts, 27 of 39 clips had to be escalated, which is slower than running
  `small` on everything. The escalation is implemented but off (`config.yaml`).
- Spoken arithmetic reaches the calculator: it parses "times", "divided by", "plus", "minus" and thousands
  commas ("3,948").

<details><summary>Dev-set results (55 queries used while tuning)</summary>

Costs in this table are at the earlier placeholder shadow prices (these older runs predate prompt changes,
so they cannot be replayed from the cache at the new prices).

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
│   ├── asr.py           speech-to-text (faster-whisper)
│   └── tools.py         safe calculator
├── bench/               benchmark build, grading, runner
├── scripts/             smoke test, index builder, estimator training, ASR comparison
├── tests/               offline unit tests (no Ollama needed)
├── docs/architecture.md design + hardware notes
├── app.py               Streamlit dashboard
├── config.yaml          tiers, prices, rate limits, budgets
└── Makefile
```

See [docs/architecture.md](docs/architecture.md) for the design and [docs/progress.md](docs/progress.md) for the day-by-day build log.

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
