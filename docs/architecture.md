# NeuroRoute architecture

## Request lifecycle

```mermaid
flowchart LR
    Q[Query] --> CE[Complexity estimator<br/>features → task type, difficulty, risk]
    CE --> P[Planner<br/>tool? retrieval? tier? think? verify? budget]
    P -->|pure arithmetic| T[Calculator tool]
    P -->|knowledge lookup| R[Retriever<br/>nomic-embed-text]
    R --> G
    P --> G[Generate on tier S/M/L/XL/XXL<br/>cloud allowed: start on XL/XXL]
    G -->|cloud unavailable / out of quota| F[Local ladder M → L → L+think]
    F --> C
    G --> C{Confidence ≥ threshold?}
    C -->|high-risk| V[Verifier<br/>llama3.2:3b]
    V --> C
    C -->|yes| A[Answer + trace]
    C -->|no, budget left| E[Escalate to next tier<br/>enable reasoning for math/risk]
    E --> G
    C -->|no budget / max tier| A
    T --> A
```

## Modules

| Module | Responsibility |
|---|---|
| `neuroroute/complexity.py` | Feature extraction (length, number density, math/lookup/risk/code cues, MCQ format). `HeuristicEstimator` (v0) and `LearnedEstimator`: an embedding risk classifier on top of the heuristics (trained by `scripts/train_estimator.py`). A tier classifier is trained too but saved only if it beats the majority class; it currently does not. |
| `neuroroute/planner.py` | Converts an estimate into a `Plan`: tool, retrieval, starting tier (quality-first: hard types start on the Groq tiers when the cloud is allowed; the local ladder otherwise), reasoning on/off, verification, escalation ceiling, latency/cost budget, confidence threshold. `fixed_plan()` builds the baselines. |
| `neuroroute/router.py` | Executes the plan and records a `Trace` (every step's tier, latency, cost, confidence) plus the stop reason. If a cloud call fails (no key, quota, network) the query continues on the local ladder. |
| `neuroroute/confidence.py` | Cheap signals (answer format, truncation, hedging, tier prior) + verifier verdict → P(correct). |
| `neuroroute/clients.py` | One `call()` for Ollama and OpenAI-compatible APIs (Groq): disk cache, rate limiting, cost accounting, telemetry. |
| `neuroroute/infra.py` | Config/.env, SQLite store (cache + usage), rate limiter with daily and spend caps, pricing, CPU temperature. |
| `neuroroute/retrieval.py` | Dense retrieval over the local corpus (cosine, numpy). |
| `neuroroute/tools.py` | Safe AST-based calculator; also parses spoken operators ("times", "divided by"). |
| `neuroroute/asr.py` | Speech-to-text (faster-whisper `small`, CPU int8). Audio is transcribed before estimation. |
| `bench/` | Benchmark construction, grading, runner, summary. |

## Cost model

* **API tiers (Groq):** list price per token. On the free plan nothing is charged (`free: true`), so the
  cost is logged as shadow cost: what the same calls would cost on the paid plan.
* **Local tiers (Ollama):** *shadow price* — what an equivalent hosted model would cost — so that local and
  API pipelines can be compared on one axis. Values live in `config.yaml`.
* Every call is appended to `data/calls.jsonl` with latency, tokens, cost and CPU package temperature, so
  thermally throttled latency samples can be identified.

## Hardware notes (development laptop)

Measured on an Intel Core Ultra (Meteor Lake) laptop with Arc iGPU (Vulkan), no discrete GPU:

| Model | Placement | Generation | Prompt processing |
|---|---|---|---|
| qwen3:0.6b | CPU | ~78 tok/s | ~300 tok/s |
| llama3.2:3b | iGPU | ~14 tok/s | ~170 tok/s |
| qwen3:4b | iGPU | ~12 tok/s | ~90 tok/s |
| qwen3:8b | iGPU | ~8 tok/s | ~70 tok/s |

Small models are 3.4× faster on CPU than on the iGPU; larger models gain 3–5× prompt-processing speed on the
iGPU. Placement is therefore configured per tier (`num_gpu` in `config.yaml`).
