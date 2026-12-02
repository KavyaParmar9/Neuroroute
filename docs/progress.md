# Progress log

Day-by-day record of the SNH'26 build week (build phase Dec 1–6, 2026; submission Dec 6).
Numbers are from the held-out set unless stated otherwise.

## Day 1 · Dec 1

**Built**
- Core pipeline: complexity estimator → per-query plan → execute → confidence check → escalate / stop.
- Tiers: calculator tool, `qwen3:0.6b` (CPU), `qwen3:4b-instruct` / `qwen3:4b`, `qwen3:8b`, `llama3.2:3b`
  verifier, DeepSeek cloud tiers (not yet used).
- Retrieval probe (search only when the best passage scores ≥ 0.69; passages read by the 8B model).
- Reasoning as its own escalation step (4B → 8B → 8B + reasoning); two models agreeing = confidence.
- Cost and latency tracking with shadow prices (placeholders), rate limits, $5 spend cap, response cache,
  deterministic decoding (temperature 0, seed 42).
- Benchmark: 248 items (arithmetic, GSM8K, MMLU, SQuAD, small talk, high-risk). Dev split (items 1–10 per
  type) for tuning, held-out split (185 graded) for reporting. Grader fix for yes/no and short answers.
- Learned estimator: train split (400 GSM8K-train / MMLU-validation questions, disjoint from the benchmark),
  embedding risk classifier, tier classifier.
- Repo: README, MIT license, CI (ruff + pytest), Makefile, architecture doc, Streamlit dashboard.

**Results (held-out, 185 queries, local models only)**

| System | Accuracy | Mean latency |
|---|---|---|
| fixed:L (8B) | 73.5% | 6.0 s |
| fixed:L+rag | 83.2% | 8.9 s |
| fixed:L+think | 65.4% | 74.2 s |
| NeuroRoute (heuristic) | 84.3% | 9.9 s |
| NeuroRoute (learned risk) | 85.4% | 11.6 s |

**Findings**
- Dev → held-out drop (90.9% → 84.3%) came mostly from the risk keyword list catching only 6/18 new
  high-risk questions. The embedding risk classifier raised that to 12/18 (high-risk 72% → 83%), at the cost
  of doubling MMLU latency.
- Negative result: a learned start-tier classifier did not beat the majority class (35% vs 41%, 420 items),
  with surface features or embeddings. Not used.

## Day 2 · Dec 2

**Built**
- Vision routing: an attached image goes to `qwen3-vl:4b-instruct`; text tiers never see the image.
- Audio routing: faster-whisper `small` transcribes, then the transcript is routed like typed text (spoken
  arithmetic still reaches the calculator).
- Multimodal benchmark: 40 ScienceQA image questions + 95 held-out questions read aloud by `espeak-ng`;
  separate dev sets for design choices.
- API keys for DeepSeek, Groq and Orca stored in `.env` (gitignored); cloud work deferred until local
  options are exhausted.

**Results**

| Input | NeuroRoute | Comparison |
|---|---|---|
| Image questions (40) | 95.0%, 15.8 s | text only 70.0%; 2B vision model 85.0% |
| Spoken questions (95) | 84.2% | same questions typed 92.6%; whisper `base` 57.9% |

**Verified:** all multimodal README numbers match the run files; the 188 held-out text answers are
unchanged by the new code; 34 tests pass.

**Findings**
- Negative result: a 2B → 4B vision ladder lost to the 4B alone (image encoding dominates latency).
- Negative result: escalating transcription from whisper `base` to a larger model was slower than `small`
  on everything.
- The one small-talk miss ("Português." for Brazil's language) is a model answer in Portuguese, not a
  grader bug; an accent-stripping grader would not fix it, so the grader is unchanged.
- MCQ confidence from the 4B's probability for its answer letter (train split, 200 questions): when it is
  ≥ 0.99 the 4B is right 71% of the time, below 0.99 only ~33%. The signal is real, but the 8B is equally
  wrong on those questions (38%), so escalating to it gains nothing locally (63.5% → 64.5%). The signal is
  the planned trigger for cloud escalation.
- 8B + reasoning on those 39 low-confidence questions (train): 17/39 right (43.6%) vs 4B 33.3%, 8B 38.5%.
  When reasoning finishes inside the 1024-token budget it is right 17/21 times (81%); the other 18 hit the
  cap and are all wrong. Keeping the 4B's answer when reasoning is cut off gives 20/39 (51%), i.e. 63.5% →
  67.0% on the 200 train MCQ, but costs ~104 s per escalated question (~+20 s mean MCQ latency). Not adopted
  as the default: it is the local-only fallback for the trigger; with cloud allowed, the trigger goes to a
  cloud tier instead.

**Next:** cloud tiers (DeepSeek / Groq / Orca) using the letter-probability
trigger; confidence calibration; accuracy-vs-cost curve; dashboard; demo video.
