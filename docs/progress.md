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

**Cloud tiers (afternoon)**
- DeepSeek dropped: the account balance is $0 and DeepSeek has no free tier. Orca dropped. Gemini keys
  stored for later.
- Cloud tiers now run on Groq's free plan: XL = `gpt-oss-20b`, XXL = `gpt-oss-120b` (both always reason;
  think = high effort). Generic OpenAI-compatible client (works for Gemini later), retry-after on 429,
  free-plan calls logged as $0 real spend plus list-price shadow cost.
- First measurement, 200 train MCQ:

| System | All 200 | 39 low-confidence | 161 confident | Mean latency | Shadow $/1k |
|---|---|---|---|---|---|
| fixed:M (4B) | 63.5% | 33% | 71% | 1.70 s | 0.009 |
| fixed:L (8B) | 64.0% | 38% | 70% | 1.68 s | 0.016 |
| fixed:XL (gpt-oss-20b) | 86.0% | 79% | 88% | 1.75 s | 0.034 |
| fixed:XXL (gpt-oss-120b) | 92.0% | 90% | 93% | 1.84 s | 0.069 |
| M, low-confidence → XXL | 74.5% | | | | |

- Finding: on this laptop the cloud tiers are as fast as the local ones on MCQ, and far more accurate. The
  4B's "confident" answers are still wrong 29% of the time, so the letter-probability trigger alone recovers
  only part of the gap (74.5% vs 92%). Local-first is now only a cost / quota saving, not a speed one.

**Quality-first routing (evening)**
- Decision: with the cloud allowed, hard types start in the cloud. Per type, from train/dev: MCQ and
  high-risk → `gpt-oss-120b`; math and everything else → `gpt-oss-20b` (train math 94.5% vs 94% for the
  120B, local 8B 91.5% at 17.5 s); retrieved passages read by the 120B (dev 9/10 vs 8/10 for the 20B).
  Arithmetic → calculator, small talk → 0.6B, images → local vision model, unchanged.
- No local "easy facts" path: the queries the router used to start on 0.6B were almost all retrieval
  questions plus 12 high-risk questions the keyword list misses.
- Cloud failure (no key, quota, network) → the query continues on the local ladder (tested).
- Old local-only router runs renamed `*-local`; `--no-cloud` router runs get that suffix automatically.
- Dev: 91.2%, 1.5 s mean (local router 90.9%, 7.0 s).
- Held-out (run once): **89.2%, 1.07 s mean** vs 85.4%, 11.6 s local-only. Math 95%, MCQ 80%, high-risk
  100%; reading dropped 82.5% → 77.5% (gpt-oss paraphrases exact-span answers).
- Grader: typographic characters → ASCII, hyphen between letters = space. Re-applied to all runs: 4 answers
  changed, all from cloud runs (gpt-oss writes non-breaking hyphens).
- Groq usage today ≈ 137K tokens on the 120B, 135K on the 20B (free plan: 200K/day each).

**Next (Day 3):** fixed:XL / fixed:XXL held-out baselines (needs fresh quota); a reading prompt asking for
the exact span, tuned on non-held-out SQuAD; multimodal spoken set with the cloud on; Gemini as a second
cloud provider; confidence calibration; accuracy-vs-cost curve; dashboard; demo video. (DeepSeek / Groq / Orca) using the letter-probability
trigger; confidence calibration; accuracy-vs-cost curve; dashboard; demo video.
