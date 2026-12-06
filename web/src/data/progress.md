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

**Late evening: costs, chart, calibration, spoken + cloud**
- Real shadow prices: OpenRouter's live model list (2026-12-02). None of the exact local models has a live
  endpoint, so each tier uses the nearest listed model by size/modality (0.6B → lfm-3-1.7b $0.08/$0.20,
  4B → gemma-3-4b $0.05/$0.10, 8B → llama-3.1-8b $0.05/$0.08, verifier = llama-3.2-3b exact $0.05/$0.33,
  vision → gemma-3-4b). Small hosted models sit at a price floor, so the 0.6B tier now costs more per query
  than the 8B.
- Cache hits are now priced at the current config. All held-out, train and multimodal runs were replayed
  from the cache with live model calls blocked: every answer and grade identical, only costs changed. Five
  old dev local runs predate prompt changes and could not be replayed (their dev-table costs keep the old
  placeholders, noted in the README).
- Held-out shadow cost per 1k queries: local router $0.021, cloud router $0.059, fixed 8B $0.007.
- Chart `docs/img/frontier.svg` (accuracy vs latency and vs cost, all held-out systems), generated by
  `scripts/plot_frontier.py`, in the README.
- Calibration (held-out): local router ECE 0.067, AUROC 0.78; cloud router ECE 0.063 but AUROC 0.43 on model
  answers. Groq's gpt-oss gives no token probabilities, so cloud confidence is just a tier prior.
- Candidate fix, measured on train only: reasoning length. Short reasoning → right 91-98%, longest quarter
  72-86% (AUROC 0.75-0.90 for XL/XXL on MCQ and math).
- Spoken questions with the cloud on (held-out, 95): 89.5% at 2.6 s mean vs 84.2% at 19.4 s local only
  (math 87.5%, high-risk 100%). Images unchanged (local vision model, 95%).

**Website (branch `site`): live at <https://neuroroute-opal.vercel.app/> (static; the API is not deployed)**
- `web/`: React + Vite site: headline numbers, live demo with the routing trace (falls back to recorded real
  traces when the API is asleep), interactive accuracy-vs-latency/cost chart, per-task, image and speech
  tables, calibration diagrams, this build log. Data exported from the saved runs
  (`scripts/export_site_data.py`), so every number matches the README.
- `server/`: FastAPI API around the real router in cloud mode (calculator, local 0.6B + embeddings via Ollama,
  Groq tiers), per-visitor and global daily rate limits to protect the free quota, 6 tests. Docker image for
  Hugging Face Spaces, slimmed from 10.5 GB to 2.25 GB by dropping Ollama's GPU libraries; tested end to end
  locally as uid 1000. Deploy steps in `DEPLOY.md` (Vercel for the site, Hugging Face Spaces for the API).

- Hugging Face Docker Spaces turned out not to be free on this account; a Gradio-SDK launcher that downloads
  Ollama on boot was written but not finished. Decision: static site for now (demo shows 6 recorded real
  runs); backend images and build cache deleted (~14.7 GB).

**Next (Day 3):** fixed:XL / fixed:XXL held-out baselines (needs fresh quota); reasoning-length confidence
for the cloud tiers (threshold from train, XL → XXL escalation), then one held-out check; a reading prompt
asking for the exact span, tuned on non-held-out SQuAD; Gemini as a second cloud provider; demo video.

## Day 3 · Dec 3


**Fixed cloud baselines (held-out, 185)**

| System | Accuracy | Mean latency | Shadow $/1k |
|---|---|---|---|
| Fixed gpt-oss-20b | 75.1% | 1.11 s | 0.036 |
| Fixed gpt-oss-120b | 74.6% | 1.31 s | 0.068 |
| Fixed gpt-oss-120b + retrieval always | 88.6% | 4.84 s | 0.149 |
| NeuroRoute (cloud allowed) | 89.2% | 1.07 s | 0.059 |

- Against the single cloud models the router wins on reading (31/40 vs 9-10/40: no retrieval) and arithmetic
  (calculator 40/40 vs 33-36/40); math, MCQ and high-risk tie.
- Against the strongest fixed pipeline (120B + retrieval always) accuracy is the same (one question apart),
  at 4.5x lower latency and 2.5x lower cost.
- Observation only (held-out, not acted on): always retrieving lifted the 120B on MCQ from 32/40 to 35/40.

**Cloud escalation tests (train split)**
- Offline (cached answers, no quota): escalating XL → XXL when XL reasons long does not help math (both models
  ~94% and wrong on the same questions; oracle 96%). For MCQ, XL with escalation reaches 90.5% with half the
  calls on the 120B; starting on the 120B gives 92%, so quality-first keeps MCQ on the 120B.
- High reasoning effort on the longest-reasoning quarter (120B): MCQ fixed 6, broke 3 (net +3 of 49, about
  +1.5 points overall) at 31.5 s per escalated question; math 13 done, 11 vs 12 right. Not adopted: it costs
  a 30x latency jump for ~1.5 points. Reasoning length stays a confidence signal, not an escalation trigger.
- Groq per-minute token limits stalled the high-effort calls; the client now backs off longer (8 tries, up to
  60 s, honouring retry-after). The 120B then hit its 200K tokens/day limit (rolling window).

**Gemini as a second cloud provider**
- Both Gemini keys work (free plan). `gemini-3.5-flash` was overloaded (503 "high demand", 73 s for one call);
  `gemini-pro-latest` needs billing; `gemini-2.5-flash` is closed to new users. `gemini-3.5-flash-lite`
  answers in ~1 s. The Gemini API rejects `seed`, so the client drops it per provider.
- Train split, gemini-3.5-flash-lite: math 97.0% (gpt-oss-20b 94.5%, 120B 94.0%), MCQ 89.5% (20B 86%,
  120B 92%), 1.1 s.
- Routing change: math now starts on Gemini (tier G); MCQ and high-risk stay on the 120B. Cross-provider
  failover: each cloud tier has a `backup` on the other provider (XL/XXL → G, G → XL); only when both
  providers fail does the query fall back to the local ladder. Tested (35 tests).

**Reading prompt (SQuAD train, gold passage given, 49 questions)**
- Current prompt vs "reply with the shortest exact phrase copied from the context": gpt-oss-20b 32 → 43/49,
  gemini-3.5-flash-lite 39 → 40/49. gpt-oss paraphrases; asking for the exact span fixes most of it.
  Still to check on the 120B (the router's reader) once its daily quota frees up.
- Gemini free plan: 500 requests per day per project per model (hit after ~500 calls). Our cap is now 480.

## Day 4 · Dec 4

**Reading prompt adopted**
- Same 49 SQuAD-train questions: gpt-oss-120b 34 → 44/49 with the exact-span prompt, qwen3:8b 36 → 42
  (gpt-oss-20b 32 → 43, Gemini 39 → 40 from Day 3). It helps every reader, so it replaced the old prompt.
- Every system that reads retrieved passages was re-run on held-out with it; the old run files are kept in
  `data/runs/archive/day3/`.

**Held-out (185), run once with all Day 3-4 changes (Gemini for math, cross-provider backup, new prompt)**

| System | Accuracy | Mean latency | Shadow $/1k |
|---|---|---|---|
| Fixed gpt-oss-120b | 74.6% | 1.31 s | 0.068 |
| Fixed gpt-oss-120b + retrieval always | 85.9% | 4.69 s | 0.153 |
| NeuroRoute, local only | 84.9% | 11.64 s | 0.021 |
| **NeuroRoute, cloud allowed** | **92.4%** | **1.33 s** | **0.137** |

- NeuroRoute 89.2% (Day 2) → 92.4%: reading 31 → 36/40, math 38 → 39/40, the rest unchanged. Dev: 94.7%.
- With the new prompt, always-retrieve got better at reading (32 → 38/40) but much worse at high-risk
  (18 → 7/18): unrelated passages get quoted as medical or legal answers. With the old prompt it scored 88.6%;
  NeuroRoute beats both versions, 3.5x faster and slightly cheaper.
- Local routers with the new prompt: one question lower each (84.9%, 83.8%).
- Shadow cost rose ($0.059 → $0.137 per 1k) because Gemini's list price is higher than gpt-oss.
- Spoken questions with the cloud on: still 85/95 (math now on Gemini, 3.1 s mean).
- Calibration (model answers): local ECE 0.076 / AUROC 0.70; cloud ECE 0.019 / AUROC 0.48.

**Fix: empty answers from irrelevant passages**
- Re-recording the website's demo traces showed "Who wrote the Federalist Papers?" getting an empty answer: a
  lookup cue forced retrieval although the best passage scored only 0.60, and the exact-span prompt left the
  120B nothing to copy. Now an empty answer from passages is retried once on the same model without them.
  It fires only on empty answers, and the dev, held-out and multimodal NeuroRoute runs had none, so their
  results are unchanged. The fixed always-retrieve baseline had 2 (both high-risk).

**Website and docs**
- README: Gemini tier, fixed cloud baselines, Day 4 results; chart regenerated with the cloud baselines.
- Site: same data, demo traces re-recorded with today's router (math now answered by Gemini), tier table
  with Gemini, LaTeX/Markdown cleanup in answers.

**Next (Day 5):** demo video; final README pass; decide on the second Gemini key; optional: use reasoning
length as the cloud confidence score.

## Days 5-6 · Dec 5-6

**Submission polish**
- README final pass: removed the remaining DeepSeek references, documented the Gemini key (`.env.example`),
  how to reproduce the cloud results, the `web/` and `server/` folders, and the per-provider caps.
- Website: teal / black / orange theme (white in light mode, teal-tinted black in dark mode) with a light/dark
  toggle that follows the device setting until clicked. Chart colours re-validated for colour-blind readers in
  both modes: NeuroRoute teal, NeuroRoute local-only orange, fixed baselines violet (slate failed: too close to
  teal under red-green colour blindness). The README chart uses the same colours.
- Demo video (3:18, 1080p, narrated with the open-source Kokoro TTS, subtitles): 8 real router runs made on
  Dec 6 (calculator, small talk, Gemini math, gpt-oss-120b MCQ and high-risk, retrieval, image, audio), a
  failover run with the Groq key blanked (Gemini answered), the held-out results and the website. 5 cloud
  calls. Kept outside the repo (`../demo-video/`).
- Not done (by choice): reasoning length as the cloud confidence score; the second Gemini key stays unused.
