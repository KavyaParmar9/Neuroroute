export const TIERS = {
  tool: "Calculator tool",
  S: "qwen3 0.6B (local)",
  M: "qwen3 4B (local)",
  L: "qwen3 8B (local)",
  V: "llama3.2 3B verifier (local)",
  XL: "gpt-oss-20b (Groq)",
  G: "gemini-3.5-flash-lite (Google)",
  XXL: "gpt-oss-120b (Groq)",
  VS: "qwen3-vl 2B (local)",
  VL: "qwen3-vl 4B (local)",
  asr: "whisper (local)",
};
export const tierName = (t) => TIERS[t] || t || "–";
export const pct = (x, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const secs = (x) => (x == null ? "–" : x < 0.01 ? "<0.01 s" : `${x.toFixed(x < 10 ? 2 : 1)} s`);
export const usd = (x, d = 4) => (x == null ? "–" : `$${x.toFixed(d)}`);
export const GROUP_COLOR = {
  fixed: "var(--series-fixed)",
  local: "var(--series-local)",
  cloud: "var(--series-cloud)",
  "fixed-cloud": "var(--series-fixed-cloud)",
};
export const GROUP_LABEL = {
  fixed: "Fixed pipeline",
  local: "NeuroRoute, local only",
  cloud: "NeuroRoute, cloud allowed",
  "fixed-cloud": "Fixed pipeline (cloud)",
};
export const TYPE_LABEL = {
  arithmetic: "Arithmetic",
  math: "Math (GSM8K)",
  mcq: "Multiple choice (MMLU)",
  rag: "Reading (SQuAD)",
  risk: "High-risk",
  chat: "Small talk",
};
