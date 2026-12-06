import { marked } from "marked";
import results from "./data/results.json";
import progress from "./data/progress.md?raw";
import Demo from "./components/Demo.jsx";
import Frontier from "./components/Frontier.jsx";
import Calibration from "./components/Calibration.jsx";
import ThemeToggle from "./components/ThemeToggle.jsx";
import { GROUP_COLOR, TYPE_LABEL, pct, secs, usd } from "./format.js";

const REPO = "https://github.com/KavyaParmar9/Neuroroute";
const sys = (k) => results.heldout.find((s) => s.system === k);
const ORDER = ["fixed:S", "fixed:M", "fixed:L", "fixed:L+rag", "fixed:L+think", "fixed:XL", "fixed:XXL",
  "fixed:XXL+rag", "router+local", "router:learned+local", "router:learned"];

const TIER_ROWS = [
  ["tool", "Python calculator", "CPU", "pure arithmetic"],
  ["S", "qwen3:0.6b", "local CPU", "small talk"],
  ["M / L", "qwen3:4b / qwen3:8b", "local iGPU", "offline fallback ladder, retrieval reader"],
  ["V", "llama3.2:3b", "local iGPU", "verifier for high-risk answers (offline mode)"],
  ["XL", "gpt-oss-20b", "Groq (free plan)", "general questions; backup for G"],
  ["G", "gemini-3.5-flash-lite", "Google (free plan)", "math; backup for XL / XXL"],
  ["XXL", "gpt-oss-120b", "Groq (free plan)", "multiple choice, high-risk, reading retrieved passages"],
  ["VL", "qwen3-vl:4b-instruct", "local iGPU", "questions about an image"],
  ["asr", "faster-whisper small", "local CPU", "spoken questions → text, then routed as text"],
];

function Hero() {
  const cloud = sys("router:learned"), local = sys("router:learned+local");
  const bestFixed = results.heldout.filter((s) => s.group === "fixed").sort((a, b) => b.accuracy - a.accuracy)[0];
  return (
    <section id="top" style={{ paddingTop: 44 }}>
      <span className="pill">SNH'26 · AI track · SNH-AI-02</span>
      <h1 style={{ marginTop: 14 }}>Every query gets <span className="hl-text">its own computational path</span>.</h1>
      <p className="lede">
        NeuroRoute estimates how hard each question is, then builds a plan for that one query: a calculator, a small local
        model, retrieval, or a large cloud model, with a confidence check that escalates or stops. Measured against fixed
        pipelines on held-out data.
      </p>
      <div className="grid-3">
        <div className="card tile lead">
          <div className="label">Held-out accuracy</div>
          <div className="value">{pct(cloud.accuracy)}</div>
          <div className="note">best fixed pipeline: {pct(bestFixed.accuracy)} ({bestFixed.name})</div>
        </div>
        <div className="card tile">
          <div className="label">Mean latency per query</div>
          <div className="value">{secs(cloud.mean_latency_s)}</div>
          <div className="note">{secs(local.mean_latency_s)} with local models only, on a laptop without a GPU</div>
        </div>
        <div className="card tile">
          <div className="label">Shadow cost per 1,000 queries</div>
          <div className="value">{usd(cloud.cost_per_1k_usd, 3)}</div>
          <div className="note">$0 actually spent (free plans); list-price equivalent</div>
        </div>
      </div>
    </section>
  );
}

function Results() {
  const systems = ORDER.map(sys).filter(Boolean);
  const cols = ["fixed:XXL", "fixed:XXL+rag", "router:learned+local", "router:learned"].map(sys).filter(Boolean);
  const types = Object.keys(TYPE_LABEL);
  const mm = results.multimodal;
  return (
    <section id="results">
      <h2>Results</h2>
      <p className="sub">
        185 graded queries never used for tuning: 40 arithmetic, 40 GSM8K math, 40 MMLU multiple choice, 40 SQuAD reading,
        18 high-risk (medical, legal, financial), 7 small talk. Deterministic decoding; every number comes from saved run
        files in the repository's benchmark.
      </p>
      <Frontier systems={systems} />
      <div className="card table-wrap" style={{ marginTop: 14 }}>
        <table>
          <thead>
            <tr><th>System</th><th>Accuracy</th><th>Mean latency</th><th>Median latency</th><th>Shadow cost / 1k</th></tr>
          </thead>
          <tbody>
            {systems.map((s) => (
              <tr key={s.system} className={s.system === "router:learned" ? "hl" : ""}>
                <td><span className="swatch" style={{ background: GROUP_COLOR[s.group] }} />{s.name}</td>
                <td>{pct(s.accuracy)}</td><td>{secs(s.mean_latency_s)}</td><td>{secs(s.median_latency_s)}</td>
                <td>{usd(s.cost_per_1k_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3 style={{ marginTop: 26 }}>By task type</h3>
      <div className="card table-wrap">
        <table>
          <thead><tr><th>Task</th>{cols.map((c) => <th key={c.system}>{c.name}</th>)}</tr></thead>
          <tbody>
            {types.map((t) => (
              <tr key={t}>
                <td>{TYPE_LABEL[t]}</td>
                {cols.map((c) => {
                  const v = c.by_type[t];
                  return <td key={c.system}>{v ? `${pct(v.accuracy, 0)} · ${secs(v.mean_latency_s)}` : "–"}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small muted">
        Always retrieving helps multiple choice and reading but wrecks high-risk answers: unrelated passages get quoted
        as medical or legal advice. NeuroRoute retrieves only when a probe finds a relevant passage, and sends each task
        type to the model measured best for it on separate training questions.
      </p>

      <h3 style={{ marginTop: 26 }}>Images and speech</h3>
      <div className="grid-2">
        <div className="card table-wrap">
          <table>
            <thead><tr><th>40 ScienceQA image questions</th><th>Accuracy</th><th>Mean latency</th></tr></thead>
            <tbody>
              {[["fixed:L", "Text only (image withheld)"], ["fixed:VS", "qwen3-vl 2B"], ["fixed:VL", "qwen3-vl 4B"],
                ["router:learned", "NeuroRoute (image → 4B)"]].map(([k, label]) => mm[k]?.images && (
                <tr key={k} className={k === "router:learned" ? "hl" : ""}>
                  <td>{label}</td><td>{pct(mm[k].images.accuracy)}</td><td>{secs(mm[k].images.mean_latency_s)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card table-wrap">
          <table>
            <thead><tr><th>95 spoken questions</th><th>Accuracy</th><th>Mean latency</th></tr></thead>
            <tbody>
              {[["router:learned+local", "NeuroRoute, local only"], ["router:learned", "NeuroRoute, cloud allowed"]]
                .map(([k, label]) => mm[k]?.spoken && (
                  <tr key={k} className={k === "router:learned" ? "hl" : ""}>
                    <td>{label}</td><td>{pct(mm[k].spoken.accuracy)}</td><td>{secs(mm[k].spoken.mean_latency_s)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
          <p className="small muted" style={{ margin: "8px 0 0" }}>
            Read aloud by a synthetic voice and transcribed by whisper <code>small</code> before routing.
          </p>
        </div>
      </div>

      <h3 style={{ marginTop: 26 }}>Is the confidence trustworthy?</h3>
      <Calibration calibration={results.calibration} />
    </section>
  );
}

function HowItWorks() {
  const stages = [
    ["Estimate", "Task type, difficulty, risk and retrieval need from cheap features, plus an embedding classifier for risky topics."],
    ["Plan", "Per query: tool or model, which tier to start on, retrieval on/off, reasoning, verifier, latency and cost budget."],
    ["Execute", "Calculator, local Ollama models or Groq cloud models; every call cached, rate limited and costed."],
    ["Check", "Confidence from answer format, truncation, hedging, the model's own answer probability, and agreement between models."],
    ["Escalate or stop", "Below the bar: next tier or reasoning. A provider down or out of quota: the other provider, then the local ladder."],
  ];
  return (
    <section id="how">
      <h2>How it works</h2>
      <p className="sub">
        Quality-first routing: on the development laptop the cloud tiers answer as fast as the local ones and far more
        accurately, so hard questions start in the cloud, on two free providers that back each other up (Groq and
        Google). The local models are the fallback when both are unavailable. The per-type choices were measured on
        separate training and development questions.
      </p>
      <div className="pipe">
        {stages.map(([t, d], i) => (
          <div className="box" key={t}><b>{i + 1}. {t}</b><p>{d}</p></div>
        ))}
      </div>
      <div className="card table-wrap" style={{ marginTop: 14 }}>
        <table className="text">
          <thead><tr><th>Tier</th><th>Model</th><th>Runs on</th><th>Used for</th></tr></thead>
          <tbody>
            {TIER_ROWS.map((r) => (
              <tr key={r[0]}><td><code>{r[0]}</code></td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function App() {
  return (
    <>
      <nav className="nav">
        <div className="wrap">
          <a className="brand" href="#top">
            <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="7" fill="var(--accent)" />
              <path d="M8 22 L14 12 L18 18 L24 9" stroke="white" strokeWidth="3" fill="none" strokeLinecap="round" strokeLinejoin="round" /></svg>
            NeuroRoute
          </a>
          <div className="nav-links">
            <a href="#try">Try it</a><a href="#results">Results</a><a href="#how">How it works</a>
            <a href="#log">Build log</a><a href={REPO}>GitHub</a>
          </div>
          <ThemeToggle />
        </div>
      </nav>
      <main className="wrap">
        <Hero />
        <section id="try">
          <h2>Try it</h2>
          <p className="sub">Each answer shows the path the router chose: what it estimated, which model it ran, and why it stopped.</p>
          <Demo />
        </section>
        <Results />
        <HowItWorks />
        <section id="log">
          <h2>Build log</h2>
          <p className="sub">Day by day, including what did not work.</p>
          <div className="card log" dangerouslySetInnerHTML={{ __html: marked.parse(progress) }} />
        </section>
      </main>
      <footer className="wrap">
        NeuroRoute · SpectoV National Hackathon 2026 · <a href={REPO}>source on GitHub</a> · MIT license
      </footer>
    </>
  );
}
