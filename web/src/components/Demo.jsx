import { useEffect, useState } from "react";
import examples from "../data/examples.json";
import { pct, secs, tierName, usd } from "../format.js";

const API = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");
// gpt-oss writes inline LaTeX; show it as plain text
const plain = (s) => s.replace(/\\[()[\]]/g, "").replace(/\$/g, "").replace(/\*\*/g, "").replace(/\\times/g, "×").replace(/\\div/g, "÷")
  .replace(/\\cdot/g, "·").replace(/\\,/g, " ").replace(/\\text\{([^}]*)\}/g, "$1");
const SHORT = ["Arithmetic", "Small talk", "Word problem", "Multiple choice", "High-risk", "Fact lookup"];

function Trace({ tr, source }) {
  const est = tr.estimate || {};
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h3 style={{ margin: 0 }}>Routing trace</h3>
        <span className="badge">{source === "live" ? "Live run" : "Recorded run"}</span>
      </div>
      <div className="answer" aria-label="Answer">{tr.answer ? plain(tr.answer) : "(no answer)"}</div>
      <div className="metrics">
        <div className="metric"><div className="k">Answered by</div><div className="v">{tierName(tr.final_tier)}</div></div>
        <div className="metric"><div className="k">Latency</div><div className="v">{secs(tr.latency_s)}</div></div>
        <div className="metric"><div className="k">Shadow cost</div><div className="v">{usd(tr.cost_usd, 6)}</div></div>
        <div className="metric"><div className="k">Confidence</div><div className="v">{pct(tr.confidence, 0)}</div></div>
      </div>
      <div className="flow" aria-label="Execution steps">
        <div className="step">
          <div className="kind">estimate</div>
          <div className="tier">{est.task_type}</div>
          <div className="meta">{est.risk ? "high-risk" : "normal risk"} · difficulty {est.difficulty}</div>
        </div>
        <span className="arrow">→</span>
        <div className="step">
          <div className="kind">plan</div>
          <div className="tier">{tr.plan?.tool ? "calculator" : `start ${tr.plan?.tier}`}</div>
          <div className="meta">ceiling {tr.plan?.max_tier} · bar {pct(tr.plan?.confidence_threshold, 0)}</div>
        </div>
        {tr.steps.map((s, i) => (
          <span key={i} style={{ display: "contents" }}>
            <span className="arrow">→</span>
            <div className="step" title={s.detail}>
              <div className="kind">{s.kind}</div>
              <div className="tier">{s.kind === "retrieve" ? "retrieval" : tierName(s.tier || (s.kind === "tool" ? "tool" : ""))}</div>
              <div className="meta">
                {secs(s.latency_s)}
                {s.confidence != null && ` · conf ${pct(s.confidence, 0)}`}
              </div>
              {s.kind === "retrieve" && <div className="meta">{s.detail}</div>}
            </div>
          </span>
        ))}
        <span className="arrow">→</span>
        <div className="step"><div className="kind">stop</div><div className="tier">{tr.stop_reason}</div></div>
      </div>
      {tr.plan?.notes?.length > 0 && (
        <ul className="notes">{tr.plan.notes.map((n) => <li key={n}>{n}</li>)}</ul>
      )}
    </div>
  );
}

export default function Demo() {
  const [query, setQuery] = useState(examples[2].query);
  const [result, setResult] = useState({ tr: examples[2], source: "recorded" });
  const [status, setStatus] = useState(API ? "checking" : "none");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!API) return;
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 8000);
    fetch(`${API}/api/health`, { signal: ctl.signal })
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => setStatus(d.ready === false ? "warming" : "online"))
      .catch(() => setStatus("asleep"))
      .finally(() => clearTimeout(t));
    return () => ctl.abort();
  }, []);

  function pick(i) {
    setQuery(examples[i].query);
    setResult({ tr: examples[i], source: "recorded" });
    setError("");
  }

  async function run() {
    setError("");
    if (!API) {
      setError("No live API is configured for this build; pick a sample to see a recorded run.");
      return;
    }
    setLoading(true);
    try {
      const r = await fetch(`${API}/api/route`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query }),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : `The API answered ${r.status}.`);
      setResult({ tr: d, source: "live" });
      setStatus("online");
    } catch (e) {
      setError(e.name === "TypeError"
        ? "Could not reach the API. The free server sleeps when idle and takes about a minute to wake; try again shortly."
        : e.message);
    } finally {
      setLoading(false);
    }
  }

  const statusText = {
    none: "Recorded runs only",
    checking: "Checking live API…",
    online: "Live API online",
    warming: "Live API is starting up (~2-3 min after waking); recorded runs meanwhile",
    asleep: "Live API asleep: the first query wakes it (~1 min)",
  }[status];

  return (
    <div className="demo">
      <div className="card">
        <label htmlFor="q"><h3>{API ? "Ask anything" : "Pick a question"}</h3></label>
        <textarea id="q" value={query} maxLength={1000} readOnly={!API} onChange={(e) => setQuery(e.target.value)} />
        <div className="chips">
          {examples.map((ex, i) => (
            <button key={i} className="chip" onClick={() => pick(i)}>{SHORT[i] || `Example ${i + 1}`}</button>
          ))}
        </div>
        {API && (
          <div className="row">
            <button className="btn" onClick={run} disabled={loading || !query.trim()}>
              {loading ? "Routing…" : "Route it live"}
            </button>
            <span className="small muted">{statusText}</span>
          </div>
        )}
        {error && <div className="notice err" role="alert">{error}</div>}
        <div className="notice">
          {API ? <>The live server runs the real router: calculator, the 0.6B local model, retrieval and the risk classifier on a
          free CPU host, with the cloud tiers on Groq's free plan. The 4B/8B local fallback, images and audio run only
          on the development laptop. Rate limited to protect the free quota.</> : <>These are real runs of the router,
          recorded from its API: each shows the route it chose for that question, with the measured latency, cost and
          confidence. To try your own questions, run NeuroRoute locally (see the README on GitHub).</>}
        </div>
      </div>
      <Trace tr={result.tr} source={result.source} />
    </div>
  );
}
