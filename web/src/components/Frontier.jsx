import { useState } from "react";
import { GROUP_COLOR, GROUP_LABEL, pct, secs, usd } from "../format.js";

const W = 720, H = 380, L = 56, R = 24, T = 16, B = 44;
const PW = W - L - R, PH = H - T - B;
const Y0 = 0.35, Y1 = 0.95;
// label placement per system and axis: [dx, dy, anchor]
const LABEL = {
  latency: {
    "fixed:S": [10, 4, "start"], "fixed:M": [-10, 4, "end"], "fixed:L": [-10, 4, "end"],
    "fixed:L+rag": [-10, -6, "end"], "fixed:L+think": [-10, 4, "end"],
    "router:learned+local": [10, 16, "start"], "router:learned": [10, 4, "start"],
    "fixed:XL": [0, 22, "middle"], "fixed:XXL": [0, 36, "middle"], "fixed:XXL+rag": [-10, -6, "end"],
  },
  cost: {
    "fixed:S": [10, 4, "start"], "fixed:M": [10, 4, "start"], "fixed:L": [0, -10, "middle"],
    "fixed:L+rag": [10, 4, "start"], "fixed:L+think": [10, 4, "start"],
    "router:learned+local": [-10, 4, "end"], "router:learned": [-10, -8, "end"],
    "fixed:XL": [0, 20, "middle"], "fixed:XXL": [10, 4, "start"], "fixed:XXL+rag": [-10, 4, "end"],
  },
};
const AXES = {
  latency: {
    key: "mean_latency_s", title: "Mean latency per query (log scale)", ticks: [1, 3, 10, 30, 100],
    fmt: (v) => `${v} s`, map: (v) => (Math.log10(v) - Math.log10(0.5)) / (Math.log10(150) - Math.log10(0.5)),
  },
  cost: {
    key: "cost_per_1k_usd", title: "Shadow cost per 1,000 queries", ticks: [0, 0.05, 0.1, 0.15],
    fmt: (v) => `$${v.toFixed(2)}`, map: (v) => v / 0.17,
  },
};

function Mark({ group, x, y }) {
  const fill = GROUP_COLOR[group];
  const ring = { stroke: "var(--surface)", strokeWidth: 2 };
  if (group === "fixed") return <circle cx={x} cy={y} r={6} fill={fill} {...ring} />;
  if (group === "local") return <rect x={x - 5.5} y={y - 5.5} width={11} height={11} rx={1.5} fill={fill} {...ring} />;
  return <path d={`M${x},${y - 8} L${x + 8},${y} L${x},${y + 8} L${x - 8},${y} Z`} fill={fill} {...ring} />;
}

export default function Frontier({ systems }) {
  const [axis, setAxis] = useState("latency");
  const [hover, setHover] = useState(null);
  const ax = AXES[axis];
  const pts = systems
    .filter((s) => LABEL[axis][s.system])
    .map((s) => ({ ...s, x: L + ax.map(s[ax.key]) * PW, y: T + (PH * (Y1 - s.accuracy)) / (Y1 - Y0) }));
  const groups = [...new Set(pts.map((p) => p.group))];

  return (
    <div className="card">
      <div className="chart-head">
        <h3 style={{ margin: 0 }}>Held-out accuracy vs {axis === "latency" ? "latency" : "cost"}</h3>
        <div className="seg" role="group" aria-label="x axis">
          {["latency", "cost"].map((a) => (
            <button key={a} aria-pressed={axis === a} onClick={() => setAxis(a)}>{a === "latency" ? "Latency" : "Cost"}</button>
          ))}
        </div>
      </div>
      <p className="small muted" style={{ margin: "0 0 6px" }}>185 queries never used for tuning. Up and to the left is better.</p>
      <div className="chart-scroll"><div style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
        aria-label={`Accuracy against ${ax.title.toLowerCase()} for each system`}>
        {[0.4, 0.5, 0.6, 0.7, 0.8, 0.9].map((v) => {
          const y = T + (PH * (Y1 - v)) / (Y1 - Y0);
          return (
            <g key={v}>
              <line x1={L} x2={L + PW} y1={y} y2={y} stroke="var(--grid)" />
              <text x={L - 8} y={y + 4} textAnchor="end" fontSize="11" fill="var(--text-3)">{v * 100}%</text>
            </g>
          );
        })}
        <line x1={L} x2={L + PW} y1={T + PH} y2={T + PH} stroke="var(--border)" />
        {ax.ticks.map((v) => (
          <text key={v} x={L + ax.map(v) * PW} y={T + PH + 18} textAnchor="middle" fontSize="11" fill="var(--text-3)">{ax.fmt(v)}</text>
        ))}
        <text x={L + PW / 2} y={H - 6} textAnchor="middle" fontSize="12" fill="var(--text-2)">{ax.title}</text>
        {pts.map((p) => {
          const [dx, dy, anchor] = LABEL[axis][p.system];
          return (
            <g key={p.system} onMouseEnter={() => setHover(p)} onMouseLeave={() => setHover(null)}
              onFocus={() => setHover(p)} onBlur={() => setHover(null)} tabIndex={0} style={{ cursor: "default", outline: "none" }}>
              <circle cx={p.x} cy={p.y} r={16} fill="transparent" />
              <Mark group={p.group} x={p.x} y={p.y} />
              <text x={p.x + dx} y={p.y + dy} textAnchor={anchor} fontSize="12" fill="var(--text)">{p.name}</text>
            </g>
          );
        })}
      </svg>
      {hover && (
        <div className="tooltip" style={{
          left: `${(hover.x / W) * 100}%`, top: `${(hover.y / H) * 100}%`,
          transform: `translate(${hover.x > W * 0.6 ? "calc(-100% - 14px)" : "14px"}, 20px)`,
        }}>
          <b>{hover.name}</b>
          Accuracy {pct(hover.accuracy)}<br />
          Mean latency {secs(hover.mean_latency_s)} · median {secs(hover.median_latency_s)}<br />
          Shadow cost {usd(hover.cost_per_1k_usd)} per 1k queries
        </div>
      )}
      </div></div>
      <div className="legend">
        {groups.map((g) => (
          <span key={g}>
            <svg width="16" height="16" aria-hidden="true"><Mark group={g} x={8} y={8} /></svg>
            {GROUP_LABEL[g]}
          </span>
        ))}
      </div>
    </div>
  );
}
