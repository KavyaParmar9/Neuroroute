import { pct } from "../format.js";

const S = 220, P = 34;

function Panel({ c, color }) {
  const m = (v) => P + v * (S - P - 20);
  const y = (v) => S - P - v * (S - P - 8);
  return (
    <div className="card">
      <h3 style={{ marginBottom: 2 }}>{c.name}</h3>
      <p className="small muted" style={{ margin: "0 0 6px" }}>
        ECE {c.ece.toFixed(3)} · AUROC {c.auroc.toFixed(2)} · {c.n} model answers
      </p>
      <svg viewBox={`0 0 ${S} ${S}`} width="100%" style={{ maxWidth: 300 }} role="img"
        aria-label={`Reliability diagram for ${c.name}: accuracy per confidence bin`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={m(0)} x2={m(1)} y1={y(v)} y2={y(v)} stroke="var(--grid)" />
            <text x={P - 6} y={y(v) + 4} fontSize="10" textAnchor="end" fill="var(--text-3)">{v * 100}%</text>
            <text x={m(v)} y={S - P + 16} fontSize="10" textAnchor="middle" fill="var(--text-3)">{v * 100}%</text>
          </g>
        ))}
        <line x1={m(0)} y1={y(0)} x2={m(1)} y2={y(1)} stroke="var(--text-3)" strokeDasharray="4 4" />
        <text x={m(0.5)} y={S - 4} fontSize="10" textAnchor="middle" fill="var(--text-2)">stated confidence</text>
        {c.bins.map((b) => (
          <g key={b.lo}>
            <title>{`confidence ${pct(b.confidence, 0)} → actually right ${pct(b.accuracy, 0)} (${b.n} answers)`}</title>
            <circle cx={m(b.confidence)} cy={y(b.accuracy)} r={4 + Math.sqrt(b.n) * 0.9} fill={color}
              fillOpacity="0.85" stroke="var(--surface)" strokeWidth="2" />
          </g>
        ))}
      </svg>
    </div>
  );
}

export default function Calibration({ calibration }) {
  const local = calibration["router:learned+local"];
  const cloud = calibration["router:learned"];
  return (
    <>
      <div className="grid-2">
        {local && <Panel c={local} color="var(--series-local)" />}
        {cloud && <Panel c={cloud} color="var(--series-cloud)" />}
      </div>
      <p className="small muted">
        Dots on the dashed line mean the stated confidence matches how often answers are right; dot size is the number of
        answers. ECE measures the average gap; AUROC measures whether wrong answers get lower confidence (0.5 = chance). The
        local router's confidence separates right from wrong answers. The cloud tiers return no token probabilities, so their
        confidence is a per-tier prior: right on average, blind per answer. A fix measured on the train split, reasoning
        length (AUROC 0.75–0.90), is next.
      </p>
    </>
  );
}
