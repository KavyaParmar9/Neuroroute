"""Accuracy vs latency and vs cost for every held-out system -> docs/img/frontier.svg (no plotting deps)."""
import math

from bench.run import summary
from neuroroute.infra import ROOT

# system -> (label, group, label offset in the latency panel, label offset in the cost panel)
SYSTEMS = {
    "fixed:S": ("fixed 0.6B", "fixed", (10, 4, "start"), (10, 4, "start")),
    "fixed:M": ("fixed 4B", "fixed", (-10, 4, "end"), (10, 4, "start")),
    "fixed:L": ("fixed 8B", "fixed", (-10, 4, "end"), (0, -10, "middle")),
    "fixed:L+rag": ("fixed 8B + retrieval", "fixed", (-10, -6, "end"), (10, 4, "start")),
    "fixed:L+think": ("fixed 8B + reasoning", "fixed", (-10, 4, "end"), (10, 4, "start")),
    "router:learned+local": ("NeuroRoute, local only", "local", (10, 16, "start"), (-10, 4, "end")),
    "fixed:XL": ("fixed gpt-oss-20b", "fixed", (0, 22, "middle"), (0, 20, "middle")),
    "fixed:XXL": ("fixed gpt-oss-120b", "fixed", (0, 36, "middle"), (10, 4, "start")),
    "fixed:XXL+rag": ("fixed 120B + retrieval", "fixed", (-10, -6, "end"), (-10, 4, "end")),
    "router:learned": ("NeuroRoute, cloud allowed", "cloud", (10, 4, "start"), (-10, -8, "end")),
}
GROUPS = {"fixed": ("Fixed pipeline", "circle"), "local": ("NeuroRoute, local only", "square"),
          "cloud": ("NeuroRoute, cloud allowed", "diamond")}

W, H, PW, PH, L, T, GAP = 960, 400, 380, 270, 64, 56, 100
Y0, Y1 = 0.35, 0.95


def marker(shape, x, y, cls):
    if shape == "circle":
        return f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>'
    if shape == "square":
        return f'<rect class="{cls}" x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="1.5"/>'
    return f'<path class="{cls}" d="M{x:.1f},{y - 7:.1f} L{x + 7:.1f},{y:.1f} L{x:.1f},{y + 7:.1f} L{x - 7:.1f},{y:.1f} Z"/>'


def panel(ox, rows, xkey, xmap, ticks, fmt, title, lab_idx):
    out = [f'<text class="t2" x="{ox}" y="{T - 18}">{title}</text>']
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        y = T + PH * (Y1 - v) / (Y1 - Y0)
        out += [f'<line class="grid" x1="{ox}" x2="{ox + PW}" y1="{y:.1f}" y2="{y:.1f}"/>',
                f'<text class="ax" x="{ox - 8}" y="{y + 4:.1f}" text-anchor="end">{v:.0%}</text>']
    for v in ticks:
        x = ox + xmap(v) * PW
        out.append(f'<text class="ax" x="{x:.1f}" y="{T + PH + 18}" text-anchor="middle">{fmt(v)}</text>')
    out.append(f'<line class="base" x1="{ox}" x2="{ox + PW}" y1="{T + PH}" y2="{T + PH}"/>')
    for sysname, r in rows.items():
        label, group, *offs = SYSTEMS[sysname]
        x, y = ox + xmap(r[xkey]) * PW, T + PH * (Y1 - r["accuracy"]) / (Y1 - Y0)
        dx, dy, anchor = offs[lab_idx]
        out.append(f'<g><title>{label}: {r["accuracy"]:.1%}, {r["mean_latency_s"]:.2f} s, '
                   f'${r["cost_per_1k_queries_usd"]:.4f} per 1k queries</title>'
                   + marker(GROUPS[group][1], x, y, group)
                   + f'<text class="lab" x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}">{label}</text></g>')
    return out


def main():
    s = summary("heldout")
    rows = {k: s.loc[k] for k in SYSTEMS if k in s.index}
    lo, hi = math.log10(0.5), math.log10(150)
    lat = panel(L, rows, "mean_latency_s", lambda v: (math.log10(v) - lo) / (hi - lo), (1, 3, 10, 30, 100),
                lambda v: f"{v} s", "Accuracy vs mean latency (log scale)", 0)
    cmax = 0.17
    cost = panel(L + PW + GAP, rows, "cost_per_1k_queries_usd", lambda v: v / cmax, (0, 0.05, 0.10, 0.15),
                 lambda v: f"${v:.2f}", "Accuracy vs shadow cost per 1,000 queries", 1)
    legend, lx = [], L
    for g, (name, shape) in GROUPS.items():
        legend.append(marker(shape, lx + 6, H - 20, g) + f'<text class="lab" x="{lx + 18}" y="{H - 16}">{name}</text>')
        lx += 230
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="12">
<style>
  .bg {{ fill: #ffffff; }} .t1 {{ fill: #191919; font-size: 15px; font-weight: 600; }} .t2 {{ fill: #191919; font-size: 13px; font-weight: 600; }}
  .ax {{ fill: #666666; font-size: 11px; }} .lab {{ fill: #191919; }} .grid {{ stroke: #e6e6e6; stroke-width: 1; }}
  .base {{ stroke: #b3b3b3; stroke-width: 1; }}
  .fixed {{ fill: #257de0; }} .local {{ fill: #f47230; }} .cloud {{ fill: #00b894; }}
  circle, rect, path {{ stroke: #ffffff; stroke-width: 2; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill: #191919; }} .t1, .t2, .lab {{ fill: #efefef; }} .ax {{ fill: #9c9c9c; }}
    .grid {{ stroke: #333333; }} .base {{ stroke: #555555; }}
    .fixed {{ fill: #338ced; }} .local {{ fill: #e76624; }} .cloud {{ fill: #00a888; }}
    circle, rect, path {{ stroke: #191919; }}
  }}
</style>
<rect class="bg" width="{W}" height="{H}" rx="8"/>
<text class="t1" x="{L - 40}" y="22">Held-out accuracy (185 queries) — up and to the left is better</text>
{chr(10).join(lat + cost + legend)}
</svg>
"""
    out = ROOT / "docs" / "img" / "frontier.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
