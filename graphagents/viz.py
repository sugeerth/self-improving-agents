"""Self-contained HTML visualization of a trained agent graph.

`render_html(graph, history, path)` writes a single HTML file (no external
assets, works offline) with:

- the agent network: nodes sized by PageRank, colored by community,
  edges weighted by learned strength
- the training curve: mean and best reward per epoch, with a hover readout
- an analytics table (PageRank, betweenness, visits per edge)

Colors follow a validated, colorblind-safe palette; node identity is always
carried by visible labels, never color alone.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import TYPE_CHECKING

from .graph import AgentGraph

if TYPE_CHECKING:
    from .improvement import EpochStats

# Validated reference palette (see docs) — light / dark pairs.
SERIES = [("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70")]
COMMUNITY_FALLBACK = ("#898781", "#898781")

CSS = """
:root { color-scheme: light;
  --surface:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink-2:#52514e;
  --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,.1);
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --s5:#e87ba4; --s6:#008300; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  color-scheme: dark;
  --surface:#1a1a19; --page:#0d0d0d; --ink:#ffffff; --ink-2:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.1);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; --s6:#008300; } }
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface:#1a1a19; --page:#0d0d0d; --ink:#ffffff; --ink-2:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.1);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; --s6:#008300; }
body { background:var(--page); color:var(--ink); margin:0; padding:24px;
  font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:15px; margin:24px 0 8px; }
.sub { color:var(--ink-2); margin:0 0 16px; }
.card { background:var(--surface); border:1px solid var(--border);
  border-radius:8px; padding:16px; margin-bottom:16px; max-width:760px; }
svg text { fill:var(--ink-2); font:11px system-ui,sans-serif; }
svg .nodelabel { fill:var(--ink); font-weight:600; }
table { border-collapse:collapse; font-variant-numeric:tabular-nums; }
td,th { padding:3px 12px 3px 0; text-align:left; border-bottom:1px solid var(--grid); }
th { color:var(--muted); font-weight:500; }
.legend { display:flex; gap:16px; margin:0 0 8px; color:var(--ink-2); font-size:12px; }
.legend .swatch { display:inline-block; width:10px; height:10px; border-radius:2px;
  margin-right:5px; vertical-align:-1px; }
#readout { color:var(--ink-2); font-size:12px; min-height:18px; }
"""


def _node_positions(names: list[str], cx: float, cy: float, r: float) -> dict[str, tuple[float, float]]:
    positions = {}
    for i, name in enumerate(sorted(names)):
        angle = 2 * math.pi * i / max(1, len(names)) - math.pi / 2
        positions[name] = (cx + r * math.cos(angle), cy + r * math.sin(angle))
    return positions


def _network_svg(graph: AgentGraph) -> str:
    width, height = 720, 500
    positions = _node_positions(list(graph.agents), width / 2, 232, 172)
    pagerank = graph.pagerank()
    communities = graph.communities()
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="Agent graph: nodes sized by PageRank, edges by learned weight">'
    ]
    parts.append(
        '<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M0,0 L8,4 L0,8 z" fill="var(--muted)"/></marker></defs>'
    )
    for (src, dst), stats in sorted(graph.edges.items()):
        (x1, y1), (x2, y2) = positions[src], positions[dst]
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy) or 1.0
        r2 = 10 + 90 * pagerank.get(dst, 0.0)
        x2t, y2t = x2 - dx / dist * (r2 + 4), y2 - dy / dist * (r2 + 4)
        stroke = max(0.75, 5.0 * stats.weight)
        opacity = 0.25 + 0.6 * min(1.0, stats.weight)
        parts.append(
            f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2t:.0f}" y2="{y2t:.0f}" '
            f'stroke="var(--muted)" stroke-width="{stroke:.2f}" stroke-opacity="{opacity:.2f}" '
            f'marker-end="url(#arrow)"><title>{html.escape(src)} → {html.escape(dst)}: '
            f'w={stats.weight:.2f}, visits={stats.visits}</title></line>'
        )
    for name, (x, y) in positions.items():
        agent = graph.agents[name]
        radius = 10 + 90 * pagerank.get(name, 0.0)
        light, dark = SERIES[communities[name]] if communities[name] < len(SERIES) else COMMUNITY_FALLBACK
        shape_note = " (entry)" if agent.is_entry else (" (terminal)" if agent.is_terminal else "")
        parts.append(
            f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{radius:.1f}" fill="{light}" '
            f'fill-opacity="0.85" stroke="var(--surface)" stroke-width="2">'
            f'<title>{html.escape(name)}{shape_note} — pagerank {pagerank.get(name, 0):.3f}, '
            f'role: {html.escape(agent.role)}</title></circle>'
        )
        label_y = y + radius + 13 if y >= 230 else y - radius - 6
        parts.append(
            f'<text class="nodelabel" x="{x:.0f}" y="{label_y:.0f}" '
            f'text-anchor="middle">{html.escape(name)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _curve_svg(history: list["EpochStats"]) -> str:
    width, height = 720, 260
    pad_l, pad_r, pad_t, pad_b = 40, 90, 12, 28
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    n = len(history)

    def x(i: int) -> float:
        return pad_l + (plot_w * i / max(1, n - 1))

    def y(v: float) -> float:
        return pad_t + plot_h * (1.0 - max(0.0, min(1.0, v)))

    def poly(values: list[float]) -> str:
        return " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))

    means = [s.mean_reward for s in history]
    bests = [s.best_reward for s in history]
    parts = [
        f'<svg id="curve" viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="Reward per training epoch">'
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        ty = y(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{pad_l + plot_w}" y2="{ty:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{ty + 4:.1f}" text-anchor="end">{tick:g}</text>'
        )
    parts.append(
        f'<line x1="{pad_l}" y1="{y(0):.1f}" x2="{pad_l + plot_w}" y2="{y(0):.1f}" '
        f'stroke="var(--axis)" stroke-width="1"/>'
    )
    step = max(1, (n - 1) // 6 or 1)
    for i in range(0, n, step):
        parts.append(
            f'<text x="{x(i):.1f}" y="{height - 8}" text-anchor="middle">{history[i].epoch}</text>'
        )
    parts.append(f'<polyline points="{poly(bests)}" fill="none" stroke="var(--s2)" stroke-width="2"/>')
    parts.append(f'<polyline points="{poly(means)}" fill="none" stroke="var(--s1)" stroke-width="2"/>')
    if n:
        parts.append(
            f'<text x="{x(n - 1) + 8:.1f}" y="{y(means[-1]) + 4:.1f}" fill="var(--s1)">mean {means[-1]:.2f}</text>'
            f'<text x="{x(n - 1) + 8:.1f}" y="{y(bests[-1]) + 4:.1f}" fill="var(--s2)">best {bests[-1]:.2f}</text>'
        )
    parts.append(
        f'<line id="cross" x1="0" y1="{pad_t}" x2="0" y2="{pad_t + plot_h}" '
        f'stroke="var(--axis)" stroke-width="1" visibility="hidden"/>'
    )
    parts.append("</svg>")
    script = f"""
<script>
(function () {{
  var svg = document.getElementById('curve');
  var cross = document.getElementById('cross');
  var readout = document.getElementById('readout');
  var means = {means!r}, bests = {bests!r};
  var padL = {pad_l}, plotW = {plot_w}, n = {n};
  svg.addEventListener('mousemove', function (evt) {{
    var pt = new DOMPoint(evt.clientX, evt.clientY).matrixTransform(svg.getScreenCTM().inverse());
    var i = Math.round((pt.x - padL) / plotW * (n - 1));
    if (i < 0 || i >= n) return;
    cross.setAttribute('x1', padL + plotW * i / Math.max(1, n - 1));
    cross.setAttribute('x2', padL + plotW * i / Math.max(1, n - 1));
    cross.setAttribute('visibility', 'visible');
    readout.textContent = 'epoch ' + i + ' — mean reward ' + means[i].toFixed(3) + ', best ' + bests[i].toFixed(3);
  }});
  svg.addEventListener('mouseleave', function () {{
    cross.setAttribute('visibility', 'hidden'); readout.textContent = '';
  }});
}})();
</script>"""
    return "".join(parts) + script


def _edge_history_svg(edge_history: list[dict[tuple[str, str], float]]) -> str:
    """Weight trajectories for the strongest edges — watch the topology learn."""
    if not edge_history:
        return ""
    final = edge_history[-1]
    top_edges = sorted(final, key=lambda e: -final[e])[:6]
    width, height = 720, 220
    pad_l, pad_r, pad_t, pad_b = 40, 16, 12, 24
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    n = len(edge_history)

    def x(i: int) -> float:
        return pad_l + plot_w * i / max(1, n - 1)

    def y(v: float) -> float:
        return pad_t + plot_h * (1.0 - max(0.0, min(1.0, v)))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="Edge weight trajectories across epochs">'
    ]
    for tick in (0.0, 0.5, 1.0):
        ty = y(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{pad_l + plot_w}" y2="{ty:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{ty + 4:.1f}" text-anchor="end">{tick:g}</text>'
        )
    legend = ['<div class="legend">']
    for slot, edge in enumerate(top_edges, start=1):
        points = " ".join(
            f"{x(i):.1f},{y(snapshot.get(edge, 0.0)):.1f}"
            for i, snapshot in enumerate(edge_history)
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="var(--s{slot})" '
            f'stroke-width="2"><title>{html.escape(edge[0])} → {html.escape(edge[1])}'
            f'</title></polyline>'
        )
        legend.append(
            f'<span><span class="swatch" style="background:var(--s{slot})"></span>'
            f"{html.escape(edge[0])} &rarr; {html.escape(edge[1])}</span>"
        )
    legend.append("</div>")
    parts.append("</svg>")
    return "".join(legend) + "".join(parts)


def _routes_table(routes: dict[str, list[str]]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(task_type)}</td>"
        f"<td>{html.escape(' → '.join(route))}</td></tr>"
        for task_type, route in sorted(routes.items())
    )
    return f"<table><tr><th>task type</th><th>learned route (greedy)</th></tr>{rows}</table>"


def _analytics_table(graph: AgentGraph) -> str:
    pagerank = graph.pagerank()
    betweenness = graph.bottlenecks()
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{html.escape(graph.agents[name].role)}</td>"
        f"<td>{pagerank.get(name, 0):.3f}</td><td>{betweenness.get(name, 0):.1f}</td></tr>"
        for name in sorted(graph.agents, key=lambda item: -pagerank.get(item, 0))
    )
    return (
        "<table><tr><th>agent</th><th>role</th><th>pagerank</th><th>betweenness</th></tr>"
        f"{rows}</table>"
    )


def render_html(
    graph: AgentGraph,
    history: list["EpochStats"],
    path: str | Path,
    edge_history: list[dict[tuple[str, str], float]] | None = None,
    routes: dict[str, list[str]] | None = None,
) -> Path:
    """Write the report; returns the output path.

    Optional extras: `edge_history` (from SelfImprovementLoop.edge_history)
    adds a weight-trajectory chart; `routes` adds a learned-routes table.
    """
    improvement = ""
    if history:
        improvement = (
            f"mean reward {history[0].mean_reward:.3f} (epoch {history[0].epoch}) "
            f"&rarr; {history[-1].mean_reward:.3f} (epoch {history[-1].epoch})"
        )
    edge_card = ""
    if edge_history:
        edge_card = (
            '<div class="card"><h2 style="margin-top:0">Edge weights over time</h2>'
            '<p class="sub">The six strongest learned edges. Rising lines are '
            "routes the graph discovered; falling lines are routes it abandoned.</p>"
            f"{_edge_history_svg(edge_history)}</div>"
        )
    routes_card = ""
    if routes:
        routes_card = (
            '<div class="card"><h2 style="margin-top:0">Learned routes</h2>'
            f"{_routes_table(routes)}</div>"
        )
    doc = f"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Graph agents report</title><style>{CSS}</style></head>
<body>
<h1>Self-improving graph agents</h1>
<p class="sub">{len(graph.agents)} agents &middot; {len(graph.edges)} edges &middot; {improvement}</p>
<div class="card"><h2 style="margin-top:0">Training curve</h2>
<div class="legend">
  <span><span class="swatch" style="background:var(--s1)"></span>mean reward</span>
  <span><span class="swatch" style="background:var(--s2)"></span>best reward</span>
</div>
{_curve_svg(history)}<div id="readout"></div></div>
{edge_card}
<div class="card"><h2 style="margin-top:0">Agent network</h2>
<p class="sub">Node size = PageRank &middot; node color = community &middot;
edge thickness = learned weight. Hover for details.</p>
{_network_svg(graph)}</div>
{routes_card}
<div class="card"><h2 style="margin-top:0">Analytics</h2>{_analytics_table(graph)}</div>
</body></html>"""
    out = Path(path)
    out.write_text(doc)
    return out
