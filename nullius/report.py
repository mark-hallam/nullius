"""Render a run's ledger (verdicts.json) as a self-contained HTML page."""
from __future__ import annotations

import html
import json
from pathlib import Path

CSS = """
:root{color-scheme:light dark;--bg:light-dark(#e7e4df,#171513);--panel:light-dark(#fff,#221f1c);
--ink:light-dark(#121110,#ece8e2);--muted:light-dark(#5a554e,#a59e95);--rule:light-dark(#cbc5bc,#3b3631);
--brick:light-dark(#c8371e,#e8603f)}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;
padding:clamp(20px,4vw,48px) max(5vw,16px)}
main{max-width:1180px;margin:0 auto}
h1{font-size:clamp(30px,4vw,44px);line-height:1.05;letter-spacing:-.02em;margin:0 0 8px}
.figs{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 24px}
.fig{background:var(--panel);border:1px solid var(--rule);padding:8px 14px}
.fig b{font-size:26px;display:block}.fig.k b{color:var(--brick)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--panel);border:1px solid var(--rule)}
th,td{text-align:left;vertical-align:top;padding:9px 11px;border-bottom:1px solid var(--rule)}
th{font-size:14px;color:var(--muted);border-bottom:2px solid var(--ink)}
code{font:14px ui-monospace,Menlo,monospace;overflow-wrap:anywhere}
.x{color:var(--brick);font-weight:600}.ok{font-weight:700}
details{margin:10px 0;background:var(--panel);border:1px solid var(--rule);padding:10px 14px}
summary{cursor:pointer;font-weight:600}
small,.muted{color:var(--muted)}
"""


def _gate(v, name):
    return next((g for g in v["gates"] if g["gate"] == name), None)


def _cell(g):
    if g is None:
        return '<td class="muted">not run</td>'
    m = g["metrics"]
    if g["gate"] == "data" and "chi2_per_dof" in m:
        text = f"χ²/ν {m['chi2_per_dof']:.3g}"
    elif g["gate"] == "simulation" and "n_checks" in m:
        text = f"{m['n_checks'] - m['n_failed']}/{m['n_checks']}"
    else:
        text = "proved" if g["passed"] else "rejected"
    return f'<td class="{"" if g["passed"] else "x"}">{"" if g["passed"] else "✗ "}{html.escape(text)}</td>'


def render(ledger: Path) -> str:
    data = json.loads(Path(ledger).read_text())
    V = data["verdicts"]
    e = html.escape
    counts = {g: sum(v["killed_by"] == g for v in V) for g in ("formal", "data", "simulation")}
    surv = [v for v in V if v["survived"]]
    best = min(surv, key=lambda v: v["bic"] if v["bic"] is not None else 1e99)["id"] if surv else None
    rows, details = [], []
    for v in V:
        verdict = (f'<td class="ok">Survives{" (best)" if v["id"] == best else ""}</td>' if v["survived"]
                   else f'<td class="x">Killed by {"Lean" if v["killed_by"] == "formal" else v["killed_by"]}</td>')
        fit = "; ".join(f"{k} = {a:.6g} ± {b:.2g}" for k, (a, b) in v["fitted"].items())
        rows.append(f"<tr><td><b>{e(v['id'])} {e(v['name'])}</b><br><code>{e(v['expression'])}</code>"
                    f"{'<br><small>' + e(fit) + '</small>' if fit else ''}</td>"
                    f"{_cell(_gate(v, 'formal'))}{_cell(_gate(v, 'data'))}{_cell(_gate(v, 'simulation'))}{verdict}</tr>")
        parts = [f"<p>{e(v['reason'])}</p>"]
        if v.get("rationale"):
            parts.append(f"<p class='muted'>Proposer's rationale: {e(v['rationale'])}</p>")
        for g in v["gates"]:
            parts.append(f"<p><b>{e(g['gate'])}</b>: {e(g['summary'])}</p>")
            if g["checks"]:
                parts.append("<div class='scroll'><table><tr><th>Simulation check</th><th>Predicted</th><th>Reference</th>"
                             "<th>Error</th><th></th></tr>" + "".join(
                                 f"<tr><td>{e(c['name'])}</td><td>{c['predicted']:.6g}</td><td>{c['reference']:.6g}</td>"
                                 f"<td>{100 * c['rel_err']:+.3g}%</td><td>{'✓' if c['passed'] else '✗'}</td></tr>"
                                 for c in g["checks"]) + "</table></div>")
            if g["gate"] == "formal" and g["metrics"].get("proof_file"):
                parts.append(f"<p class='muted'>Re-check: <code>lean {e(Path(g['metrics']['proof_file']).name)}</code></p>")
        details.append(f"<details><summary>{e(v['id'])} {e(v['name'])}</summary>{''.join(parts)}</details>")
    return (f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{e(data.get('title', data['pack']))}</title><style>{CSS}</style><main>"
            f"<h1>{e(data.get('title', data['pack']))}</h1>"
            f"<div class='figs'><div class='fig'><b>{len(V)}</b>laws judged</div>"
            f"<div class='fig k'><b>{counts['formal']}</b>killed by Lean</div>"
            f"<div class='fig k'><b>{counts['data']}</b>killed by data</div>"
            f"<div class='fig k'><b>{counts['simulation']}</b>killed by simulation</div>"
            f"<div class='fig'><b>{len(surv)}</b>survive</div></div>"
            f"<div class='scroll'><table><tr><th>Law</th><th>Lean</th><th>Data</th><th>Simulation</th><th>Verdict</th></tr>"
            f"{''.join(rows)}</table></div><h2>Details</h2>{''.join(details)}"
            f"<p class='muted'>Generated by Nullius.</p></main>")


def write(run_dir: Path) -> Path:
    out = Path(run_dir) / "report.html"
    out.write_text(render(Path(run_dir) / "verdicts.json"))
    return out
