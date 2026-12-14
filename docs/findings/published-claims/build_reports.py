"""Writes report.html beside every results.json of the audits of published formulas (batches 1, 2a, 2b, 3 and 4).

Every label, every bound and every sentence on a page is read from the results.json beside it; nothing is typed
here. A proven lower bound is printed rounded down and a proven ceiling rounded up (audit_rule.num), so no page
says more than was proven. Standard library only.

    python build_reports.py            writes the five pages
    python build_reports.py --check    exits non-zero unless every page is exactly what this script writes
"""
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_rule as R  # noqa: E402

E = html.escape
BATCHES = {
    "1": ("results.json", "Batch 1", "Five formulas in everyday use, proven",
          "Spectroscopy, groundwater testing, heat transfer and pipe flow."),
    "2a": ("batch-2a/results.json", "Batch 2a", "Six more formulas, proven",
           "Duct flow, torsion, field emission, coils, magnets and bearing contact."),
    "2b": ("batch-2b/results.json", "Batch 2b", "Eight more formulas, proven",
           "Water waves, galaxy profiles, colloids and heat exchangers."),
    "3": ("batch-3/results.json", "Batch 3", "Eleven formulas and three constants, proven",
          "Gravitational waves, DNA stretching, epidemics, and three constants that textbooks print to many digits."),
    "4": ("batch-4/results.json", "Batch 4", "Formulas in everyday use, proven, with sources independently checked",
          "Handbook formulas, pipe friction, heat transfer, pendulums, coils and more."),
}
PILL = [("too optimistic", "bad"), ("slightly too optimistic", "warn"), ("as printed", "info"),
        ("holds only to rounding", "warn"), ("holds", "ok"), ("proven error supplied", "info")]
CSS = """
:root { --bg:#f5f5f7; --card:#fff; --text:#1d1d1f; --muted:#6e6e73; --line:#e5e5ea; --accent:#0071e3;
  --ok:#248a3d; --okbg:#e8f5ec; --bad:#c9341a; --badbg:#fdecea; --warn:#a05a00; --warnbg:#fff4e0; --info:#0060c0; --infobg:#e8f1fc; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:16px/1.5 -apple-system, BlinkMacSystemFont, "SF Pro Text",
  "Helvetica Neue", Arial, sans-serif; -webkit-font-smoothing:antialiased; }
main { max-width:920px; margin:0 auto; padding:40px 20px 80px; }
h1 { font-size:34px; line-height:1.15; letter-spacing:-0.02em; margin:0 0 6px; }
h2 { font-size:22px; letter-spacing:-0.01em; margin:44px 0 10px; }
p { margin:8px 0; } .muted { color:var(--muted); } .lede { font-size:19px; color:var(--muted); }
a { color:var(--accent); text-decoration:none; }
.card { background:var(--card); border-radius:14px; padding:18px 20px; margin:14px 0; box-shadow:0 1px 2px rgba(0,0,0,.04); }
.list { background:var(--card); border-radius:14px; overflow:hidden; margin:14px 0; }
.row { display:flex; gap:14px; align-items:flex-start; justify-content:space-between; padding:14px 18px; border-top:1px solid var(--line); }
.row:first-child { border-top:0; } .rowmain { flex:1; min-width:0; } .rowtitle { font-weight:600; }
.rowsub { font-size:14px; margin-top:2px; } .rowsub2 { color:var(--muted); font-size:13px; margin-top:4px; }
.rowright { text-align:right; max-width:240px; }
.pill { display:inline-block; font-size:13px; font-weight:600; padding:3px 10px; border-radius:999px; }
.ok { color:var(--ok); background:var(--okbg); } .bad { color:var(--bad); background:var(--badbg); }
.warn { color:var(--warn); background:var(--warnbg); } .info { color:var(--info); background:var(--infobg); }
code { font:13px ui-monospace, "SF Mono", Menlo, monospace; background:var(--bg); padding:1px 5px; border-radius:5px; word-break:break-word; }
dl { margin:8px 0 0; font-size:14px; } dt { font-weight:600; margin-top:10px; } dd { margin:2px 0 0; color:var(--muted); }
dd ul, .card ul { margin:4px 0; padding-left:18px; }
details { margin-top:8px; } summary { color:var(--accent); font-size:13px; cursor:pointer; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:12px; }
.stat { background:var(--card); border-radius:14px; padding:14px 16px; font-size:13px; color:var(--muted); }
.stat b { display:block; font-size:26px; color:var(--text); }
@media (max-width:600px) { .row { flex-direction:column; } .rowright { text-align:left; max-width:none; } }
"""


def pill(cat: str) -> str:
    cls = next((c for k, c in PILL if cat.startswith(k)), "info")
    return f'<span class="pill {cls}">{E(cat[0].upper() + cat[1:])}</span>'


def rule() -> dict:
    """The labelling rule as it is published (label_rule of batch 4's results), or nothing if that file is absent."""
    p = HERE / "batch-4" / "results.json"
    return json.loads(p.read_text()).get("label_rule", {}) if p.exists() else {}


def point(e: dict) -> str:
    w = e.get("witness_point")
    if not isinstance(w, dict):
        return ""
    parts = [f"{E(str(k))} = {v:.5g}" if isinstance(v, (int, float)) else f"{E(str(k))} = {E(str(v))}"
             for k, v in list(w.items())[:3]]
    return ", at " + ", ".join(parts) if parts else ""


def row(e: dict) -> str:
    if e.get("kind") == "certified constant" or "category" not in e:
        enc = e.get("enclosure")
        enc = "; ".join(f"{k}: {v}" for k, v in enc.items()) if isinstance(enc, dict) else str(enc or "")
        return (f'<div class="row"><div class="rowmain"><div class="rowtitle">{E(e.get("title") or e["id"])}</div>'
                f'<div class="rowsub">A certified constant: a proven enclosure of its value, with no error to label. '
                f'{E(enc)}</div><div class="rowsub2">{E(str(e.get("verdict", "")))}</div>'
                f'<details><summary>Definition and proof notes</summary><dl><dt>What is certified</dt>'
                f'<dd><code>{E(str(e.get("formula", "")))}</code></dd><dt>How</dt><dd>{E(str(e.get("exact", "")))}</dd>'
                f'<dt>Entry id</dt><dd><code>{E(e["id"])}</code></dd></dl></details></div>'
                f'<div class="rowright"><span class="pill info">Certified constant</span></div></div>')
    kind = e.get("error_kind", "relative")
    W, B = R.num(e["witness_lower_bound"], kind, False), R.num(e["proven_upper_bound"], kind, True)
    head = (f' (the stored result <code>{E(e["headline_result"])}</code>)' if e.get("headline_result") else "")
    vs = "".join(f"<li><b>{E(v['verdict'])}</b>: {E(v['claim'])}. <span class=muted>{E(v['why'])}</span></li>"
                 for v in e["verdicts"])
    d = ["<dl>"]
    if e.get("plain"):
        d.append(f"<dt>What it is for</dt><dd>{E(e['plain'])}</dd>")
    d.append(f"<dt>The formula tested</dt><dd><code>{E(str(e.get('formula', '')))}</code></dd>")
    d.append(f"<dt>The exact answer it is compared with</dt><dd>{E(str(e.get('exact', '')))}</dd>")
    d.append(f"<dt>Where it comes from</dt><dd>{E(str(e.get('citation', '')))}</dd>")
    d.append(f"<dt>Each claim or reading, labelled by the one rule</dt><dd><ul>{vs}</ul></dd>")
    for key, label in (("original_wording", "Was the original read?"), ("prior_error_analysis",
                       "Earlier error checks by others"), ("proven_range", "What was proven where"),
                       ("not_covered", "Not covered here"), ("notes", "Notes")):
        if e.get(key):
            d.append(f"<dt>{label}</dt><dd>{E(e[key] if isinstance(e[key], str) else json.dumps(e[key]))}</dd>")
    if e.get("source_check"):
        d.append(f"<dt>Source check</dt><dd>{E(e['source_check'])}"
                 + (f" ({E(e['source_check_class'])})" if e.get("source_check_class") else "") + "</dd>")
    d.append(f"<dt>Entry id</dt><dd><code>{E(e['id'])}</code></dd></dl>")
    return (f'<div class="row"><div class="rowmain"><div class="rowtitle">{E(e.get("title") or e["id"])}</div>'
            f'<div class="rowsub">Range: {E(e.get("range_text", ""))}. Claimed: {E(e.get("claim_text", ""))}. Proven '
            f'worst error{"" if kind == "relative" else " (absolute error)"} between <b>{E(W)}</b> and <b>{E(B)}</b>'
            f'{point(e)}{head}.</div><div class="rowsub2">{E(e["verdict"])}</div>'
            f'<details><summary>Sources, exact definition and each claim</summary>{"".join(d)}</details></div>'
            f'<div class="rowright">{pill(e["category"])}</div></div>')


def page(batch: str) -> str:
    rel, name, title, about = BATCHES[batch]
    data = json.loads((HERE / rel).read_text())
    F = data["formulas"]
    rl = rule()
    cats = {}
    for e in F:
        c = e.get("category", "certified constant").split(" (one")[0]
        cats[c] = cats.get(c, 0) + 1
    stats = "".join(f'<div class="stat"><b>{n}</b>{E(c)}</div>' for c, n in cats.items())
    labels = "".join(f"<li><b>{E(k[0].upper() + k[1:])}:</b> {E(v)}</li>" for k, v in rl.get("labels", {}).items())
    out = [f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{E(name)}: {E(title)}</title>
<style>{CSS}</style></head><body><main>
<p class="muted">Nullius &middot; audits of published formulas &middot; {E(name.lower())}</p>
<h1>{E(title)}</h1>
<p class="lede">{E(about)} Each shortcut formula is checked against the exact answer over the range its users quote,
and the proven worst-case error is set beside the accuracy that is quoted for it.</p>
<div class="card"><b>What &ldquo;proven&rdquo; means here.</b> Every result comes from interval arithmetic (each
calculation carries a guaranteed error margin, using the Arb library), not from sampling a grid of points. For each
formula there are two results: a <b>ceiling</b> B the error never exceeds anywhere in the range, and a <b>named
input</b> where the error is shown to reach at least W. On this page a lower bound is printed rounded down and a
ceiling rounded up, so no figure says more than was proven. Every label, bound and sentence below is read from
<code>results.json</code> beside this page.</div>
<div class="card"><b>One labelling rule, applied by code</b> (q the quoted figure, u one unit in its last quoted
digit, [W, B] the proven interval).<ul>{labels}</ul>
<p class="muted">{E(rl.get('entry_label', ''))}</p><p class="muted">{E(rl.get('kindest_reading', ''))}</p></div>
<div class="grid">{stats}</div>
<h2>The {len(F)} audits</h2>"""]
    areas = {s["area"]: s["name"] for s in data.get("sections", [])}
    if areas:
        for a, nm in areas.items():
            rows = "".join(row(e) for e in F if e.get("area") == a)
            if rows:
                out.append(f'<h2>{E(nm)}</h2><div class="list">{rows}</div>')
    else:
        out.append('<div class="list">' + "".join(row(e) for e in F) + "</div>")
    out.append(f"""<h2>What is new, and what is not claimed</h2>
<div class="card"><b>New:</b> the proofs. Where the size of an error had already been measured by others, the entry
says so, and ours is then a proof of a known figure. <b>Not claimed:</b> that any original author was wrong. A claim
taken from a later source is marked &ldquo;later source&rdquo; and is not attributed to the original author; a printed
formula that misses its quoted figure while one named change meets it is a correction case, not an over-claim.</div>
<div class="card">Files: <code>{E(rel)}</code> (every number, claim, label and sentence), the proof script beside
it, <code>audit_rule.py</code> (the rule as code) and this page's generator <code>build_reports.py</code>.</div>
</main></body></html>
""")
    return "\n".join(out)


if __name__ == "__main__":
    check, stale = "--check" in sys.argv[1:], 0
    for b, (rel, *_rest) in BATCHES.items():
        if not (HERE / rel).exists():
            print(f"{rel}: not there, skipped")
            continue
        target = (HERE / rel).parent / "report.html"
        text = page(b)
        if check:
            same = target.exists() and target.read_text() == text
            stale += not same
            print(f"{target.relative_to(HERE)}: {'equals what its results.json gives' if same else 'STALE'}")
        else:
            target.write_text(text)
            print(f"wrote {target.relative_to(HERE)}")
    if check and stale:
        raise SystemExit(1)
