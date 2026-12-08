"""Old formula against new, for every finding: a Lean check of both and their error against exact theory.

For each finding this script
  1. sends the formula in general use and the new closed form to the Lean kernel (dimensional homogeneity;
     the certificate of each verdict is written to docs/findings/lean/), where the old formula is checked
     twice when it was published with bare numbers: as printed, and with its numbers given their units;
  2. evaluates both on the pack's dense grid of exact values;
  3. writes docs/findings/comparison.json, docs/findings/LEAN-CHECKS.md and docs/findings/old-vs-new.html.

Run from a checkout:  python scripts/compare_findings.py
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nullius.engine import Candidate, Model, judge_many  # noqa: E402
from nullius.packs import (PACKS, einstein_relation, hall_factor, lorenz_scattering, lorenz_seebeck,  # noqa: E402
                           pisarenko, seebeck_mass, weighted_mobility)

OUT = ROOT / "docs" / "findings"
K_E = lorenz_seebeck.K_E
UV = 1e6
L_UNIT, S_UNIT = "kg**2*m**4/(s**6*A**2*K**2)", "kg*m**2/(s**3*A*K)"
KIM = {"A": {"unit": L_UNIT, "guess": 1.5e-8}, "B": {"unit": L_UNIT, "guess": 1e-8}, "S0": {"unit": S_UNIT, "guess": 116e-6}}
KIM_TEXT = "L = 1.5 + exp(-|S|/116), L in 1e-8 W Ohm K^-2, S in uV/K"


def cands(name):
    spec = json.loads((ROOT / "candidates" / (name.replace("-", "_") + ".json")).read_text())
    return {c["id"]: c for c in spec["candidates"]}


def grid_s(pack_mod, scale=1.0, extra=None):
    """Dense exact grid of a pack whose only varying input is S."""
    S, y = pack_mod.dense()
    X = {"S": S}
    if extra:
        X.update({k: np.full(len(S), v) for k, v in extra.items()})
    return X, y * scale, S * UV


def spec():
    ls, wm, hf, sm, pk, er = cands("lorenz-seebeck"), cands("weighted-mobility"), cands("hall-factor"), \
        cands("seebeck-mass"), cands("pisarenko"), cands("einstein-relation")
    lp, li = cands("lorenz-polar"), cands("lorenz-impurity")
    kim_literal = "1.5e-8 + 1e-8*exp(-S/116e-6)"
    kim_units = {"expression": "A + B*exp(-S/S0)", "params": KIM}
    out = []

    X, y, x = grid_s(lorenz_seebeck)
    out.append(dict(key="lorenz", pack="lorenz-seebeck", title="Lorenz number from the Seebeck coefficient",
                    doc="lorenz-seebeck.md", X=X, y=y, x=x, xlabel="Seebeck coefficient S (µV/K)", xlog=False, xmax=600,
                    old=[dict(label="Kim et al. 2015", text=KIM_TEXT, literal=kim_literal, **kim_units)],
                    new=[dict(label="Nullius 2026", **ls["L7"])]))
    X, y, x = grid_s(weighted_mobility, weighted_mobility.prefactor(weighted_mobility.SIGMA0, weighted_mobility.T0),
                     {"sigma": weighted_mobility.SIGMA0, "T": weighted_mobility.T0})
    out.append(dict(key="weighted-mobility", pack="weighted-mobility", title="Weighted mobility",
                    doc="weighted-mobility.md", X=X, y=y, x=x, xlabel="Seebeck coefficient S (µV/K)", xlog=False, xmax=600,
                    old=[dict(label="Snyder et al. 2020", text="logistic join of exp(s-2) and 3s/pi^2, s = S e/k_B", **wm["W1"])],
                    new=[dict(label="Nullius 2026", **wm["W5"])]))
    X, y, x = grid_s(hall_factor)
    out.append(dict(key="hall-factor", pack="hall-factor", title="Hall factor", doc="hall-factor.md", X=X, y=y, x=x,
                    xlabel="Seebeck coefficient S (µV/K)", xlog=False, xmax=600,
                    old=[dict(label="Lim et al. 2022", text="r_H = 1.17 - 0.216/(1 + exp((|S| - 101)/67.1)), S in uV/K",
                              literal="1.17 - 0.216/(1 + exp((S - 101e-6)/67.1e-6))", **hf["R1"]),
                         dict(label="r_H = 1", **hf["R2"]), dict(label="r_H = 3π/8", **hf["R3"])],
                    new=[dict(label="Nullius 2026, short", **hf["R7"]), dict(label="Nullius 2026, precise", **hf["R8"])]))
    X, y, x = grid_s(seebeck_mass, seebeck_mass.prefactor(seebeck_mass.N0, seebeck_mass.T0),
                     {"n_H": seebeck_mass.N0, "T": seebeck_mass.T0})
    out.append(dict(key="seebeck-mass", pack="seebeck-mass", title="Seebeck effective mass", doc="seebeck-mass.md",
                    X=X, y=y, x=x, xlabel="Seebeck coefficient S (µV/K)", xlog=False, xmax=600,
                    old=[dict(label="Snyder et al. 2022", text="fit with logistic switches in (s - 1/s)", **sm["E1"])],
                    new=[dict(label="Nullius 2026 (campaign)", **sm["E7"]), dict(label="Nullius 2026, short", **sm["E6"])]))
    Xp, yp = pisarenko.dense()
    out.append(dict(key="pisarenko", pack="pisarenko", title="Seebeck coefficient from carrier density (Pisarenko relation)",
                    doc="pisarenko.md", X=Xp, y=yp, x=Xp["n"] / pisarenko.NC0, xlabel="carrier density n / N_c", xlog=True,
                    xrange=(1e-3, 1e3),
                    old=[dict(label="Pisarenko's formula", **pk["P1"]), dict(label="degenerate (Mott) formula", **pk["P2"])],
                    new=[dict(label="Nullius 2026", **pk["P6"])]))
    for lam, cc, nm in ((1, lp, "polar-optical-like scattering"), (2, li, "ionised-impurity scattering")):
        pack = PACKS[lorenz_scattering.NAMES[lam][0]]
        Xl, yl = pack.simulate.__closure__ and _dense_of(pack)
        out.append(dict(key=f"lorenz-lam{lam}", pack=pack.name, title=f"Lorenz number, {nm}", doc="lorenz-other-scattering.md",
                        X=Xl, y=yl, x=Xl["S"] * UV, xlabel="Seebeck coefficient S (µV/K)", xlog=False, xmax=600,
                        old=[dict(label="Kim et al. 2015 (acoustic formula)", text=KIM_TEXT, literal=kim_literal, **kim_units)],
                        new=[dict(label="Nullius 2026", **cc[f"S{lam}7"])]))
    Xe, ye = einstein_relation.dense()
    out.append(dict(key="einstein", pack="einstein-relation", title="Einstein relation: diffusion coefficient over mobility",
                    doc="einstein-relation.md", X=Xe, y=ye, x=Xe["n"] / einstein_relation.NC0, xlabel="carrier density n / N_c",
                    xlog=True, xrange=(1e-3, 1e3),
                    old=[dict(label="classical Einstein relation", **er["D1"]), dict(label="degenerate limit", **er["D2"])],
                    new=[dict(label="Nullius 2026", **er["D6"])]))
    return out


def _dense_of(pack):
    """The dense exact grid captured by a pack built with nullius.packs._exact.simulate_exact."""
    for cell in pack.simulate.__closure__:
        f = cell.cell_contents
        if callable(f) and getattr(f, "__name__", "") == "dense":
            return f()
    raise RuntimeError(f"no dense grid in {pack.name}")


def evaluate(pack, law, X):
    cand = Candidate("x", law["label"], law["expression"], law.get("params") or {})
    model = Model(pack, cand)
    model.exact = True
    theta = [float(v["guess"]) for v in (law.get("params") or {}).values()]
    with np.errstate(all="ignore"):
        return model(X, theta)


def lean_check(pack, items, workdir):
    """items: [(file stem, expression, params)] -> {stem: (verdict, theorem, file)}."""
    cs = [Candidate(stem, stem, expr, params or {}) for stem, expr, params in items]
    out = {}
    for c, v in zip(cs, judge_many(pack, cs, pack.load(), workdir)):
        g = v["gates"][0]
        cert = g["metrics"].get("certificate")
        dest = None
        if cert:
            dest = OUT / "lean" / f"{c.id}.lean"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(Path(g["metrics"]["proof_file"]).read_text())
        verdict = "proved homogeneous" if g["passed"] else ("proved NOT homogeneous" if cert else "could not be read")
        out[c.id] = dict(verdict=verdict, theorem=cert, file=dest.name if dest else None,
                         why="" if g["passed"] else g["summary"].split(": ", 1)[-1][:160])
    return out


def svg(f):
    W, H, L, R, T, B = 720, 300, 58, 14, 14, 42
    lo, hi = -4.0, 3.0                                    # log10 of the error in per cent
    if f["xlog"]:
        a, b = np.log10(f["xrange"][0]), np.log10(f["xrange"][1])
        px = lambda v: L + (np.log10(v) - a) / (b - a) * (W - L - R)
        ticks = [(10.0 ** k, f"10{sup(k)}") for k in range(int(a), int(b) + 1)]
        keep = (f["x"] >= f["xrange"][0]) & (f["x"] <= f["xrange"][1])
    else:
        px = lambda v: L + v / f["xmax"] * (W - L - R)
        ticks = [(v, str(v)) for v in range(0, int(f["xmax"]) + 1, 100)]
        keep = (f["x"] >= 2) & (f["x"] <= f["xmax"])
    py = lambda e: T + (hi - np.log10(min(max(e, 10 ** lo), 10 ** hi))) / (hi - lo) * (H - T - B)
    order = np.argsort(f["x"][keep])
    xs = f["x"][keep][order]
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(f["title"])}: error of old and new formula">']
    for v, lab in ((1000, "1000%"), (100, "100%"), (10, "10%"), (1, "1%"), (0.1, "0.1%"), (0.01, "0.01%"), (0.001, "0.001%"), (0.0001, "")):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" class="grid"/>'
                     f'<text x="{L - 8}" y="{py(v) + 4:.1f}" text-anchor="end" class="ax">{lab}</text>')
    for v, lab in ticks:
        parts.append(f'<text x="{px(v):.1f}" y="{H - B + 17}" text-anchor="middle" class="ax">{lab}</text>')
    parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle" class="ax">{html.escape(f["xlabel"])}</text>')

    def path(err, cls):
        e = err[keep][order]
        d, pen = [], False
        for a_, b_ in zip(xs, e):
            if not np.isfinite(b_):
                pen = False
                continue
            d.append(("L" if pen else "M") + f"{px(a_):.1f},{py(b_):.1f}")
            pen = True
        return f'<path d="{" ".join(d)}" class="{cls}"/>'
    for i, o in enumerate(f["old"]):
        parts.append(path(o["err"], "old" if i == 0 else "old2"))
    for i, n in enumerate(f["new"]):
        parts.append(path(n["err"], "new" if i == 0 else "new2"))
    parts.append("</svg>")
    return "".join(parts)


def sup(k):
    return "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(ch)] if ch.isdigit() else "⁻" for ch in str(k))


def pct(e):
    if not np.isfinite(e):
        return "no real value in part of the range"
    return f"{e:.2g}%" if e < 10 else f"{e:,.0f}%"


def main():
    findings = spec()
    work = ROOT / "runs" / "compare"
    report, md = [], ["# Lean checks of the old and the new formulas", "",
                      "Every formula below was sent to the Lean 4 kernel as a statement of dimensional homogeneity. Each "
                      "verdict is a theorem; the certificate files are in [`lean/`](lean/) and re-check with `lean <file>`.",
                      "A formula published with bare numbers and stated units (\"S in µV/K\") is checked twice: as printed, "
                      "where the kernel refutes it because the numbers hide units, and with each number given its unit, "
                      "which is how it is meant. Regenerate with `python scripts/compare_findings.py`.", "",
                      "| Finding | Formula | Lean verdict | Certificate |", "|---|---|---|---|"]
    for f in findings:
        pack = PACKS[f["pack"]]
        items = []
        for role in ("old", "new"):
            for j, law in enumerate(f[role]):
                stem = f"{f['key']}-{role}{j + 1}"
                law["stem"] = stem
                items.append((stem, law["expression"], law.get("params")))
                if law.get("literal"):
                    items.append((stem + "-as-printed", law["literal"], None))
        checks = lean_check(pack, items, work / f["key"])
        entry = dict(key=f["key"], title=f["title"], doc=f["doc"], laws=[])
        for role in ("old", "new"):
            for law in f[role]:
                with np.errstate(all="ignore"):
                    y = evaluate(pack, law, f["X"])
                    law["err"] = 100 * np.abs(y / f["y"] - 1)
                rng = (f["x"] >= (f["xrange"][0] if f["xlog"] else 20)) & (f["x"] <= (f["xrange"][1] if f["xlog"] else f["xmax"]))
                e = law["err"][rng]
                worst = float(np.max(e)) if np.all(np.isfinite(e)) else float("nan")
                at = float(f["x"][rng][int(np.nanargmax(e))])
                c = checks[law["stem"]]
                printed = checks.get(law["stem"] + "-as-printed")
                entry["laws"].append(dict(role=role, label=law["label"], text=law.get("text"), expression=law["expression"],
                                          worst_percent=worst, at=at, lean=c, lean_as_printed=printed))
                md.append(f"| {f['title']} | {role}: {law['label']} | {c['verdict']} | [`{c['file']}`](lean/{c['file']}) |")
                if printed:
                    md.append(f"| | old, exactly as printed: `{law['literal']}` | {printed['verdict']}: {printed['why']} | "
                              f"[`{printed['file']}`](lean/{printed['file']}) |")
        if len(f["old"]) == 2 and f["key"] in ("pisarenko", "einstein"):
            # two limiting formulas, each meant for one end: the fair comparison is the better of the two at each point
            both = np.minimum(f["old"][0]["err"], f["old"][1]["err"])
            e = both[rng]
            entry["laws"].insert(2, dict(role="old", label="the better of those two, at each density", text=None,
                                         expression=None, worst_percent=float(np.max(e)),
                                         at=float(f["x"][rng][int(np.nanargmax(e))]), lean=None, lean_as_printed=None))
        entry["svg"] = svg(f)
        entry["range"] = "n/N_c from 0.001 to 1000" if f["xlog"] else f"S from 20 to {f['xmax']} µV/K"
        report.append(entry)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "LEAN-CHECKS.md").write_text("\n".join(md) + "\n")
    (OUT / "comparison.json").write_text(json.dumps([{k: v for k, v in e.items() if k != "svg"} for e in report], indent=1))
    (OUT / "old-vs-new.html").write_text(page(report))
    for e in report:
        print(e["title"])
        for law in e["laws"]:
            pr = f" | as printed: {law['lean_as_printed']['verdict']}" if law["lean_as_printed"] else ""
            lean = law["lean"]["verdict"] if law["lean"] else "(not a formula of its own)"
            print(f"   {law['role']:3} {law['label'][:40]:40} worst {pct(law['worst_percent']):>12}  Lean: {lean}{pr}")


def page(report):
    cards = []
    for e in report:
        rows, seen = "", {"old": 0, "new": 0}
        for law in e["laws"]:
            cls = law["role"] + ("" if seen[law["role"]] == 0 else "2")
            seen[law["role"]] += 1
            printed = law["lean_as_printed"]
            extra = (f"<br><span class='m'>as printed, with bare numbers: {html.escape(printed['verdict'])}</span>"
                     if printed else "")
            if law["lean"] is None:
                rows += f"<tr><td class='m'>{html.escape(law['label'])}</td><td>{pct(law['worst_percent'])}</td><td></td></tr>"
                seen[law["role"]] -= 1
                continue
            rows += (f"<tr><td><span class='dot {cls}'></span>{html.escape(law['label'])}</td>"
                     f"<td>{pct(law['worst_percent'])}</td><td>{html.escape(law['lean']['verdict'])}{extra}</td></tr>")
        cards.append(f"<section><h2>{html.escape(e['title'])}</h2><div class='card'>{e['svg']}</div>"
                     f"<table><tr><th>Formula</th><th>Largest error ({html.escape(e['range'])})</th><th>Lean check of its units</th></tr>{rows}</table>"
                     f"<p class='m'>Proof and formulas: <a href='https://github.com/mark-hallam/nullius/blob/main/docs/findings/{e['doc']}'>{e['doc']}</a></p></section>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nullius: old formula against new, for every finding</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e5e5ea;--card:#f5f5f7;--acc:#0071e3;--acc2:#5ac8fa;--old:#8e8e93;--old2:#c7c7cc}}
@media (prefers-color-scheme:dark){{:root{{--bg:#000;--fg:#f5f5f7;--mut:#a1a1a6;--line:#2c2c2e;--card:#1c1c1e;--acc:#2997ff;--acc2:#64d2ff;--old:#98989d;--old2:#48484a}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:17px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",sans-serif}}
main{{max-width:780px;margin:0 auto;padding:40px 22px 80px}}h1{{font-size:34px;line-height:1.15;letter-spacing:-.02em;margin:0 0 10px}}h2{{font-size:22px;margin:44px 0 10px;letter-spacing:-.01em}}
.sub{{color:var(--mut);font-size:19px;margin:0 0 8px}}.card{{background:var(--card);border-radius:16px;padding:14px 12px 6px;margin:12px 0}}svg{{width:100%;height:auto}}
.grid{{stroke:var(--line)}}.ax{{font:11px -apple-system,sans-serif;fill:var(--mut)}}path{{fill:none;stroke-linejoin:round}}
.old{{stroke:var(--old);stroke-width:2}}.old2{{stroke:var(--old2);stroke-width:2}}.new{{stroke:var(--acc);stroke-width:2.6}}.new2{{stroke:var(--acc2);stroke-width:2}}
table{{width:100%;border-collapse:collapse;font-size:15px}}th,td{{text-align:left;padding:8px 8px;border-bottom:1px solid var(--line);vertical-align:top}}th{{color:var(--mut);font-weight:500}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:8px}}.dot.old{{background:var(--old)}}.dot.old2{{background:var(--old2)}}.dot.new{{background:var(--acc)}}.dot.new2{{background:var(--acc2)}}
.m{{color:var(--mut);font-size:14px}}a{{color:var(--acc);text-decoration:none}}
</style></head><body><main><h1>Old formula against new</h1>
<p class="sub">For every finding: the error of the formula in general use and of the new closed form, against exact theory, and a Lean check of each formula's units.</p>
<p class="m">Each chart shows the size of the error on a logarithmic scale, so every step down is ten times more accurate. Grey is the formula in use; blue is the new one. Exact values come from Fermi-Dirac integrals computed to 40 digits.</p>
{''.join(cards)}
<h2>About the Lean checks</h2><p>Lean is a proof checker. For each formula it proves a theorem: either the two sides have the same physical units, or they do not. A published formula written with bare numbers and a note such as "S in µV/K" fails the check as printed, because the numbers hide units; given their units it passes. That is a statement about notation, not about the physics. Every certificate is in the repository and can be re-checked by anyone.</p>
</main></body></html>"""


if __name__ == "__main__":
    main()
