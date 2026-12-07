"""Render docs/how-nullius-works.png (from template.html and a verification report) and docs/ledger-design.png.

    python docs/diagram/build.py runs/verify/<stamp>/verification.json
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ARROW = ('<svg viewBox="0 0 26 22"><path d="M2 11 H19" stroke="#1c1a16" stroke-width="2.2"/>'
         '<path d="M17 4 L25 11 L17 18 Z" fill="#1c1a16"/></svg>')


def sci(x: float) -> str:
    if x == 0:
        return "0"
    m, e = f"{x:.0e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m}×10{str(int(e)).translate(sup)}"


def fill(report: dict) -> str:
    s = report["sections"]
    k, c, kn, d, v, cal, mu, si, de, fz = (s[x] for x in (
        "kernel_theorems", "certificates", "known_answers", "differential", "unit_covariance", "calibration",
        "mutation", "simulators", "determinism", "fuzzing"))
    kills = sum(r["false_kills"] for r in cal["rows"])
    trials = sum(r["null_replicates"] for r in cal["rows"])
    below = len(mu["survivors_below_resolution"])
    values = {
        "kernel": f"{sum(t['proved'] for t in k['theorems'])}/{len(k['theorems'])}", "kernel_runs": str(k["runs"]),
        "certs": f"{c['rechecked_ok']}/{c['certificates']}", "known": f"{kn['matching']}/{kn['laws']}",
        "diff": f"{d['agree']:,}/{d['laws']:,}", "cov": str(v["contradictions"]), "cov_n": f"{v['laws']:,}",
        "calib": f"{100 * kills / trials:.2g}%", "calib_n": f"{trials // len(cal['rows']):,}",
        "mut": f"{mu['killed']:,}/{mu['judged']:,}",
        "mut_note": f" ({below} more were ≤1% rescalings, below the data's resolution)" if below else "",
        "sims": sci(max(r["max_rel_err"] for r in si["rows"])),
        "det": f"{sum(h['identical'] for h in de['hashes'].values())}/{len(de['hashes'])}",
        "fuzz": str(len(fz["crashes"])), "fuzz_n": f"{fz['inputs']:,}",
        "stamp": f"nullius verify --scale {report['scale']} --seed {report['seed']} · "
                 f"{'all 10 sections pass' if report['passed'] else 'SOME SECTIONS FAIL'} · {report['started'][:10]}",
    }
    html = (HERE / "template.html").read_text().replace("ARROW", ARROW)
    for key, val in values.items():
        html = html.replace("{" + key + "}", val)
    return html


def shoot(page_path: Path, out: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=2)
        page.goto(page_path.as_uri())
        page.wait_for_timeout(300)
        height = page.evaluate("document.documentElement.scrollHeight")
        assert height < 4000, f"{page_path.name} is {height}px tall: layout is broken"
        page.screenshot(path=str(out), full_page=True)
        browser.close()
    print(out)


def main(report_path: str) -> None:
    """Both diagrams: how a law is judged (with numbers from a verification report) and the ledger design."""
    page_path = HERE / "rendered.html"
    page_path.write_text(fill(json.loads(Path(report_path).read_text())))
    try:
        shoot(page_path, HERE.parent / "how-nullius-works.png")
    finally:
        page_path.unlink()
    ledger = HERE / "ledger-rendered.html"
    ledger.write_text((HERE / "ledger.html").read_text().replace("ARROW", ARROW))
    try:
        shoot(ledger, HERE.parent / "ledger-design.png")
    finally:
        ledger.unlink()


if __name__ == "__main__":
    main(sys.argv[1])
