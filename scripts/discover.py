"""Automated discovery campaign (prototype of the v0.2 automation mode).

Several proposer sessions, each with its own research angle, propose laws for one pack; the referee
judges every law; verdicts go back to the proposer in compact form. Differences from `nullius loop`:

  * the proposer sees the TRAINING rows of the data (never the held-out rows), and of the held-out rows only
    whether the data gate passed: fit quality, worst point and ranking are computed on the training rows;
  * history is compacted: laws that fit identically (algebraic rewrites) are shown once;
  * a spending cap (the claude CLI reports the cost of each call);
  * a law with no fitted constant is scored on the held-out rows only (its numbers were chosen by a
    proposer looking at the training rows);
  * afterwards, `--finalists` re-fits each survivor on random parts of the training rows and scores it
    on the untouched held-out rows every time.

Usage:
  python scripts/discover.py metals-lattice --out runs/discovery/ml --rounds 12 --per-round 8 --budget 20
  python scripts/discover.py metals-lattice --out runs/discovery/ml --finalists 12
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullius.engine import Candidate, Model, judge_many, residual_fns, write_ledger  # noqa: E402
from nullius.packs import PACKS  # noqa: E402
from nullius.proposer import SYSTEM, pack_brief, parse_candidates  # noqa: E402

ANGLES = {
    "phonon": "Angle: lattice heat conduction from phonon kinetic theory (heat capacity x sound velocity x mean "
              "free path), anharmonic (Umklapp) scattering, Leibfried-Schloemann and Slack scaling, Grueneisen "
              "parameter built from the thermal expansion.",
    "melting": "Angle: use the melting point as the measure of bond strength (Lindemann criterion: the Debye "
               "temperature scales as sqrt(T_m / (M_a V_a^(2/3)))); look for laws in T/T_m.",
    "electron": "Angle: the electronic term itself may deviate from Sommerfeld in real metals (inelastic "
                "electron-phonon scattering depends on T over the Debye temperature); combine a corrected "
                "electronic term with a lattice term. Remember the rigid-lattice limit must be Sommerfeld's law.",
    "magnetic": "Angle: the 4f moment. Conduction electrons scatter off disordered 4f moments (spin-disorder "
                "scattering scales with the de Gennes factor dG), and at 300 K most rare earths are paramagnetic. "
                "Ask how a 4f moment changes the heat carried per unit of charge carried, i.e. the Lorenz ratio, "
                "or adds a heat channel of its own. Terms must vanish when dG = mu_eff = 0.",
    # --- lorenz-seebeck: write s = S*e/k_B and ell = L*(e/k_B)**2 ---
    "limits": "Angle: build the law from its exact limits. With s = S*e/k_B and ell = L*(e/k_B)**2: as s -> 0, "
              "ell = pi**2/3 - s**2 + O(s**4) (the coefficient of s**2 is exactly 1); as s -> infinity, "
              "ell = 2 + (exp(2)/4)*exp(-s) + smaller terms. Functions of cosh(s), tanh(s), exp(-s) interpolate "
              "naturally; choose every number from the limits, not by fitting.",
    "rational": "Angle: Pade-type laws. Rational functions of u = exp(-s) or t = tanh(s/2) (s = S*e/k_B), with "
                "coefficients fixed by the small-s expansion ell = pi**2/3 - s**2 + ... and the large-s expansion "
                "ell = 2 + (exp(2)/4)*exp(-s) + ...; add one fitted dimensionless constant only if needed.",
    "inversion": "Angle: the exact relation is parametric in the reduced chemical potential eta. Classical side: "
                 "exp(eta) = exp(2 - s). Metallic side: eta = pi**2/(3*s). Build one expression x(s) that tends to "
                 "both, then write ell in terms of x using what is known of ell(eta): pi**2/3 - pi**4/(9*eta**2) for "
                 "large eta, 2 + exp(eta)/4 for eta -> -infinity.",
    "fewest": "Angle: the shortest law that reaches 0.1% everywhere. At most two fitted dimensionless constants; "
              "a law people will actually type into a spreadsheet beats a long one of equal accuracy.",
    # --- seebeck-mass: m_S = (h^2/(2 k_B T)) (n_H/(4 pi))^(2/3) q(s), s = S*e/k_B, u = exp(2 - s) ---
    "mass-limits": "Angle: build q(s) from its exact limits. Metals (s -> 0): q = (3/2)**(2/3)*(3*s/pi**2)*"
                   "(1 - s**2/(4*pi**2) + O(s**4)) (an asymptotic series: the reduced chemical potential is "
                   "eta = pi**2/(3*s) up to exponentially small terms and q = ((3/4)*F_{-1/2}(eta)/eta**2)**(2/3)). "
                   "Non-degenerate (s -> infinity), u = exp(2 - s): q = (3*sqrt(pi)/4)**(2/3)*u**(-2/3)*"
                   "(1 + ((1 - sqrt(2))/3)*u + 0.13157*u**2 + ...). Two branches joined by one switch reach only "
                   "0.4%: the gap between s = 0.45 and s = 3 needs something better (a third, intermediate branch; "
                   "a soft maximum or minimum; an avoided crossing; a resummed series).",
    "mass-eta": "Angle: go through the reduced chemical potential. eta(s) is known in closed form to 0.06%: "
                "eta = log(exp(1/g) - 1) with g = C + (M - C)/(1 + (2*sinh(s/2)/0.72)**(15/2)), M = 3*s/pi**2, "
                "C = exp(s - 2) - exp(2 - s)/72 (s = S*e/k_B). Then q = ((3/4)*F_{-1/2}(eta)/F_0(eta)**2)**(2/3) with "
                "F_0 = log(1 + exp(eta)) = 1/g exactly, so what is needed is a closed form for the Fermi-Dirac "
                "integral F_{-1/2}(eta) = sqrt(pi)*exp(eta)*(1 - exp(eta)/sqrt(2) + ...) for eta -> -infinity and "
                "2*sqrt(eta)*(1 - pi**2/(24*eta**2) - ...) for eta -> +infinity. The law must stay under 400 tokens.",
    "mass-fewest": "Angle: the shortest law that reaches 0.1% everywhere, with at most three fitted dimensionless "
                   "constants. The published formula uses 3*(exp(s-2) - 0.17)**(2/3) and s joined by logistic "
                   "switches in (s - 1/s); it is within 2.7%.",
    "minimal": "Angle: dimensional analysis. Find the simplest lattice term, with at most one fitted "
               "dimensionless constant, that respects the simulation gate's symmetries.",
}
RULES = ("Rules of this campaign: an algebraic rewrite of an earlier law is a repeat and is worthless; a law "
         "that only adds fitted constants to an earlier one ranks lower (BIC). Each law must be one "
         "expression valid for every row of the data. Aim for laws with a physical mechanism and at most three fitted "
         "constants. Propose laws that differ from each other in mechanism, not in notation.")


def claude(prompt: str, log: Path, model: str | None) -> str:
    """One `claude -p` call with a clean environment (the user's own CLI login); logs the cost."""
    binary = os.environ.get("CLAUDE_REAL_BIN", str(Path.home() / ".local/bin/claude"))
    env = {"HOME": str(Path.home()), "USER": os.environ.get("USER", ""), "TERM": "dumb",
           "PATH": f"{Path(binary).parent}:/opt/homebrew/bin:/usr/bin:/bin"}
    # no tools, no MCP servers, nothing approved up front, standard input closed, in an empty folder
    cmd = [binary, "-p", prompt, "--output-format", "json", "--append-system-prompt", SYSTEM, "--tools", "",
           "--permission-mode", "dontAsk", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}']
    if model:
        cmd += ["--model", model]
    empty = log.parent / "empty"
    empty.mkdir(exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1500, env=env, cwd=str(empty),
                          stdin=subprocess.DEVNULL)
    out = json.loads(proc.stdout)
    with open(log, "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%F %T"), "cost_usd": out.get("total_cost_usd"),
                             "ms": out.get("duration_ms"), "error": out.get("is_error")}) + "\n")
    if out.get("is_error") or "result" not in out:
        raise RuntimeError(str(out.get("result") or out.get("terminal_reason"))[:300])
    return out["result"]


def cursor(prompt: str, log: Path, model: str | None) -> str:
    """One `cursor-agent -p` call (Grok and other models on the user's Cursor plan): read-only ask mode, run in
    an empty folder so the agent has no files to look at. Cursor reports tokens, not a price."""
    binary = os.environ.get("CURSOR_AGENT_BIN", str(Path.home() / ".local/bin/cursor-agent"))
    env = {"HOME": str(Path.home()), "USER": os.environ.get("USER", ""), "TERM": "dumb",
           "PATH": f"{Path(binary).parent}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"}
    empty = log.parent / "empty"
    empty.mkdir(exist_ok=True)
    cmd = [binary, "-p", "--trust", "--mode", "ask", "--sandbox", "enabled", "--output-format", "json",
           "--model", model or "grok-4.7-xhigh", "--workspace", str(empty), SYSTEM + "\n\n" + prompt]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1500, env=env, cwd=str(empty),
                          stdin=subprocess.DEVNULL)
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        raise RuntimeError((proc.stdout + proc.stderr)[-300:]) from None
    with open(log, "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%F %T"), "cost_usd": 0.0, "ms": out.get("duration_ms"),
                             "tokens": out.get("usage"), "error": out.get("is_error")}) + "\n")
    if out.get("is_error") or "result" not in out:
        raise RuntimeError(str(out.get("result"))[:300])
    return out["result"]


BACKENDS = {"claude": claude, "cursor": cursor}


def dearest(outdir: Path, floor: float = 0.6) -> float:
    """The most any single call has cost so far in this campaign (at least `floor`): what the next may cost."""
    costs = [json.loads(line).get("cost_usd") or 0.0 for f in outdir.glob("*/cost.jsonl")
             for line in f.read_text().splitlines()]
    return max([floor] + costs)


def spent(outdir: Path) -> float:
    total = 0.0
    for f in outdir.glob("*/cost.jsonl"):
        total += sum(json.loads(line).get("cost_usd") or 0.0 for line in f.read_text().splitlines())
    return total


def fit_key(v: dict):
    """Laws that fit identically (same number of constants, same chi2 and BIC) are one law for reporting."""
    g = next((g for g in v["gates"] if g["gate"] == "data"), None)
    if g is None or "chi2" not in g["metrics"]:
        return ("unfit", v["expression"])
    sim = next((x for x in v["gates"] if x["gate"] == "simulation"), None)
    return (len(v["params"]), f"{g['metrics']['chi2']:.6g}", v["killed_by"],
            tuple(f"{c['predicted']:.5g}" for c in (sim["checks"] if sim else [])))


def distinct(history: list[dict]) -> list[dict]:
    seen, out = set(), []
    for v in history:
        k = fit_key(v)
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def training_table(pack, D) -> list[str]:
    names = [s.name for s in pack.inputs if s.name in D["X"]]
    rows = ["Training rows (the held-out rows are never shown):",
            "label | " + " | ".join(names) + f" | {pack.target.name}"]
    for i in np.flatnonzero(D["train"]):
        rows.append(f"{D['labels'][i]} | " + " | ".join(f"{D['X'][n][i]:.4g}" for n in names) + f" | {D['y'][i]:.4g}")
    return rows


def training_view(pack, D, v: dict) -> dict | None:
    """Fit quality of a judged law on the training rows only (nothing here depends on held-out rows)."""
    if v["id"] in _VIEW:
        return _VIEW[v["id"]]
    out = None
    g = next((g for g in v["gates"] if g["gate"] == "data"), None)
    if g is not None and "fitted" in g["metrics"]:
        try:
            model = Model(pack, Candidate(v["id"], v["name"], v["expression"], v["params"]))
            k = len(v["params"])
            theta = np.array([v["fitted"][n][0] for n in list(v["params"]) + list(pack.nuisance)])
            X_of, _, resid = residual_fns(model, pack, D, k)
            tr = D["train"]
            r = resid(theta, tr)
            rel = (model(X_of(theta, tr), theta[:k]) - D["y"][tr]) / np.abs(D["y"][tr])
            w = int(np.nanargmax(np.abs(rel)))
            n = int(tr.sum())
            chi2 = float(np.sum(r ** 2))
            out = {"chi2_per_point": chi2 / n, "score": chi2 + len(theta) * np.log(n),
                   "worst": f"{np.asarray(D['labels'])[tr][w]} off by {100 * rel[w]:+.3g}%"}
        except Exception:
            out = None
    _VIEW[v["id"]] = out
    return out


_VIEW: dict = {}


def describe(pack, D, v: dict) -> str:
    fit = ", ".join(f"{k}={a:.4g}±{b:.2g}" for k, (a, b) in v["fitted"].items())
    tail = f" [fitted {fit}]" if fit else ""
    if v["killed_by"] in ("formal", "simulation"):          # these reasons contain no held-out information
        return f"- {v['expression']} -> KILLED by {v['killed_by']}: {v['reason']}{tail}"
    t = training_view(pack, D, v)
    train = f" On the training rows: chi2 per point {t['chi2_per_point']:.3g}, worst {t['worst']}." if t else ""
    status = "SURVIVED all three gates." if v["survived"] else "KILLED by the data gate on the held-out rows."
    return f"- {v['expression']} -> {status}{train}{tail}"


def score(pack, D, v: dict) -> float:
    t = training_view(pack, D, v)
    return t["score"] if t else float("inf")


def build_prompt(pack, D, mine: list[dict], everyone: list[dict], angle: str, n: int) -> str:
    lines = pack_brief(pack, D) + [""] + training_table(pack, D) + ["", RULES, ANGLES[angle]]
    uniq = distinct(everyone)
    rank = lambda vs: sorted(vs, key=lambda v: score(pack, D, v))
    surv = rank(v for v in uniq if v["survived"])
    near = rank(v for v in uniq if v["killed_by"] == "data")
    show = lambda v: describe(pack, D, v)
    if surv:
        lines += ["", f"Best distinct survivors so far, all sessions ({len(surv)} in total; ranked by training fit, "
                  "which charges for every fitted constant):"] + [show(v) for v in surv[:8]]
    if near:
        lines += ["", "Laws that fit the training rows best but were killed on the held-out rows (over-fitted, or "
                  "wrong where the training rows do not look):"] + [show(v) for v in near[:8]]
    sim = [v for v in uniq if v["killed_by"] == "simulation"][-6:]
    if sim:
        lines += ["", "Recent laws killed by simulation:"] + [show(v) for v in sim]
    if mine:
        lines += ["", "Your previous round:"] + [show(v) for v in mine[-n:]]
    lines += ["", f"Propose {n} new candidate laws as a JSON array of objects with keys "
              '"name", "expression" (right-hand side only), "params" (object: name -> {"unit": str, '
              '"guess": number}, may be empty) and "rationale" (one sentence).']
    return "\n".join(lines)


def read(outdir: Path) -> list[dict]:
    out = []
    for f in sorted(outdir.glob("*/verdicts.json")):
        try:
            out += json.loads(f.read_text())["verdicts"]
        except ValueError:      # another session is writing this file right now: its laws appear next round
            continue
    return out


def session(pack, D, outdir: Path, angle: str, rounds: int, per_round: int, budget: float, model,
            n_sessions: int = 1, backend: str = "claude"):
    tag = angle if backend == "claude" else f"{angle}-{backend}"   # one ledger per (angle, proposer)
    ask, angle_text = BACKENDS[backend], angle
    sdir = outdir / tag
    sdir.mkdir(parents=True, exist_ok=True)
    ledger = sdir / "verdicts.json"
    mine = json.loads(ledger.read_text())["verdicts"] if ledger.exists() else []
    start = 1 + max([int(v["id"].split(".")[1][1:]) for v in mine], default=0)   # ids are <angle>.R<round>.<n>
    for r in range(start, start + rounds):
        if spent(outdir) + n_sessions * 1.25 * dearest(outdir) >= budget:   # room for every call in flight
            print(f"[{tag}] budget reached", flush=True)
            return
        try:
            text = ask(build_prompt(pack, D, mine, read(outdir), angle_text, per_round), sdir / "cost.jsonl", model)
            items = parse_candidates(text)
        except Exception as exc:  # a failed call or an unreadable reply costs one round, not the session
            print(f"[{tag}] round {r}: {exc}", flush=True)
            continue
        cands = []
        for j, c in enumerate(items, start=1):
            cand = Candidate.from_dict(c, f"{tag}.R{r}.{j}")
            cand.id = f"{tag}.R{r}.{j}"
            cands.append(cand)
        new = judge_many(pack, cands, D, sdir)
        mine += new
        write_ledger(pack, mine, sdir)
        print(f"[{tag}] round {r}: {sum(v['survived'] for v in new)}/{len(new)} survive; "
              f"spent ${spent(outdir):.2f}", flush=True)


def finalists(pack, outdir: Path, top: int, splits: int = 200, seed: int = 2026):
    """Re-judge the best distinct survivors the hard way.

    The proposer saw the training rows, so every score comes from the held-out rows alone, and those
    never change. What is resampled is the fit: each fitted constant is re-fitted on a random 80% of the
    training rows, `splits` times, and the law must survive 97.5% of them. A law with no fitted constant
    has nothing to resample: it gets the single held-out test, and its row says so. To be called robust
    a law must also fit the unseen rows acceptably (p >= 0.05): surviving the gate only means p >= 0.001."""
    D = dict(pack.load(), seen_training=True)
    # Finalists are chosen by their fit to the TRAINING rows (charging for constants). Choosing them by a
    # score that includes the held-out rows would pick the laws that happened to do well there.
    surv = sorted((v for v in distinct(read(outdir)) if v["survived"]), key=lambda v: score(pack, D, v))[:top]
    cands = [Candidate(v["id"], v["name"], v["expression"], v["params"], v["rationale"]) for v in surv]
    rng = np.random.default_rng(seed)
    heldout, train_rows = ~D["train"], np.flatnonzero(D["train"])
    k = max(2, int(round(0.8 * len(train_rows))))
    fitted = [i for i, c in enumerate(cands) if c.params or pack.nuisance]
    once = judge_many(pack, cands, dict(D, heldout=heldout), outdir / "finalists")
    passed, pvals = np.zeros(len(cands), int), [[] for _ in cands]
    for s in range(splits if fitted else 0):
        train = np.zeros(len(D["y"]), bool)
        train[rng.choice(train_rows, k, replace=False)] = True
        for i, v in zip(fitted, judge_many(pack, [cands[i] for i in fitted], dict(D, train=train, heldout=heldout),
                                           outdir / "finalists")):
            passed[i] += v["survived"]
            g = next((g for g in v["gates"] if g["gate"] == "data"), None)
            pvals[i].append(g["metrics"].get("p_value", 0.0) if g else 0.0)
    need = int(np.ceil(0.975 * splits))
    rows = []
    for i, v in enumerate(surv):
        g = next((g for g in once[i]["gates"] if g["gate"] == "data"), None)
        p0 = g["metrics"].get("p_value", 0.0) if g else 0.0
        resampled = i in fitted
        rows.append({"id": v["id"], "name": v["name"], "expression": v["expression"], "params": v["params"],
                     "fitted": once[i]["fitted"], "n_params": len(v["params"]), "heldout_p": p0,
                     "heldout_chi2": g["metrics"].get("chi2") if g else None, "heldout_rows": int(heldout.sum()),
                     "resampled": resampled, "splits_survived": int(passed[i]) if resampled else None,
                     "splits": splits if resampled else None,
                     # Robust: an acceptable fit on the unseen rows (p >= 0.05, not merely "not rejected" at the
                     # gate's 0.1%), and it stays alive through the refits.
                     "robust": bool(once[i]["survived"] and p0 >= 0.05 and (passed[i] >= need if resampled else True))})
    (outdir / "finalists.json").write_text(json.dumps(rows, indent=1, default=float))
    for r in rows:
        how = f"{r['splits_survived']}/{splits} refits" if r["resampled"] else "no constants: one held-out test"
        print(f"{'ROBUST    ' if r['robust'] else 'not robust'}  held-out p={r['heldout_p']:.3g}  {how}  "
              f"k={r['n_params']}  {r['expression']}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", choices=PACKS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--per-round", type=int, default=8)
    ap.add_argument("--budget", type=float, default=20.0, help="stop when the campaign has spent this many USD")
    ap.add_argument("--angles", default=",".join(ANGLES))
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="claude",
                    help="claude: the claude CLI; cursor: cursor-agent (e.g. --model grok-4.7-xhigh)")
    ap.add_argument("--finalists", type=int, default=0, help="cross-validate the best N distinct survivors and exit")
    a = ap.parse_args(argv)
    pack = PACKS[a.pack]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.finalists:
        finalists(pack, a.out, a.finalists)
        return 0
    D = dict(pack.load(), seen_training=True)   # the prompt shows the training rows to the proposer
    with ThreadPoolExecutor(len(a.angles.split(","))) as pool:
        angles = a.angles.split(",")
        for f in [pool.submit(session, pack, D, a.out, angle, a.rounds, a.per_round, a.budget, a.model, len(angles),
                              a.backend)
                  for angle in angles]:
            f.result()
    hist = read(a.out)
    uniq = distinct(hist)
    print(f"{len(hist)} laws judged, {len(uniq)} distinct; {sum(v['survived'] for v in uniq)} distinct survivors; "
          f"spent ${spent(a.out):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
