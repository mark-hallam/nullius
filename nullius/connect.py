"""Connections between formulas: proposed by an AI, proved to 50 digits by Nullius, checked against the literature.

A connection is a relationship between two formulas of the library, stated as an identity that can be checked:
the left side is built from one formula's exact definition, the right side from the other's, and the identity must
hold at every point of a stated range. Nullius evaluates both sides at random points to 50 digits:

  holds      every point agrees to 1e-40: an identity (not a proof, but no numerical accident survives 50 digits
             at several random points);
  fails      otherwise; the claim is kept with the largest difference, never shown as a connection.

A connection that holds then goes to the literature reviewer (nullius.priorart's reviewer, which searches): if it is
not found, it is a NEW CONNECTION (candidate), a finding of its own; if it is found, it is a known connection and
goes into the library's map with its source.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

import mpmath as mp

from . import exactlang as X
from .pure import worse
from .quote import quoted

HOLDS = 1e-40
POINTS = 8

PROPOSE = ("You look for relationships between physics and chemistry formulas that are not yet connected in the "
           "literature: a hidden identity, a change of variables that maps one onto the other, one being a limit, "
           "derivative, integral or special case of the other, or two formulas sharing an exact building block. Each "
           "claim must be an identity that can be checked numerically. Do not use tools. Reply with a JSON array only.")
REVIEW = ("You are a careful literature reviewer. You are given a mathematical relationship between two formulas, "
          "verified numerically to 50 digits. Search the literature and textbooks: is this relationship already "
          "known and published? Say \"trivial\" if it follows from one step of elementary algebra or is the "
          "same formula renamed. Reply with one JSON object only: {\"status\": \"found\" | \"partly known\" | "
          "\"not found\" | \"trivial\", \"summary\": \"...\", \"sources\": [{\"citation\": \"...\", \"url\": \"...\", "
          "\"relation\": \"...\"}], \"not_checked\": [\"...\"]}")


def propose_prompt(specs: dict, n: int, known: list[dict]) -> str:
    lines = ["Formulas in the library, with their exact definitions:"]
    block = []
    for s in specs.values():
        if getattr(s, "kind", "formula") != "formula":      # entries of mathematics and statistics state their own
            continue                                       # relations; connections are sought between formulas
        ex = s.data["exact"]
        block.append(f"- {s.id}: {s.data['computes']}. Exact: "
                     + (ex.get("expression") or f"{ex.get('target')} with {json.dumps(ex.get('inputs'))}, "
                        f"{ex.get('parameter')} in {ex.get('range')}"))
    lines.append(quoted("library formulas", "\n".join(block)))
    if known:
        lines += ["", "Connections already on record (do not repeat):",
                  quoted("connections on record", "\n".join(f"- {k['a']} ~ {k['b']}: {k['statement']}" for k in known))]
    lines += ["", f"Propose {n} connections. Each: {{\"a\": id, \"b\": id, \"statement\": \"in plain words\", "
              "\"kind\": \"identity\" | \"limit\" | \"change of variables\" | \"special case\" | \"shared piece\", "
              "\"lhs\": \"an expression built from a's definition\", \"rhs\": \"an expression built from b's "
              "definition\", \"variables\": {\"x\": [low, high]}}. lhs and rhs use only the listed variables, the SI "
              "constants (h, hbar, k_B, e, c, N_A, R, F, G, m_e, m_p, eps0, mu0, sigma_SB, g_n) and the "
              "language of the definitions (integral, nsum, root, fermi, polylog, zeta, gamma, besselk ...). The "
              "identity lhs = rhs must hold for every value of the variables in their ranges. Prefer connections "
              "across different fields."]
    return "\n".join(lines)


def verify(claim: dict, seed: str, digits: int = 50) -> dict:
    """Evaluate both sides at POINTS random points of the ranges, to `digits` digits."""
    try:
        from .spec import CONSTANTS, constant_values
        names = set(claim.get("variables") or {}) | set(CONSTANTS)
        lhs, rhs = X.parse(claim["lhs"], names), X.parse(claim["rhs"], names)
        consts = constant_values(digits + 10)
    except Exception as exc:  # noqa: BLE001
        return {"verdict": "unreadable", "note": str(exc)[:300]}
    if str(lhs) == str(rhs):
        return {"verdict": "trivial", "note": "both sides are the same expression"}
    # Every variable needs a real range: finite ends, low below high. A single point (or no range at all) tests one
    # coincidence of values, not an identity.
    ranges = {}
    for k, r in (claim.get("variables") or {}).items():
        try:
            lo, hi = (float(x) for x in r)
        except (TypeError, ValueError):
            return {"verdict": "unreadable", "note": f"variable {str(k)[:40]}: the range must be [low, high]"}
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            return {"verdict": "unreadable", "note": f"variable {str(k)[:40]}: the range must be finite with low < high"}
        ranges[k] = (lo, hi)
    rng = random.Random(seed)
    worst, pts = 0.0, []
    for _ in range(POINTS if ranges else 1):
        p = {k: rng.uniform(lo, hi) for k, (lo, hi) in ranges.items()}
        try:
            a, b = X.evaluate(lhs, {**consts, **p}, digits), X.evaluate(rhs, {**consts, **p}, digits)
            if not (mp.isfinite(a) and mp.isfinite(b)):    # NaN or infinity: nothing was compared, so nothing holds
                return {"verdict": "fails", "note": f"a side is not a finite number at {p}"}
            with mp.workdps(digits + 10):
                d = abs(a - b) / max(abs(a), abs(b), mp.mpf(10) ** (-digits))
            worst = worse(worst, d)
            pts.append({"at": p, "lhs": mp.nstr(a, 20), "rhs": mp.nstr(b, 20)})
        except Exception as exc:  # noqa: BLE001
            return {"verdict": "fails", "note": f"does not evaluate at {p}: {str(exc)[:200]}"}
    return {"verdict": "holds" if worst < HOLDS else "fails", "largest_difference": worst, "points": pts}


def parse_review(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the reviewer's reply")
    out = json.loads(m.group(0))
    if out.get("status") not in ("found", "partly known", "not found", "trivial"):
        raise ValueError(f"reviewer status {out.get('status')!r}")
    return out


def find(specs: dict, proposer, reviewer, out: Path, n: int = 10, log=print) -> list[dict]:
    """One round: propose n connections, verify each, review those that hold; append to out/connections.jsonl."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "connections.jsonl"
    known = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
    text = proposer(PROPOSE, propose_prompt(specs, n, [k for k in known if k.get("verdict") == "holds"]), 0)
    m = re.search(r"\[.*\]", text, re.S)
    claims = json.loads(m.group(0)) if m else []
    recs = []
    for c in claims:
        if not isinstance(c, dict) or c.get("a") not in specs or c.get("b") not in specs:
            continue
        v = verify(c, seed=f"{c.get('lhs')}|{c.get('rhs')}")
        rec = {**c, **v, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if v["verdict"] == "holds" and reviewer is not None:
            try:
                claim = json.dumps({k: c.get(k) for k in ("a", "b", "statement", "lhs", "rhs", "variables")})
                r = parse_review(reviewer(REVIEW, quoted("connection claim", claim), 0))
                rec["prior_art"] = r
                rec["label"] = {"not found": "new connection (candidate)", "found": "known connection",
                                "partly known": "partly known connection", "trivial": "trivial"}[r["status"]]
            except Exception as exc:  # noqa: BLE001
                rec["prior_art"], rec["label"] = {"error": str(exc)[:300]}, "holds; literature not reviewed"
        elif v["verdict"] == "holds":
            rec["label"] = "holds; literature not reviewed"
        else:
            rec["label"] = f"not a connection: {v['verdict']}"
        recs.append(rec)
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        log(f"  {c['a']} ~ {c['b']}: {rec['label']} ({c.get('statement', '')[:90]})")
    return recs
