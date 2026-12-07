"""Mutation testing for the referee itself.

Corrupt a known-good law in many small ways (change an exponent, swap a
quantity, drop a factor, flip a sign, nudge a constant by 0.1%...) and count
how many corruptions each gate catches. Mutants that are algebraically
identical to the original are detected numerically and skipped, so every
surviving mutant is a real blind spot worth a new data set or simulation case.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import sympy as sp

from .engine import Candidate, Model, Pack, judge_many

NUDGES = (sp.Rational(1001, 1000), sp.Rational(101, 100), sp.Rational(11, 10))


def _options(node, syms, rng):
    out = []
    if node.is_Symbol:
        others = [s for s in syms if s != node]
        if others:
            o = rng.choice(others)
            out.append((f"{node} -> {o}", o))
        out += [(f"{node} -> {node}^2", node ** 2), (f"{node} -> sqrt({node})", sp.sqrt(node)),
                (f"{node} -> 1/{node}", 1 / node)]
    elif node.is_Number and node != 0:
        out += [(f"{node} -> {2 * node}", 2 * node), (f"{node} -> {node / 2}", node / 2),
                (f"{node} -> {-node}", -node), (f"{node} -> {node + 1}", node + 1)]
    elif node.is_NumberSymbol:
        out += [(f"{node} -> 2*{node}", 2 * node), (f"{node} -> 1", sp.Integer(1)), (f"{node} -> {node}^2", node ** 2)]
    elif node.is_Pow and node.args[1].is_Rational:
        b, e = node.args
        for ne in sorted({e + sp.Rational(1, 2), e - sp.Rational(1, 2), e + 1, e - 1, -e, 2 * e} - {e}, key=str):
            out.append((f"exponent {e} -> {ne} on {b}", b ** ne))
    elif node.is_Mul and len(node.args) > 1:
        k = rng.randrange(len(node.args))
        out.append((f"drop factor {node.args[k]}", sp.Mul(*[a for i, a in enumerate(node.args) if i != k])))
    elif node.is_Add and len(node.args) > 1:
        k = rng.randrange(len(node.args))
        out += [(f"flip sign of {node.args[k]}", node - 2 * node.args[k]), (f"drop term {node.args[k]}", node - node.args[k])]
    elif isinstance(node, sp.Function) and len(node.args) == 1:
        a = node.args[0]
        out += [(f"negate argument of {node}", node.func(-a)), (f"{node} -> 1 + ({a})", 1 + a)]
    return out


def mutants(expr: sp.Expr, syms: list, n: int, seed: int = 0) -> list[tuple[str, sp.Expr]]:
    rng = random.Random(seed)
    seen, out = {sp.srepr(expr)}, []
    for f in NUDGES:  # sensitivity mutants: the whole law off by 0.1%, 1%, 10%
        out.append((f"scale whole law by {float(f):g}", expr * f))
        seen.add(sp.srepr(expr * f))
    nodes = list(sp.preorder_traversal(expr))
    for _ in range(80 * n):
        if len(out) >= n:
            break
        node = rng.choice(nodes)
        opts = _options(node, syms, rng)
        if not opts:
            continue
        desc, rep = rng.choice(opts)
        new = rep if node == expr else expr.xreplace({node: rep})
        key = sp.srepr(new)
        if key in seen or new.has(sp.zoo, sp.nan, sp.oo, sp.I) or new.is_Number:
            continue
        seen.add(key)
        out.append((desc, new))
    return out[:n]


def _sample_inputs(pack: Pack, D: dict, rng: np.random.Generator, k: int = 48) -> dict:
    X = {}
    for s in pack.inputs:
        v = D["X"].get(s.name)
        if v is None:
            lo, hi = pack.nuisance.get(s.name, 1.0) / 10, pack.nuisance.get(s.name, 1.0) * 10
        else:
            lo, hi = float(np.min(v)), float(np.max(v))
        if lo > 0 and hi / lo > 1.5:
            X[s.name] = np.exp(rng.uniform(np.log(lo / 3), np.log(hi * 3), k))
        else:
            X[s.name] = rng.uniform(lo, hi if hi > lo else lo + 1, k)
    return X


def equivalent(pack: Pack, a: sp.Expr, b: sp.Expr, X: dict) -> bool:
    """Numerically identical on a wide random sample of inputs (beyond the data's range)."""
    fa, fb = (Model(pack, Candidate("_", "_", str(e))) for e in (a, b))
    ya, yb = fa(X, []), fb(X, [])
    ok = np.isfinite(ya) & np.isfinite(yb)
    if not ok.any():
        return False
    return bool(np.all(ok == (np.isfinite(ya) | np.isfinite(yb))) and
                np.allclose(ya[ok], yb[ok], rtol=1e-11, atol=0))


def run(pack: Pack, n: int = 40, seed: int = 0, expression: str | None = None,
        outdir: Path | None = None) -> dict:
    D = pack.load()
    base = Model(pack, Candidate("base", "base", expression or pack.reference))
    syms = sorted(base.syms.values(), key=lambda s: s.name)
    X = _sample_inputs(pack, D, np.random.default_rng(seed))
    cands, kept, equiv = [], [], 0
    for desc, e in mutants(base.expr, syms, n, seed):
        text = str(e)
        if re.search(r"\b(E|zoo|I|oo|nan)\b", text):  # SymPy-only symbols the law language does not allow
            continue
        try:
            if equivalent(pack, base.expr, e, X):
                equiv += 1
                continue
        except Exception:
            pass  # an unreadable mutant still goes to the referee, which must reject it
        cands.append(Candidate(f"M{len(cands) + 1}", desc, text))
        kept.append(desc)
    control = Candidate("CONTROL", "unmutated law (positive control)", expression or pack.reference)
    verdicts = judge_many(pack, cands + [control], D, outdir or Path("runs") / pack.name / f"mutants-{seed}")
    control_v = verdicts.pop()  # the same batch must still let the original law through
    by_gate = {g: sum(v["killed_by"] == g for v in verdicts) for g in ("formal", "data", "simulation")}
    survivors = [{"mutation": v["name"], "law": v["expression"]} for v in verdicts if v["survived"]]
    undecided = [v["expression"] for v in verdicts if v["killed_by"] == "formal" and
                 not v["gates"][0]["metrics"].get("certificate") and "could not read" not in v["reason"]]
    judged = len(verdicts)
    return {"pack": pack.name, "base": str(base.expr), "seed": seed, "generated": judged + equiv,
            "equivalent_skipped": equiv, "judged": judged, "killed_by": by_gate,
            "kill_rate": (judged - len(survivors)) / judged if judged else None,
            "control_survived": control_v["survived"], "formal_undecided": undecided,
            "survivors": survivors, "verdicts": verdicts}
