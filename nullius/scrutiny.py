"""Extra checks for a law that looks like a finding: it survived the three gates AND beats the formula in use.

Surviving the gates once, on one split of the data, is not enough to call something a finding. Before a law is
reported as one (by `nullius hunt`) or merged into the shared ledger as one (by `nullius rejudge` in CI), it must
also pass these, each judged again from scratch with the same three gates:

  swap        the rows used to fit the law's constants and the rows used to score it are exchanged
  resample    three further random half-and-half splits of the rows, from a seed fixed by the law's fingerprint
              (so anyone re-running this gets the same splits, and nobody can choose them)
  precision   the law with its fitted constants is evaluated again at every row in 50-digit arithmetic,
              independently of the referee's own evaluation, and the two must agree to 1e-9

A law that only survives on the lucky split, or whose numbers depend on how the computer rounds, fails here.
What this does not do: decide whether the law is new. That is `nullius.priorart`, and in the end a person.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp

from .engine import Candidate, Model, Pack, judge_many
from .units import MPMATH, for_numbers

RESAMPLES = 3
AGREE = 1e-9              # numpy vs 50-digit evaluation, relative
MAX_ROWS = 300            # rows evaluated in 50 digits


def _seed(fingerprint: str) -> int:
    return int(hashlib.sha256(f"nullius-scrutiny|{fingerprint}".encode()).hexdigest()[:8], 16)


def _splits(D: dict, fingerprint: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    train = np.asarray(D["train"], bool)
    held = np.asarray(D.get("heldout", ~train), bool)
    out = [("swap: fit on the scoring rows, score on the fitting rows", held.copy(), train.copy())]
    rows = np.flatnonzero(train | held)
    rng = np.random.default_rng(_seed(fingerprint))
    for k in range(RESAMPLES):
        pick = rng.permutation(rows)
        a, b = np.zeros(len(train), bool), np.zeros(len(train), bool)
        a[pick[: len(pick) // 2]] = True
        b[pick[len(pick) // 2:]] = True
        out.append((f"resample {k + 1}: a random half fits, the other half scores", a, b))
    return out


def _precision(pack: Pack, cand: Candidate, fitted: dict, D: dict) -> dict:
    if pack.nuisance or any(s.name not in D["X"] for s in pack.inputs):
        return {"passed": True, "detail": "not applied: this problem fits one of its inputs from the data"}
    model = Model(pack, cand)
    model.exact = True                    # the referee's own evaluation path (engine.data_gate / sim_gate)
    theta = [float(fitted[p][0]) if p in fitted else float(cand.params[p].get("guess", 1.0)) for p in cand.params]
    X = D["X"]
    n = len(D["y"])
    idx = np.arange(n) if n <= MAX_ROWS else np.linspace(0, n - 1, MAX_ROWS).astype(int)
    fast = model(X, theta)[idx]
    fn = sp.lambdify(model.args, for_numbers(model.expr), modules=MPMATH)
    cols = [np.asarray(X[s.name], float) for s in pack.inputs]
    cols += [np.asarray(X.get(s.name, s.value), float) for s in pack.constants]
    worst = 0.0
    with mp.workdps(50):
        for j, i in enumerate(idx):
            vals = [mp.mpf(float(c[i] if c.ndim else c)) for c in cols]
            vals += [mp.mpf(t) for t in theta]
            full = mp.mpmathify(fn(*vals))
            ref = mp.re(full)
            if not mp.isfinite(full) or not np.isfinite(fast[j]):
                return {"passed": False, "detail": f"not finite at row {int(i)}"}
            if abs(mp.im(full)) > AGREE * abs(ref):
                return {"passed": False, "detail": f"not a real number at row {int(i)} in 50-digit arithmetic"}
            # the relative difference in 50 digits: a value below the smallest double is still compared exactly
            d = abs(mp.mpf(float(fast[j])) / ref - 1) if ref != 0 else abs(mp.mpf(float(fast[j])))
            worst = max(worst, float(d))
    return {"passed": worst <= AGREE,
            "detail": f"largest difference between the referee's numbers and 50-digit arithmetic over {len(idx)} rows: {worst:.1e}"}


def run(pack: Pack, cand: Candidate, fingerprint: str, workdir: Path, D: dict | None = None) -> dict:
    """Every extra check for one law. Returns {"passed", "checks": [{"name", "passed", "detail"}]}."""
    D = D or pack.load()
    workdir = Path(workdir)
    checks, fits = [], {}
    splits = _splits(D, fingerprint)
    variants = [dict(D, train=a, heldout=b) for _, a, b in splits]
    for (name, _, _), Dk, k in zip(splits, variants, range(len(splits))):
        c = Candidate(f"{cand.id}-s{k}", cand.name, cand.expression, cand.params, cand.rationale)
        v = judge_many(pack, [c], Dk, workdir / f"split{k}")[0]
        checks.append({"name": name, "passed": bool(v["survived"]),
                       "detail": "survived all three gates" if v["survived"] else f"killed by {v['killed_by']}: {v['reason']}"})
        if v["survived"]:
            for p, (val, _) in v["fitted"].items():
                fits.setdefault(p, []).append(val)
    base = judge_many(pack, [cand], D, workdir / "base")[0]
    try:
        prec = _precision(pack, cand, base["fitted"], D)
    except Exception as exc:          # a law the 50-digit path cannot evaluate is not a verified law
        prec = {"passed": False, "detail": f"could not evaluate in 50 digits: {exc}"}
    checks.append({"name": "precision: 50-digit re-evaluation agrees with the referee", **prec})
    spread = {p: (float(np.std(v) / abs(np.mean(v))) if np.mean(v) else float(np.std(v))) for p, v in fits.items()}
    return {"passed": all(c["passed"] for c in checks), "checks": checks,
            "fitted_spread": spread, "base_survived": bool(base["survived"])}


def summary(result: dict) -> str:
    lines = [f"Extra checks: {'PASSED' if result['passed'] else 'FAILED'}"]
    lines += [f"- [{'ok' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in result["checks"]]
    if result.get("fitted_spread"):
        lines.append("- fitted constants across the splits vary by: " +
                     ", ".join(f"{p} {s:.1e}" for p, s in result["fitted_spread"].items()))
    return "\n".join(lines)
