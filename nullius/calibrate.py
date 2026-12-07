"""Monte Carlo calibration of the data gate.

Generate synthetic data sets from the accepted law using exactly the noise
model the data gate assumes, then ask: how often is the TRUE law wrongly
killed (should be about alpha), and how often is a law that is off by delta
correctly killed (power)? This gives, per pack, the smallest error the
referee reliably catches.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .engine import Candidate, Model, Pack, data_gate, residual_fns

DELTAS = (0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1)


def run(pack: Pack, n: int = 100, seed: int = 0, deltas=DELTAS, expression: str | None = None,
        n_null: int | None = None) -> dict:
    """n replicates per error size; n_null (default n) replicates of the true law itself."""
    expr = expression or pack.reference
    n_null = n if n_null is None else n_null
    D = pack.load()
    rng = np.random.default_rng(seed)
    base = Candidate("ref", "reference", expr)
    model = Model(pack, base)
    _, theta, _ = data_gate(model, pack, base, D)   # nuisance values (e.g. CMB temperature) from real data
    every = np.ones(len(D["y"]), bool)
    X_of, _, _ = residual_fns(model, pack, D, 0)
    y_true = model(X_of(theta, every), [])
    _, scale, _ = residual_fns(model, pack, dict(D, y=y_true), 0)
    s = scale(theta, every, y_true)                  # the gate's own noise model, at the true values
    laws = {d: Candidate(f"d{d}", f"off by {d:g}", f"({expr})*{1 + d!r}" if d else expr) for d in deltas}
    models = {d: Model(pack, c) for d, c in laws.items()}
    kills, runs, null_p = {d: 0 for d in deltas}, {d: 0 for d in deltas}, []
    for i in range(max(n, n_null)):
        eps = rng.normal(0.0, 1.0, len(y_true))    # one noise draw per replicate, shared by every law
        y = y_true * np.exp(eps * s) if pack.floor else y_true + eps * s
        Dsyn = dict(D, y=y)
        for d in deltas:
            if i >= (n_null if d == 0 else n):
                continue
            g, _, _ = data_gate(models[d], pack, laws[d], Dsyn)
            kills[d] += not g.passed
            runs[d] += 1
            if d == 0:
                null_p.append(g.metrics.get("p_value", 0.0))
    rate = {d: kills[d] / runs[d] for d in deltas if runs[d]}
    caught = [d for d in rate if d > 0 and rate[d] >= 0.95]
    out = {"pack": pack.name, "law": expr, "replicates": n, "alpha": pack.alpha,
           "false_kill_rate": rate.get(0.0) if 0.0 in deltas else None,
           "kill_rate_by_error": {f"{d:g}": rate[d] for d in rate},
           "kills_by_error": {f"{d:g}": [kills[d], runs[d]] for d in rate},
           "smallest_error_caught_95pct": min(caught) if caught else None}
    if null_p:
        ks = stats.kstest(null_p, "uniform")
        pv = np.asarray(null_p)
        out.update({"null_replicates": len(null_p), "false_kills": kills[0.0],
                    "p_value_uniformity_ks": {"statistic": float(ks.statistic), "p": float(ks.pvalue)},
                    # for a calibrated gate, a fraction t of true-law p-values falls below t, for every t
                    "null_tail": {f"{t:g}": int(np.sum(pv < t)) for t in (0.05, 0.01, pack.alpha)},
                    "excess_false_kills_p": float(stats.binomtest(kills[0.0], len(null_p), pack.alpha,
                                                                   alternative="greater").pvalue)})
    return out
