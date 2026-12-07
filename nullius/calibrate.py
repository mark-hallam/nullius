"""Monte Carlo calibration of the data gate.

Generate synthetic data sets from the accepted law using exactly the noise
model the data gate assumes, then ask: how often is the TRUE law wrongly
killed (should be about alpha), and how often is a law that is off by delta
correctly killed (power)? This gives, per pack, the smallest error the
referee reliably catches.
"""
from __future__ import annotations

import numpy as np

from .engine import Candidate, Model, Pack, data_gate, residual_fns

DELTAS = (0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1)


def run(pack: Pack, n: int = 100, seed: int = 0, deltas=DELTAS, expression: str | None = None) -> dict:
    expr = expression or pack.reference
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
    kills = {d: 0 for d in deltas}
    for _ in range(n):
        eps = rng.normal(0.0, 1.0, len(y_true))
        y = y_true * np.exp(eps * s) if pack.floor else y_true + eps * s
        Dsyn = dict(D, y=y)
        for d in deltas:
            g, _, _ = data_gate(models[d], pack, laws[d], Dsyn)
            kills[d] += not g.passed
    rate = {d: kills[d] / n for d in deltas}
    caught = [d for d in deltas if d > 0 and rate[d] >= 0.95]
    return {"pack": pack.name, "law": expr, "replicates": n, "alpha": pack.alpha,
            "false_kill_rate": rate[deltas[0]] if deltas[0] == 0 else None,
            "kill_rate_by_error": {f"{d:g}": rate[d] for d in deltas},
            "smallest_error_caught_95pct": min(caught) if caught else None}
