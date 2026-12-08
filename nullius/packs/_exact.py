"""Packs whose "data" are an exactly computable relation with no closed form.

Shared by the transport packs added after the Lorenz number: the data gate scores a law on exact points,
and the simulation gate demands (1) a largest relative error below `bar` on a dense exact grid and
(2) at points far out in each limit, the law's DEVIATION FROM THE LIMITING VALUE to within `approach`:
a law may have the right limit and still approach it wrongly, and that is what kills a careless join.
"""
import csv
from pathlib import Path

import numpy as np

from ..engine import Check

DATA_DIR = Path(__file__).parent / "data"


def load_csv(name: str, inputs: list[str], target: str, label):
    def load():
        rows = list(csv.DictReader(open(DATA_DIR / name)))
        col = lambda k: np.array([float(r[k]) for r in rows])
        return {"X": {k: col(k) for k in inputs}, "y": col(target), "sy": np.zeros(len(rows)), "sx": {},
                "train": np.arange(len(rows)) % 2 == 0, "labels": [label(r) for r in rows]}
    load.data_path = DATA_DIR / name                    # the ledger hashes the file behind every pack
    return load


def simulate_exact(dense, far, bar: float = 1e-3, approach: float = 0.02, where=None):
    """dense() -> (X, y_exact); far() -> [(name, X_one_point, y_exact, y_limit)]."""
    def simulate(predict):
        X, y = dense()
        yp, _ = predict(X)
        with np.errstate(all="ignore"):
            err = np.abs(yp / y - 1)
        worst = float(np.nanmax(err)) if np.all(np.isfinite(err)) else float("inf")
        at = f"; it occurs at {where(X, int(np.nanargmax(err)))}" if where and np.isfinite(worst) else ""
        checks = [Check(f"largest error anywhere ({len(y)} exact points)", 1 + worst, 1.0, tol=bar,
                        note="1 + largest relative error" + at)]
        for name, X1, y_exact, y_limit in far():
            y1, sig = predict(X1)
            dev = y_exact - y_limit
            checks.append(Check(f"{name}: approach to the limit", float(y1[0] - y_limit) / dev, 1.0, tol=approach,
                                sigma_pred=float(sig[0]) / abs(dev),
                                note="(law - limiting value)/(exact - limiting value)"))
        return checks
    return simulate
