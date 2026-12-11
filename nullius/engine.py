"""The referee: every candidate law runs formal -> data -> simulation gates.
A candidate survives only if it passes all three; the first failure kills it."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mpmath as mp
import numpy as np
import sympy as sp
from scipy import optimize, stats

from . import lean
from .units import MPMATH, NUMPY, DimError, dim_of, fmt, for_numbers, parse, parse_unit

MAX_PARAMS = 6
EXACT_LADDER = (50, 100, 200, 400, 800)   # digits tried in turn by the exact re-evaluation
EXACT_RTOL = 1e-9      # float64 must agree with the exact value to this relative accuracy
CHECK_ALL = 512        # arrays up to this size are checked at every point; larger ones at SAMPLES points
SAMPLES = 16


@dataclass
class Sym:
    name: str
    unit: str          # SI base-unit expression, e.g. "kg*m**2/s**2"
    meaning: str
    value: float | None = None  # constants only


# A simulation check's prediction must be pinned down by the data: its uncertainty from the fitted constants may be at
# most this fraction of the value. (Every law on record that passes has at most 0.042; a constant the data cannot see
# gives an uncertainty of thousands of times the value, which would otherwise widen the check to pass anything.)
MAX_REL_SIGMA = 0.1


@dataclass
class Check:
    """One simulation / limit test: candidate prediction vs trusted reference."""
    name: str
    predicted: float
    reference: float
    tol: float               # allowed relative error
    sigma_pred: float = 0.0  # prediction uncertainty from fitted constants
    note: str = ""

    @property
    def rel_err(self) -> float:
        return (self.predicted - self.reference) / abs(self.reference)

    @property
    def passed(self) -> bool:
        """Within tol, widened by three times the prediction's own uncertainty. A prediction whose uncertainty is
        not finite, or larger than MAX_REL_SIGMA of the value, predicts nothing (its fitted constants are not pinned
        down by the data): the check is not performed, so it fails."""
        if not all(math.isfinite(x) for x in (self.predicted, self.reference, self.tol, self.sigma_pred)):
            return False
        if self.sigma_pred < 0 or self.sigma_pred > MAX_REL_SIGMA * abs(self.reference):
            return False
        return abs(self.predicted - self.reference) <= self.tol * abs(self.reference) + 3 * self.sigma_pred


@dataclass
class Pack:
    name: str
    title: str
    question: str
    target: Sym
    inputs: list[Sym]
    constants: list[Sym]
    load: Callable[[], dict]               # -> {X, y, sy, sx, train, labels}
    simulate: Callable[[Callable], list]   # (predict) -> list[Check]
    floor: float = 0.0                     # model-error floor, fraction of y, fixed before any fitting
    alpha: float = 1e-3                    # data gate: reject if chi^2 p-value < alpha
    nuisance: dict = field(default_factory=dict)  # input fitted from data, e.g. {"T": 3.0}
    reference: str = ""                    # the accepted law, used by mutate / calibrate
    data_note: str = ""
    sim_note: str = ""


@dataclass
class Candidate:
    id: str
    name: str
    expression: str
    params: dict = field(default_factory=dict)  # {"C": {"unit": "1", "guess": 6.0}}
    rationale: str = ""

    @classmethod
    def from_dict(cls, d: dict, default_id: str) -> "Candidate":
        return cls(id=str(d.get("id", default_id)), name=str(d.get("name", default_id)),
                   expression=str(d.get("expression", "")), params=d.get("params") or {},
                   rationale=str(d.get("rationale", "")))


class Model:
    """A candidate compiled to a numpy function of (inputs, constants, fitted params)."""

    def __init__(self, pack: Pack, cand: Candidate):
        self.pack = pack
        known = pack.inputs + pack.constants
        self.syms = {s.name: sp.Symbol(s.name, positive=True) for s in known}
        if not isinstance(cand.params, dict) or len(cand.params) > MAX_PARAMS:
            raise DimError(f"params must be an object with at most {MAX_PARAMS} entries")
        for p, spec in cand.params.items():
            if p in self.syms or p == pack.target.name or not p.isidentifier() or p in ("pi",):
                raise DimError(f"parameter name {p!r} clashes with a declared quantity or is invalid")
            if not isinstance(spec, dict) or not isinstance(spec.get("guess", 1.0), (int, float)):
                raise DimError(f"parameter {p!r} needs {{'unit': str, 'guess': number}}")
        self.psyms = {p: sp.Symbol(p, real=True) for p in cand.params}
        self.expr = parse(cand.expression, {**self.syms, **self.psyms})
        self.dims = {self.syms[s.name]: parse_unit(s.unit) for s in known}
        self.dims.update({self.psyms[p]: parse_unit(cand.params[p].get("unit", "1")) for p in cand.params})
        self.meaning = {self.syms[s.name]: f"{s.meaning} [{s.unit}]" for s in known}
        self.meaning.update({self.psyms[p]: f"fitted constant declared by proposer [{cand.params[p].get('unit', '1')}]"
                             for p in cand.params})
        self.target = sp.Symbol(pack.target.name, positive=True)
        self.target_dim = parse_unit(pack.target.unit)
        self.args = [self.syms[s.name] for s in known] + list(self.psyms.values())
        self.fn = sp.lambdify(self.args, for_numbers(self.expr), modules=NUMPY)
        self._d: dict = {}  # exact derivatives, compiled on first use
        self._exprs: dict = {(): self.expr}
        self._mp: dict = {}       # the same expressions compiled for 50-digit arithmetic, on first use
        self._trusted: dict = {}  # (expression, inputs) -> constants at which float64 was found exact
        self.exact = False        # when True, every evaluation is checked against 50-digit arithmetic

    def _eval(self, fn, X: dict, p, key: tuple = ()) -> np.ndarray:
        n = len(next(iter(X.values())))
        vals = [np.asarray(X[s.name], float) for s in self.pack.inputs]
        vals += [np.asarray(X.get(s.name, s.value), float) for s in self.pack.constants]
        vals += [float(v) for v in p]
        with np.errstate(all="ignore"):
            y = np.asarray(fn(*vals), dtype=float)
        y = np.broadcast_to(y, (n,)).astype(float)
        return self._exact(key, vals, y) if self.exact else y

    def _exact(self, key: tuple, vals: list, y: np.ndarray) -> np.ndarray:
        """Make the numbers independent of how the law is written.

        A law is a function, but float64 evaluates a formula: `cosh(x) - 1` and `2*sinh(x/2)**2` are the
        same function and differ in every digit at small x. Here the float64 values are compared with
        the expression evaluated in multi-precision arithmetic (50 digits and up), and replaced wherever they are not exact to
        1e-9. Small arrays are checked at every point. Large ones (simulation grids) are checked at
        their ends, at evenly spaced points and wherever float64 gave no finite number; between two
        checked points that are both exact the float64 values are kept, otherwise the whole stretch is
        recomputed. Where the exact value is itself not a finite real number, the law has no value
        there and the float64 result (inf or nan) stands."""
        n = len(y)
        arrays = [np.broadcast_to(v, (n,)) for v in vals]
        p = np.array([float(v) for v in vals[len(self.pack.inputs) + len(self.pack.constants):]])
        tag = (key, n, hashlib.blake2b(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays[:len(arrays) - len(p)]),
                                      digest_size=12).digest())
        seen = self._trusted.get(tag)
        if seen is not None and seen.shape == p.shape and np.all(np.abs(p - seen) <= 1e-3 * np.abs(seen)):
            return y
        fn = self._mp.get(key)
        if fn is None:
            fn = self._mp[key] = sp.lambdify(self.args, for_numbers(self._exprs[key]), modules=MPMATH)

        level = [0]   # index into EXACT_LADDER that the last point needed: neighbours need about the same

        def at(i, digits):
            with mp.workdps(digits):
                z = mp.mpmathify(fn(*[mp.mpf(float(a[i])) for a in arrays]))
                if not mp.isfinite(z) or abs(mp.im(z)) > mp.mpf(10) ** (-30) * abs(mp.re(z)):
                    return None
                return mp.re(z)

        def exact(i):
            """The value to more digits than float64 holds: computed at rising precision until two
            successive precisions agree (a difference of nearly equal terms can cancel 50 digits too)."""
            try:
                j = level[0]
                prev = at(i, EXACT_LADDER[j])
                while prev is not None and j + 1 < len(EXACT_LADDER):
                    nxt = at(i, EXACT_LADDER[j + 1])
                    if nxt is None:
                        return None
                    if prev != 0 and abs(nxt - prev) <= mp.mpf(10) ** (-20) * abs(nxt):
                        level[0] = j
                        return float(nxt)
                    prev, j = nxt, j + 1
                return None if prev is None else float(prev)   # top of the ladder (an exact zero ends here)
            except Exception:
                return None

        if n <= CHECK_ALL:
            idx = np.arange(n)
        else:
            idx = np.unique(np.concatenate([np.linspace(0, n - 1, SAMPLES).astype(int),
                                            np.flatnonzero(~np.isfinite(y))[:4 * SAMPLES]]))
        truth = [exact(int(i)) for i in idx]
        wrong = np.array([t is not None and not (abs(y[i] - t) <= EXACT_RTOL * abs(t)) for i, t in zip(idx, truth)])
        if not wrong.any():
            self._trusted[tag] = p
            return y
        y = y.copy()
        for i, t, w in zip(idx, truth, wrong):
            if w:
                y[i] = t
        if n > CHECK_ALL:                       # recompute every stretch that touches a wrong point
            def once(i):
                """One evaluation at the precision the last fully checked point needed, plus one rung."""
                try:
                    z = at(i, EXACT_LADDER[min(level[0] + 1, len(EXACT_LADDER) - 1)])
                    return None if z is None else float(z)
                except Exception:
                    return None

            for a in range(len(idx) - 1):
                if wrong[a] or wrong[a + 1]:
                    for c, i in enumerate(range(int(idx[a]) + 1, int(idx[a + 1]))):
                        # every 32nd point re-establishes the precision needed (two precisions must
                        # agree); the points between reuse it, since neighbours need about the same
                        t = exact(i) if c % 32 == 0 else once(i)
                        if t is not None:
                            y[i] = t
        return y

    def __call__(self, X: dict, p) -> np.ndarray:
        return self._eval(self.fn, X, p)

    def d(self, X: dict, p, *wrt: str) -> np.ndarray:
        """Exact partial derivative of the law with respect to the named fitted constants or declared
        quantities, in order (two names give a mixed second derivative). SymPy differentiates the
        expression, so no step size is involved: a finite difference whose step is tied to the size of
        a constant loses most of its digits when that constant is close to zero."""
        fn = self._d.get(wrt)
        if fn is None:
            expr = self.expr
            for name in wrt:
                expr = sp.diff(expr, self.psyms[name] if name in self.psyms else self.syms[name])
            self._exprs[wrt] = expr
            fn = self._d[wrt] = sp.lambdify(self.args, for_numbers(expr), modules=NUMPY)
        return self._eval(fn, X, p, wrt)


@dataclass
class GateResult:
    gate: str
    passed: bool
    summary: str
    metrics: dict = field(default_factory=dict)
    checks: list = field(default_factory=list)


# ----------------------------------------------------------------- formal gate
def formal_body(model: Model, cand: Candidate) -> tuple[str, str]:
    try:
        d = dim_of(model.expr, model.dims)
        py = "consistent" if d == model.target_dim else (
            f"right side is [{fmt(d)}] but {model.target} is [{fmt(model.target_dim)}]")
    except DimError as exc:
        py = str(exc)
    used = sorted(model.expr.free_symbols, key=lambda s: s.name)
    decls = [(model.target, model.target_dim, f"{model.pack.target.meaning} [{model.pack.target.unit}]")]
    decls += [(s, model.dims[s], model.meaning[s]) for s in used]
    title = f"{cand.id} {cand.name}: {model.target} = {cand.expression}"
    return lean.body(title, model.target, model.expr, decls), py


def formal_result(holds: bool | None, out: str, py: str, path: Path) -> GateResult:
    if holds is True:
        summary = "Lean kernel proved the law dimensionally homogeneous"
    elif holds is False:
        summary = f"Lean proved the law is NOT dimensionally homogeneous: {py}"
    else:
        summary = f"Lean could not check the law: {out[-300:]}"
    return GateResult("formal", holds is True, summary,
                      {"proof_file": str(path), "certificate": None if holds is None else lean.NAME[holds],
                       "lean_output": out[-1500:], "python_diagnosis": py,
                       "lean_and_python_agree": (holds is True) == (py == "consistent")})


# ------------------------------------------------------------------- data gate
def residual_fns(model: Model, pack: Pack, D: dict, k: int):
    """Closures over the data: inputs (with fitted nuisance values), noise scale and residuals.

    Without a model-error floor, residuals are (prediction - y) / sigma, sigma being the measurement
    error plus propagated input errors. With a floor (a fractional model error), residuals are taken
    in log space, ln(prediction / y) / sqrt((sigma/|y|)^2 + floor^2): the natural, unbiased form for
    percentage errors (a law that predicts the wrong sign gets an infinite residual).

    Every derivative is exact (Model.d). `resid.jac(theta, idx)` is the exact Jacobian of the residuals
    with respect to the fitted constants and nuisance values."""
    nuis = list(pack.nuisance)
    wrt = list(model.psyms)[:k] + nuis

    def X_of(theta, idx):
        X = {key: v[idx] for key, v in D["X"].items()}
        for j, nm in enumerate(nuis):
            X[nm] = np.full(int(idx.sum()), theta[k + j])
        return X

    def parts(theta, idx, base=None):
        """Prediction, measurement variance and the propagated input errors (dlaw/dinput * sigma_input)."""
        X = X_of(theta, idx)
        base = model(X, theta[:k]) if base is None else base
        y = D["y"][idx]
        meas = D["sy"][idx] ** 2 / (y ** 2 if pack.floor else 1.0)
        with np.errstate(all="ignore"):
            props = [(nm, model.d(X, theta[:k], nm) * sx[idx]) for nm, sx in D["sx"].items()]
        return X, base, y, meas, props

    def scale_of(base, meas, props):
        """Residual denominator: absolute sigma (no floor) or relative sigma in log space (floor).
        Propagated input errors are measured against the law's own prediction, so a law cannot
        widen its error bars by predicting absurdly large values."""
        with np.errstate(all="ignore"):
            if pack.floor:
                return np.sqrt(meas + sum((d / base) ** 2 for _, d in props) + pack.floor ** 2)
            return np.sqrt(meas + sum(d ** 2 for _, d in props))

    def deviation(base, y):
        if not pack.floor:
            return base - y
        with np.errstate(all="ignore"):
            ratio = base / y
            return np.where(ratio > 0, np.log(np.where(ratio > 0, ratio, 1.0)), np.inf)

    def scale(theta, idx, base=None):
        _, base, _, meas, props = parts(theta, idx, base)
        return scale_of(base, meas, props)

    def resid(theta, idx):
        _, base, y, meas, props = parts(theta, idx)
        return deviation(base, y) / scale_of(base, meas, props)

    def jac(theta, idx):
        X, base, y, meas, props = parts(theta, idx)
        s, dev, p = scale_of(base, meas, props), deviation(base, y), theta[:k]
        cols = []
        with np.errstate(all="ignore"):
            for nm in wrt:
                db = model.d(X, p, nm)
                dvar = np.zeros_like(base)  # derivative of the propagated variance
                for xn, d in props:
                    dd = model.d(X, p, xn, nm) * D["sx"][xn][idx]
                    dvar = dvar + (2 * (d / base) * (dd / base - d * db / base ** 2) if pack.floor else 2 * d * dd)
                cols.append((db / base if pack.floor else db) / s - dev * dvar / (2 * s ** 3))
        return np.stack(cols, axis=1) if cols else np.empty((len(base), 0))

    resid.jac = jac
    return X_of, scale, resid


def _polish(fun, jac, best, iters: int = 50):
    """Finish a fit with Gauss-Newton steps until the steps stop shrinking: the stationary point, to
    rounding. An optimiser that stops when the cost stops improving (scipy's default tolerance is 1e-8,
    and a cost cannot resolve changes below 1e-16) leaves the fitted constants good to only about
    1e-8, so they, their covariance and everything computed from them depend on the processor's
    last-digit rounding. The exact Jacobian makes the step itself accurate. Returns (u, Jacobian)."""
    u = best.x
    try:                       # the search ran in float64; the polish starts from the exact residual and Jacobian
        with np.errstate(all="ignore"):
            r, J = fun(u), jac(u)
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(J))):
            raise ValueError("not finite")
    except Exception:
        r, J = best.fun, best.jac
    cost0, last = float(r @ r), math.inf
    with np.errstate(all="ignore"):
        for _ in range(iters):
            try:
                step = np.linalg.lstsq(J, -r, rcond=None)[0]
                u2 = u + step
                r2, J2 = fun(u2), jac(u2)
            except Exception:
                break
            size = float(np.linalg.norm(step))
            if not (np.all(np.isfinite(r2)) and np.all(np.isfinite(J2))) or float(r2 @ r2) > cost0 * (1 + 1e-9):
                break
            if size >= 0.5 * last:  # no longer converging: the previous point is already at the rounding floor
                break
            u, r, J, last = u2, r2, J2, size
            if size <= 1e-16 * float(np.linalg.norm(u)):
                break
    return u, J


def data_gate(model: Model, pack: Pack, cand: Candidate, D: dict):
    k = len(cand.params)
    names = list(cand.params) + list(pack.nuisance)
    x0 = np.array([float(cand.params[p].get("guess", 1.0)) for p in cand.params] +
                  [float(pack.nuisance[n]) for n in pack.nuisance])
    n_all = len(D["y"])
    X_of, _, resid = residual_fns(model, pack, D, k)
    every = np.ones(n_all, bool)
    theta, cov = x0, None
    train = D["train"]
    heldout = D.get("heldout", ~train)   # rows no fit and no proposer has seen (default: all but the training rows)
    model.exact = False
    if names:
        best = None
        s0 = np.where(x0 != 0, np.abs(x0), 1.0)  # fit u = theta / s0, so every variable is of order 1
        fun, jac = (lambda u: resid(u * s0, train)), (lambda u: resid.jac(u * s0, train) * s0)
        for start in (1, 10, 0.1, 100, 0.01, 1e3, 1e-3):
            try:
                with np.errstate(all="ignore"):
                    r = optimize.least_squares(fun, x0 / s0 * start, jac=jac, method="trf", max_nfev=3000)
            except Exception:
                continue
            if np.all(np.isfinite(r.fun)) and (best is None or r.cost < best.cost):
                best = r
        if best is None:
            return GateResult("data", False, "fit to training data failed (non-finite predictions)",
                              {"n_train": int(train.sum())}), x0, None
        model.exact = True   # the search above may be rough; from here every number is exact
        best_u, best_jac = _polish(fun, jac, best)
        theta = best_u * s0
        cov = np.diag(s0) @ np.linalg.pinv(best_jac.T @ best_jac) @ np.diag(s0)
        ev = heldout
        note = (f"fitted {', '.join(names)} on {int(train.sum())} training points; scored on {int(ev.sum())} "
                "held-out points, counting the fitted constants' own uncertainty")
    elif D.get("seen_training"):
        # Numbers a proposer chose while looking at the training rows are constants fitted by eye:
        # the law is scored only on rows the proposer never saw.
        ev = heldout
        note = (f"no free constants; the proposer saw the training rows, so scored on the {int(ev.sum())} "
                "held-out points")
    else:
        ev = every
        note = f"no free constants; scored on all {n_all} points"
    model.exact = True

    r = resid(theta, ev)
    pred = model(X_of(theta, ev), theta[:k])
    finite = bool(np.all(np.isfinite(r)))
    chi2 = float(np.sum(r ** 2)) if finite else float("inf")
    if finite and cov is not None:
        # Held-out residuals share the error of the fitted constants, so they are correlated:
        # cov(r) = I + G C G^T with G = dr/dtheta. Scoring with that covariance makes chi2 follow
        # chi2(dof) for a true law (measured by `nullius verify`); ignoring it kills true laws too often.
        G = resid.jac(theta, ev)
        if np.all(np.isfinite(G)):
            chi2 = float(r @ np.linalg.solve(np.eye(len(r)) + G @ cov @ G.T, r))
    dof = int(ev.sum())
    p = float(stats.chi2.sf(chi2, dof)) if finite else 0.0
    rel = (pred - D["y"][ev]) / np.abs(D["y"][ev])
    worst = int(np.nanargmax(np.abs(rel))) if finite else 0
    labels = np.asarray(D["labels"])[ev]
    r_all = resid(theta, every)
    bic = float(np.sum(r_all ** 2) + len(names) * math.log(n_all)) if np.all(np.isfinite(r_all)) else None
    passed = finite and p >= pack.alpha
    fitted = {nm: [float(theta[j]), float(math.sqrt(max(cov[j, j], 0.0)))] for j, nm in enumerate(names)}
    verdict = "consistent with the data" if passed else "rejected by the data"
    summary = (f"{verdict}: chi2/dof = {chi2 / dof:.3g} (p = {p:.2g}); worst point {labels[worst]} "
               f"off by {100 * rel[worst]:+.3g}%") if finite else "predictions are not finite on the data"
    metrics = {"chi2": chi2, "dof": dof, "chi2_per_dof": chi2 / dof, "p_value": p,
               "max_abs_rel_err": float(np.nanmax(np.abs(rel))) if finite else None,
               "median_abs_rel_err": float(np.nanmedian(np.abs(rel))) if finite else None,
               "worst_point": str(labels[worst]), "fitted": fitted, "bic": bic, "note": note,
               "residuals": {str(lb): float(x) for lb, x in zip(labels, rel)} if finite else {}}
    return GateResult("data", passed, summary, metrics), theta, cov


# ------------------------------------------------------------- simulation gate
def sim_gate(model: Model, pack: Pack, cand: Candidate, theta, cov) -> GateResult:
    k = len(cand.params)
    p_hat = np.asarray(theta[:k], float)
    C = None if cov is None else cov[:k, :k]

    def predict(X):
        y = model(X, p_hat)
        if k == 0 or C is None:
            return y, np.zeros_like(y)
        J = np.stack([model.d(X, p_hat, nm) for nm in list(cand.params)], axis=1)  # exact dlaw/dconstant
        return y, np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, C, J), 0.0))

    model.exact = True
    checks = pack.simulate(predict)
    failed = [c for c in checks if not c.passed]
    if not failed:
        summary = f"agrees with simulation in all {len(checks)} regimes"
    else:
        w = max(failed, key=lambda c: abs(c.rel_err) if math.isfinite(c.rel_err) else float("inf"))
        summary = (f"fails {len(failed)}/{len(checks)} simulation checks; worst: {w.name} "
                   f"(predicted {w.predicted:.4g} vs {w.reference:.4g}, {100 * w.rel_err:+.3g}%)")
    rows = [{"name": c.name, "predicted": c.predicted, "reference": c.reference, "rel_err": c.rel_err,
             "tol": c.tol, "sigma_pred": c.sigma_pred, "passed": c.passed, "note": c.note} for c in checks]
    return GateResult("simulation", not failed, summary, {"n_checks": len(checks), "n_failed": len(failed)}, rows)


# ----------------------------------------------------------------------- judge
def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)[:60] or "candidate"


def judge_many(pack: Pack, cands: list[Candidate], D: dict, outdir: Path) -> list[dict]:
    """Judge a batch: one Lean process for every formal check, then data and simulation."""
    outdir = Path(outdir)
    (outdir / "lean").mkdir(parents=True, exist_ok=True)
    models: list = []
    formal: dict[int, GateResult] = {}
    bodies, slots = [], []
    for i, c in enumerate(cands):
        try:
            m = Model(pack, c)
        except Exception as exc:  # malformed proposal: syntax, unknown names, unsafe numbers, bad params
            models.append(None)
            formal[i] = GateResult("formal", False, f"could not read the law: {exc}")
            continue
        models.append(m)
        if m.expr.has(sp.I, sp.zoo, sp.oo, sp.nan):
            formal[i] = GateResult("formal", False, f"law is not a finite real expression: {m.expr}")
            continue
        try:
            b, py = formal_body(m, c)
        except Exception as exc:
            formal[i] = GateResult("formal", False, f"could not transcribe the law for Lean: {exc}")
            continue
        bodies.append(b)
        slots.append((i, py, outdir / "lean" / f"{_safe(c.id)}.lean"))
    for (i, py, path), b, (holds, out) in zip(slots, bodies, lean.check_many(bodies, outdir / "lean")):
        path.write_text(lean.certificate(b, holds))  # the theorem Lean proved, re-checkable with `lean <file>`
        formal[i] = formal_result(holds, out, py, path)
    return [_finish(pack, c, models[i], formal[i], D) for i, c in enumerate(cands)]


def _finish(pack, cand, model, g_formal, D) -> dict:
    gates, fitted, bic = [g_formal], {}, None
    if g_formal.passed:  # a dimensionally broken law has no meaningful numbers to test
        try:
            g, theta, cov = data_gate(model, pack, cand, D)
        except Exception as exc:
            g, theta, cov = GateResult("data", False, f"evaluation crashed: {exc}"), None, None
        gates.append(g)
        fitted, bic = g.metrics.get("fitted", {}), g.metrics.get("bic")
        if theta is None:
            theta = [float(p.get("guess", 1.0)) for p in cand.params.values()]
        try:
            gates.append(sim_gate(model, pack, cand, theta, cov))
        except Exception as exc:
            gates.append(GateResult("simulation", False, f"evaluation crashed: {exc}"))
    killed = next((g for g in gates if not g.passed), None)
    protocol = {"protocol": {"proposer_saw_training_rows": True}} if D.get("seen_training") else {}
    return {**protocol, "id": cand.id, "name": cand.name, "expression": cand.expression, "params": cand.params,
            "rationale": cand.rationale, "survived": killed is None,
            "killed_by": killed.gate if killed else None,
            "reason": killed.summary if killed else "passed formal, data and simulation gates",
            "fitted": fitted, "bic": bic,
            "gates": [{"gate": g.gate, "passed": g.passed, "summary": g.summary,
                       "metrics": g.metrics, "checks": g.checks} for g in gates]}


def judge(pack: Pack, cand: Candidate, D: dict, outdir: Path) -> dict:
    return judge_many(pack, [cand], D, outdir)[0]


def judge_all(pack: Pack, cands: list[Candidate], outdir: Path) -> list[dict]:
    verdicts = judge_many(pack, cands, pack.load(), outdir)
    write_ledger(pack, verdicts, outdir)
    return verdicts


def summary_table(verdicts: list[dict]) -> str:
    def cell(v, gate):
        g = next((x for x in v["gates"] if x["gate"] == gate), None)
        if g is None:
            return "—"
        mark = "PASS" if g["passed"] else "FAIL"
        if gate == "data" and "chi2_per_dof" in g["metrics"]:
            return f"{mark} chi2/dof={g['metrics']['chi2_per_dof']:.3g}"
        if gate == "simulation" and "n_checks" in g["metrics"]:
            m = g["metrics"]
            return f"{mark} {m['n_checks'] - m['n_failed']}/{m['n_checks']}"
        return mark
    lines = ["| id | candidate | formal (Lean) | data | simulation | verdict |",
             "|---|---|---|---|---|---|"]
    for v in verdicts:
        verdict = "SURVIVES" if v["survived"] else f"killed by {v['killed_by']}"
        fit = "; ".join(f"{k}={a:.6g}±{b:.2g}" for k, (a, b) in v["fitted"].items())
        lines.append(f"| {v['id']} | {v['name']} `{v['expression']}`{' (' + fit + ')' if fit else ''} | "
                     f"{cell(v, 'formal')} | {cell(v, 'data')} | {cell(v, 'simulation')} | {verdict} |")
    survivors = sorted((v for v in verdicts if v["survived"]), key=lambda v: v["bic"] if v["bic"] is not None else 1e99)
    if survivors:
        lines.append(f"\nBest survivor (lowest BIC, penalises fitted constants): {survivors[0]['id']} {survivors[0]['name']}")
    return "\n".join(lines)


def write_ledger(pack: Pack, verdicts: list[dict], outdir: Path) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "verdicts.json").write_text(json.dumps({"pack": pack.name, "title": pack.title,
                                                       "verdicts": verdicts}, indent=2, default=float))
    (outdir / "summary.md").write_text(f"# {pack.title}\n\n{summary_table(verdicts)}\n")
