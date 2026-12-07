"""Differential testing: the Lean kernel and the independent Python dimension checker must agree
on hundreds of freshly generated random laws every run. Each law is sent to Lean with the verdict
Python predicts (homogeneous or not); Lean must prove that exact verdict."""
import random

import sympy as sp
from _util import needs_lean, run_seed

from nullius import lean
from nullius.units import DimError, dim_of, parse_unit

UNITS = ["m", "s", "kg", "K", "A", "m/s", "kg*m**2/s**2", "1", "1", "kg/s**2", "A*s", "m**3/(kg*s**2)"]
EXPONENTS = [sp.Integer(2), sp.Integer(-1), sp.Rational(1, 2), sp.Rational(-3, 2), sp.Integer(3), sp.Rational(1, 3)]
N_LAWS = 300


def random_law(rng, syms, dims):
    same_dim = {s: [t for t in syms if t != s and dims[t] == dims[s]] for s in syms}

    def gen(depth):
        if depth == 0 or rng.random() < 0.2:
            return rng.choice(syms) if rng.random() < 0.85 else sp.Integer(rng.randint(2, 9))
        op = rng.random()
        a = gen(depth - 1)
        if op < 0.28:
            return a * gen(depth - 1)
        if op < 0.42:
            return a / gen(depth - 1)
        if op < 0.6:  # a sum: dimensionless correction (often consistent) or an arbitrary term
            s = rng.choice(syms)
            partner = rng.choice(same_dim[s]) if same_dim[s] and rng.random() < 0.7 else rng.choice(syms)
            return a * (1 + s / partner) if rng.random() < 0.6 else a + gen(depth - 1)
        if op < 0.8:
            return a ** rng.choice(EXPONENTS)
        if op < 0.93:
            s = rng.choice(syms)
            partner = rng.choice(same_dim[s]) if same_dim[s] and rng.random() < 0.7 else rng.choice(syms)
            return a * rng.choice([sp.exp, sp.log, sp.sin, sp.cosh])(s / partner)
        return a ** (rng.choice(syms) / rng.choice(syms))  # non-numeric power
    return gen(rng.randint(1, 4))


@needs_lean
def test_lean_and_python_agree_on_random_laws(tmp_path):
    seed = run_seed("differential")
    rng = random.Random(seed)
    bodies, cases, skipped = [], [], 0
    for i in range(N_LAWS):
        units = [rng.choice(UNITS) for _ in range(7)]
        syms = [sp.Symbol(f"x{j}", positive=True) for j in range(7)]
        dims = {s: parse_unit(u) for s, u in zip(syms, units)}
        expr = random_law(rng, syms, dims)
        if expr.is_Number:
            skipped += 1
            continue
        try:
            d = dim_of(expr, dims)
            target_dim = d if rng.random() < 0.5 else parse_unit(rng.choice(UNITS))
            expected = d == target_dim
        except DimError:
            target_dim, expected = parse_unit(rng.choice(UNITS)), False
        y = sp.Symbol("y", positive=True)
        decls = [(y, target_dim, "target")] + [(s, dims[s], f"[{u}]") for s, u in zip(syms, units) if s in expr.free_symbols]
        try:
            bodies.append(lean.body(f"random law {i}", y, expr, decls, expected=expected))
        except ValueError:  # a construct the transcription does not support: Python must reject it too
            skipped += 1
            continue
        cases.append((str(expr), [str(dims[s]) for s in expr.free_symbols], expected))
    results = lean.check_many(bodies, tmp_path)
    disagreements = [(c, out[:300]) for c, (ok, out) in zip(cases, results) if not ok]
    n_true = sum(c[2] for c in cases)
    assert len(cases) >= 0.9 * N_LAWS, f"too many skipped ({skipped}); seed={seed}"
    assert 0.2 < n_true / len(cases) < 0.8, f"unbalanced sample ({n_true}/{len(cases)} homogeneous); seed={seed}"
    assert not disagreements, f"Lean and Python disagree (seed={seed}): {disagreements[:3]}"
