"""Numbers that reproduce on any machine: exact derivatives and fits converged to rounding.

Why these tests exist: the first golden master, recorded on one processor, did not reproduce on another.
Two causes, both fixed in engine.py and pinned here:
  1. derivatives were finite differences with a step tied to the size of the fitted constant, so a constant
     close to zero (the quantum defect d = 0.00001) gave a derivative with only 4-5 correct digits;
  2. fits stopped at the optimiser's default tolerance, leaving the constants good to about 1e-8.
"""
import math

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from _util import PACK_NAMES, candidates

from nullius.engine import Candidate, Model, data_gate, residual_fns, sim_gate
from nullius.packs import PACKS, hydrogen

FITTED = [(p, c) for p in PACK_NAMES for c in candidates(p) if c.params or PACKS[p].nuisance]


def _point(pack, D, row):
    """One data row as scalars, with nuisance inputs at their starting values."""
    X = {k: np.array([v[row]]) for k, v in D["X"].items()}
    X.update({k: np.array([v]) for k, v in pack.nuisance.items()})
    return X


@pytest.mark.parametrize("pack_name,cand", FITTED, ids=[c.id for _, c in FITTED])
def test_exact_derivatives_match_40_digit_differentiation(pack_name, cand):
    pack = PACKS[pack_name]
    try:
        model = Model(pack, cand)
    except Exception:
        pytest.skip("not a readable law")
    D = pack.load()
    p0 = [float(s.get("guess", 1.0)) for s in cand.params.values()]
    f = sp.lambdify(model.args, model.expr, modules="mpmath")
    names = list(cand.params) + [s.name for s in pack.inputs]
    checked = 0
    for row in (0, len(D["y"]) // 2, len(D["y"]) - 1):
        X = _point(pack, D, row)
        vals = [mp.mpf(float(X[s.name][0])) for s in pack.inputs] + [mp.mpf(s.value) for s in pack.constants]
        vals += [mp.mpf(v) for v in p0]
        for name in names:
            i = [str(a) for a in model.args].index(name)
            with mp.workdps(40):
                ref = mp.diff(lambda v: f(*vals[:i], v, *vals[i + 1:]), vals[i])
            got = float(model.d(X, p0, name)[0])
            if not (mp.isfinite(ref) and math.isfinite(got)) or ref == 0:
                continue  # e.g. exp(1e-22) - 1, which is 0 in double precision: the law itself is not finite
            assert abs(got / float(ref) - 1) < 1e-9, f"d({cand.id})/d{name}: {got} vs {ref}"
            checked += 1
    if not checked:
        pytest.skip("law is not finite in double precision at its starting constants")


@pytest.mark.parametrize("pack_name,cand", FITTED, ids=[c.id for _, c in FITTED])
def test_residual_jacobian_matches_five_point_differences(pack_name, cand):
    """The Jacobian handed to the optimiser, including nuisance inputs (the CMB temperature) and the way the
    error bars themselves move with the constants (propagated input errors, Kepler)."""
    pack = PACKS[pack_name]
    try:
        model = Model(pack, cand)
    except Exception:
        pytest.skip("not a readable law")
    D, k = pack.load(), len(cand.params)
    _, _, resid = residual_fns(model, pack, D, k)
    theta = np.array([float(s.get("guess", 1.0)) for s in cand.params.values()] + list(pack.nuisance.values()), float)
    every = np.ones(len(D["y"]), bool)
    r0 = resid(theta, every)
    if not np.all(np.isfinite(r0)):
        pytest.skip("law is not finite at its starting constants")
    J = resid.jac(theta, every)
    assert J.shape == (len(r0), len(theta))
    for j in range(len(theta)):
        h = 1e-3 * abs(theta[j])

        def at(m):
            t = theta.copy()
            t[j] += m * h
            return resid(t, every)

        ref = (at(-2) - 8 * at(-1) + 8 * at(1) - at(2)) / (12 * h)  # error O(h^4)
        coarse = (at(-4) - 8 * at(-2) + 8 * at(2) - at(4)) / (24 * h)
        if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(coarse))):
            continue
        # the reference's own error (truncation and rounding), estimated from the same stencil at twice the step
        ref_err = np.linalg.norm(ref - coarse)
        assert np.linalg.norm(J[:, j] - ref) <= 1e-7 * np.linalg.norm(ref) + 2 * ref_err + 1e-12, (cand.id, j)
        assert ref_err <= 1e-2 * np.linalg.norm(ref) or cand.id not in SURVIVING, f"{cand.id}: weak reference"


SURVIVING = {"K8", "B1", "B7", "H9", "W6"}  # laws with fitted constants that pass all three gates
SURVIVING_FITS = [("kepler", "K8"), ("blackbody", "B1"), ("blackbody", "B7"), ("hydrogen", "H7"), ("hydrogen", "H8"),
                  ("hydrogen", "H9"), ("wiedemann-franz", "W6")]


@pytest.mark.parametrize("pack_name,cid", SURVIVING_FITS, ids=[c for _, c in SURVIVING_FITS])
def test_fit_is_converged_and_does_not_depend_on_the_starting_guess(pack_name, cid):
    pack = PACKS[pack_name]
    cand = next(c for c in candidates(pack_name) if c.id == cid)
    D = pack.load()
    runs = []
    for factor in (1.0, 0.8, 1.25):
        params = {p: dict(s, guess=float(s.get("guess", 1.0)) * factor) for p, s in cand.params.items()}
        c = Candidate(cand.id, cand.name, cand.expression, params)
        g, theta, cov = data_gate(Model(pack, c), pack, c, D)
        runs.append((np.asarray(theta, float), np.sqrt(np.diag(cov)), g.metrics["chi2"]))
    theta0, sigma0, chi0 = runs[0]
    for theta, sigma, chi in runs[1:]:
        assert np.all(np.abs(theta - theta0) <= 1e-9 * sigma0), f"{cid}: {theta} vs {theta0} (sigma {sigma0})"
        assert np.allclose(sigma, sigma0, rtol=1e-9, atol=0)
        assert math.isclose(chi, chi0, rel_tol=1e-9)


def test_uncertainty_of_a_constant_close_to_zero_is_propagated_exactly():
    """The quantum defect fits as d = 0.00001 +/- 0.00003. E = -K/(n-d)^2, so dE/dd = 2E/(n-d) exactly."""
    pack = PACKS["hydrogen"]
    cand = next(c for c in candidates("hydrogen") if c.id == "H9")
    model = Model(pack, cand)
    g, theta, cov = data_gate(model, pack, cand, pack.load())
    d, sigma_d = float(theta[0]), math.sqrt(cov[0, 0])
    assert abs(d) < 3 * sigma_d < 1e-3  # the case that broke: a constant far smaller than the scale it acts on
    checks = sim_gate(model, pack, cand, theta, cov).checks
    refs = hydrogen.references()
    assert len(checks) == len(refs)
    for c, (_, _, _, _, n, _, _) in zip(checks, refs):
        assert math.isclose(c["sigma_pred"], abs(2 * c["predicted"] / (n - d)) * sigma_d, rel_tol=1e-12), c["name"]
