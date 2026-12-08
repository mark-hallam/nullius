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


SAME_LAW = [  # one function, written so that float64 loses its digits in one form
    ("blackbody", "2*h*nu**3/(c**2*(exp(h*nu/(k_B*T)) - 1))",
     "h*nu**3/c**2*(sinh(h*nu/(k_B*T))/(cosh(h*nu/(k_B*T)) - 1) - 1)"),
    ("blackbody", "2*h*nu**3/(c**2*(exp(h*nu/(k_B*T)) - 1))",
     "h*nu**3/c**2*(cosh(h*nu/(2*k_B*T))/sinh(h*nu/(2*k_B*T)) - 1)"),
    ("hydrogen", "-(m*M/(m+M))*Z**2*e**4/(8*eps0**2*h**2*n**2)",
     "-(m+M)*(1 - tanh(log(M/m)/2)**2)*Z**2*e**4/(32*eps0**2*h**2*n**2)"),
    ("kepler", "2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*sqrt(a**3/(G*M)-a**3*m/(G*M*(M+m)))"),
    ("kepler", "2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*sqrt(a**3/(G*M))*exp(-log(1+m/M)/2)"),
]


@pytest.mark.parametrize("pack_name,a,b", SAME_LAW, ids=[f"{p}-{i}" for i, (p, _, _) in enumerate(SAME_LAW)])
def test_a_verdict_does_not_depend_on_how_the_law_is_written(pack_name, a, b, tmp_path):
    """The same function written two ways gets the same verdict and the same numbers. The second form of
    Planck's law divides by cosh(x) - 1, which is 0 in float64 for small x: it used to be killed by simulation."""
    import json

    from nullius import ledger
    from nullius.engine import judge_all
    from nullius.verify import compare
    pack = PACKS[pack_name]
    ca, cb = Candidate("L", "law", a), Candidate("L", "law", b)
    assert ledger.fingerprint(pack, ca) == ledger.fingerprint(pack, cb)
    va = judge_all(pack, [ca], tmp_path / "a")[0]
    vb = judge_all(pack, [cb], tmp_path / "b")[0]
    strip = lambda v: json.loads(json.dumps({k: x for k, x in v.items() if k != "expression"}, default=float))
    va, vb = strip(va), strip(vb)
    for v in (va, vb):                      # the Lean transcriptions differ by construction
        v["gates"][0]["metrics"].pop("python_diagnosis", None)
    assert va["survived"] == vb["survived"] is True
    assert compare(va, vb) == []


def test_exact_evaluation_replaces_only_what_float64_gets_wrong():
    pack = PACKS["blackbody"]
    m = Model(pack, Candidate("L", "law", "h*nu**3/c**2*(sinh(h*nu/(k_B*T))/(cosh(h*nu/(k_B*T)) - 1) - 1)"))
    ref = Model(pack, Candidate("L", "law", "2*h*nu**3/(c**2*(exp(h*nu/(k_B*T)) - 1))"))
    x = np.geomspace(1e-8, 160.0, 5001)
    X = {"nu": x * 1.380649e-23 * 2.725 / 6.62607015e-34, "T": np.full(x.size, 2.725)}
    rough = m(X, [])
    assert not np.all(np.isfinite(rough))                              # float64 alone: division by zero
    m.exact = ref.exact = True
    assert np.allclose(m(X, []), ref(X, []), rtol=1e-8, atol=0.0)      # exact: the two forms agree everywhere
    # a law with nothing to repair is checked once and then trusted for nearby constants
    kp = PACKS["kepler"]
    newton = Model(kp, Candidate("L", "law", "2*pi*sqrt(a**3/(G*(M+m)))"))
    newton.exact = True
    Xk = kp.load()["X"]
    assert np.array_equal(newton(Xk, []), Model(kp, Candidate("L", "law", "2*pi*sqrt(a**3/(G*(M+m)))"))(Xk, []))
    assert len(newton._trusted) == 1


def test_a_law_with_no_constants_is_scored_on_unseen_rows_when_the_proposer_saw_the_rest(tmp_path):
    pack = PACKS["kepler"]
    D = pack.load()
    law = Candidate("L", "law", "2*pi*sqrt(a**3/(G*(M+m)))")
    g_all, _, _ = data_gate(Model(pack, law), pack, law, D)
    g_new, _, _ = data_gate(Model(pack, law), pack, law, dict(D, seen_training=True))
    assert g_all.metrics["dof"] == len(D["y"]) and g_new.metrics["dof"] == int((~D["train"]).sum())
    assert "held-out" in g_new.metrics["note"] and g_new.passed
    # a constant tuned by eye to the training rows (the planets) does not carry over to the moons
    tuned = Candidate("L", "law", "2*pi*sqrt(a**3/(G*M))*(1 + 1500*m/M)")
    assert not data_gate(Model(pack, tuned), pack, tuned, dict(D, seen_training=True))[0].passed


def test_bessel_functions_and_square_root_of_a_square():
    """besselk0 and besselk1 parse, evaluate like scipy, differentiate exactly and are certified by Lean's rule for
    functions; sqrt(x**2), which SymPy writes as |x|, keeps the dimension of x."""
    import scipy.special as ss
    from nullius.units import DimError, dim_of, parse, parse_unit
    from nullius.lean import to_lean
    syms = {"T": sp.Symbol("T", positive=True), "T_c": sp.Symbol("T_c", positive=True), "x": sp.Symbol("x", real=True)}
    e = parse("besselk0(T_c/T) + 2*besselk1(2*T_c/T)", syms)
    f = sp.lambdify([syms["T"], syms["T_c"]], e, modules=__import__("nullius.units", fromlist=["NUMPY"]).NUMPY)
    assert f(2.0, 7.0) == pytest.approx(ss.k0(3.5) + 2 * ss.k1(7.0), rel=1e-14)
    d = sp.lambdify([syms["T"], syms["T_c"]], sp.diff(e, syms["T"]), modules=__import__("nullius.units", fromlist=["NUMPY"]).NUMPY)
    assert d(2.0, 7.0) == pytest.approx((f(2.0 + 1e-6, 7.0) - f(2.0 - 1e-6, 7.0)) / 2e-6, rel=1e-7)
    dims = {syms["T"]: parse_unit("K"), syms["T_c"]: parse_unit("K"), syms["x"]: parse_unit("m")}
    assert dim_of(e, dims) == parse_unit("1")
    with pytest.raises(DimError):
        dim_of(parse("besselk0(T)", syms), dims)
    names = {v: f"q_{k}" for k, v in syms.items()}
    assert '.fn "besselk1"' in to_lean(e, names)
    root = parse("sqrt(x**2)", syms)
    assert dim_of(root, dims) == parse_unit("m") and ".pow (.pow q_x" in to_lean(root, names)
    from nullius.units import besselk_mp                                  # the fast multi-precision evaluation
    for digits in (50, 100):
        with mp.workdps(digits):
            for x in ("0.01", "2.1", "17.6", "69.9", "131", "3000"):
                for order in (0, 1):
                    with mp.workdps(digits + 30):
                        ref = mp.besselk(order, mp.mpf(x))
                    assert abs(besselk_mp(order, x) / ref - 1) < mp.mpf(10) ** (3 - digits)
