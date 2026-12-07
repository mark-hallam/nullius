"""Metamorphic tests: transformations that must not change any verdict.

1. Unit covariance: every law the Lean kernel proves homogeneous must give the same physics in any
   system of units (rescale kg, m, s, A, K independently); every law Lean rejects must not.
2. Equivalent rewrites of a law get identical verdicts and statistics.
3. Shuffling the data rows, or the order of candidates, changes nothing.
"""
import random

import numpy as np
import pytest
from _util import PACK_NAMES, candidates, needs_lean, run_seed

from nullius.engine import Candidate, Model, data_gate, judge_many
from nullius.packs import PACKS
from nullius.units import parse_unit


def _sample_X(pack, rng, k=12):
    D = pack.load()
    idx = rng.choice(len(D["y"]), size=k)
    X = {n: v[idx].astype(float) for n, v in D["X"].items()}
    for n, guess in pack.nuisance.items():
        X[n] = rng.uniform(0.5, 2.0, k) * guess
    return X


def _factor(dims, lam):
    return np.prod([l ** (-float(d)) for l, d in zip(lam, dims)])


@needs_lean
@pytest.mark.parametrize("pack_name", PACK_NAMES)
def test_unit_covariance_matches_lean_verdict(pack_name, tmp_path):
    seed = run_seed("covariance" + pack_name)
    rng = np.random.default_rng(seed)
    pack = PACKS[pack_name]
    verdicts = {v["id"]: v for v in judge_many(pack, candidates(pack_name), pack.load(), tmp_path)}
    target = parse_unit(pack.target.unit)
    for cand in candidates(pack_name):
        lean_ok = verdicts[cand.id]["gates"][0]["passed"]
        m = Model(pack, cand)
        X = _sample_X(pack, rng)
        X.update({s.name: np.full(len(next(iter(X.values()))), s.value) for s in pack.constants})
        p = [cand.params[k]["guess"] * float(np.exp(rng.uniform(-1, 1))) for k in cand.params]  # any value
        trials = []
        for _ in range(6):
            lam = np.exp(rng.uniform(np.log(1e-3), np.log(1e3), 7))
            X2 = {s.name: X[s.name] * _factor(parse_unit(s.unit), lam) for s in pack.inputs + pack.constants}
            p2 = [v * _factor(parse_unit(cand.params[k].get("unit", "1")), lam) for v, k in zip(p, cand.params)]
            y1, y2 = m(X, p), m(X2, p2)
            ok = np.isfinite(y1) & np.isfinite(y2) & (y1 != 0)
            if ok.sum() >= len(ok) // 2:  # only trials with real numbers count as evidence
                trials.append(np.allclose(y2[ok] / _factor(target, lam), y1[ok], rtol=1e-8, atol=0))
        if lean_ok:
            assert trials and all(trials), f"{cand.id}: proven homogeneous but not unit covariant (seed={seed})"
        else:
            assert not any(trials), f"{cand.id}: Lean rejected it yet it is unit covariant (seed={seed})"


EQUIVALENT = [
    ("kepler", "2*pi*sqrt(a**3/(G*(M+m)))", "sqrt(4*pi**2*a**3/(G*M+G*m))"),
    ("kepler", "2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*a*sqrt(a/(G*(m+M)))"),
    ("blackbody", "2*h*nu**3/c**2/(exp(h*nu/(k_B*T))-1)",
     "2*h*nu**3*exp(-h*nu/(k_B*T))/(c**2*(1-exp(-h*nu/(k_B*T))))"),
    ("hydrogen", "-(m*M/(m+M))*Z**2*e**4/(8*eps0**2*h**2*n**2)",
     "-(m*M/(m+M))*Z**2*e**4/(32*pi**2*eps0**2*hbar**2*n**2)"),
    ("wiedemann-franz", "pi**2/3*(k_B/e)**2*sigma*T", "pi**2*k_B**2*sigma*T/(3*e**2)"),
]


@needs_lean
@pytest.mark.parametrize("pack_name,a,b", EQUIVALENT)
def test_equivalent_rewrites_get_identical_verdicts(pack_name, a, b, tmp_path):
    pack = PACKS[pack_name]
    va, vb = judge_many(pack, [Candidate("A", "a", a), Candidate("B", "b", b)], pack.load(), tmp_path)
    assert va["killed_by"] == vb["killed_by"]
    for ga, gb in zip(va["gates"], vb["gates"]):
        assert ga["passed"] == gb["passed"]
        if ga["gate"] == "data":
            assert np.isclose(ga["metrics"]["chi2"], gb["metrics"]["chi2"], rtol=1e-8)
        if ga["gate"] == "simulation":
            assert [c["passed"] for c in ga["checks"]] == [c["passed"] for c in gb["checks"]]


@pytest.mark.parametrize("pack_name", PACK_NAMES)
def test_row_order_does_not_matter(pack_name):
    rng = np.random.default_rng(run_seed("shuffle" + pack_name))
    pack = PACKS[pack_name]
    D = pack.load()
    perm = rng.permutation(len(D["y"]))
    Dp = {"X": {k: v[perm] for k, v in D["X"].items()}, "y": D["y"][perm], "sy": D["sy"][perm],
          "sx": {k: v[perm] for k, v in D["sx"].items()}, "train": D["train"][perm],
          "labels": [D["labels"][i] for i in perm]}
    for cand in candidates(pack_name)[:4]:
        try:
            m = Model(pack, cand)
        except Exception:
            continue
        g1, t1, _ = data_gate(m, pack, cand, D)
        g2, t2, _ = data_gate(m, pack, cand, Dp)
        assert g1.passed == g2.passed
        if "chi2" in g1.metrics and np.isfinite(g1.metrics["chi2"]):
            assert np.isclose(g1.metrics["chi2"], g2.metrics["chi2"], rtol=1e-6)
            assert np.allclose(t1, t2, rtol=1e-6)


@needs_lean
def test_candidate_order_does_not_matter(tmp_path):
    pack = PACKS["hydrogen"]
    cands = candidates("hydrogen")
    shuffled = cands[:]
    random.Random(run_seed("order")).shuffle(shuffled)
    a = {v["id"]: v["killed_by"] for v in judge_many(pack, cands, pack.load(), tmp_path / "a")}
    b = {v["id"]: v["killed_by"] for v in judge_many(pack, shuffled, pack.load(), tmp_path / "b")}
    assert a == b
