"""Core behaviour: parsing safety, units, the Lean gate, and every pack's expected verdicts."""
import csv
import math

import numpy as np
import pytest
import sympy as sp
from _util import ROOT, candidates, needs_lean

from nullius.engine import Candidate, Model, judge, judge_all
from nullius.packs import PACKS
from nullius.units import DimError, dim_of, parse, parse_unit

SYMS = {"a": sp.Symbol("a", positive=True), "b": sp.Symbol("b", positive=True)}


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "a.__class__", "open('x')", "a; b", "[a]",
                                 "lambda: 1", "9**9**9", "2**(9**9)", "a**(10**10)", "(2**64)**(2**64)",
                                 "a" * 700, "1" * 50, "", "   ", "a\x00b", "a = b", "a**", "exp(", "E", "I*a",
                                 "1e99999999999", "a*1e999999", "2.5E-99999999"])  # found by the fuzzer
def test_parser_rejects_unsafe_or_malformed_input(bad):
    with pytest.raises(DimError):
        parse(bad, SYMS)


def test_units_and_dimension_algebra():
    assert parse_unit("kg*m**2/s**2") == parse_unit("kg*m**2*s**-2")
    with pytest.raises(DimError):
        parse_unit("2*kg")
    x, t = sp.Symbol("x", positive=True), sp.Symbol("t", positive=True)
    dims = {x: parse_unit("m"), t: parse_unit("s")}
    assert dim_of(parse("x/t**2", {"x": x, "t": t}), dims) == parse_unit("m/s**2")
    for bad in ("x + t", "exp(x)", "x**t"):
        with pytest.raises(DimError):
            dim_of(parse(bad, {"x": x, "t": t}), dims)


EXPECTED = {
    "kepler": {"K1": None, "K2": "simulation", "K3": "simulation", "K4": "data", "K5": "formal",
               "K6": "data", "K7": "simulation", "K8": None, "K9": "formal"},
    "blackbody": {"B1": None, "B2": "data", "B3": "data", "B4": "data", "B5": "formal", "B6": "formal", "B7": None},
    "hydrogen": {"H1": None, "H2": "data", "H3": "data", "H4": "data", "H5": "formal", "H6": "data", "H7": "data",
                 "H8": "simulation", "H9": None, "H10": "simulation"},
    "wiedemann-franz": {"W1": "data", "W2": "data", "W3": "data", "W4": "formal", "W5": "formal", "W6": None},
}


@needs_lean
@pytest.mark.parametrize("pack_name", list(EXPECTED))
def test_expected_verdicts(pack_name, tmp_path):
    verdicts = {v["id"]: v for v in judge_all(PACKS[pack_name], candidates(pack_name), tmp_path)}
    assert {k: v["killed_by"] for k, v in verdicts.items()} == EXPECTED[pack_name]
    assert all(v["gates"][0]["metrics"].get("lean_and_python_agree", True) for v in verdicts.values())
    fit = {k: v["fitted"] for k, v in verdicts.items()}
    if pack_name == "kepler":
        assert abs(fit["K8"]["C"][0] / (2 * math.pi) - 1) < 0.01
    if pack_name == "blackbody":
        assert abs(fit["B1"]["T"][0] - 2.725) < 1e-3 and abs(fit["B7"]["A"][0] - 1) < 1e-3
    if pack_name == "hydrogen":
        rydberg = 2.1798723611e-18  # CODATA R_inf h c, J
        assert abs(fit["H8"]["R"][0] / rydberg - 1) < 1e-4 and abs(fit["H9"]["d"][0]) < 1e-4
    if pack_name == "wiedemann-franz":
        L0 = math.pi ** 2 / 3 * (1.380649e-23 / 1.602176634e-19) ** 2
        assert 1.0 < fit["W6"]["L"][0] / L0 < 1.25  # measured metals sit above the free-electron value


@needs_lean
def test_lean_proves_and_refutes(tmp_path):
    D = PACKS["kepler"].load()
    good = judge(PACKS["kepler"], Candidate("g", "good", "2*pi*sqrt(a**3/(G*(M+m)))"), D, tmp_path)
    bad = judge(PACKS["kepler"], Candidate("b", "bad", "2*pi*sqrt(a**2/(G*M))"), D, tmp_path)
    assert good["gates"][0]["passed"]
    assert not bad["gates"][0]["passed"] and "NOT dimensionally homogeneous" in bad["reason"]


@needs_lean
@pytest.mark.parametrize("spec", [{"expression": "A*nu", "params": {"A": "not-a-dict"}},
                                  {"expression": "__import__('os').system('echo PWNED')"},
                                  {"expression": "2*h*nu**3/c**2*log(-1+0*nu)"},
                                  {"expression": ""}, {"expression": "nu", "params": [1, 2]},
                                  {"expression": "x" * 10_000}, {"expression": "9**9**9*nu"}])
def test_malformed_proposals_are_killed_not_crashed(spec, tmp_path):
    v = judge(PACKS["blackbody"], Candidate.from_dict(spec, "X"), PACKS["blackbody"].load(), tmp_path)
    assert not v["survived"] and v["killed_by"] in ("formal", "data")


def test_firas_archive_is_a_blackbody_plus_published_residuals():
    H, KB, C = 6.62607015e-34, 1.380649e-23, 299792458.0
    rows = list(csv.DictReader(open(ROOT / "nullius/packs/data/firas_monopole.csv")))
    nu = np.array([float(r["freq_cm1"]) for r in rows]) * 100 * C
    I = np.array([float(r["intensity_MJy_sr"]) for r in rows]) * 1e-20
    res = np.array([float(r["residual_kJy_sr"]) for r in rows]) * 1e-23
    B = 2 * H * nu ** 3 / C ** 2 / np.expm1(H * nu / (KB * 2.725015))
    assert np.abs(I - res - B).max() < 1e-23  # < 1 kJy/sr: rounding of the archived columns


def test_datasets_have_expected_shape():
    for name, n in [("kepler", 21), ("blackbody", 43), ("hydrogen", 214), ("wiedemann-franz", 56)]:
        D = PACKS[name].load()
        assert len(D["y"]) == n and D["train"].any() and (~D["train"]).any()
        assert all(np.all(np.isfinite(v)) for v in D["X"].values()) and np.all(np.isfinite(D["y"]))


def test_model_evaluates_reference_laws_finitely():
    for p in PACKS.values():
        m = Model(p, Candidate("r", "r", p.reference))
        X = {k: v for k, v in p.load()["X"].items()}
        for nm, guess in p.nuisance.items():
            X[nm] = np.full(len(next(iter(X.values()))), guess)
        assert np.all(np.isfinite(m(X, [])))
