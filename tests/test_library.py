"""The formula library: the safe exact-definition language, specs and their checks, the parallel builder,
connections, and the ledger's checks of library changes."""
import json

import mpmath as mp
import pytest

from nullius import connect, exactlang as X
from nullius.spec import Spec

BG = {"id": "bloch-g", "title": "Bloch-Gruneisen", "computes": "resistivity", "fields": ["materials"],
      "target": {"name": "rho", "unit": "kg*m**3/(s**3*A**2)", "meaning": "resistivity"},
      "inputs": [{"name": "T", "unit": "K", "range": [2, 500], "scale": "log"},
                 {"name": "Theta", "unit": "K", "range": [100, 400]},
                 {"name": "A", "unit": "kg*m**3/(s**3*A**2)", "range": [1e-8, 4e-8]}],
      "exact": {"form": "explicit", "expression": "A*(T/Theta)^5*integral(t^5*exp(t)/(exp(t)-1)^2, t, 0, Theta/T)"},
      "limits": [{"name": "high temperature", "at": {"T": 100000, "Theta": 100, "A": 1e-8}, "form": "A*T/(4*Theta)",
                  "tolerance": 1e-5}],
      "known_values": [{"at": {"T": 1, "Theta": 1e6, "A": 1}, "value": 124.4313306e-30, "tolerance": 1e-6,
                        "source": "Bloch 1930: J_5(oo) = 5! zeta(5)"}]}
LORENZ = {"id": "lorenz-s", "title": "Lorenz number", "computes": "the Lorenz number", "fields": ["thermoelectrics"],
          "target": {"name": "L", "unit": "kg**2*m**4/(s**6*A**2*K**2)"},
          "inputs": [{"name": "S", "unit": "kg*m**2/(s**3*A*K)"}], "constants": ["k_B", "e"],
          "exact": {"form": "parametric", "parameter": "eta", "range": [-25, 60],
                    "inputs": {"S": "k_B/e*(2*fermi(1, eta)/fermi(0, eta) - eta)"},
                    "target": "(k_B/e)^2*(3*fermi(0, eta)*fermi(2, eta) - 4*fermi(1, eta)^2)/fermi(0, eta)^2"},
          "limits": [{"name": "semiconductor", "at": {"eta": -30}, "form": "2*(k_B/e)^2", "tolerance": 1e-6}],
          "known_values": [{"at": {"eta": 400}, "value": 2.44e-8, "tolerance": 2e-3, "source": "Sommerfeld 1928"}]}


def test_the_language_computes_exact_definitions_to_any_precision():
    with mp.workdps(40):
        assert abs(X.evaluate(X.parse("integral(t^5*exp(t)/(exp(t)-1)^2, t, 0, oo)", set()), {}, 40)
                   - 120 * mp.zeta(5)) < 1e-30
        assert abs(X.evaluate(X.parse("nsum(1/n^2, n, 1, inf)", set()), {}, 40) - mp.pi ** 2 / 6) < 1e-30
    gap = X.parse("t*sqrt(root(log(1/t) - 2*nsum(1/(2*k+1) - 1/sqrt((2*k+1)^2 + y), k, 0, oo), y, 1))"
                  "/exp(-euler_gamma)", {"t"})
    from nullius.packs.bcs_gap import point
    z = mp.findroot(lambda z: point(z, 30)[0] - 0.5, 3.4)
    assert abs(X.evaluate(gap, {"t": 0.5}) - point(z, 30)[1]) < 1e-12        # the BCS gap, two independent ways


@pytest.mark.parametrize("bad", ["__import__('os')", "open(x)", "exec(x)", "x.real", "integral(x, 2, 0, 1)", "q + 1",
                                 "x[0]", "lambda: 1", "x = 1"])
def test_the_language_runs_no_code(bad):
    with pytest.raises(X.ExactError):
        X.parse(bad, {"x"})


def test_a_correct_spec_passes_its_six_checks_and_wrong_ones_fail():
    assert Spec(BG).validate()["passed"] and Spec(LORENZ).validate()["passed"]
    wrong = json.loads(json.dumps(LORENZ))
    wrong["exact"]["target"] = wrong["exact"]["target"].replace("3*fermi", "2*fermi")       # a wrong coefficient
    failed = {c["check"].split(":")[0] for c in Spec(wrong).validate()["checks"] if not c["passed"]}
    assert "limit" in failed and any(f.startswith("published value") for f in failed)
    units = json.loads(json.dumps(BG))
    units["exact"]["expression"] = "T*" + units["exact"]["expression"]
    assert "units are consistent" in [c["check"] for c in Spec(units).validate()["checks"] if not c["passed"]]
    circular = json.loads(json.dumps(BG))
    circular["known_values"][0]["source"] = "computed from the stated definition"
    assert not Spec(circular).validate()["passed"]                       # a value of its own anchors nothing
    empty = json.loads(json.dumps(BG))
    empty["limits"][0]["form"] = empty["exact"]["expression"]
    assert not Spec(empty).validate()["passed"]                          # a limit that restates the definition
    assert not Spec(BG).closed and Spec({**BG, "exact": {"expression": "A*T/Theta"}}).closed


def test_connections_are_verified_to_50_digits():
    by_parts = {"variables": {"y": [0.1, 30]},
                "lhs": "integral(t^5*exp(t)/(exp(t)-1)^2, t, 0, y) - y*integral(t^4*exp(t)/(exp(t)-1)^2, t, 0, y)",
                "rhs": "5*integral(t^4/(exp(t)-1), t, 0, y) - 4*y*integral(t^3/(exp(t)-1), t, 0, y)"}
    assert connect.verify(by_parts, "s")["verdict"] == "holds"
    near = {"variables": {"x": [0.1, 1]}, "lhs": "sin(x)", "rhs": "x - x^3/6 + x^5/120"}
    assert connect.verify(near, "s")["verdict"] == "fails"              # close is not an identity
    assert connect.verify({"variables": {}, "lhs": "R/F", "rhs": "k_B/e"}, "s")["verdict"] == "holds"
    assert connect.verify({"variables": {"x": [0, 1]}, "lhs": "x", "rhs": "x"}, "s")["verdict"] == "trivial"


def test_the_builder_accepts_only_checked_and_reviewed_specs(tmp_path):
    from nullius.library_build import Builder
    cat = json.dumps([{"id": "bloch-g", "title": "Bloch-Gruneisen", "why": "x"}, {"id": "lorenz-s", "title": "L", "why": "x"}])
    calls = {"review": 0}

    def ai(system, prompt, r):                    # plays author and reviewer, as the real ones take turns
        return reviewer(system, prompt, r) if system.startswith("You review") else author(system, prompt, r)

    def author(system, prompt, r):
        if "well-known formulas" in prompt:
            return cat
        if "issues in your spec" in prompt:
            return json.dumps({**LORENZ, "_rebuttal": "the coefficient 3 is right: (lam+1)(lam+3) = 3"})
        return json.dumps(BG if "'bloch-g'" in prompt else LORENZ)

    def reviewer(system, prompt, r):
        calls["review"] += 1
        if '"lorenz-s"' in prompt and "author's answer" not in prompt:
            return json.dumps({"verdict": "wrong", "issues": [{"issue": "coefficient", "severity": "major"}]})
        return json.dumps({"verdict": "correct", "issues": []})

    b = Builder(tmp_path, [("a", ai), ("r", ai)], workers=2, log=lambda *_: None)
    out = b.build("materials", 2)
    assert out == {"field": "materials", "accepted": 2, "rejected": 0} and calls["review"] == 3   # one revision
    assert sorted(p.stem for p in (tmp_path / "specs").glob("**/*.json")) == ["bloch-g", "lorenz-s"]


def test_the_ledger_checks_library_specs_and_connections(tmp_path):
    from nullius.ledger import check_library
    d = tmp_path / "library" / "specs" / "materials"
    d.mkdir(parents=True)
    (d / "bloch-g.json").write_text(json.dumps(BG))
    rec = {"a": "bloch-g", "b": "bloch-g", "verdict": "holds", "variables": {}, "lhs": "120*zeta(5)",
           "rhs": "integral(t^5*exp(t)/(exp(t)-1)^2, t, 0, oo)"}
    (tmp_path / "library" / "connections.jsonl").write_text(json.dumps(rec) + "\n")
    assert check_library(tmp_path, None)["problems"] == []
    (tmp_path / "library" / "connections.jsonl").write_text(json.dumps({**rec, "lhs": "124.43"}) + "\n")
    assert "claims to hold but does not" in check_library(tmp_path, None)["problems"][0]


def test_the_pure_form_is_one_exact_master_and_every_form_agrees_with_it():
    from nullius import pure
    p = pure.from_spec(Spec(LORENZ))
    assert p["format"] == "nullius-formula/1" and p["fingerprint"].startswith("nff1:")
    assert all(c["passed"] for c in p["checks"]), p["checks"]              # round trip; canonical; Python
    assert len(p["test_values"]) == 20 and "S" in p["test_values"][0]["inputs"]
    assert "\\mathcal{F}" in p["latex"]["target"] and p["mathml"]["target"].startswith("<math")
    names = {"A": {"unit": "1"}, "T": {"unit": "1"}, "Theta": {"unit": "1"}}
    a = pure.build("A*(T/Theta)^5*integral(t^5*exp(t)/(exp(t)-1)^2, t, 0, Theta/T)", names, [])
    b = pure.build("integral(exp(u)*u^5/(exp(u)-1)^2, u, 0, Theta/T)*(T/Theta)^5*A", names, [])
    assert a["fingerprint"] == b["fingerprint"]          # the same formula, written two ways: one fingerprint
    c = pure.build("0.6*x + 1.5", {"x": {"unit": "1"}}, [], points=[{"x": 0.3}])
    assert c["text"]["target"] == "1.5 + 0.6*x" and all(ch["passed"] for ch in c["checks"])   # decimals as written
    d = pure.build("sqrt(3)^(-1)*x + 2^(3/2)*y", {"x": {"unit": "1"}, "y": {"unit": "1"}}, [],
                   points=[{"x": 0.3, "y": 2.0}])
    assert all(ch["passed"] for ch in d["checks"])       # number powers read back as the same tree


def test_infinite_sums_need_two_independent_methods_to_agree():
    # Richardson-Shanks alone is 26% wrong on this sum at y = 1e6; the answer is y/4 - 1/6 to many digits
    e = X.parse("nsum((y/(sqrt((2*k+1)^2 + y) + 2*k + 1))^2/sqrt((2*k+1)^2 + y), k, 0, oo)", {"y"})
    with mp.workdps(40):
        v = X.evaluate(e, {"y": mp.mpf(10) ** 6}, 30)
        assert abs(v / (mp.mpf(10) ** 6 / 4 - mp.mpf(1) / 6) - 1) < 1e-11


def test_a_reviewer_objection_counts_only_if_its_test_is_confirmed_by_computation():
    from nullius.library_build import adjudicate
    wrong_claim = {"verdict": "wrong", "issues": [{"issue": "high-T limit off by 4", "severity": "major",
                   "test": {"at": {"T": 100000, "Theta": 100, "A": 1e-8}, "form": "A*T/(4*Theta)"}}]}
    assert adjudicate(BG, wrong_claim)["objections"][0]["outcome"] == "refuted"   # the spec already gives that law
    real = {"verdict": "wrong", "issues": [{"issue": "x", "severity": "major",
            "test": {"at": {"T": 100000, "Theta": 100, "A": 1e-8}, "form": "A*T/Theta"}}]}
    assert adjudicate(BG, real)["blocking"]                                         # confirmed: it blocks
    bare = {"verdict": "wrong", "issues": [{"issue": "I think it is wrong", "severity": "major"}]}
    out = adjudicate(BG, bare)
    assert out["objections"][0]["outcome"] == "untested" and not out["blocking"]   # an assertion cannot block


def test_a_proven_bound_holds_and_a_false_one_is_never_proven():
    pytest.importorskip("flint")
    from nullius import certify, pure
    x = {"x": {"unit": "1"}}
    exact = pure.build("exp(x)", x, [])
    taylor = pure.build("1 + x + x^2/2 + x^3/6", x, [])
    # true largest error over [0, 0.1]: about 3.8e-6 (the x^4/24 term)
    ok = certify.prove(exact, taylor, 4e-6, ("x", 0, 0.1), {}, seconds=60)
    assert ok["proven"] and ok["largest_enclosed_error"] <= 4e-6
    no = certify.prove(exact, taylor, 3e-6, ("x", 0, 0.1), {}, seconds=20, max_pieces=5000)
    assert not no["proven"]                                    # below the true error: cannot be proven
    summed = pure.build("nsum(x^k/gamma(k + 1), k, 0, oo)", x, [])
    with pytest.raises(certify.NotProvable):
        certify.prove(summed, taylor, 1e-3, ("x", 0, 0.1), {}, seconds=10)


def test_a_review_that_did_not_happen_never_passes_a_spec(tmp_path):
    from nullius.library_build import Builder
    cat = json.dumps([{"id": "bloch-g", "title": "B", "why": "x"}])

    def ai(system, prompt, r):
        if system.startswith("You review"):
            raise RuntimeError("usage limit reached")
        return cat if "well-known formulas" in prompt else json.dumps(BG)

    out = Builder(tmp_path, [("a", ai), ("r", ai)], workers=1, log=lambda *_: None).build("materials", 1)
    assert out["accepted"] == 0 and not list((tmp_path / "specs").glob("**/*.json"))
