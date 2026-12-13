"""Mathematics and statistics in the library: exact arithmetic and the new functions of the language, input domains,
the kinds of entry (identity, inequality, closed form, distribution, statistic) and their honest status, the pure
forms, the builder and the referee, hostile inputs, and that a spec of before reads exactly as it did."""
import copy
import json
import time
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp
import pytest

from nullius import exactlang as X
from nullius import polyproof, pure
from nullius.domains import Domain, DomainError
from nullius.spec import Spec, SpecError

FIXTURES = Path(__file__).parent / "fixtures" / "math"
# what Nullius may say of each worked example: proven only where it has a proof of its own
LEVEL = {
    "sum-of-first-n-cubes": "proven", "sum-of-first-n-squares": "proven", "heron-formula-expanded": "proven",
    "lagrange-identity-r3": "proven", "binomial-theorem": "proven in part",
    "central-binomial-sum-of-squares": "checked", "double-factorial-odd-product": "checked",
    "euclid-gcd-step": "checked", "zeta-even-bernoulli": "checked", "beta-integral": "checked",
    "stirling-upper-bound-robbins": "checked", "stirling-lower-bound-robbins": "checked",
    "am-gm-two-numbers": "checked", "am-gm-three-numbers": "checked", "cauchy-schwarz-r3": "checked",
    "shannon-entropy-binary-bound": "checked", "shannon-entropy-three-outcome-bound": "checked",
    "normal-distribution": "checked", "binomial-distribution": "checked", "poisson-distribution": "checked",
    "chi-squared-distribution": "checked", "student-t-distribution": "checked", "one-sample-t-statistic": "checked",
}


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def failed(result: dict) -> list[str]:
    return [c["check"] for c in result["checks"] if not c["passed"]]


def ex(text: str, **env):
    return X.exact_or_none(X.parse(text, set(env)), env)


def num(text: str, digits: int = 30, **env):
    return X.evaluate(X.parse(text, set(env)), env, digits)


# ------------------------------------------------------------------------------------------- the language
def test_whole_numbers_and_fractions_are_computed_exactly():
    assert ex("nsum(k^3, k, 1, n) - (n*(n + 1)/2)^2", n=200) == 0
    assert ex("nprod(1 - 1/k^2, k, 2, n)", n=10) == F(11, 20)
    assert ex("nsum(binomial(n, k)*p^k*(1 - p)^(n - k), k, 0, n)", n=30, p=F(3, 10)) == 1
    assert ex("factorial(20)") == 2432902008176640000 and ex("binomial(52, 5)") == 2598960
    assert ex("binomial(1/2, 3)") == F(1, 16) and ex("binomial(-3, 2)") == 6 and ex("binomial(5, 7)") == 0
    assert ex("floor(7/2) + ceil(7/2) + floor(-7/2) + mod(-7, 3)") == 3 + 4 - 4 + 2
    assert ex("gcd(12, 18) + lcm(4, 6)") == 18 and ex("gcd(0, 5)") == 5
    assert ex("bernoulli(1)") == F(-1, 2) and ex("bernoulli(12)") == F(-691, 2730) and ex("bernoulli(7)") == 0
    assert ex("harmonic(10)") == F(7381, 2520) and ex("beta(2, 3)") == F(1, 12) and ex("gamma(5)") == 24
    assert ex("sqrt(9/4) + (8/27)^(2/3)") == F(3, 2) + F(4, 9)
    assert ex("0.1 + 0.2") == F(3, 10)                       # a decimal is the fraction of its digits
    assert ex("nsum(k, k, 5, 4)") == 0 and ex("nprod(k, k, 5, 4)") == 1      # empty sum, empty product
    for irrational in ("pi", "sqrt(2)", "exp(1)", "log(2)", "integral(t, t, 0, 1)", "nsum(1/k^2, k, 1, oo)",
                       "zeta(2)"):
        assert ex(irrational) is None                         # not a fraction: computed with digits instead


def test_the_new_functions_agree_with_known_values_and_at_30_and_50_digits():
    known = {"gammap(3, 2)": "0.32332358381693654053", "gammaq(3, 2)": "0.67667641618306345947",
             "betareg(2, 3, 1/2)": "0.6875", "lowergamma(1, 1)": "0.63212055882855767840",
             "uppergamma(1, 1)": "0.36787944117144232160", "betainc(2, 3, 1)": "0.083333333333333333333",
             "digamma(1) + euler_gamma": "0", "harmonic(1/2)": "0.61370563888010938117",
             "factorial(1/2)": "0.88622692545275801365", "binomial(5.5, 2)": "12.375",
             "bernoulli(10)": "0.075757575757575757576", "erf(1)": "0.84270079294971486934",
             "zeta(2) - pi^2/6": "0", "beta(1/2, 1/2) - pi": "0"}
    for text, want in known.items():
        a, b = num(text, 30), num(text, 50)
        with mp.workdps(60):
            assert abs(a - mp.mpf(want)) < mp.mpf(10) ** -19, text
            assert abs(a - b) < mp.mpf(10) ** -28, text       # the same value at 30 and at 50 digits


def test_floor_is_exact_for_exact_inputs_and_refuses_to_guess_otherwise():
    assert num("floor(n/3) + ceil(n/3) + mod(n, 4)", n=7) == 8
    assert num("nsum(floor(k/2), k, 1, n)", n=9) == 20
    assert num("floor(pi*n)", n=3) == 9                       # far from a whole number: no doubt
    assert num("floor(x*10)", x=F(3, 10)) == 3                # a fraction is exact: 3, not 2.999...
    with pytest.raises(X.ExactError, match="too close to a whole number"):
        num("floor(log(8)/log(2))")                           # 3 or 2.999...9: digits cannot tell
    with pytest.raises(X.ExactError):
        num("gcd(x, 1/2)", x=3)
    with pytest.raises(X.ExactError):
        num("gcd(pi, 2)")


def test_a_declared_quantity_named_like_a_new_function_is_still_that_quantity():
    # 33 specs of the library have an input called beta: they read as before
    assert num("beta*2", beta=3) == 6
    assert X.exact(X.parse("beta + 1", {"beta"}), {"beta": F(1, 2)}) == F(3, 2)
    with pytest.raises(X.ExactError):
        X.parse("beta(2, 3)", {"beta"})                       # there the function of that name is not available
    assert num("beta(2, 3)*12") == 1
    with pytest.raises(X.ExactError):
        X.parse("gamma + 1", {"gamma"})                       # the functions of before 0.18 are as they were


@pytest.mark.parametrize("bomb", ["9^9^9^9", "x^x^x^x", "factorial(factorial(factorial(x)))", "2^(2^(2^(2^x)))",
                                  "exp(exp(exp(exp(x*100))))", "bernoulli(10^9)", "gcd(10^5000, 3)",
                                  "nsum(nsum(nsum(i*j*k, i, 1, 10^4), j, 1, 10^4), k, 1, 10^4)",
                                  "nprod(nprod(k + j, j, 1, 10^5), k, 1, 10^5)", "binomial(10^30, 10^29)",
                                  "factorial(10^7)^factorial(10^7)", "nprod(k, k, 1, oo)"])
def test_huge_integers_and_exponent_bombs_are_refused_quickly(bomb):
    start = time.process_time()
    try:
        e = X.parse(bomb, {"x"})
        with X.limits(terms=200_000, seconds=5):
            q = X.exact_or_none(e, {"x": 9})
            assert q is None or X._bits(q) <= X.MAX_EXACT_BITS
            X.evaluate(e, {"x": 9}, 30)                       # a value (even a very large one), or a refusal
    except X.ExactError:
        pass                                                  # refused: at parsing, by size, or by the work limit
    assert time.process_time() - start < 8


def test_the_work_limit_counts_across_nested_evaluations_and_is_off_outside():
    e = X.parse("nsum(k, k, 1, 5000)", set())
    assert X.evaluate(e, {}, 20) == 12502500                  # no limit outside X.limits, as before
    with X.limits(terms=100):
        with pytest.raises(X.TooMuchWork):
            X.evaluate(e, {}, 20)
    with X.limits(terms=8_000):
        with X.limits(terms=10_000):
            X.exact(e, {})
        with pytest.raises(X.TooMuchWork):                    # the inner work counted against the outer limit
            X.exact(e, {})


def test_a_formula_s_own_checks_compute_very_large_values_as_they_always_did():
    # two library specs take lambertw of exp(400000), a number of 560000 bits: outside X.limits nothing caps it
    w = num("lambertw(exp(x))", x=400000)
    with mp.workdps(30):
        assert abs(w + mp.log(w) - 400000) < mp.mpf(10) ** -20
    with X.limits(terms=1000, seconds=5):
        assert abs(num("lambertw(exp(x))", x=400000) - w) < 1e-20         # a harmless function: no cap inside either
        with pytest.raises(X.ExactError, match="astronomically large"):
            num("exp(exp(x))", x=10 ** 6)                                  # but not a tower of exponentials
    with pytest.raises(X.ExactError, match="astronomically large"):
        num("2^(2^(2^x))", x=400000)                                       # an exponent beyond 2^20000: never


# ------------------------------------------------------------------------------------------- domains
def test_domains_hold_whole_numbers_probabilities_and_linear_constraints():
    d = Domain([{"name": "n", "domain": "integer", "range": [0, "oo"]}, {"name": "k", "domain": "natural"},
                {"name": "p", "domain": "probability"}], ["k <= n", "p > 0"])
    assert d.why_not({"n": 5, "k": 3, "p": 0.5}) is None
    assert "not a whole number" in d.why_not({"n": 5.5, "k": 3, "p": 0.5})
    assert "breaks k <= n" in d.why_not({"n": 2, "k": 3, "p": 0.5})
    assert "outside" in d.why_not({"n": 5, "k": 3, "p": 1.5}) and "breaks p > 0" in d.why_not({"n": 5, "k": 3, "p": 0})
    pts = d.points("seed")
    assert len(pts["points"]) >= 20 and all(d.why_not(p) is None for p in pts["points"] + pts["probes"])
    assert all(p["n"].denominator == 1 and p["k"].denominator == 1 and p["k"] <= p["n"] and 0 < p["p"] <= 1
               for p in pts["points"])
    assert pts == d.points("seed") and pts != d.points("another seed")     # the same points every time
    assert all(d.why_not(p) is not None for p in d.outside("seed", pts["points"]))
    only = Domain([{"name": "n", "domain": "integer", "range": [0, "oo"]}]).points("s")
    assert [p["n"] for p in only["points"]][:400] == list(range(400)) and only["integers_up_to"] == {"n": 399}
    assert any(p["n"] >= 10 ** 5 for p in only["probes"]) and not only["finite"]
    small = Domain([{"name": "a", "domain": "integer", "range": [1, 6]}, {"name": "b", "domain": "integer", "range": [1, 6]}])
    assert small.points("s")["finite"] and len(small.points("s")["points"]) == 36     # the whole domain


@pytest.mark.parametrize("bad", [["(n - 7)^2 > 0"], ["n*k <= 10"], ["n != 7"], ["n = 3"], ["mod(n, 7) > 0"],
                                 ["1/n < 1"], ["n > q"], ["3 > 2"], ["abs(n - 7) > 0"], ["pi*n > 1"]])
def test_a_domain_has_no_holes_only_linear_constraints_are_read(bad):
    with pytest.raises(DomainError):
        Domain([{"name": "n", "domain": "integer", "range": [0, 100]},
                {"name": "k", "domain": "integer", "range": [0, 100]}], bad)


def test_bad_domains_are_refused():
    for i in ({"name": "p", "domain": "probability", "range": [0, 2]}, {"name": "n", "domain": "natural", "range": [-3, 5]},
              {"name": "x", "domain": "complex", "range": [0, 1]}, {"name": "x", "range": [3, 1]},
              {"name": "x", "range": ["a", 1]}, {"name": "x"}):
        with pytest.raises(DomainError):
            Domain([i])
    with pytest.raises(DomainError):                           # an empty domain tests nothing
        Domain([{"name": "x", "range": [0, 1]}, {"name": "y", "range": [5, 6]}], ["x >= y"]).points("s")


# ------------------------------------------------------------------------------------------- the worked examples
def test_there_are_worked_examples_of_every_kind():
    kinds = {fixture(n)["kind"] for n in LEVEL}
    assert kinds == {"identity", "inequality", "closed-form", "distribution", "statistic"} and len(LEVEL) >= 12
    assert sorted(LEVEL) == sorted(p.stem for p in FIXTURES.glob("*.json"))


@pytest.mark.parametrize("name", sorted(LEVEL))
def test_a_worked_example_passes_with_an_honest_status(name):
    r = Spec.load(FIXTURES / f"{name}.json").validate()
    assert r["passed"], failed(r)
    st = r["status"]
    assert st["level"] == LEVEL[name] and r["kind"] == fixture(name)["kind"]
    if st["level"] == "checked":                               # a numerical check is never called a proof
        assert st["summary"].startswith("Checked, not proven") and "proof" not in st
    if st["level"] == "proven":
        assert st["summary"].startswith("Proven by Nullius") and st["method"] in ("polynomial identity", "exhaustion")
    units = next(c for c in r["checks"] if c["check"] == "units are consistent")
    assert units["passed"]
    if name != "heron-formula-expanded":                       # no unit was written, and none had to be invented
        assert "pure number" in units["note"] and '"unit"' not in (FIXTURES / f"{name}.json").read_text()


@pytest.mark.parametrize("name", sorted(LEVEL))
def test_the_pure_form_of_a_worked_example_reads_back_in_every_form(name):
    sp_ = Spec.load(FIXTURES / f"{name}.json")
    p = pure.from_spec(sp_, 6)
    assert all(c["passed"] for c in p["checks"]), p["checks"]
    assert {c["check"] for c in p["checks"]} >= {"text form parses back to the same tree",
                                                  "LaTeX form reads back to the same tree",
                                                  "MathML form reads back to the same tree"}
    assert p["kind"] == sp_.kind and p["fingerprint"].startswith("nff1:") and set(p["latex"]) >= set(sp_.parts)
    assert p["test_values"] and all(v["values"] for v in p["test_values"])
    json.dumps(p)                                              # the site's data: plain JSON


def test_every_new_function_reads_back_from_text_latex_mathml_and_python():
    names = {k: {"unit": "1"} for k in ("n", "k", "x", "a", "b")}
    forms = ["factorial(n)", "factorial(n + 1)^2/factorial(2*n)", "binomial(n, k)", "binomial(2*n, n)/(n + 1)",
             "floor(x/2) + ceil(x/3)", "gcd(n, k)*lcm(n, k)", "mod(n, k) + 1", "bernoulli(2*n)", "harmonic(n) - log(n)",
             "digamma(x + 1)", "beta(a, b)", "beta(a, b)*gamma(a + b)", "lowergamma(a, x) + uppergamma(a, x)",
             "gammap(a, x) - gammaq(a, x)", "betainc(a, b, x/10)", "betareg(a, b, x/10)",
             "nprod(1 + x/j, j, 1, n)", "nsum(nprod(i, i, 1, j), j, 0, n)", "x^factorial(3)",
             "-(1 - x/10)*log(1 - x/10) - x*log(x)", "factorial(2)*binomial(n, 2) - n*(n - 1)", "erf(x) + erfc(x)",
             "zeta(a + 1)*gamma(a)"]
    pts = [{"n": 7, "k": 3, "x": 2.5, "a": 1.5, "b": 2.25}, {"n": 12, "k": 8, "x": 0.75, "a": 3, "b": 0.5}]
    for src in forms:
        p = pure.build(src, names, [], points=pts)
        assert all(c["passed"] for c in p["checks"]), (src, p["checks"], p["text"], p["latex"])
    p = pure.build("factorial(n)*binomial(n, k)*floor(x)", names, [])
    assert p["latex"]["target"] == "\\binom{n}{k} n! \\left\\lfloor x \\right\\rfloor"
    assert "<mo>!</mo>" in p["mathml"]["target"] and 'linethickness="0"' in p["mathml"]["target"]
    assert set(p["functions"]) == {"factorial", "binomial", "floor"} and "n!" in p["functions"]["factorial"]
    g = pure.build("gcd(n, k)", names, [], points=pts)
    assert "def _gcd" in g["python"]["target"] and all(c["passed"] for c in g["checks"])


# ------------------------------------------------------------------------------------------- honest status
def test_a_false_identity_is_refuted_with_the_point_where_it_fails():
    d = fixture("sum-of-first-n-cubes")
    d["closed_form"]["expression"] = "(n*(n + 1)/2)^2 + n*(n - 1)*(n - 2)*(n - 3)*(n - 4)*(n - 5)*(n - 6)"
    d["known_values"] = [{"at": {"n": 5}, "value": 225, "source": "OEIS A000537"}]        # true up to n = 6
    r = Spec(d).validate()
    assert not r["passed"] and r["status"]["level"] == "refuted"
    cx = r["status"]["counterexample"]
    assert cx["at"] == {"n": 7} and cx["definition"] == "784" and cx["computed"] == "exactly"
    assert "Refuted: at n = 7" in r["status"]["summary"]


def test_a_numerical_check_of_an_identity_is_never_called_a_proof():
    for name in ("zeta-even-bernoulli", "central-binomial-sum-of-squares", "beta-integral", "euclid-gcd-step"):
        st = Spec.load(FIXTURES / f"{name}.json").validate()["status"]
        assert st["level"] == "checked" and st["method"] == "numerical check"
        assert "not a proof" in st["summary"] and "Proven" not in st["summary"]
        assert st["points"]["total"] >= 20
    st = Spec.load(FIXTURES / "central-binomial-sum-of-squares.json").validate()["status"]
    assert st["integers_up_to"] == {"n": 399} and "every whole-number choice n from 0 to 399" in st["summary"]
    assert st["points"]["exact"] >= 400
    cited = Spec.load(FIXTURES / "stirling-upper-bound-robbins.json").validate()["status"]
    assert cited["level"] == "checked" and cited["published_proof"]["checked_by_nullius"] is False
    assert "Nullius has not checked it" in cited["summary"]    # a cited proof is named as cited, not as checked


def test_a_proof_is_claimed_only_where_a_finite_check_is_one():
    P = lambda l, r, v, kinds=None, lows=None: polyproof.prove_equal(
        X.parse(l, set(v)), X.parse(r, set(v)), list(v), kinds or {}, lows or {})
    assert P("nsum(k^3, k, 1, n)", "(n*(n + 1)/2)^2", "n", {"n": "integer"}, {"n": 0})["degrees"] == {"n": 4}
    assert P("nsum(nsum(j, j, 1, k), k, 1, n)", "n*(n + 1)*(n + 2)/6", "n", {"n": "integer"}, {"n": 0})
    assert P("(a^2 + b^2)*(c^2 + d^2)", "(a*c - b*d)^2 + (a*d + b*c)^2", "abcd")["grid_points"] == 81
    assert P("nsum(binomial(k, 2), k, 0, n)", "binomial(n + 1, 3)", "n", {"n": "integer"}, {"n": 0})
    # true but not polynomial, or polynomial but false, or outside where the sum is a polynomial: no proof claimed
    assert P("2^n", "nsum(binomial(n, k), k, 0, n)", "n", {"n": "integer"}, {"n": 0}) is None
    assert P("x/x", "1", "x") is None and P("sin(x)^2 + cos(x)^2", "1", "x") is None and P("pi*x", "pi*x", "x") is None
    assert P("nsum(k^3, k, 1, n)", "(n*(n + 1)/2)^2 + n*(n-1)*(n-2)*(n-3)*(n-4)", "n", {"n": "integer"}, {"n": 0}) is None
    assert P("nsum(k^3, k, 1, n)", "(n*(n + 1)/2)^2", "n", {"n": "integer"}, {"n": -3}) is None   # false for n = -2
    assert P("nsum(k^3, k, 1, n)", "(n*(n + 1)/2)^2", "n", {"n": "real"}, {}) is None
    assert P("nsum(nsum(j, j, 1, k), k, -5, n)", "n*(n + 1)*(n + 2)/6", "n", {"n": "integer"}, {"n": 0}) is None
    # a finite domain, every point checked in exact arithmetic, is a proof by exhaustion
    fin = {"id": "small-gcd", "kind": "identity", "title": "t", "computes": "c", "fields": ["number theory"],
           "inputs": [{"name": "a", "domain": "integer", "range": [1, 12]}, {"name": "b", "domain": "integer", "range": [1, 12]}],
           "identity": {"lhs": "gcd(a, b)*lcm(a, b)", "rhs": "a*b", "source": "Hardy and Wright, Theory of Numbers (to trace)"}}
    st = Spec(fin).validate()["status"]
    assert st["level"] == "proven" and st["method"] == "exhaustion" and "144 point(s)" in st["summary"]


def test_an_inequality_is_refuted_by_one_violated_point_and_tightness_is_checked():
    d = fixture("am-gm-two-numbers")
    d["inequality"]["relation"] = ">="                        # the wrong way round
    r = Spec(d).validate()
    assert r["status"]["level"] == "refuted" and not r["passed"]
    strict = fixture("am-gm-two-numbers")
    strict["inequality"]["relation"] = "<"                    # false where a = b: equality, not strict
    assert Spec(strict).validate()["status"]["level"] == "refuted"
    loose = fixture("am-gm-two-numbers")
    loose["inequality"]["equality"] = [{"at": {"a": 1, "b": 4}}]                 # not a point of equality
    r = Spec(loose).validate()
    assert not r["passed"] and any(c.startswith("tight") for c in failed(r))
    # a bound that fails only between the sample points of a coarse grid: the search walks to it
    hidden = {"id": "hidden-dip", "kind": "inequality", "title": "t", "computes": "c", "fields": ["calculus"],
              "inputs": [{"name": "x", "range": [0, 10]}],
              "inequality": {"lhs": "0", "relation": "<=", "rhs": "(x - 3.3337)^2 - 0.0004",
                             "source": "a made-up bound, for the test of the search"}}
    r = Spec(hidden).validate()
    assert r["status"]["level"] == "refuted" and abs(float(F(str(r["status"]["counterexample"]["at"]["x"]))) - 3.3337) < 0.02
    ok = Spec.load(FIXTURES / "cauchy-schwarz-r3.json").validate()
    assert ok["status"]["points"]["exact"] == ok["status"]["points"]["total"] and ok["status"]["equal_at"] >= 0
    assert any(c["check"].startswith("tight: equality") and "exactly" in c["note"] for c in ok["checks"])


def test_a_domain_cannot_hide_a_counterexample_quietly():
    # false in general, true on the narrow window the spec declares: sin(x) = x to 50 digits for x below 1e-30
    narrow = {"id": "sin-is-x", "kind": "identity", "title": "t", "computes": "c", "fields": ["calculus"],
              "inputs": [{"name": "x", "range": [0, 1e-30]}],
              "identity": {"lhs": "sin(x)", "rhs": "x", "source": "a made-up claim, for the test of the domain probe"}}
    r = Spec(narrow).validate()
    assert r["status"]["level"] == "checked" and r["status"]["outside_domain"]["fails_at"]
    assert "Outside the stated domain the statement fails" in r["status"]["summary"]     # said, not hidden
    # false at n = 7 only: a window that stops short of it is reported as what it is, with the failure next door
    short = {"id": "short-window", "kind": "identity", "title": "t", "computes": "c", "fields": ["number theory"],
             "inputs": [{"name": "n", "domain": "integer", "range": [0, 6]}],
             "identity": {"lhs": "nsum(k, k, 1, n)", "rhs": "n*(n + 1)/2 + n*(n-1)*(n-2)*(n-3)*(n-4)*(n-5)*(n-6)",
                          "source": "a made-up claim, for the test of the domain probe"}}
    r = Spec(short).validate()
    assert r["status"]["level"] == "proven" and "7 point(s)" in r["status"]["summary"]    # of exactly those 7 points
    assert {"n": 7} in r["status"]["outside_domain"]["fails_at"] and r["status"]["domain"] == "n: whole numbers 0 to 6"
    # and the hole cannot be cut out of a wide domain
    for constraint in ("(n - 7)^2 > 0", "abs(n - 7) >= 1"):
        with pytest.raises(SpecError, match="linear"):
            Spec({**short, "inputs": [{"name": "n", "domain": "integer", "range": [0, "oo"]}], "constraints": [constraint]})
    wide = Spec({**short, "inputs": [{"name": "n", "domain": "integer", "range": [0, "oo"]}]}).validate()
    assert wide["status"]["level"] == "refuted" and wide["status"]["counterexample"]["at"] == {"n": 7}
    # a point where a side has no value is a failure of the entry, not a point silently skipped
    pole = {**short, "id": "pole-inside", "identity": {"lhs": "1/(n - 3) - 1/(n - 3)", "rhs": "0", "source": "made up for the test"},
            "inputs": [{"name": "n", "domain": "integer", "range": [0, "oo"]}]}
    r = Spec(pole).validate()
    assert not r["passed"] and "no value at n = 3" in r["checks"][4]["note"]


def test_a_statement_needs_an_outside_source():
    for source in (None, "", "derived from the definition", "computed with the stated formula", "x"):
        d = fixture("lagrange-identity-r3")
        d["identity"]["source"] = source
        r = Spec(d).validate()
        assert not r["passed"] and failed(r) == ["anchored: the identity has an outside source"]
        assert r["status"]["level"] == "not established" and r["status"]["finding"].startswith("Proven by Nullius")
    d = fixture("sum-of-first-n-squares")
    d["known_values"][0]["source"] = "computed from the closed form above"       # a self-made table value
    assert "anchored: at least one published value from an outside source" in failed(Spec(d).validate())
    d = fixture("sum-of-first-n-squares")
    d["known_values"][0]["value"] = 386                      # a whole number is compared exactly
    assert any(c.startswith("published value") for c in failed(Spec(d).validate()))
    d = fixture("sum-of-first-n-squares")
    d["closed_form"]["expression"] = d["exact"]["expression"]
    assert "the closed form is a different expression from the definition" in failed(Spec(d).validate())


# ------------------------------------------------------------------------------------------- distributions
def test_a_distribution_that_does_not_normalise_is_refused():
    d = fixture("normal-distribution")
    d["pdf"] = "exp(-(x - mu)^2/(2*sigma^2))/(sigma*sqrt(pi))"                    # sqrt(2) lost: total sqrt(2)
    r = Spec(d).validate()
    assert not r["passed"] and "the pdf integrates to 1 over its support" in failed(r)
    assert r["status"]["level"] == "not established"
    b = fixture("binomial-distribution")
    b["pmf"] = "binomial(n, k)*p^k*(1 - p)^(n - k)*(1 + 1/10^30)"                # wrong in the 30th digit: exact
    r = Spec(b).validate()
    assert "the pmf sums to 1 over its support" in failed(r)
    neg = fixture("binomial-distribution")
    neg["pmf"] = "binomial(n, k)*p^k*(1 - p)^(n - k) + (k - n/2)/(n + 1)^2*(1 - mod(n, 2))*0 + (-1)^k*binomial(n, k)/2^n"
    assert "the pmf is never negative on its support" in failed(Spec(neg).validate())    # sums to 1, but negative


def test_a_distribution_s_cdf_moments_and_table_values_are_each_checked():
    p = fixture("poisson-distribution")
    p["cdf"] = "gammaq(k, lam)"                               # off by one
    assert "the cdf is the sum of the pmf from the low end of the support" in failed(Spec(p).validate())
    c = fixture("chi-squared-distribution")
    c["variance"] = "nu"
    r = Spec(c).validate()
    assert failed(r) == ["the variance is its closed form"]
    c = fixture("chi-squared-distribution")
    c["quantiles"][0]["value"] = 3.941                       # a misprinted table value
    assert any(x.startswith("published quantile") for x in failed(Spec(c).validate()))
    b = fixture("binomial-distribution")
    b["quantiles"][0]["value"] = 13                          # F(13) = 0.9423 < 0.95: not the quantile
    assert any(x.startswith("published quantile") for x in failed(Spec(b).validate()))
    b = fixture("binomial-distribution")
    for q in b["quantiles"] + b["known_values"]:
        q["source"] = "computed from the pmf above"
    assert failed(Spec(b).validate()) == ["anchored: at least one table value (a quantile or a published value) from "
                                          "an outside source"]
    good = Spec.load(FIXTURES / "binomial-distribution.json").validate()
    assert good["status"]["points"]["normalised_exactly_at"] == good["status"]["points"]["parameter_points"] >= 8
    assert "not a proof for every value of the parameters" in good["status"]["summary"]
    t = Spec.load(FIXTURES / "student-t-distribution.json").validate()
    assert t["status"]["not_checked"] == ["cdf: none is stated"]       # not performed, and said so; never "passed"
    assert not any("cdf" in c["check"] for c in t["checks"])
    with pytest.raises(SpecError):
        Spec({**fixture("normal-distribution"), "pmf": "1"})   # a real variate has a pdf, not both


def test_a_statistic_is_checked_against_the_library_s_distribution_when_it_is_there(tmp_path):
    r = Spec.load(FIXTURES / "one-sample-t-statistic.json").validate()
    assert r["passed"] and r["status"]["stated_distribution"] == {
        "name": "Student's t", "ref": "student-t-distribution", "found": True, "critical_values_confirmed": 1}
    assert any("theorem of statistics, cited, not checked" in n for n in r["status"]["not_checked"])
    assert "not checked by Nullius" in r["status"]["summary"]
    d = fixture("one-sample-t-statistic")
    d["critical_values"][0]["value"] = 2.228                 # the value for 10 degrees of freedom, not 9
    (tmp_path / "student-t-distribution.json").write_text((FIXTURES / "student-t-distribution.json").read_text())
    r = Spec(d, tmp_path / "one-sample-t-statistic.json").validate()
    assert any(c.startswith("published critical value") for c in failed(r))
    alone = Spec(fixture("one-sample-t-statistic")).validate()            # no library around it
    assert alone["passed"] and alone["status"]["stated_distribution"]["found"] is False
    assert any("critical value(s): not checked" in n for n in alone["status"]["not_checked"])   # said, not passed
    assert not any(c["check"].startswith("published critical value") for c in alone["checks"])
    d = fixture("one-sample-t-statistic")
    d["distribution"]["source"] = ""
    assert "anchored: the stated distribution has an outside source" in failed(Spec(d).validate())


# ------------------------------------------------------------------------------------------- formulas with domains
BIRTHDAY = {"id": "birthday-exact", "title": "Birthday collision", "computes": "collision probability",
            "fields": ["probability"], "target": {"name": "P"},
            "inputs": [{"name": "n", "domain": "integer", "range": [2, 60]},
                       {"name": "N", "domain": "integer", "range": [365, 100000]}],
            "constraints": ["n <= N"],
            "exact": {"form": "explicit", "expression": "1 - nprod(1 - k/N, k, 1, n - 1)"},
            "limits": [{"name": "large N", "as": {"N": "oo"}, "at": {"n": 10}, "form": "n*(n - 1)/(2*N)",
                        "tolerance": 1e-2, "start": 1024}],
            "known_values": [{"at": {"n": 23, "N": 365}, "value": 0.507297, "tolerance": 2e-6,
                              "source": "the classical birthday problem, p(23) = 0.507297 (Feller, vol. 1, ch. II.3)"}]}


def test_a_formula_with_whole_number_inputs_is_sampled_on_whole_numbers_and_needs_no_units():
    sp_ = Spec(BIRTHDAY)
    assert sp_.kind == "formula" and all(isinstance(p["n"], int) and isinstance(p["N"], int) and p["n"] <= p["N"]
                                         for p in sp_.grid(40))
    r = sp_.validate()
    assert r["passed"], failed(r)
    assert "status" not in r                                  # a formula's result has the shape it always had
    lim = next(c for c in r["checks"] if c["check"] == "limit: large N")
    assert "falling steadily" in lim["note"] and "not a proof of the limit" in lim["note"]
    bad = copy.deepcopy(BIRTHDAY)
    bad["known_values"][0]["at"]["n"] = 23.5                  # half a person
    r = Spec(bad).validate()
    assert "every stated point is one the inputs can take" in failed(r)


def test_a_limit_for_a_whole_number_input_must_be_approached_not_met_once():
    base = {"id": "harmonic-limit", "title": "t", "computes": "c", "fields": ["number theory"], "target": {"name": "H"},
            "inputs": [{"name": "n", "domain": "integer", "range": [1, 400]}],
            "exact": {"form": "explicit", "expression": "harmonic(n)"},
            "known_values": [{"at": {"n": 10}, "value": 2.928968253968254, "tolerance": 1e-12, "source": "OEIS A001008/A002805"}]}
    good = {**base, "limits": [{"name": "large n", "as": {"n": "oo"}, "form": "log(n) + euler_gamma + 1/(2*n)",
                                "tolerance": 1e-6}]}
    assert Spec(good).validate()["passed"]
    # within tolerance at the far end, but drifting away as n grows: met once, not approached
    off = {**base, "limits": [{"name": "large n", "as": {"n": "oo"}, "form": "log(n) + euler_gamma + n/10^6",
                               "tolerance": 1e-3}]}
    r = Spec(off).validate()
    assert failed(r) == ["limit: large n"] and "NOT falling steadily" in r["checks"][-4]["note"]
    for wrong in ({"as": {"n": 5}}, {"as": {"n": "oo"}, "start": 2.5}, {"as": {"q": "oo"}}):
        r = Spec({**base, "limits": [{"name": "x", "form": "log(n)", **wrong}]}).validate()
        assert failed(r) == ["limit: x"]


def test_specs_of_before_read_and_pass_exactly_as_before():
    from test_library import BG, LORENZ
    for data in (BG, LORENZ):
        sp_ = Spec(data)
        assert type(sp_) is Spec and sp_.kind == "formula" and sp_.domain is None
        r = sp_.validate()
        assert r["passed"] and set(r) == {"id", "passed", "checks"}
    names = [c["check"].split(":")[0].split(" (")[0] for c in Spec(BG).validate()["checks"]]
    assert names == ["parses with only the declared names", "id, fields and link targets are well-formed names",
                     "units are consistent", "same value at 30 and 50 digits", "limit", "published value",
                     "anchored", "every limit is a different law from the definition"]
    with pytest.raises(SpecError, match="unknown kind"):
        Spec({**BG, "kind": "theorem"})
    assert type(Spec({**BG, "kind": "formula"})) is Spec


# ------------------------------------------------------------------------------------------- builder and referee
def test_the_builder_writes_the_new_kinds_and_its_prompts_demand_sources(tmp_path):
    from nullius import library_build as B
    for f in ("number theory", "combinatorics", "geometry", "linear algebra", "calculus", "special functions",
              "probability", "statistics", "information theory"):
        assert f in B.FIELDS and f in B.MATH_FIELDS
    assert "outside source" in B.REVIEW and "every table value" in B.REVIEW
    cat = B.catalogue_prompt("combinatorics", 3, [])
    assert all(k in cat for k in ('"identity"', '"inequality"', '"closed-form"', '"distribution"', '"statistic"'))
    assert "kind" not in B.catalogue_prompt("fluids", 3, [])                # the other fields are asked as before
    for kind, example in B.KIND_EXAMPLES.items():
        prompt = B.author_prompt({"id": "an-entry", "title": "T", "why": "w", "kind": kind}, [])
        assert f'"kind": "{kind}"' in prompt and "never computed from your own expressions" in prompt
        assert "do not narrow" in prompt and "Never say a statement is proven" in prompt and "nprod(f, n, a, b)" in prompt
        if kind != "statistic":                               # (the statistic's example needs its distribution beside it)
            assert Spec(example).validate()["passed"], kind
    spec = fixture("sum-of-first-n-squares")
    review = B.review_prompt(spec, status={"summary": "Proven by Nullius (polynomial identity)."})
    assert "EVERY table value" in review and "names an outside source" in review.replace("name an", "names an")
    assert '"fails": true' in review and "definition, closed_form" in review and "Proven by Nullius" in review

    def ai(system, prompt, attempt):
        if system.startswith("You list"):
            return json.dumps([{"id": "sum-of-first-n-squares", "title": "Sum of squares", "why": "w", "kind": "closed-form"},
                               {"id": "am-gm-two-numbers", "title": "AM-GM", "why": "w", "kind": "inequality"}])
        if system.startswith("You write"):
            return json.dumps(fixture("sum-of-first-n-squares" if "sum-of-first-n-squares" in prompt.split("\n")[0]
                                      else "am-gm-two-numbers"))
        return json.dumps({"verdict": "correct", "issues": []})
    out = B.Builder(tmp_path, [("a", ai), ("r", ai)], workers=1, log=lambda *_: None).build("number theory", 2)
    assert out["accepted"] == 2
    saved = json.loads(next((tmp_path / "specs").glob("**/sum-of-first-n-squares.json")).read_text())
    st = saved["_checked"]["checks"]["status"]                # the wording travels with the spec, for the site
    assert st["level"] == "proven" and st["summary"].startswith("Proven by Nullius (polynomial identity)")


def test_the_referee_judges_the_new_kinds_by_the_same_checks_as_the_builder(tmp_path):
    from nullius.ledger import check_library
    d = tmp_path / "library" / "specs"
    for field, names in {"number-theory": ["sum-of-first-n-cubes"], "statistics": ["student-t-distribution",
                         "one-sample-t-statistic"], "calculus": ["am-gm-two-numbers"]}.items():
        (d / field).mkdir(parents=True)
        for n in names:
            data = fixture(n)
            data["fields"] = [field.replace("-", " ")] + [f for f in data["fields"] if f != field.replace("-", " ")]
            (d / field / f"{n}.json").write_text(json.dumps(data))
    assert check_library(tmp_path, None)["problems"] == []
    bad = fixture("am-gm-two-numbers")
    bad.update(id="am-gm-backwards", fields=["calculus"])
    bad["inequality"]["relation"] = ">"
    (d / "calculus" / "am-gm-backwards.json").write_text(json.dumps(bad))
    wrong = fixture("normal-distribution")
    wrong.update(id="not-a-density", fields=["statistics"], pdf="exp(-(x - mu)^2/(2*sigma^2))")
    (d / "statistics" / "not-a-density.json").write_text(json.dumps(wrong))
    problems = check_library(tmp_path, None)["problems"]
    assert len(problems) == 2 and "lhs > rhs at every point checked" in problems[0]
    assert "the pdf integrates to 1 over its support" in problems[1]
    out = pure.for_library(d, None, tmp_path / "pure", log=lambda *_: None)
    assert out["failed"] == [] and out["written"] == 6
    entry = json.loads((tmp_path / "pure" / "sum-of-first-n-cubes.json").read_text())
    assert entry["kind"] == "closed-form" and entry["status"]["level"] == "proven" and entry["all_checks_passed"]
    assert json.loads((tmp_path / "pure" / "am-gm-backwards.json").read_text())["status"]["level"] == "refuted"


def test_a_reviewer_s_test_on_a_new_kind_is_decided_by_computation():
    from nullius.library_build import adjudicate
    issue = lambda test: {"verdict": "wrong", "issues": [{"issue": "x", "severity": "major", "test": test}]}
    cubes, amgm, chi = fixture("sum-of-first-n-cubes"), fixture("am-gm-two-numbers"), fixture("chi-squared-distribution")
    run = lambda spec, test: adjudicate(spec, issue(test), in_process=True)["objections"][0]["outcome"]
    assert run(cubes, {"at": {"n": 12}, "fails": True}) == "refuted"          # it holds there
    assert run(cubes, {"at": {"n": 4}, "value": 100}) == "refuted" and run(cubes, {"at": {"n": 4}, "value": 99}) == "stands"
    assert run(cubes, {"at": {"n": 4}, "of": "closed_form", "form": "n^3 + 36"}) == "refuted"
    assert run(cubes, {"at": {"n": 2.5}, "fails": True}) == "untested"        # not a point of the domain
    backwards = copy.deepcopy(amgm)
    backwards["inequality"]["relation"] = ">="
    assert run(backwards, {"at": {"a": 1, "b": 4}, "fails": True}) == "stands"
    assert run(amgm, {"at": {"a": 1, "b": 4}, "fails": True}) == "refuted"
    assert run(chi, {"at": {"nu": 10}, "p": 0.95, "value": 18.307}) == "refuted"          # the table's quantile
    assert run(chi, {"at": {"nu": 10}, "p": 0.95, "value": 19.675}) == "stands"           # that is nu = 11
    assert run(chi, {"at": {"nu": 2, "x": 2}, "of": "cdf", "value": 0.6321205588}) == "refuted"
    assert run(chi, {"at": {"nu": 2}, "of": "mean", "value": 3}) == "stands"
    bare = adjudicate(cubes, {"issues": [{"issue": "no source", "severity": "major"}]}, in_process=True)
    assert bare["objections"][0]["outcome"] == "untested" and not bare["blocking"]


def test_a_contributed_review_of_a_new_kind_is_recomputed_by_the_referee():
    from nullius import contribute as C
    raw = (FIXTURES / "chi-squared-distribution.json").read_bytes()
    reply = {"verdict": "correct", "summary": "the standard chi-squared distribution", "issues": [
                {"issue": "check a point", "severity": "minor", "test": {"at": {"nu": 4, "x": 3}, "of": "cdf", "value": 0.4421745996}}],
             "checks": [{"at": {"nu": 10}, "p": 0.95, "value": 18.307, "source": "NIST e-Handbook 1.3.6.7.4"},
                        {"at": {"nu": 3}, "p": 0.95, "value": 9.488, "source": "NIST e-Handbook 1.3.6.7.4 (the row for nu = 4)"}]}
    rec = C.make_review(raw, reply, "octocat", "some-model", "test", isolated=False)
    assert [c["outcome"] for c in rec["checks"]] == ["confirmed", "contradicted"] and rec["issues"][0]["outcome"] == "refuted"
    assert C.check_review(rec, raw, author="octocat", isolated=False)[0] == []
    forged = copy.deepcopy(rec)
    forged["checks"][1]["outcome"] = "confirmed"              # an outcome of the reviewer's own making
    assert "do not reproduce" in C.check_review(forged, raw, author="octocat", isolated=False)[0][0]
    raw = (FIXTURES / "am-gm-two-numbers.json").read_bytes()
    rec = C.make_review(raw, {"verdict": "wrong", "issues": [{"issue": "fails", "severity": "major",
                                                              "test": {"at": {"a": 2, "b": 8}, "fails": True}}]},
                        "octocat", "m", "test", isolated=False)
    assert rec["issues"][0]["test"] == {"at": {"a": 2, "b": 8}, "fails": True} and rec["issues"][0]["outcome"] == "refuted"
    assert C.check_review(rec, raw, author="octocat", isolated=False)[0] == []
    for bad in ({"at": {"a": 1, "b": 1}, "fails": True, "value": 1}, {"at": {"a": 1, "b": 1}, "fails": "yes"},
                {"at": {"a": 1, "b": 1}, "value": 1, "p": 2}, {"at": {"a": 1, "b": 1}, "value": 1, "of": "__import__"}):
        assert C._test_problems(bad, "t"), bad


@pytest.mark.parametrize("hostile", [
    {"identity": {"lhs": "n^n^n^n", "rhs": "n^n^n^n + 0", "source": "a hostile entry, for the test"}},
    {"identity": {"lhs": "factorial(factorial(n + 5))", "rhs": "factorial(factorial(n + 5))*1", "source": "a hostile entry, for the test"}},
    {"identity": {"lhs": "nsum(nsum(nsum(i + j + k, i, 1, 10^4), j, 1, 10^4), k, 1, n*10^4)", "rhs": "0", "source": "a hostile entry, for the test"}},
    {"identity": {"lhs": "9^(9^(9^n))", "rhs": "9^(9^(9^n)) + 1 - 1", "source": "a hostile entry, for the test"}},
    {"identity": {"lhs": "nprod(nprod(1 + i*j, i, 1, 10^5), j, 1, n + 10^4)", "rhs": "1", "source": "a hostile entry, for the test"}},
])
def test_a_hostile_entry_is_judged_quickly_and_never_passes(hostile):
    data = {"id": "hostile-entry", "kind": "identity", "title": "t", "computes": "c", "fields": ["number theory"],
            "inputs": [{"name": "n", "domain": "integer", "range": [3, "oo"]}], **hostile}
    start = time.process_time()
    try:
        r = Spec(data).validate()
        # none of these can be evaluated over its domain; the one that can (a factorial of a factorial, which is a
        # large number, not a bomb) is a true statement and may pass as "checked"
        assert not r["passed"] or "factorial(factorial" in hostile["identity"]["lhs"]
        assert r["status"]["level"] in ("not established", "refuted", "checked")
    except (SpecError, X.ExactError):
        pass                                                  # refused when read
    assert time.process_time() - start < 60
