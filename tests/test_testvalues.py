"""Test values: exact inputs, proven enclosures and honest digits (nullius.testvalues, nullius.balls,
nullius.purecheck), with the hostile cases that must be caught."""
import copy
import json
import random
from fractions import Fraction as F

import mpmath as mp
import pytest

from nullius import exactlang as X
from nullius import pure, purecheck, testvalues
from nullius.spec import Spec

HAVE_FLINT = testvalues.available()
needs_flint = pytest.mark.skipif(not HAVE_FLINT, reason="python-flint is not installed")


def tree(text, names=()):
    return pure._tree_of(text, set(names))[0]


def known(text, at, **kw):
    """The value of an expression at exact inputs given as text, as a test value states it."""
    t, _, expr = pure._tree_of(text, set(at))
    return testvalues.known(t, expr, {k: testvalues.number(v) for k, v in at.items()}, [], **kw)


# ------------------------------------------------------------------------------------------ decimals and points
def test_an_input_is_the_decimal_written_and_never_a_float():
    assert testvalues.number("0.1") == F(1, 10) and testvalues.number("2.5e-7") == F(25, 10 ** 8)
    for bad in ("0x10", "1/0", "nan", "1_000", "", "1e99999999", None, 0.1, "--1"):
        with pytest.raises(testvalues.ValueProblem):
            testvalues.number(bad)
    for s in ("0.1", "77.4", "-1.5e-30", "299792458", "0", "6.02e23", "12"):
        assert testvalues.number(testvalues.text(testvalues.number(s))) == testvalues.number(s)
    with pytest.raises(testvalues.ValueProblem):
        testvalues.text(F(1, 3))
    # 0.1 as a float is another number, and at 30 digits that shows
    v = known("x^2", {"x": "0.1"})
    assert v["value"] == "0.01" and (v["certainty"] == "computed" or v["lower"] == v["upper"] == "0.01")
    assert F(0.1) ** 2 != F(1, 100) and testvalues.rounded(F(0.1) ** 2, 30) != "0.01"


def test_rounding_goes_to_the_nearest_decimal_and_a_half_to_the_even_digit():
    assert testvalues.rounded(F(2, 3), 5) == "0.66667" and testvalues.rounded(F(-2, 3), 1) == "-0.7"
    assert testvalues.rounded(F(25, 10), 1) == "2" and testvalues.rounded(F(35, 10), 1) == "4"
    assert testvalues.rounded(F(99999, 100000), 3) == "1" and testvalues.rounded(F(0), 30) == "0"
    assert testvalues.rounded(F(1, 3) * 10 ** 40, 4) == "3.333e39"
    # a run of ten digits that reads as a telephone number is never written out
    q = F("0.0" + "4" + "12345678")
    assert "e" in testvalues.text(q) and testvalues.number(testvalues.text(q)) == q
    assert "e" in testvalues.rounded(q, 10)


COUNTED = {"id": "n-slits", "title": "t", "computes": "c", "fields": ["optics"],
           "target": {"name": "I_rel", "unit": "1", "meaning": "relative intensity"},
           "inputs": [{"name": "x", "unit": "1", "meaning": "phase", "range": [0.1, 3]},
                      {"name": "N", "unit": "1", "meaning": "number of slits", "range": [1, 12]}],
           "exact": {"expression": "nsum(cos(k*x), k, 0, N - 1)^2/N^2"}}


def test_test_inputs_are_short_decimals_and_a_count_is_a_whole_number():
    s = Spec(COUNTED)
    assert s.counts == {"N": 1}
    pts = s.points(20)
    assert len(pts) == 20 and all(p["N"].denominator == 1 and 1 <= p["N"] <= 12 for p in pts)
    assert pts[0]["x"] == F(1, 10) and pts[-1]["x"] == 3          # the ends of a range stay what the spec states
    assert all(len(testvalues.text(p["x"])) <= 5 for p in pts) and len({p["x"] for p in pts}) == 20
    assert all(isinstance(p["N"], int) for p in s.grid(50))       # and no fractional count in the hunt's data either
    # by the formula alone (no word of it in the meaning), and by the meaning alone (no sum in the formula)
    quiet = copy.deepcopy(COUNTED)
    quiet["inputs"][1]["meaning"] = "grating size"
    assert Spec(quiet).counts == {"N": 1}
    ion = copy.deepcopy(COUNTED)
    ion["exact"]["expression"], ion["inputs"][1]["meaning"] = "x*N", "signed charge number of the ion"
    ion["inputs"][1]["range"] = [-2, 2]
    values = {p["N"] for p in Spec(ion).points(20)}
    assert values == {-2, -1, 1, 2}                               # never 0 in place of a number that was not
    for said, rng in (("mean number of photons", [1, 9]), ("Reynolds number", [1, 9]), ("number of transfer units", [1, 9]),
                      ("charge number", [0.5, 2.2])):
        ion["inputs"][1].update(meaning=said, range=rng)
        assert Spec(ion).counts == {}, said
    ion["inputs"][1].update(meaning="spin quantum number", range=[0.5, 3.5])
    assert Spec(ion).counts == {"N": F(1, 2)}
    big = copy.deepcopy(ion)
    big["inputs"][1].update(meaning="number of atoms", range=[1000, 1e20], scale="log")
    assert all(p["N"].denominator == 1 and len(testvalues.text(p["N"]).strip("0")) <= 4 for p in Spec(big).points(20))


def test_a_short_decimal_at_which_the_formula_happens_to_vanish_is_not_a_test_point():
    s = Spec({"id": "zero-by-chance", "title": "t", "computes": "c", "fields": ["general"],
              "target": {"name": "y", "unit": "1", "meaning": "y"},
              "inputs": [{"name": "x", "unit": "1", "meaning": "x", "range": [1, 2]}],
              "exact": {"expression": "x - 1.42"}})
    pts = s.points(20)                                            # the grid's 9th point is 1.42105...
    assert len(pts) == 20 and all(p["x"] != F("1.42") for p in pts) and any(0 < abs(p["x"] - F("1.42")) < F(1, 400) for p in pts)
    s.data["exact"]["expression"] = "x - 1"                       # and an end of the range moves too, inwards
    s = Spec(s.data)
    assert F(1) < s.points(20)[0]["x"] < F("1.01") and s.points(20)[-1]["x"] == 2
    # x * 1e-30 is small, not 0
    s.data["exact"]["expression"] = "x*10^(-30)"
    assert Spec(s.data).points(20)[0]["x"] == 1


# ------------------------------------------------------------------------------------------ proven values
PROVEN = [
    ("exp(-x)*sin(x)", {"x": "0.7"}),
    ("integral(t^4*exp(t)/(exp(t) - 1)^2, t, 0, x)", {"x": "3.1"}),               # 0/0 at an end
    ("integral(t^(-3/4)*exp(-t), t, 0, x)", {"x": "2"}),                            # a true singularity at an end
    ("integral(log(t)*t, t, 0, x)", {"x": "1.5"}),                                  # log at an end
    ("integral(sqrt(1 - t^2)*acos(t), t, 0, 1)*x", {"x": "1"}),                     # branch points at an end
    ("integral(t^3*exp(-t)/((t - x)^2 + 1e-8), t, 0, oo)", {"x": "3.2"}),           # a narrow peak, an infinite range
    ("integral(1/(1 + t^2)^(3/2), t, x, oo)", {"x": "0.3"}),                        # falls like a power
    ("nsum(1/(k^2 + x), k, 1, oo)", {"x": "0.5"}),
    ("nsum((-1)^k*x^k/gamma(k + 1), k, 0, oo)", {"x": "3"}),
    ("nsum(1/sinh(k*x), k, 1, oo)", {"x": "0.2"}),
    ("root(cos(t) - x*t, t, 0.7)", {"x": "1"}),
    ("root(fermi(1, t)/fermi(0, t) - x, t, 1)", {"x": "1.4"}),
    ("root(integral(tanh(u)/u, u, 0, 1/t) - x, t, 0.5)", {"x": "1.3"}),
    ("fermi(1/2, x) + besselk(1, x) + lambertw(x)", {"x": "1.1"}),
    ("floor(x*10) + factorial(5)", {"x": "0.7"}),                                   # 0.7*10 is 7 exactly
]


@needs_flint
@pytest.mark.parametrize("text,at", PROVEN, ids=[t for t, _ in PROVEN])
def test_a_proven_value_is_right_to_every_digit(text, at):
    v = known(text, at)
    assert v["certainty"] == "proven" and v["digits"] == 30 and testvalues.form_problems(v) == []
    lo, hi = testvalues.number(v["lower"]), testvalues.number(v["upper"])
    assert lo <= hi and (hi - lo) <= abs(hi) * F(1, 10 ** 33)
    # a separate computation lies where the proof says (the peak: cut at the peak, or mpmath does not see it)
    if "1e-8" in text:
        with mp.workdps(60):
            x = mp.mpf("3.2")
            got = mp.quad(lambda t: t ** 3 * mp.exp(-t) / ((t - x) ** 2 + mp.mpf("1e-8")),
                          [0, 3, 3.19, 3.1999, x, 3.2001, 3.21, 4, 10, 40, mp.inf])
        got = testvalues.from_mpf(got)
        assert abs(F(got) / lo - 1) < F(1, 10 ** 18)
    elif "factorial" in text:
        assert v["value"] == "127" and v["lower"] == v["upper"] == "127"
    else:
        t, _, e = pure._tree_of(text, set(at))
        got = testvalues._compute(e, {k: testvalues.number(q) for k, q in at.items()}, [], None, 30, 0)
        assert abs(F(got) / lo - 1) < F(1, 10 ** (14 if "-3/4" in text else 24)), text     # t^(-3/4): hard for mpmath


def test_without_python_flint_nothing_is_called_proven_and_everything_still_works(monkeypatch):
    form = pure.build("integral(t^3/(exp(t) - 1), t, 0, x)", {"x": {"unit": "1"}}, [], points=[{"x": "0.7"}])
    monkeypatch.setattr(testvalues, "available", lambda: False)
    bare = pure.build("integral(t^3/(exp(t) - 1), t, 0, x)", {"x": {"unit": "1"}}, [], points=[{"x": "0.7"}])
    v = bare["test_values"][0]
    assert v["certainty"] == "computed" and v["digits"] >= 25 and "lower" not in v
    assert testvalues.check_values(bare) == []
    assert testvalues.check_values(form) == []                    # a proven value is still judged, by computing it
    wrong = copy.deepcopy(form)
    r = wrong["test_values"][0]
    if r["certainty"] == "proven":
        r["value"] = testvalues.rounded(testvalues.number(r["value"]) * (1 + F(1, 10 ** 15)), 30)
        r["lower"] = r["upper"] = r["value"]
        assert testvalues.check_values(wrong)


@needs_flint
def test_a_value_halfway_between_two_decimals_is_given_with_the_digits_that_can_be_told():
    # (1 - 1e-30)/2 = 0.4999...95, with the 5 in the 31st place: exact it is a decimal; as an integral, a tie
    v = known("integral(exp(t), t, log(x), 0)/2", {"x": "1e-30"})
    assert v["certainty"] == "proven" and v["digits"] < 30 and v["value"] == "0.5" and testvalues.form_problems(v) == []
    assert known("(1 - x)/2", {"x": "1e-30"})["lower"] == "0.4999999999999999999999999999995"
    tiny = known("exp(-x)", {"x": "1e11"})                        # no float and no fraction holds it
    assert tiny["value"].endswith("e-43429448191") and tiny["certainty"] == "proven"


@needs_flint
def test_a_value_that_cancels_to_exactly_zero_is_proven_to_be_zero():
    text = "1/(1 - 2/(1 + sqrt(1 + x))) + log(x) - 1/(1 - 2*p/(1 + sqrt(1 + x))) - log(p*x)"
    assert known(text, {"x": "0.3", "p": "1"}) == {"value": "0", "digits": 30, "certainty": "proven", "lower": "0", "upper": "0"}
    near = known(text, {"x": "0.3", "p": "1.000000000000000000001"})
    assert near["certainty"] == "proven" and near["value"] != "0" and near["value"].endswith(("e-21", "e-20", "e-19"))


@needs_flint
def test_what_cannot_be_proven_is_never_called_proven():
    from nullius.balls import NotProvable
    from nullius.testvalues import proven
    for text, at in (("integral(1/t, t, 0, x)", {"x": "1"}),                        # diverges
                     ("integral(1/t, t, x, oo)", {"x": "1"}),
                     ("nsum(1/k, k, 1, oo)*x", {"x": "1"}),
                     ("integral(1/(t - x), t, 0, 1)", {"x": "0.5"}),                # a pole on the path
                     ("nsum(k, k, 1, x)", {"x": "4.67"}),                           # a count that is not whole
                     ("root(t^2 - x, t, 1)", {"x": "0"}),                           # a double root
                     ("root(t^2 + x, t, 1)", {"x": "1"}),                           # no real root
                     ("sqrt(x - 2)", {"x": "1"}),                                   # not real
                     ("integral(abs(t - 1/3), t, 0, x)", {"x": "1"})):              # a kink: Arb cannot certify it
        with pytest.raises((NotProvable, ArithmeticError)):
            proven(tree(text, at), {k: testvalues.number(v) for k, v in at.items()}, [], seconds=15)


@needs_flint
def test_every_derivative_rule_is_the_derivative():
    """A root's uniqueness rests on the derivative of its function: each rule against a difference quotient."""
    from nullius.balls import diff
    cases = ["exp(x)", "log(x)", "sqrt(x)", "sin(x)", "cos(x)", "tan(x)", "sinh(x)", "cosh(x)", "tanh(x)", "atan(x)",
             "asin(x)", "acos(x)", "atanh(x)", "asinh(x)", "acosh(x + 1)", "erf(x)", "erfc(x)", "gamma(x)", "loggamma(x)",
             "lambertw(x)", "fermi(0, x)", "fermi(1/2, x)", "fermi(1, x)", "fermi(-1/2, x)", "polylog(2, x)",
             "besselk(1, x)", "besselk(1/3, x)", "besseli(0, x)", "besselj(1, x)", "besselj(1/3, x)", "bessely(0, x)",
             "x^x", "x^3", "x^(-1/2)", "2^x", "x*exp(-x)/(1 + x)", "integral(exp(-x*t), t, 0, x)",
             "integral(t^2, t, x, 1 + x^2)", "nsum(x^k/k, k, 1, 9)", "1/(1 + exp(-x))"]
    for text in cases:
        t = tree(text, {"x"})
        f = testvalues.expression(t, {"x"}, [])
        d = testvalues.expression(diff(t, "x"), {"x"}, [])
        for x in ("0.3", "0.62"):
            with mp.workdps(50):
                q, h = mp.mpf(x), mp.mpf(10) ** -15
                quotient = (X.evaluate(f, {"x": q + h}, 50) - X.evaluate(f, {"x": q - h}, 50)) / (2 * h)
                assert abs(X.evaluate(d, {"x": q}, 40) / quotient - 1) < 1e-25, (text, x)


@needs_flint
def test_an_expansion_at_the_end_of_a_range_holds_at_every_point_of_it():
    """The pieces next to an end, and the tails of sums, rest on these enclosures: each against the value itself."""
    from flint import acb, arb, ctx
    from nullius.balls import K, Env, Evaluator, Lead, _ball, _End
    near_0 = ["t^4*exp(t)/(exp(t) - 1)^2", "tanh(t/2)/t", "(1 - cos(t))/t^2", "sqrt(t)*log(t)", "t^(0.3)*exp(-t)",
              "1/t - 1/(2*sinh(t/2))", "asinh(1/t)*t", "log(1 + t)/t", "besselj(1, t)/t", "bessely(0, t)", "bessely(1, t)*t",
              "erfc(t)", "atan(1/t)", "(1 - (1 - t)^2.3)/(1 - (1 - t)^2)", "acosh(1 + t)/sqrt(t)", "exp(-1/t)",
              "fermi(1/2, t)", "besselj(1/3, t^2)", "gamma(1 + t)", "besseli(0, 3*t)"]
    at_oo = ["t^2*exp(-t)/(1 + exp(-t))^2", "1/(1 + t^2)^(3/2)", "erfc(t)", "t*besselk(5/3, t)", "besselk(0, t)*exp(t)",
             "tanh(t)", "1/cosh(sqrt(t^2 + 4))^2", "atan(t)", "log(1 + t)/t^2", "besselj(0, t)/t^2", "digamma(t)",
             "(1 + 1/t)^t", "1/gamma(t + 1/2)", "gamma(t + 5/4)/(gamma(t + 1/2)*gamma(t + 1))", "0.9^t*t^2", "asinh(t)",
             "sinh(t)/cosh(t + 1)", "1/(log(1 + t) - t/(1 + t))", "exp(-t)*cos(t)", "acosh(t)"]
    rng = random.Random(5)
    prec = ctx.prec
    try:
        ev = Evaluator(300)
        for text, at_infinity in [(t, False) for t in near_0] + [(t, True) for t in at_oo]:
            t = tree(text, {"t"})
            for size in (3, 7, 20):
                k = _End(arb(2) ** -size)
                x = Lead(k, {F(-1) if at_infinity else F(1): K(q=F(1))})
                e = ev.lead(t, "t", x, Env())
                for _ in range(6):
                    s = arb(F(rng.randint(1, 10 ** 6), 10 ** 6).numerator) / 10 ** 6 * k.eps
                    where = 1 / s if at_infinity else s
                    true = ev.ball(t, Env({"t": acb(where)})).real
                    got = arb(0)
                    for p, c in e.a.items():
                        got = got + c.b * s ** _ball(p)
                    if e.w is not None:
                        got = got + e.r * s ** _ball(e.w)
                    for q, c in e.e.items():
                        got = got * (c.b * s ** _ball(-q)).exp()
                    assert true.is_finite() and got.overlaps(true), (text, size)
                    assert got.contains(true.mid()) or (got - true).contains(0), (text, size)
                    if e.low is not None:
                        assert true > e.low * 0.999999, (text, size)
    finally:
        ctx.prec = prec


# ------------------------------------------------------------------------------------------ computed values
def test_a_tree_becomes_the_expression_it_is_whatever_its_text_reads_back_as():
    for text, at in PROVEN + [("-(x + 2)*3/x", {"x": "0.4"}), ("2^(1/3)*(x - 1)^3/(-x)", {"x": "0.4"}),
                              ("nsum(k*x, k, 1, 4) - gcd(12, 18)", {"x": "0.4"})]:
        if "1e-8" in text or "root(" in text or "oo" in text:
            continue
        t, raw, _ = pure._tree_of(text, set(at))
        env = {k: testvalues.number(v) for k, v in at.items()}
        a, b = X.evaluate(raw, env, 30), X.evaluate(testvalues.expression(t, at), env, 30)
        assert abs(a - b) <= abs(a) * mp.mpf(10) ** -27, text
    with pytest.raises(testvalues.ValueProblem):
        testvalues.expression({"sym": "z"}, {"x"})
    with pytest.raises(testvalues.ValueProblem):
        testvalues.expression({"fn": "__import__", "args": [{"num": "1"}]})


def test_a_computed_value_shows_only_the_digits_two_computations_agree_on():
    q = testvalues.quantity
    v = testvalues.agreed(q("1.23456789012345"), q("1.23456789099999"))
    assert v == {"value": "1.2345679", "digits": 8, "certainty": "computed"}        # both round to it; the 9th digit is
    assert testvalues.agreed(q("0.99999"), q("1.00001"))["digits"] <= 4              # within a unit, not within half
    assert testvalues.agreed(q("1.5e-65686426726"), q("1.5e-65686426726"))["digits"] == 30
    for a, b in (("1", "2"), ("1", "0"), ("1", "-1")):
        with pytest.raises(testvalues.ValueProblem):
            testvalues.agreed(q(a), q(b))


def test_the_second_computation_sees_a_peak_the_first_rule_misses():
    """mpmath's usual quadrature gives 10 digits of this and prints 30. Cut at other places by another rule, the two
    computations agree on the true value, or show the digits they do agree on."""
    text, at = "integral(x/(x^2 + (t - 2)^2), t, 0, 5)", {"x": "0.0001"}
    with mp.workdps(60):
        x = mp.mpf(1) / 10 ** 4
        true = testvalues.from_mpf(mp.atan(2 / x) + mp.atan(3 / x))
        plain = X.evaluate(X.parse(text, {"x"}), {"x": F(1, 10 ** 4)}, 30)
    assert abs(testvalues.from_mpf(plain) / true - 1) > F(1, 10 ** 15)
    t, _, e = pure._tree_of(text, {"x"})
    v = testvalues.computed(e, {"x": F(1, 10 ** 4)}, [])
    assert v["digits"] >= 15 and testvalues.rounded(true, v["digits"]) == v["value"]
    if HAVE_FLINT:
        p = testvalues.proven(t, {"x": F(1, 10 ** 4)}, [])
        assert testvalues.number(p["lower"]) <= true <= testvalues.number(p["upper"])


def test_a_computed_value_with_few_digits_is_judged_with_the_precision_it_was_made_with(monkeypatch):
    asked = []
    real = testvalues._compute
    monkeypatch.setattr(testvalues, "_compute", lambda *a: asked.append(a[4]) or real(*a))
    t, _, e = pure._tree_of("exp(x)", {"x"})
    stated = {"value": "2.7182818", "digits": 8, "certainty": "computed"}
    assert testvalues.judge(stated, t, e, {"x": F(1)}, []) is None and asked == [30, 30]
    assert testvalues.judge({**stated, "value": "2.7182828"}, t, e, {"x": F(1)}, [])


def test_an_oscillating_integral_that_falls_like_a_power_is_summed_wave_by_wave():
    v = known("integral(sin(t)^2/t^2, t, x, oo)", {"x": "1"}, seconds=3)
    with mp.workdps(50):                                          # = sin(1)^2 + pi/2 - Si(2)
        true = testvalues.from_mpf(mp.sin(1) ** 2 + mp.pi / 2 - mp.si(2))
    assert v["certainty"] == "computed" and v["digits"] >= 25
    assert testvalues.rounded(true, v["digits"]) == v["value"]


# ------------------------------------------------------------------------------------------ judging stored values
@pytest.fixture(scope="module")
def stored():
    return pure.build({"target": "x^2*y", "inputs": {"T": "x*exp(y)"}}, {k: {"unit": "1"} for k in ("T", "x", "y")}, [],
                      "y", points=[{"x": "1.5", "y": "0.25"}, {"x": "2", "y": "0.5"}])


def alter(form, i=0, **change):
    out = copy.deepcopy(form)
    for k, v in change.items():
        if v is None:
            out["test_values"][i].pop(k, None)
        else:
            out["test_values"][i][k] = v
    return out


def test_a_stored_value_must_be_found_again_as_it_states(stored):
    assert testvalues.check_values(stored) == []
    v = stored["test_values"][0]
    assert v["value"] == "0.5625" and v["at"] == {"x": "1.5", "y": "0.25"} and v["inputs"]["T"].startswith("1.926")
    bad = {"another value": alter(stored, value="0.5626"), "a value that is not a decimal": alter(stored, value="half"),
           "another input": alter(stored, at={"x": "1.6", "y": "0.25"}), "no digits": alter(stored, digits=None),
           "digits that are not a number": alter(stored, digits=True), "more digits than stated": alter(stored, digits=2),
           "an unknown certainty": alter(stored, certainty="certain"), "no certainty": alter(stored, certainty=None),
           "a missing input": alter(stored, at={"x": "1.5"}),
           "another parametric input": alter(stored, inputs={"T": "1.93"}),
           "an input no longer known": alter(stored, inputs_known={})}
    if v["certainty"] == "proven":
        bad["an enclosure that does not hold the value"] = alter(stored, lower="0.6", upper="0.7")
        bad["an enclosure too wide for its digits"] = alter(stored, lower="0.5", upper="0.6")
        bad["an enclosure that runs backwards"] = alter(stored, lower="0.5626", upper="0.5624")
        bad["a wrong value with a matching enclosure"] = alter(stored, value="0.5626", lower="0.5626", upper="0.5626")
        bad["a proof with no bounds"] = alter(stored, lower=None)
        bad["bounds that nothing proves"] = alter(stored, certainty="computed")
    for what, form in bad.items():
        assert testvalues.check_values(form), what


def test_a_fractional_count_is_refused_in_the_new_shape():
    form = pure.build("nsum(cos(k*x), k, 0, N - 1)^2", {"x": {"unit": "1"}, "N": {"unit": "1"}}, [],
                      points=[{"x": "0.3", "N": "5"}])
    assert testvalues.check_values(form) == []
    out = testvalues.check_values(alter(form, at={"x": "0.3", "N": "4.67"}))
    assert out and "a count is a whole number" in out[0]


def test_old_test_values_are_read_and_judged_as_what_they_are():
    """Before 0.20 a value was computed at the float64 number its printed input rounds to."""
    for x in (0.1234567890123456, -0.03333333333333333):
        judge_as_old(x)


def judge_as_old(x):
    form = pure.build("exp(x)", {"x": {"unit": "1"}}, [], points=[{"x": repr(x)}])
    with mp.workdps(50):
        value = mp.nstr(mp.exp(mp.mpf(x)), 30)
    ancient = {k: v for k, v in form.items() if k not in purecheck.NEW_FIELDS}
    ancient["test_values"] = [{"at": {"x": repr(x)}, "value": value}]
    assert testvalues.old(ancient) and not testvalues.old(form)
    assert testvalues.check_values(ancient) == []
    assert value != form["test_values"][0]["value"]               # the same input, read as the decimal it is
    ancient["test_values"][0]["value"] = mp.nstr(mp.mpf(value) * (1 + mp.mpf(10) ** -9), 30)
    assert testvalues.check_values(ancient)
    # a value with a certainty is judged by the new rules, whatever else the file leaves out
    mixed = {**ancient, "test_values": [{"at": {"x": "1"}, "value": "2.718", "certainty": "proven"}]}
    assert testvalues.check_values(mixed)


SMALL = {"id": "demo", "title": "Demo", "computes": "y", "fields": ["general"],
         "target": {"name": "y", "unit": "1", "meaning": "y"},
         "inputs": [{"name": "x", "unit": "1", "meaning": "x", "range": [1, 2]}],
         "exact": {"expression": "x**2 + sin(x)"}}


def test_a_stored_file_is_judged_against_its_spec_and_refreshing_changes_the_test_values_only():
    spec = Spec(SMALL)
    entry = pure.library_entry(spec, [])
    assert purecheck.check_entry(entry, spec) == []
    moved = Spec({**SMALL, "exact": {"expression": "x**2 + cos(x)"}})
    assert "fingerprint is not the spec's" in purecheck.check_entry(entry, moved)[0]
    for k, v in (("text", "x"), ("latex", "x"), ("mathml", "<math><mi>x</mi></math>"), ("python", "def f(x):\n    return x\n")):
        out = copy.deepcopy(entry)
        out["exact_definition"][k]["target"] = v
        assert any(("Python" if k == "python" else {"latex": "LaTeX", "mathml": "MathML"}.get(k, k)) in p
                   for p in purecheck.check_entry(out, spec)), k
    old = copy.deepcopy(entry)
    f = old["exact_definition"]
    for k in purecheck.NEW_FIELDS:
        f.pop(k, None)
    f["test_values"] = [{"at": {"x": "1.0"}, "value": "1.84147098480789650665250232163"}]
    f["checks"][-1]["largest_difference"] = 1.25e-50              # measured at the old points: it stays
    assert purecheck.check_entry(old, spec) == []
    new = purecheck.refresh(old, entry)
    changed = {k for k in set(f) | set(new["exact_definition"]) if f.get(k) != new["exact_definition"].get(k)}
    assert changed <= {"test_values", *purecheck.NEW_FIELDS} and "test_values" in changed
    assert {k: v for k, v in new.items() if k != "exact_definition"} == {k: v for k, v in old.items() if k != "exact_definition"}
    with pytest.raises(purecheck.WouldChange):
        purecheck.refresh(old, pure.library_entry(moved, []))


def test_the_referee_judges_pure_forms_on_a_trusted_push_and_refuses_them_from_anyone_else(tmp_path, monkeypatch):
    import subprocess
    from nullius import ledger
    monkeypatch.setattr(purecheck.os, "cpu_count", lambda: 1)

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], check=True,
                       capture_output=True)
    (tmp_path / "library" / "specs" / "general").mkdir(parents=True)
    (tmp_path / "library" / "pure").mkdir(parents=True)
    (tmp_path / "library" / "specs" / "general" / "demo.json").write_text(json.dumps(SMALL))
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    entry = pure.library_entry(Spec(SMALL), [])
    path = tmp_path / "library" / "pure" / "demo.json"
    path.write_text(purecheck.dumps(entry))
    git("add", ".")
    git("commit", "-q", "-m", "pure form")
    good = ledger.rejudge(tmp_path, base, tmp_path / "w1", trusted=True)
    assert good["passed"], good["problems"]
    assert good["counts"]["pure forms"] == 1 and good["counts"]["test values"] == len(entry["exact_definition"]["test_values"])
    assert "found again at their exact inputs" in ledger.summary(good)
    assert not ledger.rejudge(tmp_path, base, tmp_path / "w2", pr_author="someone")["passed"]
    r = entry["exact_definition"]["test_values"][3]
    r["value"] = r["value"][:-1] + ("3" if r["value"][-1] != "3" else "4")
    path.write_text(purecheck.dumps(entry))
    git("commit", "-q", "-a", "-m", "altered")
    bad = ledger.rejudge(tmp_path, base, tmp_path / "w3", trusted=True)
    assert not bad["passed"] and "library/pure/demo.json: exact definition: test value 4" in bad["problems"][0]


def test_an_entry_of_mathematics_says_how_each_value_is_known():
    s = Spec({"kind": "identity", "id": "double-angle", "title": "t", "computes": "c", "fields": ["algebra"],
              "inputs": [{"name": "x", "range": [0, 3]}],
              "identity": {"lhs": "sin(2*x)", "rhs": "2*sin(x)*cos(x)", "source": "Euclid"}})
    entry = {"id": "double-angle", "kind": "identity", "statement": pure.from_spec(s, 6), "formulas_on_record": []}
    rows = entry["statement"]["test_values"]
    kinds = {k for r in rows for v in r["values"].values() for k in v}
    assert "digits" in kinds and "certainty" in kinds
    assert all(v["certainty"] == ("proven" if HAVE_FLINT else "computed") for r in rows for v in r["values"].values()
               if "digits" in v)
    assert purecheck.check_entry(entry, s) == []
    v = next(v for r in rows for v in r["values"].values() if "digits" in v)
    v["digits"] = v["digits"][:-1] + ("3" if v["digits"][-1] != "3" else "4")
    assert purecheck.check_entry(entry, s)
