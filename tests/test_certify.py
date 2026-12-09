"""The prover of error bounds (nullius.certify): every rigorous piece proves what is true, and refuses what is not.

Each piece is tested twice: against an identity that holds exactly (so a very small bound must be provable), and
against the same identity spoiled by a known amount (so a bound below that amount must be refused)."""
import math

import mpmath as mp
import pytest

pytest.importorskip("flint")

from flint import acb, arb, ctx  # noqa: E402

from nullius import certify, pure  # noqa: E402

X = {"x": {"unit": "1"}}


def build(text, symbols=None):
    return pure.build(text, symbols or X, [])


def value(text, x):
    """The ball of an expression in x."""
    ctx.prec = certify.PREC
    return certify.ball(build(text)["definition"], {"x": x})


def holds(ball_, exact) -> bool:
    return ball_.real.contains(arb(mp.nstr(exact, 45))) or bool(abs(ball_.real - arb(mp.nstr(exact, 45))) < 1e-40)


# ------------------------------------------------------------------ refuting a false bound

def test_a_false_bound_is_refuted_with_a_point_where_the_error_is_larger():
    exact, taylor = build("exp(x)"), build("1 + x + x^2/2 + x^3/6")
    no = certify.prove(exact, taylor, 3e-6, ("x", 0, 0.1), {}, seconds=30)
    assert not no["proven"] and no["refuted"]
    at = no["witness"]["x"]
    assert 0 <= at <= 0.1
    with mp.workdps(30):                                       # checked without Arb: the error there is above 3e-6
        assert abs((1 + at + at ** 2 / 2 + at ** 3 / mp.mpf(6)) / mp.exp(at) - 1) > 3e-6
    assert no["error_at_least"] > 3e-6
    ok = certify.prove(exact, taylor, 3.9e-6, ("x", 0, 0.1), {}, seconds=30)
    assert ok["proven"] and 3.8e-6 < ok["error_at_least"] <= ok["largest_enclosed_error"] <= 3.9e-6


@pytest.mark.parametrize("order", [2, 3, 6, 9])
def test_every_order_of_taylor_model_proves_the_true_bound_and_never_a_false_one(order):
    exact, f = build("log(1 + x)*sqrt(1 + x^2)/tanh(x)"), build("(1.00001)*log(1 + x)*sqrt(1 + x^2)/tanh(x)")
    ok = certify.prove(exact, f, 1.01e-5, ("x", 0.5, 3), {}, seconds=60, order=order)
    assert ok["proven"] and ok["largest_enclosed_error"] <= 1.01e-5
    no = certify.prove(exact, f, 0.99e-5, ("x", 0.5, 3), {}, seconds=20, order=order)
    assert not no["proven"]


def test_order_one_is_plain_interval_arithmetic_and_still_sound():
    exact, taylor = build("exp(x)"), build("1 + x + x^2/2 + x^3/6")
    assert certify.prove(exact, taylor, 1e-3, ("x", 0, 0.1), {}, seconds=30, order=1)["proven"]
    assert not certify.prove(exact, taylor, 3e-6, ("x", 0, 0.1), {}, seconds=5, order=1, max_pieces=2000)["proven"]


@pytest.mark.parametrize("text", ["exp(-x)*sin(3*x)/(1 + x^2)", "log(1 + x)^2*sqrt(x)/tanh(x)", "x^x + 2^x - x^(7/3)",
                                  "fermi(1/2, x)/fermi(3/2, x)", "besselk(1, x)*cosh(x) - besselk(0, 2*x)",
                                  "(3*fermi(0, x)*fermi(2, x) - 4*fermi(1, x)^2)/fermi(0, x)^2",
                                  "atan(x)*erf(x) - erfc(x)*lambertw(x)", "abs(x - 5)*gamma(x) + zeta(x + 2)",
                                  "polylog(2, -x)*sinh(x) + tan(x/4)",
                                  "nsum(1/(k^2 + x^2), k, 1, oo) + integral(t/(exp(t) - 1), t, 0, x)"])
def test_a_taylor_model_contains_the_function_at_every_point_of_its_piece(text):
    """The heart of the prover, checked against mpmath (no Arb): polynomial plus ball contains the true value."""
    from nullius import exactlang
    ctx.prec = certify.PREC
    tree, expr = build(text)["definition"], exactlang.parse(text, {"x"})
    for order in (1, 2, 5):
        for c, r in ((1.0, 0.5), (2.5, 0.015625), (0.375, 0.25)):
            try:
                m = certify.ball(tree, {"x": certify._variable(arb(c), arb(r), order)})
            except ValueError:                                # "not enclosed on this piece": the prover splits it
                assert r > 0.1, (text, order, c, r)           # ... which a narrow piece must not need
                continue
            width = float(abs(m.e).upper())
            assert math.isfinite(width)
            for t in (-r, -r / 2, 0.0, r / 3, r):
                want = exactlang.evaluate(expr, {"x": mp.mpf(c) + mp.mpf(t)}, 40)
                model = m.e + arb(mp.nstr(want, 40), "1e-30") * 0
                for i, p in enumerate(m.p):
                    model = model + p * arb(t) ** i if (i or t) else model + p
                assert model.real.overlaps(arb(mp.nstr(want, 40), "1e-30")), (text, order, c, r, t)
            if order >= 4 and r < 0.1:                        # and it is tight: far inside the function's size
                assert width < 1e-6 * max(1.0, float(abs(m.p[0]).upper())), (text, order, width)


def test_quantities_that_nearly_cancel_are_settled_in_few_pieces():
    # 1 - cos(x)^2 - sin(x)^2*(1 - 1e-6): the two large parts cancel to one millionth of sin^2
    exact, f = build("1e-6*sin(x)^2"), build("1 - cos(x)^2 - sin(x)^2*(1 - 1e-6)")
    ok = certify.prove(exact, f, 1e-9, ("x", 1, 2), {}, seconds=60)
    assert ok["proven"] and ok["pieces"] < 200


def test_a_symbol_without_a_value_is_not_provable_and_a_fitted_constant_is_used():
    sym = {**X, "A": {"unit": "1", "meaning": "fitted constant"}}
    exact, f = build("exp(-x)"), build("A*exp(-x)", sym)
    with pytest.raises(certify.NotProvable):
        certify.prove(exact, f, 1e-3, ("x", 0, 5), {}, seconds=10)
    fitted = {**f, "fitted": {"A": "1.0004"}}
    assert certify.prove(exact, fitted, 4.01e-4, ("x", 0, 5), {}, seconds=30)["proven"]
    no = certify.prove(exact, fitted, 3.99e-4, ("x", 0, 5), {}, seconds=30)
    assert not no["proven"] and no["refuted"]
    f["symbols"], f["test_values"] = sym, [{"at": {"x": "1", "A": "1.0004"}}, {"at": {"x": "2", "A": "1.0004"}}]
    assert certify._fitted(f) == {"A": "1.0004"}
    f["test_values"][1]["at"]["A"] = "1.0005"                # two values on record: no single formula to certify
    with pytest.raises(certify.NotProvable):
        certify._fitted(f)


def test_a_bound_is_rounded_up_never_down():
    for x in (1.2345e-5, 0.106227811575521, 9.99e-4, 1.0e-3, 3.21478399157e-05 * 1.02):
        r = certify._round_up(x)
        assert x <= r <= x * 1.1 and float(f"{r:.2g}") == r
    assert certify._up(arb(1) / 3) > 1 / 3


# ------------------------------------------------------------------ monotone special functions

def test_fermi_dirac_and_bessel_over_a_wide_ball_enclose_every_value_inside_it():
    ctx.prec = certify.PREC
    for j, lo, hi in ((0, -3, 2), (1, 5, 40), (2, 100, 150), (0.5, -1, 1)):
        b = value(f"fermi({j}, x)", acb(arb((lo + hi) / 2, (hi - lo) / 2)))
        ends = []
        for i in range(11):
            at = mp.mpf(lo) + (hi - lo) * mp.mpf(i) / 10
            with mp.workdps(40):
                v = (-mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(at))).real
            assert holds(b, v), (j, at)
            ends.append(v)
        assert float(b.real.upper()) <= float(ends[-1]) * (1 + 1e-6)      # and no looser than its two end values
        assert float(b.real.lower()) >= float(ends[0]) * (1 - 1e-6)
    b = value("besselk(1, x)", acb(arb(1.5, 0.5)))
    for at in (1, 1.3, 1.5, 2):
        with mp.workdps(40):
            assert holds(b, mp.besselk(1, at))
    assert float(b.real.upper()) <= float(mp.besselk(1, 1)) * (1 + 1e-6)


def test_identities_of_special_functions_are_proven_and_spoiled_ones_refused():
    for exact, same in (("fermi(1, x)", "-polylog(2, -exp(x))"),
                        ("fermi(1/2, x)", "-gamma(3/2)*polylog(3/2, -exp(x))"),
                        ("fermi(0, x)", "log(1 + exp(x))"),
                        ("besselk(1/2, x + 6)", "sqrt(pi/(2*(x + 6)))*exp(-(x + 6))")):
        ok = certify.prove(build(exact), build(same), 1e-9, ("x", -5, 12), {}, seconds=120)
        assert ok["proven"], (exact, ok)
        no = certify.prove(build(exact), build(f"(1 + 1e-6)*({same})"), 0.9e-6, ("x", -5, 12), {}, seconds=30)
        assert not no["proven"], exact


# ------------------------------------------------------------------ infinite sums

def test_an_infinite_sum_is_enclosed_first_terms_plus_a_proven_rest():
    with mp.workdps(45):
        b = value("nsum(1/k^2, k, 1, oo)", acb(0))
        assert holds(b, mp.zeta(2)) and float(b.rad()) < 1e-40
        for at in (1e-6, 0.3, 7, 300):                       # the sum of the BCS relations
            text = "nsum(x/((2*k + 1)*sqrt((2*k + 1)^2 + x)*(sqrt((2*k + 1)^2 + x) + 2*k + 1)), k, 0, oo)"
            want = mp.nsum(lambda k: at / ((2 * k + 1) * mp.sqrt((2 * k + 1) ** 2 + at)
                                           * (mp.sqrt((2 * k + 1) ** 2 + at) + 2 * k + 1)), [0, mp.inf])
            b = value(text, acb(arb(mp.nstr(mp.mpf(at), 40))))
            assert abs(float(b.real.mid()) / float(want) - 1) < 1e-13 and float(b.rad()) < 1e-15 * float(want)
            wide = value(text, acb(arb(mp.nstr(mp.mpf(at), 40)) * (1 + arb(0, 1) / 100)))   # a ball of x: it holds too
            assert wide.real.contains(b.real.mid())


def test_the_rest_of_a_sum_is_a_bound_not_an_estimate():
    """The first N terms plus the rest equals the whole, for every N: checked on a sum with a closed form."""
    ctx.prec = certify.PREC
    body = build("1/(k^2 + x)", {**X, "k": {"unit": "1"}})["definition"]
    with mp.workdps(45):
        whole = (mp.pi * mp.sqrt(2) * mp.coth(mp.pi * mp.sqrt(2)) - 1) / 4          # sum over k >= 1 of 1/(k^2 + 2)
        for n in (3, 10, 80):
            head = mp.fsum(1 / (mp.mpf(k) ** 2 + 2) for k in range(1, n))
            tail, rem = certify._tail(body, {"x": acb(2)}, "k", n)
            assert tail.real.contains(arb(mp.nstr(whole - head, 45))) or abs(tail.real - arb(mp.nstr(whole - head, 45))) < 1e-40
            assert float(abs(rem)) < float(tail.real.mid())                # the remainder's ball is inside it


def test_a_sum_with_a_closed_form_is_proven_and_a_spoiled_one_refused():
    exact = build("nsum(1/(k^2 + x^2), k, 1, oo)")
    closed = "(pi*x*cosh(pi*x)/sinh(pi*x) - 1)/(2*x^2)"
    ok = certify.prove(exact, build(closed), 1e-10, ("x", 0.5, 3), {}, seconds=120)
    assert ok["proven"], ok
    spoiled = build(f"(1 + 1e-6)*{closed}")
    assert certify.prove(exact, spoiled, 1.1e-6, ("x", 0.5, 3), {}, seconds=120)["proven"]
    no = certify.prove(exact, spoiled, 0.99e-6, ("x", 0.5, 3), {}, seconds=60)
    assert not no["proven"] and no["refuted"]


@pytest.mark.parametrize("text", ["nsum(1/k, k, 1, oo)",                 # diverges
                                  "nsum(exp(-k*x), k, 1, oo)",           # falls off, but not like a power of 1/k
                                  "nsum(x^k/gamma(k + 1), k, 0, oo)",
                                  "nsum(sin(k)/k^2, k, 1, oo)",
                                  "nsum(x, k, 1, oo)",
                                  "nsum((sqrt(k^2 + x) - k)/k, k, 1, oo)"])  # leading terms cancel: not counted
def test_a_sum_without_a_proven_rest_is_refused(text):
    try:                                                     # any bound at all: only an enclosure could prove it
        r = certify.prove(build(text), build("1 + x"), 1e9, ("x", 0.25, 0.75), {}, seconds=10)
    except certify.NotProvable:
        return
    assert not r["proven"]


# ------------------------------------------------------------------ integrals

def test_an_integrand_with_a_removable_singularity_is_enclosed():
    with mp.workdps(45):
        b = value("integral(t^5*exp(t)/(exp(t) - 1)^2, t, 0, x)", acb(3))
        assert holds(b, mp.quad(lambda t: t ** 5 * mp.exp(t) / mp.expm1(t) ** 2, [0, 1, 3]))
        assert float(b.rad()) < 1e-35
        b = value("integral(t/(exp(t) - 1), t, 0, x)", acb(40))
        assert holds(b, mp.quad(lambda t: t / mp.expm1(t), [0, 1, 5, 40])) and float(b.rad()) < 1e-35


def test_an_integral_to_a_moving_limit_is_proven_and_a_false_bound_refused():
    # integral_0^x t/(exp(t) - 1) dt = x - x^2/4 + x^3/36 - x^5/3600 + ...
    exact, f = build("integral(t/(exp(t) - 1), t, 0, x)"), build("x - x^2/4 + x^3/36")
    ok = certify.prove(exact, f, 2e-5, ("x", 0.01, 0.5), {}, seconds=120)
    assert ok["proven"] and 1.9e-5 < ok["error_at_least"] < 2e-5        # the true largest error: 1.97e-5 at 0.5
    no = certify.prove(exact, f, 1.9e-5, ("x", 0.01, 0.5), {}, seconds=60)
    assert not no["proven"] and no["refuted"]
    # the same through the Bloch-Gruneisen integral, whose upper limit falls as the swept variable rises
    exact = build("x^5*integral(t^5*exp(t)/(exp(t) - 1)^2, t, 0, 1/x)")
    low = build("x/4 - 1/(72*x)")                              # x^5 * (u^4/4 - u^6/72 + ...), u = 1/x
    assert certify.prove(exact, low, 2e-4, ("x", 2, 50), {}, seconds=120)["proven"]
    assert not certify.prove(exact, low, 1e-4, ("x", 2, 50), {}, seconds=60)["proven"]


@pytest.mark.parametrize("text", ["integral(1/t, t, 0, x)",               # a true pole
                                  "integral(exp(-t), t, 0, oo)",          # an infinite limit
                                  "integral(exp(-t*x), t, 0, 1)",         # the swept variable in the integrand
                                  "root(t^2 - x, t, 1)"])
def test_what_cannot_be_enclosed_is_refused(text):
    with pytest.raises(certify.NotProvable):
        certify.prove(build(text), build("1 + x"), 1e9, ("x", 1, 2), {}, seconds=10)


def test_an_integrand_that_is_not_analytic_is_never_given_a_tight_ball():
    """Arb's integrator needs an analytic integrand; abs() and a branch point are reported to it as not analytic, so
    the answer stays a true (loose) enclosure and never a tight wrong one."""
    b = value("integral(abs(t - 1/2), t, 0, x)", acb(1))
    assert b.real.contains(arb("0.25"))
    b = value("integral(sqrt(abs(t - 1/2)), t, 0, x)", acb(1))
    assert b.real.contains(arb(mp.nstr(2 * mp.mpf(2) / 3 * mp.mpf("0.5") ** 1.5, 40), "1e-30"))


def test_the_series_of_exp_minus_one_over_its_argument_is_enclosed():
    ctx.prec = certify.PREC
    with mp.workdps(45):
        for z in (acb(0), acb(arb("0.3"), arb("-0.4")), acb(arb(0, "0.2"), arb(0, "0.2")), acb(-1)):
            for j in (0, 1, 3):
                got = certify._phi_coef(z, j)
                m = complex(z.real.mid(), z.imag.mid())
                want = mp.diff(lambda w: mp.expm1(w) / w if w != 0 else mp.mpf(1), mp.mpc(m), j) / math.factorial(j) \
                    if m != 0 else mp.mpf(1) / math.factorial(j + 1)
                assert abs(complex(got.real.mid(), got.imag.mid()) - complex(want)) < 1e-9 + float(got.rad())
