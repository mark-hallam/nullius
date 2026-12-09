"""Batch 2b exact references (nullius.published2b): each is checked against an independent mpmath calculation, each
proven bound is checked to be two-sided on a small box, and a deliberately spoiled formula (one coefficient changed)
is refused at the bound the real formula meets."""
import math

import mpmath as mp
import pytest

pytest.importorskip("flint")

from flint import acb, arb, ctx  # noqa: E402

from nullius import certify as C  # noqa: E402
from nullius import published2b as Q  # noqa: E402

ctx.prec = 128


def num(b) -> float:
    return float(acb(b).real.mid())


def inside(b, want: float, rel: float = 1e-12) -> bool:
    return bool(acb(b).real.overlaps(arb(repr(want), abs(want) * rel + 1e-300)))


# ------------------------------------------------------------------ water waves

def test_kh_is_the_root_of_the_dispersion_relation():
    for y in (1e-8, 0.1, 1.0, 3.0, 25.0):
        with mp.workdps(30):
            x = mp.findroot(lambda t: t * mp.tanh(t) - y, max(math.sqrt(y), y))
        assert inside(Q.kh_exact({"y": acb(arb(repr(y)))}), float(x))


def test_fenton_mckee_bound_is_two_sided_and_a_spoiled_exponent_refused():
    box = {"y": (0.2, 0.5)}                                   # contains the worst point (k0h = 0.340), 1.6585% on L
    ex, ap = Q.inverse(Q.kh_exact), Q.inverse(Q.fenton_mckee)
    assert C.prove_ratio(ex, ap, 0.0166, box)["proven"]
    assert C.prove_ratio(ex, ap, 0.0165, box)["refuted"]

    def spoiled(env):                                         # exponent 3/4 -> 0.74
        y = env["y"]
        return y / (y ** acb(arb("0.74"))).tanh() ** (acb(2) / 3)
    assert C.prove_ratio(ex, Q.inverse(spoiled), 0.0166, box)["refuted"]


def test_hunt_and_guo_bounds_and_a_spoiled_coefficient_refused():
    ex = Q.inverse(Q.kh_exact)
    assert C.prove_ratio(ex, Q.inverse(Q.hunt()), 0.001856, {"y": (2, 3)})["proven"]
    assert C.prove_ratio(ex, Q.inverse(Q.hunt()), 0.00185, {"y": (2, 3)})["refuted"]
    bad = Q.HUNT6[:5] + ("0.0064407983",)                     # d6 changed in its third digit
    assert C.prove_ratio(ex, Q.inverse(Q.hunt(bad)), 0.001856, {"y": (2, 3)})["refuted"]
    assert C.prove_ratio(ex, Q.inverse(Q.guo("2.4908")), 0.007575, {"y": (0.2, 0.35)})["proven"]
    assert C.prove_ratio(ex, Q.inverse(Q.guo("2.4908")), 0.0075, {"y": (0.2, 0.35)})["refuted"]


def test_dispersion_end_lemmas_cover_the_true_errors():
    for kind, f, extra in (("fm", Q.fenton_mckee, None), ("hunt", Q.hunt(), Q.HUNT6), ("guo", Q.guo(), "2.4908")):
        lem = Q.dispersion_end_lemmas(kind, extra, 1e-10, 30.0)
        for y, side in ((1e-10, "small"), (30.0, "large")):
            with mp.workdps(40):
                x = mp.findroot(lambda t: t * mp.tanh(t) - y, max(math.sqrt(y), y))
                xa = mp.mpf(num(f({"y": acb(arb(repr(y)))})))
                assert abs(xa / x - 1) <= lem[side]["on_k"] * (1 + 1e-6) + 1e-15
        assert lem["small"]["on_k"] < 1e-9 and lem["large"]["on_k"] < 1e-8


# ------------------------------------------------------------------ Sersic b_n

def b_mp(n: float):
    with mp.workdps(40):
        a = mp.mpf(2 * n)
        guess = a - mp.mpf(1) / 3 if a > 1 else mp.mpf("0.02") if n < 0.15 else mp.mpf("0.4")
        return mp.findroot(lambda x: mp.gammainc(a, 0, x, regularized=True) - mp.mpf(1) / 2, guess)


def test_sersic_b_is_the_median_and_its_derivative_is_enclosed():
    for n in (0.1, 0.36, 1.0, 4.0, 150.0):
        assert inside(Q.sersic_b({"n": acb(arb(repr(n)))}), float(b_mp(n)), 1e-9)
    with mp.workdps(30):
        def b_of(s):
            return mp.findroot(lambda x: mp.gammainc(2 * s, 0, x, regularized=True) - mp.mpf(1) / 2,
                               2 * s - mp.mpf(1) / 3)
        d = mp.diff(b_of, 10)
    j = Q.sersic_b({"n": C.D1(acb(arb(10, 1e-3)), 1)})
    assert j.d.real.contains(arb(mp.nstr(d, 20)))
    with mp.workdps(30):                                      # dP/da by its series against numerical differentiation
        want = mp.diff(lambda s: mp.gammainc(s, 0, mp.mpf("2.5"), regularized=True), 3)
    assert inside(Q._P_a(acb(3), acb(arb("2.5"))), float(want), 1e-12)


def test_ciotti_bertin_peak_between_integers_and_a_spoiled_coefficient_refused():
    box = {"n": (1.0, 1.5)}                                   # the worst point m = 1.2327, error 3.8512e-6
    cb2 = Q.ciotti_bertin(2)
    assert C.prove_ratio(Q.sersic_b, cb2, 3.86e-6, box)["proven"]
    assert C.prove_ratio(Q.sersic_b, cb2, 3.84e-6, box)["refuted"]
    spoiled = Q.ciotti_bertin(2, ("4/405", "47/25515"))
    assert C.prove_ratio(Q.sersic_b, spoiled, 3.86e-6, box)["refuted"]


def test_the_printed_third_order_coefficient_does_not_fit_and_the_lemma_holds():
    r3 = (Q.sersic_b({"n": acb(1000)}) - Q.ciotti_bertin(2)({"n": acb(1000)})) * acb(1000) ** 3
    assert abs(num(r3) - 8.15013e-5) < 1e-9 and abs(num(r3) - 131 / 1148175) > 3e-5
    lem = Q.sersic_large_n_lemma(1000.0, 4)
    with mp.workdps(40):
        n = 1000
        true = abs(num(Q.ciotti_bertin(4)({"n": acb(n)})) / b_mp(n) - 1)
    assert true <= lem["bound"] < 1e-8


def test_macarthur_polynomial_absolute_and_relative():
    box = {"n": (0.1, 0.36)}
    assert C.prove_ratio(Q.sersic_b, Q.macarthur, 0.04132, box, log=["n"])["proven"]
    assert C.prove_ratio(Q.sersic_b, Q.macarthur, 0.002, box, log=["n"])["refuted"]
    absr = lambda e: Q.macarthur(e) - Q.sersic_b(e)
    assert C.prove_ratio(None, None, 0.00156, box, log=["n"], error=absr)["proven"]
    assert C.prove_ratio(None, None, 0.00155, box, log=["n"], error=absr)["refuted"]


# ------------------------------------------------------------------ Henry's function

def test_henry_function_matches_its_definition_and_ohshima_is_within_one_percent():
    for x in (1e-4, 1.0, 10.0, 100.0):
        with mp.workdps(40):
            want = 1 - mp.exp(x) * (5 * mp.expint(7, x) - 2 * mp.expint(5, x))
        assert inside(Q.henry_exact({"x": acb(arb(repr(x)))}), float(want), 1e-12)
    assert abs(1.5 * num(Q.henry_exact({"x": acb(1)})) - 1.02666) < 1e-4          # Henry's f(1), textbook value
    box = {"x": (1, 10)}                                      # worst at ka = 3.878, 0.9657%
    assert C.prove_ratio(Q.henry_exact, Q.ohshima, 0.009662, box, log=["x"])["proven"]
    assert C.prove_ratio(Q.henry_exact, Q.ohshima, 0.00965, box, log=["x"])["refuted"]
    spoiled = lambda e: Q.ohshima(e, c="2.6")
    assert C.prove_ratio(Q.henry_exact, spoiled, 0.009662, box, log=["x"])["refuted"]
    assert Q.henry_small_lemma(1e-8) < 1e-7 and Q.henry_large_lemma(1e4, 200) < 1e-3


# ------------------------------------------------------------------ LMTD

def test_lmtd_forms_equal_the_textbook_formulas():
    r = 7.3
    t = Q.t_of_r(r)
    g = math.sqrt(r)
    env = {"t": acb(arb(repr(t)))}
    assert abs(num(Q.lmtd_exact(env)) * g - (r - 1) / math.log(r)) < 1e-12
    assert abs(num(Q.paterson(env)) * g - (2 / 3 * g + (r + 1) / 6)) < 1e-12
    assert abs(num(Q.underwood(env)) * g - ((r ** (1 / 3) + 1) / 2) ** 3) < 1e-12
    assert abs(num(Q.chen(env)) * g - (r * (r + 1) / 2) ** (1 / 3)) < 1e-12


def test_paterson_and_underwood_bounds_and_a_spoiled_weight_refused():
    box = {"t": (1e-6, Q.t_of_r(10))}
    assert C.prove_ratio(Q.lmtd_exact, Q.paterson, 0.008414, box, log=["t"])["proven"]
    assert C.prove_ratio(Q.lmtd_exact, Q.paterson, 0.0084, box, log=["t"])["refuted"]
    spoiled = lambda e: acb(arb("0.67")) + e["t"].cosh() / 3      # 2/3 -> 0.67
    assert C.prove_ratio(Q.lmtd_exact, spoiled, 0.008414, box, log=["t"])["refuted"]
    box27 = {"t": (1e-6, Q.t_of_r(27))}
    assert C.prove_ratio(Q.lmtd_exact, Q.underwood, 0.01412, box27, log=["t"])["proven"]
    assert C.prove_ratio(Q.lmtd_exact, Q.underwood, 0.0141, box27, log=["t"])["refuted"]
    assert max(Q.lmtd_small_lemma(1e-6).values()) < 1e-12
