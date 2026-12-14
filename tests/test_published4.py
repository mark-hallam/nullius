"""Batch 4 exact references (nullius.published4): each is checked against an independent mpmath calculation, each
proven bound is checked to be two-sided on a small box, a deliberately spoiled coefficient is refused, and each
written lemma is checked to cover the true error at sample points of its range."""

import math

import mpmath as mp
import pytest

pytest.importorskip("flint")

from flint import acb, arb, ctx  # noqa: E402

from nullius import certify as C  # noqa: E402
from nullius import published as P  # noqa: E402
from nullius import published4 as Q  # noqa: E402
from nullius.certify import D1  # noqa: E402


@pytest.fixture(autouse=True)
def _batch4_precision():
    """Every test here starts at 128-bit balls and 60-digit mpmath, and leaves both as it found them."""
    old_prec, old_dps = ctx.prec, mp.mp.dps
    ctx.prec, mp.mp.dps = 128, 60
    try:
        yield
    finally:
        ctx.prec, mp.mp.dps = old_prec, old_dps


# ====================================================================================================================
# Section `hastings`: Handbook approximations (Abramowitz and Stegun): error function, normal distribution, exponential integral, elliptic integrals, gamma, elementary functions
# ====================================================================================================================

# Batch 4, area "hastings": each exact reference is checked against an independent mpmath calculation,
# each custom enclosure against sampled true values, each proven bound is checked to be two-sided on a small box
# around its worst point, a spoiled coefficient (one printed digit changed) is refused, and each lemma's bound is
# checked to cover the true error at sample points of its range.



def as_num(b) -> float:
    return float(acb(b).real.mid())


def as_inside(b, want, rel: float = 1e-25) -> bool:
    """The ball b overlaps the mpmath value want (to a relative 1e-25 unless said otherwise)."""
    w = mp.mpf(want)
    return bool(acb(b).real.overlaps(arb(mp.nstr(w, 38), mp.nstr(abs(w) * rel + mp.mpf(10) ** -60, 5))))


def as_mp(b):
    """The midpoint of a ball as an mpmath number (40 digits)."""
    return mp.mpf(arb(acb(b).real).mid().str(40, radius=False))


def as_pt(v) -> acb:
    return acb(arb(str(v)))


def as_mp_poly(coefs, x):
    return sum(mp.mpf(c) * mp.mpf(x) ** k for k, c in enumerate(coefs))


def as_two_sided(h, box, W: float, logs=(), spoiled=None):
    """On a small box around the worst point: a bound just above the proven witness value W is proven, a bound
    just below it is refuted, and the spoiled formula is refuted at the proven bound."""
    good, bad = W * 1.002, W * 0.998
    assert C.prove_ratio(None, None, good, box, log=logs, error=h)["proven"]
    assert C.prove_ratio(None, None, bad, box, log=logs, error=h).get("refuted")
    if spoiled is not None:
        assert C.prove_ratio(None, None, good, box, log=logs, error=spoiled).get("refuted")


def as_swap(coefs, i: int, new: str):
    c = list(coefs)
    assert c[i] != new
    c[i] = new
    return tuple(c)


# ------------------------------------------------------------------ the enclosures every proof leans on

def test_as_tight_polynomial_and_ratio_enclose_sampled_values_on_wide_balls():
    coefs = Q.AS_6_1_36
    f, df = Q.as_tpoly_parts(coefs)
    for mid, rad in (("0.5", "0.5"), ("0.3", "0.01"), ("0.9", "1e-6")):
        ball = acb(arb(mid, rad))
        F, D = f(ball), df(ball)
        for k in range(11):
            x = mp.mpf(mid) - mp.mpf(rad) + 2 * mp.mpf(rad) * k / 10
            assert as_inside(F, as_mp_poly(coefs, x), 1e-30) and F.real.rad() < 20 * float(rad)
            assert as_inside(D, mp.diff(lambda t: as_mp_poly(coefs, t), x), 1e-20)
    num, den = Q.AS_5_1_56
    r = Q.as_tratio(num, den)
    for mid, rad in (("0.5", "0.4"), ("0.05", "0.01")):
        jet = r(C.D1(acb(arb(mid, rad)), 1))
        for k in range(11):
            u = mp.mpf(mid) - mp.mpf(rad) + 2 * mp.mpf(rad) * k / 10
            g = lambda t: as_mp_poly(num, t) / as_mp_poly(den, t)
            assert as_inside(jet.v, g(u), 1e-30) and as_inside(jet.d, mp.diff(g, u), 1e-20)
    # the mean-value enclosure of the derivative is much narrower than the quotient rule on plain Horner values
    wide = acb(arb("0.5", "0.01"))
    plain = Q.as_poly(num, C.D1(wide, 1)) / Q.as_poly(den, C.D1(wide, 1))
    assert float(r(C.D1(wide, 1)).d.real.rad()) < 0.2 * float(plain.d.real.rad())


def test_as_exact_references_match_mpmath():
    for x in ("0", "0.3", "2.5", "7"):
        e = {"x": as_pt(x)}
        xm = mp.mpf(x)
        assert as_inside(Q.as_erf_exact(e), mp.erf(xm)) or x == "0"
        assert as_inside(Q.as_Q_exact(e), mp.erfc(xm / mp.sqrt(2)) / 2)
        assert as_inside(Q.as_Z_exact(e), mp.npdf(xm))
    for x in ("0.001", "0.5", "1"):                                      # E1(x) + ln x, x exp(x) E1(x), Gamma(x + 1)
        e = {"x": as_pt(x)}
        xm = mp.mpf(x)
        assert as_inside(Q.as_e1_plus_log_exact(e), mp.e1(xm) + mp.log(xm), 1e-22)
        assert as_inside(Q.as_gamma1_exact(e), mp.gamma(xm + 1))
    assert as_inside(Q.as_e1_plus_log_exact({"x": acb(0)}), -mp.euler)
    for x in ("1", "33.2", "135.4", "1e5"):
        xm = mp.mpf(x)
        assert as_inside(Q.as_xexe1_exact({"x": as_pt(x)}), xm * mp.exp(xm) * mp.e1(xm), 1e-20)
    for kind, f in (("sinc", lambda s: mp.sinc(s * mp.pi / 2)), ("cos", lambda s: mp.cos(s * mp.pi / 2)),
                    ("tanx", lambda s: mp.tan(s * mp.pi / 4) / (s * mp.pi / 4)),
                    ("xcot", lambda s: (s * mp.pi / 4) * mp.cot(s * mp.pi / 4)),
                    ("expm", lambda s: mp.exp(-s * mp.log(2)))):
        for s in ("0.125", "0.5", "1"):
            assert as_inside(Q.as_series_exact(kind, arb(s)), f(mp.mpf(s)), 1e-17)
    for x in ("0.001", "0.4", "1"):
        xm = mp.mpf(x)
        assert as_inside(Q.as_atanc(as_pt(x)), mp.atan(xm) / xm)
        assert as_inside(Q.as_datanc_ball(as_pt(x)), mp.diff(lambda t: mp.atan(t) / t, xm), 1e-15)


def test_as_error_forms_match_the_formulas_as_printed():
    """The rearranged error forms (series differences, substitutions) equal 'formula as printed minus function'."""
    for cf in (Q.AS_26_2_22, Q.AS_26_2_23):                              # inverse normal: p = Q(x), then as printed
        for x in ("0", "0.36", "4.1", "30", "136.7", "1000"):
            xm = mp.mpf(x)
            p = mp.erfc(xm / mp.sqrt(2)) / 2
            t = mp.sqrt(mp.log(1 / p ** 2))
            want = t - as_mp_poly(cf[0], t) / as_mp_poly(cf[1], t) - xm
            assert as_inside(Q.as_inv_error(cf)({"x": as_pt(x)}), want, 1e-20)
    p = acb(arb("0.025"))
    xq = Q.as_inv_direct(Q.AS_26_2_23, p)                                # the printed formula at p = 0.025
    assert abs(as_num(xq) - 1.959964) < 4.5e-4
    for kind, cf in (("K", Q.AS_17_3_33), ("K", Q.AS_17_3_34), ("E", Q.AS_17_3_35), ("E", Q.AS_17_3_36)):
        for m1 in ("1e-9", "0.0015", "0.19", "0.5"):
            mm = mp.mpf(m1)
            exact = (mp.ellipk if kind == "K" else mp.ellipe)(1 - mm)
            want = as_mp_poly(cf[0], mm) + as_mp_poly(cf[1], mm) * mp.log(1 / mm) - exact
            e = {"m1": as_pt(m1)}
            assert as_inside(Q.as_ellip_error_series(kind, cf)(e), want, 1e-15)
            assert as_inside(Q.as_abs_error(Q.as_ellip_approx(cf), Q.as_ellip_exact(kind))(e), want, 1e-15)
    for cf in (Q.AS_4_1_41, Q.AS_4_1_42):                                # log10 at x = 10^(s/2)
        for s in ("-1", "-0.13", "0.7", "1"):
            x = mp.mpf(10) ** (mp.mpf(s) / 2)
            want = as_mp_poly(cf, (x - 1) / (x + 1)) - mp.log10(x)
            assert as_inside(Q.as_log10_error(cf)({"s": as_pt(s)}), want, 1e-20)
    for cf in (Q.AS_4_4_45, Q.AS_4_4_46):                                # arcsin at x = 1 - u^2
        for u in ("0.2", "0.75", "1"):
            x = 1 - mp.mpf(u) ** 2
            want = mp.pi / 2 - mp.sqrt(1 - x) * as_mp_poly(cf, x) - mp.asin(x)
            assert as_inside(Q.as_asin_error(cf)({"u": as_pt(u)}), want, 1e-20)
    for kind, cf, f, top in (("cos", Q.AS_4_3_98, mp.cos, mp.pi / 2),
                             ("tanx", Q.AS_4_3_101, lambda x: mp.tan(x) / x, mp.pi / 4),
                             ("xcot", Q.AS_4_3_103, lambda x: x * mp.cot(x), mp.pi / 4),
                             ("sinc", Q.AS_4_3_97, mp.sinc, mp.pi / 2), ("expm", Q.AS_4_2_45, lambda x: mp.exp(-x),
                                                                         mp.log(2))):
        for s in ("0.3", "0.87", "1"):
            x = mp.mpf(s) * top
            want = as_mp_poly(cf, x if kind == "expm" else x * x) - f(x)
            assert as_inside(Q.as_series_abs_error(kind, cf)({"s": as_pt(s)}), want, 1e-8)
            assert abs(as_num(Q.as_series_abs_error(kind, cf)({"s": as_pt(s)})) - float(want)) < 1e-17


def test_as_mills_ratio_and_its_monotone_enclosures():
    for x in ("0", "0.5", "3.9", "4.1", "50", "1e5"):
        xm = mp.mpf(x)
        R = mp.sqrt(mp.pi / 2) * mp.exp(xm ** 2 / 2) * mp.erfc(xm / mp.sqrt(2))
        assert as_inside(Q.as_mills_point(as_pt(x)), R, 1e-22)
        assert as_inside(Q.as_M_ball(as_pt(x)), mp.log(2 * mp.pi) - 2 * mp.log(R), 1e-22)
        assert as_inside(Q.as_dM_ball(as_pt(x)), 2 * (1 / R - xm), 1e-20 * max(1.0, float(xm) ** 2))
    vals = [as_num(1 / Q.as_mills_point(as_pt(x)) - as_pt(x)) for x in (0, 0.5, 1, 2, 5, 20, 100, 1e4)]
    assert all(a > b > 0 for a, b in zip(vals, vals[1:]))               # lam(x) - x decreases (Birnbaum, Sampford)
    wide = acb(arb("10", "1"))                                           # wide-ball enclosures hold the end values
    for x in ("9", "10", "11"):
        assert Q.as_M_ball(wide).real.overlaps(Q.as_M_ball(as_pt(x)).real)
        assert Q.as_dM_ball(wide).real.overlaps(Q.as_dM_ball(as_pt(x)).real)
    fs = [as_num(Q.as_dxexe1_ball(as_pt(x))) for x in (0.5, 1, 3, 10, 100, 1e4)]
    assert all(a > b > 0 for a, b in zip(fs, fs[1:]))                   # F' > 0 and decreasing


def test_as_series_remainders_cover_the_omitted_terms():
    for kind in ("sinc", "cos", "expm", "tanx", "xcot"):
        N = 12
        Y = arb(Q.AS_SERIES_Y[kind])
        jet = Q.as_series_tail(kind, N)(C.D1(acb(0), 1))                # the bound is the same at every |v| <= Y
        more = sum((abs(Q.as_series_term(kind, n)) * Y ** n for n in range(N + 1, N + 60)), arb(0))
        dmore = sum((n * abs(Q.as_series_term(kind, n)) * Y ** (n - 1) for n in range(N + 1, N + 60)), arb(0))
        assert float(more.upper()) <= float(abs(jet.v.real).upper()) * (1 + 1e-12) < 4 * float(more.upper())
        assert float(dmore.upper()) <= float(abs(jet.d.real).upper()) * (1 + 1e-12)
    N = 12                                                               # the elliptic expansions about m = 1
    for kind, f in (("K", mp.ellipk), ("E", mp.ellipe)):
        P, S, w = Q.as_ellip_series(kind, N)
        for m1 in ("0.01", "0.3", "0.5"):
            mm = mp.mpf(m1)
            part = sum(as_mp(P[j]) * mm ** j for j in range(N + 1)) \
                + mp.log(1 / mm) * sum(as_mp(S[j]) * mm ** j for j in range(N + 1))
            tail = f(1 - mm) - part
            T = Q.as_ellip_tail(w, N)(as_pt(m1))
            assert 0 < tail <= mp.mpf(as_num(arb(T.real.upper()))) * (1 + mp.mpf(10) ** -12)


# ------------------------------------------------------------------ two-sided bounds and spoiled coefficients

def test_as_erf_bounds_two_sided_and_spoiled_coefficient_refused():
    ex = Q.as_erf_exact
    h = Q.as_abs_error(Q.as_erf_t(Q.AS_7_1_26), ex)
    bad = Q.as_abs_error(Q.as_erf_t(as_swap(Q.AS_7_1_26, 1, "0.254839592")), ex)       # a1: .25482... -> .25483...
    as_two_sided(h, {"x": (0.03, 0.06)}, 1.39375e-07, spoiled=bad)
    h = Q.as_abs_error(Q.as_erf_t(Q.AS_7_1_25), ex)
    bad = Q.as_abs_error(Q.as_erf_t(as_swap(Q.AS_7_1_25, 0, "0.48047")), ex)           # p: .47047 -> .48047
    as_two_sided(h, {"x": (1.5, 1.75)}, 2.18036e-05, spoiled=bad)
    h = Q.as_abs_error(Q.as_erf_pow(Q.AS_7_1_27, 4), ex)
    bad = Q.as_abs_error(Q.as_erf_pow(as_swap(Q.AS_7_1_27, 0, "0.288393"), 4), ex)     # a1: .278393 -> .288393
    as_two_sided(h, {"x": (0.65, 0.85)}, 0.000465879, spoiled=bad)
    h = Q.as_abs_error(Q.as_erf_pow(Q.AS_7_1_28, 16), ex)
    bad = Q.as_abs_error(Q.as_erf_pow(as_swap(Q.AS_7_1_28, 1, "4.32820123e-2"), 16), ex)  # a2: .0422... -> .0432...
    as_two_sided(h, {"x": (0.9, 1.05)}, 2.60203e-07, spoiled=bad)


def test_as_normal_bounds_two_sided_and_spoiled_coefficient_refused():
    ex = Q.as_Q_exact
    h = Q.as_abs_error(Q.as_q_t(Q.AS_26_2_16), ex)                       # the printed 1e-5 is exceeded here
    bad = Q.as_abs_error(Q.as_q_t(as_swap(Q.AS_26_2_16, 1, "0.4461836")), ex)             # a1: .436... -> .446...
    as_two_sided(h, {"x": (0.4, 0.65)}, 1.15257e-05, spoiled=bad)
    assert C.prove_ratio(None, None, 1e-5, {"x": (0.4, 0.65)}, error=h).get("refuted")
    h = Q.as_abs_error(Q.as_q_t(Q.AS_26_2_17), ex)
    bad = Q.as_abs_error(Q.as_q_t(as_swap(Q.AS_26_2_17, 0, "0.2416419")), ex)          # p: .231... -> .241...
    as_two_sided(h, {"x": (0.65, 0.78)}, 7.45168e-08, spoiled=bad)
    h = Q.as_abs_error(Q.as_q_pow(Q.AS_26_2_18, 4), ex)
    bad = Q.as_abs_error(Q.as_q_pow(as_swap(Q.AS_26_2_18, 3, "0.029527"), 4), ex)      # c4: .019527 -> .029527
    as_two_sided(h, {"x": (1.7, 1.95)}, 0.000232986, spoiled=bad)
    h = Q.as_abs_error(Q.as_q_pow(Q.AS_26_2_19, 16), ex)
    bad = Q.as_abs_error(Q.as_q_pow(as_swap(Q.AS_26_2_19, 0, "0.0598673470"), 16), ex)
    as_two_sided(h, {"x": (2.7, 2.82)}, 1.30206e-07, spoiled=bad)
    h = Q.as_abs_error(Q.as_z_rat(Q.AS_26_2_21), Q.as_Z_exact)
    bad = Q.as_abs_error(Q.as_z_rat(as_swap(Q.AS_26_2_21, 4, "-0.0302490")), Q.as_Z_exact)
    as_two_sided(h, {"x": (2.5, 2.75)}, 0.000221983, spoiled=bad)
    h = Q.as_abs_error(Q.as_z_rat(Q.AS_26_2_20), Q.as_Z_exact)
    bad = Q.as_abs_error(Q.as_z_rat(as_swap(Q.AS_26_2_20, 0, "2.590895")), Q.as_Z_exact)       # a0: 2.49 -> 2.59
    as_two_sided(h, {"x": (2.9, 3.2)}, 0.00253883)
    assert C.prove_ratio(None, None, 0.00254, {"x": (0, 0.5)}, error=h)["proven"]             # a0 matters near x = 0
    assert C.prove_ratio(None, None, 0.00254, {"x": (0, 0.5)}, error=bad).get("refuted")


def test_as_inverse_normal_two_sided_and_spoiled_coefficient_refused():
    h = Q.as_inv_error(Q.AS_26_2_23)
    bad = Q.as_inv_error((as_swap(Q.AS_26_2_23[0], 2, "0.011328"), Q.AS_26_2_23[1]))   # c2: .010328 -> .011328
    as_two_sided(h, {"x": (120, 155)}, 0.000444728, logs=["x"], spoiled=bad)
    as_two_sided(h, {"x": (0.3, 0.43)}, 0.000444296)                                   # the worst point for p >= 1e-300
    h = Q.as_inv_error(Q.AS_26_2_22)
    bad = Q.as_inv_error((as_swap(Q.AS_26_2_22[0], 1, "0.37061"), Q.AS_26_2_22[1]))    # a1: .27061 -> .37061
    as_two_sided(h, {"x": (230, 290)}, 0.00282326, logs=["x"], spoiled=bad)


def test_as_e1_bounds_two_sided_and_spoiled_coefficient_refused():
    h = Q.as_abs_error(Q.as_e1_poly(), Q.as_e1_plus_log_exact)           # the printed 2e-7 is exceeded here
    bad = Q.as_abs_error(Q.as_e1_poly(as_swap(Q.AS_5_1_53, 1, "0.99989193")), Q.as_e1_plus_log_exact)
    as_two_sided(h, {"x": (0.05, 0.09)}, 2.28977e-07, spoiled=bad)
    assert C.prove_ratio(None, None, 2e-7, {"x": (0.05, 0.09)}, error=h).get("refuted")
    ex = Q.as_xexe1_exact
    h = Q.as_abs_error(Q.as_e1_rat(Q.AS_5_1_54), ex)
    bad = Q.as_abs_error(Q.as_e1_rat((as_swap(Q.AS_5_1_54[0], 1, "2.344733"), Q.AS_5_1_54[1])), ex)
    as_two_sided(h, {"x": (30, 37)}, 4.95939e-05, logs=["x"], spoiled=bad)
    h = Q.as_abs_error(Q.as_e1_rat(Q.AS_5_1_55), ex)
    bad = Q.as_abs_error(Q.as_e1_rat((Q.AS_5_1_55[0], as_swap(Q.AS_5_1_55[1], 1, "5.03647"))), ex)
    as_two_sided(h, {"x": (28.5, 30)}, 9.59288e-08, logs=["x"], spoiled=bad)
    h = Q.as_abs_error(Q.as_e1_rat(Q.AS_5_1_56), ex)
    bad = Q.as_abs_error(Q.as_e1_rat((as_swap(Q.AS_5_1_56[0], 1, "8.5743287401"), Q.AS_5_1_56[1])), ex)
    as_two_sided(h, {"x": (132, 139)}, 1.96694e-08, logs=["x"], spoiled=bad)


def test_as_elliptic_bounds_two_sided_and_spoiled_coefficient_refused():
    for kind, cf, box, W, i, new in (("K", Q.AS_17_3_33, (0.13, 0.16), 2.99312e-05, 1, "0.1129723"),
                                     ("K", Q.AS_17_3_34, (0.0014, 0.0017), 1.34707e-08, 1, "0.09766344259"),
                                     ("E", Q.AS_17_3_35, (0.13, 0.16), 3.9174e-05, 1, "0.4640151"),
                                     ("E", Q.AS_17_3_36, (0.185, 0.195), 1.57093e-08, 2, "0.06261601220")):
        h = Q.as_ellip_error_series(kind, cf)
        bad = Q.as_ellip_error_series(kind, (as_swap(cf[0], i, new), cf[1]))
        as_two_sided(h, {"m1": box}, W, logs=["m1"], spoiled=bad)
    # the hypergeometric form on the other half of the range, at its own worst point
    h = Q.as_abs_error(Q.as_ellip_approx(Q.AS_17_3_33), Q.as_ellip_exact("K"))
    as_two_sided(h, {"m1": (0.84, 0.89)}, 2.98701e-05)
    h = Q.as_abs_error(Q.as_ellip_approx(Q.AS_17_3_35), Q.as_ellip_exact("E"))
    as_two_sided(h, {"m1": (0.84, 0.89)}, 3.90737e-05)


def test_as_gamma_bounds_two_sided_and_spoiled_coefficient_refused():
    ex = Q.as_gamma1_exact
    h = Q.as_abs_error(Q.as_gamma1_poly(Q.AS_6_1_35), ex)
    bad = Q.as_abs_error(Q.as_gamma1_poly(as_swap(Q.AS_6_1_35, 2, "0.9522363")), ex)
    as_two_sided(h, {"x": (0.42, 0.52)}, 4.61727e-05, spoiled=bad)
    h = Q.as_abs_error(Q.as_gamma1_poly(Q.AS_6_1_36), ex)
    bad = Q.as_abs_error(Q.as_gamma1_poly(as_swap(Q.AS_6_1_36, 1, "-0.577291652")), ex)
    as_two_sided(h, {"x": (0.09, 0.115)}, 2.16929e-07, spoiled=bad)


def test_as_logarithm_bounds_two_sided_and_spoiled_coefficient_refused():
    h = Q.as_log10_error(Q.AS_4_1_42)                                    # the printed 1e-7 is exceeded here
    as_two_sided(h, {"s": (-0.16, -0.1)}, 1.33321e-07, spoiled=Q.as_log10_error(as_swap(Q.AS_4_1_42, 1, "0.868691718")))
    assert C.prove_ratio(None, None, 1e-7, {"s": (-0.16, -0.1)}, error=h).get("refuted")
    h = Q.as_log10_error(Q.AS_4_1_41)                                    # worst at the end x = 1/sqrt(10)
    as_two_sided(h, {"s": (-1, -0.9)}, 0.000602991, spoiled=Q.as_log10_error(as_swap(Q.AS_4_1_41, 1, "0.87304")))
    h = Q.as_ln1p_error(Q.AS_4_1_43)
    as_two_sided(h, {"x": (0.19, 0.25)}, 9.93905e-06, spoiled=Q.as_ln1p_error(as_swap(Q.AS_4_1_43, 2, "-0.49290896")))
    h = Q.as_ln1p_error(Q.AS_4_1_44)
    as_two_sided(h, {"x": (0.22, 0.24)}, 3.22389e-08,
                 spoiled=Q.as_ln1p_error(as_swap(Q.AS_4_1_44, 1, "0.9999974239")))


def test_as_exponential_bounds_two_sided_and_spoiled_coefficient_refused():
    for cf, box, W, i, new in ((Q.AS_4_2_43, (0.15, 0.3), 0.00228852, 1, "-0.8664"),
                               (Q.AS_4_2_44, (0.05, 0.11), 3.1517e-06, 1, "-0.9988684"),
                               (Q.AS_4_2_45, (0.86, 0.91), 6.66538e-11, 3, "-0.1666654019")):
        as_two_sided(Q.as_series_abs_error("expm", cf), {"s": box}, W,
                     spoiled=Q.as_series_abs_error("expm", as_swap(cf, i, new)))
    h = Q.as_pow10_error(Q.AS_4_2_46)                                    # worst at the end x = 1
    as_two_sided(h, {"x": (0.97, 1)}, 0.000720102, spoiled=Q.as_pow10_error(as_swap(Q.AS_4_2_46, 1, "1.1599196")))
    h = Q.as_pow10_error(Q.AS_4_2_47)
    as_two_sided(h, {"x": (0.995, 1)}, 4.95743e-08,
                 spoiled=Q.as_pow10_error(as_swap(Q.AS_4_2_47, 1, "1.15129287603")))


def test_as_circular_bounds_two_sided_and_spoiled_coefficient_refused():
    for kind, cf, box, W, i, new in (("sinc", Q.AS_4_3_96, (0.4, 0.55), 0.000153119, 1, "-0.16705"),
                                     ("sinc", Q.AS_4_3_97, (0.95, 1), 1.48198e-09, 1, "-0.1666666764"),
                                     ("cos", Q.AS_4_3_98, (0.8, 0.95), 0.00118794, 1, "-0.50670"),
                                     ("cos", Q.AS_4_3_99, (0.95, 1), 2.30817e-09, 2, "4.16666518e-2"),
                                     ("tanx", Q.AS_4_3_100, (0.85, 0.93), 0.00114305, 2, "0.30330"),
                                     ("tanx", Q.AS_4_3_101, (0.97, 0.99), 2.45191e-08, 1, "0.3333324036"),
                                     ("xcot", Q.AS_4_3_102, (0.42, 0.52), 2.91125e-05, 1, "-0.333867"),
                                     ("xcot", Q.AS_4_3_103, (0.5, 0.56), 3.55489e-10, 2, "-0.0222230287")):
        h = Q.as_series_abs_error(kind, cf)
        as_two_sided(h, {"s": box}, W, spoiled=Q.as_series_abs_error(kind, as_swap(cf, i, new)))
    h = Q.as_series_abs_error("cos", Q.AS_4_3_98)                        # the printed 9e-4 is exceeded here
    assert C.prove_ratio(None, None, 9e-4, {"s": (0.8, 0.95)}, error=h).get("refuted")


def test_as_inverse_circular_bounds_two_sided_and_spoiled_coefficient_refused():
    h = Q.as_asin_error(Q.AS_4_4_45)                                     # worst at x = 0 (u = 1): pi/2 - a0
    as_two_sided(h, {"u": (0.97, 1)}, 6.75268e-05, spoiled=Q.as_asin_error(as_swap(Q.AS_4_4_45, 0, "1.5717288")))
    assert C.prove_ratio(None, None, 5e-5, {"u": (0.97, 1)}, error=h).get("refuted")
    assert abs(as_num(h({"u": acb(1)})) - float(mp.pi / 2 - mp.mpf("1.5707288"))) < 1e-18
    h = Q.as_asin_error(Q.AS_4_4_46)
    as_two_sided(h, {"u": (0.995, 1)}, 2.17949e-08, spoiled=Q.as_asin_error(as_swap(Q.AS_4_4_46, 0, "1.5707964050")))
    h = Q.as_atan_poly_error(Q.AS_4_4_47)
    as_two_sided(h, {"x": (-0.45, -0.35)}, 1.14914e-05,
                 spoiled=Q.as_atan_poly_error(as_swap(Q.AS_4_4_47, 3, "-0.3312995")))
    as_two_sided(Q.as_atan_rat_error(), {"x": (-0.75, -0.6)}, 0.0048829, spoiled=Q.as_atan_rat_error("0.38"))
    h = Q.as_atanc_error(Q.AS_4_4_49)
    as_two_sided(h, {"x": (0.14, 0.155)}, 1.73516e-08, spoiled=Q.as_atanc_error(as_swap(Q.AS_4_4_49, 1, "-0.3334314528")))


# ------------------------------------------------------------------ the lemmas cover the true errors

def test_as_tail_lemmas_cover_the_true_errors():
    for cf, lem, f in ((Q.AS_7_1_26, Q.as_erf_t_tail(6, Q.AS_7_1_26), Q.as_erf_t(Q.AS_7_1_26)),
                       (Q.AS_7_1_27, Q.as_erf_pow_tail(6, Q.AS_7_1_27, 4), Q.as_erf_pow(Q.AS_7_1_27, 4)),
                       (Q.AS_7_1_28, Q.as_erf_pow_tail(6, Q.AS_7_1_28, 16), Q.as_erf_pow(Q.AS_7_1_28, 16))):
        for x in ("6", "6.5", "9", "40"):
            assert abs(as_mp(f({"x": as_pt(x)})) - mp.erf(mp.mpf(x))) <= lem["bound"]
        assert lem["bound"] < 1e-8
    for lem, f in ((Q.as_q_t_tail(8, Q.AS_26_2_17), Q.as_q_t(Q.AS_26_2_17)),
                   (Q.as_q_pow_tail(8, Q.AS_26_2_18, 4), Q.as_q_pow(Q.AS_26_2_18, 4)),
                   (Q.as_q_pow_tail(8, Q.AS_26_2_19, 16), Q.as_q_pow(Q.AS_26_2_19, 16))):
        for x in ("8", "9", "30"):
            err = as_mp(f({"x": as_pt(x)})) - mp.erfc(mp.mpf(x) / mp.sqrt(2)) / 2
            assert abs(err) <= lem["bound"] < 1e-8
    for cf in (Q.AS_26_2_20, Q.AS_26_2_21):
        lem = Q.as_z_rat_tail(10, cf)
        for x in ("10", "12", "100"):
            err = 1 / as_mp_poly(cf, mp.mpf(x) ** 2) - mp.npdf(mp.mpf(x))
            assert abs(err) <= lem["bound"] < 1e-5
        with pytest.raises(ValueError):                                  # the pairing fails where the lemma does not hold
            Q.as_z_rat_tail(0.1, Q.AS_26_2_20)
    for cf in (Q.AS_26_2_22, Q.AS_26_2_23):                              # x_p >= 1e7: p is far below any float
        lem = Q.as_inv_tail(1e7, cf)
        for x in ("1e7", "3e8", "1e12"):
            xm = mp.mpf(x)
            lnq = -xm ** 2 / 2 - mp.log(xm * mp.sqrt(2 * mp.pi)) + mp.log(1 - 1 / xm ** 2 + 3 / xm ** 4)   # asymptotic
            t = mp.sqrt(-2 * lnq)
            err = t - as_mp_poly(cf[0], t) / as_mp_poly(cf[1], t) - xm
            assert abs(err) <= lem["bound"] < 2e-6
            assert abs(as_num(Q.as_inv_error(cf)({"x": as_pt(x)}))) <= lem["bound"]
    for cf, X in ((Q.AS_5_1_54, 1e5), (Q.AS_5_1_55, 1e5), (Q.AS_5_1_56, 1e6)):
        lem = Q.as_e1_rat_tail(X, cf)
        for x in (X, 3 * X, 1e9):
            xm = mp.mpf(x)
            err = as_mp_poly(cf[0], 1 / xm) / as_mp_poly(cf[1], 1 / xm) - xm * mp.exp(xm) * mp.e1(xm)
            assert abs(err) <= lem["bound"]
    for kind, cf in (("K", Q.AS_17_3_33), ("K", Q.AS_17_3_34), ("E", Q.AS_17_3_35), ("E", Q.AS_17_3_36)):
        lem = Q.as_ellip_small_lemma(kind, cf, 1e-9)
        for m1 in ("1e-9", "1e-12", "1e-30"):
            with mp.workdps(100):                                        # 1 - m1 must keep m1 to many digits
                mm = mp.mpf(m1)
                exact = (mp.ellipk if kind == "K" else mp.ellipe)(1 - mm)
                err = as_mp_poly(cf[0], mm) + as_mp_poly(cf[1], mm) * mp.log(1 / mm) - exact
                assert abs(err) <= lem["bound"] < 4e-8
    with pytest.raises(ValueError):                                      # a spoiled b0 makes the error unbounded at m = 1
        Q.as_ellip_small_lemma("K", (Q.AS_17_3_33[0], as_swap(Q.AS_17_3_33[1], 0, "0.51")), 1e-9)


# ====================================================================================================================
# Section `bessel`: Handbook approximations (Abramowitz and Stegun): Bessel and Kelvin functions
# ====================================================================================================================

# Tests of the batch-4 `bessel` section (Abramowitz and Stegun 9.4.1-9.4.6, 9.8.1-9.8.8, 9.11.1-9.11.8).
# mpmath values are MEASURED references (independent of Arb); everything named proven/refuted is ball arithmetic.



BS_PREC = 192

# number -> (witness x of the prove script, the proven bound B of the prove script)
BS_T_SMALL = {"9.4.1": (2.9011563, 4.878e-08), "9.4.2": (2.8205241, 1.307e-08), "9.4.4": (2.9029105, 1.207e-08),
              "9.4.5": (2.9244139, 1.014e-07), "9.8.1": (3.6372965, 1.505e-07), "9.8.3": (3.6565803, 7.885e-09),
              "9.8.5": (1.7720700, 9.763e-09), "9.8.7": (1.9129313, 7.812e-09), "9.11.1": (8.0, 7.307e-10),
              "9.11.2": (8.0, 5.122e-09), "9.11.3": (8.0, 9.711e-09), "9.11.4": (7.5713629, 2.694e-09),
              "9.11.5": (8.0, 2.091e-08), "9.11.6": (8.0, 6.639e-08), "9.11.7": (8.0, 7.35e-08),
              "9.11.8": (8.0, 6.309e-08)}
BS_T_LARGE = {"9.4.3f": (63.0012917, 1.558e-08), "9.4.3t": (56.0957199, 6.319e-08),
              "9.4.6f": (60.8758532, 3.044e-08), "9.4.6t": (55.9101578, 8.626e-08), "9.8.2": (99.0014515, 1.89e-07),
              "9.8.4": (98.6838853, 2.176e-07), "9.8.6": (38.8093716, 1.824e-07), "9.8.8": (38.9154737, 2.112e-07)}


def bs_t_prec(f):
    """Run f at the working precision of the proofs."""
    old = ctx.prec
    ctx.prec = BS_PREC
    try:
        return f()
    finally:
        ctx.prec = old


def bs_t_spoil(coefs):
    """One printed digit changed: the third digit from the end of the first coefficient (after the leading one)
    that is printed with at least seven decimals."""
    out = list(coefs)
    for k in range(1, len(out)):
        c = out[k]
        if "." in c and len(c.split(".")[1]) >= 7:
            i = len(c) - 3
            out[k] = c[:i] + str((int(c[i]) + 1) % 10) + c[i + 1:]
            return tuple(out)
    raise AssertionError("no coefficient to spoil")


def bs_t_mp_small(number, x):
    """MEASURED (mpmath, 30 digits): the exact quantity of a small-range formula."""
    key = Q.BS_SMALL[number][2]
    x = mp.mpf(x)
    lg = mp.log(x / 2)
    ber, bei, ker, kei = (lambda t: mp.ber(0, t)), (lambda t: mp.bei(0, t)), (lambda t: mp.ker(0, t)), \
        (lambda t: mp.kei(0, t))
    d = mp.diff
    return {"j0": lambda: mp.besselj(0, x), "j1x": lambda: mp.besselj(1, x) / x, "i0": lambda: mp.besseli(0, x),
            "i1x": lambda: mp.besseli(1, x) / x,
            "y0": lambda: mp.bessely(0, x) - 2 / mp.pi * lg * mp.besselj(0, x),
            "y1": lambda: x * mp.bessely(1, x) - 2 / mp.pi * x * lg * mp.besselj(1, x),
            "k0": lambda: mp.besselk(0, x) + lg * mp.besseli(0, x),
            "k1": lambda: x * mp.besselk(1, x) - x * lg * mp.besseli(1, x),
            "ber": lambda: ber(x), "bei": lambda: bei(x),
            "ker": lambda: ker(x) + lg * ber(x) - mp.pi / 4 * bei(x),
            "kei": lambda: kei(x) + lg * bei(x) + mp.pi / 4 * ber(x),
            "ber'": lambda: d(ber, x), "bei'": lambda: d(bei, x),
            "ker'": lambda: d(ker, x) + lg * d(ber, x) + ber(x) / x - mp.pi / 4 * d(bei, x),
            "kei'": lambda: d(kei, x) + lg * d(bei, x) + bei(x) / x + mp.pi / 4 * d(ber, x)}[key]()


def bs_t_mp_large(number, x):
    """MEASURED (mpmath, 30 digits): the exact quantity of a large-range formula."""
    kind = Q.BS_LARGE[number][2]
    nu = int(kind[-1])
    x = mp.mpf(x)
    if kind[0] == "k":
        return mp.sqrt(x) * mp.exp(x) * mp.besselk(nu, x)
    if kind[0] == "i":
        return mp.sqrt(x) * mp.exp(-x) * mp.besseli(nu, x)
    j, y = mp.besselj(nu, x), mp.bessely(nu, x)
    if kind[0] == "f":
        return mp.sqrt(x * (j * j + y * y))
    a, t = mp.atan2(y, j), x - (2 * nu + 1) * mp.pi / 4          # the branch next to x - (nu/2 + 1/4) pi
    return a + 2 * mp.pi * mp.nint((t - a) / (2 * mp.pi))


def test_bs_exact_small():
    """(a) The power series of each entire function agrees with Arb's Bessel functions (balls overlap) and with
    mpmath."""
    mp.mp.dps = 30

    def go():
        for number, spec in Q.BS_SMALL.items():
            h = Q.bs_small_error(number)
            for xs in ("0.0625", "0.75", "1.9375", "2.875", "3.6875", "7.5"):
                if float(xs) > spec[3]:
                    continue
                x = arb(xs)
                direct = Q.bs_small_exact(number, x)
                series = Q.bs_small_approx(number, x) - h({"x": acb(x)}).real
                assert series.overlaps(direct), (number, xs)
                assert series.rad() < 1e-30 and direct.rad() < 1e-30, (number, xs)
                ref = bs_t_mp_small(number, xs)
                tol = 1e-10 if number in ("9.11.5", "9.11.6", "9.11.7", "9.11.8") else 1e-22
                assert abs(mp.mpf(series.mid().str(40, radius=False)) - ref) < tol * (1 + abs(ref)), (number, xs)
    bs_t_prec(go)


def test_bs_exact_large():
    """(a) The exact quantities of the large-range formulas (f, theta, scaled I and K) agree with mpmath, and the
    error callable equals printed expression minus exact quantity."""
    mp.mp.dps = 30

    def go():
        for number in Q.BS_LARGE:
            h = Q.bs_large_error(number)
            for xs in ("3.75", "9.5", "41.25", "97", "640"):
                x = arb(xs)
                ex = Q.bs_large_exact(number, x)
                ref = bs_t_mp_large(number, xs)
                assert abs(mp.mpf(ex.mid().str(40, radius=False)) - ref) < 1e-22 * (1 + abs(ref)), (number, xs)
                assert ex.rad() < 1e-30, (number, xs)
                assert h({"x": acb(x)}).real.overlaps(Q.bs_large_approx(number, x) - ex), (number, xs)
    bs_t_prec(go)


def test_bs_theta_branch():
    """The phase is continuous and sits in its proven window; K1 from the Wronskian equals Arb's own K1."""
    def go():
        for nu in (0, 1):
            prev = None
            for i in range(60):
                x = arb(1) + arb(i) / 4
                th = Q.bs_theta_point(nu, x)
                d = th - (x - (2 * nu + 1) * arb.pi() / 4)
                assert (d <= 0 and d >= -1 / (7 * x)) if nu == 0 else (d >= 0 and d <= 3 / (8 * x))
                if prev is not None:
                    assert th > prev and th - prev < 1          # increasing, no jump of 2 pi
                prev = th
        for xs in ("2", "7.5", "20"):
            x = arb(xs)
            assert Q.bs_bessel("k", 1, x).overlaps(x.bessel_k(1) * x.exp())
    bs_t_prec(go)


def test_bs_taylor_encloses():
    """bs_taylor: the enclosure of h and of h' on a wide ball contains the values at points of the ball."""
    def go():
        cases = [(Q.bs_small_error(n), arb(m, r)) for n, m, r in
                 (("9.4.1", 1.5, 0.5), ("9.4.2", 0.25, 0.25), ("9.8.5", 1.0, 0.75), ("9.11.3", 6.0, 1.0),
                  ("9.11.8", 7.0, 0.5))]
        cases += [(Q.bs_large_error(n), arb(m, r)) for n, m, r in
                  (("9.4.3f", 5.0, 0.5), ("9.4.3t", 60.0, 4.0), ("9.4.6t", 4.0, 0.5), ("9.8.2", 100.0, 8.0),
                   ("9.8.4", 6.0, 0.6), ("9.8.6", 40.0, 3.0), ("9.8.8", 3.0, 0.4))]
        for h, B in cases:
            wide = h({"x": C.D1(acb(B), 1)})
            assert wide.v.real.rad() < 1e-6            # the enclosure is not vacuous
            lo, hi = arb(B.lower()), arb(B.upper())
            for i in range(9):
                p = lo + (hi - lo) * i / 8
                p = arb(p.mid())
                if not (p >= lo and p <= hi):
                    continue
                pt = h({"x": C.D1(acb(p), 1)})
                assert wide.v.real.contains(pt.v.real), (B, i)
                assert wide.d.real.contains(pt.d.real), (B, i)
    bs_t_prec(go)


def test_bs_entire_tail():
    """(d) bs_entire_tail covers the terms 41..90 of every series (and of its derivative) at the end of the range."""
    def go():
        for number, (_, _, key, end, _, _, odd) in Q.BS_SMALL.items():
            x = arb(repr(end + 0.01))
            y = x * x / 4
            e = Q.bs_entire_coeffs(key, 90)
            t0, t1 = Q.bs_entire_tail(end + 0.01, Q.BS_TERMS, odd)
            s0 = sum((abs(e[j]) * y ** j for j in range(Q.BS_TERMS + 1, 91)), arb(0))
            s1 = sum((abs(e[j]) * j * y ** (j - 1) * x / 2 for j in range(Q.BS_TERMS + 1, 91)), arb(0))
            if odd:
                s0, s1 = x * s0, s0 + x * s1
            assert s0 < t0 and s1 < t1 and t0 < 1e-30 and t1 < 1e-30, number
    bs_t_prec(go)


def test_bs_two_sided_small():
    """(b) Near each worst point the proven bound is proven and a slightly smaller bound is refuted."""
    for number, (w, B) in BS_T_SMALL.items():
        end = Q.BS_SMALL[number][3]
        h = Q.bs_small_error(number)
        box = {"x": (w - 0.02, min(w + 0.02, end))}
        W = C.error_at(None, None, {"x": w}, error=h, prec=BS_PREC)
        assert 0.998 * B < W <= B, number
        assert C.prove_ratio(None, None, B, box, error=h, prec=BS_PREC)["proven"], number
        r = C.prove_ratio(None, None, 0.999 * W, box, error=h, prec=BS_PREC)
        assert r.get("refuted"), number


def test_bs_two_sided_large():
    """(b) The same for the large-range formulas (log scale)."""
    for number, (w, B) in BS_T_LARGE.items():
        h = Q.bs_large_error(number)
        box = {"x": (w / 1.02, w * 1.02)}
        W = C.error_at(None, None, {"x": w}, log=["x"], error=h, prec=BS_PREC)
        assert 0.998 * B < W <= B, number
        assert C.prove_ratio(None, None, B, box, log=["x"], error=h, prec=BS_PREC)["proven"], number
        r = C.prove_ratio(None, None, 0.999 * W, box, log=["x"], error=h, prec=BS_PREC)
        assert r.get("refuted"), number


def test_bs_spoiled_small():
    """(c) One changed digit in a printed coefficient is refuted at the proven bound, over the whole range."""
    for number, (w, B) in BS_T_SMALL.items():
        coefs, _, _, end = Q.BS_SMALL[number][:4]
        h = Q.bs_small_error(number, coefs=bs_t_spoil(coefs))
        r = C.prove_ratio(None, None, B, {"x": (0, end)}, error=h, prec=BS_PREC)
        assert r.get("refuted") and not r["proven"], number


def test_bs_spoiled_large():
    """(c) The same for the large-range formulas."""
    for number, (w, B) in BS_T_LARGE.items():
        coefs, _, _, start = Q.BS_LARGE[number]
        bad = bs_t_spoil(coefs)
        h = Q.bs_large_error(number, coefs=bad)
        r = C.prove_ratio(None, None, B, {"x": (start, Q.BS_X_LEMMA)}, log=["x"], error=h, prec=BS_PREC)
        assert r.get("refuted") and not r["proven"], number


def test_bs_lemmas():
    """(d) Each lemma's bound covers the true error at sample points of its range, sits below the proven bound of
    the box part, and shrinks as its range moves out."""
    def go():
        for number, (w, B) in BS_T_LARGE.items():
            lem = Q.bs_tail(number)
            assert lem["range"] == "x >= 1000" and 0 < lem["bound"] < B, number
            assert Q.bs_tail(number, 5000.0)["bound"] < lem["bound"], number
            for xs in ("1000", "1777.5", "12345", "1000000"):
                x = arb(xs)
                err = abs(Q.bs_large_approx(number, x) - Q.bs_large_exact(number, x))
                assert err.rad() < 1e-20 and err < lem["bound"], (number, xs)
    bs_t_prec(go)


def test_bs_dlmf_remainders():
    """(d) The cited remainder bounds themselves hold at sample points (a numerical check of the citations):
    DLMF 10.40(ii) for K, 10.40(iii) with 10.34.3 for I, 10.18(iii) for J^2 + Y^2."""
    def go():
        ell = 4
        chi = arb.pi().sqrt() * arb(3).gamma() / arb("2.5").gamma()
        for nu in (0, 1):
            a = [Q.bs_hankel_a(nu, k) for k in range(ell + 1)]
            for xs in ("2", "3.75", "11", "60", "1000"):
                x = arb(xs)
                k = x.sqrt() * Q.bs_bessel("k", nu, x) / (arb.pi() / 2).sqrt()
                rk = k - sum((a[j] / x ** j for j in range(ell)), arb(0))
                assert abs(rk) < abs(a[ell]) / x ** ell, ("K", nu, xs)
                assert (rk > 0) == bool(a[ell] > 0), ("K sign", nu, xs)
                i = x.sqrt() * Q.bs_bessel("i", nu, x) * (2 * arb.pi()).sqrt()
                ri = i - sum(((-1) ** j * a[j] / x ** j for j in range(ell)), arb(0))
                bound = 2 * chi * abs(a[ell]) / x ** ell * (abs(arb(nu * nu) - arb("0.25")) * arb.pi() / (2 * x)).exp()
                assert abs(ri) < bound, ("I", nu, xs)
            t1, t2 = Q.bs_m2_terms(nu)
            for xs in ("1", "3", "17", "400"):
                x = arb(xs)
                m2 = Q.bs_bessel("j", nu, x) ** 2 + Q.bs_bessel("y", nu, x) ** 2
                r1 = arb.pi() * x / 2 * m2 - 1                    # remainder after one term: sign and size of t1/x^2
                assert abs(r1) < abs(t1) / x ** 2 and (r1 > 0) == bool(t1 > 0), ("M2 n=1", nu, xs)
                r2 = r1 - t1 / x ** 2                             # after two terms: sign and size of t2/x^4
                assert abs(r2) < abs(t2) / x ** 4 and (r2 > 0) == bool(t2 > 0), ("M2 n=2", nu, xs)
    bs_t_prec(go)


def test_bs_bessel_tight():
    """bs_bessel returns tight balls where Arb's value at the plain working precision is loose (x near 40-100)."""
    mp.mp.dps = 40

    def go():
        for xs in ("38", "60", "95.75"):                   # exact (dyadic) points, as the proofs use
            x = arb(xs)
            for kind, nu, ref in (("k", 0, mp.besselk(0, mp.mpf(xs)) * mp.exp(mp.mpf(xs))),
                                  ("y", 1, mp.bessely(1, mp.mpf(xs)))):
                v = Q.bs_bessel(kind, nu, x)
                assert v.rad() < 1e-35, (kind, xs)
                assert abs(mp.mpf(v.mid().str(45, radius=False)) - ref) < mp.mpf(10) ** -30, (kind, xs)
    bs_t_prec(go)


# ====================================================================================================================
# Section `special`: Gamma function, Lambert W, error function and normal distribution: closed forms in general use
# ====================================================================================================================

# Tests for the batch-4 area `special`: each exact reference is checked against an independent mpmath
# calculation, each proven bound is checked to be two-sided on a small box around its worst point (the bound is proven,
# a slightly smaller one is refuted), a spoiled coefficient is refused at the proven bound, and each lemma's bound is
# checked to cover the true error at sample points of its range.







def sf_b(x) -> acb:
    """The decimal number str(x) as a ball (the same decimal that sf_m gives to mpmath)."""
    return acb(arb(str(x)))


def sf_m(x):
    return mp.mpf(str(x))


def sf_holds(ball, want) -> bool:
    """The ball contains the mpmath value (given to 50 digits; a margin of 1e-45 relative allows for its rounding)."""
    want = mp.mpf(want)
    return bool(acb(ball).real.overlaps(arb(mp.nstr(want, 50), mp.nstr(abs(want) * mp.mpf(10) ** -45 + mp.mpf(10) ** -55, 5))))


def sf_inside(b, want, rel: float = 1e-12) -> bool:
    want = mp.mpf(want)
    lo, hi = want - abs(want) * rel - mp.mpf(10) ** -30, want + abs(want) * rel + mp.mpf(10) ** -30
    r = acb(b).real
    return bool(r <= arb(mp.nstr(hi, 50)) and r >= arb(mp.nstr(lo, 50)))


def sf_proven(*a, **k) -> bool:
    return bool(C.prove_ratio(*a, **k)["proven"])


def sf_refuted(*a, **k) -> bool:
    return bool(C.prove_ratio(*a, **k).get("refuted"))


# ------------------------------------------------------------------ exact references

def test_sf_removable_quotients_match_mpmath():
    for u in (0.0, 1e-5, 0.2, 0.26, 3.0, 1e6):
        m = sf_m(u)
        i0 = mp.log1p(m) / m if u else mp.mpf(1)
        i1 = (1 - i0) / m if u else mp.mpf(1) / 2
        i2 = (mp.mpf(1) / 2 - i1) / m if u else mp.mpf(1) / 3
        if 0 < u < 0.01:                                    # the closed forms cancel in mpmath: use the series
            i1 = mp.nsum(lambda k: (-m) ** k / (k + 2), [0, mp.inf])
            i2 = mp.nsum(lambda k: (-m) ** k / (k + 3), [0, mp.inf])
        for j, want in enumerate((i0, i1, i2)):
            assert sf_inside(Q.sf_I_point(j, sf_b(u)), want, 1e-20)
            d = mp.quad(lambda s: -s ** (j + 1) / (1 + m * s) ** 2, [0, 1])
            assert sf_inside(Q.sf_I_point(j, sf_b(u), True), d, 1e-18)
    wide = acb(arb("0.5", "0.1"))                           # a wide ball: the enclosure holds every point value
    for x in (0.41, 0.5, 0.59):
        assert Q.SF_I1(wide).real.contains(Q.sf_I_point(1, sf_b(x)).real)


def test_sf_binet_function_matches_mpmath_both_ways():
    for x in (0.5, 1.0, 4.5, 8.0, 40.0):
        m = sf_m(x)
        mu = mp.loggamma(m) - (m - mp.mpf(1) / 2) * mp.log(m) + m - mp.log(2 * mp.pi) / 2
        dmu = mp.digamma(m) - mp.log(m) + 1 / (2 * m)
        assert sf_inside(Q.sf_mu_x(sf_b(x)), mu, 1e-25)
        assert sf_inside(Q.sf_dmu_point(sf_b(x)), dmu, 1e-25)
        if x >= 4:
            t = 1 / sf_b(x)
            assert sf_holds(Q.sf_mu_t_ball(t), mu)
            assert sf_holds(Q.sf_dmu_t_ball(t), -m * m * dmu)
            assert float(Q.sf_mu_t_ball(t).real.rad()) < 1e-11
    assert Q.sf_mu_t_ball(acb(0)).real.contains(0)


def test_sf_gamma_approximations_match_mpmath():
    forms = {
        "stirling": (Q.sf_corr_stirling, lambda x: mp.sqrt(2 * mp.pi * x) * (x / mp.e) ** x, 1),
        "gosper": (Q.sf_corr_gosper(), lambda x: mp.sqrt((2 * x + mp.mpf(1) / 3) * mp.pi) * (x / mp.e) ** x, 1),
        "ramanujan": (Q.sf_corr_ramanujan(), lambda x: mp.sqrt(mp.pi) * (x / mp.e) ** x
                      * (8 * x ** 3 + 4 * x ** 2 + x + mp.mpf(1) / 30) ** (mp.mpf(1) / 6), 1),
        "nemes": (Q.sf_corr_nemes(), lambda x: mp.sqrt(2 * mp.pi / x) * ((x + 1 / (12 * x - 1 / (10 * x))) / mp.e) ** x,
                  0),
        "windschitl": (Q.sf_corr_windschitl(), lambda x: mp.sqrt(2 * mp.pi / x)
                       * (x / mp.e * mp.sqrt(x * mp.sinh(1 / x) + 1 / (810 * x ** 6))) ** x, 0),
    }
    for name, (corr, f, shift) in forms.items():
        h = Q.sf_gamma_rel(corr)
        for x in (8.0, 12.5):
            m = sf_m(x)
            want = f(m) / mp.gamma(m + shift) - 1
            assert sf_inside(h({"t": 1 / sf_b(x)}), want, 1e-6), name
            assert sf_inside(h({"x": sf_b(x)}), want, 1e-6), name


def test_sf_lambert_references_match_mpmath():
    for x in (0.0, 1e-6, 0.3, 1.0):
        m = sf_m(x)
        assert sf_inside(Q.sf_w0_over_x(sf_b(x)), mp.exp(-mp.lambertw(m)), 1e-25)
    f, fs = Q.sf_barry_w0(), Q.sf_barry_w0_rel_small()
    e = mp.mpf("0.4586887")
    for x in (1e-3, 0.4, 1.0):                              # the regularised form equals the printed formula
        m = sf_m(x)
        printed = (1 + e) * mp.log(mp.mpf(6) / 5 * m / mp.log(mp.mpf(12) / 5 * m / mp.log(1 + mp.mpf(12) / 5 * m))) \
            - e * mp.log(2 * m / mp.log(1 + 2 * m))
        want = printed / mp.lambertw(m) - 1
        assert sf_inside(fs({"x": sf_b(x)}), want, 1e-9)
        assert sf_inside(f({"x": sf_b(x)}) / sf_b(x).lambertw() - 1, want, 1e-9)
    assert Q.sf_real(fs({"x": acb(0)})).contains(0)
    hm = Q.sf_barry_wm1_rel()
    M1, M2, M3 = (mp.mpf(s) for s in Q.SF_BARRY_M)
    for p in (0.05, 2.0, 60.0, 490.0):                      # the parametrisation against mpmath's W_-1
        x = -(1 + sf_m(p)) * mp.exp(-(1 + sf_m(p)))
        w = mp.lambertw(x, -1).real
        assert abs(w + 1 + p) < mp.mpf(10) ** -12 * (1 + p)
        s = -1 - mp.log(-x)
        printed = -1 - s - 2 / M1 * (1 - 1 / (1 + M1 * mp.sqrt(s / 2) / (1 + M2 * s * mp.exp(M3 * mp.sqrt(s)))))
        assert sf_inside(hm({"p": sf_b(p)}), printed / w - 1, 1e-8)


def test_sf_normal_references_match_mpmath():
    for x in (0.0, 0.7, 3.0):
        assert sf_inside(Q.sf_phi_exact({"x": sf_b(x)}), mp.ncdf(sf_m(x)), 1e-25)
    for x in (0.0, 2.0, 30.0):
        m = sf_m(x)
        want = mp.sqrt(mp.pi / 2) * mp.exp(m * m / 2) * mp.erfc(m / mp.sqrt(2))
        assert sf_inside(Q.sf_mills(sf_b(x)), want, 1e-25)
    for x in (8.0, 20.0, 1000.0):
        m = sf_m(x)
        want = m * mp.sqrt(mp.pi) * mp.exp(m * m) * mp.erfc(m)
        assert sf_holds(Q.sf_erfc_asym_ball(1 / (sf_b(x) * sf_b(x))), want)
    h = Q.sf_nr_erfc_rel()                                  # the two forms of the erfcc error agree
    co = [mp.mpf(s) for s in Q.SF_NR_ERFC]
    for x in (0.3, 4.7, 9.0, 22.4):
        m = sf_m(x)
        t = 1 / (1 + m / 2)
        want = t * mp.exp(-m * m + mp.polyval(co[::-1], t)) / mp.erfc(m) - 1
        assert sf_inside(h({"x": sf_b(x)}), want, 1e-9)
        if x >= 8:
            assert sf_inside(h({"t": 1 / (1 + sf_b(x) / 2)}), want, 1e-9)


# ------------------------------------------------------------------ gamma family

def test_sf_gamma_bounds_two_sided_and_spoiled():
    h = Q.sf_gamma_rel
    near1 = {"x": (1, 1.5)}
    for corr, bound, low, spoiled in (
            (Q.sf_corr_stirling, 0.07791, 0.0778, Q.sf_corr_stirling2("-120")),         # a factor 1 - 1/(120 x)
            (Q.sf_corr_stirling2(), 0.001019, 0.001018, Q.sf_corr_stirling2("13")),
            (Q.sf_corr_gosper(), 0.003981, 0.003975, Q.sf_corr_gosper((1, 4))),
            (Q.sf_corr_ramanujan(), 0.0002835, 0.000283, Q.sf_corr_ramanujan((1, 20)))):
        assert sf_proven(None, None, bound, near1, error=h(corr))
        assert sf_refuted(None, None, low, near1, error=h(corr))
        assert sf_refuted(None, None, bound, near1, error=h(spoiled))
    near8 = {"t": (0.12, 0.125)}
    for corr, bound, low, spoiled in (
            (Q.sf_corr_nemes(), 1.966e-8, 1.96e-8, Q.sf_corr_nemes("12", "11")),            # 10 -> 11
            (Q.sf_corr_windschitl(), 2.227e-10, 2.22e-10, Q.sf_corr_windschitl("800")),      # 810 -> 800
            (Q.sf_corr_windschitl(None), 1.858e-8, 1.85e-8, None)):
        assert sf_proven(None, None, bound, near8, error=h(corr), prec=192)
        assert sf_refuted(None, None, low, near8, error=h(corr), prec=192)
        if spoiled is not None:
            assert sf_refuted(None, None, bound, near8, error=h(spoiled), prec=192)
    # the short Windschitl form is refuted at the full form's bound, and the Stirling range to infinity is covered
    assert sf_refuted(None, None, 2.227e-10, near8, error=h(Q.sf_corr_windschitl(None)), prec=192)
    assert sf_proven(None, None, 0.07791, {"t": (0, 0.125)}, error=h(Q.sf_corr_stirling))


def test_sf_lanczos_two_sided_and_spoiled():
    he = Q.sf_lanczos_eps()
    box = {"t": (1e-12, 1e-6)}
    assert sf_proven(None, None, 1.902e-10, box, error=he, prec=192)
    assert sf_refuted(None, None, 1.9e-10, box, error=he, prec=192)
    spoiled = Q.sf_lanczos_eps(("1.000000000290015",) + Q.SF_NR_LANCZOS[1:])      # c0: ...190015 -> ...290015
    assert sf_refuted(None, None, 1.902e-10, box, error=spoiled, prec=192)
    # the two representations of eps agree, and agree with mpmath
    co = [mp.mpf(s) for s in Q.SF_NR_LANCZOS]
    for z in (0.5, 7.0, 30.0, 400.0):
        m = sf_m(z)
        F = mp.gamma(m + 1) * mp.exp(m + 5.5) / (mp.sqrt(2 * mp.pi) * (m + 5.5) ** (m + 0.5))
        A = co[0] + sum(c / (m + k) for k, c in enumerate(co[1:], start=1))
        old = ctx.prec
        ctx.prec = 192
        try:
            assert abs(mp.mpf(Q.sf_float(he({"z": sf_b(z)}))) - (A - F)) < mp.mpf(10) ** -18
            if z >= 4:
                assert abs(mp.mpf(Q.sf_float(he({"t": 1 / sf_b(z)}))) - (A - F)) < mp.mpf(10) ** -18
        finally:
            ctx.prec = old
    # the Taylor lemma covers the true error on its range (and is not vacuous)
    lem = Q.sf_taylor_sup(Q.sf_lanczos_series("eps"), [i / 20 for i in range(41)], order=12)
    assert lem["bound"] < 1e-11
    for z in (0.3, 0.5, 1.7):
        m = sf_m(z)
        F = mp.gamma(m + 1) * mp.exp(m + 5.5) / (mp.sqrt(2 * mp.pi) * (m + 5.5) ** (m + 0.5))
        A = co[0] + sum(c / (m + k) for k, c in enumerate(co[1:], start=1))
        assert abs(A - F) <= lem["bound"]


# ------------------------------------------------------------------ Lambert W

def test_sf_barry_two_sided_and_spoiled():
    box = {"x": (300, 800)}
    f = Q.sf_barry_w0()
    assert sf_proven(Q.sf_w0_exact, f, 0.001958, box, log=["x"])
    assert sf_refuted(Q.sf_w0_exact, f, 0.00195, box, log=["x"])
    assert sf_refuted(Q.sf_w0_exact, Q.sf_barry_w0("0.4686887"), 0.001958, box, log=["x"])     # e: 0.45.. -> 0.46..
    assert sf_proven(None, None, 0.001958, {"x": (0, 1)}, error=Q.sf_barry_w0_rel_small())
    assert sf_refuted(None, None, 0.00125, {"x": (0, 1)}, error=Q.sf_barry_w0_rel_small())
    pbox = {"p": (400, 600)}
    hm = Q.sf_barry_wm1_rel()
    assert sf_proven(None, None, 0.0002528, pbox, log=["p"], error=hm)
    assert sf_refuted(None, None, 0.00025, pbox, log=["p"], error=hm)
    spoiled = Q.sf_barry_wm1_rel(("0.3461", "-0.0042", "-0.0201"))                          # M1: 0.3361 -> 0.3461
    assert sf_refuted(None, None, 0.0002528, {"p": (1, 1e7)}, log=["p"], error=spoiled)


def test_sf_barry_lemmas_cover_the_true_errors():
    lem = Q.sf_barry_w0_large_lemma("1e100")
    assert lem["bound"] < 0.001958
    f = Q.sf_barry_w0()
    for x in ("1e100", "1e150", "1e300"):
        X = acb(arb(x))
        assert abs(Q.sf_float(f({"x": X}) / X.lambertw() - 1)) <= lem["bound"]
    lem = Q.sf_barry_wm1_large_lemma("1e7")
    assert lem["bound"] < 0.0002528
    hm = Q.sf_barry_wm1_rel()
    for p in ("1e7", "3e9", "1e15"):
        assert abs(Q.sf_float(hm({"p": acb(arb(p))}))) <= lem["bound"]


# ------------------------------------------------------------------ error function and normal distribution

def test_sf_erf_family_two_sided_and_spoiled():
    erf = Q.sf_erf_exact
    box = {"x": (1.1, 1.8)}
    f = Q.sf_winitzki_erf(None)
    assert sf_proven(erf, f, 0.00034993, box)
    assert sf_refuted(erf, f, 0.0003497, box)
    assert sf_refuted(erf, Q.sf_winitzki_erf(None, "4.1"), 0.00034993, box)                 # 4/pi -> 4.1/pi
    f147 = Q.sf_winitzki_erf("0.147")
    assert sf_proven(erf, f147, 0.0001278, box)
    assert sf_refuted(erf, f147, 0.0001276, box)
    assert sf_refuted(erf, Q.sf_winitzki_erf("0.157"), 0.0001278, {"x": (0.5, 3)})          # 0.147 -> 0.157
    ab = Q.sf_abs_error
    assert sf_proven(None, None, 0.0001242, box, error=ab(f147, erf))
    assert sf_refuted(None, None, 0.000124, box, error=ab(f147, erf))
    th = Q.sf_tanh_erf()
    assert sf_proven(None, None, 0.000358, {"x": (0, 6)}, error=ab(th, erf))
    assert sf_refuted(None, None, 0.0003579, {"x": (0, 6)}, error=ab(th, erf))
    assert sf_refuted(None, None, 0.000358, {"x": (0, 6)}, error=ab(Q.sf_tanh_erf((11, 124)), erf))  # 123 -> 124


def test_sf_winitzki_on_erfc_matches_mpmath():
    h = Q.sf_winitzki_erfc_rel(None)
    a = 8 * (mp.pi - 3) / (3 * mp.pi * (4 - mp.pi))
    for x in (0.5, 3.0, 6.0):
        m = sf_m(x)
        ap = mp.sqrt(1 - mp.exp(-m * m * (4 / mp.pi + a * m * m) / (1 + a * m * m)))
        with mp.workdps(120):
            want = (1 - mp.sqrt(1 - mp.exp(-m * m * (4 / mp.pi + a * m * m) / (1 + a * m * m)))) / mp.erfc(m) - 1
        assert sf_inside(h({"x": sf_b(x)}), want, 1e-12)
        assert abs(ap - mp.erf(m)) < 4e-4


def test_sf_erf_lemmas_cover_the_true_errors():
    for a in (None, "0.147"):
        f = Q.sf_winitzki_erf(a)
        small = Q.sf_winitzki_small_lemma("1e-4", a)
        for x in ("1e-4", "3e-5", "1e-9"):
            X = acb(arb(x))
            assert abs(Q.sf_float(f({"x": X}) / X.erf() - 1)) <= small["bound"]
            assert abs(Q.sf_float(f({"x": X}) - X.erf())) <= small["absolute_bound"]
        tail = Q.sf_to_one_tail_lemma(f, Q.sf_erf_exact, "6")
        for x in ("6", "7.5", "20"):
            X = acb(arb(x))
            assert abs(Q.sf_float(f({"x": X}) - X.erf())) <= tail["bound"]
            assert abs(Q.sf_float(f({"x": X}) / X.erf() - 1)) <= tail["relative_bound"]
        assert small["bound"] < 1e-8 and tail["relative_bound"] < 1e-15


def test_sf_normal_family_two_sided_and_spoiled():
    phi, ab = Q.sf_phi_exact, Q.sf_abs_error
    full = {"x": (0, 8)}
    pol = {"x": (1.4, 1.9)}
    assert sf_proven(None, None, 0.003148, pol, error=ab(Q.sf_polya(), phi))
    assert sf_refuted(None, None, 0.00314, pol, error=ab(Q.sf_polya(), phi))
    assert sf_refuted(None, None, 0.003148, pol, error=ab(Q.sf_polya("2.1"), phi))          # 2 -> 2.1
    for f, bound, low, spoiled in (
            (Q.sf_logistic(), 0.009492, 0.00948, Q.sf_logistic("1.712")),
            (Q.sf_logistic("1.7"), 0.009567, 0.00956, Q.sf_logistic("1.6")),
            (Q.sf_bowling(), 0.0001416, 0.000141, Q.sf_bowling("0.07156")),
            (Q.sf_soranzo(), 0.0001275, 0.000127, Q.sf_soranzo("22", "42"))):
        assert sf_proven(None, None, bound, full, error=ab(f, phi))
        assert sf_refuted(None, None, low, full, error=ab(f, phi))
        assert sf_refuted(None, None, bound, full, error=ab(spoiled, phi))
    assert sf_proven(phi, Q.sf_soranzo(), 0.00016598, full)
    assert sf_refuted(phi, Q.sf_soranzo(), 0.0001658, full)
    # lemmas: the tail and the start
    for f in (Q.sf_polya(), Q.sf_logistic(), Q.sf_bowling(), Q.sf_soranzo()):
        tail = Q.sf_to_one_tail_lemma(f, phi, "8")
        for x in ("8", "9", "40"):
            X = {"x": acb(arb(x))}
            assert abs(Q.sf_float(f(X) - phi(X))) <= tail["bound"]
        assert tail["bound"] < 2e-6
    start = Q.sf_from_start_lemma(Q.sf_polya(), phi, "1e-6", "0.5")
    for x in ("1e-6", "1e-8"):
        X = {"x": acb(arb(x))}
        assert abs(Q.sf_float(Q.sf_polya()(X) - phi(X))) <= start["bound"]
    assert start["bound"] < 1e-6


def test_sf_q_function_two_sided_and_spoiled():
    box = {"x": (0, 100)}
    for a, b, bound, low, spoiled in (
            ("0.339", "5.510", 0.002751, 0.002745, ("0.349", "5.510")),
            ("0.344", "5.334", 0.004356, 0.00435, ("0.344", "5.434")),
            ("1/pi", "2pi", 0.01173, 0.0117, ("0.3", "2pi"))):
        assert sf_proven(None, None, bound, box, error=Q.sf_bs_rel(a, b))
        assert sf_refuted(None, None, low, box, error=Q.sf_bs_rel(a, b))
        assert sf_refuted(None, None, bound, box, error=Q.sf_bs_rel(*spoiled))
        lem = Q.sf_bs_tail_lemma("100", a, b)
        assert lem["bound"] < 2e-4
        for x in ("100", "150", "1e4"):
            assert abs(Q.sf_float(Q.sf_bs_rel(a, b)({"x": acb(arb(x))}))) <= lem["bound"]


def test_sf_nr_erfcc_two_sided_and_spoiled():
    h = Q.sf_nr_erfc_rel()
    box = {"t": (0.07, 0.095)}                              # contains the worst point, t = 0.0819 (x = 22.4)
    assert sf_proven(None, None, 1.072e-7, box, error=h)
    assert sf_refuted(None, None, 1.07e-7, box, error=h)
    spoiled = Q.sf_nr_erfc_rel(("-1.26551233",) + Q.SF_NR_ERFC[1:])                         # ...223 -> ...233
    assert sf_refuted(None, None, 1.072e-7, box, error=spoiled)
    assert sf_proven(None, None, 1.072e-7, {"t": (0, 0.01)}, error=h)                       # the limit x -> oo
    assert sf_proven(None, None, 1.072e-7, {"x": (4.6, 4.9)}, error=h)                      # a local maximum, low x


# ====================================================================================================================
# Section `statphys`: Fermi-Dirac integrals, inverse Langevin function, Debye heat capacity
# ====================================================================================================================

# Tests of the batch-4 statphys module: every exact reference against an independent mpmath calculation, every
# proven bound two-sided on a small box around its worst point, a spoiled coefficient refused, and every end-of-range
# lemma checked against true errors at sample points.







def sp_num(b) -> float:
    return float(acb(b).real.mid())


def sp_inside(b, want, rel: float = 1e-12) -> bool:
    """The ball b contains the reference value to the relative tolerance (never tighter than a double allows)."""
    return bool(acb(b).real.overlaps(arb(repr(float(want)), abs(float(want)) * max(rel, 1e-15) + 1e-300)))


def sp_pt(x) -> acb:
    return acb(arb(repr(float(x))))


def sp_fd_mp(j, eta):
    with mp.workdps(30):
        top = max(eta, 0) + 60
        pts = sorted({0, max(eta, 0) / 2, max(eta, 0), max(eta, 0) + 10, top})
        return mp.quad(lambda t: t ** j / (mp.exp(t - eta) + 1), pts) / mp.gamma(j + 1)


def sp_two_sided(exact, approx, box, proven, refuted, spoiled=None, logs=(), error=None, spoiled_error=None):
    """(b) and (c): the bound is proven, a slightly smaller one refuted, and a spoiled formula refuted."""
    assert C.prove_ratio(exact, approx, proven, box, log=logs, error=error)["proven"]
    assert C.prove_ratio(exact, approx, refuted, box, log=logs, error=error).get("refuted")
    if spoiled is not None or spoiled_error is not None:
        assert C.prove_ratio(exact, spoiled, proven, box, log=logs, error=spoiled_error).get("refuted")


# ------------------------------------------------------------------ Fermi-Dirac integrals

def test_sp_fd_exact_matches_mpmath_and_wide_balls_enclose():
    for order2 in (0, 1, 2, 3, 4, 5):
        for eta in (-3.0, 0.5, 7.0):
            assert sp_inside(Q.sp_fd_point(order2, sp_pt(eta)), sp_fd_mp(mp.mpf(order2) / 2, eta), 1e-12)
    assert sp_inside(Q.sp_fd_point(0, sp_pt(1.25)), mp.log(1 + mp.exp(1.25)), 1e-25)      # F_0 = ln(1 + e^eta)
    wide = acb(arb(2, 0.75))
    for order2 in (-2, -1, 0, 1, 3):
        enc = Q.sp_fd_ball(order2, wide).real
        for eta in (1.25, 2.0, 2.75):
            assert enc.contains(Q.sp_fd_point(order2, sp_pt(eta)).real)
    j = Q.sp_fd(1)(C.D1(wide, 1))                           # derivative of F_1/2 is F_-1/2
    assert j.d.real.contains(Q.sp_fd_point(-1, sp_pt(2.3)).real)


def test_sp_abspow_encloses_value_and_derivative():
    f = Q.sp_abspow(Q.sp_n("2.4"))
    for mid, rad in ((0.3, 0.5), (-1.0, 0.4), (2.0, 0.5), (0.0, 0.2)):
        j = f(C.D1(acb(arb(mid, rad)), 1))
        for t in (mid - rad, mid - rad / 3, mid, mid + rad / 2, mid + rad):
            assert j.v.real.contains(arb(repr(abs(t) ** 2.4), 1e-12))
            d = 2.4 * abs(t) ** 1.4 * (1 if t > 0 else -1 if t < 0 else 0)
            assert j.d.real.contains(arb(repr(d), 1e-12))


def test_sp_bednarczyk_two_sided_and_spoiled():
    box = {"x": (3.0, 4.0)}                                  # worst point eta = 3.476
    sp_two_sided(Q.sp_fd_exact(1), Q.sp_bednarczyk(), box, 0.00379, 0.00378,
                 spoiled=Q.sp_bednarczyk(("50", "33.5", "0.68", "0.17")))          # 33.6 -> 33.5


def test_sp_aymerich_fixed_forms_two_sided_and_spoiled():
    sp_two_sided(Q.sp_fd_exact(1), Q.sp_aymerich_strings(1, Q.SP_AH_HALF), {"x": (1.6, 2.6)}, 0.005313, 0.00531,
                 spoiled=Q.sp_aymerich_strings(1, ("9.7", "2.13", "2.4")))         # 9.6 -> 9.7
    sp_two_sided(Q.sp_fd_exact(3), Q.sp_aymerich_strings(3, Q.SP_AH_3HALF), {"x": (2.2, 3.1)}, 0.00626, 0.00625,
                 spoiled=Q.sp_aymerich_strings(3, ("14.9", "2.65", "2.25")))       # 2.64 -> 2.65


def test_sp_aymerich_1983_two_sided_and_spoiled():
    A, b, c = Q.sp_ah_abc(0)
    As, bs, cs = Q.sp_ah_abc(0, ("1", "3.75", "0.025", "1.9", "0.61"))             # 1.8 -> 1.9
    sp_two_sided(Q.sp_fd_exact(0), Q.sp_aymerich(0, A, b, c), {"x": (6.0, 7.2)}, 0.008275, 0.00826,
                 spoiled=Q.sp_aymerich(0, As, bs, cs))
    A, b, c = Q.sp_ah_abc(3)
    As, bs, cs = Q.sp_ah_abc(3, ("1", "3.75", "0.025", "1.8", "0.62"))             # 0.61 -> 0.62
    sp_two_sided(Q.sp_fd_exact(3), Q.sp_aymerich(3, A, b, c), {"x": (2.0, 3.0)}, 0.006122, 0.00611,
                 spoiled=Q.sp_aymerich(3, As, bs, cs))
    # the printed parameter rules: j = 1/2 gives a^c, b, c close to the fixed form (9.6, 2.13, 2.4)
    A, b, c = Q.sp_ah_abc(1)
    assert abs(sp_num(A) - 9.9) < 0.1 and abs(sp_num(b) - 2.105) < 1e-12 and abs(sp_num(c) - 2.4142) < 1e-4


def test_sp_fd_lemmas_cover_the_true_errors():
    for order2 in (0, 1, 2, 3, 4, 5):                        # two-sided Sommerfeld leading term
        j = mp.mpf(order2) / 2
        for eta in (40.0, 300.0):
            eps = Q.sp_fd_sommerfeld_eps(order2, arb(repr(eta)))
            ratio = sp_num(Q.sp_fd_point(order2, sp_pt(eta))) * float(mp.gamma(j + 2)) / eta ** float(j + 1)
            assert -1e-13 <= ratio - 1 <= float(eps.upper())
    bed = Q.sp_bednarczyk()
    left = Q.sp_fd_left_ratio(1, 10.0, Q.sp_bednarczyk_xi_max(10.0))
    right = Q.sp_bednarczyk_right_lemma(300.0)
    assert left["bound"] < 1e-4 and right["bound"] < 1e-4
    for eta, lem in ((-10.0, left), (-14.0, left), (300.0, right), (2000.0, right)):
        err = sp_num(bed({"x": sp_pt(eta)})) / sp_num(Q.sp_fd_point(1, sp_pt(eta))) - 1
        assert abs(err) <= lem["bound"]
    for order2 in (0, 3, 5):
        A, b, c = Q.sp_ah_abc(order2)
        ah = Q.sp_aymerich(order2, A, b, c)
        left = Q.sp_fd_left_ratio(order2, 10.0, Q.sp_aymerich_xi_max(order2, b))
        right = Q.sp_aymerich_right_lemma(order2, A, b, c, 300.0)
        assert left["bound"] < 1e-4 and right["bound"] < 1e-3
        for eta, lem in ((-10.0, left), (-14.0, left), (300.0, right), (2000.0, right)):
            err = sp_num(ah({"x": sp_pt(eta)})) / sp_num(Q.sp_fd_point(order2, sp_pt(eta))) - 1
            assert abs(err) <= lem["bound"]
    with pytest.raises(ValueError):
        Q.sp_bednarczyk_xi_max(3.0)                          # L^3 >= 33.6 is needed


def test_sp_joyce_dixon_coefficients_are_the_reversed_series():
    """eta = ln u + sum A_m u^m with u = F_1/2 = sum (-1)^(k+1) z^k/k^(3/2), z = e^eta: the A_m by series reversion
    (mpmath), to be compared with the six-figure values used."""
    with mp.workdps(30):
        n = 5
        c = [mp.mpf(0)] + [(-1) ** (k + 1) / mp.mpf(k) ** 1.5 for k in range(1, n + 1)]

        def mul(a, b):
            r = [mp.mpf(0)] * (n + 1)
            for i, x in enumerate(a):
                for k, y in enumerate(b):
                    if i + k <= n:
                        r[i + k] += x * y
            return r
        w = [mp.mpf(0)] + c[2:] + [mp.mpf(0)]                # u/z - 1 as a series in z
        g, p = [mp.mpf(0)] * (n + 1), [mp.mpf(1)] + [mp.mpf(0)] * n
        for m in range(1, n + 1):                            # g = -ln(u/z) = ln z - ln u
            p = mul(p, w)
            for i in range(n + 1):
                g[i] -= (-1) ** (m + 1) * p[i] / m
        up, A = [None, c[:]], [mp.mpf(0)] * (n + 1)
        for m in range(2, n + 1):
            up.append(mul(up[-1], c))
        for m in range(1, n + 1):
            A[m] = g[m] / up[m][m]
            for i in range(n + 1):
                g[i] -= A[m] * up[m][i]
        assert abs(A[1] - mp.mpf(2) ** -1.5) < 1e-25 and abs(A[2] - (mp.mpf(3) / 16 - mp.sqrt(3) / 9)) < 1e-25
        for m, printed in enumerate(Q.SP_JOYCE_DIXON, start=1):
            assert mp.nstr(A[m], 6) == mp.nstr(mp.mpf(printed), 6)


def test_sp_joyce_dixon_two_sided_and_spoiled():
    ident = lambda env: env["x"]
    box = {"x": (5.0, 5.5)}                                  # the error is largest at the upper end
    sp_two_sided(None, None, box, 0.00953, 0.00952, error=Q.sp_abs_error(Q.sp_joyce_dixon(), ident),
                 spoiled_error=Q.sp_abs_error(Q.sp_joyce_dixon(("3.53553e-1", "-4.96009e-3", "1.48386e-4",
                                                                 "-4.42563e-6")), ident))    # 4.95 -> 4.96
    lem = Q.sp_joyce_dixon_left_lemma(20.0)
    assert lem["bound"] < 1e-8
    with mp.workdps(40):
        for eta in (-20, -25):
            u = -mp.polylog(1.5, -mp.exp(eta))
            got = mp.log(u) + sum(mp.mpf(a) * u ** (m + 1) for m, a in enumerate(Q.SP_JOYCE_DIXON))
            assert abs(got - eta) <= lem["bound"]


def test_sp_nilsson_two_sided_and_spoiled():
    ident = lambda env: env["x"]
    box = {"x": (4.5, 5.5)}                                  # worst point eta = 4.984
    sp_two_sided(None, None, box, 0.005825, 0.00582, error=Q.sp_abs_error(Q.sp_nilsson(), ident),
                 spoiled_error=Q.sp_abs_error(Q.sp_nilsson(("0.24", "1.07")), ident))         # 1.08 -> 1.07
    # ln(u)/(1 - u^2): the regular form near u = 1 and the form as written agree with mpmath
    assert sp_inside(Q.sp_log_over_one_minus_square(acb(1)), -0.5, 1e-25)
    for u in (0.3, 0.61, 0.9, 1.0001, 1.4, 1.69, 3.0):
        assert sp_inside(Q.sp_log_over_one_minus_square(sp_pt(u)), mp.log(u) / (1 - mp.mpf(u) ** 2), 1e-12)
    j = Q.sp_log_over_one_minus_square(C.D1(acb(arb(1, 0.25)), 1))      # a jet across u = 1
    for u in (0.8, 1.0, 1.2):
        d = (1 / mp.mpf(u) * (1 - u * u) + 2 * u * mp.log(u)) / (1 - mp.mpf(u) ** 2) ** 2 if u != 1.0 else mp.mpf(1) / 2
        assert j.d.real.contains(arb(repr(float(d)), 1e-12))
    # the box proof runs across u = 1 (eta near 0.35) as well
    assert C.prove_ratio(None, None, 0.005825, {"x": (0.0, 0.7)},
                         error=Q.sp_abs_error(Q.sp_nilsson(), ident))["proven"]
    s, d = Q.sp_atanh_ratio_point(arb("0.0625"))
    assert sp_inside(s, mp.atanh(0.25) / 0.25, 1e-25)


def test_sp_nilsson_density_reading_two_sided_and_spoiled():
    dens = lambda coefs: (lambda env: Q.sp_fd(1)(Q.sp_nilsson(coefs)(env)))
    box = {"x": (-1.8, -0.9)}                                # worst point eta = -1.33
    sp_two_sided(Q.sp_fd_exact(1), dens(Q.SP_NILSSON), box, 0.004934, 0.00493,
                 spoiled=dens(("0.23", "1.08")))                                              # 0.24 -> 0.23
    with mp.workdps(30):                                     # the composed quantity against mpmath at one point
        eta = mp.mpf(-1.3)
        u = -mp.polylog(1.5, -mp.exp(eta))
        nu = (3 * mp.sqrt(mp.pi) * u / 4) ** (mp.mpf(2) / 3)
        back = -mp.polylog(1.5, -mp.exp(mp.log(u) / (1 - u * u) + nu / (1 + (0.24 + 1.08 * nu) ** -2)))
        assert sp_inside(dens(Q.SP_NILSSON)({"x": sp_pt(-1.3)}), back, 1e-12)


def test_sp_boltzmann_two_sided_and_spoiled():
    box = {"x": (-4.0, -3.0)}                                # the error is largest at the upper end
    sp_two_sided(Q.sp_fd_exact(1), Q.sp_boltzmann, box, 0.01745, 0.01743,
                 spoiled=lambda env: Q.sp_n("1.001") * env["x"].exp())             # a prefactor 1 -> 1.001
    lem = Q.sp_fd_left_ratio(1, 30.0, arb(0))
    assert lem["bound"] < 1e-12
    with mp.workdps(40):
        for eta in (-30, -45):
            assert abs(mp.exp(eta) / -mp.polylog(1.5, -mp.exp(eta)) - 1) <= lem["bound"]


# ------------------------------------------------------------------ inverse Langevin function

def test_sp_langevin_matches_mpmath_and_wide_balls_enclose():
    with mp.workdps(40):
        for x in (1e-4, 0.03, 1.0, 7.5, 400.0):
            assert sp_inside(Q.sp_langevin_point(sp_pt(x)), mp.coth(x) - 1 / mp.mpf(x), 1e-18)
            assert sp_inside(Q.sp_langevin_d_point(sp_pt(x)), 1 / mp.mpf(x) ** 2 - 1 / mp.sinh(x) ** 2, 1e-18)
    j = Q.sp_langevin(C.D1(acb(arb(2, 0.5)), 1))
    for x in (1.5, 2.0, 2.5):
        assert j.v.real.contains(Q.sp_langevin_point(sp_pt(x)).real)
        assert j.d.real.contains(Q.sp_langevin_d_point(sp_pt(x)).real)
    # the approximant forms agree with the formulas as printed
    y = 0.37
    assert sp_inside(Q.sp_il_approx(Q.sp_il_kroger())(sp_pt(y)),
                     (3 * y - y * (6 * y ** 2 + y ** 4 - 2 * y ** 6) / 5) / (1 - y ** 2), 1e-12)
    assert sp_inside(Q.sp_il_approx(Q.sp_il_petrosyan())(sp_pt(y)),
                     3 * y + y ** 2 / 5 * mp.sin(7 * y / 2) + y ** 3 / (1 - y), 1e-12)
    assert sp_inside(Q.sp_il_approx(Q.sp_il_nguessong())(sp_pt(y)), y * (3 - y ** 2) / (1 - y ** 2)
                     - 0.488 * y ** 3.243 + 3.311 * y ** 4.789 * (y - 0.76) * (y - 1), 1e-12)
    assert sp_inside(Q.sp_il_approx(Q.sp_il_marchi())(sp_pt(y)),
                     y * (3 - 0.631531 * y - 0.578498 * y ** 2) / ((y - 1) * (-1 - 0.789957 * y))
                     - 0.44692 * y ** 4.294733 - 11.08867 * y ** 11.60749 * (y - 1.004823) * (y - 1.022831), 1e-12)
    assert sp_inside(Q.sp_il_approx(Q.sp_il_puso())(sp_pt(y)), 3 * y / (1 - y ** 3), 1e-12)
    assert sp_inside(Q.sp_il_approx(Q.sp_il_rational(Q.SP_IL_R34))(sp_pt(y)),
                     (2.14234 * y ** 3 - 4.22785 * y ** 2 + 3 * y)
                     / ((1 - y) * (0.71716 * y ** 3 - 0.41103 * y ** 2 - 0.39165 * y + 1)), 1e-12)


SP_IL_CASES = [
    # name, parts, spoiled parts (one printed digit changed), worst x, proven bound, refuted bound
    ("cohen", Q.sp_il_cohen(), Q.sp_il_cohen(("3", "0", "-0.9")), 4.9418, 0.0493732, 0.04937),
    ("puso", Q.sp_il_puso(), Q.sp_il_puso(("1", "1", "1.1")), 1.9219, 0.0461262, 0.04612),
    ("jedynak-2015", Q.sp_il_rational(Q.SP_IL_JEDYNAK15),
     Q.sp_il_rational((("3.0", "-2.6", "0.7"), ("1", "0.2"))), 6.4860, 0.0151379, 0.015137),
    ("kroger", Q.sp_il_kroger(), Q.sp_il_kroger(("3", "0", "-1.2", "0", "-0.3", "0", "0.4")), 4.5440,
     0.00275311, 0.002753),
    ("petrosyan", Q.sp_il_petrosyan(), Q.sp_il_petrosyan(("3", "0.2", "3.6")), 17.7375, 0.00178955, 0.001789),
    ("nguessong", Q.sp_il_nguessong(), Q.sp_il_nguessong(("0.489", "3.243", "3.311", "4.789", "0.76")), 0.70372,
     0.00046542, 0.0004654),
    ("jedynak-2017", Q.sp_il_rational(Q.SP_IL_JEDYNAK17), Q.sp_il_rational(
        (("3", "0", "-1.00651", "0", "-0.962251", "0", "1.47353", "0", "-0.48953"), ("1", "1.01534"))), 19.6194,
     0.000769438, 0.0007694),
    ("marchi-arruda", Q.sp_il_marchi(), Q.sp_il_marchi(
        (("3", "-0.631531", "-0.578498"), ("1", "0.789947"), Q.SP_IL_MARCHI[2])), 19.0303, 4.37888e-05, 4.3787e-05),
    ("r21", Q.sp_il_rational(Q.SP_IL_R21), Q.sp_il_rational((("3", "-1.9"), ("1",))), 3.3107, 0.130103, 0.13009),
    ("r31", Q.sp_il_rational(Q.SP_IL_R31), Q.sp_il_rational((("3", "-2.88", "0.89"), ("1",))), 7.0591,
     0.00969208, 0.009691),
    ("r32", Q.sp_il_rational(Q.SP_IL_R32), Q.sp_il_rational((("3", "-3.3533", "1.1571"), ("1", "-0.1972"))),
     6.8768, 0.00556907, 0.005568),
    ("r51", Q.sp_il_rational(Q.SP_IL_R51),
     Q.sp_il_rational((("3", "-2.9463", "1.5733", "-1.383", "0.755"), ("1",))), 2.2165, 0.00161487, 0.0016148),
    ("r34", Q.sp_il_rational(Q.SP_IL_R34),
     Q.sp_il_rational((("3", "-4.22785", "2.14234"), ("1", "-0.39165", "-0.41103", "0.71706"))), 5.4735,
     0.000821873, 0.0008218),
]


@pytest.mark.parametrize("name, parts, spoiled, xw, proven, refuted", SP_IL_CASES, ids=[c[0] for c in SP_IL_CASES])
def test_sp_il_two_sided_and_spoiled(name, parts, spoiled, xw, proven, refuted):
    box = {"x": (xw / 1.15, xw * 1.15)}
    sp_two_sided(Q.sp_il_exact, Q.sp_il_of_x(parts), box, proven, refuted, spoiled=Q.sp_il_of_x(spoiled),
                 logs=["x"])


def test_sp_il_lemmas_cover_the_true_errors():
    cases = (("cohen", Q.sp_il_cohen(), lambda y: y * (3 - y ** 2) / (1 - y ** 2)),
             ("jedynak-2015", Q.sp_il_rational(Q.SP_IL_JEDYNAK15),
              lambda y: y * (3 - 2.6 * y + 0.7 * y ** 2) / ((1 - y) * (1 + 0.1 * y))),
             ("petrosyan", Q.sp_il_petrosyan(), lambda y: 3 * y + y ** 2 / 5 * mp.sin(3.5 * y) + y ** 3 / (1 - y)),
             ("nguessong", Q.sp_il_nguessong(), lambda y: y * (3 - y ** 2) / (1 - y ** 2) - 0.488 * y ** 3.243
              + 3.311 * y ** 4.789 * (y - 0.76) * (y - 1)))
    with mp.workdps(50):
        for name, parts, f in cases:
            small, large = Q.sp_il_small_lemma(parts, 1e-4), Q.sp_il_large_lemma(parts, 1e5)
            assert small["bound"] < 1e-4 and large["bound"] < 1e-4
            for x, lem in ((1e-4, small), (3e-5, small), (1e-7, small), (1e5, large), (3e5, large), (1e8, large)):
                x = mp.mpf(x)
                err = f(mp.coth(x) - 1 / x) / x - 1
                assert abs(err) <= lem["bound"], (name, x)
    # the inequality behind the small-x lemma, and the one behind the large-x lemma
    with mp.workdps(40):
        for x in (1e-3, 0.5, 3.0, 40.0):
            r = (mp.coth(x) - 1 / mp.mpf(x)) / x
            assert mp.mpf(1) / 3 - mp.mpf(x) ** 2 / 45 <= r <= mp.mpf(1) / 3
    assert Q.sp_il_large_lemma(Q.sp_il_marchi(), 1e7)["bound"] < 4.3e-5
    assert Q.sp_il_small_lemma(Q.sp_il_marchi(), 1e-6)["bound"] < 4.3e-5


# ------------------------------------------------------------------ Debye heat-capacity function

def sp_debye_mp(x):
    with mp.workdps(30):
        x = mp.mpf(x)
        return 3 / x ** 3 * mp.quad(lambda t: t ** 4 * mp.exp(t) / mp.expm1(t) ** 2, mp.linspace(0, x, 9))


def test_sp_debye_matches_the_direct_integral_and_wide_balls_enclose():
    for x in (0.02, 0.7, 3.0, 12.0, 80.0):
        assert sp_inside(Q.sp_debye_point(sp_pt(x)), sp_debye_mp(x), 1e-12)
    j = Q.sp_debye(C.D1(acb(arb(3, 0.5)), 1))
    with mp.workdps(30):
        for x in (2.5, 3.0, 3.5):
            assert j.v.real.contains(Q.sp_debye_point(sp_pt(x)).real)
            d = mp.diff(lambda t: 3 / t ** 3 * mp.quad(lambda s: s ** 4 * mp.exp(s) / mp.expm1(s) ** 2, [0, t]), x)
            assert j.d.real.contains(arb(repr(float(d)), 1e-9))
    # limits used by the fit: 3 at high T and (12 pi^4/5) T^3 at low T
    assert abs(sp_num(Q.sp_debye_cn_exact({"x": sp_pt(1e-3)})) - 3) < 1e-6
    assert abs(sp_num(Q.sp_debye_cn_exact({"x": sp_pt(200.0)})) * 200.0 ** 3 / float(12 * mp.pi ** 4 / 5) - 1) < 1e-12


def test_sp_goetsch_two_sided_and_spoiled():
    err = Q.sp_abs_error(Q.sp_goetsch_pade(), Q.sp_debye_cn_exact)
    bad_n = Q.SP_GOETSCH_N[:5] + ("0.0279244827",)          # N5: 0.0279254827 -> 0.0279244827
    sp_two_sided(None, None, {"x": (9.0, 11.0)}, 0.0001714, 0.000171, logs=["x"], error=err,
                 spoiled_error=Q.sp_abs_error(Q.sp_goetsch_pade(num=bad_n), Q.sp_debye_cn_exact))
    bad_d = Q.SP_GOETSCH_D[:7] + ("-0.000211411972", Q.SP_GOETSCH_D[8])           # D7: ...210... -> ...211...
    sp_two_sided(Q.sp_debye_cn_exact, Q.sp_goetsch_pade(), {"x": (70.0, 85.0)}, 0.002797, 0.00279, logs=["x"],
                 spoiled=Q.sp_goetsch_pade(den=bad_d))


def test_sp_goetsch_lemmas_cover_the_true_errors():
    fit = Q.sp_goetsch_pade()
    hi = Q.sp_goetsch_high_t_lemma(0.01)
    assert hi["bound_abs"] < 1e-4 and hi["bound_rel"] < 1e-4
    for x in (0.01, 0.003, 1e-5):
        ex = 3 * float(sp_debye_mp(x))
        ap = sp_num(fit({"x": sp_pt(x)}))
        assert abs(ap - ex) <= hi["bound_abs"] and abs(ap / ex - 1) <= hi["bound_rel"]
    old = ctx.prec
    ctx.prec = 192
    try:
        for X, xs in ((300.0, (300.0, 900.0)), (1e4, (1e4, 5e4, 1e6))):
            lo = Q.sp_goetsch_low_t_lemma(X)
            for x in xs:
                ex = sp_num(Q.sp_debye_cn_exact({"x": sp_pt(x)}))
                ap = sp_num(fit({"x": sp_pt(x)}))
                assert abs(ap - ex) <= lo["bound_abs"] and abs(ap / ex - 1) <= lo["bound_rel"]
        assert Q.sp_goetsch_low_t_lemma(1e4)["bound_rel"] < 2e-4 and Q.sp_goetsch_low_t_lemma(300.0)["bound_abs"] < 1e-6
    finally:
        ctx.prec = old
    # the inequality behind the high-T lemma: 1 - x^2/20 <= f_D(x) <= 1
    for x in (0.05, 1.0, 4.0):
        v = float(sp_debye_mp(x))
        assert 1 - x * x / 20 <= v <= 1


# ====================================================================================================================
# Section `friction`: Explicit approximations of the Colebrook pipe-friction equation
# ====================================================================================================================

@pytest.fixture(autouse=True)
def fr_precision():
    """128-bit balls for every test here (the precision of the prove script), restored afterwards."""
    old = ctx.prec
    ctx.prec = 128
    yield
    ctx.prec = old


def fr_mp_colebrook_x(Re, r, k="3.7"):
    """Independent reference: the root of x + 2 log10(r/k + 2.51 x/Re) = 0 by mpmath's secant iteration."""
    Re, r = (v if isinstance(v, mp.mpf) else mp.mpf(str(v)) for v in (Re, r))      # a float means its decimal string
    return mp.findroot(lambda x: x + 2 * mp.log10(r / mp.mpf(k) + mp.mpf("2.51") * x / Re), 6)


def fr_has(ball, value, slack=1e-30) -> bool:
    b = Q.fr_ball(ball).real
    return float(abs(b.mid() - arb(str(value)))) <= float(b.rad()) + slack * max(1.0, abs(float(value)))


def fr_lbox(Re0, Re1, r0, r1):
    return {"lRe": (math.log(Re0), math.log(Re1)), "lr": (math.log(r0), math.log(r1))}


def fr_sbox(Re0, Re1):
    return {"lRe": (math.log(Re0), math.log(Re1)), "u": (0.0, 1e-3)}


# --------------------------------------------------------------------------- (a) the exact reference

@pytest.mark.parametrize("k", ["3.7", "3.71"])
def test_fr_colebrook_agrees_with_an_independent_root(k):
    for Re, r in [(4000, 0), (4000, 0.05), (1e5, 1e-4), (3e6, 2e-3), (1e8, 1e-6), (1e8, 0.05)]:
        want = fr_mp_colebrook_x(Re, r, k)
        got = Q.fr_colebrook_x(k)(Q.fr_point(Re, r))
        assert fr_has(got, want), (Re, r)
        assert fr_has(Q.fr_colebrook(k)(Q.fr_point(Re, r)), 1 / want ** 2)
        if r:                                               # the same point in the log coordinates
            env = {"lRe": acb(arb(repr(float(Re))).log()), "lr": acb(arb(repr(float(r))).log())}
            assert fr_has(Q.fr_colebrook_x(k)(env), want, 1e-25)
    env = {"lRe": acb(arb(4000).log()), "u": acb(0)}        # the smooth pipe through the strip coordinate
    assert fr_has(Q.fr_colebrook_x(k)(env), fr_mp_colebrook_x(4000, 0, k), 1e-25)


def test_fr_colebrook_default_is_the_batch_1_reference():
    for Re, r in [(5000, 0.01), (2e5, 3e-5), (1e8, 0.05)]:
        a, b = Q.fr_colebrook_x()(Q.fr_point(Re, r)), P.colebrook_x(Q.fr_point(Re, r))
        assert a.overlaps(b) and float(a.real.rad()) < 1e-30


def test_fr_colebrook_wide_box_encloses_values_and_derivatives():
    """On a wide box the corner enclosure holds every sampled value, and the closed-form jets hold the derivatives
    (compared with mpmath's numerical derivative of the independent root)."""
    g = Q.fr_colebrook_x()
    for (Re, r, hw) in [(7.7e4, 6.7e-4, 0.3), (5e3, 2e-2, 0.2), (2e7, 1e-5, 0.4), (1e6, 0.04, 0.2)]:
        sR, sr = arb(repr(math.log(Re))), arb(repr(math.log(r)))
        BR, Br = acb(sR + arb(0, hw)), acb(sr + arb(0, hw))
        val = g({"lRe": BR, "lr": Br})
        jR = g({"lRe": D1(BR, 1), "lr": Br})
        jr = g({"lRe": BR, "lr": D1(Br, 1)})
        for da, db in [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0), (0.3, -0.7)]:
            a, b = math.log(Re) + 0.999 * hw * da, math.log(r) + 0.999 * hw * db
            x = lambda p, q: fr_mp_colebrook_x(mp.exp(p), mp.exp(q))
            assert fr_has(val, x(a, b))
            assert fr_has(jR.d, mp.diff(lambda p: x(p, b), a), 1e-12)
            assert fr_has(jr.d, mp.diff(lambda q: x(a, q), b), 1e-12)
    # the strip coordinate u = sqrt(r): dx/du = 2u dx/dr
    BR, Bu = acb(arb(repr(math.log(3e6))) + arb(0, 0.2)), acb(arb("0.0005") + arb(0, "0.0005"))
    val, ju = g({"lRe": BR, "u": Bu}), g({"lRe": BR, "u": D1(Bu, 1)})
    for a, u in [(math.log(3e6), 0.0), (math.log(3e6) + 0.19, 0.00099), (math.log(3e6) - 0.19, 0.0004)]:
        assert fr_has(val, fr_mp_colebrook_x(mp.exp(a), mp.mpf(u) ** 2))
        if u:
            assert fr_has(ju.d, mp.diff(lambda v: fr_mp_colebrook_x(mp.exp(a), v ** 2), u), 1e-10)


# --------------------------------------------------------------------------- (d) the lemmas

def test_fr_pow0_encloses_powers_down_to_zero():
    for q in ["1", "1.4", "2.2196", "1.9848"]:
        ball = acb(arb("0.0005") + arb(0, "0.0005"))        # [0, 0.001]
        v, j = Q.fr_pow0(ball, q), Q.fr_pow0(D1(ball, 1), q)
        for u in ["0", "1e-9", "0.0003", "0.001"]:
            assert fr_has(v, mp.mpf(u) ** mp.mpf(q))
            if mp.mpf(u) > 0 or mp.mpf(q) > 1:
                assert fr_has(j.d, mp.mpf(q) * mp.mpf(u) ** (mp.mpf(q) - 1) if mp.mpf(u) > 0 else 0)
    assert Q.fr_pow0(acb(0), "1.5").real.is_zero()
    with pytest.raises(ValueError):
        Q.fr_pow0(acb(arb("0.5")), "0.7")


def test_fr_phi_lemma_encloses_log1p_over_w():
    phi = lambda w: mp.log1p(w) / w if w else mp.mpf(1)
    dphi = lambda w: (w / (1 + w) - mp.log1p(w)) / w ** 2 if w else mp.mpf(-1) / 2
    for lo, hi in [("-0.3", "0.3"), ("-1e-9", "2e-9"), ("0.01", "0.2"), ("-0.5", "-0.1"), ("0", "0")]:
        ball = acb(arb(lo).union(arb(hi)))
        v, j = Q.fr_phi(ball), Q.fr_phi(D1(ball, 1))
        for t in [0, 0.25, 0.5, 1]:
            w = mp.mpf(lo) + (mp.mpf(hi) - mp.mpf(lo)) * t
            assert fr_has(v, phi(w), 1e-25) and fr_has(j.d, dphi(w), 1e-25)
    assert fr_has(Q.fr_phi(acb(0)), 1) and fr_has(Q.fr_phi(acb(arb("1e-12"))), phi(mp.mpf("1e-12")), 1e-36)


def test_fr_serghides_identity_matches_the_printed_quotient_and_covers_its_singular_curve():
    L = mp.log10
    for Re, r in [(2500, 4e-5), (52993, 4e-5), (1e6, 1e-3), (1e8, 0.05), (4000, 0.0)]:
        Rm, rm = mp.mpf(repr(float(Re))), mp.mpf(repr(float(r)))
        A = -2 * L(rm / mp.mpf("3.7") + 12 / Rm)
        B = -2 * L(rm / mp.mpf("3.7") + mp.mpf("2.51") * A / Rm)
        Cc = -2 * L(rm / mp.mpf("3.7") + mp.mpf("2.51") * B / Rm)
        assert fr_has(Q.fr_serghides_x()(Q.fr_point(Re, r)), A - (B - A) ** 2 / (Cc - 2 * B + A), 1e-25)
    # on the curve 2.51 A = 12 the printed quotient is 0/0; the identity form returns A, the continuous extension
    Re = mp.mpf(10000)
    r_star = mp.mpf("3.7") * (mp.mpf(10) ** (-mp.mpf(12) / mp.mpf("2.51") / 2) - 12 / Re)
    ball = {"Re": acb(arb(10000)), "r": acb(arb(mp.nstr(r_star, 38)) + arb(0, "1e-30"))}
    got = Q.fr_serghides_x()(ball)
    assert fr_has(got, mp.mpf(12) / mp.mpf("2.51"), 1e-20) and got.is_finite()
    # and a box across the curve is enclosed (the jet as well)
    env = {"lRe": D1(acb(arb(10000).log() + arb(0, "0.05")), 1), "lr": acb(arb(mp.nstr(mp.log(r_star), 30)) + arb(0, "0.05"))}
    j = Q.fr_serghides_x()(env)
    assert j.v.is_finite() and j.d.is_finite()


# --------------------------------------------------------------------------- (b), (c) every formula, two-sided

def fr_case(k, make, good, bad, box):
    """One generic case: the error is approx/exact - 1 of f, exact = Colebrook with roughness constant k."""
    ex = Q.fr_colebrook(k)
    return {"good": (ex, make(good), None), "bad": (ex, make(bad), None), "coefs": (good, bad), "box": box}


def fr_pb_case(kind, good, bad, box, k="3.71"):
    """One Praks-Brkic case: the error as one callable with Taylor-model derivative enclosures."""
    return {"good": (None, None, Q.fr_pb_err_f(kind, good, k)), "bad": (None, None, Q.fr_pb_err_f(kind, bad, k)),
            "coefs": (good, bad), "box": box}


FR_CASES = {
    # name: printed coefficients, the same with ONE printed digit changed, a small box around the worst point
    "moody": fr_case("3.7", lambda c: Q.fr_moody_f(c), Q.FR_MOODY, ("0.0045", "20000", "1000000"),
                     fr_lbox(4000, 4300, 0.042, 0.05)),
    "jain": fr_case("3.7", lambda c: Q.fr_f(Q.fr_jain_x(c)), Q.FR_JAIN, ("1.14", "31.25", "0.9"),
                    fr_lbox(4000, 4300, 0.018, 0.026)),
    "chen": fr_case("3.7", lambda c: Q.fr_f(Q.fr_chen_x(c)), Q.FR_CHEN,
                    ("3.7065", "5.0452", "1.1098", "2.8257", "5.8506", "0.7981"), fr_lbox(7.2e4, 8.2e4, 6.2e-4, 7.2e-4)),
    "zigrang": fr_case("3.7", lambda c: Q.fr_f(Q.fr_zigrang_x(c)), Q.FR_ZIGRANG, ("3.7", "6.02", "13"),
                       fr_sbox(6.8e4, 7.6e4)),
    "manadilli": fr_case("3.7", lambda c: Q.fr_f(Q.fr_manadilli_x(c)), Q.FR_MANADILLI,
                         ("3.7", "95", "0.983", "86.82"), fr_lbox(4000, 4300, 0.028, 0.042)),
    "romeo": fr_case("3.7", lambda c: Q.fr_f(Q.fr_romeo_x(c)), Q.FR_ROMEO,
                     ("3.7065", "5.0272", "3.827", "4.567", "7.7918", "0.9924", "5.3326", "208.815", "0.9245"),
                     fr_sbox(4000, 4300)),
    "fang": fr_case("3.7", lambda c: Q.fr_fang_f(c), Q.FR_FANG,
                    ("1.613", "0.234", "1.1007", "60.525", "1.1105", "56.291", "1.0612"),
                    fr_lbox(4000, 4300, 0.042, 0.05)),
    "brkic_a": fr_case("3.7", lambda c: Q.fr_f(Q.fr_brkic_a_x(c)), Q.FR_BRKIC, ("1.816", "1.1", "2.28", "3.71"),
                       fr_lbox(4000, 4300, 0.022, 0.034)),
    "brkic_b": fr_case("3.7", lambda c: Q.fr_f(Q.fr_brkic_b_x(c)), Q.FR_BRKIC_B, ("1.716", "1.1", "0.4343", "3.71"),
                       fr_sbox(4000, 4300)),
    "round": fr_case("3.7", lambda c: Q.fr_f(Q.fr_round_x(c)), Q.FR_ROUND, ("1.8", "0.135", "7.5"),
                     fr_lbox(8.5e7, 1e8, 8e-6, 1.3e-5)),
    "pb26": fr_pb_case("26", Q.FR_PB26, ("0.8686", "0.7794", "8.0884", "1.048", "0.332"), fr_sbox(4000, 4300)),
    "pb27": fr_pb_case("27", Q.FR_PB27, ("0.8686", "0.7794", "8.0884", "1.0219", "2.3849"),
                       fr_lbox(1.9e4, 2.35e4, 0.044, 0.05)),
    "pb28": fr_pb_case("28", Q.FR_PB28, ("0.8686", "0.7794", "8.0884", "0.5564", "1.107"),
                       fr_lbox(4600, 5500, 0.044, 0.05)),
    "pb29": fr_pb_case("28", Q.FR_PB29, ("0.8685972", "0.779626", "8.0897", "0.5588", "1.2089"),
                       fr_sbox(8.3e4, 1.05e5)),
    "pb22": fr_pb_case("22", Q.FR_PB22, ("0.8686", "0.7794", "8.0878", "0.00016"), fr_lbox(4000, 4300, 0.017, 0.024)),
    "pb21": fr_pb_case("22", Q.FR_PB21, ("0.8686", "0.7894", "8.0878", "0"), fr_lbox(4000, 4300, 0.017, 0.025)),
    "pb23": fr_pb_case("23", Q.FR_PB23, ("0.8686", "0.7894", "8.0878", "-0.0014"), fr_sbox(4000, 4300)),
    "pb24": fr_pb_case("24", Q.FR_PB24, ("0.8686", "0.7794", "8.0878", "-0.000193"), fr_lbox(8e7, 1e8, 0.04, 0.05)),
    "pb25": fr_pb_case("25", Q.FR_PB25,
                       ("0.86858896", "0.779397", "8.0884", "0.3996", "0.9873", "0.8421", "0.01274", "5.882"),
                       fr_lbox(4000, 4300, 0.042, 0.05)),
    "pb30": fr_pb_case("30", Q.FR_PB30, ("0.868589", "0.7793975", "8.088387", "0.5564", "1.207", "3.0636", "18.58",
                                         "18.5", "169.9", "1260", "18178"), fr_lbox(4000, 4300, 0.04, 0.05)),
    "pb29_vs_3.7": fr_pb_case("28", Q.FR_PB29, ("0.8695972", "0.779626", "8.0897", "0.5588", "1.2079"),
                              fr_lbox(8e7, 1e8, 0.04, 0.05), k="3.7"),
}


@pytest.mark.parametrize("name", list(FR_CASES))
def test_fr_spoiled_coefficients_are_refused(name):
    """On a small box around the worst point: the bound just above the witness value is PROVEN, a bound slightly
    below it is REFUTED on a tiny box at the witness (two-sided), and the formula with one printed digit changed is
    REFUTED at the proven bound."""
    case = FR_CASES[name]
    box = case["box"]
    assert sum(a != b for a, b in zip(*case["coefs"])) == 1
    ex, ap, err = case["good"]
    r = C.certify_ratio(ex, ap, box, error=err, margins=(1.002, 1.01), seconds=60)
    assert r["proven"] and 0 < r["error_at_least"] <= r["bound"] <= 1.0101 * r["error_at_least"]
    w = r["witness"]
    tiny = {q: (max(box[q][0], w[q] - 1e-7 * (box[q][1] - box[q][0])), min(box[q][1], w[q] + 1e-7 * (box[q][1] - box[q][0])))
            for q in box}
    low = C.prove_ratio(ex, ap, 0.999 * r["error_at_least"], tiny, error=err, seconds=30)
    assert not low["proven"] and low.get("refuted")
    ex, ap, err = case["bad"]
    spoiled = C.prove_ratio(ex, ap, r["bound"], box, error=err, seconds=30)
    assert not spoiled["proven"] and spoiled.get("refuted")


def test_fr_pb30_printed_formula_and_the_one_symbol_variant_are_told_apart():
    """Praks and Brkic eq. (30): as printed (169.9 Y^2) the error at Re = 4000, eps/D = 0.04842 is proven above
    3.9e-6, sixteen times the quoted 2.4e-7; with 169.9 x^2 in its place the error on a box around the worst point
    of that variant is proven below the quoted 2.4e-7 and above 2.0e-7 at its witness."""
    at = {"lRe": math.log(4000.0), "lr": math.log(0.04842)}
    assert C.error_at(None, None, at, error=Q.fr_pb_err_f("30", Q.FR_PB30, "3.71")) > 3.9e-6
    box = fr_lbox(5800, 6900, 0.045, 0.05)
    hx = Q.fr_pb_err_f("30x", Q.FR_PB30, "3.71")
    assert C.prove_ratio(None, None, 2.4e-7, box, error=hx, seconds=60)["proven"]
    w = {"lRe": math.log(6323.0), "lr": math.log(0.05)}
    assert 2.0e-7 < C.error_at(None, None, w, error=hx) < 2.4e-7


def test_fr_serghides_error_is_proven_at_a_point():
    """The two point values quoted for Serghides's formula (a skipped candidate) are proven lower bounds."""
    pt = {"lRe": math.log(52993.0), "lr": math.log(4.0e-5) + 1e-12}
    sx = Q.fr_serghides_x()
    ef = C.error_at(Q.fr_colebrook(), Q.fr_f(sx), pt)
    ex = C.error_at(Q.fr_colebrook_x(), sx, pt)
    assert 2.43e-5 < ef < 2.45e-5 and 1.21e-5 < ex < 1.23e-5


# --------------------------------------------------------------------------- the Praks-Brkic error callable

def fr_mp_pb_h(lRe, lr, kind, coefs, k="3.71"):
    """Independent mpmath value of f_approx/f_exact - 1 for a Praks-Brkic formula."""
    Re, r = mp.exp(lRe), mp.exp(lr)
    xe = fr_mp_colebrook_x(Re, r, k)
    c0, cb, ca = [mp.mpf(c) for c in coefs[:3]]
    B = mp.log(Re) - cb
    x = Re * r / ca + B
    Cc = mp.log(x)
    c = [mp.mpf(v) for v in coefs[3:]]
    def y30():
        Yb = -Cc + Cc / (x - c[0] * Cc + c[1])
        return Yb - (x * Yb ** 2 + c[2] * x * Yb + c[3]) / (c[4] * (Yb ** 2 * x ** 2 + x ** 3) + c[5] * Yb ** 2
                                                           + c[6] * x + c[7])
    Y = {"26": lambda: -Cc + c[0] * Cc / (x + c[1]), "27": lambda: -Cc + c[0] * Cc / x + (Cc - c[1]) / x ** 2,
         "28": lambda: -Cc + Cc / (x - c[0] * Cc + c[1]), "22": lambda: -Cc + Cc / x + c[0],
         "23": lambda: -Cc + Cc / x + Cc * (Cc - 2) / (2 * x ** 2) + c[0],
         "24": lambda: -Cc + Cc / x + Cc * (Cc - 2) / (2 * x ** 2) + Cc * (2 * Cc ** 2 - 9 * Cc + 6) / (6 * x ** 3)
         + c[0],
         "25": lambda: -Cc + Cc / x + (c[0] * Cc * (Cc - 1) - c[1]) / (c[2] * x ** 2 + c[3] * x * Cc ** 4 + x + c[4]),
         "30": y30}[kind]()
    return (xe / (c0 * (B + Y))) ** 2 - 1


def test_fr_omega_derivative_polynomials():
    assert [Q.fr_omega_q(n) for n in (1, 2, 3, 4)] == [[1], [1], [1, -2], [1, -8, 6]]
    X = mp.mpf("10.65")
    w = Q.fr_omega(arb("10.65"))
    omega = lambda t: mp.lambertw(mp.exp(t))
    taylor = Q.fr_omega_taylor(w, 6)
    for n in range(1, 7):
        want = mp.diff(omega, X, n) / mp.factorial(n)
        assert fr_has(acb(Q.fr_omega_coeff(w, n)), want, 1e-18) and fr_has(acb(taylor[n]), want, 1e-18)
        bound = Q.fr_omega_coeff_bound(Q.fr_omega(arb("9.5")), Q.fr_omega(arb("12")), n)
        for t in ["9.5", "10.65", "12"]:
            assert fr_has(acb(bound), mp.diff(omega, mp.mpf(t), n) / mp.factorial(n))


@pytest.mark.parametrize("kind,coefs,k", [("28", Q.FR_PB29, "3.71"), ("26", Q.FR_PB26, "3.71"), ("27", Q.FR_PB27, "3.71"),
                                          ("22", Q.FR_PB22, "3.71"), ("28", Q.FR_PB28, "3.7"), ("23", Q.FR_PB23, "3.71"),
                                          ("24", Q.FR_PB24, "3.71"), ("25", Q.FR_PB25, "3.71"), ("30", Q.FR_PB30, "3.71")])
def test_fr_pb_error_callable_encloses_values_and_derivatives(kind, coefs, k):
    """The Taylor-model error callable equals the plain (x_e/x_a)^2 - 1 at points, and on wide boxes its value and
    its two partial derivatives enclose independent mpmath values at sampled points (lemma of Q.fr_pb_err_f)."""
    h = Q.fr_pb_err_f(kind, coefs, k)
    plain = lambda env: (Q.fr_colebrook_x(k)(env) / Q.fr_pb_x(kind, coefs)(env)) ** 2 - 1
    for (Re, r, hw) in [(9.3e4, 1e-5, 0.25), (5e3, 0.04, 0.08), (3e7, 0.02, 0.05), (1e6, 1e-3, 0.1)]:
        a0, b0 = math.log(Re), math.log(r)
        pt = {"lRe": acb(arb(repr(a0))), "lr": acb(arb(repr(b0)))}
        want = fr_mp_pb_h(mp.mpf(repr(a0)), mp.mpf(repr(b0)), kind, coefs, k)       # the same decimal point
        assert h(pt).overlaps(plain(pt)) and fr_has(h(pt), want, 1e-28)
        BR, Br = acb(arb(repr(a0)) + arb(0, hw)), acb(arb(repr(b0)) + arb(0, hw))
        jR, jr = h({"lRe": D1(BR, 1), "lr": Br}), h({"lRe": BR, "lr": D1(Br, 1)})
        for da, db in [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0), (0.4, -0.6)]:
            a, b = a0 + 0.999 * hw * da, b0 + 0.999 * hw * db
            assert fr_has(jR.v, fr_mp_pb_h(a, b, kind, coefs, k), 0)
            assert fr_has(jR.d, mp.diff(lambda p: fr_mp_pb_h(p, b, kind, coefs, k), a), 1e-14)
            assert fr_has(jr.d, mp.diff(lambda q: fr_mp_pb_h(a, q, kind, coefs, k), b), 1e-14)
    # the strip coordinate u = sqrt(r), the smooth pipe included
    BR, Bu = acb(arb(repr(math.log(2e5))) + arb(0, 0.1)), acb(arb("0.0005") + arb(0, "0.0005"))
    ju = h({"lRe": BR, "u": D1(Bu, 1)})
    for a, u in [(math.log(2e5), 0.0005), (math.log(2e5) + 0.09, 0.00099), (math.log(2e5) - 0.09, 1e-6)]:
        f = lambda v: fr_mp_pb_h(a, mp.log(v ** 2), kind, coefs, k)
        assert fr_has(ju.v, f(mp.mpf(u))) and fr_has(ju.d, mp.diff(f, mp.mpf(u)), 1e-12)
    assert fr_has(h({"lRe": acb(arb(4000).log()), "u": acb(0)}),
                  (fr_mp_colebrook_x(4000, 0, k) / mp.mpf(Q.fr_float(Q.fr_pb_x(kind, coefs), 4000, 0))) ** 2 - 1, 1e-13)


def test_fr_approximations_match_plain_floating_point():
    """Each formula as coded agrees with a direct floating-point evaluation of the printed expression."""
    L, ln = math.log10, math.log
    Re, r = 3.2e5, 2.5e-3
    beta = ln(Re / (1.816 * ln(1.1 * Re / ln(1 + 1.1 * Re))))
    A = -2 * L(r / 3.7 + 12 / Re)
    B = -2 * L(r / 3.7 + 2.51 * A / Re)
    Cc = -2 * L(r / 3.7 + 2.51 * B / Re)
    Bp = ln(Re) - 0.7794
    x1 = Re * r / 8.0884 + Bp
    x2 = Re * r / 8.0878 + Bp
    x3 = Re * r / 8.0897 + ln(Re) - 0.779626
    S = 0.124 * Re * r + ln(0.4587 * Re)
    al = (0.744 * ln(Re) - 1.41) / (1 + 1.32 * math.sqrt(r))
    be = r / 3.7 * Re + 2.51 * al
    want = {
        "moody": (Q.fr_x(Q.fr_moody_f()), (0.0055 * (1 + (2e4 * r + 1e6 / Re) ** (1 / 3))) ** -0.5),
        "eck": (Q.fr_eck_x(), -2 * L(r / 3.715 + 15 / Re)),
        "jain": (Q.fr_jain_x(), 1.14 - 2 * L(r + 21.25 / Re ** 0.9)),
        "churchill73": (Q.fr_churchill73_x(), -2 * L(r / 3.71 + (7 / Re) ** 0.9)),
        "round": (Q.fr_round_x(), 1.8 * L(Re / (0.135 * Re * r + 6.5))),
        "manadilli": (Q.fr_manadilli_x(), -2 * L(r / 3.7 + 95 / Re ** 0.983 - 96.82 / Re)),
        "fang": (Q.fr_x(Q.fr_fang_f()),
                 (1.613 / ln(0.234 * r ** 1.1007 - 60.525 / Re ** 1.1105 + 56.291 / Re ** 1.0712) ** 2) ** -0.5),
        "papaevangelou": (Q.fr_x(Q.fr_papaevangelou_f()),
                          ((0.2479 - 0.0000947 * (7 - L(Re)) ** 4) / L(r / 3.615 + 7.366 / Re ** 0.9142) ** 2) ** -0.5),
        "chen": (Q.fr_chen_x(),
                 -2 * L(r / 3.7065 - 5.0452 / Re * L(r ** 1.1098 / 2.8257 + 5.8506 / Re ** 0.8981))),
        "barr": (Q.fr_barr_x(), -2 * L(r / 3.7 + 4.518 * L(Re / 7) / (Re * (1 + Re ** 0.52 / 29 * r ** 0.7)))),
        "zigrang2": (Q.fr_zigrang_x(),
                     -2 * L(r / 3.7 - 5.02 / Re * L(r / 3.7 - 5.02 / Re * L(r / 3.7 + 13 / Re)))),
        "zigrang1": (Q.fr_zigrang_x(steps=1), -2 * L(r / 3.7 - 5.02 / Re * L(r / 3.7 + 13 / Re))),
        "romeo": (Q.fr_romeo_x(), -2 * L(r / 3.7065 - 5.0272 / Re * L(r / 3.827 - 4.567 / Re * L(
            (r / 7.7918) ** 0.9924 + (5.3326 / (208.815 + Re)) ** 0.9345)))),
        "brkic_a": (Q.fr_brkic_a_x(), -2 * L(2.18 * beta / Re + r / 3.71)),
        "brkic_b": (Q.fr_brkic_b_x(), -2 * L(10 ** (-0.4343 * beta) + r / 3.71)),
        "serghides": (Q.fr_serghides_x(), A - (B - A) ** 2 / (Cc - 2 * B + A)),
        "serghides_simple": (Q.fr_serghides_simple_x(), 4.781 - (A - 4.781) ** 2 / (B - 2 * A + 4.781)),
        "sonnad_goudar": (Q.fr_sonnad_goudar_x(), 0.8686 * ln(0.4587 * Re / (S - 0.31) ** (S / (S + 1)))),
        "vatankhah_k": (Q.fr_sonnad_goudar_x(Q.FR_VATANKHAH_K),
                        0.8686 * ln(0.4587 * Re / (S - 0.31) ** (S / (S + 0.9633)))),
        "buzzelli": (Q.fr_buzzelli_x(), al - (al + 2 * L(be / Re)) / (1 + 2.18 / be)),
        "pb26": (Q.fr_pb26_x(), 0.8686 * (Bp - ln(x1) + 1.038 * ln(x1) / (0.332 + x1))),
        "pb27": (Q.fr_pb27_x(), 0.8686 * (Bp - ln(x1) + 1.0119 * ln(x1) / x1 + (ln(x1) - 2.3849) / x1 ** 2)),
        "pb28": (Q.fr_pb28_x(), 0.8686 * (Bp - ln(x1) + ln(x1) / (x1 - 0.5564 * ln(x1) + 1.207))),
        "pb29": (Q.fr_pb28_x(Q.FR_PB29),
                 0.8685972 * (ln(Re) - 0.779626 - ln(x3) + ln(x3) / (x3 - 0.5588 * ln(x3) + 1.2079))),
        "pb22": (Q.fr_pb22_x(), 0.8686 * (Bp - ln(x2) + ln(x2) / x2 + 0.00056)),
    }
    for name, (g, value) in want.items():
        assert abs(Q.fr_float(g, Re, r) / value - 1) < 1e-11, name
        # the same through the log coordinates and through the strip coordinate (r = u^2)
        env = {"lRe": acb(arb(repr(Re)).log()), "lr": acb(arb(repr(r)).log())}
        assert abs(float(Q.fr_ball(g(env)).real.mid()) / value - 1) < 1e-11, name
        env = {"lRe": acb(arb(repr(Re)).log()), "u": acb(arb(repr(r)).sqrt())}
        assert abs(float(Q.fr_ball(g(env)).real.mid()) / value - 1) < 1e-11, name


# ====================================================================================================================
# Section `flow`: Compressible flow, infiltration and open-channel hydraulics
# ====================================================================================================================

# Batch 4, area flow: each exact reference is checked against an independent mpmath calculation, each
# proven bound is checked to be two-sided on a small box, a deliberately spoiled formula (one printed digit changed) is
# refused at the bound the real formula meets, and each lemma's bound covers the true error at sample points.







def fl_pt(name, x):
    return {name: acb(arb(str(x)))}


def fl_inside(b, want, rel=1e-12) -> bool:
    want = mp.mpf(want)
    return bool(acb(b).real.overlaps(arb(mp.nstr(want, 40), float(abs(want)) * rel + 1e-300)))


def fl_num(b):
    return mp.mpf(arb(acb(b).real.mid()).str(40, radius=False))


# ------------------------------------------------------------------ mpmath references (independent formulas)

def fl_mp_cp(M, g="1.4"):
    M, g = mp.mpf(M), mp.mpf(g)
    return ((1 + (g - 1) / 2 * M * M) ** (g / (g - 1)) - 1) * 2 / (g * M * M)


def fl_mp_nu(M):
    """nu(M) for gamma = 7/5, in the textbook form."""
    M = mp.mpf(M)
    return mp.sqrt(6) * mp.atan(mp.sqrt((M * M - 1) / 6)) - mp.atan(mp.sqrt(M * M - 1))


def fl_mp_hall(v, c=Q.FL_HALL):
    A, B, Cc, D, E = (mp.mpf(x) for x in c)
    y = (mp.mpf(v) / (mp.pi / 2 * (mp.sqrt(6) - 1))) ** (mp.mpf(2) / 3)
    return (1 + A * y + B * y ** 2 + Cc * y ** 3) / (1 + D * y + E * y ** 2)


def fl_mp_ga(t):
    """The exact Green-Ampt F(t) by the lower branch of the Lambert W function."""
    return -1 - mp.lambertw(-mp.exp(-1 - mp.mpf(t)), -1).real


def fl_mp_eps(eta):
    """eps(eta) with theta = 2 arccos(1 - 2 eta) (the textbook form, not the atan form of the module)."""
    th = 2 * mp.acos(1 - 2 * mp.mpf(eta))
    return (th - mp.sin(th)) ** 3 / (512 * mp.sin(th / 2))


def fl_mp_eta(eps):
    """The exact critical depth: the root of eps(eta) = eps, by bisection (eps increases with eta)."""
    eps = mp.mpf(eps)
    lo, hi = mp.mpf("1e-12"), 1 - mp.mpf("1e-12")
    for _ in range(150):
        mid = (lo + hi) / 2
        if fl_mp_eps(mid) < eps:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ------------------------------------------------------------------ (a) exact references

def test_fl_isentropic_references_agree_with_mpmath():
    with mp.workdps(40):
        for M in ("0.05", "0.3", "1"):
            assert fl_inside(Q.fl_pitot_cp()(fl_pt("M", M)), fl_mp_cp(M))
            assert fl_inside(Q.fl_density_excess()(fl_pt("M", M)), (1 + mp.mpf("0.2") * mp.mpf(M) ** 2) ** 2.5 - 1)
            assert fl_inside(Q.fl_pitot_velocity_error()(fl_pt("M", M)), mp.sqrt(fl_mp_cp(M)) - 1)
        # the series is the expansion of Cp: agreement to O(M^8) at a small M
        assert abs(fl_num(Q.fl_cp_series()(fl_pt("M", "0.01"))) - fl_mp_cp("0.01")) < mp.mpf("1.3e-21")


def test_fl_prandtl_meyer_reference_and_inverse_agree_with_mpmath():
    with mp.workdps(40):
        for b in ("0.01", "1", "11.99", "1000"):
            M = mp.sqrt(1 + mp.mpf(b) ** 2)
            assert fl_inside(Q.fl_pm_nu()(acb(arb(b))), fl_mp_nu(M), 1e-25)
            assert fl_inside(Q.fl_pm_mach(fl_pt("b", b)), M)
            assert fl_inside(Q.fl_hall()(fl_pt("b", b)), fl_mp_hall(fl_mp_nu(M)), 1e-20)
        # the inverse reading: solve nu(M) = v for M and compare Hall's M at that v
        v = mp.mpf("0.9")
        M = mp.findroot(lambda m: fl_mp_nu(m) - v, 3)
        got = Q.fl_hall()(fl_pt("b", mp.nstr(mp.sqrt(M * M - 1), 35)))
        assert abs(fl_num(got) - fl_mp_hall(v)) < mp.mpf("1e-25")
        assert abs(fl_mp_hall(v) / M - 1) < mp.mpf("5.5e-4")
        assert fl_inside(acb(Q.fl_pm_numax()), mp.pi / 2 * (mp.sqrt(6) - 1))


def test_fl_green_ampt_reference_is_the_lambert_w_solution():
    with mp.workdps(40):
        for t in ("1e-6", "0.0506", "3.698", "1e4"):
            F = fl_mp_ga(t)
            assert abs(F - mp.log(1 + F) - mp.mpf(t)) < mp.mpf("1e-30") * (1 + mp.mpf(t))
            assert fl_inside(Q.fl_ga_time(acb(arb(mp.nstr(F, 38)))), t, 1e-20)
            assert fl_inside(Q.fl_ga_li()(fl_pt("F", mp.nstr(F, 38))),
                             (mp.mpf(t) + mp.sqrt(mp.mpf(t) ** 2 + 8 * mp.mpf(t))) / 2, 1e-20)


def test_fl_circular_reference_is_the_root_of_the_critical_flow_equation():
    with mp.workdps(40):
        for eta in ("0.02", "0.19", "0.5", "0.92", "0.98"):
            assert fl_inside(Q.fl_circ_eps(acb(arb(eta))), fl_mp_eps(eta), 1e-25)
        for eps in ("1e-6", "0.01", "0.3", "2"):
            eta = fl_mp_eta(eps)                                   # an independent root finding
            assert fl_inside(Q.fl_circ_eps(acb(arb(mp.nstr(eta, 38)))), eps, 1e-20)
            want = (1 + mp.mpf("0.77") * mp.mpf(eps) ** -3) ** mp.mpf("-0.085")
            assert fl_inside(Q.fl_circ_swamee()(fl_pt("eta", mp.nstr(eta, 38))), want, 1e-18)
        # shallow limit: eps/eta^4 -> 32/27
        assert abs(fl_mp_eps("1e-9") / mp.mpf("1e-9") ** 4 - mp.mpf(32) / 27) < mp.mpf("1e-8")


# ------------------------------------------------------------------ (b), (c) two-sided bounds and spoiled formulas

def test_fl_density_bound_two_sided_and_spoiled_gamma_refused():
    box = {"M": (0.2, 0.3)}
    assert C.prove_ratio(None, None, 0.04564, box, error=Q.fl_density_excess())["proven"]
    assert C.prove_ratio(None, None, 0.0456, box, error=Q.fl_density_excess())["refuted"]
    assert C.prove_ratio(None, None, 0.04365, box, error=Q.fl_density_drop())["proven"]
    assert C.prove_ratio(None, None, 0.0436, box, error=Q.fl_density_drop())["refuted"]
    assert C.prove_ratio(None, None, 0.04564, box, error=Q.fl_density_excess("1.3"))["refuted"]     # gamma 1.4 -> 1.3


def test_fl_pitot_bound_two_sided_and_spoiled_gamma_refused():
    box = {"M": (0.2, 0.3)}
    vel = Q.fl_pitot_velocity_error()
    assert C.prove_ratio(None, None, 0.0113, box, error=vel)["proven"]
    assert C.prove_ratio(None, None, 0.01128, box, error=vel)["refuted"]
    assert C.prove_ratio(None, None, 0.01, {"M": (0.2, 0.282)}, error=vel)["proven"]
    assert C.prove_ratio(None, None, 0.01, {"M": (0.2, 0.284)}, error=vel)["refuted"]
    assert C.prove_ratio(None, None, 0.02272, box, error=Q.fl_pitot_pressure_error())["proven"]
    assert C.prove_ratio(None, None, 0.0227, box, error=Q.fl_pitot_pressure_error())["refuted"]
    assert C.prove_ratio(None, None, 0.0113, box, error=Q.fl_pitot_velocity_error("1.2"))["refuted"]  # gamma -> 1.2


def test_fl_series_bound_two_sided_and_spoiled_coefficient_refused():
    box = {"M": (0.9, 1)}
    ex = Q.fl_pitot_cp()
    assert C.prove_ratio(ex, Q.fl_cp_series(), 9.347e-6, box, prec=192)["proven"]
    assert C.prove_ratio(ex, Q.fl_cp_series(), 9.33e-6, box, prec=192)["refuted"]
    assert C.prove_ratio(ex, Q.fl_cp_series(Q.FL_IMPACT_SERIES[:2]), 0.0004809, box, prec=192)["proven"]
    assert C.prove_ratio(ex, Q.fl_cp_series(Q.FL_IMPACT_SERIES[:2]), 0.00048, box, prec=192)["refuted"]
    bad = ("1/4", "1/41", "1/1600")                                                    # 1/40 -> 1/41
    assert C.prove_ratio(ex, Q.fl_cp_series(bad), 9.347e-6, box, prec=192)["refuted"]


def test_fl_hall_bound_two_sided_and_spoiled_coefficient_refused():
    box = {"b": (11, 13)}                                    # contains the worst point (M = 12.03), 0.05435%
    assert C.prove_ratio(Q.fl_pm_mach, Q.fl_hall(), 0.0005438, box)["proven"]
    assert C.prove_ratio(Q.fl_pm_mach, Q.fl_hall(), 0.000543, box)["refuted"]
    assert C.prove_ratio(Q.fl_pm_mach, Q.fl_hall(), 0.0005, box)["refuted"]            # the quoted 0.05% itself
    bad = ("1.3594",) + Q.FL_HALL[1:]                                                  # A: 1.3604 -> 1.3594
    assert C.prove_ratio(Q.fl_pm_mach, Q.fl_hall(bad), 0.0005438, box)["refuted"]


def test_fl_hall_angle_bound_two_sided_and_spoiled_coefficient_refused():
    box = {"b": (7, 8.5)}                                    # contains the worst point (M = 7.74), 0.015716 degrees
    assert C.prove_ratio(None, None, 0.01573, box, error=Q.fl_hall_angle_error_deg())["proven"]
    assert C.prove_ratio(None, None, 0.0157, box, error=Q.fl_hall_angle_error_deg())["refuted"]
    assert C.prove_ratio(None, None, 0.015, box, error=Q.fl_hall_angle_error_deg())["refuted"]   # the quoted figure
    bad = Q.FL_HALL[:2] + ("-0.5137",) + Q.FL_HALL[3:]                                 # C: -0.5127 -> -0.5137
    assert C.prove_ratio(None, None, 0.01573, box, error=Q.fl_hall_angle_error_deg(bad))["refuted"]
    with mp.workdps(30):                                     # the error function against mpmath at one point
        M = mp.sqrt(1 + mp.mpf("7.67") ** 2)
        want = (fl_mp_nu(fl_mp_hall(fl_mp_nu(M))) - fl_mp_nu(M)) * 180 / mp.pi
        assert fl_inside(Q.fl_hall_angle_error_deg()(fl_pt("b", "7.67")), want, 1e-15)


def test_fl_green_ampt_bounds_two_sided_and_spoiled_coefficients_refused():
    ex = Q.fl_ga_exact
    box = {"F": (4, 8)}                                      # Li: worst at F = 5.578 (t = 3.70), 7.968%
    assert C.prove_ratio(ex, Q.fl_ga_li(), 0.07973, box)["proven"]
    assert C.prove_ratio(ex, Q.fl_ga_li(), 0.0796, box)["refuted"]
    assert C.prove_ratio(ex, Q.fl_ga_li("7"), 0.07973, box)["refuted"]                 # 8 t -> 7 t
    box = {"F": (0.2, 0.6)}                                  # Stone: worst at F = 0.353 (t = 0.0506), 3.4485%
    assert C.prove_ratio(ex, Q.fl_ga_stone(), 0.03451, box)["proven"]
    assert C.prove_ratio(ex, Q.fl_ga_stone(), 0.0344, box)["refuted"]
    assert C.prove_ratio(ex, Q.fl_ga_stone(("0.2978", "0.7913")), 0.03427, box)["proven"]
    assert C.prove_ratio(ex, Q.fl_ga_stone(("0.3987", "0.7913")), 0.03451, box)["refuted"]         # 0.2987 -> 0.3987
    with mp.workdps(30):                                     # the witness against the Lambert-W solution
        F = fl_mp_ga("3.698")
        assert abs((mp.mpf("3.698") + mp.sqrt(mp.mpf("3.698") ** 2 + 8 * mp.mpf("3.698"))) / 2 / F - 1) > 0.0796


def test_fl_circular_swamee_bounds_two_sided_and_spoiled_coefficient_refused():
    ex, sw = Q.fl_circ_exact, Q.fl_circ_swamee()
    box = {"eta": (0.02, 0.05)}                              # worst at the end eta = 0.02, 1.46366%
    assert C.prove_ratio(ex, sw, 0.01464, box)["proven"]
    assert C.prove_ratio(ex, sw, 0.01463, box)["refuted"]
    bad = Q.fl_circ_swamee(("0.78", "3", "0.085"))                                     # 0.77 -> 0.78
    assert C.prove_ratio(ex, bad, 0.01464, box)["refuted"]
    box = {"eta": (0.15, 0.25)}                              # equation error: worst at eta = 0.188, 5.0637%
    assert C.prove_ratio(None, None, 0.05065, box, error=Q.fl_circ_discharge_error(sw))["proven"]
    assert C.prove_ratio(None, None, 0.0506, box, error=Q.fl_circ_discharge_error(sw))["refuted"]
    bad = Q.fl_circ_swamee(("0.76", "3", "0.085"))                                     # 0.77 -> 0.76
    assert C.prove_ratio(None, None, 0.05065, box, error=Q.fl_circ_discharge_error(bad))["refuted"]
    with mp.workdps(30):                                     # Binh's worked example: Q = 1.55 m3/s, D = 0.75 m: 9.05%
        eps = mp.mpf("1.55") ** 2 / (mp.mpf("9.81") * mp.mpf("0.75") ** 5)
        ea = (1 + mp.mpf("0.77") * eps ** -3) ** mp.mpf("-0.085")
        assert abs(fl_mp_eps(ea) / eps - 1 - mp.mpf("0.0905")) < mp.mpf("1e-4")
        eta = fl_mp_eta(eps)
        got = Q.fl_circ_discharge_error(sw)(fl_pt("eta", mp.nstr(eta, 38)))
        assert fl_inside(got, fl_mp_eps(ea) / eps - 1, 1e-15)


def test_fl_circular_two_term_bounds_two_sided_and_spoiled_coefficient_refused():
    ex = Q.fl_circ_exact
    box = {"eta": (0.95, 0.99)}                              # Vatankhah-Easa: worst at eta = 0.9808, 0.268257%
    assert C.prove_ratio(ex, Q.fl_circ_vatankhah_easa(), 0.002684, box)["proven"]
    assert C.prove_ratio(ex, Q.fl_circ_vatankhah_easa(), 0.00268, box)["refuted"]
    bad = ("13.7",) + Q.FL_CIRC_VE[1:]                                                 # 13.6 -> 13.7
    assert C.prove_ratio(ex, Q.fl_circ_vatankhah_easa(bad), 0.002684, box)["refuted"]
    box = {"eta": (0.015, 0.035)}                            # Shang et al.: worst at eta = 0.0234, 0.182238%
    assert C.prove_ratio(ex, Q.fl_circ_shang(), 0.001824, box)["proven"]
    assert C.prove_ratio(ex, Q.fl_circ_shang(), 0.00182, box)["refuted"]               # the quoted 0.182% itself
    bad = ("3.84",) + Q.FL_CIRC_SHANG[1:]                                              # 3.83 -> 3.84
    assert C.prove_ratio(ex, Q.fl_circ_shang(bad), 0.001824, box)["refuted"]
    with mp.workdps(30):
        e = fl_mp_eps("0.0234")
        want = (1 + mp.mpf("3.83") * e ** mp.mpf("-2.1454") - mp.mpf("3.2") * e ** mp.mpf("-2.1")) ** mp.mpf("-0.115")
        assert fl_inside(Q.fl_circ_shang()(fl_pt("eta", "0.0234")), want, 1e-18)


def test_fl_circular_vatankhah_bound_two_sided_and_spoiled_coefficient_refused():
    ex = Q.fl_circ_exact
    box = {"eta": (0.85, 0.92)}                              # worst at the end eta = 0.92, 0.248998%
    assert C.prove_ratio(ex, Q.fl_circ_vatankhah(), 0.00249, box)["proven"]
    assert C.prove_ratio(ex, Q.fl_circ_vatankhah(), 0.002489, box)["refuted"]
    bad = ("0.9574",) + Q.FL_CIRC_VAT[1:]                                              # 0.9584 -> 0.9574
    assert C.prove_ratio(ex, Q.fl_circ_vatankhah(bad), 0.00249, box)["refuted"]


# ------------------------------------------------------------------ (d) lemmas

def test_fl_cp_small_lemma_covers_the_true_errors():
    with mp.workdps(40):
        for terms in (3, 2, 1):
            coefs = Q.FL_IMPACT_SERIES[:terms]
            lem = Q.fl_cp_small_lemma(1e-3, coefs=coefs)
            for M in ("1e-3", "3e-4", "1e-6"):
                cp = fl_mp_cp(M)
                S = 1 + sum(mp.mpf(1) / d * mp.mpf(M) ** (2 * i + 2) for i, d in enumerate((4, 40, 1600)[:terms]))
                assert 0 < cp - 1 <= lem["cp_minus_1"]
                assert 0 < mp.sqrt(cp) - 1 <= lem["velocity"]
                assert abs(S / cp - 1) <= lem["series"]
        assert Q.fl_cp_small_lemma(1e-3)["series"] < 9e-6
    with pytest.raises(ValueError):
        Q.fl_cp_small_lemma(1e-3, gamma="3")                  # b = 1.5 < 2: the lemma does not apply


def test_fl_hall_lemmas_cover_the_true_errors_and_refuse_other_coefficients():
    sm, lg = Q.fl_hall_small_lemma(1e-3), Q.fl_hall_large_lemma(1e6)
    assert sm["bound"] < 1e-6 and lg["bound"] < 1e-5 and sm["bound_deg"] < 1e-6 and lg["bound_deg"] < 1e-3
    with mp.workdps(60):
        for b, lem in (("1e-3", sm), ("1e-5", sm), ("1e6", lg), ("1e9", lg)):
            M = mp.sqrt(1 + mp.mpf(b) ** 2)
            Mh = fl_mp_hall(fl_mp_nu(M))
            assert abs(Mh / M - 1) <= lem["bound"]
            assert abs(fl_mp_nu(Mh) - fl_mp_nu(M)) * 180 / mp.pi <= lem["bound_deg"]
    with pytest.raises(ValueError):                          # 1 + D + E != 0: the pole is not at nu_max
        Q.fl_hall_large_lemma(1e6, Q.FL_HALL[:3] + ("-0.6723", "-0.3278"))


def test_fl_green_ampt_lemmas_cover_the_true_errors():
    with mp.workdps(40):
        for kind, f in (("li", lambda t: (t + mp.sqrt(t * t + 8 * t)) / 2),
                        ("stone", lambda t: t + mp.sqrt(2 * t) - mp.mpf("0.2987") * t ** mp.mpf("0.7913"))):
            small, large = Q.fl_ga_small_lemma(kind, 1e-6), Q.fl_ga_large_lemma(kind, 1e8)
            for F, lem in (("1e-6", small), ("1e-9", small), ("1e8", large), ("1e12", large)):
                F = mp.mpf(F)
                t = F - mp.log1p(F)
                assert abs(f(t) / F - 1) <= lem["bound"]
        assert Q.fl_ga_small_lemma("stone", 1e-6)["bound"] < 1e-4 and Q.fl_ga_large_lemma("stone", 1e8)["bound"] < 0.01


def test_fl_circular_lemmas_cover_the_true_errors():
    with mp.workdps(50):
        cases = (("one", Q.FL_CIRC_SWAMEE, lambda e: (1 + mp.mpf("0.77") * e ** -3) ** mp.mpf("-0.085")),
                 ("two", Q.FL_CIRC_VE, lambda e: (1 + mp.mpf("13.6") * e ** mp.mpf("-2.1135")
                                                  - 13 * e ** mp.mpf("-2.1")) ** mp.mpf("-0.1156")),
                 ("two", Q.FL_CIRC_SHANG, lambda e: (1 + mp.mpf("3.83") * e ** mp.mpf("-2.1454")
                                                     - mp.mpf("3.2") * e ** mp.mpf("-2.1")) ** mp.mpf("-0.115")))
        for kind, coefs, f in cases:
            lem = Q.fl_circ_top_lemma(kind, coefs, "0.999999")
            assert lem["bound"] < 2e-5
            for eta in ("0.999999", "0.99999999", "0.999999999999"):
                assert abs(f(fl_mp_eps(eta)) / mp.mpf(eta) - 1) <= lem["bound"]
        lem = Q.fl_circ_shallow_lemma("1e-7")
        assert lem["bound"] < 2e-5
        va = lambda e: mp.mpf("0.9584") * e ** mp.mpf("0.25") * (
            1 + mp.mpf("0.0106") * e ** mp.mpf("0.26") - mp.mpf("0.0132") * e ** mp.mpf("1.863")) ** mp.mpf("10.022")
        for eta in ("1e-7", "1e-10", "1e-15"):
            assert abs(va(fl_mp_eps(eta)) / mp.mpf(eta) - 1) <= lem["bound"]
    with pytest.raises(ValueError):                          # leading exponent not 1/4: the lemma does not apply
        Q.fl_circ_shallow_lemma("1e-7", ("0.9584", "0.26") + Q.FL_CIRC_VAT[2:])


# ====================================================================================================================
# Section `heat`: Heat transfer: one-term series, lumped capacitance, fins, Stefan problem
# ====================================================================================================================

# Batch 4, area `heat`: each exact reference is checked against an independent mpmath calculation, each
# proven bound is checked to be two-sided on a small box, a deliberately spoiled coefficient is refused, and each
# lemma's bound is checked against the true error at sample points.
#
#





def ht_num(b) -> float:
    return float(acb(b.v if isinstance(b, C.D1) else b).real.mid())


def ht_inside(b, want, rel: float = 1e-12) -> bool:
    return bool(acb(b).real.overlaps(arb(repr(float(want)), abs(float(want)) * rel + 1e-300)))


def ht_env(**kw):
    return {k: acb(arb(repr(float(v)))) for k, v in kw.items()}


def ht_theta_mp(geom: str, Bi: float, Fo: float, x: int, N: int = 14):
    """The series by mpmath: eigenvalues by a bracketing root finder on each branch, N terms."""
    with mp.workdps(30):
        Bi, Fo, tot = mp.mpf(repr(Bi)), mp.mpf(repr(Fo)), mp.mpf(0)
        for n in range(1, N + 1):
            if geom == "cyl":
                lo = mp.mpf(0) if n == 1 else mp.besseljzero(1, n - 1)
                z = mp.findroot(lambda t: t * mp.besselj(1, t) - Bi * mp.besselj(0, t),
                                (lo + mp.mpf("1e-12"), mp.besseljzero(0, n) - mp.mpf("1e-12")), solver="illinois")
                c, ph = 2 * mp.besselj(1, z) / (z * (mp.besselj(0, z) ** 2 + mp.besselj(1, z) ** 2)), mp.besselj(0, z)
            elif geom == "sph":
                z = mp.findroot(lambda t: (1 - Bi) * mp.sin(t) - t * mp.cos(t),
                                ((n - 1) * mp.pi + mp.mpf("1e-12"), n * mp.pi - mp.mpf("1e-12")), solver="illinois")
                c, ph = 4 * (mp.sin(z) - z * mp.cos(z)) / (2 * z - mp.sin(2 * z)), mp.sin(z) / z
            else:
                z = mp.findroot(lambda t: t * mp.sin(t) - Bi * mp.cos(t),
                                ((n - 1) * mp.pi + mp.mpf("1e-12"), (n - 1) * mp.pi + mp.pi / 2 - mp.mpf("1e-12")),
                                solver="illinois")
                c, ph = 4 * mp.sin(z) / (2 * z + mp.sin(2 * z)), mp.cos(z)
            tot += c * mp.exp(-z * z * Fo) * (ph if x else 1)
        return tot


# ------------------------------------------------------------------ Bessel enclosures and classical facts

def test_ht_bessel_pair_encloses_on_wide_balls():
    for mid, rad in ((0.7, 0.2), (3.0, 0.4), (11.0, 0.05), (25.0, 1e-9)):
        j0, j1 = Q.ht_j01_ball(acb(arb(mid, rad)))
        for t in (mid - rad, mid - rad / 3, mid, mid + rad / 2, mid + rad):
            assert j0.real.contains(arb(mp.besselj(0, t))) or ht_inside(j0, mp.besselj(0, t), 1e-13)
            assert j1.real.contains(arb(mp.besselj(1, t))) or ht_inside(j1, mp.besselj(1, t), 1e-13)
        assert float(j0.real.rad()) < 2 * rad and float(j1.real.rad()) < 2 * rad


def test_ht_bessel_zero_enclosures_quoted_in_the_docstring():
    """(n - 1/4) pi < j_(0,n) < (n - 1/8) pi and (k + 1/8) pi < j_(1,k) < (k + 1/4) pi, checked for the first few."""
    for n in range(1, 13):
        assert (n - 0.25) * mp.pi < mp.besseljzero(0, n) < (n - 0.125) * mp.pi
        assert (n + 0.125) * mp.pi < mp.besseljzero(1, n) < (n + 0.25) * mp.pi


def test_ht_cylinder_coefficient_constant():
    """x^2 (J0^2 + J1^2) rises with x, and pi sqrt(J0(pi)^2 + J1(pi)^2) > 1.25 (so |C_n| <= 1.6 for n >= 2)."""
    g = lambda t: t * t * (mp.besselj(0, t) ** 2 + mp.besselj(1, t) ** 2)
    xs = [0.5 * k for k in range(1, 80)]
    assert all(g(a) <= g(b) for a, b in zip(xs, xs[1:]))
    assert mp.pi * mp.sqrt(mp.besselj(0, mp.pi) ** 2 + mp.besselj(1, mp.pi) ** 2) > 1.25
    for Bi in (0.01, 1.0, 100.0):
        for n in range(2, 7):
            z = Q.ht_eigenvalue("cyl", acb(arb(repr(Bi))), n)
            assert abs(ht_num(Q.ht_coef("cyl", z))) <= 1.6
            assert abs(ht_num(Q.ht_coef("sph", Q.ht_eigenvalue("sph", acb(arb(repr(Bi))), n)))) <= 3.2


# ------------------------------------------------------------------ transient conduction

def test_ht_series_matches_mpmath():
    for geom in ("cyl", "sph", "wall"):
        for Bi, Fo in ((0.1, 0.3), (3.0, 0.2), (40.0, 0.25)):
            for x in (0, 1):
                assert ht_inside(Q.ht_theta(geom, x, 8)(ht_env(Bi=Bi, Fo=Fo)), ht_theta_mp(geom, Bi, Fo, x), 1e-11)


def test_ht_ratio_form_agrees_with_the_direct_form():
    for geom in ("cyl", "sph", "wall"):
        e = ht_env(Bi=2.0, Fo=0.21)
        t1c, Rc, t1s, Rs = Q.ht_series(geom, e["Bi"], e["Fo"], 6)
        assert ht_inside(Q.ht_one_term_error(geom, 0, 6)(e), ht_num(-Rc / (t1c + Rc)), 1e-9)
        assert ht_inside(Q.ht_one_term_error(geom, 1, 6)(e), ht_num(-Rs / (t1s + Rs)), 1e-9)
        tc, ts = t1c + Rc, t1s + Rs
        assert ht_inside(Q.ht_spread(geom, 6)(e), ht_num((tc - ts) / tc), 1e-9)


def test_ht_rest_bound_covers_the_next_terms():
    for geom in ("cyl", "sph", "wall"):
        Bi, Fo, N = acb(arb("5")), acb(arb("0.08")), 6
        T = float(Q.ht_rest(geom, Bi, Fo, N).real.rad()) + abs(ht_num(Q.ht_rest(geom, Bi, Fo, N)))
        for x in (0, 1):
            nxt = sum(abs(ht_num(Q.ht_coef(geom, z) * (-(z * z) * Fo).exp() * (Q.ht_shape(geom, z) if x else 1)))
                      for z in (Q.ht_eigenvalue(geom, Bi, n) for n in range(N + 1, N + 6)))
            assert nxt <= T


def test_ht_one_term_two_sided_and_spoiled():
    """Sphere, centre: the proven bound holds on a box around the worst point (Bi about 3.10, Fo = 0.2), a slightly
    smaller bound is refuted, and a spoiled leading coefficient of C_1 (4 -> 4.1) is refused. Cylinder: the same
    with 2 -> 2.1 on a smaller box."""
    box = {"Bi": (2.9, 3.3), "Fo": (0.2, 0.21)}
    assert C.prove_ratio(None, None, 0.01034, box, log=["Bi"], error=Q.ht_one_term_error("sph", 0))["proven"]
    assert C.prove_ratio(None, None, 0.0103, box, log=["Bi"], error=Q.ht_one_term_error("sph", 0))["refuted"]
    assert C.prove_ratio(None, None, 0.01034, box, log=["Bi"],
                         error=Q.ht_one_term_error("sph", 0, lead="4.1"))["refuted"]
    box = {"Bi": (2.55, 2.65), "Fo": (0.2, 0.203)}
    assert C.prove_ratio(None, None, 0.01606, box, log=["Bi"], error=Q.ht_one_term_error("cyl", 0))["proven"]
    assert C.prove_ratio(None, None, 0.0160, box, log=["Bi"], error=Q.ht_one_term_error("cyl", 0))["refuted"]
    assert C.prove_ratio(None, None, 0.01606, box, log=["Bi"],
                         error=Q.ht_one_term_error("cyl", 0, lead="2.1"))["refuted"]


def test_ht_one_term_tail_lemma_covers_the_true_error():
    for geom in ("cyl", "sph"):
        for x in (0, 1):
            lem = Q.ht_one_term_tail_lemma(geom, 10.0, x, 0.01, 100.0)
            assert lem["bound"] < 1e-30
            for Bi in (0.01, 1.0, 100.0):
                e = ht_env(Bi=Bi, Fo=10.0)
                assert float(abs(acb(Q.ht_one_term_error(geom, x)(e)).real).upper()) <= lem["bound"]
                assert float(abs(acb(Q.ht_one_term_abs_error(geom, x)(e)).real).upper()) <= lem["abs_bound"]


# ------------------------------------------------------------------ lumped capacitance

def test_ht_spread_two_sided_and_spoiled():
    """Sphere, Bi = h r0/k up to 0.1: the bound holds on a box next to the limit of the range, a slightly smaller
    one is refuted, and with the criterion spoiled (0.1 -> 0.11) the bound is refused."""
    box = {"Bi": (0.09, 0.1), "Fo": (1.0, 3.0)}
    assert C.prove_ratio(None, None, 0.04832, box, log=["Bi", "Fo"], error=Q.ht_spread("sph", 6))["proven"]
    assert C.prove_ratio(None, None, 0.0482, box, log=["Bi", "Fo"], error=Q.ht_spread("sph", 6))["refuted"]
    spoiled = {"Bi": (0.09, 0.11), "Fo": (1.0, 3.0)}
    assert C.prove_ratio(None, None, 0.04832, spoiled, log=["Bi", "Fo"], error=Q.ht_spread("sph", 6))["refuted"]


def test_ht_spread_lemmas_cover_the_true_spread():
    for geom, bmax in (("wall", 0.1), ("cyl", 0.2), ("sph", 0.3)):
        small_bi = Q.ht_spread_small_bi_lemma(geom, 0.001)["bound"]
        for Bi, Fo in ((0.001, 0.5), (0.0004, 30.0)):
            assert ht_num(Q.ht_spread(geom, 6)(ht_env(Bi=Bi, Fo=Fo))) <= small_bi
        small_fo = Q.ht_spread_small_fo_lemma(geom, 0.08, bmax, 6)["bound"]
        for Bi, Fo in ((bmax, 0.08), (bmax, 0.03), (bmax / 3, 0.05)):
            assert 0 <= ht_num(Q.ht_spread(geom, 12)(ht_env(Bi=Bi, Fo=Fo))) <= small_fo
        large_fo = Q.ht_spread_large_fo_lemma(geom, 10.0, 0.001, bmax)["bound"]
        for Bi, Fo in ((bmax, 10.0), (bmax, 40.0), (bmax / 2, 15.0)):
            assert ht_num(Q.ht_spread(geom, 6)(ht_env(Bi=Bi, Fo=Fo))) <= large_fo
        assert abs(large_fo - ht_num(Q.ht_spread_limit(geom, bmax))) < 1e-12


# ------------------------------------------------------------------ fins

def ht_eta_mp(rho: float, w: float):
    with mp.workdps(30):
        rho, w = mp.mpf(repr(rho)), mp.mpf(repr(w))
        a = w / (rho - 1)
        b = a * rho
        num = mp.besselk(1, a) * mp.besseli(1, b) - mp.besseli(1, a) * mp.besselk(1, b)
        den = mp.besseli(0, a) * mp.besselk(1, b) + mp.besselk(0, a) * mp.besseli(1, b)
        return 2 * num / (a * (rho * rho - 1) * den)


def test_ht_annular_efficiency_matches_mpmath():
    for rho, w in ((1.1, 1.9), (1.5, 1.0), (3.0, 0.7), (8.0, 1.1)):
        assert ht_inside(Q.ht_annular_eta(*ht_env(rho=rho, w=w).values()), ht_eta_mp(rho, w), 1e-12)
        for scaled in (True, False):                       # the plain and the exponentially scaled form agree
            assert ht_inside(Q.ht_annular_eta(*ht_env(rho=rho, w=w).values(), scaled), ht_eta_mp(rho, w), 1e-12)
    for scaled in (True, False):
        wide = Q.ht_annular_eta(acb(arb(3.0, 0.01)), acb(arb(0.7, 0.01)), scaled)
        assert all(wide.real.contains(arb(ht_eta_mp(r, w))) for r in (2.99, 3.0, 3.01) for w in (0.69, 0.7, 0.71))
        jet = Q.ht_annular_eta(acb(arb(3.0, 1e-9)), C.D1(acb(arb(0.7, 1e-9)), 1), scaled)
        slope = (ht_eta_mp(3.0, 0.7 + 1e-6) - ht_eta_mp(3.0, 0.7 - 1e-6)) / 2e-6
        assert abs(ht_num(jet.d) - float(slope)) < 1e-7


def test_ht_schmidt_two_sided_and_spoiled():
    """Around the worst point (R/r about 3.23, s about 0.519): the proven bound holds, a smaller one is refuted,
    and the formula with 0.35 spoiled to 0.25 is refused."""
    box = {"rho": (3.1, 3.35), "s": (0.5, 0.54)}
    assert C.prove_ratio(None, None, 0.01208, box, error=Q.ht_schmidt_abs_error())["proven"]
    assert C.prove_ratio(None, None, 0.01195, box, error=Q.ht_schmidt_abs_error())["refuted"]
    assert C.prove_ratio(None, None, 0.01208, box, error=Q.ht_schmidt_abs_error(("0.25",)))["refuted"]


def test_ht_schmidt_cap_and_small_w_lemma():
    for rho in (1.5, 2.0, 5.0, 8.0):
        e = ht_num(Q.ht_schmidt_cap_error(ht_env(rho=rho)))
        assert -0.03 <= e <= 0.03
        w_cap = ht_num(Q.ht_schmidt_cap(acb(arb(repr(rho)))))
        assert ht_eta_mp(rho, w_cap) <= 0.5 <= ht_eta_mp(rho, 0.9 * w_cap)
    lem = Q.ht_schmidt_small_w_lemma("1.5", "8", "0.01")
    assert lem["bound"] < 0.005
    for rho in (1.5, 3.0, 8.0):
        for s in (0.01, 0.003):
            assert abs(ht_num(Q.ht_schmidt_abs_error()(ht_env(rho=rho, s=s)))) <= lem["bound"]
            w = s * ht_num(Q.ht_schmidt_cap(acb(arb(repr(rho)))))
            assert 1 - ht_eta_mp(rho, w) <= w * w * rho * rho / (2 * (rho - 1))


def test_ht_tip_exact_matches_mpmath_and_lemma():
    for u, b in ((0.0, 0.5), (0.3, 0.0625), (2.0, 0.2)):
        e = mp.sqrt(mp.mpf(repr(b)) / 2)
        assert ht_inside(Q.ht_tip_exact(ht_env(u=u, b=b)), mp.tanh(u + mp.atanh(e)), 1e-13)
        assert ht_inside(Q.ht_tip_corrected(ht_env(u=u, b=b)), mp.tanh(u + e), 1e-13)
    for bmax in ("0.5", "0.0625"):
        lem = Q.ht_tip_lemma(bmax)
        for u, b in ((0.0, float(bmax)), (7.0, float(bmax)), (0.3, 1e-5), (50.0, 0.01)):
            err = 1 - ht_num(Q.ht_tip_corrected(ht_env(u=u, b=b))) / ht_num(Q.ht_tip_exact(ht_env(u=u, b=b)))
            assert -1e-12 <= err <= lem["bound"] + 1e-12


def test_ht_tip_two_sided_and_spoiled():
    """Holman's range (h t/k <= 0.5): the bound holds on a box at the corner mL = 0, a smaller one is refuted, and
    the corrected length with t/2 spoiled to 0.4 t is refused."""
    box = {"u": (0.0, 0.2), "b": (0.4, 0.5)}
    assert C.prove_ratio(Q.ht_tip_exact, Q.ht_tip_corrected, 0.07581, box)["proven"]
    assert C.prove_ratio(Q.ht_tip_exact, Q.ht_tip_corrected, 0.0757, box)["refuted"]
    assert C.prove_ratio(Q.ht_tip_exact, Q.ht_tip_corrected_with("0.4"), 0.07581, box)["refuted"]


# ------------------------------------------------------------------ Stefan problem

def test_ht_stefan_root_matches_mpmath():
    for S in (0.05, 1.0, 4.0):
        with mp.workdps(30):
            want = mp.findroot(lambda t: t * mp.exp(t * t) * mp.erf(t) - mp.mpf(repr(S)) / mp.sqrt(mp.pi), 0.5)
        assert ht_inside(Q.ht_stefan_lambda({"S": acb(arb(repr(S)))}), want, 1e-12)
    jet = Q.ht_stefan_lambda({"S": C.D1(acb(arb(1.0, 0.01)), 1)})
    assert jet.d.real.contains(arb(repr(float(mp.diff(lambda s: mp.findroot(
        lambda t: t * mp.exp(t * t) * mp.erf(t) - s / mp.sqrt(mp.pi), 0.6), 1.0)))))


def test_ht_stefan_two_sided_and_spoiled():
    """Ste up to 1: the bound holds next to the end of the range, a smaller one is refuted, and the quasi-steady
    form with its 2 spoiled to 1.9 is refused."""
    box = {"S": (0.9, 1.0)}
    assert C.prove_ratio(Q.ht_stefan_lambda, Q.ht_stefan_quasi_steady, 0.1405, box)["proven"]
    assert C.prove_ratio(Q.ht_stefan_lambda, Q.ht_stefan_quasi_steady, 0.1400, box)["refuted"]
    assert C.prove_ratio(Q.ht_stefan_lambda, Q.ht_stefan_quasi_steady_with(("1.9",)), 0.1405, box)["refuted"]


def test_ht_stefan_small_lemma_covers_the_true_error():
    lem = Q.ht_stefan_small_lemma("1e-4")
    assert lem["bound"] < 1e-4
    for S in ("1e-4", "3e-6", "1e-9"):
        e = {"S": acb(arb(S))}
        err = ht_num(Q.ht_stefan_quasi_steady(e) / Q.ht_stefan_lambda(e) - 1)
        assert 0 <= err <= lem["bound"]


# ====================================================================================================================
# Section `mech`: Pendulum period, ellipse perimeter, column effective-length factors
# ====================================================================================================================

# Batch 4, area mech: the exact references agree with independent mpmath calculations, every proven
# bound is two-sided on a small box around its worst point, a spoiled coefficient is refused at the proven bound, and
# each lemma's bound covers the true error at sample points of its range.








def me_num(b) -> float:
    return float(acb(b).real.mid())


def me_inside(b, want, rel: float = 1e-12) -> bool:
    return bool(acb(b).real.overlaps(arb(repr(float(want)), abs(float(want)) * rel + 1e-300)))


def me_err(exact, approx, point) -> float:
    """|approx/exact - 1| at a point, from a direct ball evaluation (the upper end of the ball)."""
    env = {k: acb(arb(repr(v))) for k, v in point.items()}
    return float(abs(acb(approx(env)) / acb(exact(env)) - 1).real.upper())


# ------------------------------------------------------------------ exact references against mpmath

def test_me_pendulum_exact_matches_mpmath():
    for deg in (1, 22, 90, 163.1, 179.37):
        with mp.workdps(30):
            want = 2 / mp.pi * mp.ellipk(mp.sin(mp.radians(deg) / 2) ** 2)
            # an independent route: the arithmetic-geometric mean, T/T0 = 1/agm(1, cos(theta0/2))
            assert abs(want - 1 / mp.agm(1, mp.cos(mp.radians(deg) / 2))) < mp.mpf(10) ** -25
        assert me_inside(Q.me_pend_exact({"d": acb(arb(repr(deg)))}), want)
    for a in (1e-6, 0.01, 0.1):
        with mp.workdps(30):
            want = 1 / mp.agm(1, mp.mpf(a))
        assert me_inside(Q.me_pend_exact_a({"a": acb(arb(repr(a)))}), want, 1e-11)


def test_me_ellipse_exact_matches_mpmath():
    for x in (1e-9, 0.01, 0.2, 0.5, 1.0):
        with mp.workdps(30):
            xx = mp.mpf(x)
            want = 4 * mp.quad(lambda t: mp.sqrt(mp.cos(t) ** 2 + xx * xx * mp.sin(t) ** 2), [0, mp.pi / 4, mp.pi / 2,
                                                                                               ]) \
                if x >= 0.01 else 4 * mp.ellipe(1 - xx * xx)
        assert me_inside(Q.me_ell_exact({"x": acb(arb(repr(x)))}), want, 1e-11)


def me_k_braced_mp(GA: float, GB: float):
    """K of the braced column straight from Dumonteil's Eq. 2 (independent of the module's rearrangement)."""
    with mp.workdps(30):
        f = lambda K: (GA * GB / 4 * (mp.pi / K) ** 2 + (GA + GB) / 2 * (1 - (mp.pi / K) / mp.tan(mp.pi / K))
                       + 2 * mp.tan(mp.pi / (2 * K)) / (mp.pi / K) - 1)
        return mp.findroot(f, (0.52, 0.98), solver="anderson")


def me_k_sway_mp(GA: float, GB: float):
    """K of the sway column straight from Dumonteil's Eq. 7."""
    with mp.workdps(30):
        f = lambda K: (GA * GB * (mp.pi / K) ** 2 - 36) / (6 * (GA + GB)) - (mp.pi / K) / mp.tan(mp.pi / K)
        return mp.findroot(f, (1.02, 20), solver="anderson")


def test_me_k_exact_matches_mpmath_and_dumonteils_tables():
    g2a = lambda G: acb(arb(repr(G)) / (1 + arb(repr(G))))
    for GA, GB in ((0.1, 0.4), (1.0, 1.0), (0.5, 4.5), (5.0, 5.0), (2.5, 7.5)):
        env = {"a": g2a(GA), "b": g2a(GB)}
        assert me_inside(Q.me_kb_exact(env), me_k_braced_mp(GA, GB), 1e-10)
        assert me_inside(Q.me_ks_exact(env), me_k_sway_mp(GA, GB), 1e-10)
    # the exact values printed by Dumonteil 1992 (Table 1) and in the 1993 correction (Table 2), to 3 decimals
    for (GA, GB), kb, ks in (((0.1, 0.4), 0.603, 1.083), ((1.0, 1.0), 0.774, 1.317), ((5.0, 5.0), 0.930, 2.228)):
        env = {"a": g2a(GA), "b": g2a(GB)}
        assert abs(me_num(Q.me_kb_exact(env)) - kb) < 6e-4 and abs(me_num(Q.me_ks_exact(env)) - ks) < 6e-4
    # the limits: both ends fixed, both ends hinged (braced), fixed-hinged (sway, K = 2)
    assert me_inside(Q.me_kb_exact({"a": acb(0), "b": acb(0)}), 0.5) and me_inside(
        Q.me_kb_exact({"a": acb(1), "b": acb(1)}), 1.0)
    assert me_inside(Q.me_ks_exact({"a": acb(0), "b": acb(0)}), 1.0) and me_inside(
        Q.me_ks_exact({"a": acb(0), "b": acb(1)}), 2.0)


def test_me_k_braced_root_is_the_only_one_between_pi_and_2pi():
    """A float check (a measurement, not a proof) that the rearranged braced equation changes sign exactly once
    for pi < u < 2 pi, so the root the interval Newton method encloses is the chart's K."""
    for i in range(1, 10):
        for j in range(i, 10):
            a, b = i / 10, j / 10
            s, q = a + b - 2 * a * b, (1 - a) * (1 - b)
            F = lambda u: (a * b / 4 * u * u * math.sin(u) + s / 2 * (math.sin(u) - u * math.cos(u))
                           + q * (2 * (1 - math.cos(u)) / u - math.sin(u)))
            us = [math.pi + (math.pi - 2e-6) * k / 600 + 1e-6 for k in range(601)]
            signs = [F(u) > 0 for u in us]
            assert sum(1 for x, y in zip(signs, signs[1:]) if x != y) == 1
            assert math.pi < Q.me_kb_u_float(a, b) < 2 * math.pi


def test_me_k_sway_charts_agree():
    """Chart 2 (p = 1/G_A, r = 1/G_B) gives the same error as chart 1 (a, b) at shared points."""
    for GA, GB in ((10.0, 20.0), (9.0, 9.0), (12.5, 100.0)):
        e1 = Q.me_ks_rel_error()({"a": acb(arb(repr(GA)) / (1 + arb(repr(GA)))),
                                  "b": acb(arb(repr(GB)) / (1 + arb(repr(GB))))})
        e2 = Q.me_ks2_rel_error()({"p": acb(1 / arb(repr(GA))), "r": acb(1 / arb(repr(GB)))})
        assert acb(e1).real.overlaps(acb(e2).real) and abs(me_num(e1) - me_num(e2)) < 1e-20
    lim = Q.me_ks2_rel_error()({"p": acb(0), "r": acb(0)})            # both ends hinged: sqrt(9.6)/pi - 1
    assert me_inside(lim, math.sqrt(9.6) / math.pi - 1, 1e-12)


# ------------------------------------------------------------------ pendulum: two-sided bounds, spoiled formulas

ME_PEND_CASES = [
    # name, formula, spoiled formula, upper end of the range (degrees), proven bound
    ("small-angle", Q.me_pend_small, lambda env: Q.me_n("0.999"), 22, 0.00920817),
    ("Bernoulli", Q.me_pend_bernoulli(), Q.me_pend_bernoulli("17"), 73.91, 0.00999901),
    ("Kidd-Fogg", Q.me_pend_kidd_fogg(), Q.me_pend_kidd_fogg("0.51"), 90, 0.00751221),
    ("Molina", Q.me_pend_molina(), Q.me_pend_molina("0.385"), 90, 0.00354693),
    ("Lima-Arun", Q.me_pend_lima_arun(), Q.me_pend_lima_arun("1.001"), 90, 0.00248725),
    ("Ganley", Q.me_pend_ganley(), Q.me_pend_ganley("0.74"), 90, 0.000777274),
    ("AGM-1", Q.me_pend_agm(1), Q.me_pend_agm(1, "1.99"), 96.11, 0.00999962),
    ("AGM-2", Q.me_pend_agm(2), Q.me_pend_agm(2, "3.99"), 163.1, 0.0099975),
    ("AGM-3", Q.me_pend_agm(3), Q.me_pend_agm(3, "7.99"), 179.37, 0.0099313),
]


@pytest.mark.parametrize("name,approx,spoiled,upto,bound", ME_PEND_CASES, ids=[c[0] for c in ME_PEND_CASES])
def test_me_pendulum_bounds_two_sided_and_spoiled(name, approx, spoiled, upto, bound):
    box = {"d": (upto - 5, upto)}                              # the worst point is the upper end
    assert C.prove_ratio(Q.me_pend_exact, approx, bound, box)["proven"]
    assert C.prove_ratio(Q.me_pend_exact, approx, bound * 0.999, box).get("refuted")
    assert C.prove_ratio(Q.me_pend_exact, spoiled, bound, box).get("refuted")


def test_me_pendulum_one_percent_limits_are_sharp():
    """Carvalhaes and Suppes' 1% limits: below 1% at the quoted angle, above 1% one hundredth of a degree later."""
    for approx, lim in ((Q.me_pend_agm(1), 96.11), (Q.me_pend_agm(2), 163.10), (Q.me_pend_bernoulli(), 73.91),
                        (Q.me_pend_kidd_fogg(), 95.79), (Q.me_pend_molina(), 111.87),
                        (Q.me_pend_lima_arun(), 120.54), (Q.me_pend_ganley(), 135.07)):
        assert me_err(Q.me_pend_exact, approx, {"d": lim}) < 0.01
        assert C.error_at(Q.me_pend_exact, approx, {"d": lim + 0.01}) > 0.01


def test_me_lima2008_all_amplitudes_and_spoiled():
    f, bound = Q.me_pend_lima2008(), 0.0058832
    box = {"d": (90, 100)}                                     # the worst point is near 94.92 degrees
    assert C.prove_ratio(Q.me_pend_exact, f, bound, box)["proven"]
    assert C.prove_ratio(Q.me_pend_exact, f, 0.00588, box).get("refuted")
    assert C.prove_ratio(Q.me_pend_exact, Q.me_pend_lima2008("6.17"), bound, box).get("refuted")
    # near the inverted position, in a = cos(theta0/2) on a log scale
    assert C.prove_ratio(Q.me_pend_exact_a, Q.me_pend_lima2008_a(), bound, {"a": (1e-6, 0.1)}, log=["a"])["proven"]
    # the two charts are the same formula and the same exact period
    d = 2 * math.degrees(math.acos(0.05))
    e1 = me_err(Q.me_pend_exact, f, {"d": d})
    e2 = me_err(Q.me_pend_exact_a, Q.me_pend_lima2008_a(), {"a": 0.05})
    assert abs(e1 - e2) < 1e-12


def test_me_pendulum_small_angle_lemma_covers_the_true_errors():
    forms = [c[1] for c in ME_PEND_CASES] + [Q.me_pend_lima2008()]
    for f in forms:
        lem = Q.me_pend_small_lemma(f, 0.01)
        assert 0 < lem["bound"] < 1e-7
        for d in (0.01, 0.005, 1e-4):
            assert me_err(Q.me_pend_exact, f, {"d": d}) <= lem["bound"]
    # the lemma's inequality itself: 1 <= T/T0 <= 1/cos^2(theta0/2)
    for d in (0.01, 5.0, 60.0):
        t = me_num(Q.me_pend_exact({"d": acb(arb(repr(d)))}))
        assert 1 <= t <= 1 / math.cos(math.radians(d) / 2) ** 2
    # a spoiled formula (2% too long at every amplitude) is not covered by a small bound
    assert Q.me_pend_small_lemma(Q.me_pend_lima_arun("1.02"), 0.01)["bound"] > 0.019


def test_me_pendulum_inverted_lemma_covers_the_true_errors():
    lem = Q.me_pend_inverted_lemma(1e-6)
    assert 0 < lem["bound"] < 1e-10
    for a in (1e-6, 1e-8, 1e-12):
        assert me_err(Q.me_pend_exact_a, Q.me_pend_lima2008_a(), {"a": a}) <= lem["bound"]
    # the inequality behind it (DLMF 19.12.1): 0 <= K - ln(4/a) <= (1/4) ln(4/a) a^2/(1 - a^2)
    for a in (0.3, 0.05, 1e-3):
        with mp.workdps(30):
            K, L = mp.ellipk(1 - mp.mpf(a) ** 2), mp.log(4 / mp.mpf(a))
            assert 0 <= K - L <= L * mp.mpf(a) ** 2 / (4 * (1 - mp.mpf(a) ** 2))
    with pytest.raises(ValueError):
        Q.me_pend_inverted_lemma(0.6)


# ------------------------------------------------------------------ ellipse: two-sided bounds, spoiled formulas

ME_ELL_CASES = [
    # name, formula, spoiled formula, box of b/a around the worst point, proven bound, a bound that is too small
    ("Ramanujan I", Q.me_ell_ramanujan1(), Q.me_ell_ramanujan1("2.99"), (1e-9, 1e-3), 0.00415525, 0.004150),
    ("Ramanujan II", Q.me_ell_ramanujan2(), Q.me_ell_ramanujan2("11"), (1e-9, 1e-3), 0.000402358, 0.000402),
    ("YNOT", Q.me_ell_ynot(), Q.me_ell_ynot("1.53"), (0.15, 0.25), 0.003619, 0.003618),
    ("Zafary", Q.me_ell_zafary(), Q.me_ell_zafary("4.1"), (0.2, 0.35), 0.00127642, 0.001276),
    ("Cantrell 2001", Q.me_ell_cantrell(), Q.me_ell_cantrell("0.835056176207"), (0.25, 0.4), 8.29694e-05, 8.29e-05),
]


@pytest.mark.parametrize("name,approx,spoiled,rng,bound,small", ME_ELL_CASES, ids=[c[0] for c in ME_ELL_CASES])
def test_me_ellipse_bounds_two_sided_and_spoiled(name, approx, spoiled, rng, bound, small):
    box = {"x": rng}
    assert C.prove_ratio(Q.me_ell_exact, approx, bound, box, log=["x"])["proven"]
    assert C.prove_ratio(Q.me_ell_exact, approx, small, box, log=["x"]).get("refuted")
    assert C.prove_ratio(Q.me_ell_exact, spoiled, bound, box, log=["x"]).get("refuted")


def test_me_ellipse_flat_lemma_covers_the_true_errors():
    for name, f, spoiled, rng, bound, small in ME_ELL_CASES:
        lem = Q.me_ell_flat_lemma(f, 1e-9)
        assert lem["bound"] <= bound * 1.0001 + 1e-8             # no larger than the whole-range bound
        for x in (1e-9, 1e-10, 1e-13):
            assert me_err(Q.me_ell_exact, f, {"x": x}) <= lem["bound"]
    # the lemma's inequality: 1 <= E(1 - x^2) <= 1 + (pi/2) x
    for x in (1e-9, 1e-3, 0.3, 1.0):
        with mp.workdps(30):
            E = mp.ellipe(1 - mp.mpf(x) ** 2)
            assert 1 <= E <= 1 + mp.pi / 2 * x
    # the flat-end values in closed form: Ramanujan I -> pi (3 - sqrt 3)/4 - 1, Ramanujan II -> 7 pi/22 - 1
    assert abs(Q.me_ell_flat_lemma(Q.me_ell_ramanujan1(), 1e-9)["bound"]
               - (1 - math.pi * (3 - math.sqrt(3)) / 4)) < 1e-8
    assert abs(Q.me_ell_flat_lemma(Q.me_ell_ramanujan2(), 1e-9)["bound"] - (1 - 7 * math.pi / 22)) < 1e-8


# ------------------------------------------------------------------ effective-length factor K

def test_me_k_braced_two_sided_and_spoiled():
    box = {"a": (0.1403, 0.1503), "b": (0.1403, 0.1503)}        # centred on the worst point a = b = 0.1453 (G = 0.17)
    assert C.prove_ratio(None, None, 0.01377, box, error=Q.me_kb_rel_error())["proven"]
    assert C.prove_ratio(None, None, 0.01375, box, error=Q.me_kb_rel_error()).get("refuted")
    spoiled = ("3", "1.5", "0.64", "3", "2.0", "1.28")           # 1.4 -> 1.5
    assert C.prove_ratio(None, None, 0.01377, box, error=Q.me_kb_rel_error(spoiled)).get("refuted")
    # the most negative error, next to a fully fixed end: |error - 1%| is at most 1.677% and at least 1.675%
    neg = {"a": (0, 0.01), "b": (0.5, 0.62)}
    assert C.prove_ratio(None, None, 0.01677, neg, error=Q.me_kb_rel_error(shift="0.01"))["proven"]
    assert C.error_at(None, None, {"a": 0.0, "b": 0.5582}, error=Q.me_kb_rel_error(shift="0.01")) > 0.01675
    at = Q.me_kb_rel_error()({"a": acb(0), "b": acb(arb("0.5582"))})
    assert acb(at).real < arb("-0.00675")                       # the error there is negative, beyond -0.5%


def test_me_k_sway_two_sided_and_spoiled():
    box = {"a": (0.4704, 0.4804), "b": (0.4704, 0.4804)}        # centred on the worst point a = b = 0.4754 (G = 0.906)
    assert C.prove_ratio(None, None, 0.01858, box, error=Q.me_ks_rel_error())["proven"]
    assert C.prove_ratio(None, None, 0.01855, box, error=Q.me_ks_rel_error()).get("refuted")
    spoiled = ("1.7", "4.0", "7.5")                             # 1.6 -> 1.7
    assert C.prove_ratio(None, None, 0.01858, box, error=Q.me_ks_rel_error(spoiled)).get("refuted")
    # chart 2, both ends nearly hinged (the corner K -> infinity included)
    corner = {"p": (0, 0.12), "r": (0, 0.12)}
    assert C.prove_ratio(None, None, 0.01858, corner, error=Q.me_ks2_rel_error())["proven"]
    assert C.prove_ratio(None, None, 0.0137, corner, error=Q.me_ks2_rel_error()).get("refuted")
    assert C.prove_ratio(None, None, 0.01858, corner, error=Q.me_ks2_rel_error(("1.5", "4.0", "7.5"))).get("refuted")


def test_me_k_helper_enclosures():
    """The monotone enclosures used in chart 2 and the exact bilinear form."""
    w = acb(arb("0.5", "0.3"))
    for x in (0.2, 0.5, 0.8):
        s = math.sqrt(x)
        assert acb(Q.me_c2(w)).real.contains(arb(repr(s / math.tan(s)), 1e-15))
        d = (math.sin(s) * math.cos(s) - s) / (2 * s * math.sin(s) ** 2)
        assert acb(Q.me_dc2(w)).real.contains(arb(repr(d), 1e-15))
    assert me_inside(Q.me_c2(acb(0)), 1.0) and me_inside(Q.me_dc2(acb(0)), -1 / 3)
    p, r = acb(arb("0.05", "0.05")), acb(arb("0.07", "0.02"))
    for x, y in ((0.0, 0.05), (0.1, 0.09), (0.03, 0.07)):
        assert acb(Q.me_harm(p, r)).real.contains(arb(repr(x * y / (x + y)), 1e-15))
        assert acb(Q.me_dharm(p, r)).real.contains(arb(repr((y / (x + y)) ** 2), 1e-15))
    a, b = acb(arb("0.3", "0.1")), acb(arb("0.6", "0.2"))
    for x, y in ((0.2, 0.4), (0.4, 0.8), (0.3, 0.6), (0.25, 0.75)):
        want = 2.0 * x * y + 3.0 * (x + y - 2 * x * y) + 5.0 * (1 - x) * (1 - y)
        assert acb(Q.me_k_lin(acb(2), acb(3), acb(5), a, b)).real.contains(arb(repr(want), 1e-13))
    assert acb(Q.me_sinc(acb(arb(0, "0.5")))).real.contains(arb(repr(math.sin(0.3) / 0.3), 1e-15))
    assert acb(Q.me_logratio(acb(arb("0.995", "0.005")))).real.contains(arb(repr(-math.log(0.992) / 0.008), 1e-13))


# ====================================================================================================================
# Section `rf`: Coils, elliptic-integral ratio, stripline, skin effect, loop inductance
# ====================================================================================================================

# Tests for the rf section (batch 4): exact references against mpmath, two-sided checks near each worst point,
# spoiled coefficients refused, and each lemma covering the true error at sample points of its range.





def rf_mid(z) -> float:
    z = Q.rf_ball(z)
    return float(z.real.mid())


def rf_kn(x):
    """Nagaoka's coefficient by mpmath, x = d/l."""
    x = mp.mpf(x)
    m = x * x / (1 + x * x)
    kp, k = 1 / mp.sqrt(1 + x * x), mp.sqrt(m)
    return 4 / (3 * mp.pi * kp) * ((kp * kp / m) * (mp.ellipk(m) - mp.ellipe(m)) + mp.ellipe(m) - k)


def rf_g(x):
    """(w/2) I0(w)/I1(w), w = x exp(i pi/4), by mpmath."""
    w = mp.mpf(x) * mp.exp(1j * mp.pi / 4)
    return w / 2 * mp.besseli(0, w) / mp.besseli(1, w)


def rf_loop(R):
    R = mp.mpf(R)
    m = 1 / (1 + 1 / (4 * R * R))
    k = mp.sqrt(m)
    return (2 / k - k) * mp.ellipk(m) - 2 / k * mp.ellipe(m)


def rf_two_sided(exact, approx, box, good, bad, logs=(), **kw):
    """The bound `good` is proven on the box and the slightly smaller `bad` is refuted there."""
    r = C.prove_ratio(exact, approx, good, box, log=logs, **kw)
    assert r["proven"], r
    s = C.prove_ratio(exact, approx, bad, box, log=logs, **kw)
    assert not s["proven"] and s.get("refuted"), s


def rf_refuted(exact, approx, box, bound, logs=()):
    r = C.prove_ratio(exact, approx, bound, box, log=logs)
    assert not r["proven"] and r.get("refuted"), r


# ----------------------------------------------------------------------------- (a) exact references

def test_rf_exact_references():
    ctx.prec = 128
    for x in (0.0, 0.3, 1.0):
        want = 1.0 if x == 0 else float(rf_kn(x))
        assert abs(rf_mid(Q.rf_coil_long({"x": acb(x)})) - want) < 1e-14
    for y in (1e-4, 0.05, 1.0):
        assert abs(rf_mid(Q.rf_coil_short({"y": acb(y)})) / float(rf_kn(1 / mp.mpf(y))) - 1) < 1e-13
    for u in (0.0, 1e-13, 1e-7, 0.5, 30.0):
        want = 1.0 if u == 0 else float(mp.log1p(u) / u)
        assert abs(rf_mid(Q.rf_l1p(acb(u))) - want) < 1e-14
        dwant = -0.5 if u == 0 else float(mp.diff(lambda t: mp.log1p(t) / t, u))
        assert abs(float(Q.rf_l1p_prime_ball(acb(u)).real.mid()) - dwant) < 1e-9
    for k in (0.1, 0.6, 0.70710679, 0.95):
        want = mp.ellipk(mp.mpf(k) ** 2) / mp.ellipk(1 - mp.mpf(k) ** 2)
        assert abs(rf_mid(Q.rf_kratio({"k": acb(k)})) / float(want) - 1) < 1e-13
    for w in (0.05, 0.3, 2.0):
        u = mp.pi * mp.mpf(w) / 2
        want = mp.ellipk(mp.sech(u) ** 2) / mp.ellipk(mp.tanh(u) ** 2)
        assert abs(rf_mid(Q.rf_strip_exact({"w": acb(w)})) / float(want) - 1) < 1e-13
    for x in (0.05, 1.0, 3.7, 80.0):
        g = rf_g(x)
        assert abs(rf_mid(Q.rf_skin_rac({"x": acb(x)})) / float(g.real) - 1) < 1e-13
        assert abs(rf_mid(Q.rf_skin_theta({"x": acb(x)})) / float(8 * g.imag / mp.mpf(x) ** 2) - 1) < 1e-12
    for R in (5, 10, 300):
        assert abs(rf_mid(Q.rf_loop_exact({"R": acb(R)})) / float(rf_loop(R)) - 1) < 1e-13


def test_rf_skin_wide_ball_encloses():
    """The Riccati enclosure of a wide ball contains the values at points of the ball, and so does the derivative."""
    ctx.prec = 128
    for x0, rad in ((0.07, 0.005), (1.0, 0.05), (3.7, 0.05), (60.0, 0.2)):
        G = Q.rf_skin_G(acb(arb(x0, rad)))
        dG = Q.rf_skin_dG(acb(arb(x0, rad)))
        for x in (x0 - rad, x0, x0 + 0.7 * rad):
            g = rf_g(x)
            assert G.real.contains(arb(float(g.real))) and G.imag.contains(arb(float(g.imag)))
            d = mp.diff(rf_g, x)
            assert dG.real.contains(arb(float(d.real))) and dG.imag.contains(arb(float(d.imag)))


# ----------------------------------------------------------------------------- coils

def test_rf_lundin_two_sided():
    rf_two_sided(Q.rf_coil_long, Q.rf_lundin_long, {"x": (0.66, 0.68)}, 2.498e-6, 2.494e-6)
    rf_two_sided(Q.rf_coil_short, Q.rf_lundin_short, {"y": (0.94, 0.96)}, 1.004e-6, 1.000e-6)


def test_rf_lundin_spoiled():
    """One printed digit changed (0.383901 -> 0.383801, or 0.093842 -> 0.093942): refused at the proven bound."""
    bad = ("0.383801",) + Q.RF_LUNDIN[1:]
    rf_refuted(Q.rf_coil_long, lambda env: Q.rf_lundin_long(env, bad), {"x": (0.5, 1.0)}, 2.498e-6)
    bad2 = Q.RF_LUNDIN[:3] + ("0.093942",) + Q.RF_LUNDIN[4:]
    rf_refuted(Q.rf_coil_short, lambda env: Q.rf_lundin_short(env, bad2), {"y": (0.5, 1.0)}, 2.498e-6)


def test_rf_w82_two_sided():
    rf_two_sided(Q.rf_coil_long, Q.rf_w82_long(Q.RF_W82_WHEELER), {"x": (0.41, 0.44)}, 8.782e-4, 8.770e-4)
    rf_two_sided(Q.rf_coil_short, Q.rf_w82_short(Q.RF_W82_WEAVER), {"y": (0.79, 0.82)}, 2.052e-5, 2.049e-5)
    rf_two_sided(Q.rf_coil_short, Q.rf_w82_short(Q.RF_W82_KNIGHT_ASYM), {"y": (0.12, 0.13)}, 2.656e-4, 2.652e-4)


def test_rf_w82_spoiled():
    """Wheeler's 3.2 -> 3.3, Weaver's 3.437 -> 3.447 and 1.44 -> 1.45: each refused at the proven bound."""
    rf_refuted(Q.rf_coil_long, Q.rf_w82_long(("2.3004", "3.3", "1.7636")), {"x": (0.2, 1.0)}, 8.782e-4)
    bad = (None, "3.447", None, "-0.47", "0.755", "1.44")
    rf_refuted(Q.rf_coil_short, Q.rf_w82_short(bad), {"y": (0.5, 1.0)}, 2.052e-5)
    bad2 = (None, "3.437", None, "-0.47", "0.755", "1.45")
    rf_refuted(Q.rf_coil_long, Q.rf_w82_long(bad2), {"x": (0.2, 1.0)}, 2.052e-5)


def test_rf_w82_long_and_short_forms_agree():
    ctx.prec = 128
    for c in (Q.RF_W82_WHEELER, Q.RF_W82_WEAVER):
        a = rf_mid(Q.rf_w82_long(c)({"x": acb(arb("0.8"))}))
        b = rf_mid(Q.rf_w82_short(c)({"y": acb(arb("1.25"))}))
        assert abs(a - b) < 1e-15


def test_rf_w25a_two_sided_and_spoiled():
    rf_two_sided(Q.rf_coil_long, Q.rf_w25a, {"x": (1.4, 1.52)}, 0.003318, 0.003315)
    rf_refuted(Q.rf_coil_long, lambda env: Q.rf_w25a(env, "0.46"), {"x": (0, 2.5)}, 0.003318)


def test_rf_w25a_spoiled():
    rf_refuted(Q.rf_coil_long, lambda env: Q.rf_w25a(env, "0.44"), {"x": (0, 2.5)}, 0.003318)


def test_rf_coil_short_lemmas_cover():
    """The short-coil lemma bounds are above the true error at sample points of (0, delta]."""
    for delta in ("1e-4", "1e-2"):
        d = mp.mpf(delta)
        cases = [(Q.rf_lundin_short_lemma(delta), Q.rf_lundin_short),
                 (Q.rf_w82_short_lemma(delta, Q.RF_W82_WHEELER), Q.rf_w82_short(Q.RF_W82_WHEELER)),
                 (Q.rf_w82_short_lemma(delta, Q.RF_W82_KNIGHT_RUNOUT), Q.rf_w82_short(Q.RF_W82_KNIGHT_RUNOUT)),
                 (Q.rf_w82_short_lemma(delta, Q.RF_W82_WEAVER), Q.rf_w82_short(Q.RF_W82_WEAVER))]
        for L, f in cases:
            for y in (d, d / 3, d / 1000, d * mp.mpf("1e-9")):
                ctx.prec = 160
                e = abs(rf_mid(f({"y": acb(arb(mp.nstr(y, 25)))}) / Q.rf_coil_short({"y": acb(arb(mp.nstr(y, 25)))}) - 1))
                ctx.prec = 128
                assert e <= L["bound"], (delta, y, e, L)
    A, Cc, p1 = Q.rf_coil_short_parts("1e-2")
    for y in ("0.01", "0.001", "1e-7"):
        ym = mp.mpf(y)
        X, L = mp.pi * rf_kn(1 / ym) / (2 * ym), mp.log(4 / ym)
        assert float(A.lower()) * L + float(Cc.lower()) <= X <= (float(A.upper()) + float(p1.upper())) * L + float(Cc.upper())


# ----------------------------------------------------------------------------- Hilberg

def test_rf_hilberg_two_sided():
    rf_two_sided(Q.rf_kratio, Q.rf_hilberg_upper, {"k": (0.70710679, 0.71)}, 2.2202e-6, 2.2199e-6)
    rf_two_sided(Q.rf_kratio, Q.rf_hilberg_lower, {"k": (0.705, 0.70710678)}, 2.2202e-6, 2.2199e-6)


def test_rf_hilberg_spoiled():
    """The 2 inside the logarithm changed to 2.001: refused at the proven bound."""
    rf_refuted(Q.rf_kratio, lambda env: Q.rf_hilberg_upper(env, "2.001"), {"k": (0.70710679, 0.8)}, 2.2202e-6)


def test_rf_hilberg_lemma_covers():
    sup = Q.rf_hilberg_limit()
    assert abs(float(sup.mid()) - 2.220099484e-6) < 1e-14 and float(sup.rad()) < 1e-20
    for k1 in ("0.7071067811865475", "0.8", "0.99"):
        L = Q.rf_hilberg_lemma(k1)
        for k in (mp.mpf(k1), (mp.mpf(k1) + 1) / 2, mp.mpf("0.999999")):
            ex = mp.ellipk(k * k) / mp.ellipk(1 - k * k)
            up = mp.log(2 * (1 + mp.sqrt(k)) / (1 - mp.sqrt(k))) / mp.pi
            assert 0 < up / ex - 1 <= L["bound"]
            kk = mp.sqrt(1 - k * k)                      # the mirrored point of the lower branch
            exl = mp.ellipk(kk * kk) / mp.ellipk(1 - kk * kk)
            lowv = mp.pi / mp.log(2 * (1 + mp.sqrt(k)) / (1 - mp.sqrt(k)))
            assert abs(lowv / exl - 1) <= L["bound"]


# ----------------------------------------------------------------------------- stripline

def test_rf_strip_two_sided():
    rf_two_sided(Q.rf_strip_exact, Q.rf_strip_approx(), {"w": (0.27, 0.31)}, 0.01373, 0.01371)


def test_rf_strip_spoiled():
    """0.441 -> 0.451 and the knee 0.35 -> 0.36: each refused at the proven bound."""
    rf_refuted(Q.rf_strip_exact, Q.rf_strip_approx(c="0.451"), {"w": (0.05, 0.35)}, 0.01373)
    rf_refuted(Q.rf_strip_exact, Q.rf_strip_approx(knee="0.36"), {"w": (0.05, 0.35)}, 0.01373)


def test_rf_strip_lemma_covers():
    for X in ("2", "6"):
        L = Q.rf_strip_wide_lemma(X)
        for w in (mp.mpf(X), 2 * mp.mpf(X), 3 * mp.mpf(X)):
            u = mp.pi * w / 2
            ex = mp.ellipk(mp.sech(u) ** 2) / mp.ellipk(mp.tanh(u) ** 2)
            assert abs(1 / (w + mp.mpf("0.441")) / ex - 1) <= L["bound"]


# ----------------------------------------------------------------------------- skin effect

def test_rf_iec_two_sided_and_spoiled():
    rf_two_sided(Q.rf_skin_rac, Q.rf_iec_skin, {"x": (2.7, 2.8)}, 0.001067, 0.001066)
    rf_refuted(Q.rf_skin_rac, lambda env: Q.rf_iec_skin(env, c192="182"), {"x": (1.0, 2.8)}, 0.001067, logs=["x"])


def test_rf_iec_spoiled():
    rf_refuted(Q.rf_skin_rac, lambda env: Q.rf_iec_skin(env, c08="0.9"), {"x": (1.0, 2.8)}, 0.001067, logs=["x"])


def test_rf_aca_two_sided():
    rf_two_sided(Q.rf_skin_theta, Q.rf_aca_theta(), {"x": (3.7, 3.85)}, 0.0003404, 0.0003400)
    rf_two_sided(Q.rf_skin_theta, Q.rf_aca_theta(sign=-1), {"x": (3.6, 3.72)}, 0.04886, 0.04883)


def test_rf_aca_spoiled():
    """0.02369 -> 0.02469 and the exponent 3.74 -> 3.75: each refused at the proven bound."""
    bad = ("3.74", "0.02469") + Q.RF_ACA[2:]
    rf_refuted(Q.rf_skin_theta, Q.rf_aca_theta(bad), {"x": (2.0, 6.0)}, 0.0003404)
    bad2 = ("3.75",) + Q.RF_ACA[1:]
    rf_refuted(Q.rf_skin_theta, Q.rf_aca_theta(bad2), {"x": (2.0, 6.0)}, 0.0003404)


def test_rf_skin_lemmas_cover():
    F, Th = Q.rf_kelvin_small("0.3")
    for x in (0.3, 0.1, 1e-3):
        g = rf_g(x)
        assert F.contains(arb(float(g.real))) and Th.contains(arb(float(8 * g.imag / mp.mpf(x) ** 2)))
    D = Q.rf_skin_large("50")
    for x in (50, 73, 1000, 1e5):
        w = mp.mpf(x) * mp.exp(1j * mp.pi / 4)
        d = rf_g(x) - w / 2
        assert D.real.contains(arb(float(d.real))) and D.imag.contains(arb(float(d.imag)))
    L = Q.rf_iec_small_lemma("0.2")
    for x in (0.2, 0.05):
        assert abs((1 + mp.mpf(x) ** 4 / (192 + 0.8 * mp.mpf(x) ** 4)) / rf_g(x).real - 1) <= L["bound"]
    ctx.prec = 128
    for sign in (1, -1):
        f = Q.rf_aca_theta(sign=sign)
        lo, hi = Q.rf_aca_small_lemma("0.05", sign=sign), Q.rf_aca_large_lemma("100", sign=sign)
        for x, L in ((0.05, lo), (0.01, lo), (100, hi), (250, hi), (5000, hi)):
            e = abs(rf_mid(f({"x": acb(x)})) / float(8 * rf_g(x).imag / mp.mpf(x) ** 2) - 1)
            assert e <= L["bound"], (sign, x, e, L)


# ----------------------------------------------------------------------------- loop

def test_rf_loop_two_sided():
    rf_two_sided(Q.rf_loop_exact, Q.rf_loop_approx, {"R": (5, 5.3)}, 0.014655, 0.01464)


def test_rf_loop_spoiled():
    """ln(8 r/r_w) - 2 with the 8 changed to 7.9: refused at the proven bound."""
    rf_refuted(Q.rf_loop_exact, lambda env: Q.rf_loop_approx(env, eight="7.9"), {"R": (5, 100)}, 0.014655, logs=["R"])


def test_rf_loop_lemma_covers():
    for R0 in ("5", "1000"):
        L = Q.rf_loop_lemma(R0)
        for R in (mp.mpf(R0), 3 * mp.mpf(R0), mp.mpf(R0) * 10 ** 6):
            assert abs((mp.log(8 * R) - 2) / rf_loop(R) - 1) <= L["bound"]
