"""The exact references of the second batch of published formulas (nullius.published2a): every enclosure contains the
true value (computed independently with mpmath, from the defining series, integrals and elliptic functions), every
proven worst error is reproduced, and a deliberately spoiled formula is refused."""
import mpmath as mp
import pytest

pytest.importorskip("flint")

from flint import acb, arb, ctx  # noqa: E402

from nullius import certify  # noqa: E402
from nullius import published2a as Q  # noqa: E402
from nullius.certify import D1  # noqa: E402

PREC = 128


@pytest.fixture(autouse=True)
def _prec():
    old = ctx.prec
    ctx.prec = PREC
    yield
    ctx.prec = old


def pt(x) -> acb:
    return acb(arb(mp.nstr(mp.mpf(x), 40)))


def wide(lo, hi) -> acb:
    mid, rad = (mp.mpf(lo) + mp.mpf(hi)) / 2, (mp.mpf(hi) - mp.mpf(lo)) / 2
    return acb(arb(mp.nstr(mid, 40)) + arb(0, 1) * arb(mp.nstr(rad, 40)))


def contains(b, x, tol=1e-25) -> bool:
    b = acb(b.v if isinstance(b, D1) else b)
    return bool(b.real.overlaps(arb(mp.nstr(mp.mpf(x), 40), tol)))


def refused(exact, approx, bound, box, **kw) -> bool:
    r = certify.prove_ratio(exact, approx, bound, box, seconds=120, **kw)
    return not r["proven"] and r.get("refuted", False)


# ------------------------------------------------------------------ mpmath references

def S_mp(a):
    return mp.nsum(lambda j: mp.tanh((2 * j + 1) * mp.pi / (2 * a)) / (2 * j + 1) ** 5, [0, mp.inf])


def v_mp(f):
    y = mp.sqrt(f)
    m = (1 - y) / (1 + y)
    return mp.sqrt(1 + y) * (mp.ellipe(m) - y * mp.ellipk(m))


def Nm_bessel(p):
    """Magnetometric demagnetizing factor of a cylinder from its definition as the energy of the two charged end
    discs: N_m = (2/t) integral_0^oo J1(s)^2 (1 - exp(-s t))/s^2 ds, t = length/radius = 2p; with
    integral J1^2/s^2 ds = 4/(3 pi) the rest decays exponentially and integrates accurately."""
    t = 2 * mp.mpf(p)
    rest = mp.quad(lambda s: mp.besselj(1, s) ** 2 * mp.exp(-s * t) / s ** 2, [0, 1, 4, 16, mp.inf])
    return (2 / t) * (4 / (3 * mp.pi) - rest)


# ------------------------------------------------------------------ the tanh series

def test_the_tanh_series_is_enclosed_on_points_wide_balls_and_at_zero():
    with mp.workdps(40):
        for a in ("0.05", "0.3", "0.925", "1"):
            assert contains(Q.odd_tanh_sum(pt(a)), S_mp(mp.mpf(a)))
        S0 = (1 - mp.mpf(2) ** -5) * mp.zeta(5)
        assert contains(Q.odd_tanh_sum(acb(0)), S0)
        b = Q.odd_tanh_sum(wide(0, "0.4"))                       # a ball touching a = 0
        for a in ("0.01", "0.2", "0.4"):
            assert contains(b, S_mp(mp.mpf(a)), tol=0)
        assert contains(b, S0, tol=0)
        j = Q.odd_tanh_sum(D1(wide("0.5", "0.7"), 1))           # the derivative over the ball contains S'
        for a in ("0.5", "0.6", "0.7"):
            assert contains(acb(j.d), mp.diff(S_mp, mp.mpf(a)), tol=0)
    with pytest.raises(ValueError):
        Q.odd_tanh_sum(pt("1.2"))


def test_shah_london_worst_error_is_proven_and_a_spoiled_polynomial_refused():
    with mp.workdps(30):
        a = mp.mpf("0.9235")
        exact = 24 / ((1 + a) ** 2 * (1 - 192 * a / mp.pi ** 5 * S_mp(a)))
        assert contains(Q.duct_fre({"a": pt(a)}), exact, tol=1e-28)
    box = {"a": (0, 1)}
    r = certify.prove_ratio(Q.duct_fre, Q.shah_london, 6.337e-4, box)
    assert r["proven"]
    assert certify.error_at(Q.duct_fre, Q.shah_london, {"a": 0.9235345590114592}) > 6.333e-4
    assert refused(Q.duct_fre, Q.shah_london, 6.33e-4, box)                       # just below the true worst
    spoiled = lambda e: Q.shah_london(e, ("1.3553", "1.9467", "1.7012", "0.9564", "0.2437"))
    assert refused(Q.duct_fre, spoiled, 6.337e-4, box)


def test_roark_torsion_worst_error_is_proven_and_a_spoiled_coefficient_refused():
    with mp.workdps(30):
        b = mp.mpf("0.6")
        assert contains(Q.torsion_k1({"beta": pt(b)}), (1 - 192 * b / mp.pi ** 5 * S_mp(b)) / 3, tol=1e-28)
    box = {"beta": (0, 1)}
    assert certify.prove_ratio(Q.torsion_k1, Q.roark_k1, 4.881e-3, box)["proven"]
    assert refused(Q.torsion_k1, Q.roark_k1, 4.87e-3, box)
    assert refused(Q.torsion_k1, lambda e: Q.roark_k1(e, "0.22"), 4.881e-3, box)


# ------------------------------------------------------------------ elliptic integrals and Forbes

def test_elliptic_integrals_by_2f1_are_enclosed_on_wide_balls():
    with mp.workdps(30):
        for lo, hi in (("0", "0.3"), ("0.5", "0.9"), ("-0.2", "0.1")):
            K, E = Q.ellip_k(wide(lo, hi)), Q.ellip_e(wide(lo, hi))
            for m in (lo, hi, (mp.mpf(lo) + mp.mpf(hi)) / 2):
                assert contains(K, mp.ellipk(mp.mpf(m)), tol=0) and contains(E, mp.ellipe(mp.mpf(m)), tol=0)
    with pytest.raises(ValueError):
        Q.ellip_k(wide("0.9", "1.1"))


def test_the_barrier_function_and_the_derivative_used_by_the_small_f_lemma():
    with mp.workdps(30):
        for f in ("1e-6", "0.176", "0.296", "0.9", "1"):
            assert contains(Q.sn_v({"f": pt(f)}), v_mp(mp.mpf(f)), tol=1e-27)
        for y in ("0.01", "0.3", "0.8"):                     # dv/dy = -(3/2) y K(m)/sqrt(1 + y), m = (1-y)/(1+y)
            y = mp.mpf(y)
            want = -mp.mpf(3) / 2 * y * mp.ellipk((1 - y) / (1 + y)) / mp.sqrt(1 + y)
            assert abs(mp.diff(lambda t: v_mp(t * t), y) - want) < mp.mpf(10) ** -20
    small = Q.forbes_small_f(1e-8)
    assert small["relative"] < 1e-7 and small["absolute"] < 1e-7


def test_forbes_worst_errors_are_proven_and_a_spoiled_formula_refused():
    box = {"f": (0.2, 0.4)}
    assert certify.prove_ratio(None, None, 3.32e-3, box, error=Q.forbes_rel_error)["proven"]
    assert refused(None, None, 3.31e-3, box, error=Q.forbes_rel_error)
    assert refused(None, None, 3.32e-3, box, error=lambda e: Q.forbes_rel_error(e, acb(arb("6.1"))))
    assert certify.prove_ratio(None, None, 2.379e-3, {"f": (0.1, 0.3)}, error=Q.forbes_abs_error)["proven"]
    whole = certify.prove_ratio(None, None, 3.32e-3, {"f": (1e-8, 1)}, log=["f"], error=Q.forbes_rel_error)
    assert whole["proven"]                                       # f = 1 included, with no 0/0


# ------------------------------------------------------------------ Nagaoka, Wheeler, Sato-Ishii

def test_nagaoka_closed_form_matches_the_bessel_integral_definition():
    with mp.workdps(30):
        for p in ("0.3", "1", "3"):
            want = Nm_bessel(mp.mpf(p))
            assert contains(Q.demag_cylinder({"p": pt(p)}), want, tol=1e-20)
            assert contains(Q.nagaoka(pt(1 / mp.mpf(p))), 1 - want, tol=1e-20)
    assert contains(Q.nagaoka(acb(0)), 1, tol=0)                          # the infinite solenoid


def test_wheeler_worst_error_is_proven_and_a_spoiled_formula_refused():
    box = {"q": (0, 1.25)}
    assert certify.prove_ratio(None, None, 5.851e-3, box, error=Q.wheeler_rel_error)["proven"]
    assert refused(None, None, 5.84e-3, box, error=Q.wheeler_rel_error)
    assert refused(None, None, 5.851e-3, box, error=lambda e: Q.wheeler_rel_error(e, nine="9.5"))
    with mp.workdps(30):                                                  # the long-coil limit: 1/(10 mu0 pi) - 1
        lim = 1 / (10 * 4 * mp.pi ** 2 * mp.mpf("0.00254")) - 1
    assert abs(certify.error_at(None, None, {"q": 0.0}, error=Q.wheeler_rel_error) - abs(float(lim))) < 1e-15


def test_sato_ishii_worst_error_is_proven_and_a_spoiled_formula_refused():
    box = {"p": (1, 100)}
    assert certify.prove_ratio(Q.demag_cylinder, Q.sato_ishii, 4.255e-2, box, log=["p"])["proven"]
    assert refused(Q.demag_cylinder, Q.sato_ishii, 4.25e-2, box, log=["p"])
    assert refused(Q.demag_cylinder, lambda e: Q.sato_ishii(e, four=acb(arb("3.9"))), 4.255e-2, box, log=["p"])
    assert Q.demag_small_p(1e-6) < 1e-5
    assert abs(float(Q.demag_long_limit().mid()) - (3 * mp.pi ** 1.5 / 16 - 1)) < 1e-15


# ------------------------------------------------------------------ Hertz contact

def test_hertz_ratio_and_ellipticity_fits():
    with mp.workdps(30):
        for k in ("1.5", "4", "9.72"):
            k = mp.mpf(k)
            m = 1 - 1 / k ** 2
            want = (k * k * mp.ellipe(m) - mp.ellipk(m)) / (mp.ellipk(m) - mp.ellipe(m))
            assert contains(Q.hertz_alpha(pt(k)), want, tol=1e-25)
    assert contains(Q.hertz_alpha(acb(1)), 1, tol=0)
    lo, hi = Q.hertz_k_of_alpha(34.869)
    assert 9.72 < lo < hi < 9.73
    box = {"k": (1, hi)}
    h = Q.hertz_error("k")
    assert certify.prove_ratio(None, None, 3.392e-2, box, error=h)["proven"]
    assert refused(None, None, 3.38e-2, box, error=h)
    spoiled = Q.hertz_error("k", {**Q.BREWE_HAMROCK, "k": ("1.0439", "0.6360")})
    assert refused(None, None, 3.392e-2, box, error=spoiled)
