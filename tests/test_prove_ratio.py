"""prove_ratio and its rigorous helpers (nullius.certify), and the exact references of published formulas
(nullius.published): every piece proves what is true, and a spoiled copy is refused.

References are computed with mpmath, independently of Arb."""
import mpmath as mp
import pytest

pytest.importorskip("flint")

from flint import acb, arb, ctx  # noqa: E402

from nullius import certify, published  # noqa: E402

PREC = 128


def ball_of(x) -> acb:
    return acb(arb(mp.nstr(mp.mpf(x), 40)))


def wide(lo, hi) -> acb:
    mid, rad = (mp.mpf(lo) + mp.mpf(hi)) / 2, (mp.mpf(hi) - mp.mpf(lo)) / 2
    return acb(arb(mp.nstr(mid, 40)) + arb(0, 1) * arb(mp.nstr(rad, 40)))


def inside(b, want, tol=1e-30) -> bool:
    b = acb(b)
    w = mp.mpc(want)
    return bool(b.real.overlaps(arb(mp.nstr(w.real, 40), tol)) and b.imag.overlaps(arb(mp.nstr(w.imag, 40), tol)))


# ------------------------------------------------------------------ the box prover

def test_two_inputs_a_true_bound_is_proven_and_a_false_one_refuted_with_a_witness():
    box = {"x": (0, 0.3), "y": (0, 0.2)}
    exact, approx = "exp(x + y)", "1 + (x + y) + (x + y)^2/2 + (x + y)^3/6"
    with mp.workdps(40):
        s = mp.mpf("0.5")
        true = abs((1 + s + s ** 2 / 2 + s ** 3 / 6) / mp.exp(s) - 1)      # largest at the corner x + y = 0.5
    ok = certify.prove_ratio(exact, approx, float(true) * 1.001, box)
    assert ok["proven"] and ok["largest_enclosed_error"] <= float(true) * 1.001
    no = certify.prove_ratio(exact, approx, float(true) * 0.999, box)
    assert not no["proven"] and no["refuted"]
    w = no["witness"]
    with mp.workdps(40):
        s = mp.mpf(w["x"]) + mp.mpf(w["y"])
        assert abs((1 + s + s ** 2 / 2 + s ** 3 / 6) / mp.exp(s) - 1) > float(true) * 0.999 * (1 - 1e-12)
    both = certify.certify_ratio(exact, approx, box)                     # two-sided: witness <= true <= bound
    assert both["proven"] and both["error_at_least"] <= float(true) <= both["bound"] <= float(true) * 1.01
    assert certify.error_at(exact, approx, both["witness"]) == both["error_at_least"]


def test_a_spoiling_is_measured_to_its_size_in_two_inputs():
    box = {"x": (0.5, 2), "y": (1, 3)}                                     # the spoiling 1e-4 x y: 6e-4 at (2, 3)
    exact = lambda e: (e["x"] * e["y"]).sqrt() * (-e["x"]).exp()
    same = lambda e: e["x"].sqrt() * e["y"].sqrt() * (-e["x"]).exp() * (1 + acb(arb("1e-4")) * e["x"] * e["y"])
    assert certify.prove_ratio(exact, same, 6.006e-4, box)["proven"]
    no = certify.prove_ratio(exact, same, 5.994e-4, box)
    assert not no["proven"] and no["refuted"]


def test_one_input_pure_forms_use_taylor_models_even_through_an_integral():
    exact, f = "integral(t/(exp(t) - 1), t, 0, x)", "x - x^2/4 + x^3/36"     # largest error 1.97e-5 at x = 0.5
    assert certify.prove_ratio(exact, f, 2e-5, {"x": (0.01, 0.5)}, seconds=60)["proven"]
    no = certify.prove_ratio(exact, f, 1.9e-5, {"x": (0.01, 0.5)}, seconds=60)
    assert not no["proven"] and no["refuted"]


def test_a_log_scale_input_is_swept_over_the_whole_range():
    exact = lambda e: (1 + e["u"]).log()
    approx = lambda e: e["u"] - e["u"] * e["u"] / 2
    with mp.workdps(30):
        true = abs((1 - mp.mpf(1) / 2) / mp.log(2) - 1)              # largest at u = 1 (the error grows with u)
    r = certify.certify_ratio(exact, approx, {"u": (1e-20, 1)}, log=["u"])
    assert r["proven"] and r["error_at_least"] <= float(true) <= r["bound"] <= float(true) * 1.01
    assert r["witness"]["u"] == 1.0


def test_jets_enclose_the_derivative_over_a_whole_ball():
    ctx.prec = PREC
    fns = {"exp": mp.exp, "log": mp.log, "sqrt": mp.sqrt, "sin": mp.sin, "cos": mp.cos, "tan": mp.tan,
           "sinh": mp.sinh, "cosh": mp.cosh, "tanh": mp.tanh, "atan": mp.atan, "erf": mp.erf, "erfc": mp.erfc,
           "lambertw": lambda x: mp.lambertw(x).real}
    lo, hi = 0.6, 0.9
    for name, f in fns.items():
        j = getattr(certify.D1(wide(lo, hi), 1), name)()
        for i in range(9):
            x = mp.mpf(lo) + (hi - lo) * mp.mpf(i) / 8
            with mp.workdps(40):
                assert inside(j.v, f(x), 1e-25), name
                assert inside(j.d, mp.diff(f, x), 1e-20), name
    j = certify.D1(wide(lo, hi), 1)
    k = (j * j + 3) / (j ** 3) - j ** acb(arb("2.5")) + 2 ** j
    with mp.workdps(40):
        g = lambda x: (x * x + 3) / x ** 3 - x ** mp.mpf("2.5") + 2 ** x
        for x in (lo, 0.75, hi):
            assert inside(k.d, mp.diff(g, mp.mpf(x)), 1e-20)


# ------------------------------------------------------------------ special functions and roots

def test_e1_is_enclosed_on_points_and_wide_balls():
    ctx.prec = PREC
    with mp.workdps(40):
        for x in ("1e-30", "0.01", "0.7", "25"):
            assert inside(certify.e1(ball_of(mp.mpf(x))), mp.e1(mp.mpf(x)), 1e-35)
        b = certify.e1(wide("0.01", "0.05"))
        for i in range(11):
            assert inside(b, mp.e1(mp.mpf("0.01") + mp.mpf("0.004") * i))


def test_cooper_jacob_error_is_proven_and_a_lower_bound_refused():
    ex = lambda e: certify.e1(e["u"])
    ap = "-euler_gamma - log(u) + u - u^2/4 + u^3/18"                     # three terms of Ein(u): a sharp test
    with mp.workdps(40):
        true = max(abs((-mp.euler - mp.log(u) + u - u ** 2 / 4 + u ** 3 / 18) / mp.e1(u) - 1)
                   for u in (mp.mpf("0.01") * (1 - mp.mpf(k) / 1000) for k in range(3)))
    assert certify.prove_ratio(ex, ap, float(true) * 1.02, {"u": (1e-3, 0.01)}, log=["u"])["proven"]
    no = certify.prove_ratio(ex, ap, float(true) * 0.98, {"u": (1e-3, 0.01)}, log=["u"])
    assert not no["proven"] and no["refuted"]
    # and the published rule, with the lemma for 0 < u <= delta
    r = certify.certify_ratio(published.theis_w, published.cooper_jacob_exact_gamma, {"u": (1e-30, 0.05)}, log=["u"])
    with mp.workdps(30):
        true = abs((-mp.euler - mp.log(mp.mpf("0.05"))) / mp.e1(mp.mpf("0.05")) - 1)
    assert r["proven"] and r["error_at_least"] <= float(true) <= r["bound"] and float(true) > 0.02
    assert published.cooper_jacob_tail(1e-30) < 1e-31


def test_wright_omega_satisfies_its_equation_and_a_spoiled_one_is_refused():
    ctx.prec = PREC
    with mp.workdps(40):
        for z in ("0.5", "3", "1e5"):
            assert inside(certify.wright_omega(ball_of(z)), mp.lambertw(mp.exp(mp.mpf(z))).real, 1e-30)
    exact = lambda e: e["z"]
    same = lambda e: certify.wright_omega(e["z"]) + certify.wright_omega(e["z"]).log()
    spoiled = lambda e: same(e) * (1 + acb(arb("1e-3")))
    assert certify.prove_ratio(exact, same, 1e-6, {"z": (0.5, 2e5)}, log=["z"])["proven"]
    assert certify.prove_ratio(exact, spoiled, 1.01e-3, {"z": (0.5, 2e5)}, log=["z"])["proven"]
    assert certify.prove_ratio(exact, spoiled, 0.99e-3, {"z": (0.5, 2e5)}, log=["z"])["refuted"]


def test_a_root_by_interval_newton_is_proven_and_a_spoiled_one_refused():
    F, Fz, Fp = (lambda z, p: z * z - p), (lambda z, p: 2 * z), (lambda z, p: acb(-1))

    def start(P):
        lo, hi = float(P.real.lower()), float(P.real.upper())
        return 0.99 * lo ** 0.5, 1.01 * hi ** 0.5
    r = lambda e: certify.root(F, Fz, Fp, e["p"], start)
    assert certify.prove_ratio("sqrt(p)", r, 1e-9, {"p": (0.25, 9)})["proven"]
    spoiled = lambda e: r(e) * (1 + acb(arb("1e-4")))
    assert certify.prove_ratio("sqrt(p)", spoiled, 1.01e-4, {"p": (0.25, 9)})["proven"]
    assert certify.prove_ratio("sqrt(p)", spoiled, 0.99e-4, {"p": (0.25, 9)})["refuted"]
    with pytest.raises(ValueError):                                     # a start that does not hold the root
        certify.root(F, Fz, Fp, acb(4), lambda P: (2.5, 3))


def test_faddeeva_and_its_derivative_are_enclosed_on_both_branches_and_wide_balls():
    ctx.prec = PREC
    with mp.workdps(40):
        w = lambda z: mp.exp(-z * z) * mp.erfc(-1j * z)
        for z in (mp.mpc("0.7", "0.3"), mp.mpc("1.2", "1.5"), mp.mpc("0.7", "3"), mp.mpc("40", "35")):
            got = certify.faddeeva(acb(arb(mp.nstr(z.real, 40)), arb(mp.nstr(z.imag, 40))))
            assert inside(got, w(z), 1e-25 * float(abs(w(z))))
        for (x0, x1), (y0, y1) in (((0.6, 0.9), (0.2, 0.4)), ((2.0, 2.3), (2.4, 2.6)), ((800, 801), (700, 701))):
            Z = acb(wide(x0, x1).real, wide(y0, y1).real)
            b, d = certify.faddeeva(Z), certify.faddeeva_prime(Z)
            for i in range(5):
                for j in range(5):
                    z = mp.mpc(x0 + (x1 - x0) * i / 4, y0 + (y1 - y0) * j / 4)
                    assert inside(b, w(z), 1e-20) and inside(d, -2 * z * w(z) + 2j / mp.sqrt(mp.pi), 1e-20)


# ------------------------------------------------------------------ the exact references of published formulas

def test_colebrook_in_closed_form_solves_the_equation_on_points_and_whole_boxes():
    ctx.prec = PREC
    with mp.workdps(40):
        for Re, r in (("5000", "0.01"), ("1e8", "0.05"), ("4000", "1e-6"), ("123456", "3e-4")):
            eq = lambda x: x + 2 * mp.log10(mp.mpf(r) / mp.mpf("3.7") + mp.mpf("2.51") * x / mp.mpf(Re))
            want = mp.findroot(eq, 7)
            assert inside(published.colebrook_x({"Re": ball_of(Re), "r": ball_of(r)}), want, 1e-30)
    # on a wide box of both inputs (and as a jet), the closed form contains the root at every point inside
    Re_b, r_b = wide(4000, 6000), wide("0.03", "0.05")
    x = published.colebrook_x({"Re": certify.D1(Re_b, 1), "r": r_b})
    with mp.workdps(40):
        for Re in (4000, 5000, 6000):
            for r in ("0.03", "0.04", "0.05"):
                eq = lambda x, Re=Re, r=r: x + 2 * mp.log10(mp.mpf(r) / mp.mpf("3.7") + mp.mpf("2.51") * x / Re)
                root = mp.findroot(eq, 7)
                assert inside(x.v, root, 1e-25)
                dx = mp.diff(lambda R: mp.findroot(lambda y: y + 2 * mp.log10(mp.mpf(r) / mp.mpf("3.7")
                                                                             + mp.mpf("2.51") * y / R), 7), Re)
                assert inside(x.d, dx, 1e-20)


def test_swamee_jain_corner_is_proven_and_a_lower_bound_refused():
    box = {"Re": (5e3, 6e3), "r": (8e-3, 1e-2)}
    r = certify.certify_ratio(published.colebrook, published.swamee_jain, box, log=["Re", "r"])
    assert r["proven"] and 0.0282 < r["error_at_least"] <= r["bound"] < 0.0284
    no = certify.prove_ratio(published.colebrook, published.swamee_jain, r["error_at_least"] * 0.999, box,
                             log=["Re", "r"])
    assert no["refuted"]


def test_the_voigt_width_is_the_half_maximum_point():
    ctx.prec = PREC
    with mp.workdps(40):
        w = lambda z: mp.exp(-z * z) * mp.erfc(-1j * z)
        for q in ("0", "0.29", "3", "250"):
            a = mp.mpf(q) * mp.sqrt(mp.log(2))
            u = mp.findroot(lambda u: mp.re(w(mp.mpc(u, a))) - mp.re(w(mp.mpc(0, a))) / 2, 0.5346 * a + 0.9)
            assert inside(published.voigt_width({"q": ball_of(q)}), u / mp.sqrt(mp.log(2)), 1e-25)
    assert 3.05e-6 < published.voigt_lorentz_tail(1e4) < 3.1e-6     # the formula's limit: 0.5346 + sqrt(0.2166) - 1
    box = {"q": (0.25, 0.33)}
    r = certify.certify_ratio(published.voigt_width, published.olivero_longbothum, box)
    assert r["proven"] and 2.366e-4 < r["error_at_least"] <= r["bound"] < 2.38e-4
    assert certify.prove_ratio(published.voigt_width, published.olivero_longbothum, 2.0e-4, box)["refuted"]


def test_the_plane_wall_series_is_enclosed_and_the_one_term_rule_checked():
    ctx.prec = PREC

    def series(Bi, Fo, x, n=60):
        zs = []
        for k in range(n):
            lo, hi = k * mp.pi + mp.mpf("1e-30"), k * mp.pi + mp.pi / 2 - mp.mpf("1e-30")
            zs.append(mp.findroot(lambda z: z * mp.sin(z) - Bi * mp.cos(z), (lo, hi), solver="anderson"))
        t = [4 * mp.sin(z) / (2 * z + mp.sin(2 * z)) * mp.exp(-z * z * Fo) * mp.cos(z * x) for z in zs]
        return t[0] / mp.fsum(t) - 1
    with mp.workdps(40):
        for Bi, Fo in (("0.01", "0.2"), ("4", "0.2"), ("100", "0.35")):
            for x in (0, 1):
                got = published.wall_one_term_error(x)({"Bi": ball_of(Bi), "Fo": ball_of(Fo)})
                assert inside(got, series(mp.mpf(Bi), mp.mpf(Fo), x), 1e-28)
        h = published.wall_one_term_error(1)({"Bi": wide(3.8, 4.2), "Fo": wide("0.2", "0.21")})
        for Bi in (3.8, 4.0, 4.2):
            for Fo in ("0.2", "0.205", "0.21"):
                assert inside(h, series(mp.mpf(Bi), mp.mpf(Fo), 1), 1e-20)
    box = {"Bi": (3.5, 4.5), "Fo": (0.2, 0.25)}
    r = certify.certify_ratio(None, None, box, log=["Bi"], error=published.wall_one_term_error(1))
    assert r["proven"] and 0.0365 < r["error_at_least"] <= r["bound"] < 0.0366
    assert certify.prove_ratio(None, None, 0.0364, box, log=["Bi"], error=published.wall_one_term_error(1))["refuted"]
    assert published.wall_tail_bound(10, 1) < 1e-29 and published.wall_tail_bound(10, 0) < 1e-29
