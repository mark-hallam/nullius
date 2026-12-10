"""Batch 3 exact references (nullius.published3): each is checked against an independent mpmath calculation, each
proven bound is checked to be two-sided on a small box, and a deliberately spoiled formula or value is refused."""

import mpmath as mp
import pytest

pytest.importorskip("flint")

from flint import acb, arb, ctx  # noqa: E402

from nullius import certify as C  # noqa: E402
from nullius import published3 as Q  # noqa: E402

ctx.prec = 128


def num(b) -> float:
    return float(acb(b).real.mid())


def inside(b, want, rel: float = 1e-12) -> bool:
    return bool(acb(b).real.overlaps(arb(repr(float(want)), abs(float(want)) * rel + 1e-300)))


# ------------------------------------------------------------------ Peters inspiral time

def peters_mp(e0: float):
    with mp.workdps(30):
        e0 = mp.mpf(e0)
        g = lambda e: e ** (mp.mpf(12) / 19) / (1 - e ** 2) * (1 + 121 * e ** 2 / 304) ** (mp.mpf(870) / 2299)
        f = lambda e: e ** (mp.mpf(29) / 19) * (1 + 121 * e ** 2 / 304) ** (mp.mpf(1181) / 2299) / (1 - e ** 2) ** 1.5
        pts = [0, e0 / 2, e0 - (1 - e0) * 4, e0 - (1 - e0), e0] if e0 > 0.9 else [0, e0 / 2, e0]
        return (mp.mpf(48) / 19) / g(e0) ** 4 * mp.quad(f, sorted(set(p for p in pts if 0 <= p <= e0)))


def test_peters_ratio_matches_the_direct_integral():
    for e0 in (0.05, 0.5, 0.9, 0.997):
        assert inside(Q.peters_ratio({"y": acb(1 - arb(repr(e0)))}), peters_mp(e0), 1e-12)


def test_mandel_bound_is_two_sided_and_a_spoiled_coefficient_refused():
    box = {"y": (0.0015, 0.003)}                            # contains the worst point, 1 - e0 = 0.002147
    assert C.prove_ratio(Q.peters_ratio, Q.mandel(), 0.02805, box, log=["y"])["proven"]
    assert C.prove_ratio(Q.peters_ratio, Q.mandel(), 0.0280, box, log=["y"])["refuted"]
    spoiled = Q.mandel(c=("0.26", "0.33", "0.2"))            # 0.27 -> 0.26
    assert C.prove_ratio(Q.peters_ratio, spoiled, 0.02805, box, log=["y"])["refuted"]


def test_peters_end_lemmas_cover_the_true_errors():
    s = Q.peters_small_e_lemma(Q.mandel())
    m = Q.mandel()
    for e0 in (0.001, 0.01):
        y = acb(1 - arb(repr(e0)))
        assert abs(num(m({"y": y})) / float(peters_mp(e0)) - 1) <= s["bound"]
    h = Q.peters_high_e_lemma(Q.peters_high_e_prefactor, 1e-12)
    assert h["bound"] < 1e-3
    y = acb(arb("1e-12"))
    err = num(Q.peters_high_e({"y": y})) / num(Q.peters_ratio({"y": y})) - 1
    assert abs(err) <= h["bound"]


# ------------------------------------------------------------------ Randles-Sevcik

def test_randles_sevcik_peak_is_proven_and_matches_mpmath():
    r = Q.randles_sevcik_peak()
    with mp.workdps(30):
        x = mp.findroot(lambda t: mp.polylog(-1.5, -mp.exp(t)), 1.1)
        F = -mp.polylog(-0.5, -mp.exp(x))
    assert inside(r["x_star"], x.real, 1e-15) and inside(r["peak"], F.real, 1e-15)
    assert r["peak"] > arb("0.44625") and r["peak"] < arb("0.44635")          # 0.4463 is right as rounded
    assert not (r["peak"] > arb("0.44615") and r["peak"] < arb("0.44625"))   # a spoiled 0.4462 is not
    k = Q.randles_sevcik_constant(r["peak"])
    assert k > arb("268635") and k < arb("268655") and not k > arb("268650")  # 2.6865e5; 2.687e5 refused


# ------------------------------------------------------------------ Blasius and Thomas-Fermi

def test_blasius_enclosure_contains_boyds_value_and_refuses_a_wrong_one():
    r = Q.blasius_constant(T=10, h=0.05, order=30, prec=192)
    v = r["fpp0"]
    assert v.overlaps(arb("0.332057336215196299", 1e-18))
    assert not v.overlaps(arb("0.332043934904293"))                       # the second Wikipedia value
    assert r["width"] < 1e-18


def test_blasius_spoiled_equation_moves_the_constant():
    def spoiled(y, n):                                                     # F''' = -0.51 F F''
        F, P, Qq = [y[0]], [y[1]], [y[2]]
        for k in range(n):
            conv = sum((F[i] * Qq[k - i] for i in range(k + 1)), arb(0))
            F.append(P[k] / (k + 1))
            P.append(Qq[k] / (k + 1))
            Qq.append(-arb("0.51") * conv / (k + 1))
        return [F, P, Qq]
    old = Q.blasius_coefs
    try:
        Q.blasius_coefs = spoiled
        v = Q.blasius_constant(T=10, h=0.05, order=30, prec=192)["fpp0"]
    finally:
        Q.blasius_coefs = old
    assert not v.overlaps(arb("0.332057336215196299", 1e-18))


def test_thomas_fermi_bracket_and_the_misprinted_slope_refused():
    r = Q.thomas_fermi_slope("-1.5881", "-1.5880", prec=192)
    assert r["proven"]
    bad = Q.thomas_fermi_slope("-1.5881", "-1.5880659888022421", prec=192)
    assert bad["hi_outcome"]["outcome"] == "up"           # the printed slope is above the true one
    swapped = Q.thomas_fermi_slope("-1.5880", "-1.5881", prec=192)
    assert not swapped["proven"]


# ------------------------------------------------------------------ worm-like chain

def x_mp(f: float, N: int = 40):
    with mp.workdps(30):
        def E0(ff):
            H = mp.matrix(N, N)
            for l in range(N):
                H[l, l] = mp.mpf(l * (l + 1)) / 2
                if l + 1 < N:
                    H[l, l + 1] = H[l + 1, l] = -ff * (l + 1) / mp.sqrt((2 * l + 1) * (2 * l + 3))
            return min(mp.eigsy(H, eigvals_only=True))
        h = mp.mpf("1e-8")
        return -(E0(f + h) - E0(f - h)) / (2 * h)


def test_wlc_extension_matches_a_matrix_calculation():
    for f in (0.05, 1.0, 10.0):
        assert inside(Q.wlc_extension({"f": acb(arb(repr(f)))}), x_mp(f), 1e-10)


def test_marko_siggia_bound_is_two_sided_and_a_spoiled_constant_refused():
    box = {"f": (1.2, 1.6)}                                  # contains the worst point, f = 1.380, 16.66%
    ex, ap = Q.force_exact, Q.force_of(Q.marko_siggia_force)
    assert C.prove_ratio(ex, ap, 0.1667, box, log=["f"])["proven"]
    assert C.prove_ratio(ex, ap, 0.1665, box, log=["f"])["refuted"]
    spoiled = lambda x: 1 / (4 * (1 - x) * (1 - x)) - Q._n("0.24") + x
    assert C.prove_ratio(ex, Q.force_of(spoiled), 0.1667, box, log=["f"])["refuted"]


def test_bouchiat_refused_at_its_claimed_hundredth_of_a_percent():
    box = {"f": (0.06, 0.1)}                                 # Flyvbjerg's low-force region
    ex, ap = Q.force_exact, Q.force_of(Q.bouchiat_force())
    assert C.prove_ratio(ex, ap, 0.0001, box, log=["f"])["refuted"]


def test_wlc_low_force_lemma_covers_the_true_errors():
    lem = Q.wlc_low_force_lemma(Q.bouchiat_over_x(), 1e-3)
    for f in (1e-4, 1e-3):
        x = x_mp(f)
        err = abs(num(Q.bouchiat_force()(acb(arb(repr(float(x)))))) / f - 1)
        assert err <= lem["bound"]


# ------------------------------------------------------------------ SIR peak time

def tau_mp(k: float, eta: float):
    with mp.workdps(30):
        I = lambda v: 1 - mp.exp(-v) - k * v + eta * mp.exp(-v)
        V = mp.log((1 - eta) / k)
        pts = [0] + [eta * 10 ** j for j in range(0, 12) if eta * 10 ** j < V] + [V]
        return mp.quad(lambda v: 1 / I(v), pts)


def test_sir_peak_time_matches_mpmath_and_the_published_table():
    for k, eta in ((0.6, 1.27e-6), (0.3, 0.01), (0.9, 1e-8)):
        assert inside(Q.sir_peak_time({"k": acb(arb(repr(k))), "eta": acb(arb(repr(eta)))}), tau_mp(k, eta), 1e-12)
    env = {"k": acb(arb("0.6")), "eta": acb(arb("1.27e-6"))}
    assert abs(num(Q.sir_peak_time(env)) - 32.1149) < 1e-4       # Kroger et al. 2021, Table 2: exact 32.1149
    assert abs(num(Q.sir_mt(env)) - 31.7928) < 1e-4             # and MT 31.7928


def test_sir_mt_bound_is_two_sided_and_a_spoiled_formula_refused():
    box = {"k": (0.25, 0.35), "eta": (1e-3, 1e-2)}
    assert C.prove_ratio(Q.sir_peak_time, Q.sir_mt, 0.034, box, log=["eta"])["proven"]
    assert C.prove_ratio(Q.sir_peak_time, Q.sir_mt, 0.031, box, log=["eta"])["refuted"]

    def spoiled(env):                                         # the factor 2 - 3k changed to 2.05 - 3k
        return Q.sir_mt(env) * (2 - 3 * env["k"]) / (Q._n("2.05") - 3 * env["k"])
    assert C.prove_ratio(Q.sir_peak_time, spoiled, 0.034, box, log=["eta"])["refuted"]
