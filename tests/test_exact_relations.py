"""The exact relations of docs/findings/exact-relations.md, re-derived here with separate code."""
import mpmath as mp
import pytest

mp.mp.dps = 30
F = lambda j, eta: -mp.polylog(j + 1, -mp.exp(eta))          # complete Fermi-Dirac integral, normalised


def transport(eta, lam):
    f0, f1, f2 = F(lam, eta), F(lam + 1, eta), F(lam + 2, eta)
    eps = (lam + 2) * f1 / f0
    # mpmath returns a zero imaginary part for non-integer orders at positive eta: drop it
    return mp.re(eps - eta), mp.re((lam + 2) * (lam + 3) * f2 / f0 - eps ** 2), mp.re(f0)        # s, L, G


@pytest.mark.parametrize("G", ["0.3", "2", "9"])
def test_seebeck_is_the_entropy_of_a_two_dimensional_gas(G):
    G = mp.mpf(G)
    s, _, g = transport(mp.log(mp.expm1(G)), 0)
    assert g == pytest.approx(G, rel=1e-25)
    fermi = mp.pi ** 2 / (3 * G) + mp.log(1 - mp.exp(-G)) - 2 / G * mp.polylog(2, mp.exp(-G))
    j2 = mp.quad(lambda t: t * t / (mp.expm1(t) * -mp.expm1(-t)), [0, G])
    bose = j2 / G + G / mp.expm1(G) - mp.log(1 - mp.exp(-G))
    assert float(s) == pytest.approx(float(fermi), rel=1e-14) and float(s) == pytest.approx(float(bose), rel=1e-14)
    slope = mp.diff(lambda e: transport(e, 0)[0], mp.log(mp.expm1(G))) / (mp.diff(lambda e: transport(e, 0)[2], mp.log(mp.expm1(G))) / G)
    assert float(slope) == pytest.approx(float(G / (1 - mp.exp(-G)) - s - mp.log(mp.expm1(G))), rel=1e-12)


@pytest.mark.parametrize("lam", [0, 0.7, 1, 2])
@pytest.mark.parametrize("eta", [-3, 0.4, 6])
def test_relation_between_three_measured_quantities(lam, eta):
    lam, eta = mp.mpf(lam), mp.mpf(eta)
    s, L, G = transport(eta, lam)
    d = lambda k: mp.re(mp.diff(lambda e: transport(e, lam)[k], eta))
    dln = d(2) / G                                           # d ln(sigma) / d eta
    assert float(mp.re(L) + d(1) / dln) == pytest.approx(float(-(mp.re(s) + eta) * d(0) / dln), rel=1e-12)
    sdot = d(0) / dln
    assert float((mp.re(s) + eta + sdot) / (1 / dln)) == pytest.approx(float(lam + 1), rel=1e-12)     # the exponent itself


def test_exact_metal_side_relations():
    for eta in (30, 45):
        s, L, _ = transport(mp.mpf(eta), 1)
        assert abs(L - (13 * mp.pi ** 2 / 15 - s ** 2 - 8 * mp.pi / 15 * mp.sqrt(mp.pi ** 2 - 3 * s ** 2))) < 10 * mp.exp(-eta)
        s, L, _ = transport(mp.mpf(eta), 2)
        X, Y = L + s ** 2, 5 * L + s ** 2
        assert abs(135 * X ** 3 - 135 * mp.pi ** 2 * X * Y + 189 * mp.pi ** 4 * Y - 245 * mp.pi ** 6) < 1e5 * mp.exp(-eta)
