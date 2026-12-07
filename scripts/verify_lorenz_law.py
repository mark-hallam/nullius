"""Independent check of the closed form for the Lorenz number (docs/findings/lorenz-seebeck.md).

Everything here is recomputed from Fermi-Dirac integrals with 50-digit arithmetic; nothing is read from
the pack's data file and the referee's code is not used. Run: python scripts/verify_lorenz_law.py

1. Exact series on the classical side: L (e/k_B)^2 = 2 + u/4 + 0 u^2 + 0 u^3 - (7/81000) u^4 + ...,
   u = exp(2 - s), s = S e/k_B. The coefficients are exact rationals (SymPy).
2. Exact form on the metallic side: L (e/k_B)^2 = pi^2/3 - s^2, up to terms of order eta*exp(-eta) with
   eta = pi^2/(3 s): smaller than any power of s.
3. Largest relative error of the closed form, and of the 2015 formula, over 20,000 points.
"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 50
A, POWER = mp.mpf("0.635"), 7
K_E = mp.mpf("1.380649e-23") / mp.mpf("1.602176634e-19")     # V/K, exact SI


def fermi(j, eta):
    return -mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(eta))


def exact(eta):
    f0, f1, f2 = fermi(0, eta), fermi(1, eta), fermi(2, eta)
    return 2 * f1 / f0 - eta, (3 * f0 * f2 - 4 * f1 ** 2) / f0 ** 2


def law(s):
    classical = 2 + mp.exp(2 - s) / 4
    metallic = mp.pi ** 2 / 3 - s ** 2
    return classical + (metallic - classical) / (1 + (mp.sinh(s) / A) ** POWER)


def kim2015(s):
    S_uV = s * K_E * 1e6
    return (mp.mpf("1.5") + mp.exp(-S_uV / 116)) * mp.mpf("1e-8") / K_E ** 2


def classical_series(order=5):
    x, u = sp.symbols("x u", positive=True)
    n = order + 3
    f0 = sum(sp.Rational((-1) ** (k + 1), k) * x ** k for k in range(1, n))
    f1 = sum(sp.Rational((-1) ** (k + 1), k ** 2) * x ** k for k in range(1, n))
    f2 = 2 * sum(sp.Rational((-1) ** (k + 1), k ** 3) * x ** k for k in range(1, n))
    ell = sp.series((3 * f0 * f2 - 4 * f1 ** 2) / f0 ** 2, x, 0, order).removeO()
    s_plus_log = sp.series(2 * f1 / f0, x, 0, order).removeO()          # s = this - log(x)
    xu = u
    for _ in range(order + 1):                                            # invert x = u exp(s_plus_log(x) - 2)
        xu = sp.series(u * sp.exp(s_plus_log.subs(x, xu) - 2), u, 0, order).removeO()
    return sp.Poly(sp.series(ell.subs(x, xu), u, 0, order).removeO(), u).all_coeffs()[::-1]


def main():
    c = classical_series()
    print("1. classical series in u = exp(2 - s):", " + ".join(f"({q})*u^{k}" for k, q in enumerate(c)))
    assert c[:4] == [2, sp.Rational(1, 4), 0, 0] and c[4] == sp.Rational(-7, 81000)

    worst = 0
    for s in ("0.05", "0.1", "0.2", "0.3"):
        s = mp.mpf(s)
        eta = mp.findroot(lambda e: exact(e)[0] - s, mp.pi ** 2 / (3 * s))
        gap = abs(exact(eta)[1] - (mp.pi ** 2 / 3 - s ** 2))
        bound = 3 * (1 + mp.pi ** 2 / (3 * s)) * mp.exp(-mp.pi ** 2 / (3 * s))    # ~ eta * exp(-eta)
        print(f"2. s = {mp.nstr(s, 3)}: |L - (pi^2/3 - s^2)| = {mp.nstr(gap, 3)}  (exp(-pi^2/(3s)) = {mp.nstr(mp.exp(-mp.pi**2/(3*s)), 3)})")
        assert gap < bound
        lead = mp.exp(-mp.pi ** 2 / (3 * s)) * (mp.pi ** 2 / (3 * s) + 4 + (18 / mp.pi ** 2 - 1) * s)
        assert abs(gap / lead - 1) < mp.mpf("0.02") if s <= mp.mpf("0.2") else True   # the leading exponentially small term
        worst = max(worst, gap)

    etas = [mp.mpf(-45) + mp.mpf(60) * k / 12000 for k in range(12001)]            # s from 47 down to 0.22
    etas += [mp.mpf(15) * (mp.mpf(200000) / 15) ** (mp.mpf(k) / 7999) for k in range(1, 8000)]   # s down to 1.6e-5
    w_law = w_kim = (mp.mpf(-1), mp.mpf(0))
    for eta in etas:
        s, ell = exact(eta)
        w_law = max(w_law, (abs(law(s) / ell - 1), s))
        w_kim = max(w_kim, (abs(kim2015(s) / ell - 1), s))
    print(f"3. {len(etas)} points, S from {mp.nstr(etas[-1] and exact(etas[-1])[0] * K_E * 1e6, 3)} to "
          f"{mp.nstr(exact(etas[0])[0] * K_E * 1e6, 5)} uV/K")
    print(f"   closed form:  largest error {mp.nstr(100 * w_law[0], 4)}% at S = {mp.nstr(w_law[1] * K_E * 1e6, 4)} uV/K")
    print(f"   Kim 2015:     largest error {mp.nstr(100 * w_kim[0], 4)}% at S = {mp.nstr(w_kim[1] * K_E * 1e6, 4)} uV/K")
    assert w_law[0] < mp.mpf("6e-4")
    print("PASS")


if __name__ == "__main__":
    main()
