"""Independent check of the closed form for the weighted mobility (docs/findings/weighted-mobility.md).

Recomputed from Fermi-Dirac integrals with 50-digit arithmetic; uses neither the referee's code nor the
pack's data. Run: python scripts/verify_weighted_mobility_law.py

With s = S e/k_B, the weighted mobility is (3 h^3 sigma / (8 pi e (2 m_e k_B T)^(3/2))) * g(s), g = 1/F_0(eta).
1. Exact series on the classical side: g = (1/u) (1 + 0 u - u^2/72 + 0 u^3 - (7/86400) u^4 + ...), u = exp(2 - s).
2. Exact form on the metallic side: g = 3 s / pi^2, up to terms of order eta*exp(-eta), eta = pi^2/(3 s).
3. Largest relative error of the closed form, and of the 2020 formula, over 20,000 points.
4. Corollary: the reduced chemical potential itself, eta = log(exp(1/g) - 1), from the Seebeck coefficient.
"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 50
A, POWER = mp.mpf("0.72"), mp.mpf("7.5")
K_E = mp.mpf("1.380649e-23") / mp.mpf("1.602176634e-19")


def exact(eta):
    f0 = mp.log1p(mp.exp(eta)) if eta < 100 else eta + mp.log1p(mp.exp(-eta))
    f1 = -mp.polylog(2, -mp.exp(eta))
    return 2 * f1 / f0 - eta, 1 / f0


def law(s):
    classical = mp.exp(s - 2) - mp.exp(2 - s) / 72
    metallic = 3 * s / mp.pi ** 2
    return classical + (metallic - classical) / (1 + (2 * mp.sinh(s / 2) / A) ** POWER)


def snyder2020(s):
    return mp.exp(s - 2) / (1 + mp.exp(-5 * (s - 1))) + (3 * s / mp.pi ** 2) / (1 + mp.exp(5 * (s - 1)))


def classical_series(terms=5):
    """Coefficients of u*g in powers of u = exp(2 - s): eliminate x = exp(eta) between u = x*exp(2 - 2 F_1/F_0)
    and g = 1/F_0 with truncated power series in exact rationals."""
    n = terms + 1
    x, u = sp.symbols("x u")
    f0 = sum(sp.Rational((-1) ** (k + 1), k) * x ** (k - 1) for k in range(1, n + 2))        # F_0/x
    f1 = sum(sp.Rational((-1) ** (k + 1), k ** 2) * x ** (k - 1) for k in range(1, n + 2))   # F_1/x
    trunc = lambda e, v: sum(c * v ** k for (k,), c in sp.Poly(sp.expand(e), v).terms() if k <= n)

    def reciprocal(f):                       # 1/f for a series f = 1 + ...
        out, p = sp.Integer(0), sp.Integer(1)
        for _ in range(n + 1):
            out, p = out + p, trunc(p * (1 - f), x)
        return trunc(out, x)

    inv_f0 = reciprocal(f0)
    h = trunc(2 * f1 * inv_f0 - 2, x)        # s + log(x) - 2
    u_over_x, p = sp.Integer(0), sp.Integer(1)
    for k in range(n + 1):                   # exp(-h)
        u_over_x, p = u_over_x + p / sp.factorial(k), trunc(-p * h, x)
    u_over_x = trunc(u_over_x, x)
    x_over_u, xu = reciprocal(u_over_x), u
    for _ in range(n + 1):                   # revert u = x*(u/x) by iteration
        xu = trunc(u * x_over_u.subs(x, xu), u)
    ug = trunc(trunc(u_over_x * inv_f0, x).subs(x, xu), u)
    return [ug.coeff(u, k) for k in range(terms)]


def main():
    c = classical_series()
    print("1. u * g =", " + ".join(f"({q})*u^{k}" for k, q in enumerate(c)), " with u = exp(2 - s)")
    assert c == [1, 0, sp.Rational(-1, 72), 0, sp.Rational(-7, 86400)]
    eta = mp.mpf(-8)                     # the same coefficients, numerically: (u g - 1 + u^2/72) / u^4 -> -7/86400
    s, g = exact(eta)
    u = mp.exp(2 - s)
    assert abs((u * g - 1 + u ** 2 / 72) / u ** 4 + mp.mpf(7) / 86400) < mp.mpf("1e-8")

    for s in ("0.05", "0.1", "0.2", "0.3"):
        s = mp.mpf(s)
        eta = mp.findroot(lambda e: exact(e)[0] - s, mp.pi ** 2 / (3 * s))
        gap = abs(exact(eta)[1] / (3 * s / mp.pi ** 2) - 1)
        print(f"2. s = {mp.nstr(s, 3)}: |g / (3s/pi^2) - 1| = {mp.nstr(gap, 3)}  (exp(-pi^2/(3s)) = {mp.nstr(mp.exp(-mp.pi**2/(3*s)), 3)})")
        assert gap < 3 * (1 + mp.pi ** 2 / (3 * s)) * mp.exp(-mp.pi ** 2 / (3 * s))    # ~ eta * exp(-eta)

    etas = [mp.mpf(-45) + mp.mpf(60) * k / 12000 for k in range(12001)]
    etas += [mp.mpf(15) * (mp.mpf(200000) / 15) ** (mp.mpf(k) / 7999) for k in range(1, 8000)]
    w_law = w_all = w_20 = w_eta = (mp.mpf(-1), mp.mpf(0))
    for eta in etas:
        s, g = exact(eta)
        w_law = max(w_law, (abs(law(s) / g - 1), s))
        f0 = 1 / law(s)                                   # corollary: eta = log(exp(1/g) - 1)
        eta_law = mp.log(mp.expm1(f0)) if f0 < 50 else f0 + mp.log1p(-mp.exp(-f0))
        w_eta = max(w_eta, (abs(eta_law - eta) / max(1, abs(eta)), s))
        e = abs(snyder2020(s) / g - 1)
        w_all = max(w_all, (e, s))
        if s * K_E > mp.mpf("20e-6"):
            w_20 = max(w_20, (e, s))
    uV = lambda w: mp.nstr(w[1] * K_E * 1e6, 4)
    print(f"3. {len(etas)} points, S from {mp.nstr(exact(etas[-1])[0] * K_E * 1e6, 3)} to {mp.nstr(exact(etas[0])[0] * K_E * 1e6, 5)} uV/K")
    print(f"   closed form:           largest error {mp.nstr(100 * w_law[0], 4)}% at S = {uV(w_law)} uV/K")
    print(f"   Snyder 2020, S > 20:   largest error {mp.nstr(100 * w_20[0], 4)}% at S = {uV(w_20)} uV/K")
    print(f"   Snyder 2020, every S:  largest error {mp.nstr(100 * w_all[0], 4)}% at S = {uV(w_all)} uV/K")
    print(f"4. corollary eta = log(exp(1/g) - 1): largest |error in eta| / max(1, |eta|) = {mp.nstr(w_eta[0], 3)} at S = {uV(w_eta)} uV/K")
    assert w_law[0] < mp.mpf("7e-4") and w_eta[0] < mp.mpf("7e-4")
    print("PASS")


if __name__ == "__main__":
    main()
