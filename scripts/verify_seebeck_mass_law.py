"""Independent check of the improved formula for the Seebeck effective mass (docs/findings/seebeck-mass.md).

Recomputed from Fermi-Dirac integrals with 50-digit arithmetic; uses neither the referee's code nor the
pack's data. Run: python scripts/verify_seebeck_mass_law.py

m_S = (h^2/(2 k_B T)) (n_H/(4 pi))^(2/3) q(s),  q = [(3/4) F_{-1/2}(eta)/F_0(eta)^2]^(2/3),  s = S e/k_B.
1. Classical series: q u^(2/3) / (3 sqrt(pi)/4)^(2/3) = 1 + ((1 - sqrt 2)/3) u + c2 u^2 + ..., u = exp(2 - s).
2. Metallic series: q / ((3/2)^(2/3) 3 s/pi^2) = 1 - s^2/(4 pi^2) + ...
3. Largest relative error of the improved formula, and of the 2022 formula, over 20,000 points.
"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 50
A_SWITCH, POWER = mp.mpf("0.926"), mp.mpf("6.66")
PADE_A, PADE_B = mp.mpf("-0.0614325"), mp.mpf("0.0766387")
K_E = mp.mpf("1.380649e-23") / mp.mpf("1.602176634e-19")
A_METAL = (mp.mpf(3) / 2) ** (mp.mpf(2) / 3) * 3 / mp.pi ** 2
A_CLASSICAL = (3 * mp.sqrt(mp.pi) / 4) ** (mp.mpf(2) / 3)


def sommerfeld(j, eta, terms=12):
    total = mp.mpf(1)
    for n in range(1, terms):
        falling = mp.mpf(1)
        for i in range(2 * n):
            falling *= (j + 1 - i)
        total += 2 * (1 - mp.mpf(2) ** (1 - 2 * n)) * mp.zeta(2 * n) * falling / eta ** (2 * n)
    return eta ** (j + 1) / (j + 1) * total


def exact(eta):
    if eta < 80:
        x = mp.exp(eta)
        f0, f1 = mp.log1p(x), -mp.polylog(2, -x)
        f_minus = mp.re(-mp.gamma(mp.mpf(1) / 2) * mp.polylog(mp.mpf(1) / 2, -x))
    else:
        f0, f1 = eta + mp.log1p(mp.exp(-eta)), eta ** 2 / 2 + mp.pi ** 2 / 6 + mp.polylog(2, -mp.exp(-eta))
        f_minus = sommerfeld(-mp.mpf(1) / 2, eta)
    return 2 * f1 / f0 - eta, (mp.mpf(3) / 4 * f_minus / f0 ** 2) ** (mp.mpf(2) / 3)


def law(s):
    u = mp.exp(2 - s)
    classical = A_CLASSICAL * mp.exp(2 * (s - 2) / 3) * (1 + PADE_A * u) / (1 + PADE_B * u)
    metallic = A_METAL * s * (1 + 3 * s ** 2 / (8 * mp.pi ** 2)) ** (-mp.mpf(2) / 3)
    return classical + (metallic - classical) / (1 + (s / A_SWITCH) ** POWER)


def snyder2022(s):
    base = mp.exp(s - 2) - mp.mpf("0.17")
    if base <= 0:
        return None                                    # no real value below 19.6 uV/K
    sw = 5 * (s - 1 / s)
    return A_METAL * (3 * base ** (mp.mpf(2) / 3) / (1 + mp.exp(-sw)) + s / (1 + mp.exp(sw)))


def classical_series():
    x, u = sp.symbols("x u", positive=True)
    order = 4          # the u^2 coefficient of the result needs x(u) through u^3: one order more than it looks
    f0 = sum(sp.Rational((-1) ** (k + 1), k) * x ** k for k in range(1, order + 2))
    f1 = sum(sp.Rational((-1) ** (k + 1), k ** 2) * x ** k for k in range(1, order + 2))
    fm = sum((-1) ** (k + 1) * x ** k / sp.sqrt(k) for k in range(1, order + 2))
    s_plus_log = sp.series(2 * f1 / f0, x, 0, order).removeO()
    xu = u
    for _ in range(order):
        xu = sp.series(u * sp.exp(s_plus_log.subs(x, xu) - 2), u, 0, order).removeO()
    ser = sp.series((u * fm.subs(x, xu) / f0.subs(x, xu) ** 2) ** sp.Rational(2, 3), u, 0, order).removeO()
    return [sp.simplify(sp.expand(ser).coeff(u, k)) for k in range(3)]


def main():
    c = classical_series()
    print("1. classical series:", " + ".join(f"({sp.nsimplify(q)})*u^{k}" for k, q in enumerate(c)))
    assert c[0] == 1 and sp.simplify(c[1] - (1 - sp.sqrt(2)) / 3) == 0
    assert sp.simplify(c[2] - (sp.Rational(1, 54) - 5 * sp.sqrt(2) / 18 + 2 * sp.sqrt(3) / 9)) == 0
    for eta in (-9, -12):                # the same coefficient from the exact relation, not from this series
        sv, qv = exact(mp.mpf(eta))
        uv = mp.exp(2 - sv)
        lim = (qv * uv ** (mp.mpf(2) / 3) / A_CLASSICAL - 1 - float(c[1]) * uv) / uv ** 2
        assert abs(lim - float(c[2])) < 20 * uv, (eta, lim)
    c1, c2 = float(c[1]), float(c[2])
    assert abs((c1 - c2 / c1) - float(PADE_A)) < 1e-6 and abs(-c2 / c1 - float(PADE_B)) < 1e-6   # the Pade form used

    for s in ("0.02", "0.05"):
        s = mp.mpf(s)
        eta = mp.findroot(lambda e: exact(e)[0] - s, mp.pi ** 2 / (3 * s))
        slope = (1 - exact(eta)[1] / (A_METAL * s)) / s ** 2
        print(f"2. s = {mp.nstr(s, 3)}: (1 - q/((3/2)^(2/3) 3s/pi^2))/s^2 = {mp.nstr(slope, 8)}  (1/(4 pi^2) = {mp.nstr(1/(4*mp.pi**2), 8)})")
        assert abs(slope * 4 * mp.pi ** 2 - 1) < mp.mpf("2e-3")

    etas = [mp.mpf(-45) + mp.mpf(60) * k / 12000 for k in range(12001)]
    etas += [mp.mpf(15) * (mp.mpf(200000) / 15) ** (mp.mpf(k) / 7999) for k in range(1, 8000)]
    w_law = w_sny = (mp.mpf(-1), mp.mpf(0))
    undefined_below = mp.mpf(0)
    for eta in etas:
        s, q = exact(eta)
        w_law = max(w_law, (abs(law(s) / q - 1), s))
        p = snyder2022(s)
        if p is None:
            undefined_below = max(undefined_below, s)
        else:
            w_sny = max(w_sny, (abs(p / q - 1), s))
    uV = lambda v: mp.nstr(v * K_E * 1e6, 4)
    print(f"3. {len(etas)} points, S from {mp.nstr(exact(etas[-1])[0] * K_E * 1e6, 3)} to {mp.nstr(exact(etas[0])[0] * K_E * 1e6, 5)} uV/K")
    print(f"   improved formula: largest error {mp.nstr(100 * w_law[0], 4)}% at S = {uV(w_law[1])} uV/K")
    print(f"   Snyder 2022:      largest error {mp.nstr(100 * w_sny[0], 4)}% at S = {uV(w_sny[1])} uV/K; no real value below {uV(undefined_below)} uV/K")
    assert w_law[0] < mp.mpf("4e-3") and w_sny[0] > mp.mpf("2e-2")
    print("PASS")


if __name__ == "__main__":
    main()
