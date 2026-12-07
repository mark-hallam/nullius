"""Independent check of the closed form for the Hall factor (docs/findings/hall-factor.md).

Recomputed from Fermi-Dirac integrals with 40-digit arithmetic; uses neither the referee's code nor the
pack's data. Run: python scripts/verify_hall_factor_law.py  (about a minute)

r_H = (3/4) F_{1/2}(eta) F_{-1/2}(eta) / F_0(eta)^2,  s = S e/k_B = 2 F_1/F_0 - eta,  u = exp(2 - s).
1. Classical series: r_H/(3 pi/8) = 1 + c1 u + c2 u^2 + ..., c1 = 1 - 3 sqrt(2)/4 (exact, SymPy).
2. Metallic series: r_H = 1 + 3 s^2/(4 pi^2) + ...
3. Largest relative error of the two closed forms, and of the 2022 sigmoid, over 5,000 points.
"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 40
K_E_UV = mp.mpf("86.17333262")                 # k_B/e in uV/K
HALF = mp.mpf(1) / 2


def sommerfeld(j, eta, terms=12):
    total = mp.mpf(1)
    for n in range(1, terms):
        falling = mp.mpf(1)
        for i in range(2 * n):
            falling *= (j + 1 - i)
        total += 2 * (1 - mp.mpf(2) ** (1 - 2 * n)) * mp.zeta(2 * n) * falling / eta ** (2 * n)
    return eta ** (j + 1) / (j + 1) * total


def fermi_half(j, eta):
    return mp.re(-mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(eta))) if eta < 70 else sommerfeld(j, eta)


def exact(eta):
    eta = mp.mpf(eta)
    if eta < 70:
        x = mp.exp(eta)
        f0, f1 = mp.log1p(x), -mp.polylog(2, -x)
    else:
        f0, f1 = eta + mp.log1p(mp.exp(-eta)), eta ** 2 / 2 + mp.pi ** 2 / 6 + mp.polylog(2, -mp.exp(-eta))
    return 2 * f1 / f0 - eta, mp.mpf(3) / 4 * fermi_half(HALF, eta) * fermi_half(-HALF, eta) / f0 ** 2


def short(s):
    u = mp.exp(2 - s)
    classical = 3 * mp.pi / 8 * (1 - (3 * mp.sqrt(2) / 4 - 1) * u)
    metallic = 1 + 3 * s ** 2 / (4 * mp.pi ** 2)
    return classical + (metallic - classical) / (1 + (3 * mp.sinh(s / 2) / 2) ** mp.mpf("4.8"))


def precise(s):
    u = mp.exp(2 - s)
    classical = 3 * mp.pi / 8 * (1 + mp.mpf("0.139528") * u) / (1 + mp.mpf("0.200188") * u)
    metallic = 1 + 3 * s ** 2 / (4 * mp.pi ** 2)
    return classical + (metallic - classical) / (1 + (2 * mp.sinh(s / 2) / mp.mpf("0.7")) ** mp.mpf("5.8"))


def lim2022(s):
    return mp.mpf("1.17") - mp.mpf("0.216") / (1 + mp.exp((s * K_E_UV - 101) / mp.mpf("67.1")))


def classical_series(order=3):
    x, u = sp.symbols("x u", positive=True)
    f0 = sum(sp.Rational((-1) ** (k + 1), k) * x ** k for k in range(1, order + 2))
    f1 = sum(sp.Rational((-1) ** (k + 1), k ** 2) * x ** k for k in range(1, order + 2))
    fp = sum((-1) ** (k + 1) * x ** k / (k * sp.sqrt(k)) for k in range(1, order + 2))     # F_{1/2}/Gamma(3/2)
    fm = sum((-1) ** (k + 1) * x ** k / sp.sqrt(k) for k in range(1, order + 2))            # F_{-1/2}/Gamma(1/2)
    s_plus_log = sp.series(2 * f1 / f0, x, 0, order).removeO()
    xu = u
    for _ in range(order):
        xu = sp.series(u * sp.exp(s_plus_log.subs(x, xu) - 2), u, 0, order).removeO()
    ser = sp.series((fp * fm / f0 ** 2).subs(x, xu), u, 0, order).removeO()                 # r_H / (3 pi/8)
    return [sp.simplify(sp.expand(ser).coeff(u, k)) for k in range(order)]


def main():
    c = classical_series()
    print("1. r_H/(3 pi/8) =", " + ".join(f"({q})*u^{k}" for k, q in enumerate(c)))
    assert c[0] == 1 and sp.simplify(c[1] - (1 - 3 * sp.sqrt(2) / 4)) == 0
    c1, c2 = float(c[1]), float(c[2])
    assert abs((c1 - c2 / c1) - 0.139528) < 1e-6 and abs(-c2 / c1 - 0.200188) < 1e-6      # the Pade form used

    s, r = exact(800)
    print(f"2. eta = 800: (r_H - 1)/s^2 = {mp.nstr((r - 1) / s ** 2, 9)}  (3/(4 pi^2) = {mp.nstr(3 / (4 * mp.pi ** 2), 9)})")
    assert abs((r - 1) / s ** 2 * 4 * mp.pi ** 2 / 3 - 1) < mp.mpf("1e-4")

    etas = [mp.mpf(-45) + mp.mpf(60) * k / 3000 for k in range(3001)]
    etas += [mp.mpf(15) * (mp.mpf(200000) / 15) ** (mp.mpf(k) / 1999) for k in range(1, 2000)]
    worst = {"short form": (mp.mpf(-1), mp.mpf(0)), "precise form": (mp.mpf(-1), mp.mpf(0)), "Lim 2022": (mp.mpf(-1), mp.mpf(0))}
    for eta in etas:
        s, r = exact(eta)
        for name, f in (("short form", short), ("precise form", precise), ("Lim 2022", lim2022)):
            worst[name] = max(worst[name], (abs(f(s) / r - 1), s))
    print(f"3. {len(etas)} points, S from {mp.nstr(exact(etas[-1])[0] * K_E_UV, 3)} to {mp.nstr(exact(etas[0])[0] * K_E_UV, 5)} uV/K")
    for name, (e, s) in worst.items():
        print(f"   {name:13} largest error {mp.nstr(100 * e, 4)}% at S = {mp.nstr(s * K_E_UV, 4)} uV/K")
    assert worst["short form"][0] < mp.mpf("4e-4") and worst["precise form"][0] < mp.mpf("7e-5")
    assert worst["Lim 2022"][0] > mp.mpf("5e-3")
    print("PASS")


if __name__ == "__main__":
    main()
