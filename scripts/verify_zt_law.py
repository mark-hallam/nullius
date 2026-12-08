"""Independent check of the closed form for zT(S, B). No referee code, no pack data; mpmath only (about a minute).

Run: python scripts/verify_zt_law.py

One parabolic band, acoustic-phonon scattering. With s = |S| e/k_B and the quality factor
B = (k_B/e)^2 sigma_E0 T / kappa_L, the figure of merit is exactly zT = s^2 / (g/B + L), where
g = 1/F_0(eta), L = 6 F_2/F_0 - (2 F_1/F_0)^2 and s = 2 F_1/F_0 - eta (F_j the normalised Fermi-Dirac integrals).
1. That identity, from the definition zT = S^2 sigma T / (kappa_e + kappa_L).
2. Largest relative error of the closed form, and of Heo et al. 2026 Eq. 7 exactly as printed, for B from 0.05 to 2.
3. The peak zT and the Seebeck coefficient at the peak, exact against each formula.
"""
import mpmath as mp

mp.mp.dps = 30
KE = mp.mpf("1.380649e-23") / mp.mpf("1.602176634e-19") * 1e6          # k_B/e in uV/K
F = lambda j, eta: -mp.polylog(j + 1, -mp.exp(eta))


def exact(eta, B):
    f0, f1, f2 = F(0, eta), F(1, eta), F(2, eta)
    s = 2 * f1 / f0 - eta
    return s, s * s / (1 / (B * f0) + 6 * f2 / f0 - (2 * f1 / f0) ** 2)


def closed(s, B):
    g_c, g_m = mp.exp(s - 2) - mp.exp(2 - s) / 72, 3 * s / mp.pi ** 2
    g = g_c + (g_m - g_c) / (1 + (2 * mp.sinh(s / 2) / mp.mpf("0.72")) ** mp.mpf("7.5"))
    l_c, l_m = 2 + mp.exp(2 - s) / 4, mp.pi ** 2 / 3 - s * s
    ell = l_c + (l_m - l_c) / (1 + (mp.sinh(s) / mp.mpf("0.635")) ** 7)
    return s * s / (g / B + ell)


def heo2026(S_uV, B):
    """Eq. 7 as printed: k_B/e = 86.3 uV/K, the factor 1.34, and 116 uV/K."""
    x = S_uV / mp.mpf("86.3")
    blend = mp.exp(x - 2) / (1 + mp.exp(-5 * (x - 1))) + 3 * x / mp.pi ** 2 / (1 + mp.exp(5 * (x - 1)))
    return x * x / (blend / B + mp.mpf("1.34") * (mp.mpf("1.5") + mp.exp(-S_uV / 116)))


def main():
    # 1. the identity, from zT = S^2 sigma T/(kappa_e + kappa_L) in reduced units: sigma = sigma_E0 F_0,
    #    kappa_e = L (k_B/e)^2 sigma T, kappa_L = (k_B/e)^2 sigma_E0 T / B
    for eta, B in ((-2, mp.mpf("0.4")), (3, mp.mpf(1))):
        eta = mp.mpf(eta)
        f0, f1, f2 = F(0, eta), F(1, eta), F(2, eta)
        s, ell = 2 * f1 / f0 - eta, 6 * f2 / f0 - (2 * f1 / f0) ** 2
        direct = s * s * f0 / (ell * f0 + 1 / B)
        assert abs(direct / exact(eta, B)[1] - 1) < mp.mpf(10) ** -25
    print("1. zT = s^2/(g/B + L): identity confirmed")

    etas = [mp.mpf(-12) + mp.mpf(42) * k / 2100 for k in range(2101)]
    print("2. largest relative error over 2,101 points (S from 6 to 1,200 uV/K)")
    print("   B      closed form            Heo et al. 2026, Eq. 7      peak zT: exact / closed / Heo      S at the peak (uV/K)")
    worst_new = worst_old = mp.mpf(0)
    for B in ("0.05", "0.1", "0.2", "0.4", "0.7", "1", "2"):
        B = mp.mpf(B)
        pts = [exact(eta, B) for eta in etas]
        e_new = max((abs(closed(s, B) / z - 1), s * KE) for s, z in pts)
        e_old = max((abs(heo2026(s * KE, B) / z - 1), s * KE) for s, z in pts)
        worst_new, worst_old = max(worst_new, e_new[0]), max(worst_old, e_old[0])
        peak = max(pts, key=lambda p: p[1])
        pk_new = max(((closed(s, B), s) for s, _ in pts), key=lambda p: p[0])
        pk_old = max(((heo2026(s * KE, B), s) for s, _ in pts), key=lambda p: p[0])
        print(f"   {mp.nstr(B, 3):<5}  {mp.nstr(100 * e_new[0], 3):>7}% at {mp.nstr(e_new[1], 3):>4}      {mp.nstr(100 * e_old[0], 3):>6}% at {mp.nstr(e_old[1], 3):>4}"
              f"          {mp.nstr(peak[1], 5)} / {mp.nstr(pk_new[0], 5)} / {mp.nstr(pk_old[0], 5)}        "
              f"{mp.nstr(peak[0] * KE, 4)} / {mp.nstr(pk_new[1] * KE, 4)} / {mp.nstr(pk_old[1] * KE, 4)}")
        assert e_new[0] < mp.mpf("6e-4") and e_old[0] > mp.mpf("0.019")
        assert abs(pk_new[0] / peak[1] - 1) < mp.mpf("2e-4") and abs(pk_old[0] / peak[1] - 1) > mp.mpf("0.008")
    assert mp.mpf("5.4e-4") < worst_new < mp.mpf("5.6e-4") and mp.mpf("0.037") < worst_old < mp.mpf("0.039")
    print(f"3. over all B: closed form {mp.nstr(100 * worst_new, 3)}%, Heo et al. 2026 {mp.nstr(100 * worst_old, 3)}%")
    print("PASS")


if __name__ == "__main__":
    main()
