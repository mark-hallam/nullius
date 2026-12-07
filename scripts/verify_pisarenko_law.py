"""Independent check of the closed forms of docs/findings/pisarenko.md: the Pisarenko relation (carrier density <-> Seebeck coefficient).

Single parabolic band, acoustic-phonon scattering.  s = |S| e/k_B,  u = exp(2 - s).
  n = 4 pi (2 m* k_B T/h^2)^(3/2) * P(s),    P(s) = F_{1/2}(eta(s)),   s = 2 F_1(eta)/F_0(eta) - eta
  N_c = 2 (2 pi m* k_B T/h^2)^(3/2),         p = n/N_c = 2 P/sqrt(pi)
Everything is recomputed here from scratch (mpmath, 40 digits); nothing is imported from the nullius repo.
Run:  python scripts/verify_pisarenko_law.py      (about one minute)
"""
import csv, os
import mpmath as mp
import numpy as np

mp.mp.dps = 40
KE = 86.17333262          # k_B/e in uV/K
PI = np.pi
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- exact relation
def sommerfeld_half(eta, terms=12):
    j, tot = mp.mpf(1) / 2, mp.mpf(1)
    for n in range(1, terms):
        f = mp.mpf(1)
        for i in range(2 * n):
            f *= (j + 1 - i)
        tot += 2 * (1 - mp.mpf(2) ** (1 - 2 * n)) * mp.zeta(2 * n) * f / eta ** (2 * n)
    return eta ** (j + 1) / (j + 1) * tot

def F(j, eta):
    """Fermi-Dirac integral, int_0^inf x^j/(1+exp(x-eta)) dx (not normalised)."""
    j = mp.mpf(j)
    return mp.re(-mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(eta)))

def exact(eta):
    """(s, P) at reduced chemical potential eta."""
    eta = mp.mpf(eta)
    if eta > 80:      # exp(-80) ~ 1e-35: integer orders are polynomials, half order is Sommerfeld
        F0, F1, Fh = eta, eta ** 2 / 2 + mp.pi ** 2 / 6, sommerfeld_half(eta)
    else:
        F0, F1, Fh = mp.log1p(mp.exp(eta)), F(1, eta), F(mp.mpf(1) / 2, eta)
    return 2 * F1 / F0 - eta, Fh

# cross-check the polylog route against direct quadrature, and the Sommerfeld route against polylog
for e in (-3, 0.5, 6):
    q = mp.quad(lambda x: mp.sqrt(x) / (1 + mp.exp(x - e)), [0, max(e, 1), max(e, 1) + 40, max(e, 1) + 200])
    assert abs(q / F(mp.mpf(1) / 2, e) - 1) < mp.mpf(10) ** -20
assert abs(sommerfeld_half(mp.mpf(80)) / F(mp.mpf(1) / 2, 80) - 1) < mp.mpf(10) ** -20

etas = np.concatenate([np.linspace(-30, 12, 2600), np.geomspace(12, 30000, 900)[1:]])
pts = [exact(float(e)) for e in etas]
s = np.array([float(a) for a, _ in pts]); P = np.array([float(b) for _, b in pts])
p = 2 * P / np.sqrt(PI)
print(f"exact grid: {len(s)} points, eta {etas[0]:.0f} .. {etas[-1]:.0f}, "
      f"S {s.min()*KE:.4f} .. {s.max()*KE:.0f} uV/K, n/N_c {p.min():.2e} .. {p.max():.2e}")

# ---------------------------------------------------------------- truncated power series (mpmath)
def mul(a, b, N):
    r = [mp.mpf(0)] * (N + 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            if i + j > N: break
            r[i + j] += ai * bj
    return r
def inv(a, N):
    r = [1 / a[0]] + [mp.mpf(0)] * N
    for n in range(1, N + 1):
        r[n] = -sum(a[k] * r[n - k] for k in range(1, min(n, len(a) - 1) + 1)) / a[0]
    return r
def compose(f, g, N):
    r = [mp.mpf(0)] * (N + 1); pw = [mp.mpf(1)] + [mp.mpf(0)] * N
    for k, fk in enumerate(f[:N + 1]):
        r = [x + fk * y for x, y in zip(r, pw)]; pw = mul(pw, g, N)
    return r
def revert(f, N):
    g = [mp.mpf(0), 1 / f[1]] + [mp.mpf(0)] * (N - 1)
    for _ in range(N):
        c = compose(f, g, N); c[1] -= 1
        g = [x - y / f[1] for x, y in zip(g, c)]
    return g
def log1(a, N):
    b = ([mp.mpf(0)] + a[1:] + [mp.mpf(0)] * N)[:N + 1]
    return compose([mp.mpf(0)] + [(-1) ** (k + 1) / mp.mpf(k) for k in range(1, N + 1)], b, N)
def exp0(a, N):
    return compose([1 / mp.factorial(k) for k in range(N + 1)], a, N)

# classical limit: x = exp(eta) -> 0.  F_j/Gamma(j+1) = sum (-1)^(k+1) x^k / k^(j+1)
N = 9
Fx = lambda j: [mp.mpf(0)] + [(-1) ** (k + 1) / mp.mpf(k) ** (j + 1) for k in range(1, N + 1)]
F0x, F1x, Fhx = Fx(0), Fx(1), Fx(mp.mpf(1) / 2)
R = mul(F1x[1:], inv(F0x[1:], N), N)                                   # F_1/F_0
u_of_x = [mp.mpf(0)] + exp0([mp.mpf(0)] + [-2 * r for r in R[1:]], N)[:N]   # u = x exp(2 - 2 F_1/F_0)
x_of_u = revert(u_of_x, N)
c = compose(Fhx, x_of_u, N)                 # P/(sqrt(pi)/2) = sum c_k u^k
x_of_p = revert(Fhx, N)
d = [a - b for a, b in zip(compose([2 * r for r in R], x_of_p, N), log1(x_of_p[1:], N))]   # s + ln p = sum d_k p^k
r2, r3, r5, r6 = mp.sqrt(2), mp.sqrt(3), mp.sqrt(5), mp.sqrt(6)
exact_forms = {
    "x2": (x_of_u[2], mp.mpf(1) / 2), "x3": (x_of_u[3], mp.mpf(13) / 72),
    "c2": (c[2], (2 - r2) / 4), "c3": (c[3], (13 - 18 * r2 + 8 * r3) / 72), "c4": (c[4], (-5 - 11 * r2 + 12 * r3) / 72),
    "c5": (c[5], (-60769 - 18900 * r2 + 37200 * r3 + 10368 * r5) / 259200),
    "d1": (d[1], (2 - r2) / 4), "d2": (d[2], (-55 + 18 * r2 + 16 * r3) / 144), "d3": (d[3], (16 - 29 * r2 - 8 * r3 + 16 * r6) / 144),
}
for k, (num, form) in exact_forms.items():
    assert abs(num - form) < mp.mpf(10) ** -30, k
print("classical series, P = (sqrt(pi)/2) u (1 + c2 u + c3 u^2 + ...):", [mp.nstr(v, 10) for v in c[2:8]])
print("classical series, s = 2 - ln p + d1 p + d2 p^2 + ...          :", [mp.nstr(v, 10) for v in d[1:5]])
C_ = [float(v) for v in c]; D_ = [float(v) for v in d]

# metallic limit: eta = pi^2/(3 s) + O(exp(-eta));  F_1/2 = (2/3) eta^1.5 (1 + pi^2/(8 eta^2) + 7 pi^4/(640 eta^4) + ...)
A1, A2 = 9 / (8 * PI ** 2), 567 / (640 * PI ** 4)      # coefficients of s^2 and s^4
H1, H2 = PI ** 2 / 12, 7 * PI ** 4 / 360               # s = pi^2/(3t) (1 + H1/t^2 + H2/t^4), t = (3P/2)^(2/3)
for e in (200, 400):
    sv, Pv = exact(e); Pm = mp.mpf(2) / 3 * (mp.pi ** 2 / (3 * sv)) ** mp.mpf(1.5)
    assert abs(sv * e * 3 / mp.pi ** 2 - 1) < mp.mpf(10) ** -30                      # eta = pi^2/(3s)
    assert abs((Pv / Pm - 1) / sv ** 2 / A1 - 1) < 1e-4                              # 9/(8 pi^2)
    assert abs(((Pv / Pm - 1) / sv ** 2 - A1) / sv ** 2 / A2 - 1) < 2e-3             # 567/(640 pi^4)
    t = (mp.mpf(3) / 2 * Pv) ** (mp.mpf(2) / 3); rr = sv * 3 * t / mp.pi ** 2
    assert abs((rr - 1) * t ** 2 / H1 - 1) < 1e-4
    assert abs(((rr - 1) * t ** 2 - H1) * t ** 2 / H2 - 1) < 2e-3
# first exponentially small term of the metal:  s = pi^2/(3 eta) - exp(-eta) (1 + 2/eta + pi^2/(3 eta^2)) + ...
for e in (12, 20):
    e = mp.mpf(e); F0 = mp.log1p(mp.exp(e)); sv = 2 * F(1, e) / F0 - e
    assert abs((sv - mp.pi ** 2 / (3 * e)) / (-mp.exp(-e) * (1 + 2 / e + mp.pi ** 2 / (3 * e ** 2))) - 1) < 1e-4
print("metallic coefficients checked: 9/(8 pi^2), 567/(640 pi^4), pi^2/12, 7 pi^4/360, and the exp(-eta) term of s(eta)")

# ---------------------------------------------------------------- the two textbook formulas
def segments(ok, xs):
    idx = np.where(ok)[0]
    if len(idx) == 0: return "nowhere"
    cuts = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[idx[0]], idx[cuts + 1]]); ends = np.concatenate([idx[cuts], [idx[-1]]])
    return "; ".join(f"{min(xs[a], xs[b]):.4g} .. {max(xs[a], xs[b]):.4g}" for a, b in zip(starts, ends))

u = np.exp(2 - s); t = (1.5 * P) ** (2 / 3)
P_pis, P_mott = np.sqrt(PI) / 2 * u, 2 / 3 * (PI ** 2 / (3 * s)) ** 1.5          # n from S
s_pis, s_mott = 2 - np.log(p), PI ** 2 / (3 * t)                                 # S from n
print("\nTextbook formulas (both have unbounded error outside their own limit):")
for name, Pa, sa in (("Pisarenko S=(k/e)(2+ln(N_c/n))", P_pis, s_pis), ("Mott/degenerate", P_mott, s_mott)):
    en, es = Pa / P - 1, sa / s - 1
    print(f"  {name}")
    print(f"    n from S within 1% for S (uV/K) in: {segments(np.abs(en) < 0.01, s * KE)};  largest |error| on grid {100*np.abs(en).max():.3g}%")
    print(f"    S from n within 1% for S (uV/K) in: {segments(np.abs(es) < 0.01, s * KE)};  largest |error| on grid {100*np.abs(es).max():.3g}%")
    for sv in (0.5, 1, 2, 3, 4):
        i = np.argmin(np.abs(s - sv)); print(f"      S = {s[i]*KE:5.0f} uV/K: n error {100*en[i]:+8.2f}%, S error {100*es[i]:+8.2f}%")
bn = np.minimum(np.abs(P_pis / P - 1), np.abs(P_mott / P - 1)); i = int(np.argmax(bn))
bs = np.minimum(np.abs(s_pis / s - 1), np.abs(s_mott / s - 1)); k = int(np.argmax(bs))
print(f"  better of the two at every point: worst n error {100*bn[i]:.2f}% at S = {s[i]*KE:.0f} uV/K (eta = {etas[i]:.2f}); "
      f"worst S error {100*bs[k]:.2f}% at S = {s[k]*KE:.0f} uV/K")
assert 0.19 < bn[i] < 0.21 and 0.125 < bs[k] < 0.135
pis_n_lo = (s[np.abs(P_pis / P - 1) < 0.01] * KE).min(); pis_s_lo = (s[np.abs(s_pis / s - 1) < 0.01] * KE).min()
assert 400 < pis_n_lo < 410 and 295 < pis_s_lo < 302

# ---------------------------------------------------------------- the closed forms
def P_closed(s, a=0.84, m=7.0, nc=4, a2=0.0):
    """P(s) = C + (M - C)/(1 + (2 sinh(s/2)/a)^m)."""
    s = np.asarray(s, float); u = np.exp(2 - s)
    M = 2 / 3 * (PI ** 2 / (3 * s)) ** 1.5 * (1 + A1 * s ** 2 + a2 * s ** 4)
    C = np.sqrt(PI) / 2 * u * sum(C_[k] * u ** (k - 1) for k in range(1, nc + 1))
    return C + (M - C) / (1 + (2 * np.sinh(s / 2) / a) ** m)

def s_closed(p, a=9.04, m=7.0):
    """s(p) = C + (M - C)/(1 + (a/p)^m),  p = n/N_c."""
    p = np.asarray(p, float); t = (3 * np.sqrt(PI) * p / 4) ** (2 / 3)
    M = PI ** 2 / (3 * t) * (1 + H1 / t ** 2)
    C = 2 - np.log(p) + p * (PD[0] + PD[1] * p) / (1 + PD[2] * p + PD[3] * p ** 2)
    return C + (M - C) / (1 + (a / p) ** m)

# Pade [1/2] of d1 + d2 p + d3 p^2 + d4 p^3 (derived, not fitted)
q2 = (D_[3] ** 2 - D_[2] * D_[4]) / (D_[2] ** 2 - D_[1] * D_[3]); q1 = -(D_[3] + q2 * D_[1]) / D_[2]
PD = (D_[1], D_[2] + q1 * D_[1], q1, q2)
print(f"\nPade numbers of the inverse classical branch: {PD[0]:.6f} {PD[1]:.6f} {PD[2]:.6f} {PD[3]:.6f}")
assert q1 > 0 and q2 > 0          # no pole for p > 0

def worst(approx, ref, x):
    e = np.abs(approx / ref - 1); i = int(np.argmax(e)); return e[i], x[i]

e1, at1 = worst(P_closed(s), P, s)
print(f"\nFORWARD  P(s), a = 0.84, m = 7, classical branch to u^4, metal to s^2:")
print(f"   largest relative error {100*e1:.4f}% at S = {at1*KE:.1f} uV/K  ({len(s)} points)")
assert e1 < 1e-3 and e1 < 7.5e-4
e2, at2 = worst(P_closed(s, a=0.656, m=9.0, nc=7, a2=A2), P, s)
print(f"FORWARD (longer) a = 0.656, m = 9, classical branch to u^7, metal to s^4: {100*e2:.4f}% at S = {at2*KE:.1f} uV/K")
assert e2 < 3e-4
e3, at3 = worst(s_closed(p), s, s)
print(f"INVERSE  s(p), a = 9.04, m = 7: largest relative error in S {100*e3:.4f}% at S = {at3*KE:.1f} uV/K")
assert e3 < 5e-4
# implied error in n when the inverse form is used: d ln n = d ln s / (d ln s/d ln p)
print("   sensitivity to the tuned numbers (largest error after +-1% in a, +-5% in m):")
print("     forward : %.3f%%" % (100 * max(worst(P_closed(s, a=0.84 * f, m=7 * g), P, s)[0] for f, g in ((1.01, 1), (0.99, 1), (1, 1.05), (1, 0.95)))))
print("     inverse : %.3f%%" % (100 * max(worst(s_closed(p, a=9.04 * f, m=7 * g), s, s)[0] for f, g in ((1.01, 1), (0.99, 1), (1, 1.05), (1, 0.95)))))

# branches alone
Mb = 2 / 3 * (PI ** 2 / (3 * s)) ** 1.5 * (1 + A1 * s ** 2); Cb = np.sqrt(PI) / 2 * u * sum(C_[k] * u ** (k - 1) for k in range(1, 5))
print(f"   metallic branch alone within 0.1% for S < {(s[np.abs(Mb/P-1) < 1e-3]*KE).max():.1f} uV/K; "
      f"classical branch alone within 0.1% for S > {(s[np.abs(Cb/P-1) < 1e-3]*KE).min():.1f} uV/K")

# approach to the limits (the closed form against the derived coefficients)
for sv in (9.0, 12.0):
    uu = np.exp(2 - sv); r = float(P_closed(sv)) / (np.sqrt(PI) / 2 * uu)
    assert abs((r - 1) / uu / C_[2] - 1) < 1e-2 and abs(((r - 1) / uu - C_[2]) / uu / C_[3] - 1) < 2e-2
    pv = uu; r = float(s_closed(pv)) - (2 - np.log(pv))
    assert abs(r / pv / D_[1] - 1) < 1e-2 and abs((r / pv - D_[1]) / pv / D_[2] - 1) < 2e-2
for sv in (0.02, 0.05):
    r = float(P_closed(sv)) / (2 / 3 * (PI ** 2 / (3 * sv)) ** 1.5)
    assert abs((r - 1) / sv ** 2 / A1 - 1) < 1e-4
    tv = PI ** 2 / (3 * sv); pv = 4 * tv ** 1.5 / (3 * np.sqrt(PI)); r = float(s_closed(pv)) * 3 * tv / PI ** 2
    assert abs((r - 1) * tv ** 2 / H1 - 1) < 1e-4
print("   approach to both limits matches the derived coefficients (c2, c3, d1, d2; 9/(8 pi^2), pi^2/12)")

# off-grid test at random points
rng = np.random.default_rng(1); et = np.concatenate([rng.uniform(-25, 12, 300), np.exp(rng.uniform(np.log(12), np.log(20000), 100))])
pt = [exact(float(e)) for e in et]; st = np.array([float(a) for a, _ in pt]); Pt = np.array([float(b) for _, b in pt])
eo = max(np.abs(P_closed(st) / Pt - 1).max(), 0); eo2 = np.abs(s_closed(2 * Pt / np.sqrt(PI)) / st - 1).max()
print(f"   400 random off-grid points: forward {100*eo:.6f}% (grid {100*e1:.6f}%), inverse {100*eo2:.6f}% (grid {100*e3:.6f}%)")
assert eo < 7.5e-4 and eo2 < 5e-4

# ---------------------------------------------------------------- composition route, for comparison
# eta from the weighted-mobility closed form g(s) (0.06%), then the EXACT F_1/2 at that eta: the best this route can do
g = lambda s: (np.exp(s - 2) - np.exp(2 - s) / 72) + (3 * s / PI ** 2 - (np.exp(s - 2) - np.exp(2 - s) / 72)) / (1 + (2 * np.sinh(s / 2) / 0.72) ** 7.5)
sub = np.arange(0, len(s), 8); sub = sub[etas[sub] < 80]
eta_c = np.log(np.expm1(1 / g(s[sub])))
ec = np.array([float(F(mp.mpf(1) / 2, float(e))) for e in eta_c]) / P[sub] - 1; i = int(np.argmax(np.abs(ec)))
print(f"\ncomposition eta(s) [weighted-mobility closed form] -> exact F_1/2: largest error {100*abs(ec[i]):.3f}% at S = {s[sub][i]*KE:.0f} uV/K")
print("\nall assertions passed")
