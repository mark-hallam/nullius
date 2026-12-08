"""Standalone check of the closed form for the BCS thermodynamic critical field, and of the gap corollaries.

    python scripts/verify_bcs_critical_field_law.py          (about a minute; needs mpmath, sympy, numpy, scipy; no other imports)

Units: k_B = T_c = N(0) = 1.  t = T/T_c, z = Delta(T)/T, d = Delta(T)/Delta(0), a = Delta(0)/T_c = pi exp(-gamma),
h = H_c(T)/H_c(0), so h^2 = 2 (F_n - F_s)/a^2.

Exact, both parametrised by z (no root finding, no spline):
  (M) Matsubara sums, x = z/pi, m = 2n+1, e = sqrt(m^2 + x^2):
        ln(1/t) = 2 sum_n (1/m - 1/e),        h^2 = (4 pi^2 t^2/a^2) sum_n (e - m)^2/e
  (K) quasiparticle sums:
        ln(1/d) = 2 sum_k (-1)^(k+1) K_0(k z),   t = a d/z,
        h^2 = d^2 [1 + 2 ln(1/d) + (8/z) sum_k (-1)^(k+1) K_1(k z)/k - 2 pi^2/(3 z^2)]
  (S) the entropy integral h^2 = (2/a^2) int_t^1 (S_n - S_s) dT, as a third, slower check.
"""
import time
from functools import lru_cache
from math import pi, exp, sqrt
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.special import k0, k1, zeta as fzeta

T0 = time.time()
mp.mp.dps = 50
A_MP = mp.pi * mp.exp(-mp.euler)


# ---------------------------------------------------------------- 1. exact reference
@lru_cache(maxsize=None)
def _tail(s, N, dps):
    """sum_{n>=N} (2n+1)^-s from the Riemann zeta function."""
    with mp.workdps(dps + int(s * mp.log10(2 * N + 1)) + 10):    # extra digits cover the cancellation exactly
        return (1 - mp.mpf(2) ** (-s)) * mp.zeta(s) - mp.fsum(mp.mpf(2 * n + 1) ** (-s) for n in range(N))


def matsubara(z, digits=40):
    """(t, d, h^2) at z = Delta/T from representation (M); the tail n >= N is summed term by term in x^2."""
    N = next(n for n in (12, 64, 256, 1024, 4096) if 2 * n + 1 > 3 * float(z) / 3.14159)
    with mp.workdps(digits + 10):
        z = mp.mpf(z); x2 = (z / mp.pi) ** 2
        s = g = mp.mpf(0)
        for n in range(N):
            m = mp.mpf(2 * n + 1); e = mp.sqrt(m * m + x2)
            s += x2 / (m * e * (e + m))                    # 1/m - 1/e without cancellation
            g += (x2 / (e + m)) ** 2 / e                   # (e - m)^2/e without cancellation
        tol = mp.mpf(10) ** (-digits - 8); k = 1; bm = bp = mp.mpf(1)
        while True:
            bm *= (mp.mpf(-1) / 2 - (k - 1)) / k           # binomial(-1/2, k)
            bp *= (mp.mpf(1) / 2 - (k - 1)) / k            # binomial(+1/2, k)
            ts = -bm * x2 ** k * _tail(2 * k + 1, N, mp.mp.dps); s += ts
            tg = (bp + bm) * x2 ** k * _tail(2 * k - 1, N, mp.mp.dps) if k >= 2 else mp.mpf(0); g += tg
            if k > 3 and abs(ts) < tol * abs(s) and abs(tg) < tol * abs(g):
                break
            k += 1
        t = mp.exp(-2 * s)
        return t, z * t / A_MP, 4 * mp.pi ** 2 * t ** 2 / A_MP ** 2 * g


def bessel(z, digits=40):
    """(t, d, h^2) from representation (K)."""
    with mp.workdps(digits + 10):
        z = mp.mpf(z); s0 = s1 = mp.mpf(0); k = 1; tol = mp.mpf(10) ** (-digits - 8)
        while True:
            a0 = mp.besselk(0, k * z); a1 = mp.besselk(1, k * z) / k
            s0 += a0 if k % 2 else -a0; s1 += a1 if k % 2 else -a1
            if a0 < tol and a1 < tol:
                break
            k += 1
        d = mp.exp(-2 * s0)
        return A_MP * d / z, d, d * d * (1 + 4 * s0 + 8 * s1 / z - 2 * mp.pi ** 2 / (3 * z * z))


def z_of_t(t, digits=40):
    with mp.workdps(digits + 10):
        t = mp.mpf(t)
        z0 = A_MP / t if t < 0.5 else mp.sqrt(8 * mp.pi ** 2 / (7 * mp.zeta(3)) * mp.log(1 / t)) * (1 + 0.34 * mp.log(1 / t))
        return mp.exp(mp.findroot(lambda lz: mp.log(matsubara(mp.exp(lz), digits)[0]) - mp.log(t), mp.log(z0), tol=mp.mpf(10) ** (-digits)))


def entropy_h2(t, digits=18):
    """Representation (S): no free-energy formula, only the gap and the quasiparticle entropy."""
    with mp.workdps(digits):
        def S_s(T):
            D = z_of_t(T, digits) * T
            f = lambda xi: (lambda E: mp.log1p(mp.exp(-E)) + E / (mp.exp(E) + 1))(mp.sqrt(xi * xi + D * D) / T)
            return 4 * mp.quad(f, [0, D, 4 * D + 10 * T, 40 * D + 100 * T])
        return 2 / A_MP ** 2 * mp.quad(lambda T: 2 * mp.pi ** 2 / 3 * T - S_s(T), mp.linspace(t, 1, 5), method='gauss-legendre')


print('1. exact reference')
worst = 0
for z in ('2', '3.5', '5', '8', '12', '20', '60'):
    M, K = matsubara(z), bessel(z)
    worst = max(worst, max(abs(x / y - 1) for x, y in zip(M, K)))
print(f'   Matsubara against Bessel representation, z = 2 ... 60 (t = {mp.nstr(bessel("2")[0], 4)} ... {mp.nstr(bessel("60")[0], 4)}): largest relative difference {mp.nstr(worst, 3)}')
assert worst < mp.mpf(10) ** -35
for tt in ('0.3', '0.7'):
    hs = entropy_h2(mp.mpf(tt)); hm = matsubara(z_of_t(tt))[2]
    print(f'   entropy integral at t = {tt}: h^2 = {mp.nstr(hs, 15)}, relative difference from Matsubara {mp.nstr(abs(hs / hm - 1), 3)}')
    assert abs(hs / hm - 1) < 1e-11
JOHNSTON = {'0.10': 0.98937, '0.20': 0.95680, '0.30': 0.90098, '0.50': 0.72306, '0.68': 0.50085, '0.70': 0.47317, '0.72': 0.44494,
            '0.96': 0.06870, '0.98': 0.03454}                                  # Johnston 2013, Table V, as quoted in the prior-art notes
jd = max(abs(float(mp.sqrt(matsubara(z_of_t(k))[2])) - v) for k, v in JOHNSTON.items())
print(f'   Johnston Table V (nine entries, five decimals): largest difference {jd:.2e}')
assert jd < 5.01e-6

# the grid: 2,400 points evenly spaced in log z from t = 0.00098 to 1 - t = 9.6e-9, plus t = 0.005 (0.005) 0.995
rows = []
for i in range(2400):
    z = mp.mpf(10) ** (mp.log10(mp.mpf('3e-4')) + (mp.log10(1800) - mp.log10(mp.mpf('3e-4'))) * i / 2399)
    t_, d_, h2_ = matsubara(z); rows.append((t_, 1 - t_, d_, mp.sqrt(h2_), z))
for i in range(1, 200):
    t0 = mp.mpf(i) / 200; z = z_of_t(t0); t_, d_, h2_ = matsubara(z)
    assert abs(t_ - t0) < mp.mpf(10) ** -35
    rows.append((t0, 1 - t0, d_, mp.sqrt(h2_), z))
rows.sort(key=lambda r: r[0])
t, tau, dex, h, zex = (np.array([float(r[i]) for r in rows]) for i in range(5))
print(f'   grid: {len(t)} points, t from {t[0]:.6f} to 1 - {tau[-1]:.3e}')
assert len(t) >= 2000 and t[0] <= 1e-3 and tau[-1] <= 1e-8

# ---------------------------------------------------------------- 2. exact expansion near T_c
print('2. expansion near T_c, by series reversion in exact arithmetic')
ORDER = 5
u, Ls, tu = sp.symbols('u L tau')
Zs = {s: sp.Symbol(f'z{s}') for s in range(3, 2 * ORDER + 8, 2)}
lam = lambda s: (1 - sp.Rational(1, 2 ** s)) * Zs[s]
lco = {k: -2 * sp.binomial(sp.Rational(-1, 2), k) * lam(2 * k + 1) for k in range(1, ORDER + 2)}           # L = sum l_k u^k
gco = {k: (sp.binomial(sp.Rational(1, 2), k) + sp.binomial(sp.Rational(-1, 2), k)) * lam(2 * k - 1) for k in range(2, ORDER + 3)}
rr = sp.symbols(f'r1:{ORDER + 2}')
useries = sum(rr[j - 1] * Ls ** j for j in range(1, ORDER + 2))
def trunc(e, var, n):
    e = sp.expand(e); return sum(e.coeff(var, i) * var ** i for i in range(n + 1))
pw = [sp.Integer(1)]
for k in range(1, ORDER + 3):
    pw.append(trunc(pw[-1] * useries, Ls, ORDER + 2))
eq = sp.expand(sum(lco[k] * pw[k] for k in lco) - Ls); sol = {}
for j in range(1, ORDER + 2):
    sol[rr[j - 1]] = sp.factor(sp.solve(eq.coeff(Ls, j).subs(sol), rr[j - 1])[0])
Gs = sp.expand(trunc(sum(gco[k] * pw[k] for k in gco), Ls, ORDER + 2).subs(sol))       # h^2 = 4 e^{2 gamma} t^2 G
lead = Gs.coeff(Ls, 2)
assert sp.simplify(lead - sp.Rational(2, 7) / Zs[3]) == 0                              # h^2 -> 8 e^{2 gamma}/(7 zeta3) L^2
Qs = [sp.factor(sp.simplify(Gs.coeff(Ls, 2 + i) / lead)) for i in range(ORDER)]         # h^2 = B t^2 L^2 (1 + q1 L + ...)
Pser = sp.expand(sp.series(sp.log(sum(Qs[i] * Ls ** i for i in range(ORDER))), Ls, 0, ORDER).removeO())
Ps = [sp.factor(Pser.coeff(Ls, i)) for i in range(1, ORDER)]                            # h^2 = B t^2 L^2 exp(p1 L + ...)
Ltau = sp.series(-sp.log(1 - tu), tu, 0, ORDER + 1).removeO()
h2tau = trunc((1 - tu) ** 2 * Ltau ** 2 * sum(Qs[i] * Ltau ** i for i in range(ORDER)), tu, ORDER + 1)
Ds = [sp.factor(h2tau.coeff(tu, 2 + i)) for i in range(ORDER)]                          # h^2 = B tau^2 (1 + D1 tau + ...)
hser = sp.expand(sp.series(sp.sqrt(sum(Ds[i] * tu ** i for i in range(ORDER))), tu, 0, ORDER).removeO())
Cs = [sp.factor(hser.coeff(tu, i)) for i in range(ORDER)]                               # h = sqrt(B) tau (1 + C1 tau + ...)
z3, z5, z7, z9, z11 = (Zs[s] for s in (3, 5, 7, 9, 11))
CLOSED = {   # the closed forms quoted in the report
    'p1': 31 * z5 / (49 * z3 ** 2),
    'p2': (961 * z5 ** 2 - 635 * z3 * z7) / (1372 * z3 ** 4),
    'p3': (525819 * z3 ** 2 * z9 - 2066925 * z3 * z5 * z7 + 1727878 * z5 ** 3) / (1411788 * z3 ** 6),
    'p4': (483001483 * z5 ** 4 - 828699130 * z3 * z5 ** 2 * z7 + 138306175 * z3 ** 2 * z7 ** 2 + 282540076 * z3 ** 2 * z5 * z9
           - 58978164 * z3 ** 3 * z11) / (184473632 * z3 ** 8),
    'C1': -(1 - 31 * z5 / (49 * z3 ** 2)) / 2,
    'C2': -(9604 * z3 ** 4 + 13335 * z3 * z7 - 23064 * z5 ** 2) / (57624 * z3 ** 4),
    'C3': -(470596 * z3 ** 6 + 148862 * z3 ** 4 * z5 + 653415 * z3 ** 3 * z7 - 1130136 * z3 ** 2 * z5 ** 2 - 1051638 * z3 ** 2 * z9
            + 4547235 * z3 * z5 * z7 - 4111158 * z5 ** 3) / (5647152 * z3 ** 6),
}
derived = {'p1': Ps[0], 'p2': Ps[1], 'p3': Ps[2], 'p4': Ps[3], 'C1': Cs[1], 'C2': Cs[2], 'C3': Cs[3]}
for k in CLOSED:
    assert sp.simplify(CLOSED[k] - derived[k]) == 0, k
num = lambda e: mp.mpf(sp.N(e.subs({Zs[s]: sp.Float(str(mp.zeta(s)), 45) for s in Zs}), 40))
P = [num(x) for x in Ps]; C = [num(x) for x in Cs]
print('   h^2 = B t^2 L^2 exp(p1 L + p2 L^2 + p3 L^3 + p4 L^4 + ...),  L = ln(1/t),  B = 8 e^{2 gamma}/(7 zeta(3))')
print('   p1..p4 =', ', '.join(mp.nstr(x, 12) for x in P))
print('   h = sqrt(B)(1-t)(1 + C1 (1-t) + C2 (1-t)^2 + ...):  C1..C4 =', ', '.join(mp.nstr(x, 12) for x in C[1:]))
B_MP = 8 * mp.exp(2 * mp.euler) / (7 * mp.zeta(3))
# numerical check of every coefficient against the exact curve: the residual divided by the next power must tend to the next coefficient
for zz in ('0.02', '0.01'):
    t_, d_, h2_ = matsubara(zz, 45); L_ = mp.log(1 / t_); ta_ = 1 - t_
    lnq = mp.log(h2_ / (B_MP * t_ ** 2 * L_ ** 2)); y = mp.sqrt(h2_ / B_MP) / ta_
    for n in range(1, 5):
        est = (lnq - sum(P[i] * L_ ** (i + 1) for i in range(n - 1))) / L_ ** n
        assert abs(est / P[n - 1] - 1) < 3 * L_, (n, est)
        if n < 4:
            est = (y - sum(C[i] * ta_ ** i for i in range(n))) / ta_ ** n
            assert abs(est / C[n] - 1) < 3 * ta_, (n, est)
t_, d_, h2_ = matsubara('0.05', 45); L_ = mp.log(1 / t_)
res5 = mp.log(h2_ / (B_MP * t_ ** 2 * L_ ** 2)) - sum(P[i] * L_ ** (i + 1) for i in range(4))
print(f'   numerical check at 1 - t = {mp.nstr(1 - t_, 3)}: exponent minus four terms = {mp.nstr(res5 / L_ ** 5, 6)} L^5 (next coefficient 0.000264)')
assert abs(res5 / L_ ** 5 - mp.mpf('0.000264219')) < 1e-6

# ---------------------------------------------------------------- 3. exact low-temperature form
print('3. low temperature: h^2 = 1 - (2 e^{2 gamma}/3) t^2 + 8 (t/a) K_1(a/t) + [8 K_0(a/t)^2 - 4 (t/a) K_1(2a/t)] + O(e^{-3a/t})')
for tt in ('0.08', '0.12', '0.2'):
    with mp.workdps(60):
        tq = mp.mpf(tt); zq = z_of_t(tq, 55); h2q = matsubara(zq, 55)[2]; z0 = A_MP / tq
        first = 1 - 2 * mp.exp(2 * mp.euler) / 3 * tq ** 2 + 8 / z0 * mp.besselk(1, z0)
        second = 8 * mp.besselk(0, z0) ** 2 - 4 / z0 * mp.besselk(1, 2 * z0)
        r1 = (h2q - (1 - 2 * mp.exp(2 * mp.euler) / 3 * tq ** 2)) / (8 / z0 * mp.besselk(1, z0)); r2 = (h2q - first) / second
        print(f'   t = {tt}: (h^2 - 1 + A t^2)/[8 (t/a) K_1] = 1 + {mp.nstr(r1 - 1, 3)};  (h^2 - first order)/[second-order term] = 1 + {mp.nstr(r2 - 1, 3)}')
        assert abs(r1 - 1) < 10 * mp.sqrt(z0) * mp.exp(-z0) and abs(r2 - 1) < 30 * mp.sqrt(z0) * mp.exp(-z0)

# ---------------------------------------------------------------- 4. the closed form and the competitors
print('4. closed forms on the grid (double precision, as a user would type them)')
G = 0.5772156649015329; a = pi * exp(-G); Z3, Z5, Z7, Z9, Z11 = (float(fzeta(s)) for s in (3, 5, 7, 9, 11))
B = 8 * exp(2 * G) / (7 * Z3); A2 = 2 * exp(2 * G) / 3
p1, p2, p3, p4 = (float(x) for x in P)
C1, C2, C3 = (float(C[i]) for i in (1, 2, 3))


def branches(t, tau=None):
    t = np.asarray(t, float); L = -np.log(t) if tau is None else -np.log1p(-np.asarray(tau, float))
    hi = B * t * t * L * L * np.exp(p1 * L + p2 * L ** 2 + p3 * L ** 3 + p4 * L ** 4)
    z = a / t
    lo1 = 1 - A2 * t * t + 8 * (t / a) * k1(z)
    lo2 = lo1 + 8 * k0(z) ** 2 - 4 * (t / a) * k1(2 * z)
    return hi, lo1, lo2


def h_best(t, tau=None, c=0.705, m=10.2):
    hi, lo1, lo2 = branches(t, tau); w = np.exp(-(c * (1 / np.asarray(t, float) - 1)) ** m)
    return np.sqrt(w * hi + (1 - w) * lo2)


def h_short(t, tau=None, c=0.56, m=8.7):
    hi, lo1, lo2 = branches(t, tau); w = np.exp(-(c * (1 / np.asarray(t, float) - 1)) ** m)
    return np.sqrt(w * hi + (1 - w) * lo1)


def h_other_agent(t, tau):
    w = 1 / (1 + (t / 0.492) ** 15.7); Lw = 1 - A2 * t * t + 8 * (t / a) * k1(a / t)
    H = sqrt(B) * tau * (1 - 0.27300 * tau - 0.094889 * tau ** 2 - 0.043359 * tau ** 3)
    return np.sqrt(w * np.maximum(Lw, 0) + (1 - w) * H * H)


D0 = float(np.max((1 - t * t) - h))
sheahen = np.array([brentq(lambda x: x + D0 * np.sin(pi * x) - (1 - ti) * (1 + ti), 0, 1, xtol=1e-15) for ti in t])
with np.errstate(all='ignore'):
    preds = {
        'this work, best': h_best(t, tau), 'this work, short': h_short(t, tau),
        'this work, best, typed with t only': h_best(t), 'best with switch rounded to 0.7 and 10': h_best(t, tau, 0.7, 10),
        'parabola 1 - t^2': tau * (1 + t), 'Sheahen 1966': sheahen, 'Vagov et al. two-term series': sqrt(B) * tau * (1 + C1 * tau),
        'first candidate, as printed': h_other_agent(t, tau),
    }
res = {}
for k, v in preds.items():
    e = np.abs(v / h - 1); i = int(np.argmax(e)); res[k] = (e[i], t[i]); lim = abs(v[-1] / h[-1] - 1)
    inner = e[(t > 0.05) & (t < 0.99)].max()
    print(f'   {k:42s} largest {100 * e[i]:10.5f}% at t = {t[i]:.4f};  on (0.05, 0.99) {100 * inner:9.5f}%;  at 1 - t = 1e-8: {100 * lim:.2e}%')
print(f'   Sheahen amplitude D0 = {D0:.6f} (largest deviation of the exact curve from the parabola)')
assert res['this work, best'][0] < 5.0e-6 and res['this work, short'][0] < 1.7e-5
assert res['this work, best, typed with t only'][0] < 5.0e-6 and res['best with switch rounded to 0.7 and 10'][0] < 6.5e-6
assert 0.151 < res['parabola 1 - t^2'][0] < 0.152 and 0.031 < res['Sheahen 1966'][0] < 0.033
assert 0.26 < res['Vagov et al. two-term series'][0] < 0.265 and 1.2e-4 < res['first candidate, as printed'][0] < 1.4e-4
e = np.abs(h_best(t, tau) / h - 1)
assert e[t < 0.2].max() < 1e-9 and e[tau < 1e-3].max() < 1e-12            # exact approach at both ends
hi, lo1, lo2 = branches(t, tau)
for nm, br, side in (('near-T_c branch', np.sqrt(hi), 'hi'), ('low-T branch, first order', np.sqrt(np.maximum(lo1, 0)), 'lo'), ('low-T branch, second order', np.sqrt(np.maximum(lo2, 0)), 'lo')):
    eb = np.abs(br / h - 1); out = []
    for tol in (1e-3, 1e-4, 1e-5):
        bad = np.where(eb >= tol)[0]
        out.append(t[bad[-1] + 1] if side == 'hi' else t[bad[0] - 1])
    print(f'   {nm}: within 0.1% / 0.01% / 0.001% for t {">" if side == "hi" else "<"} {out[0]:.3f} / {out[1]:.3f} / {out[2]:.3f}')
for nm, br in (('four-term power series in (1-t) [C1..C3 exact]', sqrt(B) * tau * (1 + C1 * tau + C2 * tau ** 2 + C3 * tau ** 3)),):
    eb = np.abs(br / h - 1); bad = np.where(eb >= 1e-4)[0]; print(f'   {nm}: within 0.01% only for t > {t[bad[-1] + 1]:.3f}')

# ---------------------------------------------------------------- 5. Target B: exact elementary functions of the gap
print('5. corollaries of the published gap closed form')
k1g = 93 * Z5 / (98 * Z3 ** 2); k2g = (25947 * Z5 ** 2 - 17780 * Z3 * Z7) / (19208 * Z3 ** 4)
k3g = 5 * (175273 * Z3 ** 2 * Z9 - 661416 * Z3 * Z5 * Z7 + 536238 * Z5 ** 3) / (941192 * Z3 ** 6)


def gap_closed(t, tau):
    L = -np.log1p(-tau); w = np.exp(-(0.6 * (1 / t - 1)) ** 5)
    H = t * np.sqrt(B * L * np.exp(k1g * L + k2g * L ** 2 + k3g * L ** 3))
    Lo = 1 - np.sqrt(2 * exp(G) * t) * np.exp(-a / t) * (1 - t / (8 * a))
    return w * H + (1 - w) * Lo


with np.errstate(all='ignore'):
    dcf = gap_closed(t, tau); dtanh = np.tanh(1.74 * np.sqrt(tau / t))
ge = np.abs(dcf / dex - 1); print(f'   gap closed form itself: largest error {100 * ge.max():.4f}% at t = {t[ge.argmax()]:.4f}; tanh(1.74 sqrt(1/t - 1)): {100 * np.abs(dtanh / dex - 1).max():.3f}%')
assert ge.max() < 1.01e-4
rho = lambda d: d * np.tanh(a * d / (2 * t))                       # dirty-limit superfluid density = Ambegaokar-Baratoff I_c(T)/I_c(0)
lnatt = lambda d: np.log(2) - np.logaddexp(0, a * d / t)           # ln of the ultrasonic attenuation ratio 2/(exp(Delta/T) + 1)
out = {}
for nm, f, logf in (('dirty-limit superfluid density / Ambegaokar-Baratoff I_c R_n', rho, False), ('kinetic inductance (inverse of the above)', lambda d: 1 / rho(d), False),
                    ('dirty-limit penetration depth (inverse square root)', lambda d: rho(d) ** -0.5, False), ('ultrasonic attenuation 2/(exp(Delta/kT)+1)', lnatt, True)):
    ex = f(dex)
    for lab, dd in (('gap closed form', dcf), ('tanh gap', dtanh)):
        er = np.abs(np.expm1(f(dd) - ex)) if logf else np.abs(f(dd) / ex - 1)
        out[nm, lab] = er.max()
        print(f'   {nm:62s} with {lab:15s}: largest {100 * er.max():8.4f}% at t = {t[er.argmax()]:.4f}; at 1 - t = 1e-8: {100 * er[-1]:.1e}%')
er = np.abs((1 - t ** 4) / rho(dex) - 1); print(f'   two-fluid 1 - t^4 against the dirty-limit curve: largest {100 * er.max():.1f}% (at t -> 1)')
er = np.abs((1 - t ** 2) / rho(dex) - 1); print(f'   1 - t^2 against the dirty-limit curve: largest {100 * er.max():.1f}%')
assert out['dirty-limit superfluid density / Ambegaokar-Baratoff I_c R_n', 'gap closed form'] < 1.5e-4
assert out['kinetic inductance (inverse of the above)', 'gap closed form'] < 1.5e-4
assert out['ultrasonic attenuation 2/(exp(Delta/kT)+1)', 'gap closed form'] < 4.1e-4
assert out['dirty-limit superfluid density / Ambegaokar-Baratoff I_c R_n', 'tanh gap'] > 0.02
print(f'all assertions passed in {time.time() - T0:.0f} s')
