"""Lorenz number vs Seebeck coefficient for tau ~ E^(lam-1/2), lam = 1 (polar-optical-like) and lam = 2
(ionised impurity). Recomputes everything from scratch (mpmath, numpy only) and asserts the headline numbers.
Independent check of docs/findings/lorenz-other-scattering.md. Run: python scripts/verify_lorenz_scattering_laws.py     (about 2 minutes)
s = |S| e/k_B, ell = L (e/k_B)^2, u = exp(lam + 2 - s)."""
from fractions import Fraction as Fr
import mpmath as mp, numpy as np
mp.mp.dps = 30
pi = np.pi
K_E = 1.380649e-23 / 1.602176634e-19 * 1e6        # k_B/e in uV/K = 86.1733

# ---------- exact relation
def fermi(j, eta): return -mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(eta))
def exact(eta, lam):
    eta, lam = mp.mpf(eta), mp.mpf(lam)
    f0, f1, f2 = fermi(lam, eta), fermi(lam + 1, eta), fermi(lam + 2, eta)
    s = (lam + 2) * f1 / ((lam + 1) * f0) - eta
    ell = ((lam + 1) * (lam + 3) * f0 * f2 - (lam + 2) ** 2 * f1 ** 2) / ((lam + 1) ** 2 * f0 ** 2)
    return float(mp.re(s)), float(mp.re(ell))
def curve(lam, etas):
    p = np.array([exact(e, lam) for e in etas]); return p[:, 0], p[:, 1]
ETAS = np.concatenate([np.linspace(-28, 14, 5000), np.geomspace(14, 3000, 1001)[1:]])   # 6000 points

# ---------- the laws
def switch(s, a, m):
    with np.errstate(all="ignore"): w = 1 / (1 + (np.sinh(s) / a) ** m)
    return np.where(np.isfinite(w), w, 0.0)
def law0(s):                                   # acoustic, the known result
    C = 2 + np.exp(2 - s) / 4; M = pi ** 2 / 3 - s * s
    return C + (M - C) * switch(s, 0.635, 7)
def law1(s, a=0.864, m=5.88):                    # lam = 1
    u = np.exp(3 - s)
    C = 3 + (13 / 1728) * u * u / (1 + (11 / 52) * u)
    M = pi ** 2 / 3 - s * s / 5
    return C + (M - C) * switch(s, a, m)
def law1b(s, a=1.12, m=6.5):                   # lam = 1, metallic branch resummed
    u = np.exp(3 - s)
    C = 3 + (13 / 1728) * u * u / (1 + (11 / 52) * u)
    M = pi ** 2 / 3 - (s * s / 5) / (1 + 3 * s * s / pi ** 2)
    return C + (M - C) * switch(s, a, m)
def law2(s, a=3.16, m=4.6):                    # lam = 2
    u = np.exp(4 - s)
    C = 4 - u / 8 + (347 / 15552) * u * u / (1 + (701 / 2776) * u)
    M = pi ** 2 / 3 + s * s / 15 + 16 * s ** 4 / (225 * pi ** 2)
    return C + (M - C) * switch(s, a, m)
def kim(s):                                    # Kim et al. 2015, returned as ell
    return (1.5 + np.exp(-s * K_E / 116)) / (K_E ** 2 * 1e-12 * 1e8)
def law_lam(s, lam):                           # general lam in [0,2]: Lagrange in lam at fixed s/(lam+2)
    f = [law0, law1, law2]
    w = [(lam - 1) * (lam - 2) / 2, -lam * (lam - 2), lam * (lam - 1) / 2]
    return sum(w[k] * f[k](s * (k + 2) / (lam + 2)) for k in range(3))

# ---------- 1. classical series in exact rationals
def mul(a, b, N):
    c = [Fr(0)] * (N + 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            if i + j > N: break
            c[i + j] += ai * bj
    return c
def inv(a, N):
    b = [Fr(0)] * (N + 1); b[0] = 1 / a[0]
    for n in range(1, N + 1): b[n] = -sum(a[k] * b[n - k] for k in range(1, n + 1)) / a[0]
    return b
def expo(a, N):
    e = [Fr(1)] + [Fr(0)] * N
    for n in range(1, N + 1): e[n] = sum(k * a[k] * e[n - k] for k in range(1, n + 1)) / n
    return e
def compose(a, b, N):
    out = [Fr(0)] * (N + 1); p = [Fr(1)] + [Fr(0)] * N
    for k in range(N + 1):
        out = [o + a[k] * q for o, q in zip(out, p)]; p = mul(p, b, N)
    return out
def revert(a, N):
    b = [Fr(0), 1 / a[1]] + [Fr(0)] * (N - 1)
    for n in range(2, N + 1): b[n] = -compose(a, b[:n] + [Fr(0)] * (N + 1 - n), N)[n] / a[1]
    return b
def classical(lam, N):
    f = lambda j: [Fr((-1) ** k, (k + 1) ** (j + 1)) for k in range(N + 1)]      # F_j = Gamma(j+1) x f_j(x), x = exp(eta)
    f0, f1, f2 = f(lam), f(lam + 1), f(lam + 2)
    i0 = inv(f0, N); r = mul(f1, i0, N)
    sm = [(lam + 2) * c for c in r]; sm[0] -= lam + 2                              # s - (lam+2) + eta
    uu = [Fr(0)] + expo([-c for c in sm], N)[:N]                                   # u = x exp(-sm)
    ellx = [(lam + 3) * (lam + 2) * a - (lam + 2) ** 2 * b for a, b in zip(mul(mul(f0, f2, N), mul(i0, i0, N), N), mul(r, r, N))]
    return compose(ellx, revert(uu, N), N)
c0 = classical(0, 4); c1 = classical(1, 4); c2 = classical(2, 4)
assert c0 == [2, Fr(1, 4), 0, 0, Fr(-7, 81000)]
assert c1 == [3, 0, Fr(13, 1728), Fr(-11, 6912), Fr(28577, 77760000)]
assert c2 == [4, Fr(-1, 8), Fr(347, 15552), Fr(-701, 124416), Fr(92212051, 50388480000)]
assert -c1[3] / c1[2] == Fr(11, 52) and -c2[3] / c2[2] == Fr(701, 2776)           # the [2/1] resummations
print("classical series, lam=1:", [str(c) for c in c1]); print("classical series, lam=2:", [str(c) for c in c2])

# ---------- 2. metallic branches: exact up to exp(-eta)
for eta in (15, 25, 40):
    s, ell = exact(eta, 1)
    e = mp.mpf(eta); sM = 2 * mp.pi ** 2 * e / (3 * e ** 2 + mp.pi ** 2)
    lM = mp.pi ** 2 * (15 * e ** 4 + 6 * mp.pi ** 2 * e ** 2 + 7 * mp.pi ** 4) / (5 * (3 * e ** 2 + mp.pi ** 2) ** 2)
    assert abs(s - sM) < 50 * eta * np.exp(-eta) and abs(ell - lM) < 50 * eta ** 2 * np.exp(-eta)
    s, ell = exact(eta, 2)
    sM = mp.pi ** 2 * (15 * e ** 2 + 7 * mp.pi ** 2) / (15 * e * (e ** 2 + mp.pi ** 2))
    lM = mp.pi ** 2 * (75 * e ** 6 + 165 * e ** 4 * mp.pi ** 2 + 105 * e ** 2 * mp.pi ** 4 - 49 * mp.pi ** 6) / (225 * e ** 2 * (e ** 2 + mp.pi ** 2) ** 2)
    assert abs(s - sM) < 50 * eta * np.exp(-eta) and abs(ell - lM) < 50 * eta ** 2 * np.exp(-eta)
for lam, m2, m4 in ((1, -1 / 5, 3 / (5 * pi ** 2)), (2, 1 / 15, 16 / (225 * pi ** 2))):
    s, ell = exact(60, lam)       # s ~ 0.1-0.16
    assert abs((ell - pi ** 2 / 3) / s ** 2 - m2 - m4 * s ** 2) < 3 * s ** 4, lam
for lam in (0.0, 0.5, 1.5):       # general lam: ell = pi^2/3 + (3 lam - 5)/(5 (lam + 1)) s^2 + ...
    s, ell = exact(400, lam); assert abs((ell - pi ** 2 / 3) / s ** 2 - (3 * lam - 5) / (5 * (lam + 1))) < 1e-4
print("metallic branches confirmed; general s^2 coefficient (3 lam - 5)/(5 (lam + 1)) confirmed")

# ---------- 3. the exact relation: monotonic, single valued; error of each law on 6000 points
res = {}
for lam, laws in ((1, {"law1": law1, "law1b": law1b}), (2, {"law2": law2})):
    s, ell = curve(lam, ETAS)
    assert np.all(np.diff(s) < 0), "s(eta) must be strictly decreasing"           # so L is a single-valued function of S
    d = np.diff(ell)[(s[1:] > 0.01) & (s[1:] < 12)]                                 # away from the flat ends (rounding)
    assert np.all(d > 0) if lam == 1 else np.all(d < 0)                             # in eta; so ell falls (lam=1) / rises (lam=2) with s
    print(f"lam={lam}: s from {s.min():.4f} to {s.max():.1f} (S {s.min()*K_E:.2f} to {s.max()*K_E:.0f} uV/K), 6000 points, s(eta) strictly monotonic")
    for name, f in laws.items():
        err = np.abs(f(s) / ell - 1); i = err.argmax(); res[name] = err.max()
        print(f"   {name}: largest error {100*err.max():.4f}% at s = {s[i]:.3f} (S = {s[i]*K_E:.0f} uV/K)")
    err = np.abs(kim(s) / ell - 1); i = err.argmax(); res["kim%d" % lam] = err.max()
    print(f"   Kim et al. 2015 (acoustic formula) against lam={lam}: largest error {100*err.max():.1f}% at S = {s[i]*K_E:.0f} uV/K")
    # naive joins that fail, for the record
    u = np.exp(lam + 2 - s)
    cl = sum(float(c) * u ** k for k, c in enumerate((c1 if lam == 1 else c2)[:4]))
    print(f"   classical series through u^3 alone is within 0.1% only for s > {s[np.abs(cl/ell-1) >= 1e-3].max():.2f}")
    res["s%d" % lam], res["l%d" % lam] = s, ell
assert res["law1"] < 1.5e-4 and res["law1b"] < 1.0e-4 and res["law2"] < 7.0e-4
assert 0.30 < res["kim1"] < 0.35 and 0.45 < res["kim2"] < 0.55

# ---------- 4. approach to the limits
for f, lam, cl, me in ((law1, 1, None, -1 / 5), (law1b, 1, None, -1 / 5), (law2, 2, -1 / 8, 1 / 15)):
    s = np.array([1e-3]); assert abs((f(s)[0] - pi ** 2 / 3) / s[0] ** 2 - me) < 1e-5
    s = np.array([10.0 + lam]); u = np.exp(lam + 2 - s[0])      # far enough to be classical, near enough for double precision
    if lam == 1: assert abs((f(s)[0] - 3) / u ** 2 / (13 / 1728) - 1) < 1e-3
    else: assert abs((f(s)[0] - 4) / u / cl - 1) < 1e-3
print("approach to both limits exact at leading order for all three laws")

# ---------- 5. general lam by interpolation between the three closed forms
worst = 0
eg = np.concatenate([np.linspace(-14, 12, 261), np.geomspace(12, 600, 40)[1:]])
for lam in (0.25, 0.5, 0.75, 1.25, 1.5, 1.75):
    s, ell = curve(lam, eg); err = np.abs(law_lam(s, lam) / ell - 1); worst = max(worst, err.max())
    print(f"general-lam interpolation, lam={lam}: largest error {100*err.max():.3f}% at s = {s[err.argmax()]:.2f}")
assert worst < 3.0e-3
print("ALL ASSERTIONS PASSED")
