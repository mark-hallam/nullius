"""Generalised Einstein relation, single parabolic band. Self-contained check (mpmath + sympy only).

u   = n/N_c = F_{1/2}(eta)            (gamma-normalised Fermi-Dirac integral, = (2/sqrt(pi)) * unnormalised)
R   = (D/mu) / (k_B T / e) = F_{1/2}/F_{-1/2} (normalised) = d eta / d ln u
v   = (3 sqrt(pi) u / 4)^(2/3)        (= zero-temperature Fermi energy / k_B T)

Independent check of docs/findings/einstein-relation.md. Run:  python scripts/verify_einstein_relation_law.py      (about 2 minutes)
"""
import mpmath as mp, sympy as sp
mp.mp.dps = 30
half = mp.mpf(1) / 2
pi = mp.pi

def F_polylog(j, eta):               # normalised complete Fermi-Dirac integral, F_j = -Li_{j+1}(-e^eta)
    return mp.re(-mp.polylog(j + 1, -mp.exp(eta)))
def F_quad(j, eta):                  # the same by direct integration, t = y^2 (j = 1/2 or -1/2)
    y0 = mp.sqrt(max(eta, 0)); pts = [0] + ([y0] if y0 > 0.5 else []) + [y0 + 3, y0 + 8, y0 + 14]
    p = 2 if j > 0 else 0
    return 2 / mp.gamma(j + 1) * mp.quad(lambda y: y ** p / (1 + mp.exp(y * y - eta)), pts)
def F(j, eta):                       # mpmath's polylog is slow for -0.3 < eta < 4.2; integrate there
    return F_quad(j, eta) if -0.3 < eta < 4.2 else F_polylog(j, eta)
for _e in (-0.5, 0.3, 2, 4.1, 8):    # the two methods agree
    for _j in (half, -half):
        assert abs(F_quad(_j, mp.mpf(_e)) / F_polylog(_j, mp.mpf(_e)) - 1) < mp.mpf(10) ** -25

# ---------- 1. exact series, derived here ---------------------------------------------------------
x, n, t = sp.symbols('x n t')
N = 5
nu = sum((-1) ** (k + 1) * x ** k / sp.Integer(k) ** sp.Rational(3, 2) for k in range(1, N + 1))
cs = sp.symbols('c2:%d' % (N + 1)); xs = n + sum(c * n ** (k + 2) for k, c in enumerate(cs))
ex = sp.expand(nu.subs(x, xs) - n); sol = {}
for k in range(2, N + 1):
    sol[cs[k - 2]] = sp.solve(ex.coeff(n, k).subs(sol), cs[k - 2])[0]
lnx = sp.series(sp.log(xs.subs(sol) / n), n, 0, N).removeO()
A_sym = [sp.simplify(lnx.coeff(n, k)) for k in range(1, N)]
assert sp.simplify(A_sym[0] - sp.sqrt(2) / 4) == 0
assert sp.simplify(A_sym[1] - (sp.Rational(3, 16) - sp.sqrt(3) / 9)) == 0
A = [mp.mpf(sp.N(a, 30)) for a in A_sym]          # eta = ln u + A1 u + A2 u^2 + A3 u^3 + A4 u^4
print('classical: eta = ln u + sum A_k u^k,  R = 1 + sum k A_k u^k')
for k, a in enumerate(A_sym, 1): print('  A%d =' % k, a, '=', sp.N(a, 12))
# Sommerfeld: u = 4/(3 sqrt(pi)) eta^(3/2) (1 + pi^2/(8 eta^2) + ...)  ->  eta = v - pi^2/(12 v) - pi^4/(80 v^3)
q = 1 + sp.Symbol('b1') * t + sp.Symbol('b2') * t ** 2
S = 1 + sp.pi ** 2 / 8 * (t / q ** 2) + 7 * sp.pi ** 4 / 640 * (t / q ** 2) ** 2
e2 = sp.expand(sp.series(q ** sp.Rational(3, 2) * S - 1, t, 0, 3).removeO())
b1 = sp.solve(e2.coeff(t, 1), sp.Symbol('b1'))[0]
b2 = sp.solve(e2.coeff(t, 2).subs(sp.Symbol('b1'), b1), sp.Symbol('b2'))[0]
assert sp.simplify(b1 + sp.pi ** 2 / 12) == 0 and sp.simplify(b2 + sp.pi ** 4 / 80) == 0
print('metallic:  eta = v - pi^2/(12 v) - pi^4/(80 v^3) ...,  R = 2v/3 + pi^2/(18 v) + pi^4/(40 v^3) ...')

# ---------- 2. formulas ---------------------------------------------------------------------------
def vv(u): return (3 * mp.sqrt(pi) * u / 4) ** (mp.mpf(2) / 3)
def etaC(u, nc): return mp.log(u) + sum(A[k] * u ** (k + 1) for k in range(nc))
def RC(u, nc): return 1 + sum((k + 1) * A[k] * u ** (k + 1) for k in range(nc))
def etaM(u): v = vv(u); return v - pi ** 2 / (12 * v)
def RM(u): v = vv(u); return 2 * v / 3 + pi ** 2 / (18 * v)

def eta_new(u, nc=4, a=10, m=7):
    """eta(u) = w*etaC + (1-w)*etaM,  w = 1/(1+(u/a)^m)"""
    z = (u / a) ** m; w = 1 / (1 + z)
    return w * etaC(u, nc) + (1 - w) * etaM(u)
def R_from_eta(u, nc=4, a=10, m=7):
    """exact derivative d eta_new / d ln u"""
    z = (u / a) ** m; w = 1 / (1 + z)
    return w * RC(u, nc) + (1 - w) * RM(u) - m * z * w * w * (etaC(u, nc) - etaM(u))
def R_new(u, nc=3, a=7, m=mp.mpf('5.5')):
    """direct: R(u) = w*RC + (1-w)*RM"""
    z = (u / a) ** m; w = 1 / (1 + z)
    return w * RC(u, nc) + (1 - w) * RM(u)

# published (quoted from memory; stated accuracies reproduce below, which supports the transcription)
JD = [mp.mpf(c) for c in ('3.53553e-1', '-4.95009e-3', '1.48386e-4', '-4.42563e-6')]
us = sp.Symbol('u', positive=True); vs = (3 * sp.sqrt(sp.pi) * us / 4) ** sp.Rational(2, 3)
pub = {
 'Joyce-Dixon 1977 (4 terms)': sp.log(us) + sum(sp.Float(str(c)) * us ** (k + 1) for k, c in enumerate(JD)),
 'Nilsson 1973 A': sp.log(us) / (1 - us ** 2) + vs / (1 + (sp.Float('0.24') + sp.Float('1.08') * vs) ** -2),
 'Nilsson 1973 B': sp.log(us) / (1 - us) + vs + 8 * sp.sqrt(sp.pi) * us / (3 * (4 + sp.sqrt(sp.pi) * us) ** 2),
 'Nilsson 1978 simple': sp.log(us) + us / (64 + sp.Float('3.6') * us) ** sp.Rational(1, 4),
 'Nilsson 1978 extended': sp.log(us) + us / (64 + sp.Float('0.05524') * us * (64 + sp.sqrt(us))) ** sp.Rational(1, 4),
}
# ---------- 3. grid: 20,000 points, eta from -40 to 2000 ------------------------------------------
# exact values at 30 digits; the formulas (errors >= 1e-5) are then evaluated in double precision,
# with the switch written as w and 1-w separately so nothing cancels.
import numpy as np
etas = [mp.mpf(-40) + mp.mpf(80) * i / 16000 + mp.mpf('1e-7') for i in range(16000)]
etas += [40 * mp.mpf(50) ** (mp.mpf(i) / 3999) for i in range(4000)]
E = []; U = []; RR = []
for e in etas:
    a = F(half, e); b = F(-half, e); E.append(float(e)); U.append(float(a)); RR.append(float(a / b))
E = np.array(E); U = np.array(U); RR = np.array(RR); V = (3 * np.sqrt(np.pi) * U / 4) ** (2 / 3)
print('points:', len(E), ' eta range', E[0], E[-1], ' u range %.3g .. %.3g' % (U[0], U[-1]))
Af = [float(a) for a in A]
def n_etaC(nc): return np.log(U) + sum(Af[k] * U ** (k + 1) for k in range(nc))
def n_RC(nc): return 1 + sum((k + 1) * Af[k] * U ** (k + 1) for k in range(nc))
n_etaM = V - np.pi ** 2 / (12 * V); n_RM = 2 * V / 3 + np.pi ** 2 / (18 * V)
def sw(a, m):
    z = np.exp(np.clip(m * np.log(U / a), -700, 700)); w = 1 / (1 + z); return w, z * w
def n_eta_new(nc, a, m): w, w1 = sw(a, m); return w * n_etaC(nc) + w1 * n_etaM
def n_R_from_eta(nc, a, m): w, w1 = sw(a, m); return w * n_RC(nc) + w1 * n_RM - m * w * w1 * (n_etaC(nc) - n_etaM)
def n_R_new(nc, a, m): w, w1 = sw(a, m); return w * n_RC(nc) + w1 * n_RM
pubf = {k: (sp.lambdify(us, f, 'numpy')(U), sp.lambdify(us, us * sp.diff(f, us), 'numpy')(U)) for k, f in pub.items()}

def worst(fe, fR, lo, hi):
    msk = (E >= lo) & (E <= hi); de = ds = dr = (0.0, 0.0)
    if fe is not None:
        d = np.abs(fe - E)[msk]; i = d.argmax(); de = (d[i], E[msk][i])
        d = d / np.maximum(1, np.abs(E[msk])); i = d.argmax(); ds = (d[i], E[msk][i])
    if fR is not None:
        d = np.abs(fR / RR - 1)[msk]; i = d.argmax(); dr = (d[i], E[msk][i])
    return de, ds, dr
def show(name, res):
    de, ds, dr = res
    print('  %-40s max|d eta| = %.3g at eta=%.2f | /max(1,|eta|) = %.3g | D/mu rel err = %.4f%% at eta=%.2f'
          % (name, de[0], de[1], ds[0], 100 * dr[0], dr[1]))

print('published, on their stated range:')
r = worst(*pubf['Joyce-Dixon 1977 (4 terms)'], -40, 5.5); show('Joyce-Dixon, eta<=5.5', r); assert r[0][0] < 0.01
r = worst(*pubf['Nilsson 1978 simple'], -40, 5.7); show('Nilsson78 simple, eta<=5.7', r); assert r[0][0] < 0.011
r = worst(*pubf['Nilsson 1978 extended'], -40, 20); show('Nilsson78 extended, eta<=20', r); assert r[0][0] < 0.01
r = worst(*pubf['Nilsson 1973 A'], -10, 20); show('Nilsson73 A, -10<=eta<=20', r); assert r[0][0] < 0.006
r = worst(*pubf['Nilsson 1973 B'], -10, 20); show('Nilsson73 B, -10<=eta<=20', r); assert r[0][0] < 0.012
print('published, whole grid (eta -40..2000):')
res_pub = {}
for k in pubf:
    res_pub[k] = worst(*pubf[k], -40, 2001); show(k, res_pub[k])
assert 0.0055 < res_pub['Nilsson 1973 A'][0][0] < 0.0060 and 0.0075 < res_pub['Nilsson 1973 A'][2][0] < 0.0082

print('two exact branches + one switch, whole grid:')
r = worst(n_eta_new(4, 10, 7), n_R_from_eta(4, 10, 7), -40, 2001); show('H: eta(4 terms; a=10, m=7) and dH/dln u', r)
assert r[0][0] < 1.0e-4 and r[1][0] < 2.1e-5 and r[2][0] < 5e-5
r2 = worst(n_eta_new(2, 5.8, 4.5), n_R_from_eta(2, 5.8, 4.5), -40, 2001)
show('S: eta(2 terms; a=5.8, m=4.5), dS/dln u', r2); assert r2[0][0] < 1.1e-3 and r2[1][0] < 1.8e-4 and r2[2][0] < 1.0e-3
r3 = worst(None, n_R_new(3, 7, 5.5), -40, 2001); show('D: direct R(3 terms; a=7, m=5.5)', r3); assert r3[2][0] < 4e-4
rc = worst(n_etaC(4), n_RC(4), -40, 3); show('classical branch alone (4 terms), eta<=3', rc)
rm = worst(n_etaM, n_RM, 12, 2001); show('metallic branch alone, eta>=12', rm)
# spot-check the double-precision evaluation against the 30-digit one
for e in (-30, -1, 2, 4.89, 8, 50, 1500):
    e = mp.mpf(e); u = F(half, e); i = None
    assert abs(float(eta_new(u)) - (lambda w: w[0] * (np.log(float(u)) + sum(Af[k] * float(u) ** (k + 1) for k in range(4))) + w[1] * float(etaM(u)))((lambda z: (1 / (1 + z), z / (1 + z)))(float((u / 10) ** 7)))) < 1e-9 * max(1, abs(float(e)))

# ---------- 4. approach to the limits --------------------------------------------------------------
print('limits (should tend to the exact coefficient):')
for u in (mp.mpf('1e-2'), mp.mpf('1e-4')):
    print('  u=%g  (R-1)/u = %s (1/sqrt8 = %s);  (R-1-u/sqrt8)/u^2 = %s (2A2 = %s)' % (
        u, mp.nstr((R_from_eta(u) - 1) / u, 10), mp.nstr(A[0], 10), mp.nstr((R_from_eta(u) - 1 - A[0] * u) / u ** 2, 8), mp.nstr(2 * A[1], 8)))
u = mp.mpf('1e-4'); assert abs((R_from_eta(u) - 1 - A[0] * u) / u ** 2 - 2 * A[1]) < 1e-6
assert abs((R_new(u) - 1 - A[0] * u) / u ** 2 - 2 * A[1]) < 1e-6
assert abs((eta_new(u) - mp.log(u) - A[0] * u) / u ** 2 - A[1]) < 1e-6
for u in (mp.mpf('1e4'), mp.mpf('1e8')):
    v = vv(u)
    print('  u=%g  (R-2v/3)*v = %s (pi^2/18 = %s);  (eta-v)*v = %s (-pi^2/12 = %s)' % (
        u, mp.nstr((R_from_eta(u) - 2 * v / 3) * v, 10), mp.nstr(pi ** 2 / 18, 10), mp.nstr((eta_new(u) - v) * v, 10), mp.nstr(-pi ** 2 / 12, 10)))
u = mp.mpf('1e8'); v = vv(u)
assert abs((R_from_eta(u) - 2 * v / 3) * v - pi ** 2 / 18) < 1e-12 and abs((R_new(u) - 2 * v / 3) * v - pi ** 2 / 18) < 1e-12
# exact relation itself approaches the same coefficients
e = mp.mpf(400); uu = F(half, e); v = vv(uu); assert abs((uu / F(-half, e) - 2 * v / 3) * v - pi ** 2 / 18) < 1e-3
print('ALL ASSERTIONS PASSED')
