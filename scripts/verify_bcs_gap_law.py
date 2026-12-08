"""Independent check of the closed form for the weak-coupling BCS gap d(t) = Delta(T)/Delta(0), t = T/Tc.
Self-contained (mpmath, sympy, stdlib only). Uses none of the referee's code. Run: python scripts/verify_bcs_gap_law.py   (a few minutes)."""
import math, os, time
from multiprocessing import Pool
import mpmath as mp
import sympy as sp
mp.mp.dps = 32
A0 = mp.pi*mp.exp(-mp.euler)                      # Delta(0)/(k_B Tc) = 1.76388

# ---------- exact gap, three representations (z = Delta/T) ----------
def A_quad(z):      # ln(Delta0/Delta) = 2 int_0^inf f(E)/E dx   (the gap equation as given)
    f = lambda y: 1/(mp.sqrt(y*y+z*z)*(mp.exp(mp.sqrt(y*y+z*z))+1))
    return 2*mp.quad(f, [0, z/2, z, 2*z, 4*z, 4*z+10, 4*z+40, 4*z+160])
def A_bessel(z):    # = 2 sum_k (-1)^(k+1) K0(k z)
    s = mp.mpf(0); k = 1
    while True:
        term = mp.besselk(0, k*z); s += term if k % 2 else -term
        if term < mp.mpf(10)**(-mp.mp.dps-4): return 2*s
        k += 1
def M_mats(z):      # ln(Tc/T) = 2 sum_n [1/(2n+1) - 1/sqrt((2n+1)^2 + (z/pi)^2)]
    x2 = (z/mp.pi)**2; N = int(4*z/mp.pi) + 8
    s = mp.fsum(1/mp.mpf(2*n+1) - 1/mp.sqrt((2*n+1)**2 + x2) for n in range(N))
    k = 1; c = mp.mpf(1)
    while True:
        c *= -mp.mpf(2*k-1)/(2*k)
        term = -c*x2**k*mp.zeta(2*k+1, N+mp.mpf(1)/2)/mp.mpf(2)**(2*k+1); s += term
        if abs(term) < mp.mpf(10)**(-mp.mp.dps-4): return 2*s
        k += 1
def point(z):       # exact (t, d) at given z = Delta/T
    z = mp.mpf(z)
    if z > 3:
        d = mp.exp(-A_bessel(z)); return A0*d/z, d
    t = mp.exp(-M_mats(z)); return t, z*t/A0
def d_of_t(t):      # root-finding
    t = mp.mpf(t)
    z0 = mp.sqrt(mp.mpf('9.38')*(1-t))/t if t > 0.5 else A0/t
    z = mp.findroot(lambda z: point(z)[0]-t, (z0, z0*mp.mpf('1.01')), solver='secant', tol=mp.mpf(10)**(-mp.mp.dps+3))
    return point(z)[1]

# ---------- constants of the closed form (all derived) ----------
z3, z5, z7, z9 = [mp.zeta(n) for n in (3, 5, 7, 9)]
B = 8*mp.exp(2*mp.euler)/(7*z3)                                  # d^2 -> B (1-t)
def _derive():
    """exact: L = ln(1/t) = sum_k a_k x^k, x = (Delta/(pi T))^2 (Matsubara sum expanded); revert; take the log"""
    lam = lambda s: (1-sp.Rational(1, 2**s))*sp.zeta(s)
    a = [2*(-1)**(k+1)*sp.binomial(2*k, k)/sp.Integer(4)**k*lam(2*k+1) for k in range(1, 5)]
    b1 = -a[1]/a[0]**2; b2 = (2*a[1]**2-a[0]*a[2])/a[0]**4; b3 = (5*a[0]*a[1]*a[2]-a[0]**2*a[3]-5*a[1]**3)/a[0]**6
    ks = [sp.factor(sp.expand(v)) for v in (b1, b2-b1**2/2, b3-b1*b2+b1**3/3)]
    return a, (b1, b2, b3), ks
A_SYM, B_SYM, K_SYM = _derive()
K1, K2, K3 = [mp.mpf(str(sp.N(v, 45))) for v in K_SYM]
K1h = 93*z5/(98*z3**2)                                           # typed by hand, as in the report
K2h = (25947*z5**2 - 17780*z3*z7)/(19208*z3**4)

def high(t):        # near-Tc branch
    L = -mp.log(t)
    return t*mp.sqrt(B*L*mp.exp(K1*L + K2*L**2 + K3*L**3))
def low(t):         # low-temperature branch
    return 1 - mp.sqrt(2*mp.pi*t/A0)*mp.exp(-A0/t)*(1 - t/(8*A0))
def closed(t, q=mp.mpf('0.6'), m=5):
    w = mp.exp(-(q*(1/t-1))**m)
    return w*high(t) + (1-w)*low(t)
def short(t):       # short form
    L = -mp.log(t); w = mp.exp(-(mp.mpf('0.95')*(1/t-1))**4)
    return w*t*mp.sqrt(B*L*mp.exp(K1*L + K2*L**2)) + (1-w)*(1 - mp.sqrt(2*mp.pi*t/A0)*mp.exp(-A0/t))

published = {
 'tanh(1.74 sqrt(Tc/T-1))':              lambda t: mp.tanh(mp.mpf('1.74')*mp.sqrt(1/t-1)),
 'Gross 1986, a=2/3, dC/C=1.426':        lambda t: mp.tanh(mp.pi/A0*mp.sqrt(mp.mpf(2)/3*12/(7*z3)*(1/t-1))),
 'Prozorov-Giannetta a=1':               lambda t: mp.tanh(mp.pi/A0*mp.sqrt(1/t-1)),
 'Carrington-Manzano 1.82,1.018,0.51':   lambda t: mp.tanh(mp.mpf('1.82')*(mp.mpf('1.018')*(1/t-1))**mp.mpf('0.51')),
 'Sheahen sqrt(cos(pi t^2/2))':          lambda t: mp.sqrt(mp.cos(mp.pi*t*t/2)),
 'Langmann-Triola (A12)':                lambda t: (1-t*t)**mp.mpf('1.5') + mp.sqrt(B)*t*t*mp.sqrt(1-t),
 'sqrt(1-t^3)':                          lambda t: mp.sqrt(1-t**3),
}

def work(tt):
    mp.mp.dps = 32
    dg = math.tanh(1.74*math.sqrt(1/tt-1)) if tt > 0.05 else 1.0
    t, d = point(mp.mpf(float(A0))*dg/tt)
    out = [mp.nstr(t, 30), mp.nstr(d, 30), float(closed(t)/d-1), float(short(t)/d-1), float(high(t)/d-1), float(low(t)/d-1)]
    out += [float(f(t)/d-1) for f in published.values()]
    return out

def main():
    T0 = time.time()
    # 1. sanity: three representations agree; Delta(0)/Tc; values by root-finding
    for z in ('0.3', '1', '2.5', '4', '8'):
        z = mp.mpf(z); t1 = mp.exp(-M_mats(z)); d1 = z*t1/A0; d2 = mp.exp(-A_quad(z))
        assert abs(d1-d2) < mp.mpf(10)**(-27), (z, d1-d2)
        if z > 0.9: assert abs(d1-mp.exp(-A_bessel(z))) < mp.mpf(10)**(-27)
    assert mp.nstr(A0, 6) == '1.76388'
    print('Delta(0)/k_B Tc = pi e^-gamma =', mp.nstr(A0, 20))
    ref = {'0.5': '0.9568847158748906372881727', '0.9': '0.5263419345511172863319797'}
    for k, v in ref.items():
        dd = d_of_t(k); print('  d(%s) =' % k, mp.nstr(dd, 28)); assert abs(dd-mp.mpf(v)) < mp.mpf(10)**(-24)

    # 2. exact series near Tc
    a, (b1, b2, b3) = A_SYM, B_SYM
    assert sp.simplify(a[0]-sp.Rational(7, 8)*sp.zeta(3)) == 0
    Ls = sp.Symbol('L'); x = Ls/a[0]*(1+b1*Ls+b2*Ls**2+b3*Ls**3)
    chk = sp.expand(sum(a[k]*x**(k+1) for k in range(4)) - Ls)
    for n in range(1, 5): assert abs(sp.N(chk.coeff(Ls, n), 40)) < 1e-35      # reversion correct through L^4
    for sym, num, nm in zip(K_SYM, (K1, K2, K3), ('kappa1', 'kappa2', 'kappa3')):
        print(' ', nm, '=', sym, '=', mp.nstr(num, 20))
    assert abs(K1-K1h) < mp.mpf(10)**(-28) and abs(K2-K2h) < mp.mpf(10)**(-28)
    # coefficients in tau = 1-t:  d^2 = B tau (1 + c1 tau + c2 tau^2 + c3 tau^3 + ...)
    tau = sp.Symbol('tau'); Lt = sp.series(-sp.log(1-tau), tau, 0, 5).removeO()
    kk = [sp.Float(str(v), 40) for v in (K1, K2, K3)]
    D = sp.series((1-tau)**2*Lt*sp.exp(kk[0]*Lt+kk[1]*Lt**2+kk[2]*Lt**3), tau, 0, 5).removeO()
    c = [mp.mpf(str(D.coeff(tau, n))) for n in range(2, 5)]
    c1 = -mp.mpf(3)/2 + 93*z5/(98*z3**2)
    assert abs(c[0]-c1) < mp.mpf(10)**(-25)
    print('  B = 8 e^(2 gamma)/(7 zeta3) =', mp.nstr(B, 20), '  [8 pi^2/(7 zeta3) =', mp.nstr(B*A0**2, 12), ']')
    print('  c1, c2, c3 =', [mp.nstr(v, 15) for v in c])
    mp.mp.dps = 60                                          # numerical check against the exact gap
    def Dn(tv):
        dd = d_of_t(mp.mpf(1)-tv); return dd*dd/(B*tv)
    h = mp.mpf('1e-4'); vals = [Dn(h*j) for j in (1, 2, 3, 4)]
    r = [(vals[j]-1)/(h*(j+1)) for j in range(4)]           # = c1 + c2 tau + c3 tau^2 + ...
    c1n = 4*r[0]-6*r[1]+4*r[2]-r[3]                          # cubic extrapolation to tau = 0
    r2 = [(r[j]-c[0])/(h*(j+1)) for j in range(4)]
    c2n = 4*r2[0]-6*r2[1]+4*r2[2]-r2[3]
    r3 = [(r2[j]-c[1])/(h*(j+1)) for j in range(3)]
    c3n = 3*r3[0]-3*r3[1]+r3[2]
    print('  numerical c1, c2, c3 from the exact gap:', mp.nstr(c1n, 12), mp.nstr(c2n, 10), mp.nstr(c3n, 6))
    assert abs(c1n-c[0]) < 1e-9 and abs(c2n-c[1]) < 1e-6 and abs(c3n-c[2]) < 1e-3
    jump = 3*A0**2*B/(2*mp.pi**2)
    print('  specific-heat jump (C_s-C_n)/C_n = 3 a^2 B/(2 pi^2) =', mp.nstr(jump, 12), ' 12/(7 zeta3) =', mp.nstr(12/(7*z3), 12))
    assert abs(jump-12/(7*z3)) < mp.mpf(10)**(-28) and mp.nstr(jump, 4) == '1.426'
    hh = mp.mpf('1e-8'); slope = d_of_t(1-hh)**2/hh        # -d(d^2)/dt at Tc, numerically
    assert abs(3*A0**2*slope/(2*mp.pi**2)/jump - 1) < 1e-7
    # 3. low temperature: 1-d = sqrt(2 pi t/a) e^(-a/t) (1 - t/(8a) + 9 t^2/(128 a^2) ...) + e^(-2a/t) (2 pi - sqrt(pi t/a) - pi t/(2a) ...)
    for tv in ('0.04', '0.08'):
        tv = mp.mpf(tv); y = A0/tv; dd = mp.mpf(1)
        for _ in range(8): dd = mp.exp(-A_bessel(y*dd))
        E0 = mp.sqrt(2*mp.pi/y)*mp.exp(-y)
        r1 = ((1-dd)/E0-1)*y; r2_ = (((1-dd)/E0-1)*y+mp.mpf(1)/8)*y
        e2 = (1-dd-2*mp.besselk(0, y))*mp.exp(2*y); e2s = 2*mp.pi-mp.sqrt(mp.pi/y)-mp.pi/(2*y)
        print('  t=%s: [(1-d)/E0-1] a/t = %s (-> -1/8); next = %s (-> 9/128 = 0.0703); second exponential order %s vs series %s'
              % (mp.nstr(tv, 3), mp.nstr(r1, 8), mp.nstr(r2_, 6), mp.nstr(e2, 8), mp.nstr(e2s, 8)))
        assert abs(r1+mp.mpf(1)/8) < 0.01 and abs(e2-e2s) < 0.05
    mp.mp.dps = 32
    # 4. the grid: 2,400 points uniform in t, 300 approaching Tc (1-t down to 1e-8), 49 approaching 0
    ts = [0.004+(0.9996-0.004)*i/2399 for i in range(2400)] + [1-10**(-2-6*i/299) for i in range(300)] + [0.004*10**(-i/49) for i in range(1, 50)]
    with Pool() as pool: rows = pool.map(work, ts, chunksize=16)
    rows.sort(key=lambda r: float(r[0]))
    def worst(col, tmax=2.0):
        sel = [r for r in rows if float(r[0]) < tmax]; rr = max(sel, key=lambda r: abs(r[col])); return abs(rr[col])*100, float(rr[0])
    print('points:', len(rows), ' t from', rows[0][0][:10], 'to', rows[-1][0][:14])
    e_main, t_main = worst(2); e_short, t_short = worst(3)
    print('CLOSED FORM  largest error %.4f%% at t=%.4f' % (e_main, t_main))
    print('SHORT FORM   largest error %.4f%% at t=%.4f' % (e_short, t_short))
    hi_ok = min(float(r[0]) for r in rows if all(abs(q[4]) < 1e-3 for q in rows if float(q[0]) >= float(r[0])))
    lo_ok = max(float(r[0]) for r in rows if all(abs(q[5]) < 1e-3 for q in rows if float(q[0]) <= float(r[0])))
    print('near-Tc branch alone within 0.1%% for t > %.3f; low-T branch alone within 0.1%% for t < %.3f' % (hi_ok, lo_ok))
    res = {}
    for j, name in enumerate(published):
        res[name] = worst(6+j); extra = ''
        if 'Carrington' in name: extra = '   (t<0.99: %.3f%% at t=%.4f)' % worst(6+j, 0.99)
        print('%-38s largest error %.3f%% at t=%.4f%s' % (name, *res[name], extra))
    assert e_main < 0.0105 and e_short < 0.07
    assert 1.85 < res['tanh(1.74 sqrt(Tc/T-1))'][0] < 1.95
    assert 0.27 < res['Langmann-Triola (A12)'][0] < 0.30
    # approach to both limits by the closed form itself
    for tv in ('1e-3', '1e-5', '1e-7'):
        tt = 1-mp.mpf(tv); e = closed(tt)/d_of_t(tt)-1
        print('  1-t=%s: closed/exact-1 = %s' % (tv, mp.nstr(e, 3))); assert abs(e) < 0.1*float(tv)**4
    mp.mp.dps = 60
    for tv in ('0.05', '0.1', '0.15'):
        tt = mp.mpf(tv); y = A0/tt; dd = mp.mpf(1)
        for _ in range(8): dd = mp.exp(-A_bessel(y*dd))
        rr = (1-closed(tt))/(1-dd)
        print('  t=%s: (1-closed)/(1-exact) = %s' % (tv, mp.nstr(rr, 10))); assert abs(rr-1) < 0.05*float(tt)**2
    print('all assertions passed in %.0f s' % (time.time()-T0))

if __name__ == '__main__':
    main()
