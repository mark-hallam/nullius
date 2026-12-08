"""Verify, from scratch, every identity stated in the 'hidden structure' report.

Single parabolic band, transport function sigma(E) ~ E^r with r = lam + 1.
Normalised Fermi-Dirac integrals  Fc_j(eta) = -Li_{j+1}(-e^eta),  dFc_j/d eta = Fc_{j-1}.

  G   = Fc_lam                         reduced conductivity  sigma / sigma_E0   (= 1/g for lam = 0)
  eps = (lam+2) Fc_{lam+1}/Fc_lam      reduced heat-of-transport energy  = s + eta
  s   = eps - eta                      reduced Seebeck coefficient
  L   = (lam+2)(lam+3) Fc_{lam+2}/Fc_lam - eps^2
  u   = exp(lam + 2 - s)

Run:  python verify_structure.py      (about a minute; exact rationals + 50-digit arithmetic)
"""
from fractions import Fraction as Fr
import mpmath as mp
import sympy as sp
import time
T0 = time.time()

mp.mp.dps = 50
TOL = mp.mpf(10) ** (-42)
PASSED = []


def ok(name, cond, detail=""):
    assert cond, f"FAILED: {name} {detail}"
    PASSED.append(name)
    print(f"  ok  {name} {detail}")


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1, abs(a), abs(b))


# ----------------------------------------------------------------------------------------------
# truncated power series over any exact field (Fraction or sympy expressions)
# ----------------------------------------------------------------------------------------------
def smul(a, b, N):
    c = [0] * N
    for i, x in enumerate(a[:N]):
        if x == 0:
            continue
        for j, y in enumerate(b[: N - i]):
            c[i + j] += x * y
    return c


def sinv(a, N):  # 1/a, a[0] = 1
    assert a[0] == 1
    b = [1] + [0] * (N - 1)
    for n in range(1, N):
        b[n] = -sum(a[k] * b[n - k] for k in range(1, n + 1) if k < len(a))
    return b


def sexp(a, N):  # exp(a), a[0] = 0
    assert a[0] == 0
    e = [1] + [0] * (N - 1)
    for n in range(1, N):
        e[n] = sum(k * a[k] * e[n - k] for k in range(1, n + 1) if k < len(a)) / Fr(n)
    return e


def scomp(a, b, N):  # a(b(x)), b[0] = 0
    assert b[0] == 0
    r = [0] * N
    for coef in reversed(a[:N]):
        r = smul(r, b, N)
        r[0] += coef
    return r


def srev(b, N):  # c with b(c(x)) = x ; b[0] = 0, b[1] = 1
    assert b[0] == 0 and b[1] == 1
    c = [0, 1] + [0] * (N - 2)
    for _ in range(N):
        bc = scomp(b, c, N)
        c = [c[i] - (bc[i] - (1 if i == 1 else 0)) for i in range(N)]
    return c


def expand_all(a):
    return [sp.expand(x) for x in a]


def fd_series(coef, shift, N):
    """Fc_{lam+shift}(z) = sum_{k>=1} (-1)^(k+1) z^k k^-(lam+1) k^-shift ; coef(k) = k^-(lam+1)."""
    return [0] + [(-1) ** (k + 1) * coef(k) * Fr(1, k ** shift) for k in range(1, N)]


def band_series(coef, lam, N):
    """Return z-series of G, eps, L (lists of length N)."""
    F0, F1, F2 = (fd_series(coef, m, N + 1) for m in (0, 1, 2))
    # divide by z
    a0, a1, a2 = F0[1:], F1[1:], F2[1:]
    i0 = sinv(a0, N)
    eps = [(lam + 2) * x for x in smul(a1, i0, N)]
    L = [(lam + 2) * (lam + 3) * x for x in smul(a2, i0, N)]
    e2 = smul(eps, eps, N)
    L = [L[i] - e2[i] for i in range(N)]
    return F0[:N], eps, L


# ----------------------------------------------------------------------------------------------
print(f"[{time.time()-T0:.0f}s] 1. classical series in u, exact rationals")
# ----------------------------------------------------------------------------------------------
def u_series(lam, N):
    coef = lambda k: Fr(1, k ** (lam + 1))
    G, eps, L = band_series(coef, lam, N)
    ex = sexp([0] + [-x for x in eps[1:]], N)        # exp(lam + 2 - eps)
    u = smul([0, 1] + [0] * (N - 2), ex, N)          # u(z) = z exp(lam+2-eps)
    z_of_u = srev(u, N)
    return scomp(G, z_of_u, N), scomp(L, z_of_u, N), scomp(eps, z_of_u, N)


N = 12
G_u, L_u, eps_u = u_series(0, N)
ug = sinv(G_u[1:] + [0], N - 1)                       # u g = u / G
ok("lam=0: u g = 1 + 0u - u^2/72 + 0u^3 - 7/86400 u^4",
   ug[:5] == [1, 0, Fr(-1, 72), 0, Fr(-7, 86400)])
ok("lam=0: u g is EVEN in u (all odd coefficients to u^9 vanish)",
   all(ug[k] == 0 for k in (1, 3, 5, 7, 9)), f"even coeffs: {[str(x) for x in ug[0:10:2]]}")
ok("lam=0: L = 2 + u/4 + 0u^2 + 0u^3 - 7/81000 u^4",
   L_u[:5] == [2, Fr(1, 4), 0, 0, Fr(-7, 81000)], f"next: {[str(x) for x in L_u[5:9]]}")
_, L1, _ = u_series(1, 6)
ok("lam=1: L = 3 + 0u + 13/1728 u^2 - 11/6912 u^3", L1[:4] == [3, 0, Fr(13, 1728), Fr(-11, 6912)])
_, L2, _ = u_series(2, 6)
ok("lam=2: L = 4 - u/8 + 347/15552 u^2 - 701/124416 u^3",
   L2[:4] == [4, Fr(-1, 8), Fr(347, 15552), Fr(-701, 124416)])

# ----------------------------------------------------------------------------------------------
print(f"[{time.time()-T0:.0f}s] 2. the vanishing rule in the conductivity variable G, symbolic in lam (any real lam)")
#    L_k = c_k (2 - k(lam+1)) / (2 (lam+2)(k+1)),   eps^2 = sum c_k G^k
# ----------------------------------------------------------------------------------------------
lam = sp.Symbol("lam")
T2, T3, T5 = sp.symbols("T2 T3 T5")                   # T_k = k^-(lam+1), multiplicative in k
Tmap = {1: sp.Integer(1), 2: T2, 3: T3, 4: T2 ** 2, 5: T5, 6: T2 * T3}
NS = 6
Gz, epsz, Lz = band_series(lambda k: Tmap[k], lam, NS)
Gz, epsz, Lz = expand_all(Gz), expand_all(epsz), expand_all(Lz)
z_of_G = expand_all(srev(Gz, NS))
eps2_G = expand_all(scomp(expand_all(smul(epsz, epsz, NS)), z_of_G, NS))
L_G = expand_all(scomp(Lz, z_of_G, NS))
for k in range(NS):
    resid = sp.expand(2 * (lam + 2) * (k + 1) * L_G[k] - eps2_G[k] * (2 - k * (lam + 1)))
    ok(f"rule holds identically in lam at order G^{k}", resid == 0)
ok("first-order coefficient = (lam+2)(1-lam) 2^-(lam+3)",
   sp.expand(L_G[1] - (lam + 2) * (1 - lam) * T2 / 4) == 0)   # T2/4 = 2^-(lam+3)
# consequence: order k vanishes iff k (lam+1) = 2 (c_k itself is non-zero there)
for lam_v, kz in ((0, 2), (1, 1), (sp.Rational(-1, 3), 3), (sp.Rational(-1, 2), 4)):
    sub = {lam: lam_v, T2: sp.Integer(2) ** (-(lam_v + 1)), T3: sp.Integer(3) ** (-(lam_v + 1)),
           T5: sp.Integer(5) ** (-(lam_v + 1))}
    vals = [sp.nsimplify(sp.simplify(L_G[k].subs(sub))) for k in range(1, NS)]
    zero = [k for k in range(1, NS) if sp.simplify(L_G[k].subs(sub)) == 0]
    ok(f"lam={lam_v}: only vanishing order of L(G) below 6 is k={kz}", zero == [kz])

# ----------------------------------------------------------------------------------------------
print(f"[{time.time()-T0:.0f}s] 3. lam = 0 closed forms in G = ln(1+e^eta): Landen / Fermi-Bose duality")
# ----------------------------------------------------------------------------------------------
def Fc(j, eta):
    j = mp.mpf(j)
    if j == -1:
        return 1 / (1 + mp.exp(-eta))
    return -mp.re(mp.polylog(j + 1, -mp.exp(eta)))


def Fc_quad(j, eta):  # independent route: the defining integral
    f = lambda x: x ** j / (1 + mp.exp(x - eta))
    pts = [0, max(eta, 1), max(eta, 1) + 40, max(eta, 1) + 200]
    return mp.quad(f, pts) / mp.gamma(j + 1)


ok("polylog route equals defining integral (j=1,2, eta=3)",
   close(Fc(1, 3), Fc_quad(1, mp.mpf(3)), mp.mpf(10) ** -40) and close(Fc(2, 3), Fc_quad(2, mp.mpf(3)), mp.mpf(10) ** -40))


def quantities(lam_v, eta):
    lam_v, eta = mp.mpf(lam_v), mp.mpf(eta)
    G = Fc(lam_v, eta)
    eps = (lam_v + 2) * Fc(lam_v + 1, eta) / G
    L = (lam_v + 2) * (lam_v + 3) * Fc(lam_v + 2, eta) / G - eps ** 2
    return G, eps, eps - eta, L


bose = lambda t: t / mp.expm1(t)
J2 = lambda x: mp.quad(lambda t: t ** 2 * mp.exp(t) / mp.expm1(t) ** 2, [0, x / 2, x])   # Bloch-Gruneisen order 2
bern_sum = lambda G, K=60: sum(mp.bernoulli(2 * k) * G ** (2 * k) / mp.factorial(2 * k + 1) for k in range(1, K))

for eta in ("-4", "-0.3", "1.7", "6", "25"):
    eta = mp.mpf(eta)
    G, eps, s, L = quantities(0, eta)
    q = mp.exp(-G)
    I1 = mp.quad(bose, [0, G / 2, G])
    ok(f"eta={eta}: Fc_1 = G^2/2 + int_0^G t/(e^t-1) dt   (Landen)", close(Fc(1, eta), G ** 2 / 2 + I1))
    ok(f"eta={eta}: s = pi^2/(3G) + ln(1-e^-G) - (2/G) Li2(e^-G)",
       close(s, mp.pi ** 2 / (3 * G) + mp.log1p(-q) - 2 / G * mp.polylog(2, q)))
    ok(f"eta={eta}: s = J2(G)/G + G/(e^G-1) - ln(1-e^-G)   (J2 = Bloch-Gruneisen integral, order 2)",
       close(s, J2(G) / G + bose(G) - mp.log1p(-q)))
    F2 = (G ** 3 / 6 + mp.pi ** 2 * G / 6 - mp.zeta(3) + G ** 2 / 2 * mp.log1p(-q)
          + mp.polylog(3, q) + mp.polylog(3, 1 - q))
    ok(f"eta={eta}: Fc_2 trilogarithm form, hence L(G) in closed form", close(Fc(2, eta), F2))
    ok(f"eta={eta}: L = 6 Fc_2/G - (s + ln(e^G-1))^2 with the above",
       close(L, 6 * F2 / G - (s + mp.log(mp.expm1(G))) ** 2, mp.mpf(10) ** -38))
    if G < 5:
        u = mp.exp(2 - s)
        ok(f"eta={eta}: u = 2 sinh(G/2) exp(-2 sum B_2k G^2k/(2k+1)!)  (odd in G)",
           close(u, 2 * mp.sinh(G / 2) * mp.exp(-2 * bern_sum(G))))
    # exact Jonker slope  ds/dln(sigma) = G/(1-e^-G) - s - ln(e^G-1)
    D = Fc(-1, eta) / G
    sprime = 1 - eps * D
    ok(f"eta={eta}: ds/dln(sigma) = G/(1-e^-G) - s - ln(e^G-1)",
       close(sprime / D, G / (1 - q) - s - mp.log(mp.expm1(G))))

# metallic transseries of lam = 0, all orders:  s = pi^2/(3G) - sum_k e^{-kG} (1/k + 2/(k^2 G))
G = mp.mpf(9)
eta = mp.log(mp.expm1(G))
s = quantities(0, eta)[2]
ok("lam=0 metallic transseries s = pi^2/(3G) - sum_k e^-kG (1/k + 2/(k^2 G))",
   close(s, mp.pi ** 2 / (3 * G) - mp.nsum(lambda k: mp.exp(-k * G) * (1 / k + 2 / (k * k * G)), [1, mp.inf])))

# ----------------------------------------------------------------------------------------------
print(f"[{time.time()-T0:.0f}s] 4. exact relations valid at every eta and every lam")
# ----------------------------------------------------------------------------------------------
def Fz(j, z):
    """Fc_j as a function of z = e^eta; direct series for small z (any real j)."""
    if j == -1:
        return z / (1 + z)
    if abs(z) <= mp.mpf("0.72"):
        return sum((-1) ** (k + 1) * z ** k / mp.mpf(k) ** (j + 1) for k in range(1, 420))
    return -mp.re(mp.polylog(j + 1, -z))


CASES = ((0, "2.5"), (1, "-1.2"), (1, "4"), (2, "3"), ("0.5", "-0.4"), ("0.5", "2.2"), ("1.3", "1"))
INTEGRAL_CASES = {(mp.mpf(a), mp.mpf(b)) for a, b in ((0, "2.5"), (1, "-1.2"), (1, "4"), (2, "3"), ("0.5", "-0.4"))}
for lam_v, eta in CASES:
    lam_v, eta = mp.mpf(lam_v), mp.mpf(eta)
    r = lam_v + 1
    G, eps, s, L = quantities(lam_v, eta)
    D = Fc(lam_v - 1, eta) / G                       # d ln(sigma) / d eta
    # derivatives with respect to eta from dFc_j = Fc_{j-1}
    eps_p = (lam_v + 2) * (1 - Fc(lam_v + 1, eta) * Fc(lam_v - 1, eta) / G ** 2)
    s_p = eps_p - 1
    L_p = ((lam_v + 2) * (lam_v + 3) * (Fc(lam_v + 1, eta) / G - Fc(lam_v + 2, eta) * Fc(lam_v - 1, eta) / G ** 2)
           - 2 * eps * eps_p)
    sd, Ld, epsd = s_p / D, L_p / D, eps_p / D        # d/d ln(sigma)
    tag = f"lam={lam_v}, eta={eta}:"
    ok(f"{tag} s' = r - eps D", close(s_p, r - eps * D))
    ok(f"{tag} L' = D (eps^2 - L) - r eps", close(L_p, D * (eps ** 2 - L) - r * eps))
    ok(f"{tag} scattering-free:  s + eta = -(L + dL/dln sigma)/(ds/dln sigma)", close(eps, -(L + Ld) / sd))
    ok(f"{tag} scattering exponent:  lam + 1 = (eps + s_dot)/(eps_dot - s_dot)", close(r, (eps + sd) / (epsd - sd)))
    # integrated form  L = [(lam+3) <eps^2>_sigma - (lam+1) eps^2] / (2 (lam+2)),  <.> = (1/sigma) int_0^sigma . d sigma'
    if (lam_v, eta) in INTEGRAL_CASES:
        z0 = mp.exp(eta)

        def integrand(z):
            if z == 0:
                return (lam_v + 2) ** 2
            a, b, c = Fz(lam_v - 1, z), Fz(lam_v, z), Fz(lam_v + 1, z)
            return ((lam_v + 2) * c / b) ** 2 * a / z          # eps^2 d sigma/dz

        pts = [0] + [p for p in (mp.mpf(1) / 4, mp.mpf(1) / 2, 1, 2, 4, 8) if p < z0] + [z0]
        avg = mp.quad(integrand, pts) / G
        ok(f"{tag} L = [(lam+3) <eps^2> - (lam+1) eps^2] / (2(lam+2))",
           close(L, ((lam_v + 3) * avg - (lam_v + 1) * eps ** 2) / (2 * (lam_v + 2)), mp.mpf(10) ** -40))

# lam = 0 product identities linking Hall factor, Einstein ratio, carrier density, g and Seebeck mass
for eta in ("-2", "0.5", "7"):
    eta = mp.mpf(eta)
    G = Fc(0, eta)
    g = 1 / G
    p = Fc_quad(mp.mpf(1) / 2, eta)                    # n / N_c
    dp = mp.diff(lambda x: Fc(mp.mpf(1) / 2, x), eta)  # Fc_{-1/2}, numerical derivative (lower precision)
    Fm = Fc(mp.mpf(-1) / 2, eta)
    ok(f"eta={eta}: dFc_1/2 = Fc_-1/2 (numerical derivative)", close(dp, Fm, mp.mpf(10) ** -20))
    rH = 3 * mp.pi / 8 * p * Fm / G ** 2
    # independent: r_H = <tau^2><1>/<tau>^2 with tau ~ E^-1/2 from raw integrals
    raw = lambda a: mp.quad(lambda x: x ** a * mp.exp(x - eta) / (1 + mp.exp(x - eta)) ** 2,
                            [0, max(eta, 1), max(eta, 1) + 60, max(eta, 1) + 250])
    ok(f"eta={eta}: r_H formula equals <tau^2><1>/<tau>^2 from raw integrals",
       close(rH, raw(mp.mpf(1) / 2) * raw(mp.mpf(3) / 2) / raw(1) ** 2, mp.mpf(10) ** -30))
    E = p / Fm                                         # e D / (mu k_B T)
    q3 = (2 * rH / (mp.sqrt(mp.pi) * p)) ** 2          # q^3, q = Seebeck-mass function
    ok(f"eta={eta}: r_H * (eD/mu kT) = (3 pi/8) p^2 g^2", close(rH * E, 3 * mp.pi / 8 * p ** 2 * g ** 2))
    ok(f"eta={eta}: q^3 * (eD/mu kT) = (3/2) g^2 r_H", close(q3 * E, mp.mpf(3) / 2 * g ** 2 * rH))

# ----------------------------------------------------------------------------------------------
print(f"[{time.time()-T0:.0f}s] 5. metallic side: exact polynomial relations and the leading exponentially small remainder")
# ----------------------------------------------------------------------------------------------
x, S, Lsym, e = sp.symbols("eta s L e", positive=True)   # e stands for exp(-eta)


def P(j):  # Fc_j(eta) - (-1)^j Fc_j(-eta) = P_j(eta), a polynomial
    return sum(2 * sp.dirichlet_eta(2 * k) * x ** (j + 1 - 2 * k) / sp.factorial(j + 1 - 2 * k)
               for k in range(0, (j + 1) // 2 + 1))


for j in range(0, 5):
    val = mp.mpf(sp.N(P(j).subs(x, sp.Rational(13, 5)), 60))
    et = mp.mpf("2.6")
    ok(f"reflection: Fc_{j}(eta) - (-1)^{j} Fc_{j}(-eta) = P_{j}(eta)", close(Fc(j, et) - (-1) ** j * Fc(j, -et), val))
    bern = (2j * mp.pi) ** (j + 1) / mp.factorial(j + 1) * mp.bernpoly(j + 1, mp.mpf(1) / 2 + et / (2j * mp.pi))
    ok(f"P_{j}(eta) = (2 pi i)^(j+1)/(j+1)! B_(j+1)(1/2 + eta/(2 pi i))", close(val, mp.re(bern)) and abs(mp.im(bern)) < TOL)

metal = {}
for lv in (0, 1, 2):
    s_p = sp.together((lv + 2) * P(lv + 1) / P(lv) - x)
    L_p = sp.together((lv + 2) * (lv + 3) * P(lv + 2) / P(lv) - ((lv + 2) * P(lv + 1) / P(lv)) ** 2)
    # first-order shift from Fc_j = P_j + (-1)^j e (e = exp(-eta)), then remainder at fixed s
    Fe = lambda j: P(j) + (-1) ** j * e
    s_e = (lv + 2) * Fe(lv + 1) / Fe(lv) - x
    L_e = (lv + 2) * (lv + 3) * Fe(lv + 2) / Fe(lv) - ((lv + 2) * Fe(lv + 1) / Fe(lv)) ** 2
    ds = sp.diff(s_e, e).subs(e, 0)
    dL = sp.diff(L_e, e).subs(e, 0)
    rem = sp.simplify(dL - sp.diff(L_p, x) / sp.diff(s_p, x) * ds)      # times exp(-eta)
    num_s = sp.numer(s_p) - S * sp.denom(s_p)
    num_L = sp.numer(L_p) - Lsym * sp.denom(L_p)
    rel = sp.factor(sp.resultant(sp.expand(num_s), sp.expand(num_L), x))
    metal[lv] = (s_p, L_p, rem, rel)
    print(f"   lam={lv}: s_poly = {sp.factor(s_p)}")
    print(f"           L_poly = {sp.factor(L_p)}")
    print(f"           algebraic relation (a factor vanishes): {rel}")
    print(f"           remainder/exp(-eta) = {sp.factor(rem)}")

ok("lam=0: s = pi^2/(3 eta), L = pi^2/3 - s^2",
   sp.simplify(metal[0][0] - sp.pi ** 2 / (3 * x)) == 0 and sp.simplify(metal[0][1] - sp.pi ** 2 / 3 + metal[0][0] ** 2) == 0)
ok("lam=0: remainder = exp(-eta) (eta + 4 + (18/pi^2 - 1) s)",
   sp.simplify(metal[0][2] - (x + 4 + (18 / sp.pi ** 2 - 1) * sp.pi ** 2 / (3 * x))) == 0)
ok("lam=1: s = 2 pi^2 eta/(3 eta^2 + pi^2)", sp.simplify(metal[1][0] - 2 * sp.pi ** 2 * x / (3 * x ** 2 + sp.pi ** 2)) == 0)
# explicit algebraic branches
R1 = sp.sqrt(1 - 3 * S ** 2 / sp.pi ** 2)
eta1 = sp.pi ** 2 * (1 + R1) / (3 * S)
L1_closed = sp.simplify(metal[1][1].subs(x, eta1))
for lv, etav in ((0, 30), (1, 30), (2, 30), (1, 45), (2, 45)):
    s_p, L_p, rem, rel = metal[lv]
    etav = mp.mpf(etav)
    G, eps, s_ex, L_ex = quantities(lv, etav)
    f_s = sp.lambdify(x, s_p, "mpmath")
    f_L = sp.lambdify(x, L_p, "mpmath")
    f_r = sp.lambdify(x, rem, "mpmath")
    eta_p = mp.findroot(lambda y: f_s(y) - s_ex, etav)           # polynomial branch at the measured s
    L_at_s = f_L(eta_p)
    resid = L_ex - L_at_s
    lead = mp.exp(-etav) * f_r(etav)
    ok(f"lam={lv}, eta={etav}: L - L_poly(s) = exp(-eta) * remainder, to relative exp(-eta)",
       abs(resid / lead - 1) < 50 * etav ** 3 * mp.exp(-etav), f"resid={mp.nstr(resid, 8)} lead={mp.nstr(lead, 8)}")
    f_rel = sp.lambdify((S, Lsym), rel, "mpmath")
    scale = abs(sp.lambdify((S, Lsym), sp.diff(rel, Lsym), "mpmath")(s_ex, L_ex))
    ok(f"lam={lv}, eta={etav}: algebraic relation R(L,s)=0 holds up to exp-small terms",
       abs(f_rel(s_ex, L_at_s)) < mp.mpf(10) ** -40 * max(1, scale) and abs(f_rel(s_ex, L_ex) / scale) < 10 * abs(lead))
# lam = 1 explicit closed branch in s
etav = mp.mpf(35)
G, eps, s_ex, L_ex = quantities(1, etav)
L1v = sp.lambdify(S, L1_closed, "mpmath")(s_ex)
ok("lam=1: explicit L(s) with sqrt(1 - 3 s^2/pi^2) matches to exp-small terms", abs(L1v - L_ex) < mp.exp(-etav) * etav ** 2,
   f"\n      L(s) = {sp.simplify(L1_closed)}")
ser = sp.series(L1_closed, S, 0, 5).removeO()
ok("lam=1: series pi^2/3 - s^2/5 + ...", sp.simplify(ser.coeff(S, 0) - sp.pi ** 2 / 3) == 0 and sp.simplify(ser.coeff(S, 2) + sp.Rational(1, 5)) == 0,
   f"series: {ser}")
L1_sqrt = 13 * sp.pi ** 2 / 15 - S ** 2 - 8 * sp.pi / 15 * sp.sqrt(sp.pi ** 2 - 3 * S ** 2)
ok("lam=1: L = 13 pi^2/15 - s^2 - (8 pi/15) sqrt(pi^2 - 3 s^2)  (root of the algebraic relation)",
   sp.simplify(metal[1][3].subs(Lsym, L1_sqrt)) == 0 and abs(sp.lambdify(S, L1_sqrt, "mpmath")(s_ex) - L1v) < mp.mpf(10) ** -40)
X, Y = Lsym + S ** 2, 5 * Lsym + S ** 2            # X = kappa_0/(sigma T) in reduced units
ok("lam=1: relation is 75 X^2 - 50 pi^2 X - 16 pi^2 Y + 35 pi^4 = 0,  X = L+s^2, Y = 5L+s^2",
   sp.expand(metal[1][3] / (48 * sp.pi ** 12) - (75 * X ** 2 - 50 * sp.pi ** 2 * X - 16 * sp.pi ** 2 * Y + 35 * sp.pi ** 4)) == 0)
ok("lam=2: relation is 135 X^3 - 135 pi^2 X Y + 189 pi^4 Y - 245 pi^6 = 0",
   sp.expand(metal[2][3] / (-16934400000 * sp.pi ** 24)
             - (135 * X ** 3 - 135 * sp.pi ** 2 * X * Y + 189 * sp.pi ** 4 * Y - 245 * sp.pi ** 6)) == 0)
# general leading metallic coefficient (3 lam - 5)/(5 (lam+1)) and Hall coefficient 3 (lam - 1/2)^2/((lam+1)^2 pi^2)
for lv in (0, 1, 2):
    s_p, L_p = metal[lv][0], metal[lv][1]
    c = sp.limit((L_p - sp.pi ** 2 / 3) / s_p ** 2, x, sp.oo)
    ok(f"lam={lv}: leading metallic coefficient (3 lam-5)/(5(lam+1))", sp.simplify(c - sp.Rational(3 * lv - 5, 5 * (lv + 1))) == 0)
for lv in (0, 1, 2):
    etav = mp.mpf(400)
    lvm = mp.mpf(lv)
    rH = (mp.gamma(2 * lvm + mp.mpf(3) / 2) * mp.gamma(mp.mpf(5) / 2) / mp.gamma(lvm + 2) ** 2
          * Fc(2 * lvm - mp.mpf(1) / 2, etav) * Fc(mp.mpf(1) / 2, etav) / Fc(lvm, etav) ** 2)
    s_ex = quantities(lv, etav)[2]
    c = (rH - 1) / s_ex ** 2
    ok(f"lam={lv}: r_H = 1 + 3 (lam-1/2)^2 s^2/((lam+1)^2 pi^2) + O(s^4)  (asymptotic only)",
       abs(c - 3 * (lvm - mp.mpf(1) / 2) ** 2 / ((lvm + 1) ** 2 * mp.pi ** 2)) < 1e-3, f"coef={mp.nstr(c, 10)}")

print(f"\nALL {len(PASSED)} CHECKS PASSED")
