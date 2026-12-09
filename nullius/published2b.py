"""Exact references for a second batch of published approximations (batch 2b), as Arb enclosures for
certify.prove_ratio, with the written lemmas that cover the parts of each range running to 0 or to infinity.

Each exact reference takes an env {input: ball or jet} (see certify.prove_ratio) and returns a ball or jet that
contains the exact value for every point of the ball. Nothing is fitted or sampled.

  - linear water waves: kh, the root of kh tanh(kh) = k0h            (Fenton-McKee 1990, Hunt 1979, Guo 2002)
    (interval Newton, which also proves the root unique)
  - Sersic b_n, the root of P(2n, b) = 1/2                           (Ciotti-Bertin 1999, Capaccioli 1989,
    (regularized lower incomplete gamma; the derivative in n          MacArthur et al. 2003)
    by a series with a proven tail)
  - Henry's function, F = 1 - e^x (5 E7(x) - 2 E5(x))               (Ohshima 1994)
  - the logarithmic mean (LMTD), in t = ln(dT1/dT2)/2                (Underwood 1970, Paterson 1984, Chen 1987)
"""
from __future__ import annotations

import math

import mpmath as mp
from flint import acb, arb

from .certify import D1, _mono, root, smooth


def _n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def _ball(z) -> acb:
    return z.v if isinstance(z, D1) else acb(z)


def _lo_hi(z) -> tuple[float, float]:
    b = _ball(z).real
    return float(b.lower()), float(b.upper())


def _up(x) -> float:
    return float(arb(x).upper())


def _ratio_errors(r_lo: arb, r_hi: arb) -> dict:
    """Given R = approx/exact in [r_lo, r_hi] (R > 0), proven bounds of |R - 1| and of |1/R - 1|."""
    k = max(abs(r_lo - 1).upper(), abs(r_hi - 1).upper())
    w = max(abs(1 / r_lo - 1).upper(), abs(1 / r_hi - 1).upper())
    return {"ratio": float(arb(k).upper()), "inverse_ratio": float(arb(w).upper())}


# ============================================================================ 1. linear water-wave dispersion
#
# y = k0 h = omega^2 h/g, x = kh. Exact: x tanh x = y (a unique positive root: x tanh x increases from 0 to oo).
# The wavelength L = 2 pi/k, so L_approx/L_exact - 1 = x/x_approx - 1 (the error "on L"), and the error "on k" (or
# on kh) is x_approx/x - 1.

def _kh_float(y: float) -> float:
    """The root of x tanh x = y in floats (a starting guess only)."""
    if y <= 0:
        return 0.0
    x = max(math.sqrt(y), y) if y < 1 else y + 0.5 * math.exp(-2 * y) * y
    x = max(x, math.sqrt(y))
    for _ in range(60):
        t = math.tanh(x)
        f = x * t - y
        d = t + x * (1 - t * t)
        nx = x - f / d
        if nx <= 0:
            nx = x / 2
        if abs(nx - x) <= 1e-16 * x:
            x = nx
            break
        x = nx
    return x


def _disp_F(x, y):
    return x * x.tanh() - y


def _disp_Fx(x, y):
    t = x.tanh()
    return t + x * (1 - t * t)


def _disp_Fy(x, y):
    return acb(-1)


def _disp_start(Y):
    lo, hi = _lo_hi(Y)
    a, b = _kh_float(max(lo, 0.0)), _kh_float(hi)
    pad = 0.25 * (b - a) + 1e-12 * b + 1e-300
    return max(a - pad, 0.5 * a), b + pad


def kh_exact(env):
    """kh, the root of kh tanh kh = k0h (env['y'] = k0h), by interval Newton (root and uniqueness proven; kh
    increases with k0h, so the float roots at the ball's ends give a starting interval that interval Newton
    either proves or refuses)."""
    return root(_disp_F, _disp_Fx, _disp_Fy, env["y"], _disp_start)


def fenton_mckee(env):
    """Fenton and McKee 1990, Eq. 21: L = L0 [tanh((k0 h)^(3/4))]^(2/3), i.e. kh = k0h [coth((k0h)^(3/4))]^(2/3)."""
    y = env["y"]
    return y / (y ** _n("0.75")).tanh() ** (acb(2) / 3)


HUNT6 = ("0.6666666667", "0.3555555556", "0.1608465608", "0.0632098765", "0.0217540484", "0.0065407983")
HUNT5 = ("0.6522", "0.4622", "0", "0.0864", "0.0675")         # the '5th order' form as reprinted by Yamaguchi-Nonaka


def _poly1(y, coefs):
    """1 + sum_n c_n y^n (Horner)."""
    s = acb(0)
    for c in reversed(coefs):
        s = (s + _n(c)) * y
    return 1 + s


def hunt(coefs=HUNT6):
    """Hunt 1979: (kh)^2 = y^2 + y/(1 + sum d_n y^n), y = k0h."""
    def f(env):
        y = env["y"]
        return (y * y + y / _poly1(y, coefs)).sqrt()
    return f


def guo(m: str = "2.4908"):
    """Guo 2002 (as reprinted by Yamaguchi and Nonaka 2007, Eq. 23): kh = y (1 - exp(-y^(m/2)))^(-1/m), y = k0h."""
    def f(env):
        y = env["y"]
        M = _n(m)
        return y * (1 - (-(y ** (M / 2))).exp()) ** (-1 / M)
    return f


def inverse(f):
    """1/f: the approximation of L/(2 pi h) from one of kh."""
    return lambda env: 1 / f(env)


def _exact_small(d: arb):
    """x/sqrt(y) for 0 < y <= d < 3: x^2 = y (x coth x) and 1 <= x coth x <= 1 + x^2/3 (the series of x cosh x
    and (1 + x^2/3) sinh x agree to x^3 and then the second dominates term by term), so
    1 <= x^2/y <= 1/(1 - y/3)."""
    return arb(1), 1 / (1 - d / 3).sqrt()


def _exact_large(Y: arb):
    """x/y for y >= Y: x = y coth x with x > y (tanh < 1), so 1 <= x/y <= coth Y."""
    return arb(1), 1 / Y.tanh()


def _approx_small(kind: str, d: arb, extra=None):
    """Bounds of x_approx/sqrt(y) for 0 < y <= d."""
    if kind == "fm":            # (t coth t)^(2/3), t = y^(3/4): 1 <= t coth t <= 1 + t^2/3
        return arb(1), (1 + d ** arb(1.5) / 3) ** (arb(2) / 3)
    if kind == "hunt":          # x^2/y = y + 1/D(y), D = 1 + sum d_n y^n increasing (all d_n >= 0)
        D = 1 + sum(arb(c) * d ** (i + 1) for i, c in enumerate(extra))
        return (1 / D).sqrt(), (1 + d).sqrt()
    if kind == "guo":           # (s/(1 - e^-s))^(1/m), s = y^(m/2): 1 <= s/(1 - e^-s) <= 1 + s
        m = arb(extra)
        return arb(1), (1 + d ** (m / 2)) ** (1 / m)
    raise ValueError(kind)


def _approx_large(kind: str, Y: arb, extra=None):
    """Bounds of x_approx/y for y >= Y."""
    if kind == "fm":            # coth(y^(3/4))^(2/3), decreasing to 1
        return arb(1), (1 / (Y ** arb(0.75)).tanh()) ** (arb(2) / 3)
    if kind == "hunt":          # (x/y)^2 = 1 + 1/(y D(y)), decreasing to 1
        D = 1 + sum(arb(c) * Y ** (i + 1) for i, c in enumerate(extra))
        return arb(1), (1 + 1 / (Y * D)).sqrt()
    if kind == "guo":           # (1 - exp(-y^(m/2)))^(-1/m), decreasing to 1
        m = arb(extra)
        return arb(1), (1 - (-(Y ** (m / 2))).exp()) ** (-1 / m)
    raise ValueError(kind)


def dispersion_end_lemmas(kind: str, extra=None, delta: float = 1e-10, Y: float = 30.0) -> dict:
    """Proven bounds of the error (on k and on L) for 0 < k0h <= delta and for k0h >= Y. With R = x_approx/x:
    R lies in [A_lo/E_hi, A_hi/E_lo], A and E the bounds of x_approx and x divided by the same power of y."""
    d, Yb = arb(repr(delta)), arb(repr(Y))
    a_lo, a_hi = _approx_small(kind, d, extra)
    e_lo, e_hi = _exact_small(d)
    small = _ratio_errors(a_lo / e_hi, a_hi / e_lo)
    a_lo, a_hi = _approx_large(kind, Yb, extra)
    e_lo, e_hi = _exact_large(Yb)
    large = _ratio_errors(a_lo / e_hi, a_hi / e_lo)
    return {"small": {"range": f"0 < k0h <= {delta:g}", "on_k": small["ratio"], "on_L": small["inverse_ratio"]},
            "large": {"range": f"k0h >= {Y:g}", "on_k": large["ratio"], "on_L": large["inverse_ratio"]}}


# ============================================================================ 2. Sersic b_n
#
# b(n) is the median of the Gamma(2n, 1) distribution: P(2n, b) = 1/2, P the regularized lower incomplete gamma.

def _P_point(a: acb, b: acb) -> acb:
    """P(a, b) = 1 - Q(a, b) (Arb's regularized upper incomplete gamma; its lower one returns no enclosure for some
    large non-integer a)."""
    return 1 - b.gamma_upper(a, regularized=1)


def _P(a: acb, b: acb) -> acb:
    """P(a, b) over balls: increasing in b, decreasing in a (Gamma(a) is stochastically increasing in a), so the
    corners enclose it on a wide box (Arb's own enclosure of a wide ball is loose)."""
    ar, br = a.real, b.real
    if ar.rad() == 0 and br.rad() == 0:
        return _P_point(a, b)
    lo = _P_point(acb(ar.upper()), acb(br.lower()))
    hi = _P_point(acb(ar.lower()), acb(br.upper()))
    return acb(lo.real.union(hi.real))


def _P_b(a: acb, b: acb) -> acb:
    """dP/db = b^(a-1) e^(-b)/Gamma(a)."""
    return ((a - 1) * b.log() - b).exp() * a.rgamma()


def _P_a(a: acb, b: acb) -> acb:
    """dP/da, on balls, from P(a, b) = e^-b b^a sum_k b^k/Gamma(a+k+1):
        dP/da = e^-b b^a sum_k u_k (ln b - psi(a+k+1)),  u_k = b^k/Gamma(a+k+1).
    The terms are summed until a+K+1 >= 2b (so u_(k+1)/u_k <= 1/2 from there on); the rest is at most
    u_K (2C + 2), C = |ln b| + ln(a+K+1) + 1, using |psi(x)| <= ln x + 1 for x >= 1 (ln x - 1/x < psi(x) < ln x)
    and ln(x + j) <= ln x + j."""
    if not (a.real > 0 and b.real > 0):
        raise ValueError("dP/da here needs a, b > 0")
    lb = b.log()
    u = ((a * lb) - b).exp() * (a + 1).rgamma()          # e^-b b^a/Gamma(a+1)
    psi = (a + 1).digamma()
    s = acb(0)
    k = 0
    bhi = arb(b.real.upper())
    while True:
        x = a + k + 1
        if k >= 2 and x.real.lower() >= 2 * bhi and x.real.lower() >= 1:
            C = abs(lb.real).upper() + x.real.log().upper() + 1
            T = arb(abs(u.real).upper()) * (2 * arb(C) + 2)
            if T < arb(2) ** -100 * arb(abs(s.real).upper()) or T < arb(2) ** -200:
                return s + acb(arb(0, 1) * T)
        s += u * (lb - psi)
        u = u * b / x
        psi = psi + 1 / x
        k += 1
        if k > 200000:
            raise ValueError("dP/da: too many terms")


def _sersic_F(z, n):
    return _P(2 * n, z) - acb(1) / 2


def _sersic_Fz(z, n):
    return _P_b(2 * n, z)


def _sersic_Fn(z, n):
    return 2 * _P_a(2 * n, z)


def _b_float(n: float) -> float:
    """The root of P(2n, b) = 1/2 by Newton's method on Arb midpoints (a starting guess only)."""
    a = acb(arb(repr(2 * n)))
    af = 2 * n
    b = af - 1 / 3 + 0.0197 / af if af > 1.5 else math.exp(-0.5772156649) * 2 ** (-1 / af) * (1 + af)
    b = max(b, 1e-300)
    for _ in range(100):
        B = acb(arb(repr(b)))
        f = float((_P_point(a, B) - acb(1) / 2).real.mid())
        d = float(_P_b(a, B).real.mid())
        nb = b - f / d if d > 0 else b / 4
        if nb <= 0:
            nb = b / 4
        if abs(nb - b) <= 1e-15 * b:
            return nb
        b = nb
    return b


def _sersic_start(N):
    lo, hi = _lo_hi(N)
    a, b = _b_float(lo), _b_float(hi)       # b increases with n (the median of Gamma(a) increases with a)
    pad = 0.25 * (b - a) + 1e-12 * b
    return max(a - pad, 0.5 * a), b + pad


def _b_at(x: arb) -> arb:
    """b at the exact point n = x, by interval Newton (unique root: P increases in b)."""
    return _ball(root(_sersic_F, _sersic_Fz, _sersic_Fn, acb(x), _sersic_start)).real


def _bprime_at(x: arb, z: arb) -> arb:
    """db/dn at the exact point n = x, with z the enclosure of b(x): the implicit-function derivative
    -(dF/dn)/(dF/db), F = P(2n, b) - 1/2."""
    n, b = acb(x), acb(z)
    return (-_sersic_Fn(b, n) / _sersic_Fz(b, n)).real


def sersic_b(env):
    """b_n (env['n']): the root of P(2n, b) = 1/2.

    b(n) = m(2n), m(a) the median of Gamma(a). m is convex (Berg and Pedersen, Ark. Mat. 46 (2008) 1-6), positive,
    and m(0+) = 0, so m' >= m(a)/a > 0 and m' increases: both b and db/dn increase with n. On a ball of n they are
    therefore enclosed by their values at the ball's two ends, each a point root proven by interval Newton (this
    avoids the dependency loss of ball arithmetic over a wide box). On a jet the derivative is enclosed the same way."""
    N, n1 = (env["n"].v, env["n"].d) if isinstance(env["n"], D1) else (acb(env["n"]), None)
    lo, hi = arb(N.real.lower()), arb(N.real.upper())
    if not lo > 0:
        raise ValueError("b_n here needs n > 0")
    z_lo = _b_at(lo)
    z_hi = z_lo if hi == lo else _b_at(hi)
    Z = acb(z_lo.union(z_hi))
    if n1 is None:
        return Z
    d_lo = _bprime_at(lo, z_lo)
    d_hi = d_lo if hi == lo else _bprime_at(hi, z_hi)
    return D1(Z, acb(d_lo.union(d_hi)) * n1)


CB = ("4/405", "46/25515", "131/1148175", "-2194697/30690717750")


# The same series with the n^-3 and n^-4 coefficients of Choi 1994 (as corrected by Lyon 2021: the median of
# Gamma(a) is a - 1/3 + 8/(405 a) + 184/(25515 a^2) + 2248/(3444525 a^3) - 19006408/(15345358875 a^4) + ...),
# rewritten with a = 2n. For comparison only.
CHOI = ("4/405", "46/25515", "281/3444525", "-19006408/245525742000")


def ciotti_bertin(terms: int = 4, coefs=CB):
    """Ciotti and Bertin 1999, Eq. 18: b ~ 2n - 1/3 + 4/(405 n) + 46/(25515 n^2) + 131/(1148175 n^3)
    - 2194697/(30690717750 n^4), with the first `terms` of the four corrections."""
    def f(env):
        n = env["n"]
        s = 2 * n - acb(1) / 3
        for i, c in enumerate(coefs[:terms]):
            p, q = c.split("/")
            s = s + acb(int(p)) / acb(int(q)) / n ** (i + 1)
        return s
    return f


def capaccioli(env):
    """Capaccioli 1989 (as quoted by Graham and Driver 2005): b ~ 1.9992 n - 0.3271."""
    return _n("1.9992") * env["n"] - _n("0.3271")


MACARTHUR = ("0.01945", "-0.8902", "10.95", "-19.67", "13.43")


def macarthur(env):
    """MacArthur, Courteau and Holtzman 2003, Eq. A2: b ~ sum a_i n^i for n <= 0.36."""
    n = env["n"]
    s = acb(0)
    for c in reversed(MACARTHUR):
        s = s * n + _n(c)
    return s


def sersic_large_n_lemma(N: float, terms: int = 4, coefs=CB) -> dict:
    """A proven bound of |b_CB/b - 1| for every n >= N.

    g(a) = m(a) - a + 1/3, m(a) the median of Gamma(a), is convex (m is convex: Berg and Pedersen, Ark. Mat. 46
    (2008) 1-6) and tends to 0 as a -> oo (m(a) = a - 1/3 + 8/(405 a) + O(a^-2): Choi, Proc. AMS 121 (1994)
    245-251). A convex function with limit 0 at infinity is non-increasing (a positive slope anywhere would persist
    and send it to +oo) and so non-negative. Hence for n >= N, with a = 2n:
        0 <= b(n) - (2n - 1/3) <= g_N := b(N) - (2N - 1/3),  g_N enclosed here by interval Newton.
    The expansion's correction c(n) = b_CB(n) - (2n - 1/3) lies, for n >= N, in [c_lo, c_hi] with c_lo the most
    negative of its negative terms at N and c_hi the sum of its positive terms at N. So |b_CB - b| <= max(g_N - c_lo,
    c_hi) and b >= 2N - 1/3."""
    Nb = arb(repr(N))
    bN = _ball(sersic_b({"n": acb(Nb)})).real
    g = arb((bN - (2 * Nb - arb(1) / 3)).upper())
    pos, neg = arb(0), arb(0)
    for i, c in enumerate(coefs[:terms]):
        p, q = c.split("/")
        t = arb(int(p)) / arb(int(q)) / Nb ** (i + 1)
        if int(p) > 0:
            pos += t
        else:
            neg += t
    worst = arb(max((g - neg).upper(), pos.upper()))
    rel = worst / (2 * Nb - arb(1) / 3)
    return {"range": f"n >= {N:g}", "bound": _up(rel), "g_N": _up(g)}


# ============================================================================ 3. Henry's function
#
# F(x) = f(ka)/f(oo) with f(oo) = 3/2 (Smoluchowski) and f(0) = 1 (Hueckel): F runs from 2/3 to 1.
#     F(x) = 1 - e^x (5 E7(x) - 2 E5(x))      (Henry 1931; e.g. Vinogradova and Silkina 2023, Eq. 13)
# G_n(x) = e^x E_n(x) = integral_1^oo exp(-x (t - 1)) t^-n dt is positive and decreasing in x, and
# G_n' = G_n - G_(n-1).

def _G_point(n: int, x: acb) -> acb:
    return x.exp() * x.expint(n)


def _G_ball(n: int):
    return lambda x: _mono(lambda w: _G_point(n, w), acb(x))


def _G(n: int):
    return smooth(_G_ball(n), lambda x: _G_ball(n)(x) - _G_ball(n - 1)(x))


G5, G7 = _G(5), _G(7)


def henry_exact(env):
    """F(ka) = 1 - e^ka (5 E7(ka) - 2 E5(ka)), Henry's function divided by 3/2 (from 2/3 at 0 to 1 at oo)."""
    x = env["x"]
    return 1 - 5 * G7(x) + 2 * G5(x)


def ohshima(env, c: str = "2.5", e: str = "2"):
    """Ohshima 1994: f(ka) = 1 + 1/(2 (1 + 2.5/(ka (1 + 2 exp(-ka))))^3), divided by 3/2 like F."""
    x = env["x"]
    return (1 + 1 / (2 * (1 + _n(c) / (x * (1 + _n(e) * (-x).exp()))) ** 3)) * 2 / 3


def henry_small_lemma(delta: float) -> float:
    """|Ohshima/F - 1| for 0 < x <= delta. E_n' = -E_(n-1) with 0 <= E_(n-1) <= 1/(n-2) for n >= 3, so
    E_n(x) is in [1/(n-1) - x/(n-2), 1/(n-1)], and 5 E7 - 2 E5 is in [1/3 - x, 1/3 + 2x/3]; with 1 <= e^x <= e^delta,
    F is in [1 - e^delta (1/3 + 2 delta/3), 2/3 + delta]. Ohshima's value (times 3/2) is
    1 + 1/(2 (1 + 2.5/(x (1 + 2 e^-x)))^3), in [1, 1 + 1/(2 (1 + 2.5/(3 delta))^3)]."""
    d = arb(repr(delta))
    F_lo, F_hi = 1 - d.exp() * (arb(1) / 3 + 2 * d / 3), arb(2) / 3 + d
    O_lo, O_hi = arb(2) / 3, (1 + 1 / (2 * (1 + arb("2.5") / (3 * d)) ** 3)) * 2 / 3
    return _ratio_errors(O_lo / F_hi, O_hi / F_lo)["ratio"]


def henry_large_lemma(R: float, pieces: int = 2000) -> float:
    """|Ohshima/F - 1| for x >= R. DLMF 8.19.21: 1/(x + n) < e^x E_n(x) <= 1/(x + n - 1) (x > 0), so with s = 1/x:
    F is in [1 - 5s/(1 + 6s) + 2s/(1 + 5s), 1 - 5s/(1 + 7s) + 2s/(1 + 4s)], and Ohshima's F-value is
    (2/3)(1 + 1/(2 (1 + 2.5 s/(1 + 2E))^3)) with E = e^-x in [0, e^-R]. Evaluated in ball arithmetic over s in
    [0, 1/R], split into pieces."""
    top = 1 / arb(repr(R))
    E = arb(0).union(arb((-arb(repr(R))).exp().upper()))
    worst = arb(0)
    for i in range(pieces):
        s = (top * i / pieces).union(top * (i + 1) / pieces)
        F_lo = 1 - 5 * s / (1 + 6 * s) + 2 * s / (1 + 5 * s)
        F_hi = 1 - 5 * s / (1 + 7 * s) + 2 * s / (1 + 4 * s)
        O = (1 + 1 / (2 * (1 + arb("2.5") * s / (1 + 2 * E)) ** 3)) * 2 / 3
        F = arb(F_lo.lower()).union(arb(F_hi.upper()))
        worst = arb(max(worst.upper(), abs(O / F - 1).upper()))
    return _up(worst)


# ============================================================================ 4. logarithmic mean temperature difference
#
# With r = dT1/dT2 = e^(2t) (t >= 0 by symmetry) and everything divided by the geometric mean sqrt(dT1 dT2):
#   exact  LMTD/G      = sinh t/t
#   Paterson 1984      = 2/3 + cosh(t)/3                (2/3 geometric + 1/3 arithmetic mean)
#   Underwood 1970     = cosh(t/3)^3                    (power mean of order 1/3)
#   Chen 1987          = cosh(t)^(1/3)                  (G^(2/3) A^(1/3))

def lmtd_exact(env):
    t = env["t"]
    return t.sinh() / t


def paterson(env):
    return acb(2) / 3 + env["t"].cosh() / 3


def underwood(env):
    return (env["t"] / 3).cosh() ** 3


def chen(env):
    return env["t"].cosh() ** (acb(1) / 3)


def power_mean(p: str):
    """[(dT1^p + dT2^p)/2]^(1/p) over the geometric mean: cosh(p t)^(1/p). p = 1/3 is Underwood's; Chen 1987's
    'Underwood-Chen' form has p = 0.3275."""
    def f(env):
        P = _n(p)
        return (P * env["t"]).cosh() ** (1 / P)
    return f


def lmtd_small_lemma(tau: float) -> dict:
    """For 0 <= t <= tau each of sinh t/t, 2/3 + cosh t/3, cosh^3(t/3), cosh^(1/3) t is increasing (each is a power
    series in t^2 with positive coefficients, or a positive power of one) and equals 1 at t = 0, so their ratio lies
    in [1/E(tau), A(tau)]."""
    t = arb(repr(tau))
    E = t.sinh() / t
    out = {}
    p = arb("0.3275")
    for name, A in (("paterson", 2 / arb(3) + t.cosh() / 3), ("underwood", (t / 3).cosh() ** 3),
                    ("chen", t.cosh() ** (1 / arb(3))), ("underwood_chen", (p * t).cosh() ** (1 / p))):
        out[name] = _ratio_errors(1 / E, A)["ratio"]
    return out


def t_of_r(r: float) -> float:
    return math.log(r) / 2
