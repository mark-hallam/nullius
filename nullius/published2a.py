"""Exact references for a second batch of published approximations, as Arb enclosures for certify.prove_ratio.

Each function takes an env {input: ball or jet} (see certify.prove_ratio) and returns a ball or jet that contains the
exact value for every point of the ball. Nothing is fitted or sampled: every enclosure is a theorem of ball
arithmetic plus the lemma written beside it.

  - the odd tanh/n^5 series S(a) = sum_(n odd) tanh(n pi/(2a))/n^5, enclosed on any a in [0, 1] (a = 0 included)
      * laminar friction in rectangular ducts, fRe          (Shah and London 1978 polynomial)
      * Saint-Venant torsion constant of a rectangle         (Roark: K = a b^3 [16/3 - 3.36 (b/a)(1 - b^4/(12 a^4))])
  - complete elliptic integrals through Gauss's 2F1, each enclosed by its end values (all are monotone on z < 1)
      * Schottky-Nordheim barrier function v(f)              (Forbes 2006: v ~ 1 - f + (f/6) ln f)
      * Nagaoka's coefficient of a current sheet, and through it
          - single-layer coil inductance                     (Wheeler 1928: L = r^2 N^2/(9 r + 10 l))
          - magnetometric demagnetizing factor of a cylinder (Sato and Ishii 1989)
      * Hertz elliptical contact: ellipticity and integrals (Brewe and Hamrock 1977 fits; Hamrock and Brewe 1983)
"""
from __future__ import annotations

from flint import acb, arb

from .certify import D1, _mono, smooth


def _n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def _ball(z) -> acb:
    return z.v if isinstance(z, D1) else acb(z)


def sq(z):
    """z^2 on a real ball (or jet) with the square's true range, never below 0 (Arb's x*x of a ball across 0 is not)."""
    if isinstance(z, D1):
        return D1(sq(z.v), 2 * z.v * z.d)
    x = acb(z).real
    a, b = abs(arb(x.lower())), abs(arb(x.upper()))
    top = a.max(b)
    bot = arb(0) if x.contains(0) else a.min(b)
    return acb((bot * bot).union(top * top))


def _q(p: int, q: int = 1) -> acb:
    return acb(arb(p) / q)                                  # exact for the small rationals used here


# ----------------------------------------------------------------------------- Gauss 2F1 and elliptic integrals

def hyp2f1(a: acb, b: acb, c: acb):
    """z -> 2F1(a, b; c; z) on real balls z < 1 (and on jets). Every 2F1 used here has c > b > 0 (after swapping a and
    b), so Euler's integral 2F1 = C integral_0^1 t^(b-1) (1-t)^(c-b-1) (1 - z t)^(-a) dt, C > 0, shows it is monotone
    in z on (-inf, 1): its two end values enclose it on a ball. The derivative (ab/c) 2F1(a+1, b+1; c+1; z) is of the
    same kind (c + 1 > b + 1 > 0), so it is enclosed the same way."""
    def ends(z, a, b, c):
        z = acb(z)
        if not z.real.upper() < 1:
            raise ValueError("2F1 is enclosed here only left of z = 1")
        return _mono(lambda w: w.hypgeom_2f1(a, b, c), z)
    d1 = a * b / c
    return smooth(lambda z: ends(z, a, b, c), lambda z: d1 * ends(z, a + 1, b + 1, c + 1))


_HALF, _3HALF = _q(1, 2), _q(3, 2)
F_K = hyp2f1(_HALF, _HALF, acb(1))                          # K(m) = (pi/2) 2F1(1/2, 1/2; 1; m)
F_E = hyp2f1(-_HALF, _HALF, acb(1))                         # E(m) = (pi/2) 2F1(-1/2, 1/2; 1; m)
F32 = hyp2f1(_HALF, _3HALF, acb(2))                         # K - E = (pi m/4) 2F1(1/2, 3/2; 2; m)
F12 = hyp2f1(_HALF, _HALF, acb(2))                          # E - (1-m) K = (pi m/4) 2F1(1/2, 1/2; 2; m)
F11 = hyp2f1(acb(1), acb(1), acb(2))                        # -ln(1-x)/x = 2F1(1, 1; 2; x)


def _pi():
    return acb(arb.pi())


def ellip_k(m):
    """K(m), the complete elliptic integral of the first kind, parameter m = k^2 < 1."""
    return _pi() / 2 * F_K(m)


def ellip_e(m):
    """E(m), the complete elliptic integral of the second kind, parameter m = k^2 < 1."""
    return _pi() / 2 * F_E(m)


# ----------------------------------------------------------------------------- the odd tanh/n^5 series

TANH_TERMS = 41                                              # odd n up to this are taken one by one


def _S_point(a: arb, deriv: bool) -> arb:
    """At a point a in (0, 1]: S(a) (deriv False) or |S'(a)| (deriv True), each as a proven ball.
    S(a) = S0 - sum_(n odd) r_n(a), r_n = (1 - tanh(n pi/(2a)))/n^5 = 2/(n^5 (exp(n pi/a) + 1)), S0 = (31/32) zeta(5).
    |S'(a)| = sum_(n odd) g_n(a), g_n = (pi/(2 a^2)) sech^2(n pi/(2a))/n^4.
    Tail (n > TANH_TERMS): r_n <= 2 exp(-n pi/a)/n^5 and g_n <= (2 pi/a^2) exp(-n pi/a)/n^4, both geometric in n with
    ratio exp(-2 pi/a), so the tail is at most its first term over 1 - exp(-2 pi/a)."""
    if a == 0:
        return arb(0) if deriv else (1 - arb(2) ** -5) * arb(5).zeta()
    pi = arb.pi()
    q = (-2 * pi / a).exp()
    N = TANH_TERMS + 2
    if deriv:
        s = arb(0)
        for n in range(1, TANH_TERMS + 1, 2):
            s += (pi / (2 * a * a)) / (n * pi / (2 * a)).cosh() ** 2 / n ** 4
        tail = (2 * pi / (a * a)) * (-N * pi / a).exp() / N ** 4 / (1 - q)
        return s + tail / 2 + arb(0, 1) * (tail / 2)                    # s + [0, tail]
    s = (1 - arb(2) ** -5) * arb(5).zeta()
    for n in range(1, TANH_TERMS + 1, 2):
        s -= 2 / (n ** 5 * ((n * pi / a).exp() + 1))
    tail = 2 * (-N * pi / a).exp() / N ** 5 / (1 - q)
    return s - tail / 2 + arb(0, 1) * (tail / 2)                        # s - [0, tail]


def _unit_range(lo: arb, hi: arb) -> tuple[arb, arb]:
    """The part of [lo, hi] inside the domain [0, 1] of the series (a ball's rounding may reach a hair outside: the
    inputs themselves are in [0, 1], so only that part needs enclosing). The lemmas below hold up to a = 1.0001."""
    if not (lo >= arb("-1e-6") and hi <= arb("1.0001")):
        raise ValueError("the tanh series is enclosed here only for 0 <= a <= 1")
    return (arb(0) if lo < 0 else lo), (arb(1) if hi > 1 else hi)


def _S_ball(a: acb) -> acb:
    """S over a real ball a in [0, 1]. Lemma (monotonicity): every r_n increases with a, so S decreases, and
    S -> S0 as a -> 0+ (each r_n <= 2 exp(-pi/a) -> 0). So S over [lo, hi] lies between S(hi) and S(lo), S(0) := S0."""
    x = acb(a).real
    lo, hi = arb(x.lower()), arb(x.upper())
    lo, hi = _unit_range(lo, hi)
    return acb(_S_point(lo, False).union(_S_point(hi, False)))


def _dS_ball(a: acb) -> acb:
    """S'(a) over a real ball in [0, 1]. Lemma: g_n(a) = (pi/(2 a^2)) sech^2(c/a)/n^4 with c = n pi/2 >= pi/2;
    in u = 1/a >= 1 (up to 1/1.0001 still), d/du [u^2 sech^2(c u)] = 2 u sech^2(c u)(1 - c u tanh(c u)) < 0 because c u tanh(c u) >=
    (pi/2) tanh(pi/2) = 1.44... > 1: so each g_n increases with a, and g_n -> 0 as a -> 0+. Hence |S'| over [lo, hi] lies
    between |S'(lo)| and |S'(hi)|, and S' = -|S'|."""
    x = acb(a).real
    lo, hi = arb(x.lower()), arb(x.upper())
    lo, hi = _unit_range(lo, hi)
    return -acb(_S_point(lo, True).union(_S_point(hi, True)))


odd_tanh_sum = smooth(_S_ball, _dS_ball)


# ----------------------------------------------------------------------------- 1. Shah-London rectangular duct

SHAH_LONDON = ("1.3553", "1.9467", "1.7012", "0.9564", "0.2537")


def duct_fre(env):
    """Exact fRe (Fanning friction factor times Reynolds number on the hydraulic diameter) for fully developed
    laminar flow in a rectangular duct of aspect ratio a = short side/long side in [0, 1]:
    fRe = 24/((1 + a)^2 (1 - (192 a/pi^5) S(a))) (Shah and London 1978, eq. for the series solution)."""
    a = env["a"]
    return 24 / ((1 + a) ** 2 * (1 - 192 * a / _pi() ** 5 * odd_tanh_sum(a)))


def shah_london(env, coefs=SHAH_LONDON):
    """fRe ~ 24 (1 - 1.3553 a + 1.9467 a^2 - 1.7012 a^3 + 0.9564 a^4 - 0.2537 a^5)."""
    a = env["a"]
    c = [_n(s) for s in coefs]
    p = 1 - a * (c[0] - a * (c[1] - a * (c[2] - a * (c[3] - a * c[4]))))
    return 24 * p


# ----------------------------------------------------------------------------- 2. torsion of a rectangle

def torsion_k1(env):
    """Exact k1 in J = k1 (2a)(2b)^3 for a rectangle with half-sides a >= b, beta = b/a in [0, 1] (Saint-Venant,
    Timoshenko and Goodier): k1 = (1/3)(1 - (192 beta/pi^5) S(beta))."""
    b = env["beta"]
    return (1 - 192 * b / _pi() ** 5 * odd_tanh_sum(b)) / 3


def roark_k1(env, c="0.21"):
    """Roark: K = a b^3 [16/3 - 3.36 beta (1 - beta^4/12)], i.e. k1 = K/(16 a b^3) = 1/3 - 0.21 beta (1 - beta^4/12)."""
    b = env["beta"]
    return _q(1, 3) - _n(c) * b * (1 - b ** 4 / 12)


# ----------------------------------------------------------------------------- 3. Forbes: Schottky-Nordheim v(f)

def _sn_parts(f):
    """y = sqrt f, m = (1 - y)/(1 + y) and D = K(m) - pi 2F1(1/2, 3/2; 2; m)/(4 (1 + y)). With K - E = (pi m/4) F32
    the exact v = sqrt(1 + y) (E(m) - y K(m)) is v = sqrt(1 + y) (1 - y) D: nothing cancels at f = 1, where m = 0."""
    y = f.sqrt()
    m = (1 - y) / (1 + y)
    D = ellip_k(m) - _pi() * F32(m) / (4 * (1 + y))
    return y, D


def sn_v(env):
    """The Schottky-Nordheim barrier function v(f) = sqrt(1 + y) [E(m) - y K(m)], y = sqrt f, m = (1 - y)/(1 + y)."""
    f = env["f"]
    y, D = _sn_parts(f)
    return (1 + y).sqrt() * (1 - y) * D


def forbes_v(env):
    """Forbes 2006: v(f) ~ 1 - f + (f/6) ln f (as printed with f = y^2: 1 - y^2 + (1/3) y^2 ln y)."""
    f = env["f"]
    return 1 - f + f / 6 * f.log()


def forbes_rel_error(env, c6=6):
    """h = forbes/v - 1, written without 0/0 at f = 1: 1 - f + (f/6) ln f = (1 - f)(1 - (f/6) 2F1(1, 1; 2; 1 - f))
    and 1 - f = (1 - y)(1 + y), so h = sqrt(1 + y) (1 - (f/6) F11(1 - f))/D - 1."""
    f = env["f"]
    y, D = _sn_parts(f)
    return (1 + y).sqrt() * (1 - f * F11(1 - f) / c6) / D - 1


def forbes_abs_error(env):
    """forbes - v = (1 - y) [(1 + y)(1 - (f/6) F11(1 - f)) - sqrt(1 + y) D]."""
    f = env["f"]
    y, D = _sn_parts(f)
    return (1 - y) * ((1 + y) * (1 - f * F11(1 - f) / 6) - (1 + y).sqrt() * D)


def forbes_small_f(delta: float) -> dict:
    """Proven bounds of the relative and absolute errors for 0 < f <= delta (delta <= 1/e). Lemma: dv/dy =
    -(3/2) y K(m)/sqrt(1 + y) < 0 (from dE/dm = (E - K)/(2m), dK/dm = (E - (1-m) K)/(2 m (1-m)), DLMF 19.4.1), so v
    decreases from v(0) = 1 and v(f) is in [v(delta), 1]; the approximation 1 - f + (f/6) ln f also decreases on
    (0, 1/e) (derivative -1 + (ln f + 1)/6 < 0) from 1, so it is in [approx(delta), 1]. Both lie in [L, 1] with L the
    smaller of the two values at delta: |approx/v - 1| <= max(1 - approx(delta), 1/v(delta) - 1) and
    |approx - v| <= 1 - L."""
    d = arb(repr(delta))
    if not d <= 1 / arb(1).exp():
        raise ValueError("the small-f lemma needs delta <= 1/e")
    v = _ball(sn_v({"f": acb(d)})).real
    ap = 1 - d + d / 6 * d.log()
    rel = arb((1 - ap).upper()).max(arb((1 / v - 1).upper()))
    ab = arb((1 - ap.min(v)).upper())
    return {"relative": float(rel.upper()), "absolute": float(ab.upper())}


# ----------------------------------------------------------------------------- Nagaoka, Wheeler, Sato-Ishii

def nagaoka(x):
    """Nagaoka's coefficient k_N of a cylindrical current sheet of diameter d and length l, x = d/l (a ball or jet,
    x >= 0): L = mu0 N^2 pi r^2 k_N/l. Lorenz's closed form, with m = k^2 = x^2/(1 + x^2), k' = 1/sqrt(1 + x^2):
    k_N = (4/(3 pi k')) [(k'^2/k^2)(K - E) + E - k]; with K - E = (pi m/4) F32 and s = sqrt(1 + x^2):
    k_N = (4 s/(3 pi)) [pi F32(m)/(4 s^2) + E(m) - x/s], finite at x = 0 (k_N = 1, the infinite solenoid)."""
    x2 = sq(x)
    s2 = 1 + x2
    s = s2.sqrt()
    m = 1 - 1 / s2                                          # = x^2/(1 + x^2), with x in one place only
    return 4 * s / (3 * _pi()) * (_pi() * F32(m) / (4 * s2) + ellip_e(m) - x / s)


def nagaoka_short(p):
    """The same k_N written in p = l/d = 1/x, for short coils (p small): with t = sqrt(1 + p^2), m = 1/t^2,
    k_N = (4 t/(3 pi p)) [pi p^2 F32(m)/(4 t^2) + E(m) - 1/t]."""
    p2 = sq(p)
    t2 = 1 + p2
    t = t2.sqrt()
    m = 1 / t2
    return 4 * t / (3 * _pi() * p) * (_pi() * p2 * F32(m) / (4 * t2) + ellip_e(m) - 1 / t)


def _wheeler_c() -> acb:
    """mu0 pi in microhenries per inch: 4 pi^2 1e-7 H/m x 0.0254 m/in x 1e6 uH/H = 0.01016 pi^2 (mu0 = 4 pi 1e-7,
    the value of Wheeler's day; the 2019 SI value differs by about 1e-10 relative)."""
    return _n("0.01016") * _pi() ** 2


def solenoid_exact(env):
    """Inductance of a single-layer current sheet in Wheeler's units, divided by N^2 r: L/(N^2 r) in uH per inch,
    as a function of q = r/l: mu0 pi r^2 k_N/l/r = c q k_N(2 q)."""
    q = env["q"]
    return _wheeler_c() * q * nagaoka(2 * q)


def wheeler(env, nine="9", ten="10"):
    """Wheeler 1928: L = r^2 N^2/(9 r + 10 l) uH (inches), divided by N^2 r: q/(9 q + 10), q = r/l."""
    q = env["q"]
    return q / (_n(nine) * q + _n(ten))


def wheeler_rel_error(env, nine="9", ten="10"):
    """wheeler/exact - 1 = 1/((9 q + 10) c k_N(2 q)) - 1: no 0/0 at q = 0."""
    q = env["q"]
    return 1 / ((_n(nine) * q + _n(ten)) * _wheeler_c() * nagaoka(2 * q)) - 1


def wheeler_metric_rel_error(env):
    """The metric form L = r^2 N^2/(23 r + 25 l) uH (cm), as on Wikipedia: c_cm = mu0 pi in uH/cm = 0.004 pi^2."""
    q = env["q"]
    return 1 / ((23 * q + 25) * _n("0.004") * _pi() ** 2 * nagaoka(2 * q)) - 1


def demag_cylinder(env):
    """Exact magnetometric (volume-averaged) demagnetizing factor of a uniformly magnetized cylinder along its axis,
    p = length/diameter: N_m = 1 - k_N. (The B field of uniform M is that of a current sheet K = M; the field energy
    (mu0/2) M^2 V (1 - N_m) equals (1/2) L I^2 with N I/l = M, so 1 - N_m is Nagaoka's coefficient.)"""
    return 1 - nagaoka_short(env["p"])


def sato_ishii(env, four=4):
    """Sato and Ishii 1989, as printed: N = 1/[2 (2 n/sqrt(pi)) + 1], n = length/diameter (the square-rod form
    1/(2 n + 1) with the cylinder's equal-area side)."""
    p = env["p"]
    return 1 / (four * p / _pi().sqrt() + 1)


def demag_small_p(delta: float, four=4) -> float:
    """A proven bound of |sato_ishii/N_m - 1| for 0 < p <= delta. Lemma: N_m(p) = 2 integral_0^oo (J1(s)^2/s)
    g(2 p s) ds with g(y) = (1 - exp(-y))/y (the energy of the two charged end discs, through
    1/r = integral J0(k rho) exp(-k|z|) dk), and g decreases from g(0) = 1; with 2 integral J1^2/s ds = 1 (DLMF 10.22.57)
    N_m decreases in p and N_m <= 1. So on (0, delta] N_m is in [N_m(delta), 1], the formula in
    [1/(1 + 4 delta/sqrt(pi)), 1], and the ratio in [1/(1 + 4 delta/sqrt(pi)), 1/N_m(delta)]."""
    d = acb(arb(repr(delta)))
    Nm = _ball(demag_cylinder({"p": d})).real
    ap = _ball(sato_ishii({"p": d}, four)).real
    return float(arb((1 - ap).upper()).max(arb((1 / Nm - 1).upper())).upper())


def demag_long_limit(four=4) -> arb:
    """The ratio's limit as p -> oo: N_m ~ 4/(3 pi p) (from the same integral, 2 integral J1^2/s^2 ds = 8/(3 pi)),
    the formula ~ sqrt(pi)/(4 p): the limit is 3 pi^(3/2)/16 - 1 = 4.4061...% (exact; not a bound over p)."""
    return 3 * arb.pi() ** arb(1.5) / (4 * four) - 1


# ----------------------------------------------------------------------------- Hertz elliptical contact

def hertz_alpha(k):
    """Radius ratio alpha = Ry/Rx >= 1 that gives ellipticity k = a/b >= 1 (Hertz): alpha = (k^2 E - K)/(K - E),
    m = 1 - 1/k^2. With E - (1-m) K = (pi m/4) F12 and K - E = (pi m/4) F32: alpha = k^2 F12(m)/F32(m), which is
    1 at k = 1 with nothing cancelling."""
    k2 = sq(k)
    m = 1 - 1 / k2
    return k2 * F12(m) / F32(m)


BREWE_HAMROCK = {"k": ("1.0339", "0.6360"), "E": ("1.0003", "0.5968"), "F": ("1.5277", "0.6023")}
BREWE_HAMROCK_2DP = {"k": ("1.03", "0.64"), "E": ("1.00", "0.60"), "F": ("1.53", "0.60")}


def _fits(alpha, coefs):
    if coefs == "1983":
        q = _pi() / 2 - 1
        return alpha ** (2 / _pi()), 1 + q / alpha, _pi() / 2 + q * alpha.log()
    (k0, k1), (e0, e1), (f0, f1) = coefs["k"], coefs["E"], coefs["F"]
    return _n(k0) * alpha ** _n(k1), _n(e0) + _n(e1) / alpha, _n(f0) + _n(f1) * alpha.log()


def hertz_error(what: str, coefs=BREWE_HAMROCK):
    """A callable for prove_ratio(error=...) with input k (the exact ellipticity): the relative error of the fitted
    ellipticity ('k'), of the fitted E ('E'), of the fitted K, which Hamrock calls F ('F'), or of the point-contact
    deformation delta = F [(9/(2 E R)) (W/(pi k E'))^2]^(1/3) built from the three fits ('delta'); coefs is a dict
    of printed coefficients or '1983' for k = alpha^(2/pi), E = 1 + q/alpha, F = pi/2 + q ln alpha, q = pi/2 - 1."""
    def h(env):
        k = env["k"]
        m = 1 - 1 / sq(k)
        a = hertz_alpha(k)
        kb, Eb, Fb = _fits(a, coefs)
        if what == "k":
            return kb / k - 1
        if what == "E":
            return Eb / ellip_e(m) - 1
        if what == "F":
            return Fb / ellip_k(m) - 1
        Ee, Ke = ellip_e(m), ellip_k(m)
        return (Fb / Ke) * ((Ee / Eb) * (k / kb) ** 2) ** _q(1, 3) - 1
    return h


def hertz_k_of_alpha(A: float, tol: float = 1e-13) -> tuple[float, float]:
    """Floats k_lo < k_hi with alpha(k_lo) < A < alpha(k_hi) proven (alpha increases with k): the exact ellipticity
    at alpha = A is between them, so a box k in [1, k_hi] covers alpha in [1, A]."""
    import mpmath as mp
    with mp.workdps(30):
        f = lambda k: (k * k * mp.ellipe(1 - 1 / k ** 2) - mp.ellipk(1 - 1 / k ** 2)) / (
            mp.ellipk(1 - 1 / k ** 2) - mp.ellipe(1 - 1 / k ** 2)) - A
        k0 = float(mp.findroot(f, A ** 0.636))
    lo, hi = k0 * (1 - tol), k0 * (1 + tol)
    a_lo = _ball(hertz_alpha(acb(arb(repr(lo))))).real
    a_hi = _ball(hertz_alpha(acb(arb(repr(hi))))).real
    if not (a_lo < arb(repr(A)) and a_hi > arb(repr(A))):
        raise ValueError("the bracket of k at this alpha is not proven")
    return lo, hi


def hertz_alpha_float(k: float) -> float:
    return float(_ball(hertz_alpha(acb(arb(repr(k))))).real.mid())
