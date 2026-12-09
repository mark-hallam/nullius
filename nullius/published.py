"""Exact references for published approximations, as Arb enclosures for certify.prove_ratio.

Each function takes an env {input: ball or jet} (see certify.prove_ratio) and returns a ball or jet that contains the
exact value, for every point of the ball. Nothing here is fitted or sampled: every enclosure is a theorem of ball
arithmetic plus the stated lemma.

  - Theis well function W(u) = E1(u)                    (Cooper-Jacob 1946: W ~ -0.5772 - ln u)
  - Colebrook-White friction factor, in closed form     (Swamee-Jain 1976, Haaland 1983)
    through the Wright omega function
  - Voigt full width at half maximum, a root            (Olivero-Longbothum 1977)
    enclosed by the interval Newton method
  - plane wall transient conduction, the full series    (the one-term rule "Fo > 0.2")
    with every eigenvalue a proven root and a proven
    bound on the rest of the series
"""
from __future__ import annotations

import math

from flint import acb, arb

from .certify import D1, e1, faddeeva, faddeeva_prime, root, wright_omega


def _n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def _ball(z) -> acb:
    return z.v if isinstance(z, D1) else z


def _lo_hi(z) -> tuple[float, float]:
    b = _ball(z).real
    return float(b.lower()), float(b.upper())


# ----------------------------------------------------------------------------- Theis / Cooper-Jacob

def theis_w(env):
    """W(u) = E1(u), the Theis well function (exact)."""
    return e1(env["u"])


def cooper_jacob(env):
    """W(u) ~ -0.5772 - ln u as printed (0.5772 for Euler's constant 0.57721...)."""
    return -_n("0.5772") - env["u"].log()


def cooper_jacob_exact_gamma(env):
    """-euler_gamma - ln u: the two-term series with Euler's constant exactly."""
    return -acb(arb.const_euler()) - env["u"].log()


def cooper_jacob_tail(delta: float) -> float:
    """A proven bound of |(-gamma - ln u)/E1(u) - 1| for 0 < u <= delta. The error is -Ein(u)/E1(u) with
    Ein(u) = E1(u) + gamma + ln u = integral_0^u (1 - exp(-t))/t dt, so 0 <= Ein(u) <= u (the integrand is in [0, 1]),
    and E1 decreases: the error is at most delta/E1(delta)."""
    d = arb(repr(delta))
    return float((d / acb(d).expint(1).real).upper())


# ----------------------------------------------------------------------------- Colebrook-White

def _ln10() -> arb:
    return arb(10).log()                                    # at the working precision of the call


def colebrook_x(env):
    """x = 1/sqrt(f) of the Colebrook-White equation x = -2 log10(r/3.7 + 2.51 x/Re), exactly:
    with a = r/3.7, b = 2.51/Re, c = 2b/ln 10 and y = a + b x, the equation is y = a - c ln y, whose solution is
    y = c omega(a/c - ln c) (omega the Wright omega function, omega + ln omega = z), so x = -(2/ln 10) ln y.
    No subtraction of nearly equal numbers anywhere."""
    Re, r = env["Re"], env["r"]
    a = r / _n("3.7")
    c = 2 * _n("2.51") / (Re * _ln10())
    y = c * wright_omega(a / c - c.log())
    return -2 * y.log() / _ln10()


def colebrook(env):
    """The Darcy friction factor f = 1/x^2 of the Colebrook-White equation."""
    return 1 / colebrook_x(env) ** 2


def swamee_jain(env):
    """Swamee and Jain 1976: f = 0.25/[log10(r/3.7 + 5.74/Re^0.9)]^2."""
    Re, r = env["Re"], env["r"]
    lg = (r / _n("3.7") + _n("5.74") / Re ** _n("0.9")).log() / _ln10()
    return _n("0.25") / lg ** 2


def swamee_jain_ln(env):
    """The same with natural logarithms and 1.325 (= 0.25 (ln 10)^2 = 1.32547 rounded), as also printed."""
    Re, r = env["Re"], env["r"]
    return _n("1.325") / (r / _n("3.7") + _n("5.74") / Re ** _n("0.9")).log() ** 2


def haaland(env):
    """Haaland 1983: 1/sqrt(f) = -1.8 log10[(r/3.7)^1.11 + 6.9/Re]."""
    Re, r = env["Re"], env["r"]
    lg = ((r / _n("3.7")) ** _n("1.11") + _n("6.9") / Re).log() / _ln10()
    return 1 / (_n("1.8") * lg) ** 2


# ----------------------------------------------------------------------------- Voigt line width

def _sqrt_ln2() -> arb:
    return arb(2).log().sqrt()


def _voigt_F(u: acb, a: acb) -> acb:
    """Re w(u + i a) - Re w(i a)/2: zero at the half-maximum point u of the Voigt profile with damping a."""
    z = acb(u.real, a.real)
    return acb(faddeeva(z).real - faddeeva(acb(0, a.real)).real / 2)


def _voigt_Fu(u: acb, a: acb) -> acb:
    return acb(faddeeva_prime(acb(u.real, a.real)).real)


def _voigt_Fa(u: acb, a: acb) -> acb:
    """d/da of w(u + i a) is i w'(u + i a), whose real part is -Im w'."""
    return acb(-faddeeva_prime(acb(u.real, a.real)).imag + faddeeva_prime(acb(0, a.real)).imag / 2)


def _ol_u(a: float) -> float:
    """The Olivero-Longbothum half width in the units of u (a starting guess only)."""
    return 0.5346 * a + math.sqrt(0.2166 * a * a + math.log(2))


def _voigt_start(A: acb):
    """The half width increases with a (the profile only widens), and the guess is within 0.03% of it: a starting
    interval 0.5% wider on each side. Interval Newton then proves (or refuses) that the root is inside."""
    lo, hi = _lo_hi(A)
    return _ol_u(max(lo, 0.0)) * (1 - 5e-3) - 1e-9, _ol_u(hi) * (1 + 5e-3) + 1e-9


def voigt_width(env):
    """f_V/f_G, the Voigt full width at half maximum in units of the Gaussian width, at q = f_L/f_G.
    In the units of the Faddeeva function, z = (x + i gamma)/(sigma sqrt 2): a = gamma/(sigma sqrt 2) = q sqrt(ln 2)
    and f_V/f_G = u*/sqrt(ln 2), u* the root of Re w(u + i a) = Re w(i a)/2 (the profile is symmetric and decreasing
    in |u|, a convolution of two symmetric unimodal profiles, so its half-maximum point is that unique root)."""
    a = env["q"] * _sqrt_ln2()
    return root(_voigt_F, _voigt_Fu, _voigt_Fa, a, _voigt_start) / _sqrt_ln2()


def olivero_longbothum(env):
    """f_V/f_G ~ 0.5346 q + sqrt(0.2166 q^2 + 1), q = f_L/f_G (Olivero and Longbothum 1977)."""
    q = env["q"]
    return _n("0.5346") * q + (_n("0.2166") * q * q + 1).sqrt()


def voigt_lorentz_tail(Q: float) -> float:
    """A proven bound of |Olivero-Longbothum/exact - 1| for every q = f_L/f_G >= Q (the nearly Lorentzian end, where
    a = q sqrt(ln 2) is too large to sweep). From w(z) = (i/pi) integral exp(-t^2)/(z - t) dt, expanding 1/(z - t) =
    1/z + t/z^2 + t^2/(z^2 (z - t)) (the middle term integrates to 0):
        |w(z) - i/(sqrt(pi) z)| <= 1/(2 sqrt(pi) |z|^2 y), y = Im z.
    With u = a v and G(v) = sqrt(pi) a (Re w(u + i a) - Re w(i a)/2):
        G(v) is inside 1/(1 + v^2) - 1/2 +- (1/(2 a^2)) (1/(1 + v^2) + 1/2).
    So G(1 - e) > 0 > G(1 + e) for every a >= A when that holds with a = A (the error term falls as a grows): the half
    width u* = a v* has v* in [1 - e, 1 + e], e = 2/A^2. And f_V/f_G = q v*, while the formula is
    q (0.5346 + sqrt(0.2166 + 1/q^2)), the bracket between 0.5346 + sqrt(0.2166) and its value at q = Q."""
    q0 = arb(repr(Q))
    A = q0 * _sqrt_ln2()
    e = 2 / (A * A)
    err = lambda v: (1 / (2 * A * A)) * (1 / (1 + v * v) + arb(1) / 2)
    lo_v, hi_v = 1 - e, 1 + e
    if not ((1 / (1 + lo_v ** 2) - arb(1) / 2 - err(lo_v)) > 0 and (1 / (1 + hi_v ** 2) - arb(1) / 2 + err(hi_v)) < 0):
        raise ValueError("the Lorentz-end lemma does not separate the root at this Q")
    n_lo = arb("0.5346") + arb("0.2166").sqrt()
    n_hi = arb("0.5346") + (arb("0.2166") + 1 / (q0 * q0)).sqrt()
    worst = arb(abs(n_hi / lo_v - 1).upper()).max(arb(abs(n_lo / hi_v - 1).upper()))
    return float(worst.upper())


# ----------------------------------------------------------------------------- plane wall, one-term rule

TERMS = 8                                                    # eigenvalues taken one by one; the rest is bounded


def _branch(n: int) -> tuple[float, float]:
    return (n - 1) * math.pi, (n - 1) * math.pi + math.pi / 2


def _zeta_float(Bi: float, n: int) -> float:
    """The n-th root of zeta tan zeta = Bi in floats, by bisection (a starting guess only)."""
    lo, hi = _branch(n)
    g = lambda z: z * math.sin(z) - Bi * math.cos(z)
    a, b = lo + 1e-300, hi - 1e-15
    ga = g(a)
    for _ in range(80):
        m = (a + b) / 2
        gm = g(m)
        if (gm > 0) == (ga > 0):
            a, ga = m, gm
        else:
            b = m
    return (a + b) / 2


def _F(z, Bi):
    return z * z.sin() - Bi * z.cos()


def _Fz(z, Bi):
    return z.sin() + z * z.cos() + Bi * z.sin()


def _Fp(z, Bi):
    return -z.cos()


def eigenvalue(Bi, n: int):
    """zeta_n(Bi): the n-th positive root of zeta sin zeta = Bi cos zeta, in ((n-1) pi, (n-1) pi + pi/2) (one root
    per branch: zeta tan zeta increases from 0 to infinity there). It increases with Bi, so the roots at the ball's
    two ends bound it; interval Newton proves a unique root inside, and the result is checked to lie in the branch."""
    def start(B):
        lo, hi = _lo_hi(B)
        a, b = _zeta_float(max(lo, 1e-300), n), _zeta_float(hi, n)
        pad = 1e-9 * (1 + b) + 0.05 * (b - a)
        return max(a - pad, _branch(n)[0] + 1e-300), min(b + pad, _branch(n)[1] - 1e-15)
    z = root(_F, _Fz, _Fp, Bi, start)
    zb = _ball(z).real
    left, right = arb(n - 1) * arb.pi(), arb(n - 1) * arb.pi() + arb.pi() / 2
    if not (zb.lower() > left.upper() or (n == 1 and zb.lower() > 0)) or not zb.upper() < right.lower():
        raise ValueError("the root is not proven to lie in its branch")
    return z


def _term(z, Fo, x: int):
    C = 4 * z.sin() / (2 * z + (2 * z).sin())
    t = C * (-(z * z) * Fo).exp()
    return t * (z * x).cos() if x else t


def _rest(Bi, Fo, N: int):
    """A ball (or jet) containing sum_(n > N) of the terms and its derivatives. For n - 1 = m >= N, zeta_n is in
    [m pi, m pi + pi/2], so |C_n| <= 4/(2 zeta_n - 1) <= 1, |dC_n/dzeta| <= (8 zeta + 20)/(2 zeta - 1)^2 <= 2 and
    |d zeta_n/dBi| <= 1/zeta_n (from zeta sin zeta = Bi cos zeta, sin and cos of one sign at the root). Each term and
    its derivatives in Fo and Bi are then at most K m^2 exp(-m^2 pi^2 Fo), K = 4 pi^2 + 3 + 2 Fo_max, and with
    m^2 >= N m, sum_(m >= N) m^2 q^m <= 2 N^2 q^N/(1 - q)^3 for q = exp(-N pi^2 Fo_min)."""
    Fb, Bb = _ball(Fo).real, _ball(Bi).real
    if not Fb.lower() > 0:
        raise ValueError("the rest of the series needs Fo > 0")
    q = arb(arb(-N * arb.pi() ** 2 * arb(Fb.lower())).exp().upper())
    K = 4 * arb.pi() ** 2 + 3 + 2 * arb(Fb.upper())
    T = arb((K * 2 * N * N * q ** N / (1 - q) ** 3).upper())
    val = acb(arb(0, 1) * T)
    dBi = _ball(Bi.d).abs_upper() if isinstance(Bi, D1) else arb(0)
    dFo = _ball(Fo.d).abs_upper() if isinstance(Fo, D1) else arb(0)
    if isinstance(Bi, D1) or isinstance(Fo, D1):
        return D1(val, acb(arb(0, 1) * T * (arb(dBi) + arb(dFo))))
    return val


def wall_one_term_error(x: int, N: int = TERMS):
    """A callable for prove_ratio(error=...): h = theta_1/theta - 1 at x/L = x (0: the centre, 1: the surface) of a
    plane wall with convection, inputs Bi and Fo. theta = sum_n C_n exp(-zeta_n^2 Fo) cos(zeta_n x),
    C_n = 4 sin zeta_n/(2 zeta_n + sin 2 zeta_n). Written as h = -R/(theta_1 + R), R = theta - theta_1 (the same
    number), so that nothing large cancels."""
    def h(env):
        Bi, Fo = env["Bi"], env["Fo"]
        zs = [eigenvalue(Bi, n) for n in range(1, N + 1)]
        t1 = _term(zs[0], Fo, x)
        R = _rest(Bi, Fo, N)
        for z in zs[1:]:
            R = _term(z, Fo, x) + R
        return -R / (t1 + R)
    return h


def wall_one_term_abs_error(x: int, N: int = TERMS):
    """theta_1 - theta = -R at x/L = x: the error of the one-term form as a difference of dimensionless temperatures
    (theta from 1 at the start to 0 at the end), for prove_ratio(error=...)."""
    def h(env):
        Bi, Fo = env["Bi"], env["Fo"]
        R = _rest(Bi, Fo, N)
        for n in range(2, N + 1):
            R = _term(eigenvalue(Bi, n), Fo, x) + R
        return -R
    return h


def wall_tail_bound(F1: float, x: int, Bi_max: float = 100.0) -> float:
    """A proven bound of |theta_1/theta - 1| for every Fo >= F1 and 0 < Bi <= Bi_max at x (0 or 1).
    R/theta_1 = sum_(n >= 2) (C_n cos(zeta_n x))/(C_1 cos(zeta_1 x)) exp(-(zeta_n^2 - zeta_1^2) Fo) with |C_n| <= 1,
    C_1 >= its least value over zeta_1 in (0, zeta_1(Bi_max)], cos(zeta_1 x) >= cos(zeta_1(Bi_max)) (zeta_1 < pi/2
    increases with Bi), and zeta_n^2 - zeta_1^2 >= (m^2 - 1/4) pi^2 >= (3 pi^2/4) m for m = n - 1 >= 1: so
    |R/theta_1| <= T = s/(1 - s)/(C_1 cos), s = exp(-3 pi^2 F1/4), and
    |h| = |R/theta_1|/|1 + R/theta_1| <= T/(1 - T)."""
    z1 = _ball(eigenvalue(acb(arb(repr(Bi_max))), 1)).real
    # C_1(zeta) = 4 sin zeta/(2 zeta + sin 2 zeta) is at least 1 on (0, pi/2]: g(z) = 4 sin z - 2 z - sin 2z has
    # g(0) = 0 and g'(z) = 4 cos z - 2 - 2 cos 2z = 4 cos z (1 - cos z) >= 0 there.
    C1 = arb(1)
    cos1 = arb(1) if x == 0 else arb(z1.cos().lower())
    s = arb((-3 * arb.pi() ** 2 * arb(repr(F1)) / 4).exp().upper())
    T = s / (1 - s) / (C1 * cos1)
    return float((T / (1 - T)).upper())
