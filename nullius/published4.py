"""Exact references for a fourth batch of published approximations (batch 4), as Arb enclosures for
certify.prove_ratio, with the written lemmas that cover the parts of each range running to an end.

Each exact reference takes an env {input: ball or jet} (see certify.prove_ratio) and returns a ball or jet that
contains the exact value for every point of the ball. Nothing is fitted or sampled. The module is in nine
sections, each with its own name prefix:

  as_  Handbook approximations (Abramowitz and Stegun): error function, normal distribution, exponential integral, elliptic integrals, gamma, elementary functions
  bs_  Handbook approximations (Abramowitz and Stegun): Bessel and Kelvin functions
  sf_  Gamma function, Lambert W, error function and normal distribution: closed forms in general use
  sp_  Fermi-Dirac integrals, inverse Langevin function, Debye heat capacity
  fr_  Explicit approximations of the Colebrook pipe-friction equation
  fl_  Compressible flow, infiltration and open-channel hydraulics
  ht_  Heat transfer: one-term series, lumped capacitance, fins, Stefan problem
  me_  Pendulum period, ellipse perimeter, column effective-length factors
  rf_  Coils, elliptic-integral ratio, stripline, skin effect, loop inductance
"""
from __future__ import annotations

import math

import mpmath
from flint import acb, arb, arb_series, ctx, fmpq

from . import certify as C
from .certify import D1, _mono, root, smooth
from .published import eigenvalue as ht_wall_eigenvalue
from .published2a import ellip_e, ellip_k, nagaoka, nagaoka_short


# ====================================================================================================================
# Section `hastings`: Handbook approximations (Abramowitz and Stegun): error function, normal distribution, exponential integral, elliptic integrals, gamma, elementary functions
# ====================================================================================================================

"""Batch 4, area "hastings": the polynomial and rational approximations with printed error bounds in Abramowitz and
Stegun, Handbook of Mathematical Functions (NBS Applied Mathematics Series 55, 1964), most of them taken by the
handbook from C. Hastings, Approximations for Digital Computers (Princeton, 1955). Exact references, the
approximations (coefficients exactly as printed, as parameters) and the end-of-range lemmas.

Every printed bound is of the form  f(x) = approximation + eps(x), |eps(x)| <= (or <) figure: an ABSOLUTE error.
Coefficients were read from the scanned pages at personal.math.ubc.ca/~cbm/aands/ (page numbers beside each
table below). Every top-level name carries the area prefix as_ / AS_."""

def as_n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def as_up(x) -> float:
    """A float that is certainly not below the real ball (float() rounds to nearest, so one step up is added)."""
    return math.nextafter(float(acb(x).real.upper()), math.inf)


def as_poly(coefs, x):
    """coefs[0] + coefs[1] x + coefs[2] x^2 + ... (Horner; x a ball or a jet; coefs decimal strings or balls)."""
    s = 0
    for c in reversed(coefs):
        s = s * x + (as_n(c) if isinstance(c, str) else c)
    return s


def as_coef(c) -> arb:
    return arb(c) if isinstance(c, str) else acb(c).real


def as_horner(c, z: acb) -> acb:
    s = acb(0)
    for a in reversed(c):
        s = s * z + a
    return s


def as_dcoefs(c):
    """The coefficients of the derivative of c[0] + c[1] x + ... (exact integer multiples of the balls)."""
    return [c[k] * k for k in range(1, len(c))] or [arb(0)]


def as_tpoly_parts(coefs):
    """(f, df): enclosures on a real ball of p(x) = coefs[0] + coefs[1] x + ... and of p'(x), by the mean-value
    form about the midpoint m of the ball:  p'(B) inside p'(m) + p''(B) (B - m),  p(B) inside p(m) + p'(B) (B - m)
    (p'' by Horner's rule on the ball). Horner's rule alone over-estimates the range of a polynomial on a wide
    ball in proportion to its width; here the over-estimate of p' is of second order in the width."""
    cache = {}

    def cs():
        if ctx.prec not in cache:                            # the coefficient balls at the working precision
            c = [as_coef(a) for a in coefs]
            cache[ctx.prec] = (c, as_dcoefs(c), as_dcoefs(as_dcoefs(c)))
        return cache[ctx.prec]

    def df(z):
        z = acb(z)
        c, c1, c2 = cs()
        if not z.imag.is_zero() or z.real.is_exact():
            return as_horner(c1, z)
        m = acb(z.real.mid())
        return as_horner(c1, m) + as_horner(c2, z) * (z - m)

    def f(z):
        z = acb(z)
        c, c1, c2 = cs()
        if not z.imag.is_zero() or z.real.is_exact():
            return as_horner(c, z)
        m = acb(z.real.mid())
        return as_horner(c, m) + df(z) * (z - m)
    return f, df


def as_tpoly(coefs):
    """p(x) = coefs[0] + coefs[1] x + ... as a function for the prover (balls and jets), tightly enclosed on wide
    balls (as_tpoly_parts)."""
    return smooth(*as_tpoly_parts(coefs))


def as_pmul(a, b):
    out = [arb(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = out[i + j] + x * y
    return out


def as_tratio(num, den):
    """r(u) = N(u)/D(u) for two polynomials (coefficient lists, constant term first) as a function for the prover.
    The derivative is formed as one fraction, r' = W/D^2 with W = N' D - N D' multiplied out coefficient by
    coefficient, and W and D are enclosed by as_tpoly_parts: the two halves of the quotient rule nearly cancel,
    and evaluated separately on a wide ball they would not."""
    cache = {}

    def polys():
        if ctx.prec not in cache:
            n, d = [as_coef(a) for a in num], [as_coef(a) for a in den]
            w = [x - y for x, y in zip(*as_pad(as_pmul(as_dcoefs(n), d), as_pmul(n, as_dcoefs(d))))]
            cache[ctx.prec] = tuple(as_tpoly_parts(c)[0] for c in (n, d, w))
        return cache[ctx.prec]

    def f(z):
        n, d, _ = polys()
        return n(z) / d(z)

    def df(z):
        _, d, w = polys()
        dz = d(z)
        return w(z) / (dz * dz)
    return smooth(f, df)


def as_pad(a, b):
    n = max(len(a), len(b))
    return a + [arb(0)] * (n - len(a)), b + [arb(0)] * (n - len(b))


def as_abs_error(approx, exact):
    """h = approx - exact, for claims stated as an absolute error (passed to the prover as error=)."""
    return lambda env: approx(env) - exact(env)


def as_abs_sum(coefs, tmax: arb) -> arb:
    """sum |c_k| tmax^k over k = 0, 1, ...: a bound of |c_0 + c_1 t + ...| for 0 <= t <= tmax."""
    return sum((abs(arb(c)) * tmax ** k for k, c in enumerate(coefs)), arb(0))


# ----------------------------------------------------------------------------- error function (A&S p. 299)
# 7.1.25 - 7.1.28, "Rational Approximations (0 <= x < oo)", footnote: from C. Hastings, Jr., 1955.

AS_7_1_25 = ("0.47047", "0.3480242", "-0.0958798", "0.7478556")                               # p, a1..a3
AS_7_1_26 = ("0.3275911", "0.254829592", "-0.284496736", "1.421413741", "-1.453152027", "1.061405429")
AS_7_1_27 = ("0.278393", "0.230389", "0.000972", "0.078108")                                  # a1..a4, power 4
AS_7_1_28 = ("0.0705230784", "4.22820123e-2", "0.0092705272", "0.0001520143", "0.0002765672", "0.0000430638")


def as_erf_exact(env):
    """erf(x), exact (a ball, or a jet when the prover differentiates)."""
    return env["x"].erf()


def as_erf_t(coefs):
    """A&S 7.1.25 / 7.1.26: erf x ~ 1 - (a1 t + a2 t^2 + ...) exp(-x^2), t = 1/(1 + p x); coefs = (p, a1, ...)."""
    p = as_tpoly(("0",) + tuple(coefs[1:]))

    def f(env):
        x = env["x"]
        t = 1 / (1 + as_n(coefs[0]) * x)
        return 1 - p(t) * (-(x * x)).exp()
    return f


def as_erf_pow(coefs, n: int):
    """A&S 7.1.27 (n = 4) / 7.1.28 (n = 16): erf x ~ 1 - 1/(1 + a1 x + a2 x^2 + ...)^n; coefs = (a1, a2, ...)."""
    p = as_tpoly(("1",) + tuple(coefs))
    return lambda env: 1 - 1 / p(env["x"]) ** n


def as_erf_t_tail(X: float, coefs) -> dict:
    """|approx - erf| for x >= X, form 7.1.25 / 7.1.26.
    Lemma. For x >= X > 0: 0 < 1 - erf x = erfc x <= erfc X (erfc decreases); 0 < t <= tmax = 1/(1 + p X), so
    |a1 t + ... + an t^n| <= sum |a_k| tmax^k; and exp(-x^2) <= exp(-X^2). Hence
    |approx - erf| = |erfc x - (a1 t + ...) exp(-x^2)| <= erfc X + (sum |a_k| tmax^k) exp(-X^2)."""
    Xb = arb(repr(X))
    tmax = 1 / (1 + arb(coefs[0]) * Xb)
    b = Xb.erfc() + as_abs_sum(("0",) + tuple(coefs[1:]), tmax) * (-(Xb * Xb)).exp()
    return {"range": f"x >= {X:g}", "bound": as_up(b)}


def as_pow_floor(X: arb, coefs) -> arb:
    """D(X) = 1 + a1 X + a2 X^2 + ... for coefficients that are all positive: then D increases on x >= 0 and
    D(x) >= D(X) for x >= X (refused otherwise)."""
    if not all(arb(c) > 0 for c in coefs):
        raise ValueError("this lemma needs positive coefficients")
    return sum((arb(c) * X ** (k + 1) for k, c in enumerate(coefs)), arb(1))


def as_erf_pow_tail(X: float, coefs, n: int) -> dict:
    """|approx - erf| for x >= X, form 7.1.27 / 7.1.28.
    Lemma. All a_k > 0, so D(x) = 1 + a1 x + ... is increasing and 0 < D(x)^-n <= D(X)^-n for x >= X; also
    0 < erfc x <= erfc X. approx - erf = erfc x - D(x)^-n is a difference of two positive numbers, so
    |approx - erf| <= max(erfc X, D(X)^-n)."""
    Xb = arb(repr(X))
    b = Xb.erfc().max(1 / as_pow_floor(Xb, coefs) ** n)
    return {"range": f"x >= {X:g}", "bound": as_up(b)}


# ----------------------------------------------------------------------------- normal distribution (A&S p. 932)
# 26.2.16 - 26.2.21, "Polynomial and Rational Approximations for P(x) and Z(x), 0 <= x < oo", footnote: based on
# approximations in C. Hastings, Jr., 1955. Z(x) = exp(-x^2/2)/sqrt(2 pi), Q(x) = integral_x^oo Z, P = 1 - Q.
# The handbook writes P(x) = 1 - [approximation of Q] + eps(x); the error of P is minus the error of Q.

AS_26_2_16 = ("0.33267", "0.4361836", "-0.1201676", "0.9372980")                              # p, a1..a3
AS_26_2_17 = ("0.2316419", "0.319381530", "-0.356563782", "1.781477937", "-1.821255978", "1.330274429")
AS_26_2_18 = ("0.196854", "0.115194", "0.000344", "0.019527")                                 # c1..c4, power 4
AS_26_2_19 = ("4.98673470e-2", "0.0211410061", "0.0032776263", "0.0000380036", "0.0000488906", "0.0000053830")
AS_26_2_20 = ("2.490895", "1.466003", "-0.024393", "0.178257")                                # a0, a2, a4, a6
AS_26_2_21 = ("2.5052367", "1.2831204", "0.2264718", "0.1306469", "-0.0202490", "0.0039132")  # b0, b2, ..., b10


def as_Z(x):
    """Z(x) = exp(-x^2/2)/sqrt(2 pi), the normal density."""
    return (-(x * x) / 2).exp() / acb((2 * arb.pi()).sqrt())


def as_Q_exact(env):
    """Q(x) = erfc(x/sqrt 2)/2, the upper tail of the normal distribution (A&S 26.2.3 with 7.1.2)."""
    return (env["x"] / acb(arb(2).sqrt())).erfc() / 2


def as_Z_exact(env):
    return as_Z(env["x"])


def as_q_t(coefs):
    """A&S 26.2.16 / 26.2.17: Q(x) ~ Z(x) (a1 t + a2 t^2 + ...), t = 1/(1 + p x); coefs = (p, a1, ...)."""
    p = as_tpoly(("0",) + tuple(coefs[1:]))

    def f(env):
        x = env["x"]
        t = 1 / (1 + as_n(coefs[0]) * x)
        return as_Z(x) * p(t)
    return f


def as_q_pow(coefs, n: int):
    """A&S 26.2.18 (n = 4) / 26.2.19 (n = 16): Q(x) ~ (1/2) (1 + c1 x + c2 x^2 + ...)^-n."""
    p = as_tpoly(("1",) + tuple(coefs))
    return lambda env: 1 / (2 * p(env["x"]) ** n)


def as_z_rat(coefs):
    """A&S 26.2.20 / 26.2.21: Z(x) ~ 1/(a0 + a2 x^2 + a4 x^4 + ...); coefs = (a0, a2, a4, ...)."""
    p = as_tpoly(coefs)

    def f(env):
        x = env["x"]
        return 1 / p(x * x)
    return f


def as_q_t_tail(X: float, coefs) -> dict:
    """|approx - Q| for x >= X, form 26.2.16 / 26.2.17.
    Lemma. For x >= X > 0: 0 < Q(x) <= Q(X) (Q decreases), 0 < t <= tmax = 1/(1 + p X), Z(x) <= Z(X). Hence
    |Z(x)(a1 t + ...) - Q(x)| <= Q(X) + Z(X) sum |a_k| tmax^k."""
    Xb = arb(repr(X))
    tmax = 1 / (1 + arb(coefs[0]) * Xb)
    q = (Xb / arb(2).sqrt()).erfc() / 2
    b = q + as_Z(acb(Xb)).real * as_abs_sum(("0",) + tuple(coefs[1:]), tmax)
    return {"range": f"x >= {X:g}", "bound": as_up(b)}


def as_q_pow_tail(X: float, coefs, n: int) -> dict:
    """|approx - Q| for x >= X, form 26.2.18 / 26.2.19.
    Lemma. All c_k > 0, so D(x) = 1 + c1 x + ... increases and 0 < D(x)^-n/2 <= D(X)^-n/2 for x >= X; also
    0 < Q(x) <= Q(X). A difference of two positive numbers: |approx - Q| <= max(Q(X), D(X)^-n/2)."""
    Xb = arb(repr(X))
    q = (Xb / arb(2).sqrt()).erfc() / 2
    b = q.max(1 / (2 * as_pow_floor(Xb, coefs) ** n))
    return {"range": f"x >= {X:g}", "bound": as_up(b)}


def as_z_rat_tail(X: float, coefs) -> dict:
    """|approx - Z| for x >= X > 0, forms 26.2.20 / 26.2.21.
    Lemma. Write the denominator as D(x) = sum_j c_j x^(2j). Each negative coefficient c_j is paired with the next
    one, which must be positive and satisfy c_j + c_(j+1) X^2 >= 0 (checked; 26.2.20 has a4 < 0, 26.2.21 has
    b8 < 0). For x >= X a pair is x^(2j+2) (c_(j+1) + c_j/x^2) >= X^(2j+2) (c_(j+1) + c_j/X^2) = c_j X^(2j) +
    c_(j+1) X^(2j+2) (both factors are non-negative and non-decreasing in x), and an unpaired term has c_j > 0 and
    c_j x^(2j) >= c_j X^(2j). Summing, D(x) >= D(X) > 0 for x >= X. Also 0 < Z(x) <= Z(X). A difference of two
    positive numbers: |approx - Z| <= max(Z(X), 1/D(X))."""
    Xb = arb(repr(X))
    c = [arb(s) for s in coefs]
    J = len(c) - 1
    for j in range(J + 1):
        if not c[j] > 0:
            if j + 1 > J or not c[j + 1] > 0 or not (c[j] + c[j + 1] * Xb * Xb) >= 0 or (j > 0 and not c[j - 1] > 0):
                raise ValueError("a negative coefficient is not dominated by the next one at X")
    DX = sum((c[j] * Xb ** (2 * j) for j in range(J + 1)), arb(0))
    if not DX > 0:
        raise ValueError("the denominator is not positive at X")
    b = as_Z(acb(Xb)).real.max(1 / DX)
    return {"range": f"x >= {X:g}", "bound": as_up(b)}


# ----------------------------------------------------------------------------- inverse normal (A&S p. 933)
# 26.2.22, 26.2.23, "Rational Approximations for x_p where Q(x_p) = p, 0 < p <= .5", t = sqrt(ln(1/p^2)).
# The sweep is over x = x_p in [0, oo) with p = Q(x) exactly (a bijection of (0, 1/2] and [0, oo)), so no root is
# solved: the error approx(p) - x_p as a function of p is the same set of values as approx(Q(x)) - x over x.

AS_26_2_22 = (("2.30753", "0.27061"), ("1", "0.99229", "0.04481"))                             # (a0, a1), (1, b1, b2)
AS_26_2_23 = (("2.515517", "0.802853", "0.010328"), ("1", "1.432788", "0.189269", "0.001308"))


def as_mills_point(x: acb) -> acb:
    """Mills' ratio R(x) = Q(x)/Z(x) = sqrt(pi/2) exp(x^2/2) erfc(x/sqrt 2) at a point (a narrow ball), x >= 0.
    For x >= 4 as U(1/2, 1/2, x^2/2)/sqrt 2 (erfc v = exp(-v^2) U(1/2, 1/2, v^2)/sqrt pi for v > 0, DLMF 7.11.4 with
    13.6.7): Arb's erfc loses relative accuracy for very large arguments, its U does not."""
    x = acb(x)
    if x.real.mid() >= 4:
        return (x * x / 2).hypgeom_u(acb(1) / 2, acb(1) / 2) / acb(arb(2).sqrt())
    return acb((arb.pi() / 2).sqrt()) * (x * x / 2).exp() * (x / acb(arb(2).sqrt())).erfc()


def as_mills(z: acb) -> acb:
    """R(x) on a real ball. R is positive and strictly decreasing on the whole line: R'(x) = x R(x) - 1 (from
    Q' = -Z, Z' = -x Z), which is negative for x <= 0, and for x > 0 because Q(x) = integral_x^oo Z(u) du <
    integral_x^oo (u/x) Z(u) du = Z(x)/x, that is x R(x) < 1. So the two end values enclose it."""
    return _mono(as_mills_point, acb(z))


def as_M_ball(z: acb) -> acb:
    """M(x) = ln(2 pi) - 2 ln R(x) on a real ball; increasing, because R is positive and decreasing."""
    z = acb(z)
    if not z.imag.is_zero():
        raise ValueError("M here needs a real ball")
    return _mono(lambda w: acb((2 * arb.pi()).log()) - 2 * as_mills_point(w).log(), z)


def as_dM_ball(z: acb) -> acb:
    """M'(x) = -2 R'/R = 2 (lam(x) - x) on a real ball, lam = 1/R = Z/Q (the hazard rate).
    Lemma (Birnbaum 1942, Sampford 1953): lam(x) - x is strictly decreasing on the whole line, so its two end
    values enclose it. Proof. lam' = lam (lam - x) =: u, and lam > x everywhere (x R < 1). Differentiating,
    u' = u (2 lam - x) - lam. If u(x0) >= 1 at some x0, then u' >= (2 lam - x) - lam = lam - x > 0 there, so u
    stays >= 1 for all x >= x0; then (lam - x)' = u - 1 >= 0 on [x0, oo), so lam - x >= lam(x0) - x0 > 0 there.
    But R(x) > (1/x)(1 - 1/x^2) for x > 1 (see as_inv_tail) gives lam - x < x/(x^2 - 1) -> 0: a contradiction.
    Hence u < 1 everywhere, that is (lam - x)' = u - 1 < 0."""
    z = acb(z)
    if not z.imag.is_zero():
        raise ValueError("M' here needs a real ball")
    return 2 * _mono(lambda w: 1 / as_mills_point(w) - w, z)


as_M = smooth(as_M_ball, as_dM_ball)


def as_inv_g(coefs):
    """The correction g(t) = (c0 + c1 t + ...)/(1 + d1 t + ...) of 26.2.22 / 26.2.23; x_p ~ t - g(t)."""
    num, den = coefs
    return as_tratio(num, den)


def as_inv_error(coefs):
    """approx(p) - x_p at p = Q(x), as a function of x = x_p >= 0, in a form free of cancellation.
    With p = Q(x) = Z(x) R(x): t^2 = ln(1/p^2) = -2 ln Q(x) = x^2 + ln(2 pi) - 2 ln R(x) = x^2 + M(x), so
    t - x = (t^2 - x^2)/(t + x) = M(x)/(t + x) and  approx - x_p = t - g(t) - x = M(x)/(t + x) - g(t)."""
    g = as_inv_g(coefs)

    def h(env):
        x = env["x"]
        M = as_M(x)
        t = (x * x + M).sqrt()
        return M / (t + x) - g(t)
    return h


def as_inv_direct(coefs, p: acb) -> acb:
    """The approximation exactly as printed, x_p ~ t - g(t), t = sqrt(ln(1/p^2)), at a point p (for the tests)."""
    t = (1 / (p * p)).log().sqrt()
    return t - as_inv_g(coefs)(t)


def as_inv_tail(X: float, coefs) -> dict:
    """|approx - x_p| for x_p >= X (that is 0 < p <= Q(X)), X >= 3, for 26.2.22 / 26.2.23.
    Lemma. Integrating by parts twice, Q(x) = Z/x - Z/x^3 + 3 integral_x^oo Z(u)/u^4 du, so for x > 1
    (1/x)(1 - 1/x^2) < R(x) < 1/x. Hence 0 < 2 ln x < M(x) - ln(2 pi) < 2 ln x - 2 ln(1 - 1/x^2), t > x, and
        0 < t - x = M/(t + x) < U(x) := [ln(2 pi) + 2 ln x - 2 ln(1 - 1/x^2)]/(2 x).
    U is decreasing for x >= e (ln(x)/x decreases there; 1/x and -ln(1 - 1/x^2)/x decrease), so t - x <= U(X).
    All coefficients of g are positive (checked), so with num = c0 + c1 t + ... (degree n) and den = 1 + d1 t +
    ... (degree n + 1): 0 < g(t) < sum_k c_k t^k/(d_(k+1) t^(k+1)) = (sum_k c_k/d_(k+1))/t <= (sum_k
    c_k/d_(k+1))/X, because t > x >= X. approx - x_p = (t - x) - g(t) is a difference of two positive numbers:
    |approx - x_p| <= max(U(X), (sum_k c_k/d_(k+1))/X)."""
    Xb = arb(repr(X))
    if not Xb >= 3:
        raise ValueError("the lemma is stated for X >= 3")
    num, den = [arb(c) for c in coefs[0]], [arb(c) for c in coefs[1]]
    if not (all(c > 0 for c in num) and all(c > 0 for c in den) and len(den) == len(num) + 1):
        raise ValueError("this lemma needs positive coefficients and a denominator one degree higher")
    U = ((2 * arb.pi()).log() + 2 * Xb.log() - 2 * (1 - 1 / (Xb * Xb)).log()) / (2 * Xb)
    G = sum((num[k] / den[k + 1] for k in range(len(num))), arb(0)) / Xb
    return {"range": f"x_p >= {X:g} (0 < p <= Q({X:g}))", "bound": as_up(U.max(G))}


# ----------------------------------------------------------------------------- exponential integral (A&S p. 231)
# 5.1.53 (E. E. Allen, MTAC 8, 240 (1954)), 5.1.54 and 5.1.56 (Hastings 1955), 5.1.55 (Hastings, MTAC 7, 68 (1953)).

AS_5_1_53 = ("-0.57721566", "0.99999193", "-0.24991055", "0.05519968", "-0.00976004", "0.00107857")   # a0..a5
AS_5_1_54 = (("1", "2.334733", "0.250621"), ("1", "3.330657", "1.681534"))        # in u = 1/x: (1, a1, a2), (1, b1, b2)
AS_5_1_55 = (("1", "4.03640", "1.15198"), ("1", "5.03637", "4.19160"))
AS_5_1_56 = (("1", "8.5733287401", "18.0590169730", "8.6347608925", "0.2677737343"),
             ("1", "9.5733223454", "25.6329561486", "21.0996530827", "3.9584969228"))
AS_EIN_TERMS = 40


def as_ein_unit(z: acb, deriv: bool) -> acb:
    """Ein(x) = integral_0^x (1 - exp(-u))/u du = sum_(n>=1) (-1)^(n+1) x^n/(n n!) on a real ball inside
    |x| <= 1.000001, or its derivative (1 - exp(-x))/x = sum_(n>=1) (-1)^(n+1) x^(n-1)/n!.
    Remainder after N terms: successive terms have ratio |x| n/(n+1)^2 <= |x|/(n+2) (series) and |x|/(n+1)
    (derivative), at most 1.000001/(N+2) from the first omitted term on, so the remainder is at most the first
    omitted term times 1/(1 - 1.000001/(N+2)); with |x|^(N+1) <= 1.000001^(N+1) the remainder is below
    1.03/((N+1)(N+1)!) for the series and 1.03/(N+1)! for the derivative (N = 40). The partial sum is a polynomial,
    evaluated on the ball by Horner's rule."""
    z = acb(z)
    if not (z.imag.is_zero() and z.real >= arb("-1.000001") and z.real <= arb("1.000001")):
        raise ValueError("Ein here is enclosed only on |x| <= 1.000001")
    N = AS_EIN_TERMS
    if N < 40:
        raise ValueError("the remainder bound is stated for N >= 40")
    s, f = acb(0), arb(1)
    facts = []
    for n in range(1, N + 2):
        f = f * n
        facts.append(f)                                      # facts[n-1] = n!
    for n in range(N, 0, -1):
        c = arb((-1) ** (n + 1)) / (facts[n - 1] if deriv else n * facts[n - 1])
        s = s * z + c                                        # Horner in x; the value series carries one more x
    tail = arb("1.03") / (facts[N] if deriv else (N + 1) * facts[N])
    if not deriv:
        s = s * z
    return s + acb(arb(0, 1) * tail)


as_ein = smooth(lambda z: as_ein_unit(z, False), lambda z: as_ein_unit(z, True))


def as_e1_plus_log_exact(env):
    """E1(x) + ln x = -gamma + Ein(x) (A&S 5.1.11: E1(x) = -gamma - ln x - sum_(n>=1) (-x)^n/(n n!)), on [0, 1]; at
    x = 0 this is the limit -gamma. No logarithm is evaluated, so the whole closed range is covered."""
    return as_ein(env["x"]) - acb(arb.const_euler())


def as_e1_poly(coefs=AS_5_1_53):
    """A&S 5.1.53: E1(x) + ln x ~ a0 + a1 x + ... + a5 x^5 (0 <= x <= 1)."""
    p = as_tpoly(coefs)
    return lambda env: p(env["x"])


def as_xexe1_point(x: acb) -> acb:
    """F(x) = x exp(x) E1(x) at a point."""
    x = acb(x)
    return x * x.exp() * x.expint(1)


def as_xexe1_ball(z: acb) -> acb:
    """F(x) = x exp(x) E1(x) on a real ball right of 0. With exp(x) E1(x) = integral_0^oo exp(-s)/(x + s) ds:
        F = integral_0^oo exp(-s) x/(x + s) ds,   F' = integral_0^oo exp(-s) s/(x + s)^2 ds > 0,
        F'' = -2 integral_0^oo exp(-s) s/(x + s)^3 ds < 0,
    so F is increasing and F' is decreasing on (0, oo): each is enclosed on a ball by its two end values."""
    z = acb(z)
    if not (z.imag.is_zero() and z.real > 0):
        raise ValueError("x exp(x) E1(x) here needs a real ball right of 0")
    return _mono(as_xexe1_point, z)


def as_dxexe1_ball(z: acb) -> acb:
    """F'(x) = F(x) (1 + 1/x) - 1 (from E1' = -exp(-x)/x), decreasing (see as_xexe1_ball): end values."""
    z = acb(z)
    if not (z.imag.is_zero() and z.real > 0):
        raise ValueError("x exp(x) E1(x) here needs a real ball right of 0")
    return _mono(lambda w: as_xexe1_point(w) * (1 + 1 / w) - 1, z)


as_xexe1 = smooth(as_xexe1_ball, as_dxexe1_ball)


def as_xexe1_exact(env):
    return as_xexe1(env["x"])


def as_e1_rat(coefs):
    """A&S 5.1.54 - 5.1.56: x exp(x) E1(x) ~ (x^n + a1 x^(n-1) + ... + an)/(x^n + b1 x^(n-1) + ... + bn), written in
    u = 1/x as (1 + a1 u + ... + an u^n)/(1 + b1 u + ... + bn u^n) (numerator and denominator divided by x^n: the
    same function, better conditioned for large x)."""
    r = as_tratio(*coefs)
    return lambda env: r(1 / env["x"])


def as_e1_rat_tail(X: float, coefs) -> dict:
    """|approx - x exp(x) E1(x)| for x >= X > 0, forms 5.1.54 - 5.1.56.
    Lemma. Integrating exp(x) E1(x) = integral_0^oo exp(-s)/(x + s) ds by parts twice:
    exp(x) E1(x) = 1/x - 1/x^2 + 2 integral_0^oo exp(-s)/(x + s)^3 ds, and the last integral lies in (0, 1/x^3).
    So with u = 1/x: F = 1 - u + 2 theta u^2, 0 < theta < 1. With N(u) = 1 + a1 u + ... and D(u) = 1 + b1 u + ...
    (all b_k > 0, checked, so D >= 1):
        approx - F = [N - D + u D]/D - 2 theta u^2,
        N - D + u D = sum_(k=1..n) (a_k - b_k + b_(k-1)) u^k + b_n u^(n+1)        (b_0 = 1),
    hence |approx - F| <= sum_k |a_k - b_k + b_(k-1)| U^k + b_n U^(n+1) + 2 U^2 for 0 < u <= U = 1/X."""
    num, den = [arb(c) for c in coefs[0]], [arb(c) for c in coefs[1]]
    n = len(den) - 1
    if not (len(num) == len(den) and num[0] == 1 and den[0] == 1 and all(c > 0 for c in den)):
        raise ValueError("this lemma needs monic forms of equal degree and a positive denominator")
    U = 1 / arb(repr(X))
    b = sum((abs(num[k] - den[k] + den[k - 1]) * U ** k for k in range(1, n + 1)), arb(0))
    b = b + den[n] * U ** (n + 1) + 2 * U * U
    return {"range": f"x >= {X:g}", "bound": as_up(b)}


# ----------------------------------------------------------------------------- complete elliptic integrals
# A&S pp. 591-592, 17.3.33 - 17.3.36, "Polynomial Approximations (0 <= m < 1)", footnote: from C. Hastings, Jr.
# m1 = 1 - m; K(m) ~ A(m1) + B(m1) ln(1/m1), E(m) ~ A(m1) + B(m1) ln(1/m1).

AS_17_3_33 = (("1.3862944", "0.1119723", "0.0725296"), ("0.5", "0.1213478", "0.0288729"))
AS_17_3_34 = (("1.38629436112", "0.09666344259", "0.03590092383", "0.03742563713", "0.01451196212"),
              ("0.5", "0.12498593597", "0.06880248576", "0.03328355346", "0.00441787012"))
AS_17_3_35 = (("1", "0.4630151", "0.1077812"), ("0", "0.2452727", "0.0412496"))
AS_17_3_36 = (("1", "0.44325141463", "0.06260601220", "0.04757383546", "0.01736506451"),
              ("0", "0.24998368310", "0.09200180037", "0.04069697526", "0.00526449639"))
AS_ELLIP_TERMS = 48


def as_ellip_approx(coefs):
    """A(m1) + B(m1) ln(1/m1), env['m1'] = 1 - m in (0, 1]."""
    A, B = as_tpoly(coefs[0]), as_tpoly(coefs[1])

    def f(env):
        m1 = env["m1"]
        return A(m1) - B(m1) * m1.log()
    return f


def as_ellip_exact(kind: str):
    """K(m) or E(m) at m = 1 - m1, by the Gauss hypergeometric function (nullius.published2a); needs m1 > 0."""
    fn = ellip_k if kind == "K" else ellip_e
    return lambda env: fn(1 - env["m1"])


def as_ellip_series(kind: str, N: int = AS_ELLIP_TERMS):
    """The coefficients of the expansions about m = 1 (DLMF 19.12.1 - 19.12.3; k'^2 = m1, ln(1/k') = L/2 with
    L = ln(1/m1)). With c_n = (1/2)_n/n! and d_n = psi(1 + n) - psi(1/2 + n), d_0 = 2 ln 2, d_(n+1) = d_n -
    2/((2n + 1)(2n + 2)):
        K = sum_(n>=0) c_n^2 m1^n (L/2 + d_n),                                                  0 < m1 < 1,
        E = 1 + sum_(n>=0) c_n c_(n+1) m1^(n+1) (L/2 + d_n - 1/((2n + 1)(2n + 2)))               0 < m1 < 1
    ((1/2)_n (3/2)_n/((2)_n n!) = 2 c_n c_(n+1)). Returned: (P, S, w) with value = sum_(j<=N) P_j m1^j +
    L sum_(j<=N) S_j m1^j + tail, and w a bound of the weights of the omitted terms (see as_ellip_tail)."""
    c = [arb(1)]
    for n in range(1, N + 3):
        c.append(c[-1] * (2 * n - 1) / (2 * n))
    d = [2 * arb(2).log()]
    for n in range(N + 2):
        d.append(d[-1] - arb(2) / ((2 * n + 1) * (2 * n + 2)))
    if kind == "K":
        P = [c[n] * c[n] * d[n] for n in range(N + 1)]
        S = [c[n] * c[n] / 2 for n in range(N + 1)]
        w = c[N + 1] * c[N + 1]
    else:
        P = [arb(1)] + [c[n] * c[n + 1] * (d[n] - arb(1) / ((2 * n + 1) * (2 * n + 2))) for n in range(N)]
        S = [arb(0)] + [c[n] * c[n + 1] / 2 for n in range(N)]
        w = c[N] * c[N + 1]
    return P, S, w


def as_ellip_tail(w: arb, N: int):
    """The omitted terms T(m1) = sum_(j>N) w_j m1^j (L/2 + e_j) of either series, as a function for the prover.
    The weights decrease (c_n decreases) so 0 < w_j <= w, and 0 < e_j <= 2 ln 2 (d_n decreases to 0 and
    d_n - 1/((2n+1)(2n+2)) > 0 because d_n = 2 sum_(k>n) 1/((2k-1) 2k)). Hence for 0 < m1 <= q < 1, L <= Lmax:
        0 <= T <= w q^(N+1)/(1 - q) (Lmax/2 + 2 ln 2),
        |T'| <= w sum_(j>N) j q^(j-1) (Lmax/2 + 2 ln 2) <= w (N + 1) q^N/(1 - q)^2 (Lmax/2 + 2 ln 2)
    (term by term |j (L/2 + e_j) - 1/2| <= j (L/2 + 2 ln 2), since 2 ln 2 > 1/2 and j >= 1; and
    sum_(j>N) j q^(j-1) = d/dq [q^(N+1)/(1 - q)] <= (N + 1) q^N/(1 - q)^2)."""
    def parts(z):
        z = acb(z)
        lo, q = arb(z.real.lower()), arb(z.real.upper())
        if not (z.imag.is_zero() and lo > 0 and q < 1):
            raise ValueError("the series tail needs a real ball inside (0, 1)")
        return q, (-lo.log()) / 2 + 2 * arb(2).log()

    def f(z):
        q, c = parts(z)
        return acb((w * q ** (N + 1) / (1 - q) * c).union(arb(0)))

    def df(z):
        q, c = parts(z)
        return acb(arb(0, 1) * (w * (N + 1) * q ** N / ((1 - q) * (1 - q)) * c))
    return smooth(f, df)


def as_ellip_error_series(kind: str, coefs, N: int = AS_ELLIP_TERMS):
    """approx - exact for 0 < m1 < 1 with the exact function written by its expansion about m = 1, so that the
    difference is formed coefficient by coefficient before any evaluation (no cancellation):
        approx - exact = sum_j (A_j - P_j) m1^j + L sum_j (B_j - S_j) m1^j - T(m1),    L = ln(1/m1)."""
    cache = {}

    def parts():
        if ctx.prec not in cache:                            # the coefficient balls at the working precision
            P, S, w = as_ellip_series(kind, N)
            A = [arb(a) for a in coefs[0]] + [arb(0)] * (N + 1)
            B = [arb(b) for b in coefs[1]] + [arb(0)] * (N + 1)
            cache[ctx.prec] = (as_tpoly([A[j] - P[j] for j in range(N + 1)]),
                               as_tpoly([B[j] - S[j] for j in range(N + 1)]), as_ellip_tail(w, N))
        return cache[ctx.prec]

    def h(env):
        m1 = env["m1"]
        dP, dS, tail = parts()
        return dP(m1) - dS(m1) * m1.log() - tail(m1)
    return h


def as_ellip_small_lemma(kind: str, coefs, delta: float, N: int = AS_ELLIP_TERMS) -> dict:
    """|approx - exact| for 0 < m1 <= delta (delta <= 1/e), that is 1 - delta <= m < 1.
    Lemma. With the notation of as_ellip_error_series, B_0 = S_0 exactly (1/2 for K, 0 for E; checked), so
        |exact - approx| <= sum_(j>=0) |P_j - A_j| m1^j + L sum_(j>=1) |S_j - B_j| m1^j + T(m1).
    For j >= 1, m1^j ln(1/m1) increases on (0, exp(-1/j)), which contains (0, 1/e]; so every term is largest at
    m1 = delta, and T(m1) <= w delta^(N+1)/(1 - delta) (ln(1/delta)/2 + 2 ln 2) by the same monotonicity."""
    dl = arb(repr(delta))
    if not dl < (-arb(1)).exp():
        raise ValueError("the lemma is stated for delta < 1/e")
    P, S, w = as_ellip_series(kind, N)
    A = [arb(a) for a in coefs[0]] + [arb(0)] * (N + 1)
    B = [arb(b) for b in coefs[1]] + [arb(0)] * (N + 1)
    if not (B[0] - S[0]).is_zero():
        raise ValueError("the coefficient of ln(1/m1) at m1 = 0 must be exact (1/2 for K, 0 for E)")
    L = -dl.log()
    b = sum((abs(P[j] - A[j]) * dl ** j for j in range(N + 1)), arb(0))
    b = b + L * sum((abs(S[j] - B[j]) * dl ** j for j in range(1, N + 1)), arb(0))
    b = b + w * dl ** (N + 1) / (1 - dl) * (L / 2 + 2 * arb(2).log())
    return {"range": f"0 < m1 <= {delta:g} (m >= 1 - {delta:g})", "bound": as_up(b)}


# ----------------------------------------------------------------------------- gamma function (A&S p. 257)
# 6.1.35, 6.1.36, "Polynomial Approximations", 0 <= x <= 1, footnote: from C. Hastings, Jr., 1955.

AS_6_1_35 = ("1", "-0.5748646", "0.9512363", "-0.6998588", "0.4245549", "-0.1010678")
AS_6_1_36 = ("1", "-0.577191652", "0.988205891", "-0.897056937", "0.918206857", "-0.756704078", "0.482199394",
             "-0.193527818", "0.035868343")


def as_dgamma_ball(z: acb) -> acb:
    """Gamma'(y) = Gamma(y) psi(y) on a real ball right of 0. Gamma'' (y) = integral_0^oo u^(y-1) (ln u)^2
    exp(-u) du > 0, so Gamma' is increasing on (0, oo): its two end values enclose it."""
    z = acb(z)
    if not (z.imag.is_zero() and z.real > 0):
        raise ValueError("Gamma' here needs a real ball right of 0")
    return _mono(lambda w: w.gamma() * w.digamma(), z)


def as_gamma_ball(z: acb) -> acb:
    """Gamma(y) on a real ball right of 0 by the mean-value form Gamma(mid) + Gamma'(ball) (ball - mid)."""
    z = acb(z)
    if z.real.is_exact():
        return z.gamma()
    m = acb(z.real.mid())
    return m.gamma() + as_dgamma_ball(z) * (z - m)


as_gamma = smooth(as_gamma_ball, as_dgamma_ball)


def as_gamma1_exact(env):
    """Gamma(x + 1) = x!."""
    return as_gamma(env["x"] + 1)


def as_gamma1_poly(coefs):
    """A&S 6.1.35 / 6.1.36: Gamma(x + 1) ~ 1 + a1 x + a2 x^2 + ... (0 <= x <= 1)."""
    p = as_tpoly(coefs)
    return lambda env: p(env["x"])


# ----------------------------------------------------------------------------- elementary functions (A&S chapter 4)
# Logarithm, p. 68-69: 4.1.41 - 4.1.44 (Hastings 1955). Exponential, p. 71: 4.2.43 - 4.2.45 (B. Carlson and
# M. Goldstein, Los Alamos LA-1943, 1955), 4.2.46 - 4.2.47 (Hastings 1955). Circular functions, p. 76: 4.3.96 -
# 4.3.103 (Carlson and Goldstein 1955). Inverse circular functions, p. 81: 4.4.45 - 4.4.47 (Hastings 1955), 4.4.48
# (Hastings, Note 143, MTAC 1953), 4.4.49 (Carlson and Goldstein 1955). Coefficient lists start at the constant term.

AS_4_1_41 = ("0", "0.86304", "0", "0.36415")                                                   # odd, in t
AS_4_1_42 = ("0", "0.868591718", "0", "0.289335524", "0", "0.177522071", "0", "0.094376476", "0", "0.191337714")
AS_4_1_43 = ("0", "0.99949556", "-0.49190896", "0.28947478", "-0.13606275", "0.03215845")
AS_4_1_44 = ("0", "0.9999964239", "-0.4998741238", "0.3317990258", "-0.2407338084", "0.1676540711",
             "-0.0953293897", "0.0360884937", "-0.0064535442")
AS_4_2_43 = ("1", "-0.9664", "0.3536")
AS_4_2_44 = ("1", "-0.9998684", "0.4982926", "-0.1595332", "0.0293641")
AS_4_2_45 = ("1", "-0.9999999995", "0.4999999206", "-0.1666653019", "4.16573475e-2", "-0.0083013598",
             "0.0013298820", "-0.0001413161")
AS_4_2_46 = ("1", "1.1499196", "0.6774323", "0.2080030", "0.1268089")
AS_4_2_47 = ("1", "1.15129277603", "0.66273088429", "0.25439357484", "0.07295173666", "0.01742111988",
             "0.00255491796", "0.00093264267")
AS_4_3_96 = ("1", "-0.16605", "0.00761")                                                       # in x^2, as below
AS_4_3_97 = ("1", "-0.1666666664", "0.0083333315", "-0.0001984090", "0.0000027526", "-0.0000000239")
AS_4_3_98 = ("1", "-0.49670", "0.03705")
AS_4_3_99 = ("1", "-0.4999999963", "4.16666418e-2", "-0.0013888397", "0.0000247609", "-0.0000002605")
AS_4_3_100 = ("1", "0.31755", "0.20330")
AS_4_3_101 = ("1", "0.3333314036", "0.1333923995", "0.0533740603", "0.0245650893", "0.0029005250", "0.0095168091")
AS_4_3_102 = ("1", "-0.332867", "-0.024369")
AS_4_3_103 = ("1", "-0.3333333410", "-0.0222220287", "-0.0021177168", "-0.0002078504", "-0.0000262619")
AS_4_4_45 = ("1.5707288", "-0.2121144", "0.0742610", "-0.0187293")
AS_4_4_46 = ("1.5707963050", "-0.2145988016", "0.0889789874", "-0.0501743046", "0.0308918810", "-0.0170881256",
             "0.0066700901", "-0.0012624911")
AS_4_4_47 = ("0", "0.9998660", "0", "-0.3302995", "0", "0.1801410", "0", "-0.0851330", "0", "0.0208351")
AS_4_4_48 = "0.28"
AS_4_4_49 = ("1", "-0.3333314528", "0.1999355085", "-0.1420889944", "0.1065626393", "-0.0752896400", "4.29096138e-2",
             "-0.0161657367", "0.0028662257")                                                  # in x^2
AS_SERIES_TERMS = 30
AS_SERIES_Y = {"sinc": "2.5", "cos": "2.5", "tanx": "0.62", "xcot": "0.62", "expm": "0.7"}


def as_log10_error(coefs):
    """4.1.41 / 4.1.42: log10 x ~ a1 t + a3 t^3 + ..., t = (x - 1)/(x + 1), 1/sqrt 10 <= x <= sqrt 10.
    The sweep is over s in [-1, 1] with x = 10^(s/2) (a bijection onto the stated range, with exact end points):
    log10 x = s/2 and t = (10^(s/2) - 1)/(10^(s/2) + 1) = tanh(s ln(10)/4). Returns approx - exact."""
    p = as_tpoly(coefs)

    def h(env):
        s = env["s"]
        return p((s * acb(arb(10).log() / 4)).tanh()) - s / 2
    return h


def as_ln1p_error(coefs):
    """4.1.43 / 4.1.44: ln(1 + x) ~ a1 x + ... on 0 <= x <= 1. approx - exact."""
    p = as_tpoly(coefs)
    return lambda env: p(env["x"]) - (1 + env["x"]).log()


def as_pow10_error(coefs):
    """4.2.46 / 4.2.47: 10^x ~ (1 + a1 x + ...)^2 on 0 <= x <= 1. approx - exact, 10^x = exp(x ln 10)."""
    p = as_tpoly(coefs)

    def h(env):
        x = env["x"]
        return p(x) ** 2 - (x * acb(arb(10).log())).exp()
    return h


def as_series_term(kind: str, n: int) -> arb:
    """The coefficient c_n of the power series f(v) = sum_(n>=0) c_n v^n of
      sinc: sin(x)/x in v = x^2, c_n = (-1)^n/(2n+1)!            (A&S 4.3.65)
      cos:  cos x in v = x^2,     c_n = (-1)^n/(2n)!              (A&S 4.3.66)
      expm: exp(-v),              c_n = (-1)^n/n!                 (A&S 4.2.1)
      xcot: x cot x in v = x^2,   c_0 = 1, c_n = -2 zeta(2n)/pi^(2n): the partial fractions cot x = 1/x +
            2x sum_(k>=1) 1/(x^2 - k^2 pi^2) (A&S 4.3.91) expanded in powers of x^2/(k^2 pi^2), |x| < pi
      tanx: tan(x)/x in v = x^2,  c_n = 2 (4/pi^2)^(n+1) lam(2n+2), lam(s) = (1 - 2^-s) zeta(s) = sum_(k>=0)
            (2k+1)^-s: tan x = cot x - 2 cot 2x and 4.3.91 give tan x = sum_(k>=0) 8x/((2k+1)^2 pi^2 - 4x^2)
            (the even terms cancel), expanded in powers of 4x^2/((2k+1)^2 pi^2), |x| < pi/2.
    (These are the Bernoulli-number coefficients of A&S 4.3.70 and 4.3.67, by zeta(2n) = (2 pi)^(2n) |B_2n|/(2
    (2n)!); the tests compare the sums with tan and cot computed independently.)"""
    sign = arb(-1 if n % 2 else 1)
    if kind == "sinc":
        return sign / arb(2 * n + 1).gamma() / (2 * n + 1)               # (2n+1)! = (2n+1) Gamma(2n+1)
    if kind == "cos":
        return sign / arb(2 * n + 1).gamma()                             # (2n)! = Gamma(2n+1)
    if kind == "expm":
        return sign / arb(n + 1).gamma()
    if kind == "tanx":
        s = 2 * n + 2
        return 2 * (4 / (arb.pi() * arb.pi())) ** (n + 1) * (1 - arb(2) ** (-s)) * arb(s).zeta()
    if kind == "xcot":
        return arb(1) if n == 0 else -2 * arb(2 * n).zeta() / arb.pi() ** (2 * n)
    raise ValueError(kind)


def as_series_ratio(kind: str, N: int) -> arb:
    """An upper bound of |c_(n+1)/c_n| for every n >= N + 1: sinc 1/((2n+2)(2n+3)), cos 1/((2n+1)(2n+2)), expm
    1/(n+1), each largest at n = N + 1; tanx (4/pi^2) lam(2n+4)/lam(2n+2) <= 4/pi^2 and xcot zeta(2n+2)/(pi^2
    zeta(2n)) <= 1/pi^2, because lam and zeta decrease."""
    n = N + 1
    if kind == "sinc":
        return arb(1) / ((2 * n + 2) * (2 * n + 3))
    if kind == "cos":
        return arb(1) / ((2 * n + 1) * (2 * n + 2))
    if kind == "expm":
        return arb(1) / (n + 1)
    if kind == "tanx":
        return 4 / (arb.pi() * arb.pi())
    if kind == "xcot":
        return 1 / (arb.pi() * arb.pi())
    raise ValueError(kind)


def as_series_tail(kind: str, N: int):
    """The omitted terms T(v) = sum_(n>N) c_n v^n as a function for the prover, on |v| <= Y = AS_SERIES_Y[kind].
    Lemma. With rho >= |c_(n+1)/c_n| for n >= N + 1 (as_series_ratio) and q = rho Y < 1:
        |T(v)|  <= |c_(N+1)| Y^(N+1) (1 + q + q^2 + ...) = |c_(N+1)| Y^(N+1)/(1 - q),
        |T'(v)| <= sum_(n>N) n |c_n| Y^(n-1) <= |c_(N+1)| Y^N sum_(j>=0) (N + 1 + j) q^j
                 = |c_(N+1)| Y^N [(N + 1)/(1 - q) + q/(1 - q)^2]."""
    Y = arb(AS_SERIES_Y[kind])
    q = as_series_ratio(kind, N) * Y
    if not q < 1:
        raise ValueError("the series tail needs rho Y < 1")
    c = abs(as_series_term(kind, N + 1))
    T = c * Y ** (N + 1) / (1 - q)
    T1 = c * Y ** N * ((N + 1) / (1 - q) + q / ((1 - q) * (1 - q)))

    def check(z):
        z = acb(z)
        if not (z.imag.is_zero() and abs(z.real) <= Y):
            raise ValueError("the series is enclosed only on |v| <= Y")
    def f(z):
        check(z)
        return acb(arb(0, 1) * T)

    def df(z):
        check(z)
        return acb(arb(0, 1) * T1)
    return smooth(f, df)


def as_series_error(kind: str, coefs, N: int = AS_SERIES_TERMS):
    """approx(v) - f(v) for a polynomial approximation sum_k coefs[k] v^k of one of the functions of
    as_series_term, with the difference formed coefficient by coefficient before any evaluation:
        approx - f = sum_(n<=N) (a_n - c_n) v^n - T(v)        (a_n = 0 beyond the polynomial's degree).
    No quotient 0/0 is formed at v = 0 and no two nearly equal numbers are subtracted. coefs = () gives -f."""
    cache = {}

    def parts():
        if ctx.prec not in cache:
            a = [arb(c) for c in coefs] + [arb(0)] * (N + 1)
            cache[ctx.prec] = (as_tpoly([a[n] - as_series_term(kind, n) for n in range(N + 1)]),
                               as_series_tail(kind, N))
        return cache[ctx.prec]

    def h(v):
        d, tail = parts()
        return d(v) - tail(v)
    return h


def as_series_v(kind: str, s):
    """The series variable from the sweep variable s in [0, 1]: x = s pi/2 (sinc, cos), x = s pi/4 (tanx, xcot),
    v = x^2; and v = x = s ln 2 (expm). The end s = 1 is the end of the stated range exactly."""
    if kind == "expm":
        return s * acb(arb(2).log())
    x = s * acb(arb.pi() / (2 if kind in ("sinc", "cos") else 4))
    return x * x


def as_series_abs_error(kind: str, coefs, N: int = AS_SERIES_TERMS):
    """approx - exact over the sweep variable env['s'] in [0, 1] (4.2.43 - 4.2.45, 4.3.96 - 4.3.103)."""
    h = as_series_error(kind, coefs, N)
    return lambda env: h(as_series_v(kind, env["s"]))


def as_series_exact(kind: str, s) -> acb:
    """The exact function at the sweep value s (a ball), from the series: for the tests."""
    return -as_series_error(kind, ())(as_series_v(kind, acb(s)))


def as_asin_error(coefs):
    """4.4.45 / 4.4.46: arcsin x ~ pi/2 - sqrt(1 - x) (a0 + a1 x + ...) on 0 <= x <= 1.
    The sweep is over u = sqrt(1 - x) in [0, 1] (a bijection; x = 1 - u^2). With x = cos(theta), 0 <= theta <=
    pi/2: tan(theta/2) = sqrt((1 - x)/(1 + x)) = u/sqrt(2 - u^2), so arcsin x = pi/2 - theta = pi/2 -
    2 arctan(u/sqrt(2 - u^2)), and  approx - exact = 2 arctan(u/sqrt(2 - u^2)) - u (a0 + a1 x + ...): the
    square-root singularity at x = 1 is gone and pi/2 has cancelled exactly."""
    p = as_tpoly(coefs)

    def h(env):
        u = env["u"]
        uu = u * u
        return 2 * (u / (2 - uu).sqrt()).atan() - u * p(1 - uu)
    return h


def as_atan_poly_error(coefs):
    """4.4.47: arctan x ~ a1 x + a3 x^3 + ... on -1 <= x <= 1. approx - exact."""
    p = as_tpoly(coefs)
    return lambda env: p(env["x"]) - env["x"].atan()


def as_atan_rat_error(c=AS_4_4_48):
    """4.4.48: arctan x ~ x/(1 + 0.28 x^2) on -1 <= x <= 1. approx - exact."""
    def h(env):
        x = env["x"]
        return x / (1 + as_n(c) * x * x) - x.atan()
    return h


def as_atanc_point(w: acb) -> acb:
    w = acb(w)
    return acb(1) if w.real.is_zero() else w.atan() / w


def as_phi_point(w: acb) -> acb:
    w = acb(w)
    return w.atan() - w / (1 + w * w)


def as_atanc_ball(z: acb) -> acb:
    """g(x) = arctan(x)/x = integral_0^1 dt/(1 + x^2 t^2) (g(0) = 1) on a real ball: even, and decreasing in |x|
    (the integrand is), so on a ball in x >= 0 its end values enclose it; a ball reaching below 0 is enclosed by
    [g(largest |x|), 1]."""
    z = acb(z)
    if not z.imag.is_zero():
        raise ValueError("arctan(x)/x here needs a real ball")
    lo, hi = arb(z.real.lower()), arb(z.real.upper())
    if lo >= 0:
        return _mono(as_atanc_point, z)
    top = abs(lo).max(abs(hi))
    return acb(as_atanc_point(acb(arb(top.upper()))).real.union(arb(1)))


def as_datanc_ball(z: acb) -> acb:
    """g'(x) = (x/(1 + x^2) - arctan x)/x^2 = -phi(x)/x^2 on a real ball, phi(x) = arctan x - x/(1 + x^2) =
    integral_0^x 2u^2/(1 + u^2)^2 du. phi is odd and increasing, 0 <= phi(x) <= (2/3) x^3 for x >= 0 (the
    integrand is at most 2u^2), and g' is odd. For 0 <= a <= x <= b:
        -min(phi(b)/a^2, (2/3) b) <= g'(x) <= -phi(a)/b^2          (phi(x)/x^2 <= phi(b)/a^2 and <= (2/3) x).
    A ball reaching below 0 is enclosed by [-(2/3) B, (2/3) B], B its largest |x|."""
    z = acb(z)
    if not z.imag.is_zero():
        raise ValueError("arctan(x)/x here needs a real ball")
    lo, hi = arb(z.real.lower()), arb(z.real.upper())
    two3 = arb(2) / 3
    if not lo >= 0:
        B = arb(abs(lo).max(abs(hi)).upper())
        return acb(arb(0, 1) * (two3 * B))
    low = two3 * hi
    if lo > 0:
        low = low.min(as_phi_point(acb(hi)).real / (lo * lo))
    high = as_phi_point(acb(lo)).real / (hi * hi) if hi > 0 else arb(0)
    return acb((-low).union(-high))


as_atanc = smooth(as_atanc_ball, as_datanc_ball)


def as_atanc_error(coefs):
    """4.4.49: arctan(x)/x ~ 1 + a2 x^2 + ... + a16 x^16 on 0 <= x <= 1 (coefs in x^2). approx - exact."""
    p = as_tpoly(coefs)

    def h(env):
        x = env["x"]
        return p(x * x) - as_atanc(x)
    return h


# ====================================================================================================================
# Section `bessel`: Handbook approximations (Abramowitz and Stegun): Bessel and Kelvin functions
# ====================================================================================================================

"""Batch 4, area `bessel`: the polynomial approximations of Bessel and Kelvin functions printed in Abramowitz and
Stegun, Handbook of Mathematical Functions (1964): 9.4.1 to 9.4.6 and 9.8.1 to 9.8.8 (from E. E. Allen, 1954 and
1956) and 9.11.1 to 9.11.8 (Kelvin functions), each with the bound of |epsilon| printed under it. Coefficients,
ranges and bounds were read from the scanned pages 369, 370, 378, 379, 384 and 385 (the scan of the handbook at
personal.math.ubc.ca/~cbm/aands/).

The handbook writes every formula as  quantity = polynomial + epsilon,  so epsilon is an ABSOLUTE error of the
quantity on the left-hand side (J0, x^-1 J1, x Y1, x^(1/2) e^-x I0, f0, theta0, ber x, ...): that is what is proven.

Two families.

(A) Ranges that reach 0 (9.4.1, 9.4.2, 9.4.4, 9.4.5, 9.8.1, 9.8.3, 9.8.5, 9.8.7, 9.11.1 to 9.11.8). The quantity
    left after the printed logarithmic terms is an entire function of x with a classical power series
    (bs_entire_coeffs): the series is summed to BS_TERMS terms with a proven tail (bs_entire_tail), so nothing is
    singular at x = 0 and the box prover covers the closed range.

(B) Ranges that run to infinity (9.4.3, 9.4.6, 9.8.2, 9.8.4, 9.8.6, 9.8.8). The exact quantity is built from Arb's
    Bessel functions at points; on a box it is enclosed by Taylor's theorem about the midpoint (bs_taylor), the
    remainder coefficient enclosed through complete monotonicity (bs_cm_hull). Beyond x = 1000 a written lemma takes
    over (bs_tail_k, bs_tail_i, bs_tail_f, bs_tail_theta), from the proven remainder bounds of the Hankel-type
    expansions in DLMF 10.40(ii), 10.40(iii) and 10.18(iii).

Every error here is about 1e-8 while the two sides are of order 1, so the difference is always formed coefficient
by coefficient in a Taylor expansion at a point (where 192-bit arithmetic absorbs the cancellation) and never as a
difference of two wide enclosures.
"""

# ----------------------------------------------------------------------------- printed coefficients
# Each tuple: the coefficients in the order printed (ascending powers). 9.4.x small range: powers of (x/3)^2;
# 9.8.1, 9.8.3: powers of t^2, t = x/3.75; 9.8.5, 9.8.7: powers of (x/2)^2; large range: powers of 3/x (9.4.3,
# 9.4.6), of 1/t = 3.75/x (9.8.2, 9.8.4), of 2/x (9.8.6, 9.8.8).
BS_9_4_1 = ("1", "-2.2499997", "1.2656208", "-0.3163866", "0.0444479", "-0.0039444", "0.0002100")
BS_9_4_2 = ("0.36746691", "0.60559366", "-0.74350384", "0.25300117", "-0.04261214", "0.00427916", "-0.00024846")
BS_9_4_3_F = ("0.79788456", "-0.00000077", "-0.00552740", "-0.00009512", "0.00137237", "-0.00072805", "0.00014476")
BS_9_4_3_T = ("-0.78539816", "-0.04166397", "-0.00003954", "0.00262573", "-0.00054125", "-0.00029333",
              "0.00013558")
BS_9_4_4 = ("0.5", "-0.56249985", "0.21093573", "-0.03954289", "0.00443319", "-0.00031761", "0.00001109")
BS_9_4_5 = ("-0.6366198", "0.2212091", "2.1682709", "-1.3164827", "0.3123951", "-0.0400976", "0.0027873")
BS_9_4_6_F = ("0.79788456", "0.00000156", "0.01659667", "0.00017105", "-0.00249511", "0.00113653", "-0.00020033")
BS_9_4_6_T = ("-2.35619449", "0.12499612", "0.00005650", "-0.00637879", "0.00074348", "0.00079824", "-0.00029166")
BS_9_8_1 = ("1", "3.5156229", "3.0899424", "1.2067492", "0.2659732", "0.0360768", "0.0045813")
BS_9_8_2 = ("0.39894228", "0.01328592", "0.00225319", "-0.00157565", "0.00916281", "-0.02057706", "0.02635537",
            "-0.01647633", "0.00392377")
BS_9_8_3 = ("0.5", "0.87890594", "0.51498869", "0.15084934", "0.02658733", "0.00301532", "0.00032411")
BS_9_8_4 = ("0.39894228", "-0.03988024", "-0.00362018", "0.00163801", "-0.01031555", "0.02282967", "-0.02895312",
            "0.01787654", "-0.00420059")
BS_9_8_5 = ("-0.57721566", "0.42278420", "0.23069756", "0.03488590", "0.00262698", "0.00010750", "0.00000740")
BS_9_8_6 = ("1.25331414", "-0.07832358", "0.02189568", "-0.01062446", "0.00587872", "-0.00251540", "0.00053208")
BS_9_8_7 = ("1", "0.15443144", "-0.67278579", "-0.18156897", "-0.01919402", "-0.00110404", "-0.00004686")
BS_9_8_8 = ("1.25331414", "0.23498619", "-0.03655620", "0.01504268", "-0.00780353", "0.00325614", "-0.00068245")

# Kelvin functions, 9.11.1 to 9.11.8: every second power of u = (x/8)^2 (see BS_SMALL for the first power).
BS_9_11_1 = ("1", "-64", "113.77777774", "-32.36345652", "2.64191397", "-0.08349609", "0.00122552", "-0.00000901")
BS_9_11_2 = ("16", "-113.77777774", "72.81777742", "-10.56765779", "0.52185615", "-0.01103667", "0.00011346")
BS_9_11_3 = ("-0.57721566", "-59.05819744", "171.36272133", "-60.60977451", "5.65539121", "-0.19636347",
             "0.00309699", "-0.00002458")
BS_9_11_4 = ("6.76454936", "-142.91827687", "124.23569650", "-21.30060904", "1.17509064", "-0.02695875",
             "0.00029532")
BS_9_11_5 = ("-4", "14.22222222", "-6.06814810", "0.66047849", "-0.02609253", "0.00045957", "-0.00000394")
BS_9_11_6 = ("0.5", "-10.66666666", "11.37777772", "-2.31167514", "0.14677204", "-0.00379386", "0.00004609")
BS_9_11_7 = ("-3.69113734", "21.42034017", "-11.36433272", "1.41384780", "-0.06136358", "0.00116137",
             "-0.00001075")
BS_9_11_8 = ("0.21139217", "-13.39858846", "19.41182758", "-4.65950823", "0.33049424", "-0.00926707", "0.00011997")

BS_ORDER = 16          # order of the Taylor expansions used on a box
BS_TERMS = 40          # terms of the power series of the entire functions of family (A)
BS_X_LEMMA = 1000      # the lemmas of family (B) cover x >= BS_X_LEMMA

# family (A): number -> (printed coefficients, the scale c, the entire function, the end of the range, first, step,
# odd): the printed expression is  [x if odd else 1] * sum_k coefs[k] u^(first + step k),  u = (x/c)^2.
BS_SMALL = {"9.4.1": (BS_9_4_1, "3", "j0", 3.0, 0, 1, False), "9.4.2": (BS_9_4_2, "3", "y0", 3.0, 0, 1, False),
            "9.4.4": (BS_9_4_4, "3", "j1x", 3.0, 0, 1, False), "9.4.5": (BS_9_4_5, "3", "y1", 3.0, 0, 1, False),
            "9.8.1": (BS_9_8_1, "3.75", "i0", 3.75, 0, 1, False), "9.8.3": (BS_9_8_3, "3.75", "i1x", 3.75, 0, 1, False),
            "9.8.5": (BS_9_8_5, "2", "k0", 2.0, 0, 1, False), "9.8.7": (BS_9_8_7, "2", "k1", 2.0, 0, 1, False),
            "9.11.1": (BS_9_11_1, "8", "ber", 8.0, 0, 2, False), "9.11.2": (BS_9_11_2, "8", "bei", 8.0, 1, 2, False),
            "9.11.3": (BS_9_11_3, "8", "ker", 8.0, 0, 2, False), "9.11.4": (BS_9_11_4, "8", "kei", 8.0, 1, 2, False),
            "9.11.5": (BS_9_11_5, "8", "ber'", 8.0, 1, 2, True), "9.11.6": (BS_9_11_6, "8", "bei'", 8.0, 0, 2, True),
            "9.11.7": (BS_9_11_7, "8", "ker'", 8.0, 1, 2, True), "9.11.8": (BS_9_11_8, "8", "kei'", 8.0, 0, 2, True)}
# family (B): number -> (printed coefficients, the scale c in c/x, the exact quantity, the start of the range)
BS_LARGE = {"9.4.3f": (BS_9_4_3_F, "3", "f0", 3.0), "9.4.3t": (BS_9_4_3_T, "3", "theta0", 3.0),
            "9.4.6f": (BS_9_4_6_F, "3", "f1", 3.0), "9.4.6t": (BS_9_4_6_T, "3", "theta1", 3.0),
            "9.8.2": (BS_9_8_2, "3.75", "i0", 3.75), "9.8.4": (BS_9_8_4, "3.75", "i1", 3.75),
            "9.8.6": (BS_9_8_6, "2", "k0", 2.0), "9.8.8": (BS_9_8_8, "2", "k1", 2.0)}


def bs_n(s) -> arb:
    """A decimal number as a ball that contains it exactly as written."""
    return arb(s)


def bs_horner(coefs, z):
    """sum coefs[k] z^k (z a ball or a power series)."""
    s = coefs[-1] + 0 * z
    for c in reversed(coefs[:-1]):
        s = s * z + c
    return s


# ----------------------------------------------------------------------------- Taylor's theorem on a box
def bs_taylor(ser, order: int = BS_ORDER, pad=None):
    """A prover callable env -> h(env['x']) for a real function h given by its Taylor coefficients.

    ser(x, L) returns L balls that enclose the Taylor coefficients h^(k)(xi)/k!, k < L, at EVERY point xi of the
    real ball x (at an exact x: the coefficients there).

    Lemma (Taylor with the Lagrange remainder). Let x = [m - r, m + r] and N = order. For every point p of x there
    are xi, xi' in x with
        h(p)  = sum_{k<N} c_k(m) (p - m)^k + c_N(xi) (p - m)^N,
        h'(p) = sum_{1<=k<N} k c_k(m) (p - m)^(k-1) + N c_N(xi') (p - m)^(N-1),
    c_k = h^(k)/k!. (The second line is the first applied to h' to order N - 1: its remainder coefficient is
    h^(N)(xi')/(N-1)! = N c_N(xi').) So with T = [-r, r], C_N = ser(x, N + 1)[N] and the point coefficients
    c_k(m) = ser(m, N)[k], Horner evaluation of the two right-hand sides in ball arithmetic encloses h and h' on
    the whole of x. The coefficients c_k(m) are those of the DIFFERENCE approximation - exact at a point, so the
    cancellation between the two sides (errors near 1e-8 of quantities of order 1) happens in point arithmetic.

    A narrow ball (radius below 2^-80) is evaluated directly: ser(x, 2) gives h and h' on it.

    pad = (t0, t1, xmax): a part of h that is not in ser (the tail of a power series) with |tail| <= t0 and
    |tail'| <= t1 for |x| <= xmax; it is added as +/- t0 and +/- t1, and a ball that leaves |x| <= xmax is refused
    (ValueError: the prover splits the box or stops)."""
    memo = {}

    def both(z):
        z = acb(z)
        if not z.imag.is_zero() or not z.is_finite():
            raise ValueError("a finite real ball is needed")
        x = z.real
        m, r = arb(x.mid()), arb(x.rad())
        key = (ctx.prec, m.man_exp(), r.man_exp())
        if key in memo:
            return memo[key]
        if r < arb(2) ** -80:
            s = ser(x, 2)
            v, d = arb(s[0]), arb(s[1])
        else:
            p = ser(m, order)
            R = arb(ser(x, order + 1)[order])
            T = x - m
            v = R
            for k in reversed(range(order)):
                v = v * T + p[k]
            d = order * R
            for k in reversed(range(1, order)):
                d = d * T + k * p[k]
        if pad is not None:
            t0, t1, xmax = pad()
            if not abs(x) <= xmax:
                raise ValueError("outside the range of the tail bound")
            v, d = v + arb(0, t0), d + arb(0, t1)
        if not (v.is_finite() and d.is_finite()):
            raise ValueError("not enclosed on this ball")
        memo.clear()
        memo[key] = (acb(v), acb(d))
        return memo[key]

    f = C.smooth(lambda z: both(z)[0], lambda z: both(z)[1])
    return lambda env: f(env["x"])


# ----------------------------------------------------------------------------- family (A): entire functions
def bs_entire_coeffs(key: str, K: int = BS_TERMS) -> list:
    """The coefficients e_0 .. e_K of y^k, y = x^2/4, in the power series of the entire function `key`
    (gamma = Euler's constant, H_k = 1 + 1/2 + ... + 1/k, H_0 = 0):

      j0   J0(x)                                  = sum (-1)^k y^k / (k!)^2                    (DLMF 10.2.2)
      j1x  J1(x)/x                                = (1/2) sum (-1)^k y^k / (k! (k+1)!)         (DLMF 10.2.2)
      i0   I0(x)                                  = sum y^k / (k!)^2                           (DLMF 10.25.2)
      i1x  I1(x)/x                                = (1/2) sum y^k / (k! (k+1)!)                (DLMF 10.25.2)
      y0   Y0(x) - (2/pi) ln(x/2) J0(x)           = (2/pi) sum (-1)^k (gamma - H_k) y^k / (k!)^2
                                                                              (DLMF 10.8.2; A&S 9.1.13)
      y1   x Y1(x) - (2/pi) x ln(x/2) J1(x)       = -2/pi - (2/pi) sum_{j>=0} (-1)^j (H_j + H_(j+1) - 2 gamma)
                                                    y^(j+1) / (j! (j+1)!)     (DLMF 10.8.1, n = 1; A&S 9.1.11)
      k0   K0(x) + ln(x/2) I0(x)                  = sum (H_k - gamma) y^k / (k!)^2
                                                                              (DLMF 10.31.2; A&S 9.6.13)
      k1   x K1(x) - x ln(x/2) I1(x)              = 1 - sum_{j>=0} (H_j + H_(j+1) - 2 gamma) y^(j+1) / (j! (j+1)!)
                                                                              (DLMF 10.31.1, n = 1; A&S 9.6.11)
      ber  ber x = Re I0(x e^(i pi/4))            = sum Re(i^k) y^k / (k!)^2                   (DLMF 10.65.2)
      bei  bei x = Im I0(x e^(i pi/4))            = sum Im(i^k) y^k / (k!)^2                   (DLMF 10.65.2)
      ker  ker x + ln(x/2) ber x - (pi/4) bei x   = sum (H_k - gamma) Re(i^k) y^k / (k!)^2     (DLMF 10.65.5)
      kei  kei x + ln(x/2) bei x + (pi/4) ber x   = sum (H_k - gamma) Im(i^k) y^k / (k!)^2     (DLMF 10.65.5)
           (ker x + i kei x = K0(x e^(i pi/4)) (DLMF 10.61.2); put z = x e^(i pi/4) in the k0 line: z^2/4 = i y and
           ln(z/2) = ln(x/2) + i pi/4, then take real and imaginary parts.)

    and for key = "ber'", "bei'", "ker'", "kei'": the coefficients d_j = (j + 1) e_(j+1) / 2 of the series
    S(y) = sum d_j y^j for which the x-derivative of the function above is x S(y) (because d/dx y^k = k y^(k-1) x/2).
    For ker and kei the derivative of the left-hand side is
      ker' x + ln(x/2) ber' x + x^-1 ber x - (pi/4) bei' x,     kei' x + ln(x/2) bei' x + x^-1 bei x + (pi/4) ber' x,
    exactly the quantities the handbook approximates by x times a polynomial in 9.11.7 and 9.11.8.

    (psi(k+1) = H_k - gamma turns the digamma values of the cited formulas into harmonic numbers.) The left-hand
    sides are the quantities the handbook approximates in 9.4.1, 9.4.4, 9.8.1, 9.8.3, 9.4.2, 9.4.5, 9.8.5, 9.8.7 and
    9.11.1 to 9.11.8. Each identity is checked against Arb's Bessel functions in the tests."""
    if key.endswith("'"):
        e = bs_entire_coeffs(key[:-1], K + 1)
        return [(j + 1) * e[j + 1] / 2 for j in range(K + 1)]
    g, pi = arb.const_euler(), arb.pi()
    H = [arb(0)]
    fac = [arb(1)]
    for k in range(1, K + 2):
        H.append(H[-1] + arb(1) / k)
        fac.append(fac[-1] * k)
    out = []
    for k in range(K + 1):
        sg = -1 if k % 2 else 1
        re_i, im_i = (1, 0, -1, 0)[k % 4], (0, 1, 0, -1)[k % 4]          # i^k
        if key == "j0":
            e = sg / fac[k] ** 2
        elif key == "i0":
            e = 1 / fac[k] ** 2
        elif key == "j1x":
            e = sg / (2 * fac[k] * fac[k + 1])
        elif key == "i1x":
            e = 1 / (2 * fac[k] * fac[k + 1])
        elif key == "y0":
            e = 2 / pi * sg * (g - H[k]) / fac[k] ** 2
        elif key == "k0":
            e = (H[k] - g) / fac[k] ** 2
        elif key == "ber":
            e = re_i / fac[k] ** 2
        elif key == "bei":
            e = im_i / fac[k] ** 2
        elif key == "ker":
            e = re_i * (H[k] - g) / fac[k] ** 2
        elif key == "kei":
            e = im_i * (H[k] - g) / fac[k] ** 2
        elif key in ("y1", "k1"):
            if k == 0:
                e = -2 / pi if key == "y1" else arb(1)
            else:
                j = k - 1
                e = -(H[j] + H[j + 1] - 2 * g) / (fac[j] * fac[j + 1])
                if key == "y1":
                    e = 2 / pi * (-sg) * e          # (-1)^j = -(-1)^k
        else:
            raise KeyError(key)
        out.append(e)
    return out


def bs_entire_tail(xmax: float, K: int = BS_TERMS, odd: bool = False) -> tuple:
    """(t0, t1): for |x| <= xmax and each of the series of bs_entire_coeffs, with tail(x) = sum_{j>K} e_j y^j
    (y = x^2/4):   |tail| <= t0 and |tail'| <= t1;   with odd=True the same for x tail(x) (the derivative series).

    Lemma. For j >= 1 every one of the series has |e_j| <= 2/((j-1)!)^2: for j0, i0, j1x, i1x, ber, bei this is
    1/(j!)^2 or less; for y0, k0, ker, kei it is at most |gamma - H_j|/(j!)^2 <= H_j/(j!)^2 <= j/(j!)^2
    (0 < gamma < 1 <= H_j <= j, and 2/pi < 1); for y1, k1 it is |H_(j-1) + H_j - 2 gamma|/((j-1)! j!)
    <= 2 H_j/((j-1)! j!) <= 2/((j-1)!)^2; for the four derivative series d_j = (j+1) e_(j+1)/2 with
    |e_(j+1)| <= (j+1)/((j+1)!)^2 gives |d_j| <= (j+1)/(2 (j!)^2) <= 2/((j-1)!)^2.
    Hence with Y = xmax^2/4 and q = Y/(K+1)^2 < 1/2:
        sum_{j>K} |e_j| y^j <= 2 Y sum_{i>=K} Y^i/(i!)^2 <= 2 Y^(K+1) / ((K!)^2 (1 - q)),
    the ratio of consecutive terms Y/(i+1)^2 being at most q. And d/dx y^j = j y^(j-1) x/2, so
        |tail'| <= xmax sum_{i>=K} (i+1) Y^i/(i!)^2 <= xmax (K+1) Y^K / ((K!)^2 (1 - 2q)),
    the ratio of consecutive terms ((i+2)/(i+1)) Y/(i+1)^2 being at most 2q < 1.
    For x tail(x): |x tail| <= xmax t0 and |(x tail)'| <= t0 + xmax t1."""
    X = arb(repr(float(xmax)))
    Y = X * X / 4
    q = Y / (K + 1) ** 2
    if not 2 * q < 1:
        raise ValueError("more terms are needed for this range")
    kf2 = arb(math.factorial(K)) ** 2
    t0 = 2 * Y ** (K + 1) / (kf2 * (1 - q))
    t1 = X * (K + 1) * Y ** K / (kf2 * (1 - 2 * q))
    if odd:
        t0, t1 = X * t0, t0 + X * t1
    return arb(t0.upper()), arb(t1.upper())


def bs_spread(coefs, first: int, step: int) -> list:
    """The coefficient list of sum_k coefs[k] u^(first + step k) as a dense polynomial in u."""
    out = [arb(0)] * (first + step * (len(coefs) - 1) + 1)
    for k, c in enumerate(coefs):
        out[first + step * k] = bs_n(c)
    return out


def bs_small_series(number: str, coefs=None, K: int = BS_TERMS):
    """ser(x, L) for h(x) = printed expression - (the first K + 1 terms of the entire function), for the
    small-range formula `number`: the Taylor coefficients of this polynomial at x, by Horner's rule in power-series
    arithmetic (Arb's arb_series, which encloses the coefficients for every point of a ball x)."""
    printed, scale, key, _, first, step, odd = BS_SMALL[number]
    store = {}

    def ser(x, L):
        if ctx.prec not in store:
            store.clear()
            store[ctx.prec] = (bs_spread(coefs or printed, first, step), bs_entire_coeffs(key, K), bs_n(scale) ** 2)
        a, e, s2 = store[ctx.prec]
        X = arb_series([x, 1], L)
        U = X * X
        h = bs_horner(a, U / s2) - bs_horner(e, U / 4)
        return X * h if odd else h
    return ser


def bs_small_error(number: str, coefs=None, K: int = BS_TERMS):
    """The prover callable for epsilon of the small-range formula `number` (a key of BS_SMALL), as the handbook
    writes it: h(x) = printed expression - exact quantity (so epsilon = -h and |epsilon| = |h|). coefs replaces the
    printed coefficients (the tests spoil one digit)."""
    end, odd = BS_SMALL[number][3], BS_SMALL[number][6]
    pad = lambda: (*bs_entire_tail(end + 0.01, K, odd), arb(repr(end + 0.01)))
    return bs_taylor(bs_small_series(number, coefs, K), pad=pad)


def bs_small_exact(number: str, x: arb) -> arb:
    """The exact quantity of the small-range formula `number` at a point x > 0, straight from Arb's Bessel
    functions as the handbook writes it (for example 9.4.2: Y0(x) - (2/pi) ln(x/2) J0(x)). Independent of the power
    series; used to check them. Kelvin functions: ber x + i bei x = I0(x e^(i pi/4)), ker x + i kei x =
    K0(x e^(i pi/4)) (DLMF 10.61.1, 10.61.2), with derivatives e^(i pi/4) I1(x e^(i pi/4)) and
    -e^(i pi/4) K1(x e^(i pi/4))."""
    x = arb(x)
    key = BS_SMALL[number][2]
    lg = (x / 2).log()
    pi = arb.pi()
    if key == "j0":
        return x.bessel_j(0)
    if key == "j1x":
        return x.bessel_j(1) / x
    if key == "i0":
        return x.bessel_i(0)
    if key == "i1x":
        return x.bessel_i(1) / x
    if key == "y0":
        return x.bessel_y(0) - 2 / pi * lg * x.bessel_j(0)
    if key == "y1":
        return x * x.bessel_y(1) - 2 / pi * x * lg * x.bessel_j(1)
    if key == "k0":
        return x.bessel_k(0) + lg * x.bessel_i(0)
    if key == "k1":
        return x * x.bessel_k(1) - x * lg * x.bessel_i(1)
    w = (acb(0, 1) * pi / 4).exp()
    z = w * x
    b, k = z.bessel_i(0), z.bessel_k(0)                  # ber + i bei, ker + i kei
    db, dk = w * z.bessel_i(1), -w * z.bessel_k(1)       # their x-derivatives
    if key == "ber":
        return b.real
    if key == "bei":
        return b.imag
    if key == "ker":
        return k.real + lg * b.real - pi / 4 * b.imag
    if key == "kei":
        return k.imag + lg * b.imag + pi / 4 * b.real
    if key == "ber'":
        return db.real
    if key == "bei'":
        return db.imag
    if key == "ker'":
        return dk.real + lg * db.real + b.real / x - pi / 4 * db.imag
    if key == "kei'":
        return dk.imag + lg * db.imag + b.imag / x + pi / 4 * db.real
    raise KeyError(key)


def bs_small_approx(number: str, x: arb, coefs=None) -> arb:
    """The printed expression of the small-range formula `number` at x."""
    printed, scale, _, _, first, step, odd = BS_SMALL[number]
    x = arb(x)
    p = bs_horner(bs_spread(coefs or printed, first, step), (x / bs_n(scale)) ** 2)
    return x * p if odd else p


# ----------------------------------------------------------------------------- family (B): building blocks
def bs_sys(c: arb, u0: arb, v0: arb, al: int, be: int, ga: int, de: int, L: int) -> tuple:
    """Taylor coefficients at the point c of the solution (u, v) of
        u' = al u + be v,     v' = ga u + de v - v/x,     u(c) = u0, v(c) = v0.
    With X = c + t and q = v/X (so c q_k + q_(k-1) = v_k), comparing coefficients of t^k:
        (k+1) u_(k+1) = al u_k + be v_k,     (k+1) v_(k+1) = ga u_k + de v_k - q_k.
    The three systems used: (J0, J1) and (Y0, Y1): (0, -1, 1, 0) (DLMF 10.6.2, 10.6.3); (e^-x I0, e^-x I1):
    (-1, 1, 1, -1); (e^x K0, e^x K1): (1, -1, -1, 1) (DLMF 10.29.3, 10.29.2)."""
    u, v, q = [u0], [v0], [v0 / c]
    for k in range(L - 1):
        u.append((al * u[k] + be * v[k]) / (k + 1))
        v.append((ga * u[k] + de * v[k] - q[k]) / (k + 1))
        q.append((v[k + 1] - q[k]) / c)
    return u, v


def bs_bessel(kind: str, nu: int, x: arb) -> arb:
    """A Bessel function at an exact point x > 0 (a ball of radius 0: the midpoints and end points the proofs
    use), from Arb, as a TIGHT ball: J_nu ('j'), Y_nu ('y'), e^-x I_nu ('i'), e^x K_nu ('k'), nu = 0 or 1.

    Arb's result is a rigorous enclosure at any working precision, but for Y_nu and K_nu at moderate x (roughly 30
    to 120) it loses most of its digits to cancellation at the usual precision. So the working precision is doubled
    (up to 16 times the caller's) until the radius is below 2^-(prec - 64); only the tightness depends on this,
    never the correctness. e^x K1 is taken from the Wronskian I0 K1 + I1 K0 = 1/x (DLMF 10.28.2),
        e^x K1 = (1/x - (e^-x I1)(e^x K0)) / (e^-x I0),
    which has no cancellation (the bracket is about 1/(2x)) and avoids a very slow path of Arb's own K1."""
    if kind == "k" and nu == 1:
        return (1 / x - bs_bessel("i", 1, x) * bs_bessel("k", 0, x)) / bs_bessel("i", 0, x)
    old = ctx.prec
    tol = arb(2) ** -(old - 64)
    try:
        for _ in range(5):
            if kind == "j":
                v = x.bessel_j(nu)
            elif kind == "y":
                v = x.bessel_y(nu)
            elif kind == "i":
                v = x.bessel_i(nu, scaled=True)
            else:
                v = x.bessel_k(nu, scaled=True)
            if v.is_finite() and v.rad() < tol * (1 + abs(v.mid())):
                return v
            ctx.prec *= 2
    finally:
        ctx.prec = old
    raise ValueError("Arb's Bessel function is not tight at this point")


def bs_point_k(c: arb, L: int) -> tuple:
    """Taylor coefficients at c > 0 of U = e^x K0(x) and V = e^x K1(x)."""
    return bs_sys(c, bs_bessel("k", 0, c), bs_bessel("k", 1, c), 1, -1, -1, 1, L)


def bs_point_i(c: arb, L: int) -> tuple:
    """Taylor coefficients at c > 0 of A = e^-x I0(x) and D = e^-x (I0(x) - I1(x))."""
    a, b = bs_sys(c, bs_bessel("i", 0, c), bs_bessel("i", 1, c), -1, 1, 1, -1, L)
    return a, [p - q for p, q in zip(a, b)]


def bs_point_m2(c: arb, L: int) -> tuple:
    """Taylor coefficients at c > 0 of M0^2 = J0^2 + Y0^2 and M1^2 = J1^2 + Y1^2."""
    ju, jv = bs_sys(c, bs_bessel("j", 0, c), bs_bessel("j", 1, c), 0, -1, 1, 0, L)
    yu, yv = bs_sys(c, bs_bessel("y", 0, c), bs_bessel("y", 1, c), 0, -1, 1, 0, L)
    S = lambda w: arb_series(w, L)
    w0 = S(ju) * S(ju) + S(yu) * S(yu)
    w1 = S(jv) * S(jv) + S(yv) * S(yv)
    return [w0[k] for k in range(L)], [w1[k] for k in range(L)]


def bs_cm_hull(point, x: arb, L: int) -> tuple:
    """Taylor coefficients of completely monotonic functions, enclosed over a ball x > 0 by their values at its
    two ends. point(c, L) gives the coefficient lists (one per function) at a point c.

    Lemma. If g is completely monotonic on x > 0 ((-1)^k g^(k) >= 0 for every k), then each Taylor coefficient
    g^(k)(xi)/k! is a monotone function of xi (its derivative is g^(k+1)/k!, of one sign), so its values at the
    two ends of an interval enclose it on the interval. The functions used are completely monotonic because each
    is an integral of exp(-x p(t)) against a non-negative weight with p >= 0:
        e^x K_nu(x)        = int_0^oo exp(-x (cosh t - 1)) cosh(nu t) dt                       (DLMF 10.32.9)
        e^-x I0(x)         = (1/pi) int_0^pi exp(-x (1 - cos t)) dt                            (DLMF 10.32.1)
        e^-x (I0 - I1)(x)  = (1/pi) int_0^pi exp(-x (1 - cos t)) (1 - cos t) dt                (DLMF 10.32.3)
        J_nu^2 + Y_nu^2    = (8/pi^2) int_0^oo cosh(2 nu t) K0(2 x sinh t) dt  (Nicholson, DLMF 10.9.30)
    (the last because K0(2 x sinh t) is itself completely monotonic in x by the first line with nu = 0)."""
    if x.is_exact():
        return point(x, L)
    lo, hi = arb(x.lower()), arb(x.upper())
    if not lo > 0:
        raise ValueError("a ball right of 0 is needed")
    A, B = point(lo, L), point(hi, L)
    return tuple([p.union(q) for p, q in zip(a, b)] for a, b in zip(A, B))


def bs_theta_point(nu: int, x: arb) -> arb:
    """The phase theta_nu(x) of the Hankel function H_nu^(1)(x) = J_nu + i Y_nu = M_nu exp(i theta_nu) at a point
    x >= 1, nu = 0 or 1, on the continuous branch with theta_nu(x) - x -> -(nu/2 + 1/4) pi as x -> oo (DLMF
    10.18.1, 10.18.3, 10.18.18): the branch the printed theta0, theta1 follow.

    Lemma (the branch). With t0 = x - (nu/2 + 1/4) pi, for x >= 1:
        -1/(7x) <= theta_0(x) - t0 <= 0,          0 <= theta_1(x) - t0 <= 3/(8x).
    Proof. theta_nu' = 2/(pi x M_nu^2) (DLMF 10.18.8). By DLMF 10.18(iii) the remainder of the expansion 10.18.17,
    (pi x/2) M_nu^2 = 1 + (mu - 1)/(8 x^2) + ..., mu = 4 nu^2, after n > nu - 1/2 terms has the sign of the next
    term and does not exceed it. With n = 1: (pi x/2) M_0^2 = 1 + y, -1/(8x^2) <= y <= 0, and (pi x/2) M_1^2 =
    1 + y, 0 <= y <= 3/(8x^2). So theta_0' - 1 = -y/(1 + y) lies in [0, 1/(8x^2 - 1)], inside [0, 1/(7x^2)] for
    x >= 1, and theta_1' - 1 lies in [-3/(8x^2), 0]. Integrating from x to infinity, where theta_nu - x tends to
    -(nu/2 + 1/4) pi, gives the two lines.
    Consequence: |theta_nu(x) - t0| < pi, so theta_nu(x) - t0 is the PRINCIPAL argument of H_nu^(1)(x) exp(-i t0),
    which is what is returned (plus t0); the result is checked against the lemma's window."""
    t0 = x - (2 * nu + 1) * arb.pi() / 4
    h = acb(bs_bessel("j", nu, x), bs_bessel("y", nu, x)) * (acb(0, -1) * t0).exp()
    d = h.arg()
    lo, hi = (-1 / (7 * x), arb(0)) if nu == 0 else (arb(0), 3 / (8 * x))
    if not (d.is_finite() and d.upper() >= lo.lower() and d.lower() <= hi.upper() and d.rad() < 1):
        raise ValueError("the phase is not enclosed inside its proven window")
    return t0 + d


def bs_theta_ball(nu: int, x: arb) -> arb:
    """theta_nu on a ball x >= 1: theta_nu increases (theta_nu' = 2/(pi x M_nu^2) > 0), so its two end values
    enclose it."""
    if x.is_exact():
        return bs_theta_point(nu, x)
    lo, hi = arb(x.lower()), arb(x.upper())
    if not lo >= 1:
        raise ValueError("x >= 1 is needed")
    return bs_theta_point(nu, lo).union(bs_theta_point(nu, hi))


def bs_large_exact_series(kind: str):
    """exact(x, L): the Taylor coefficients, enclosed over the ball x, of the exact quantity `kind`:
      k0, k1          x^(1/2) e^x K_nu(x)
      i0, i1          x^(1/2) e^-x I_nu(x)                 (e^-x I1 = e^-x I0 - e^-x (I0 - I1))
      f0, f1          f_nu(x) = x^(1/2) M_nu(x) = sqrt(x (J_nu^2 + Y_nu^2))
      theta0, theta1  theta_nu(x): the value by bs_theta_ball, the higher coefficients by integrating the series of
                      theta_nu' = 2/(pi x M_nu^2) term by term
    The completely monotonic factors come from bs_cm_hull; sqrt, the reciprocal and the products are Arb's
    power-series operations, which enclose the coefficients for every point of the ball."""
    nu = int(kind[-1])

    def exact(x, L):
        X = arb_series([x, 1], L)
        if kind[0] == "k":
            return X.sqrt() * arb_series(bs_cm_hull(bs_point_k, x, L)[nu], L)
        if kind[0] == "i":
            a, d = bs_cm_hull(bs_point_i, x, L)
            e = a if nu == 0 else [p - q for p, q in zip(a, d)]
            return X.sqrt() * arb_series(e, L)
        w = arb_series(bs_cm_hull(bs_point_m2, x, L)[nu], L)
        if kind[0] == "f":
            return (X * w).sqrt()
        dth = (X * w).inv() * (2 / arb.pi())
        return arb_series([bs_theta_ball(nu, x)] + [dth[k - 1] / k for k in range(1, L)], L)
    return exact


def bs_large_series(coefs, scale: str, kind: str):
    """ser(x, L) for h(x) = printed polynomial in scale/x (plus x for the two phases) - exact quantity `kind`."""
    exact = bs_large_exact_series(kind)

    def ser(x, L):
        if not x > 0:
            raise ValueError("a ball right of 0 is needed")
        X = arb_series([x, 1], L)
        p = bs_horner([bs_n(c) for c in coefs], bs_n(scale) * X.inv())
        if kind.startswith("theta"):
            p = p + X
        return p - exact(x, L)
    return ser


def bs_large_error(number: str, coefs=None):
    """The prover callable for epsilon of the large-range formula `number` (a key of BS_LARGE): h(x) = printed
    expression - exact quantity, |epsilon| = |h|."""
    printed, scale, kind, _ = BS_LARGE[number]
    return bs_taylor(bs_large_series(coefs or printed, scale, kind))


def bs_large_exact(number: str, x: arb) -> arb:
    """The exact quantity of the large-range formula `number` at a point x, straight from Arb's Bessel functions."""
    x = arb(x)
    kind = BS_LARGE[number][2]
    nu = int(kind[-1])
    if kind[0] == "k":
        return x.sqrt() * bs_bessel("k", nu, x)
    if kind[0] == "i":
        return x.sqrt() * bs_bessel("i", nu, x)
    if kind[0] == "f":
        return (x * (bs_bessel("j", nu, x) ** 2 + bs_bessel("y", nu, x) ** 2)).sqrt()
    return bs_theta_point(nu, x)


def bs_large_approx(number: str, x: arb, coefs=None) -> arb:
    """The printed expression of the large-range formula `number` at x."""
    printed, scale, kind, _ = BS_LARGE[number]
    x = arb(x)
    p = bs_horner([bs_n(c) for c in (coefs or printed)], bs_n(scale) / x)
    return p + x if kind.startswith("theta") else p


# ----------------------------------------------------------------------------- family (B): lemmas for x >= X
def bs_hankel_a(nu: int, k: int) -> arb:
    """a_k(nu) = (4 nu^2 - 1)(4 nu^2 - 9) ... (4 nu^2 - (2k-1)^2) / (k! 8^k)   (DLMF 10.17.1)."""
    a = arb(1)
    for j in range(1, k + 1):
        a = a * (4 * nu * nu - (2 * j - 1) ** 2) / (8 * j)
    return a


def bs_poly_gap(coefs, model, smax: arb) -> arb:
    """sum_k |coefs[k] - model[k]| smax^k (model padded with zeros): a bound of |P(s) - A(s)| on 0 <= s <= smax
    for the polynomials P, A with these coefficients."""
    tot = arb(0)
    for k, c in enumerate(coefs):
        a = model[k] if k < len(model) else arb(0)
        tot += abs(bs_n(c) - a) * smax ** k
    return tot


def bs_tail_k(number: str, X: float = BS_X_LEMMA, ell: int = 4, coefs=None) -> dict:
    """A proven bound of |epsilon| of 9.8.6 (nu = 0) or 9.8.8 (nu = 1) for all x >= X.

    Lemma. DLMF 10.40(ii): for x > 0, real nu and ell >= max(|nu| - 1/2, 1),
        x^(1/2) e^x K_nu(x) = sqrt(pi/2) (sum_{k<ell} a_k(nu) x^-k + R),   |R| <= |a_ell(nu)| x^-ell
    (the remainder does not exceed the first neglected term). Put s = 2/x, 0 < s <= 2/X, and A(s) = sqrt(pi/2)
    sum_{k<ell} a_k(nu) (s/2)^k. With P the printed polynomial in s,
        |P - exact| <= |P(s) - A(s)| + sqrt(pi/2) |a_ell| (s/2)^ell
                    <= sum_k |p_k - A_k| (2/X)^k + sqrt(pi/2) |a_ell(nu)| X^-ell."""
    printed, scale, kind, _ = BS_LARGE[number]
    nu = int(kind[-1])
    Xb = arb(repr(float(X)))
    c = (arb.pi() / 2).sqrt()
    model = [c * bs_hankel_a(nu, k) / arb(2) ** k for k in range(ell)]
    b = bs_poly_gap(coefs or printed, model, bs_n(scale) / Xb) + c * abs(bs_hankel_a(nu, ell)) / Xb ** ell
    return {"range": f"x >= {X:g}", "bound": float(b.upper())}


def bs_tail_i(number: str, X: float = BS_X_LEMMA, ell: int = 4, coefs=None) -> dict:
    """A proven bound of |epsilon| of 9.8.2 (nu = 0) or 9.8.4 (nu = 1) for all x >= X.

    Lemma. DLMF 10.40(iii): K_nu(z) = (pi/(2z))^(1/2) e^-z (sum_{k<ell} a_k(nu) z^-k + R_ell(nu, z)) with
    |R_ell(nu, z)| <= 2 |a_ell(nu)| V(t^-ell) exp(|nu^2 - 1/4| V(t^-1)) (10.40.11) and, for pi/2 <= |ph z| <= pi,
    V(t^-ell) <= chi(ell) |z|^-ell, chi(ell) = sqrt(pi) Gamma(ell/2 + 1)/Gamma(ell/2 + 1/2) (10.40.12); chi(1) =
    pi/2. DLMF 10.34.3 with m = 0: I_nu(x) = (i/pi) (K_nu(x e^(pi i)) - e^(-nu pi i) K_nu(x)). For an integer nu and
    x > 0 the second term is purely imaginary and I_nu(x) is real, so I_nu(x) is the real part of the first term;
    with (pi/(2 x e^(pi i)))^(1/2) = -i (pi/(2x))^(1/2) this is
        x^(1/2) e^-x I_nu(x) = (2 pi)^(-1/2) (sum_{k<ell} (-1)^k a_k(nu) x^-k + rho),
        |rho| <= 2 chi(ell) |a_ell(nu)| x^-ell exp(|nu^2 - 1/4| pi/(2x))
    (the statement DLMF makes after 10.40.12: 'A similar result for (10.40.1) is obtained by combining (10.34.3),
    with m = 0, and (10.40.10)-(10.40.12)'). Put s = 3.75/x, 0 < s <= 3.75/X, and A(s) = (2 pi)^(-1/2)
    sum_{k<ell} (-1)^k a_k(nu) (s/3.75)^k. Then
        |P - exact| <= sum_k |p_k - A_k| (3.75/X)^k + (2 pi)^(-1/2) 2 chi(ell) |a_ell(nu)| X^-ell
                       exp(|nu^2 - 1/4| pi/(2X))."""
    printed, scale, kind, _ = BS_LARGE[number]
    nu = int(kind[-1])
    Xb = arb(repr(float(X)))
    c = 1 / (2 * arb.pi()).sqrt()
    sc = bs_n(scale)
    model = [c * (-1) ** k * bs_hankel_a(nu, k) / sc ** k for k in range(ell)]
    chi = arb.pi().sqrt() * (arb(ell) / 2 + 1).gamma() / (arb(ell) / 2 + arb(1) / 2).gamma()
    rho = 2 * chi * abs(bs_hankel_a(nu, ell)) / Xb ** ell * (abs(arb(nu * nu) - arb(1) / 4) * arb.pi() / (2 * Xb)).exp()
    b = bs_poly_gap(coefs or printed, model, sc / Xb) + c * rho
    return {"range": f"x >= {X:g}", "bound": float(b.upper())}


def bs_m2_terms(nu: int) -> tuple:
    """(t1, t2): (pi x/2) M_nu^2(x) = 1 + t1/x^2 + t2/x^4 + ... (DLMF 10.18.17, mu = 4 nu^2: t1 = (mu - 1)/8,
    t2 = 3 (mu - 1)(mu - 9)/128)."""
    mu = 4 * nu * nu
    return arb(mu - 1) / 8, arb(3 * (mu - 1) * (mu - 9)) / 128


def bs_tail_f(number: str, X: float = BS_X_LEMMA, coefs=None) -> dict:
    """A proven bound of |epsilon| of f0 (9.4.3) or f1 (9.4.6) for all x >= X.

    Lemma. DLMF 10.18(iii): the remainder of 10.18.17 after n > nu - 1/2 terms has the sign of the next term and
    does not exceed it. With n = 2: f_nu^2 = x M_nu^2 = (2/pi)(1 + y), y = t1/x^2 + r, r between 0 and t2/x^4, so
    |y| <= Y/x^2 with Y = |t1| + |t2|/X^2. Taylor: sqrt(1 + y) = 1 + y/2 + R, |R| <= y^2/(8 (1 - |y|)^(3/2)).
    Hence f_nu = sqrt(2/pi)(1 + t1/(2x^2)) + delta,
        |delta| <= sqrt(2/pi) (|t2|/2 + Y^2/(8 (1 - Y/X^2)^(3/2))) / X^4.
    Put s = 3/x and A(s) = sqrt(2/pi)(1 + (t1/18) s^2). Then |P - f_nu| <= sum_k |p_k - A_k| (3/X)^k + |delta|."""
    printed, scale, kind, _ = BS_LARGE[number]
    nu = int(kind[-1])
    Xb = arb(repr(float(X)))
    t1, t2 = bs_m2_terms(nu)
    c = (2 / arb.pi()).sqrt()
    Y = abs(t1) + abs(t2) / Xb ** 2
    delta = c * (abs(t2) / 2 + Y ** 2 / (8 * (1 - Y / Xb ** 2) ** arb("1.5"))) / Xb ** 4
    model = [c, arb(0), c * t1 / 18]
    b = bs_poly_gap(coefs or printed, model, bs_n(scale) / Xb) + delta
    return {"range": f"x >= {X:g}", "bound": float(b.upper())}


def bs_tail_theta(number: str, X: float = BS_X_LEMMA, coefs=None) -> dict:
    """A proven bound of |epsilon| of theta0 (9.4.3) or theta1 (9.4.6) for all x >= X.

    Lemma. As in bs_tail_f, (pi x/2) M_nu^2 = 1 + y(x), y = t1/x^2 + r, r between 0 and t2/x^4, |y| <= Y/x^2. By
    DLMF 10.18.8, theta_nu' = 1/(1 + y) = 1 - y + y^2/(1 + y), so
        theta_nu'(u) - 1 = -t1/u^2 - r(u) + y^2/(1 + y).
    theta_nu(x) - x tends to -(nu/2 + 1/4) pi (DLMF 10.18.18); integrating from x to infinity,
        theta_nu(x) = x - (nu/2 + 1/4) pi + t1/x + delta,   |delta| <= (|t2| + Y^2/(1 - Y/X^2)) / (3 X^3).
    Put s = 3/x and A(s) = -(nu/2 + 1/4) pi + (t1/3) s (the printed expression is x + P(s), and the x cancels).
    Then |x + P - theta_nu| <= sum_k |p_k - A_k| (3/X)^k + |delta|."""
    printed, scale, kind, _ = BS_LARGE[number]
    nu = int(kind[-1])
    Xb = arb(repr(float(X)))
    t1, t2 = bs_m2_terms(nu)
    Y = abs(t1) + abs(t2) / Xb ** 2
    delta = (abs(t2) + Y ** 2 / (1 - Y / Xb ** 2)) / (3 * Xb ** 3)
    model = [-(2 * nu + 1) * arb.pi() / 4, t1 / 3]
    b = bs_poly_gap(coefs or printed, model, bs_n(scale) / Xb) + delta
    return {"range": f"x >= {X:g}", "bound": float(b.upper())}


def bs_tail(number: str, X: float = BS_X_LEMMA, coefs=None) -> dict:
    """The lemma of the large-range formula `number` for x >= X."""
    kind = BS_LARGE[number][2]
    f = {"k": bs_tail_k, "i": bs_tail_i, "f": bs_tail_f, "t": bs_tail_theta}[kind[0]]
    return f(number, X, coefs=coefs)


# ====================================================================================================================
# Section `special`: Gamma function, Lambert W, error function and normal distribution: closed forms in general use
# ====================================================================================================================

"""Batch 4, area `special`: exact references, approximations and lemmas for closed-form approximations of the
gamma function / factorial, the Lambert W function, the error function and the normal distribution.
Every top-level name carries the prefix sf_ / SF_. Callables take env (a dict of acb balls, or of first-order jets
D1 when the prover differentiates) and work on both.

Conventions used throughout
- Relative error means approx/exact - 1; absolute error means approx - exact.
- Removable 0/0 points are removed analytically, never by a limit taken numerically: the three functions
  I_j(u) = integral_0^1 s^j/(1 + u s) ds (j = 0, 1, 2) carry every ln(1 + u)/u-type quotient (sf_I), and the Binet
  function mu carries ln Gamma minus Stirling's leading terms (sf_mu_x, sf_mu_t).
"""

def sf_n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def sf_q(p: int, q: int) -> acb:
    """The rational p/q as a ball."""
    return acb(arb(p) / q)


def sf_pi() -> acb:
    return acb(arb.pi())


def sf_real(z) -> arb:
    """The real part of a real ball (refuses a ball that is not real)."""
    z = acb(z)
    if not z.imag.is_zero():
        raise ValueError("a real ball is needed here")
    return z.real


def sf_ipow(x, n: int):
    """x^n for an integer n >= 0 by repeated multiplication (Arb's power of a ball that contains 0 is not finite)."""
    v = x * 0 + 1
    for _ in range(n):
        v = v * x
    return v


def sf_up(x: arb) -> float:
    """A float that is >= every point of the ball (rounded up)."""
    return float(arb(x).upper()) * (1 + 2e-16) + 5e-324


# ============================================================================ 0. removable quotients
#
# I_j(u) = integral_0^1 s^j/(1 + u s) ds = sum_{k>=0} (-u)^k/(k + j + 1)        (u > -1; the series for |u| < 1)
#   I_0(u) = ln(1 + u)/u,   I_1(u) = (1 - I_0(u))/u = (u - ln(1 + u))/u^2,   I_2(u) = (1/2 - I_1(u))/u.
# For u > -1 the integrand is positive and decreasing in u and its u-derivative -s^(j+1)/(1 + u s)^2 is negative and
# increasing in u: so I_j is positive and DECREASING and I_j' is negative and INCREASING on (-1, oo). On a wide real
# ball both are therefore enclosed by their two end values (C._mono).
# I_j'(u) = (1/(1 + u) - (j + 1) I_j(u))/u     (differentiate u^(j+1) I_j(u) = integral_0^u v^j/(1 + v) dv).

def sf_I_point(j: int, u, deriv: bool = False) -> acb:
    """I_j(u) or I_j'(u) at a narrow real ball u > -1. For |u| < 1/4: the series to N terms plus its tail, which is
    at most |u|^(N+1)/(1 - |u|) for I_j and |u|^N/(1 - |u|) for I_j' (every coefficient is at most 1 in absolute
    value). Elsewhere: the closed forms above."""
    ur = sf_real(u)
    if not ur > -1:
        raise ValueError("I_j needs u > -1")
    if abs(ur) < arb("0.25"):
        au = arb(abs(ur).upper())
        bits = -math.log2(max(float(au), 1e-300))                 # each term gains at least `bits` (> 2) bits
        N = max(2, min(ctx.prec // 2 + 8, int((ctx.prec + 16) / bits) + 2))
        s = arb(0)
        if not deriv:
            for k in range(N, -1, -1):
                s = s * (-ur) + arb(1) / (k + j + 1)
            return acb(s + arb(0, 1) * (au ** (N + 1) / (1 - au)))
        for k in range(N, 0, -1):
            s = s * (-ur) + arb(k) / (k + j + 1)
        return acb(-s + arb(0, 1) * (au ** N / (1 - au)))
    v = (1 + ur).log() / ur
    if j >= 1:
        v = (1 - v) / ur
    if j >= 2:
        v = (arb(1) / 2 - v) / ur
    if j >= 3:
        raise ValueError("I_j is implemented for j = 0, 1, 2")
    if not deriv:
        return acb(v)
    return acb((1 / (1 + ur) - (j + 1) * v) / ur)


def sf_I(j: int):
    """I_j as a function for the prover (balls and jets), enclosed on wide balls by monotonicity."""
    return C.smooth(lambda u: C._mono(lambda w: sf_I_point(j, w), acb(u)),
                    lambda u: C._mono(lambda w: sf_I_point(j, w, True), acb(u)))


SF_I0, SF_I1, SF_I2 = sf_I(0), sf_I(1), sf_I(2)


# ============================================================================ 1. the gamma function
#
# Binet's function: ln Gamma(x) = (x - 1/2) ln x - x + (1/2) ln(2 pi) + mu(x), x > 0, and so
#                   ln Gamma(x + 1) = ln(x!) = (x + 1/2) ln x - x + (1/2) ln(2 pi) + mu(x).
# mu(x) = integral_0^oo (1/2 - 1/s + 1/(e^s - 1)) e^(-x s)/s ds is completely monotone: mu > 0 decreasing, mu' < 0
# increasing. Stirling's series mu(x) ~ sum_k B_2k/(2k (2k - 1) x^(2k-1)) is ENVELOPING for real x > 0: the remainder
# after K terms has the sign of the first neglected term and is smaller in absolute value (DLMF 5.11(ii)), and the
# same holds for the series differentiated term by term: with
#   F_n(x) = mu(x) - sum_{j<=2n} B_2j/(2j(2j-1) x^(2j-1)),   G_n(x) = -mu(x) + sum_{j<=2n+1} B_2j/(2j(2j-1) x^(2j-1)),
# both F_n and G_n are completely monotone on (0, oo) (H. Alzer, Math. Comp. 66 (1997) 373-389, Theorem 8), so the
# remainders R_K = mu - S_K and their derivatives alternate in sign with K, and R_K = T_(K+1) + R_(K+1) with the two
# terms of opposite sign gives |R_K| <= |T_(K+1)| and |R_K'| <= |T_(K+1)'|.

SF_STIRLING_TERMS = 15


def sf_mu_point(x) -> acb:
    """mu(x) at a narrow ball x > 0, from Arb's ln Gamma."""
    x = acb(x)
    return x.lgamma() - (x - arb(1) / 2) * x.log() + x - (2 * arb.pi()).log() / 2


def sf_dmu_point(x) -> acb:
    """mu'(x) = psi(x) - ln x + 1/(2x)."""
    x = acb(x)
    return x.digamma() - x.log() + 1 / (2 * x)


def sf_mu_x_ball(x) -> acb:
    if not sf_real(x) > 0:
        raise ValueError("mu needs x > 0")
    return C._mono(sf_mu_point, acb(x))             # mu is decreasing


def sf_dmu_x_ball(x) -> acb:
    if not sf_real(x) > 0:
        raise ValueError("mu' needs x > 0")
    return C._mono(sf_dmu_point, acb(x))            # mu' is increasing


sf_mu_x = C.smooth(sf_mu_x_ball, sf_dmu_x_ball)


SF_STIRLING_CACHE: dict = {}


def sf_stirling_coef(k: int) -> arb:
    """B_2k/(2k (2k - 1)), an exact rational as a ball at the working precision."""
    key = (k, ctx.prec)
    if key not in SF_STIRLING_CACHE:
        b = fmpq.bernoulli(2 * k)
        SF_STIRLING_CACHE[key] = arb(b.p) / arb(b.q) / (2 * k * (2 * k - 1))
    return SF_STIRLING_CACHE[key]


def sf_mu_t_ball(t, K: int = SF_STIRLING_TERMS) -> acb:
    """mu(1/t) for 0 <= t <= 1/4 (x >= 4): Stirling's series to K terms, in t = 1/x, plus the ball
    [-1, 1] |B_(2K+2)|/((2K+2)(2K+1)) T^(2K+1), T = sup |t| on the ball (the remainder bound above). At t = 0 the
    value is the limit 0."""
    tr = sf_real(t)
    T = arb(abs(tr).upper())
    if not T <= arb("0.25"):
        raise ValueError("the Stirling enclosure is used for t <= 1/4 only")
    t2, s = tr * tr, arb(0)
    for k in range(K, 0, -1):
        s = s * t2 + sf_stirling_coef(k)
    return acb(s * tr + arb(0, 1) * (abs(sf_stirling_coef(K + 1)) * T ** (2 * K + 1)))


def sf_dmu_t_ball(t, K: int = SF_STIRLING_TERMS) -> acb:
    """d/dt mu(1/t) = sum_k B_2k/(2k) t^(2k-2) plus [-1, 1] |B_(2K+2)|/(2K+2) T^(2K) (the differentiated series is
    enveloping too)."""
    tr = sf_real(t)
    T = arb(abs(tr).upper())
    if not T <= arb("0.25"):
        raise ValueError("the Stirling enclosure is used for t <= 1/4 only")
    t2, s = tr * tr, arb(0)
    for k in range(K, 0, -1):
        s = s * t2 + sf_stirling_coef(k) * (2 * k - 1)
    return acb(s + arb(0, 1) * (abs(sf_stirling_coef(K + 1)) * (2 * K + 1) * T ** (2 * K)))


sf_mu_t = C.smooth(sf_mu_t_ball, sf_dmu_t_ball)


def sf_gamma_rel(corr):
    """The relative error approx/exact - 1 = exp(c(t) - mu) - 1 of an approximation written as
        ln approx = [Stirling's leading terms] + c(t),  t = 1/x,
    against Gamma(x + 1) = x! (factorial forms) or Gamma(x) (the forms of Windschitl and Nemes): in both cases the
    leading terms cancel exactly and leave c(t) - mu(x). env carries either 'x' (mu from Arb's ln Gamma) or 't'
    (0 <= t <= 1/4, mu from Stirling's series with its proven remainder; t = 0 is the limit x -> oo)."""
    def h(env):
        if "t" in env:
            t = env["t"]
            return (corr(t) - sf_mu_t(t)).exp() - 1
        x = env["x"]
        return (corr(1 / x) - sf_mu_x(x)).exp() - 1
    return h


def sf_corr_stirling(t):
    """Stirling: x! ~ sqrt(2 pi x) (x/e)^x (and Gamma(x) ~ sqrt(2 pi/x) (x/e)^x): c = 0."""
    return t * 0


def sf_corr_stirling2(c: str = "12"):
    """Stirling with the first correction: x! ~ sqrt(2 pi x) (x/e)^x (1 + 1/(12 x)): c = ln(1 + t/12)."""
    return lambda t: (1 + t / sf_n(c)).log()


def sf_corr_gosper(k=(1, 3)):
    """Gosper: x! ~ sqrt((2x + 1/3) pi) (x/e)^x = sqrt(2 pi x) (x/e)^x sqrt(1 + t/6): c = (1/2) ln(1 + (k/2) t),
    k = 1/3."""
    return lambda t: (1 + sf_q(*k) / 2 * t).log() / 2


def sf_corr_ramanujan(theta=(1, 30)):
    """Ramanujan: x! ~ sqrt(pi) (x/e)^x (8x^3 + 4x^2 + x + theta)^(1/6), theta = 1/30. With
    8x^3 + 4x^2 + x + theta = 8x^3 (1 + t/2 + t^2/8 + theta t^3/8): c = (1/6) ln(1 + t/2 + t^2/8 + theta t^3/8)."""
    return lambda t: (1 + t / 2 + t * t / 8 + sf_q(*theta) * t * t * t / 8).log() / 6


def sf_corr_nemes(a: str = "12", b: str = "10"):
    """Nemes 2007: Gamma(x) ~ sqrt(2 pi/x) ((x + 1/(12x - 1/(10x)))/e)^x. With u = 1/(12x^2 - 1/10) =
    t^2/(12 - t^2/10): c = x ln(1 + u) = (u/t) I_0(u) = t/(12 - t^2/10) I_0(u)."""
    def c(t):
        d = sf_n(a) - t * t / sf_n(b)
        return t / d * SF_I0(t * t / d)
    return c


def sf_sinhc_part_ball(t, deriv: bool = False, K: int = 24) -> acb:
    """P(t) = (sinh(t)/t - 1)/t^2 = sum_{k>=1} t^(2k-2)/(2k+1)! for |t| <= 1/2 (or P'(t)): K terms plus the tail,
    at most T^(2K)/((2K+3)! (1 - T^2)) for P and T^(2K-1)/((2K+1)! (1 - T^2)) for P'."""
    tr = sf_real(t)
    T = arb(abs(tr).upper())
    if not T <= arb("0.5"):
        raise ValueError("P(t) is used for |t| <= 1/2 only")
    s = arb(0)
    if not deriv:
        for k in range(K, 0, -1):
            s = s * tr * tr + 1 / arb.fac_ui(2 * k + 1)
        return acb(s + arb(0, 1) * (T ** (2 * K) / arb.fac_ui(2 * K + 3) / (1 - T * T)))
    for k in range(K, 1, -1):
        s = s * tr * tr + arb(2 * k - 2) / arb.fac_ui(2 * k + 1)
    return acb(s * tr + arb(0, 1) * (T ** (2 * K - 1) / arb.fac_ui(2 * K + 1) / (1 - T * T)))


sf_sinhc_part = C.smooth(sf_sinhc_part_ball, lambda t: sf_sinhc_part_ball(t, True))


def sf_corr_windschitl(d="810"):
    """Windschitl 2002: Gamma(x) ~ sqrt(2 pi/x) ((x/e) sqrt(x sinh(1/x) + 1/(810 x^6)))^x; d = None drops the
    1/(810 x^6) term. x sinh(1/x) + 1/(d x^6) = 1 + u, u = t^2 q(t), q = P(t) + t^4/d, so
    c = (x/2) ln(1 + u) = (1/2) t q(t) I_0(u)."""
    def c(t):
        q = sf_sinhc_part(t)
        if d is not None:
            q = q + t * t * t * t / sf_n(d)
        return t * q * SF_I0(t * t * q) / 2
    return c


# ---------------------------------------------------------------------------- Lanczos (Numerical Recipes gammln)
#
# Numerical Recipes (6.1.5):  Gamma(z+1) = (z + g + 1/2)^(z+1/2) e^-(z+g+1/2) sqrt(2 pi) [c0 + c1/(z+1) + ... +
# c6/(z+6) + eps],  g = 5. With G = g + 1/2 and F(z) = Gamma(z+1) e^(z+G)/(sqrt(2 pi) (z+G)^(z+1/2)), the error term
# is eps(z) = F(z) - A(z), A(z) = c0 + sum_k c_k/(z + k). As z -> oo, F -> 1 and A -> c0: eps(oo) = 1 - c0.
#   ln F = mu(z) + G - (z + 1/2) ln(1 + G/z) = mu + G - G I_0(G t) - (1/2) ln(1 + G t),  t = 1/z.

SF_NR_LANCZOS = ("1.000000000190015", "76.18009172947146", "-86.50532032941677", "24.01409824083091",
                 "-1.231739572450155", "0.1208650973866179e-2", "-0.5395239384953e-5")
SF_NR_G = "5.5"


def sf_lgamma1_ball(z) -> acb:
    """ln Gamma(z + 1) on a real ball z > -1/2: the mean-value form about the midpoint m,
    ln Gamma(m + 1) + psi(z + 1) (z - m), psi increasing (so enclosed by its end values)."""
    zr = sf_real(z)
    if not zr > arb("-0.5"):
        raise ValueError("ln Gamma(z + 1) is used here for z > -1/2")
    if zr.is_exact():
        return acb(zr + 1).lgamma()
    m = arb(zr.mid())
    return acb(m + 1).lgamma() + sf_dlgamma1_ball(z) * acb(zr - m)


def sf_dlgamma1_ball(z) -> acb:
    return C._mono(lambda w: (w + 1).digamma(), acb(z))


sf_lgamma1 = C.smooth(sf_lgamma1_ball, sf_dlgamma1_ball)


def sf_lanczos_parts(env, coefs, G):
    """(ln F, A) at env['z'] (z >= 0, Arb's ln Gamma) or env['t'] (t = 1/z in [0, 1/4], Stirling enclosure)."""
    g = sf_n(G)
    if "t" in env:
        t = env["t"]
        lnF = sf_mu_t(t) + g - g * SF_I0(g * t) - (1 + g * t).log() / 2
        A = sf_n(coefs[0])
        for k, c in enumerate(coefs[1:], start=1):
            A = A + sf_n(c) * t / (1 + k * t)
        return lnF, A
    z = env["z"]
    lnF = sf_lgamma1(z) + z + g - (2 * sf_pi()).log() / 2 - (z + sf_q(1, 2)) * (z + g).log()
    A = sf_n(coefs[0])
    for k, c in enumerate(coefs[1:], start=1):
        A = A + sf_n(c) / (z + k)
    return lnF, A


def sf_lanczos_eps(coefs=SF_NR_LANCZOS, G: str = SF_NR_G):
    """-eps(z) = A(z) - F(z): the error term of (6.1.5) (an absolute error on the bracket)."""
    def h(env):
        lnF, A = sf_lanczos_parts(env, coefs, G)
        return A - lnF.exp()
    return h


def sf_lanczos_rel(coefs=SF_NR_LANCZOS, G: str = SF_NR_G):
    """The relative error of the Gamma value that gammln returns: A/F - 1 (the same for Gamma(z+1) and for
    Gamma(z) = Gamma(z+1)/z)."""
    def h(env):
        lnF, A = sf_lanczos_parts(env, coefs, G)
        return A * (-lnF).exp() - 1
    return h


def sf_lgamma1_series(z0: arb, n: int) -> arb_series:
    """ln Gamma(z0 + 1 + e) as a power series in e to n terms, for a (possibly wide) real ball z0 > -1/2:
    coefficient 0 by sf_lgamma1_ball, coefficient k >= 1 is psi^(k-1)(z0 + 1)/k!, and every polygamma function is
    monotone on the positive axis (psi^(m) has the constant sign (-1)^(m+1) there), so it is enclosed on the ball by
    its two end values. (Arb's own ln Gamma series on a wide ball is far looser.)"""
    co = [sf_lgamma1_ball(acb(z0)).real]
    for k in range(1, n):
        v = C._mono(lambda w: (w + 1).polygamma(k - 1), acb(z0)).real
        co.append(v / arb.fac_ui(k))
    return arb_series(co, prec=n)


def sf_lanczos_lnF_series(z0: arb, n: int, G: str) -> arb_series:
    """ln F(z0 + e) to n terms. On a wide ball z0 the terms ln Gamma(z+1) and (z + 1/2) ln(z + G) are each wide while
    their difference is not, so the coefficients are tightened by Taylor's theorem about the midpoint c: with a_j =
    (ln F)^(j)/j!, for every x in the ball and every k < n - 1,
        a_k(x) = sum_{j=k}^{n-2} C(j,k) a_j(c) (x - c)^(j-k) + C(n-1,k) a_(n-1)(xi) (x - c)^(n-1-k),
    (the Taylor expansion of (ln F)^(k)/k! with Lagrange remainder), the last coefficient enclosed directly."""
    def direct(zb):
        z = arb_series([zb, 1], prec=n)
        g = arb(G)
        return sf_lgamma1_series(zb, n) + z + g - (2 * arb.pi()).log() / 2 - (z + arb(1) / 2) * (z + g).log()
    if z0.is_exact():
        return direct(z0)
    c = arb(z0.mid())
    R = arb(0, 1) * arb((z0 - c).abs_upper())
    pc, top = direct(c), direct(z0)[n - 1]
    co = []
    for k in range(n - 1):
        v = arb(0)
        for j in range(k, n - 1):
            v = v + arb.bin_uiui(j, k) * pc[j] * sf_ipow(R, j - k)
        co.append(v + arb.bin_uiui(n - 1, k) * top * sf_ipow(R, n - 1 - k))
    return arb_series(co + [top], prec=n)


def sf_lanczos_series(kind: str = "eps", coefs=SF_NR_LANCZOS, G: str = SF_NR_G):
    """The same two error functions as a power series about a ball z0 (z = z0 + e), for sf_taylor_sup."""
    def h(z0: arb, n: int) -> arb_series:
        z = arb_series([z0, 1], prec=n)
        lnF = sf_lanczos_lnF_series(z0, n, G)
        A = arb(coefs[0]) + z * 0
        for k, c in enumerate(coefs[1:], start=1):
            A = A + arb(c) / (z + k)
        return A - lnF.exp() if kind == "eps" else A * (-lnF).exp() - 1
    return h


def sf_taylor_sup(fser, breaks, order: int = 10, prec: int = 192) -> dict:
    """A proven bound of sup |f| over [breaks[0], breaks[-1]] by Taylor's theorem with the Lagrange remainder on the
    pieces between consecutive break points (strings or numbers, increasing). On a piece with centre c and half-width
    r, for every x in it,
        f(x) = sum_{k<N} a_k(c) (x - c)^k + a_N(xi) (x - c)^N,  a_k = f^(k)/k!,  xi between c and x,
    so |f(x)| <= sum_{k<N} |a_k(c)| r^k + sup_piece |a_N| r^N. fser(z0, n) returns the power series of f about the
    ball z0 to n terms; called with the point c it gives the a_k(c), called with the whole piece as one ball its
    order-N coefficient encloses a_N at every point of the piece (power-series arithmetic on ball coefficients)."""
    old_p, old_c = ctx.prec, ctx.cap
    ctx.prec, ctx.cap = prec, order + 1
    try:
        pts = [arb(str(b)) for b in breaks]
        worst, least = arb(0), arb(0)
        for a, b in zip(pts, pts[1:]):
            c = arb(((a + b) / 2).mid())
            r = arb(((b - c).union(c - a)).upper())
            pc = fser(c, order + 1)
            pw = fser(c + arb(0, 1) * r, order + 1)
            s = abs(pw[order]) * r ** order
            for k in range(order):
                s = s + abs(pc[k]) * r ** k
            if not s.is_finite():
                raise ValueError(f"not enclosed on the piece at {c}")
            worst = worst.union(s)
        return {"range": f"{breaks[0]} <= z <= {breaks[-1]}", "bound": sf_up(worst), "pieces": len(pts) - 1,
                "order": order}
    finally:
        ctx.prec, ctx.cap = old_p, old_c


# ============================================================================ 2. the Lambert W function
#
# Barry et al. 2000, principal branch, x >= 0:
#   W0(x) ~ (1 + e) ln( (6/5) x / ln( (12/5) x / ln(1 + (12/5) x) ) ) - e ln( 2x / ln(1 + 2x) ),   e = 0.4586887.

SF_BARRY_EPS = "0.4586887"


def sf_w0_exact(env):
    """W0(x), exact (Arb's Lambert W; the jet has .lambertw())."""
    return env["x"].lambertw()


def sf_barry_w0(eps: str = SF_BARRY_EPS, c: str = "2.4"):
    """The formula as printed (used for x >= 1); the inner constant is c = 12/5 and the outer one c/2 = 6/5."""
    def f(env):
        x = env["x"]
        e, cc = sf_n(eps), sf_n(c)
        inner = (cc * x / (1 + cc * x).log()).log()
        return (1 + e) * (cc / 2 * x / inner).log() - e * (2 * x / (1 + 2 * x).log()).log()
    return f


def sf_barry_k(u):
    """k(u) = -ln(I_0(u))/u = ln(u/ln(1 + u))/u, regular at 0 (k(0) = 1/2): with I_0 = 1 - u I_1 and
    ln(1 + v) = v I_0(v), v = -u I_1(u) in (-1, 0]:  k = I_1(u) I_0(-u I_1(u))."""
    i1 = SF_I1(u)
    return i1 * SF_I0(-u * i1)


def sf_barry_w0_over_x(eps: str = SF_BARRY_EPS, c: str = "2.4"):
    """The same formula divided by x, with every 0/0 at x = 0 removed (used for 0 <= x <= 1). With u = c x:
      ln(c x/ln(1 + c x)) = u k(u);   (c/2) x/(u k(u)) = 1/(2 k(u));   2 k(u) = 1 + u j(u),
      j(u) = -2 I_2(u) + I_1(u) I_1(v) (1 - 2 u I_2(u)),  v = -u I_1(u)
    (from I_1(u) = 1/2 - u I_2(u) and I_0(v) = 1 - v I_1(v)); so the first logarithm is -ln(1 + u j) = -u j I_0(u j)
    and the second is 2x k(2x):
      approx/x = -(1 + e) c j(u) I_0(u j(u)) - 2 e k(2x)        (= 1 at x = 0, where j = -5/12 and k = 1/2)."""
    def f(env):
        x = env["x"]
        e, cc = sf_n(eps), sf_n(c)
        u = cc * x
        i1, i2 = SF_I1(u), SF_I2(u)
        j = -2 * i2 + i1 * SF_I1(-u * i1) * (1 - 2 * u * i2)
        return -(1 + e) * cc * j * SF_I0(u * j) - 2 * e * sf_barry_k(2 * x)
    return f


def sf_w0_over_x_ball(x) -> acb:
    """W0(x)/x = exp(-W0(x)) on a real ball x > -1/e: decreasing in x (W0 increases), enclosed by its end values;
    equal to 1 at x = 0."""
    if not sf_real(x) > arb("-0.3"):
        raise ValueError("W0(x)/x is used here for x > -0.3")
    return C._mono(lambda w: (-w.lambertw()).exp(), acb(x))


def sf_dw0_over_x_ball(x) -> acb:
    """d/dx exp(-W0) = -exp(-2 W0)/(1 + W0) (from W0' = exp(-W0)/(1 + W0)): negative and increasing in x."""
    def d(w):
        v = w.lambertw()
        return -(-2 * v).exp() / (1 + v)
    return C._mono(d, acb(x))


sf_w0_over_x = C.smooth(sf_w0_over_x_ball, sf_dw0_over_x_ball)


def sf_barry_w0_rel_small(eps: str = SF_BARRY_EPS, c: str = "2.4"):
    """approx/W0 - 1 = (approx/x)/(W0/x) - 1 on 0 <= x <= 1 (regular at x = 0, where it is 0)."""
    f = sf_barry_w0_over_x(eps, c)
    return lambda env: f(env) / sf_w0_over_x(env["x"]) - 1


def sf_barry_w0_large_lemma(X: str = "1e100", eps: str = SF_BARRY_EPS, c: str = "2.4") -> dict:
    """A proven bound of |approx/W0 - 1| for every x >= X (X >= e^50).

    Write L = ln x >= L0 = ln X. With a = ln(1 + c x) in (L + ln c, L + ln c + 1) and A1 = ln(c x/a) = L + ln c -
    ln a, the formula is
        approx = L + K0 - (1 + e) ln A1 + e ln ln(1 + 2x),   K0 = (1 + e) ln(c/2) - e ln 2,
    and so  approx - W0 = K0 - (1 + e) ln(A1/L) + e ln(ln(1 + 2x)/L) - (W0 - L + ln L).
    (i) A1/L lies in [1 - ln(L + ln c + 1)/L, 1] (c > 1 and a >= c), and ln(L + k)/L decreases for L >= e;
    (ii) ln(1 + 2x)/L lies in [1, 1 + (ln 2 + 1)/L];
    (iii) 0 <= W0 - L + ln L <= (e/(e-1)) ln L/L for x >= e (Hoorfar and Hassani, J. Inequal. Pure Appl. Math. 9
    (2008) art. 51, Theorem 2.7), and ln L/L decreases for L >= e.
    So approx - W0 lies in K0 + (1 + e) [0, -ln(1 - ln(L0 + ln c + 1)/L0)] + e [0, ln(1 + (ln 2 + 1)/L0)]
    - [0, (e/(e-1)) ln L0/L0] =: J for every L >= L0, and W0 >= L - ln L >= L0 - ln L0. The bound is
    max |J|/(L0 - ln L0)."""
    e, cc = arb(eps), arb(c)
    L0 = arb(X).log()
    if not L0 >= 50:
        raise ValueError("the lemma is written for X >= e^50")
    K0 = (1 + e) * (cc / 2).log() - e * arb(2).log()
    p1 = (1 + e) * -(1 - (L0 + cc.log() + 1).log() / L0).log()
    p2 = e * (1 + (arb(2).log() + 1) / L0).log()
    p3 = arb(1).exp() / (arb(1).exp() - 1) * L0.log() / L0
    lo, hi = K0 - p3, K0 + p1 + p2
    worst = abs(lo).union(abs(hi))
    return {"range": f"x >= {X}", "bound": sf_up(arb(worst.upper()) / (L0 - L0.log()))}


# Barry et al. (1993, quoted in 2000), branch W_-1, -1/e <= x < 0:
#   W_-1(x) ~ -1 - s - (2/M1) [1 - 1/(1 + (M1 sqrt(s/2))/(1 + M2 s exp(M3 sqrt(s))))],   s = -1 - ln(-x),
#   M1 = 0.3361, M2 = -0.0042, M3 = -0.0201.
# Parametrised by p = -W_-1 - 1 >= 0 (so the exact value is -(1 + p), no equation to solve): x = -(1 + p) e^-(1+p),
#   s = p - ln(1 + p) = p^2 I_1(p),   sqrt(s) = p sqrt(I_1(p))       (regular at p = 0).
# With D = 1 + M2 s exp(M3 sqrt(s)) and r = M1 sqrt(s/2):  (2/M1)[1 - 1/(1 + r/D)] = sqrt(2 s)/(D + r), the same
# number wherever D != 0, and the continuous value where D = 0 (D changes sign near s = 346 because M2 < 0).

SF_BARRY_M = ("0.3361", "-0.0042", "-0.0201")


def sf_barry_wm1_rel(M=SF_BARRY_M):
    """approx/W_-1 - 1 as a function of p = -W_-1 - 1 >= 0:  (1 + s + sqrt(2s)/(D + M1 sqrt(s/2)))/(1 + p) - 1."""
    def h(env):
        p = env["p"]
        m1, m2, m3 = (sf_n(m) for m in M)
        i1 = SF_I1(p)
        rs = p * i1.sqrt()                       # sqrt(s)
        s = p * p * i1
        D = 1 + m2 * s * (m3 * rs).exp()
        r2 = acb(arb(2).sqrt())
        return (1 + s + r2 * rs / (D + m1 * rs / r2)) / (1 + p) - 1
    return h


def sf_barry_wm1_large_lemma(P: str = "1e7", M=SF_BARRY_M) -> dict:
    """A proven bound of |approx/W_-1 - 1| for every p >= P (that is, for -(1+P) e^-(1+P) <= x < 0).

    s = p - ln(1 + p) increases with p; let s0 = s(P) > (2/M3)^2. For s >= s0, s exp(M3 sqrt(s)) decreases (its
    logarithmic derivative 1/s + M3/(2 sqrt(s)) is negative), so 0 <= 1 - D <= d0 = |M2| s0 exp(M3 sqrt(s0)) < 1 and
    D > 0. Then Y = sqrt(2s)/(D + M1 sqrt(s/2)) lies in (0, 2/M1), and approx - W_-1 = -1 - s - Y + 1 + p =
    ln(1 + p) - Y lies in (-2/M1, ln(1 + p)). So |approx/W_-1 - 1| <= max(ln(1 + p), 2/M1)/(1 + p), and
    ln(1 + p)/(1 + p) decreases for p >= e - 1."""
    m1, m2, m3 = (arb(m) for m in M)
    Pb = arb(P)
    s0 = Pb - (1 + Pb).log()
    if not (s0 > (2 / m3) ** 2 and m1 > 0 and m3 < 0):
        raise ValueError("P is too small for this lemma")
    d0 = abs(m2) * s0 * (m3 * s0.sqrt()).exp()
    if not d0 < 1:
        raise ValueError("D may vanish beyond P")
    worst = (1 + Pb).log().union(2 / m1)
    return {"range": f"p = -W - 1 >= {P}", "bound": sf_up(arb(worst.upper()) / (1 + Pb)), "d0": sf_up(d0)}


# ============================================================================ 3. error function, normal distribution

def sf_erf_exact(env):
    return env["x"].erf()


def sf_erfc_exact(env):
    return env["x"].erfc()


def sf_phi_exact(env):
    """Phi(x) = (1 + erf(x/sqrt 2))/2, the standard normal distribution function."""
    return (1 + (env["x"] / acb(arb(2).sqrt())).erf()) / 2


def sf_winitzki_a() -> acb:
    """a = 8 (pi - 3)/(3 pi (4 - pi)) = 0.140012..."""
    p = arb.pi()
    return acb(8 * (p - 3) / (3 * p * (4 - p)))


def sf_winitzki_erf(a=None, k: str = "4"):
    """Winitzki: erf x ~ sqrt(1 - exp(-x^2 (4/pi + a x^2)/(1 + a x^2))), x >= 0; a = None is the closed-form value
    8 (pi - 3)/(3 pi (4 - pi)), a = "0.147" the adjusted one. (k is the printed 4 of 4/pi.)"""
    def f(env):
        x = env["x"]
        aa = sf_winitzki_a() if a is None else sf_n(a)
        s = x * x
        y = s * (sf_n(k) / sf_pi() + aa * s) / (1 + aa * s)
        return (1 - (-y).exp()).sqrt()
    return f


def sf_winitzki_erfc_rel(a=None, k: str = "4"):
    """The relative error of the same formula read on the complement: (1 - approx)/erfc(x) - 1, with
    1 - sqrt(1 - q) = q/(1 + sqrt(1 - q)), q = exp(-y), so that nothing cancels in the far tail. As x -> oo,
    y -> x^2 + (4/pi - 1)/a while erfc(x) ~ exp(-x^2)/(x sqrt pi): the ratio grows like x and is unbounded."""
    def h(env):
        x = env["x"]
        aa = sf_winitzki_a() if a is None else sf_n(a)
        s = x * x
        q = (-(s * (sf_n(k) / sf_pi() + aa * s) / (1 + aa * s))).exp()
        return q / (1 + (1 - q).sqrt()) / x.erfc() - 1
    return h


def sf_winitzki_small_lemma(delta: str, a=None, k: str = "4") -> dict:
    """Proven bounds of the relative error |approx/erf - 1| and of the absolute error |approx - erf| for
    0 < x <= delta.

    y(x) = x^2 q(x^2), q(s) = (4/pi + a s)/(1 + a s), which decreases from 4/pi (4/pi > 1), so q(delta^2) <= q <=
    4/pi. From y - y^2/2 <= 1 - exp(-y) <= y:  x sqrt(q(delta^2) (1 - y_max/2)) <= approx <= x sqrt(4/pi), and from
    the alternating series (2/sqrt pi)(x - x^3/3) <= erf x <= (2/sqrt pi) x. Hence approx/erf lies in
    [sqrt(pi q(delta^2) (1 - y_max/2)/4), 1/(1 - delta^2/3)], and both functions lie in [0, (2/sqrt pi) delta]."""
    d = arb(delta)
    aa = sf_winitzki_a().real if a is None else arb(a)
    q0 = arb(k) / arb.pi()
    qd = (q0 + aa * d * d) / (1 + aa * d * d)
    ymax = d * d * q0
    lo = (arb.pi() * qd * (1 - ymax / 2) / 4).sqrt()
    hi = (q0 * arb.pi() / 4).sqrt() / (1 - d * d / 3)
    rel = abs(lo - 1).union(abs(hi - 1))
    absb = 2 * d / arb.pi().sqrt() * (q0 * arb.pi() / 4).sqrt().union(arb(1))
    return {"range": f"0 < x <= {delta}", "bound": sf_up(rel), "absolute_bound": sf_up(absb)}


def sf_to_one_tail_lemma(approx, exact, X: str, name: str = "x") -> dict:
    """For two functions that both increase to the limit 1 (stay below 1) on x >= X: for every x >= X both lie in
    [f(X), 1], so |approx - exact| <= max(1 - approx(X), 1 - exact(X)) and
    |approx/exact - 1| <= that/exact(X). (That each formula increases is stated where the lemma is used.)"""
    Xb = acb(arb(X))
    a, e = sf_real(approx({name: Xb})), sf_real(exact({name: Xb}))
    if not (a <= 1 and e <= 1 and e > 0):
        raise ValueError("the tail lemma needs both functions at most 1 at X")
    gap = arb(((1 - a).union(1 - e)).upper())
    return {"range": f"x >= {X}", "bound": sf_up(gap), "relative_bound": sf_up(gap / e)}


def sf_from_start_lemma(approx, exact, delta: str, start, name: str = "x") -> dict:
    """For two functions that both increase from the same value `start` at x = 0: for 0 <= x <= delta both lie in
    [start, f(delta)], so |approx - exact| <= max(approx(delta), exact(delta)) - start."""
    d = acb(arb(delta))
    a, e = sf_real(approx({name: d})), sf_real(exact({name: d}))
    return {"range": f"0 <= x <= {delta}", "bound": sf_up(a.union(e) - arb(start))}


def sf_polya(k: str = "2"):
    """Polya 1945: Phi(x) ~ (1/2)(1 + sqrt(1 - exp(-2 x^2/pi))), x >= 0."""
    def f(env):
        x = env["x"]
        return (1 + (1 - (-(sf_n(k) * x * x / sf_pi())).exp()).sqrt()) / 2
    return f


def sf_logistic(D: str = "1.702"):
    """The logistic approximation Phi(x) ~ 1/(1 + exp(-D x)), D = 1.702 (or 1.7)."""
    return lambda env: 1 / (1 + (-(sf_n(D) * env["x"])).exp())


def sf_bowling(g1: str = "0.07056", g2: str = "1.5976"):
    """Bowling et al. 2009: Phi(x) ~ 1/(1 + exp(-(0.07056 x^3 + 1.5976 x)))."""
    def f(env):
        x = env["x"]
        return 1 / (1 + (-(sf_n(g1) * x * x * x + sf_n(g2) * x)).exp())
    return f


def sf_soranzo(b: str = "22", c: str = "41"):
    """Soranzo and Epure 2014: Phi(x) ~ 2^(-22^(1 - 41^(x/10))), x >= 0."""
    def f(env):
        x = env["x"]
        inner = (arb(c).log() * x / 10).exp()
        return (-(arb(2).log()) * (arb(b).log() * (1 - inner)).exp()).exp()
    return f


def sf_tanh_erf(c=(11, 123)):
    """erf x ~ tanh((2/sqrt pi)(x + (11/123) x^3))."""
    def f(env):
        x = env["x"]
        return (2 / sf_pi().sqrt() * (x + sf_q(*c) * x * x * x)).tanh()
    return f


def sf_abs_error(approx, exact):
    """h = approx - exact, for claims stated as an absolute error."""
    return lambda env: approx(env) - exact(env)


# ---------------------------------------------------------------------------- Mills' ratio and the Q function
#
# m(x) = Q(x)/phi(x) = sqrt(pi/2) exp(x^2/2) erfc(x/sqrt 2) = integral_0^oo exp(-x s - s^2/2) ds: positive and
# decreasing, and m'(x) = x m(x) - 1 is negative and increasing (m is convex). Both are enclosed on a wide ball by
# their end values. For x > 0: x/(x^2 + 1) < m(x) < 1/x (Gordon 1941).

def sf_mills_point(x) -> acb:
    x = acb(x)
    return (arb.pi() / 2).sqrt() * (x * x / 2).exp() * (x / arb(2).sqrt()).erfc()


sf_mills = C.smooth(lambda x: C._mono(sf_mills_point, acb(x)),
                    lambda x: C._mono(lambda w: w * sf_mills_point(w) - 1, acb(x)))


def sf_bs_rel(a="0.339", b="5.510"):
    """Borjesson and Sundberg 1979: Q(x) ~ phi(x)/((1 - a) x + a sqrt(x^2 + b)), x >= 0. Relative error on Q:
    approx/Q - 1 = 1/(m(x) ((1 - a) x + a sqrt(x^2 + b))) - 1. a, b: decimal strings, or the string "1/pi" / "2pi"."""
    def val(v):
        return 1 / sf_pi() if v == "1/pi" else 2 * sf_pi() if v == "2pi" else sf_n(v)

    def h(env):
        x = env["x"]
        aa, bb = val(a), val(b)
        return 1 / (sf_mills(x) * ((1 - aa) * x + aa * (x * x + bb).sqrt())) - 1
    return h


def sf_bs_tail_lemma(X: str, a="0.339", b="5.510") -> dict:
    """A proven bound of the relative error for x >= X > 0. x/(x^2 + 1) < m < 1/x and
    x <= (1 - a) x + a sqrt(x^2 + b) <= x + a b/(2x) (0 < a < 1, sqrt(x^2 + b) <= x + b/(2x)) give
    1/(1 + a b/(2 x^2)) <= approx/Q <= 1 + 1/x^2, so |approx/Q - 1| <= max(1, a b/2)/X^2."""
    aa = 1 / arb.pi() if a == "1/pi" else arb(a)
    bb = 2 * arb.pi() if b == "2pi" else arb(b)
    if not (aa > 0 and aa < 1 and bb > 0):
        raise ValueError("the lemma needs 0 < a < 1 and b > 0")
    Xb = arb(X)
    return {"range": f"x >= {X}", "bound": sf_up(arb(1).union(aa * bb / 2) / (Xb * Xb))}


# ---------------------------------------------------------------------------- Numerical Recipes erfcc
#
# erfc(x) ~ t exp(-x^2 + P(t)), t = 1/(1 + x/2), x >= 0, P a polynomial of degree 9 (coefficients below).
# With erfc(x) exp(x^2) = sqrt(2/pi) m(x sqrt 2):  approx/erfc = t exp(P(t)) / (sqrt(2/pi) m(x sqrt 2)).
# For large x: x sqrt(pi) exp(x^2) erfc(x) = M(w), w = 1/x^2,
#   M(w) = integral_0^oo e^-s (1 + s w)^(-1/2) ds ~ sum_k (-1)^k (2k-1)!!/2^k w^k.
# (1 + y)^(-1/2) and its derivative -(1/2)(1 + y)^(-3/2) have Taylor remainders (Lagrange form) bounded by the first
# neglected term for y >= 0, because every derivative of (1 + y)^(-c) decreases in absolute value on y >= 0;
# integrating against e^-s gives: the series of M and the series of M' (term by term) are both enveloping, the
# remainder after the term k = K at most (2K+1)!!/2^(K+1) w^(K+1), respectively (K+1)(2K+1)!!/2^(K+1) w^K.

SF_NR_ERFC = ("-1.26551223", "1.00002368", "0.37409196", "0.09678418", "-0.18628806", "0.27886807",
              "-1.13520398", "1.48851587", "-0.82215223", "0.17087277")
SF_ERFC_ASYM_TERMS = 40


def sf_erfc_asym_ball(w, deriv: bool = False, K: int = SF_ERFC_ASYM_TERMS) -> acb:
    """M(w) (or M'(w)) for 0 <= w <= 1/60 (it is used for x >= 8) from the enveloping asymptotic series."""
    wr = sf_real(w)
    Wm = arb(abs(wr).upper())
    if not Wm <= arb(1) / 60:
        raise ValueError("the asymptotic enclosure is used for w <= 1/60 only")
    coef = [arb(1)]
    for k in range(1, K + 2):
        coef.append(coef[-1] * (2 * k - 1) / 2)             # (2k-1)!!/2^k
    s = arb(0)
    if not deriv:
        for k in range(K, -1, -1):
            s = s * (-wr) + coef[k]
        return acb(s + arb(0, 1) * (coef[K + 1] * Wm ** (K + 1)))
    for k in range(K, 0, -1):
        s = s * (-wr) + coef[k] * k
    return acb(-s + arb(0, 1) * (coef[K + 1] * (K + 1) * Wm ** K))


sf_erfc_asym = C.smooth(sf_erfc_asym_ball, lambda w: sf_erfc_asym_ball(w, True))


def sf_nr_poly(t, coefs):
    s = 0
    for c in reversed(coefs):
        s = s * t + sf_n(c)
    return s


def sf_nr_erfc_rel(coefs=SF_NR_ERFC, half: str = "0.5"):
    """approx/erfc - 1 for the Numerical Recipes erfcc formula. env['x'] (x >= 0, through Mills' ratio) or env['t']
    (t = 1/(1 + x/2) in [0, 0.2], that is x >= 8, through the asymptotic enclosure; t = 0 is the limit x -> oo):
    there x = (1 - t)/(half t), w = 1/x^2 = (half t/(1 - t))^2 and
    approx/erfc = t exp(P(t)) x sqrt(pi)/M(w) = sqrt(pi) (1 - t) exp(P(t))/(half M(w))."""
    def h(env):
        hf = sf_n(half)
        if "t" in env:
            t = env["t"]
            rx = hf * t / (1 - t)                               # 1/x
            w = rx * rx
            return sf_pi().sqrt() * (1 - t) * sf_nr_poly(t, coefs).exp() / (hf * sf_erfc_asym(w)) - 1
        x = env["x"]
        t = 1 / (1 + hf * x)
        r2 = acb(arb(2).sqrt())
        return t * sf_nr_poly(t, coefs).exp() / ((2 / sf_pi()).sqrt() * sf_mills(x * r2)) - 1
    return h


# ============================================================================ floating-point helpers (tests, guesses)

def sf_float(b) -> float:
    """The midpoint of a ball or jet value as a float (for measurements and starting guesses only)."""
    if isinstance(b, D1):
        b = b.v
    return float(acb(b).real.mid())


# ====================================================================================================================
# Section `statphys`: Fermi-Dirac integrals, inverse Langevin function, Debye heat capacity
# ====================================================================================================================

"""Batch 4, area statphys: closed-form fits used in semiconductor, polymer and solid-state physics, each against
its exact special-function definition.

1. Fermi-Dirac integrals F_j(eta) = (1/Gamma(j+1)) integral_0^oo x^j/(exp(x - eta) + 1) dx = -Li_(j+1)(-e^eta)
   (the normalisation WITH 1/Gamma(j+1), so that F_j -> e^eta for eta -> -oo; F_1/2 carries the 2/sqrt(pi)): the
   fits of Bednarczyk and Bednarczyk (1978) and Aymerich-Humet, Serra-Mestres and Millan (1981, 1983), and the
   inverse fits (reduced Fermi energy from the reduced density) of Joyce and Dixon (1977) and Nilsson (1973).
2. The inverse Langevin function: L(x) = coth x - 1/x; an approximant A(y) of L^-1 has relative error
   A(L(x))/x - 1 at y = L(x), so sweeping x over (0, oo) covers y in (0, 1) with no root-finding.
3. The Debye heat-capacity function C_V/(3Nk) = 3 x^-3 integral_0^x t^4 e^t/(e^t - 1)^2 dt, x = Theta/T, by the
   polylogarithm closed form of the Debye integral; the Pade fit of Goetsch et al. (2012).

Every top-level name starts with sp_ / SP_. Docstrings carry the mathematics of each enclosure and lemma."""

def sp_n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def sp_q(p: int, q: int = 1) -> acb:
    return acb(arb(p) / q)


def sp_ball(z) -> acb:
    """The value ball of a ball or of a first-order jet."""
    return z.v if isinstance(z, C.D1) else acb(z)


def sp_up(x) -> float:
    """A float that is >= every point of the real ball x."""
    return math.nextafter(float(arb(x).upper()), math.inf)


def sp_absup(x) -> float:
    """A float that is >= |t| for every point t of the real ball x."""
    x = acb(x)
    if not x.is_finite():
        raise ValueError("not enclosed")
    return sp_up(abs(x.real))


def sp_poly(coefs):
    """c0 + c1 y + c2 y^2 + ... with the coefficients exactly as written (decimal strings), by Horner's rule; works
    on balls and on jets."""
    def f(y):
        s = sp_n(coefs[-1])
        for c in reversed(coefs[:-1]):
            s = s * y + sp_n(c)
        return s
    return f


def sp_abs_error(approx, exact):
    """h = approx - exact, for claims stated as an absolute error (passed to the prover as error=)."""
    return lambda env: approx(env) - exact(env)


# ============================================================================ 1. Fermi-Dirac integrals

def sp_fd_point(order2: int, eta) -> acb:
    """F_j(eta) = -Li_(j+1)(-e^eta) for j = order2/2, by Arb's polylogarithm (meant for a narrow ball eta)."""
    v = -((-(acb(eta).exp())).polylog(acb(order2 + 2) / 2))
    if not v.is_finite():
        raise ValueError("polylog not enclosed")
    return acb(v.real)


def sp_fd_ball(order2: int, eta) -> acb:
    """F_j on a real ball of any width, j = order2/2 >= -1.
    Theorem used: for s = j + 1 > 0, F_j(eta) = (1/Gamma(s)) integral_0^oo x^(s-1)/(exp(x - eta) + 1) dx and the
    integrand increases with eta at every x, so F_j increases; F_(-1) is the logistic function 1/(1 + e^-eta),
    increasing too. An increasing function on an interval is enclosed by its two end values (C._mono)."""
    if order2 < -2:
        raise ValueError("monotone enclosure only for orders >= -1")
    return C._mono(lambda e: sp_fd_point(order2, e), acb(eta))


def sp_fd(order2: int):
    """F_j as a function for prover callables (balls and jets), j = order2/2 >= 0; dF_j/d eta = F_(j-1)
    (differentiate -Li_s(-e^eta) term by term for eta < 0; both sides are real-analytic in eta)."""
    if order2 < 0:
        raise ValueError("orders >= 0 only (the derivative F_(j-1) must be monotone too)")
    return C.smooth(lambda z: sp_fd_ball(order2, z), lambda z: sp_fd_ball(order2 - 2, z))


def sp_fd_exact(order2: int):
    f = sp_fd(order2)
    return lambda env: f(env["x"])


SP_BEDNARCZYK = ("50", "33.6", "0.68", "0.17")


def sp_bednarczyk(coefs=SP_BEDNARCZYK):
    """Bednarczyk and Bednarczyk (1978), as printed in Kim and Lundstrom's notes (script FD_int_approx.m, 'eqs.
    (22)-(24) of Blakemore 1982'):  F_1/2(eta) ~ 1/(e^-eta + xi),  xi = 3 sqrt(pi)/(4 mu^(3/8)),
    mu = eta^4 + 50 + 33.6 eta (1 - 0.68 exp(-0.17 (eta + 1)^2))."""
    c0, c1, c2, c3 = (sp_n(c) for c in coefs)

    def f(env):
        x = env["x"]
        mu = x ** 4 + c0 + c1 * x * (1 - c2 * (-(c3 * (x + 1) ** 2)).exp())
        xi = 3 * acb(arb.pi().sqrt()) / (4 * mu ** sp_q(3, 8))
        return 1 / ((-x).exp() + xi)
    return f


def sp_boltzmann(env):
    """The non-degenerate (Boltzmann) form F_j(eta) ~ e^eta."""
    return env["x"].exp()


def sp_abspow(c: acb):
    """u -> |u|^c for a real exponent c > 1, for prover callables. |u|^c is continuously differentiable with
    derivative c sgn(u) |u|^(c-1). On a real ball [lo, hi]: |u| ranges over [m, M] (m = 0 if the ball contains 0)
    and t -> t^c increases on t >= 0, so the value lies between m^c and M^c; the derivative is an increasing
    function of u (odd, and increasing on u >= 0 because c > 1), so it lies between its two end values."""
    c = acb(c)
    cr = c.real

    def p(t: arb, e: arb) -> arb:          # t^e for an exact t >= 0, e > 0
        return t ** e if t > 0 else arb(0)

    def ends(u):
        u = acb(u)
        if not u.imag.is_zero():
            raise ValueError("a real ball is needed")
        return arb(u.real.lower()), arb(u.real.upper())

    def f(u):
        lo, hi = ends(u)
        if lo > 0:
            m, M = lo, hi
        elif hi < 0:
            m, M = -hi, -lo
        else:
            m, M = arb(0), arb(max(-lo, hi))
        return acb(p(m, cr).union(p(M, cr)))

    def d1(t: arb) -> arb:
        if t > 0:
            return cr * t ** (cr - 1)
        if t < 0:
            return -cr * (-t) ** (cr - 1)
        return arb(0)

    def df(u):
        lo, hi = ends(u)
        return acb(d1(lo).union(d1(hi)))
    return C.smooth(f, df)


SP_AH_HALF = ("9.6", "2.13", "2.4")          # (A, b, c) for F_1/2: Blakemore 1982 eq. (25), as printed by Trickey
SP_AH_3HALF = ("14.9", "2.64", "2.25")       # (A, b, c) for F_3/2: Aymerich-Humet et al. 1981 eq. (5)
SP_AH_1983 = ("1", "3.75", "0.025", "1.8", "0.61")   # a^2 = 1 + (15/4)(j+1) + (j+1)^2/40;  b = 1.8 + 0.61 j


def sp_ah_abc(order2: int, coefs=SP_AH_1983):
    """The parameters (A, b, c) of the general-order formula of Aymerich-Humet, Serra-Mestres and Millan (1983),
    as printed in Kim and Lundstrom's script ('eqs. (6)-(7) of [4]'): a = (1 + 15/4 (j+1) + (j+1)^2/40)^(1/2),
    b = 1.8 + 0.61 j, c = 2 + (2 - sqrt 2) 2^(-j); A = a^c."""
    j = sp_q(order2, 2)
    k0, k1, k2, b0, b1 = (sp_n(s) for s in coefs)
    a = (k0 + k1 * (j + 1) + k2 * (j + 1) ** 2).sqrt()
    c = 2 + (2 - acb(2).sqrt()) * (-j * acb(2).log()).exp()
    return a ** c, b0 + b1 * j, c


def sp_aymerich(order2: int, A, b, c):
    """Aymerich-Humet, Serra-Mestres and Millan: with j = order2/2,
        F_j(eta) ~ 1/( (j+1) 2^(j+1) Gamma(j+1) / [b + eta + (|eta - b|^c + A)^(1/c)]^(j+1) + e^-eta ).
    For j = 1/2 the prefactor is 3 sqrt(pi/2), the form of Blakemore's eq. (25)."""
    j = sp_q(order2, 2)
    A, b, c = acb(A), acb(b), acb(c)
    pref = (j + 1) * (acb(2).log() * (j + 1)).exp() * (j + 1).gamma()
    ap = sp_abspow(c)

    def f(env):
        x = env["x"]
        d = b + x + (ap(x - b) + A) ** (1 / c)
        return 1 / (pref / d ** (j + 1) + (-x).exp())
    return f


def sp_aymerich_strings(order2: int, coefs):
    A, b, c = (sp_n(s) for s in coefs)
    return sp_aymerich(order2, A, b, c)


def sp_fd_left_ratio(order2: int, L: float, xi_max: arb) -> dict:
    """A proven bound of |approx/F_j - 1| for eta <= -L (L > 0), for an approximant of the form 1/(e^-eta + xi)
    with 0 <= xi(eta) <= xi_max on that range.
    Lemma: for eta < 0, F_j(eta) = sum_(k>=1) (-1)^(k+1) e^(k eta)/k^(j+1) is an alternating series whose terms
    decrease in size (e^eta < 1, j + 1 > 0), so e^eta (1 - e^eta/2^(j+1)) <= F_j <= e^eta. The approximant is
    e^eta/(1 + xi e^eta), in e^eta [1/(1 + xi_max e^eta), 1]. Hence
        1/(1 + xi_max e^-L) <= approx/F_j <= 1/(1 - e^-L/2^(j+1))."""
    Lb = arb(repr(L))
    if not Lb > 0:
        raise ValueError("L must be positive")
    j = arb(order2) / 2
    e = (-Lb).exp()
    lo = 1 / (1 + arb(xi_max) * e)
    hi = 1 / (1 - e / arb(2) ** (j + 1))
    return {"range": f"eta <= {-L:g}", "bound": max(sp_absup(lo - 1), sp_absup(hi - 1))}


def sp_bednarczyk_xi_max(L: float, coefs=SP_BEDNARCZYK) -> arb:
    """xi <= 3 sqrt(pi)/(4 c0^(3/8)) for eta <= -L when L^3 >= c1: there 0 < 1 - c2 exp(...) <= 1 (0 < c2 < 1), so
    c1 eta (1 - c2 exp(...)) >= c1 eta and mu >= c0 + |eta| (|eta|^3 - c1) >= c0."""
    c0, c1, c2 = arb(coefs[0]), arb(coefs[1]), arb(coefs[2])
    if not (arb(repr(L)) ** 3 >= c1 and c2 > 0 and c2 < 1 and c0 > 0):
        raise ValueError("the lemma needs L^3 >= c1, 0 < c2 < 1, c0 > 0")
    return 3 * arb.pi().sqrt() / (4 * c0 ** (arb(3) / 8))


def sp_aymerich_xi_max(order2: int, b) -> arb:
    """For eta <= 0 < b: d = b + eta + ((b - eta)^c + A)^(1/c) >= b + eta + (b - eta) = 2b (A > 0), so
    xi = (j+1) 2^(j+1) Gamma(j+1)/d^(j+1) <= (j+1) Gamma(j+1)/b^(j+1)."""
    j = arb(order2) / 2
    b = acb(b).real
    if not b > 0:
        raise ValueError("b must be positive")
    return (j + 1) * (j + 1).gamma() / b ** (j + 1)


def sp_fd_sommerfeld_eps(order2: int, X: arb) -> arb:
    """eps with 1 <= F_j(eta) Gamma(j+2)/eta^(j+1) <= 1 + eps for every eta >= X > 0 (j = order2/2 >= 0): a proven
    two-sided form of the leading Sommerfeld term.
    Lemma. Put f(t) = 1/(e^t + 1) and G = Gamma(j+1) F_j(eta) = integral_0^oo x^j f(x - eta) dx. With
    1/(e^-t + 1) = 1 - f(t):
        G - eta^(j+1)/(j+1) = integral_0^eta [(eta+t)^j - (eta-t)^j] f(t) dt + integral_eta^oo (eta+t)^j f(t) dt,
    and both integrals are >= 0 for j >= 0 (lower bound). Upper bound, using f(t) <= e^-t and
    integral_0^oo t f(t) dt = pi^2/12:
      j >= 1: (eta+t)^j - (eta-t)^j = integral_(-t)^t j (eta+s)^(j-1) ds <= 2 t j (2 eta)^(j-1) for t <= eta, so
              the first integral is <= j 2^j eta^(j-1) pi^2/12;
      0 < j < 1: for t <= eta/2 the same integrand is <= j (eta/2)^(j-1), giving <= j 2^(2-j) eta^(j-1) pi^2/12; for
              eta/2 <= t <= eta the bracket is <= (2 eta)^j and integral_(eta/2)^oo e^-t dt = e^(-eta/2);
      j = 0: the first integral is 0.
    Second integral: (eta+t)^j <= (2t)^j for t >= eta and e^-t <= e^(-eta/2) e^(-t/2), so it is
    <= 2^j e^(-eta/2) integral_0^oo t^j e^(-t/2) dt = 2^(2j+1) Gamma(j+1) e^(-eta/2).
    Dividing by eta^(j+1)/(j+1):
        eps(eta) = (j+1) j k pi^2/(12 eta^2) + [0<j<1] (j+1) 2^j e^(-eta/2)/eta
                   + (j+1) 2^(2j+1) Gamma(j+1) e^(-eta/2)/eta^(j+1),      k = 2^j (j >= 1), 2^(2-j) (0 < j < 1).
    Every term decreases with eta, so eps(eta) <= eps(X) for eta >= X."""
    if order2 < 0:
        raise ValueError("orders >= 0 only")
    X = arb(X)
    j = arb(order2) / 2
    two = arb(2)
    eps = (j + 1) * two ** (2 * j + 1) * (j + 1).gamma() * (-X / 2).exp() / X ** (j + 1)
    if order2 >= 2:
        eps += (j + 1) * j * two ** j * arb.pi() ** 2 / (12 * X * X)
    elif order2 == 1:
        eps += (j + 1) * j * two ** (2 - j) * arb.pi() ** 2 / (12 * X * X) + (j + 1) * two ** j * (-X / 2).exp() / X
    return eps


def sp_bednarczyk_right_lemma(X: float, coefs=SP_BEDNARCZYK) -> dict:
    """A proven bound of |approx/F_1/2 - 1| for eta >= X (X >= 2).
    With lead = 4 eta^(3/2)/(3 sqrt pi) = 1/xi0: mu = eta^4 (1 + delta) with
    0 <= delta = c0/eta^4 + c1 (1 - c2 exp(...))/eta^3 <= c0/X^4 + c1/X^3 = dmax (0 < 1 - c2 exp(...) <= 1), so
    xi/xi0 = (1 + delta)^(-3/8) lies in [(1 + dmax)^(-3/8), 1]; e^-eta/xi0 = 4 eta^(3/2) e^-eta/(3 sqrt pi) <= its
    value kappa at X (decreasing for eta >= 3/2). So approx/lead = 1/(e^-eta/xi0 + xi/xi0) lies in
    [1/(1 + kappa), (1 + dmax)^(3/8)], and F_1/2/lead lies in [1, 1 + eps] (sp_fd_sommerfeld_eps). Hence
        1/((1 + kappa)(1 + eps)) <= approx/F_1/2 <= (1 + dmax)^(3/8)."""
    Xb = arb(repr(X))
    c0, c1, c2 = arb(coefs[0]), arb(coefs[1]), arb(coefs[2])
    if not (Xb >= 2 and c2 > 0 and c2 < 1 and c0 > 0 and c1 > 0):
        raise ValueError("the lemma needs X >= 2, 0 < c2 < 1, c0, c1 > 0")
    dmax = c0 / Xb ** 4 + c1 / Xb ** 3
    kappa = 4 * Xb ** (arb(3) / 2) * (-Xb).exp() / (3 * arb.pi().sqrt())
    eps = sp_fd_sommerfeld_eps(1, Xb)
    lo = 1 / ((1 + kappa) * (1 + eps))
    hi = (1 + dmax) ** (arb(3) / 8)
    return {"range": f"eta >= {X:g}", "bound": max(sp_absup(lo - 1), sp_absup(hi - 1))}


def sp_aymerich_right_lemma(order2: int, A, b, c, X: float) -> dict:
    """A proven bound of |approx/F_j - 1| for eta >= X (X > b + 1, X >= j + 1, c >= 1, A > 0), j = order2/2.
    With lead = eta^(j+1)/Gamma(j+2): approx/lead = 1/((2 eta/d)^(j+1) + kappa(eta)),
    kappa = e^-eta eta^(j+1)/Gamma(j+2), decreasing for eta >= j + 1. For eta > b,
    d = b + eta + ((eta-b)^c + A)^(1/c) and (eta-b) <= ((eta-b)^c + A)^(1/c) <= (eta-b)(1 + A/(c (eta-b)^c))
    (Bernoulli: (1+z)^(1/c) <= 1 + z/c for c >= 1), so 1 <= d/(2 eta) <= 1 + delta,
    delta = A/(2 c eta (eta-b)^(c-1)), decreasing in eta. So approx/lead lies in [1/(1 + kappa(X)),
    (1 + delta(X))^(j+1)] and F_j/lead in [1, 1 + eps(X)] (sp_fd_sommerfeld_eps):
        1/((1 + kappa)(1 + eps)) <= approx/F_j <= (1 + delta)^(j+1)."""
    Xb = arb(repr(X))
    j = arb(order2) / 2
    A, b, c = acb(A).real, acb(b).real, acb(c).real
    if not (Xb > b + 1 and Xb >= j + 1 and c >= 1 and A > 0):
        raise ValueError("the lemma needs X > b + 1, X >= j + 1, c >= 1, A > 0")
    delta = A / (2 * c * Xb * (Xb - b) ** (c - 1))
    kappa = (-Xb).exp() * Xb ** (j + 1) / (j + 2).gamma()
    eps = sp_fd_sommerfeld_eps(order2, Xb)
    lo = 1 / ((1 + kappa) * (1 + eps))
    hi = (1 + delta) ** (j + 1)
    return {"range": f"eta >= {X:g}", "bound": max(sp_absup(lo - 1), sp_absup(hi - 1))}


# ---------------------------------------------------------------- inverse: reduced Fermi energy from the density

SP_JOYCE_DIXON = ("3.53553e-1", "-4.95009e-3", "1.48386e-4", "-4.42563e-6")


def sp_joyce_dixon(coefs=SP_JOYCE_DIXON):
    """Joyce and Dixon (1977): eta ~ ln u + A1 u + A2 u^2 + A3 u^3 + A4 u^4, u = n/Nc = F_1/2(eta). The A_m are
    the coefficients of the reversed series of F_1/2 in e^eta (A1 = 2^(-3/2), A2 = 3/16 - sqrt(3)/9, ...) to six
    figures. Returned as a function of env['x'] = eta (the density is computed from eta, so no root is needed):
    the value is the eta the formula gives back."""
    F = sp_fd(1)

    def f(env):
        u = F(env["x"])
        s = 0
        for a in reversed(coefs):
            s = (s + sp_n(a)) * u
        return u.log() + s
    return f


def sp_joyce_dixon_left_lemma(L: float, coefs=SP_JOYCE_DIXON) -> dict:
    """A proven bound of |eta_formula - eta| for eta <= -L (L > 0).
    Lemma: e^eta (1 - e^eta/2^(3/2)) <= u = F_1/2 <= e^eta (alternating series, see sp_fd_left_ratio), so
    ln(1 - e^-L/2^(3/2)) <= ln u - eta <= 0, and |sum A_m u^m| <= sum |A_m| e^(-mL)."""
    Lb = arb(repr(L))
    if not Lb > 0:
        raise ValueError("L must be positive")
    e = (-Lb).exp()
    b = -(1 - e / arb(8).sqrt()).log() + sum((abs(arb(a)) * e ** (m + 1) for m, a in enumerate(coefs)), arb(0))
    return {"range": f"eta <= {-L:g}", "bound": sp_up(b)}


def sp_atanh_ratio_point(w: arb, terms: int = 60) -> tuple:
    """(S, S') for S(w) = atanh(sqrt w)/sqrt w = sum_(k>=0) w^k/(2k+1) at a point 0 <= w <= 1/4: the first `terms`
    terms plus a proven tail. Tails: sum_(k>=N) w^k/(2k+1) <= w^N/((2N+1)(1-w)) and
    sum_(k>=N) k w^(k-1)/(2k+1) <= (1/2) w^(N-1)/(1-w) (geometric series; k/(2k+1) < 1/2)."""
    if not (w >= 0 and w <= arb("0.25")):
        raise ValueError("series used for 0 <= w <= 1/4 only")
    s, d, p = arb(0), arb(0), arb(1)                       # p = w^k
    pm = arb(0)                                            # w^(k-1)
    for k in range(terms):
        s += p / (2 * k + 1)
        if k >= 1:
            d += k * pm / (2 * k + 1)
        pm, p = p, p * w
    s += arb(0).union(p / ((2 * terms + 1) * (1 - w)))
    d += arb(0).union(pm / (2 * (1 - w)))
    return s, d


def sp_atanh_ratio():
    """S(w) = sum w^k/(2k+1) for prover callables on 0 <= w <= 1/4; S and S' have positive coefficients, so both
    increase with w and are enclosed on a ball by their end values."""
    def ends(w):
        w = acb(w)
        lo, hi = arb(w.real.lower()), arb(w.real.upper())
        if lo < 0:
            lo = arb(0)                                    # w is a square; the ball may dip below 0 by rounding
        return lo, hi

    def f(w):
        lo, hi = ends(w)
        return acb(sp_atanh_ratio_point(lo)[0].union(sp_atanh_ratio_point(hi)[0]))

    def df(w):
        lo, hi = ends(w)
        return acb(sp_atanh_ratio_point(lo)[1].union(sp_atanh_ratio_point(hi)[1]))
    return C.smooth(f, df)


def sp_log_over_one_minus_square(u):
    """ln(u)/(1 - u^2) for u > 0, regular at u = 1 (value -1/2). Away from u = 1 as written. For 0.6 <= u <= 1.7
    by the identity ln u = 2 atanh(t), t = (u-1)/(u+1), 1 - u^2 = -(u-1)(u+1):
        ln(u)/(1 - u^2) = -2 [atanh(t)/t]/(u+1)^2 = -2 S(t^2)/(u+1)^2,   t^2 <= 0.0676 there."""
    ub = sp_ball(u).real
    if ub > arb("0.6") and ub < arb("1.7"):
        t = (u - 1) / (u + 1)
        return -2 * sp_atanh_ratio()(t * t) / (u + 1) ** 2
    return u.log() / (1 - u * u)


SP_NILSSON = ("0.24", "1.08")


def sp_nilsson(coefs=SP_NILSSON):
    """Nilsson (1973), as printed in arXiv:2606.20349 eq. (14) (there multiplied by kT):
        eta ~ ln(u)/(1 - u^2) + nu/(1 + (0.24 + 1.08 nu)^-2),   nu = (3 sqrt(pi) u/4)^(2/3),   u = F_1/2(eta).
    A function of env['x'] = eta; the value is the eta the formula gives back."""
    F = sp_fd(1)
    c0, c1 = sp_n(coefs[0]), sp_n(coefs[1])

    def f(env):
        u = F(env["x"])
        nu = (3 * acb(arb.pi().sqrt()) * u / 4) ** sp_q(2, 3)
        return sp_log_over_one_minus_square(u) + nu / (1 + 1 / (c0 + c1 * nu) ** 2)
    return f


# ============================================================================ 2. inverse Langevin function

def sp_langevin_point(x) -> acb:
    """L(x) = coth x - 1/x at a narrow ball x > 0."""
    x = acb(x)
    v = x.coth() - 1 / x
    if not v.is_finite():
        raise ValueError("L not enclosed")
    return acb(v.real)


def sp_langevin_d_point(x) -> acb:
    """L'(x) = 1/x^2 - 1/sinh^2 x at a narrow ball x > 0."""
    x = acb(x)
    v = 1 / (x * x) - 1 / x.sinh() ** 2
    if not v.is_finite():
        raise ValueError("L' not enclosed")
    return acb(v.real)


def sp_langevin_check(x) -> acb:
    x = acb(x)
    if not (x.imag.is_zero() and x.real > 0):
        raise ValueError("L here needs a real ball right of 0")
    return x


def sp_langevin_ball(x) -> acb:
    """L on a real ball right of 0. L'(x) = 1/x^2 - 1/sinh^2 x > 0 (sinh x > x), so L increases and its two end
    values enclose it."""
    return C._mono(sp_langevin_point, sp_langevin_check(x))


def sp_langevin_d_ball(x) -> acb:
    """L' on a real ball right of 0. L''(x) = -2/x^3 + 2 cosh x/sinh^3 x < 0 for x > 0, because
    (sinh x/x)^3 > cosh x (Lazarevic's inequality; Mitrinovic, Analytic Inequalities, 1970, 3.6.9). So L'
    decreases and its two end values enclose it."""
    return C._mono(sp_langevin_d_point, sp_langevin_check(x))


sp_langevin = C.smooth(sp_langevin_ball, sp_langevin_d_ball)


def sp_ypow(y, p: str):
    """y^p for a decimal exponent p > 0 and y >= 0. On a jet or a ball right of 0: as written. On a ball that
    reaches 0 (only the small-x lemma evaluates there, with y in [0, y_max]): t -> t^p increases, so the value
    lies in [0, y_max^p]."""
    e = sp_n(p)
    if isinstance(y, C.D1):
        return y ** e
    y = acb(y)
    if y.real > 0:
        return y ** e
    hi = arb(y.real.upper())
    return acb(arb(0).union(hi ** e.real))


def sp_il_parts(P, Q=None, E=None) -> dict:
    """An approximant of the inverse Langevin function written as
        A(y) = y P(y)/((1 - y) Q(y)) + y E(y),
    with P, Q, E regular on [0, 1] and Q > 0 there (Q = 1 and E = 0 when omitted)."""
    return {"P": P, "Q": Q or (lambda y: 1), "E": E}


def sp_il_approx(parts):
    """A(y) itself (for 0 < y < 1)."""
    def f(y):
        v = y * parts["P"](y) / ((1 - y) * parts["Q"](y))
        if parts["E"] is not None:
            v = v + y * parts["E"](y)
        return v
    return f


def sp_il_over_y(parts):
    """A(y)/y = P/((1-y) Q) + E: regular at y = 0."""
    def f(y):
        v = parts["P"](y) / ((1 - y) * parts["Q"](y))
        if parts["E"] is not None:
            v = v + parts["E"](y)
        return v
    return f


def sp_il_num(parts):
    """(1 - y) A(y) = y P/Q + (1 - y) y E: regular at y = 1."""
    def f(y):
        v = y * parts["P"](y) / parts["Q"](y)
        if parts["E"] is not None:
            v = v + (1 - y) * y * parts["E"](y)
        return v
    return f


def sp_il_exact(env):
    """The exact inverse Langevin function at y = L(x) is x itself."""
    return env["x"]


def sp_il_of_x(parts):
    """x -> A(L(x)): the approximant evaluated at y = L(x); its relative error at that y is A(L(x))/x - 1."""
    a = sp_il_approx(parts)
    return lambda env: a(sp_langevin(env["x"]))


def sp_il_small_lemma(parts, x0: float) -> dict:
    """A proven bound of |A(L(x))/x - 1| for 0 < x <= x0.
    Lemma: coth x - 1/x = sum_(k>=1) 2x/(x^2 + k^2 pi^2) (partial fractions of coth), and
    2/(k^2 pi^2) (1 - x^2/(k^2 pi^2)) <= 2/(x^2 + k^2 pi^2) <= 2/(k^2 pi^2); with sum 2/(k^2 pi^2) = 1/3 and
    sum 2/(k^4 pi^4) = 1/45:   1/3 - x^2/45 <= L(x)/x <= 1/3   for all x > 0.
    So for 0 < x <= x0: 3y/x lies in [1 - x0^2/15, 1] and y = L(x) in (0, x0/3]; A(y)/x = (3y/x) (A(y)/y)/3, and
    A(y)/y is enclosed on the ball [0, x0/3] by interval arithmetic (sp_il_over_y)."""
    X0 = arb(repr(x0))
    y = acb(arb(0).union(X0 / 3))
    ratio = (1 - X0 * X0 / 15).union(arb(1))
    e = ratio * acb(sp_il_over_y(parts)(y)).real / 3 - 1
    return {"range": f"0 < x <= {x0:g} (0 < y <= {x0 / 3:.3g})", "bound": sp_absup(e)}


def sp_il_large_lemma(parts, X: float) -> dict:
    """A proven bound of |A(L(x))/x - 1| for x >= X (X >= 1).
    Lemma: for x >= X, coth x > 1 gives 1 - 1/X <= 1 - 1/x < y = L(x) < 1, and
    x (1 - y) = 1 - x (coth x - 1) = 1 - 2x/(e^(2x) - 1), where t/(e^t - 1) decreases, so x (1 - y) lies in
    [1 - tau, 1), tau = 2X/(e^(2X) - 1). Then A(y)/x = [(1 - y) A(y)]/[x (1 - y)], with (1 - y) A(y) enclosed on
    the ball [1 - 1/X, 1] by interval arithmetic (sp_il_num)."""
    Xb = arb(repr(X))
    if not Xb >= 1:
        raise ValueError("X >= 1 needed")
    y = acb((1 - 1 / Xb).union(arb(1)))
    tau = 2 * Xb / ((2 * Xb).exp() - 1)
    den = (1 - tau).union(arb(1))
    e = acb(sp_il_num(parts)(y)).real / den - 1
    return {"range": f"x >= {X:g} (y >= {1 - 1 / X:.9g})", "bound": sp_absup(e)}


SP_IL_COHEN = ("3", "0", "-1")                              # P = 3 - y^2,   Q = 1 + y
SP_IL_PUSO = ("1", "1", "1")                                # Q = 1 + y + y^2,   P = 3
SP_IL_JEDYNAK15 = (("3.0", "-2.6", "0.7"), ("1", "0.1"))
SP_IL_KROGER = ("3", "0", "-1.2", "0", "-0.2", "0", "0.4")  # 3 - (6 y^2 + y^4 - 2 y^6)/5
SP_IL_PETROSYAN = ("3", "0.2", "3.5")                       # 3y + (y^2/5) sin(7y/2) + y^3/(1 - y)
SP_IL_NGUESSONG = ("0.488", "3.243", "3.311", "4.789", "0.76")
SP_IL_JEDYNAK17 = (("3", "0", "-1.00651", "0", "-0.962251", "0", "1.47353", "0", "-0.48953"), ("1", "1.01524"))
SP_IL_MARCHI = (("3", "-0.631531", "-0.578498"), ("1", "0.789957"),
                ("0.44692", "4.294733", "11.08867", "11.60749", "1.004823", "1.022831"))
SP_IL_R21 = (("3", "-2"), ("1",))
SP_IL_R31 = (("3", "-2.88", "0.88"), ("1",))
SP_IL_R32 = (("3", "-3.3533", "1.1571"), ("1", "-0.1962"))
SP_IL_R51 = (("3", "-2.9463", "1.5733", "-1.383", "0.756"), ("1",))
SP_IL_R34 = (("3", "-4.22785", "2.14234"), ("1", "-0.39165", "-0.41103", "0.71716"))


def sp_il_rational(coefs) -> dict:
    """A(y) = y P(y)/((1 - y) Q(y)) from (P coefficients, Q coefficients), lowest power first."""
    return sp_il_parts(sp_poly(coefs[0]), sp_poly(coefs[1]))


def sp_il_cohen(coefs=SP_IL_COHEN) -> dict:
    """Cohen (1991): A(y) = y (3 - y^2)/(1 - y^2) = y P/((1 - y)(1 + y))."""
    return sp_il_parts(sp_poly(coefs), sp_poly(("1", "1")))


def sp_il_puso(coefs=SP_IL_PUSO) -> dict:
    """Puso (2003): A(y) = 3y/(1 - y^3) = 3y/((1 - y)(1 + y + y^2))."""
    return sp_il_parts(sp_poly(("3",)), sp_poly(coefs))


def sp_il_kroger(coefs=SP_IL_KROGER) -> dict:
    """Kroger (2015): A(y) = [3y - y (6 y^2 + y^4 - 2 y^6)/5]/(1 - y^2)."""
    return sp_il_parts(sp_poly(coefs), sp_poly(("1", "1")))


def sp_il_petrosyan(coefs=SP_IL_PETROSYAN) -> dict:
    """Petrosyan (2017): A(y) = 3y + (y^2/5) sin(7y/2) + y^3/(1 - y); here P = y^2, Q = 1,
    E = 3 + (y/5) sin(7y/2)."""
    a, b, k = (sp_n(c) for c in coefs)
    return sp_il_parts(lambda y: y * y, None, lambda y: a + b * y * (k * y).sin())


def sp_il_nguessong(coefs=SP_IL_NGUESSONG) -> dict:
    """Nguessong, Beda and Peyraut (2014), as printed in the reference code of Benitez and Montans (2018):
    A(y) = y (3 - y^2)/(1 - y^2) - 0.488 y^3.243 + 3.311 y^4.789 (y - 0.76)(y - 1); here
    E = -0.488 y^2.243 + 3.311 y^3.789 (y - 0.76)(y - 1)."""
    a, p, b, q, r = coefs
    pm1, qm1 = sp_il_dec_minus_one(p), sp_il_dec_minus_one(q)        # exponents less one (exact decimals)
    E = lambda y: -sp_n(a) * sp_ypow(y, pm1) + sp_n(b) * sp_ypow(y, qm1) * (y - sp_n(r)) * (y - 1)
    return sp_il_parts(sp_poly(SP_IL_COHEN), sp_poly(("1", "1")), E)


def sp_il_dec_minus_one(p: str) -> str:
    """The decimal string of p - 1, exactly (p a decimal string with a fractional part, p > 1)."""
    whole, frac = p.split(".")
    return f"{int(whole) - 1}.{frac}"


def sp_il_marchi(coefs=SP_IL_MARCHI) -> dict:
    """Marchi and Arruda (2015), as printed in the reference code of Benitez and Montans (2018):
    A(y) = y (3 - 0.631531 y - 0.578498 y^2)/((1 - y)(1 + 0.789957 y)) - 0.44692 y^4.294733
           - 11.08867 y^11.60749 (y - 1.004823)(y - 1.022831)."""
    a, p, b, q, r1, r2 = coefs[2]
    pm1, qm1 = sp_il_dec_minus_one(p), sp_il_dec_minus_one(q)
    E = lambda y: (-sp_n(a) * sp_ypow(y, pm1)
                   - sp_n(b) * sp_ypow(y, qm1) * (y - sp_n(r1)) * (y - sp_n(r2)))
    return sp_il_parts(sp_poly(coefs[0]), sp_poly(coefs[1]), E)


# ============================================================================ 3. Debye heat-capacity function

def sp_debye_tail(x: arb) -> arb:
    """T(x) = integral_x^oo t^3/(e^t - 1) dt = sum_(k>=1) e^(-kx) (x^3/k + 3x^2/k^2 + 6x/k^3 + 6/k^4)
            = -x^3 ln(1 - e^-x) + 3 x^2 Li_2(e^-x) + 6 x Li_3(e^-x) + 6 Li_4(e^-x)      (x > 0),
    term by term from 1/(e^t - 1) = sum e^(-kt) and integral_x^oo t^3 e^(-kt) dt."""
    z = acb((-x).exp())
    v = -x ** 3 * (1 - z).log() + 3 * x * x * z.polylog(2) + 6 * x * z.polylog(3) + 6 * z.polylog(4)
    if not v.is_finite():
        raise ValueError("Debye tail not enclosed")
    return v.real


def sp_debye_point(x) -> acb:
    """f_D(x) = 3 x^-3 integral_0^x t^4 e^t/(e^t - 1)^2 dt = 4 D_3(x) - 3x/(e^x - 1) (integration by parts),
    D_3(x) = (3/x^3)(pi^4/15 - T(x)), at a narrow ball x > 0. C_V = 3 N k f_D(Theta/T)."""
    x = acb(x).real
    d3 = 3 * (arb.pi() ** 4 / 15 - sp_debye_tail(x)) / x ** 3
    v = 4 * d3 - 3 * x / (x.exp() - 1)
    if not v.is_finite():
        raise ValueError("Debye function not enclosed")
    return acb(v)


def sp_debye_ball(x) -> acb:
    """f_D on a real ball right of 0. f_D(x) = 3 integral_0^1 u^2 E(ux) du with the Einstein function
    E(z) = z^2 e^z/(e^z - 1)^2 = ((z/2)/sinh(z/2))^2, which decreases for z > 0 (sinh w/w increases); so f_D
    decreases and its two end values enclose it."""
    x = acb(x)
    if not (x.imag.is_zero() and x.real > 0):
        raise ValueError("f_D here needs a real ball right of 0")
    return C._mono(sp_debye_point, x)


def sp_debye_d_ball(x) -> acb:
    """f_D'(x) = -(3/x) f_D(x) + 3x e^x/(e^x - 1)^2 (differentiate 3 x^-3 integral_0^x g), by interval arithmetic
    with f_D enclosed on the ball."""
    x = acb(x)
    e = x.exp()
    return -3 * sp_debye_ball(x) / x + 3 * x * e / (e - 1) ** 2


sp_debye = C.smooth(sp_debye_ball, sp_debye_d_ball)


def sp_debye_cn_exact(env):
    """C_V/R per mole of atoms = 3 f_D(x), x = Theta_D/T (the 'normalised Debye function' of Goetsch et al.)."""
    return 3 * sp_debye(env["x"])


SP_GOETSCH_N = ("226.68446", "64.7520511", "17.2857105", "1.05224663", "-0.0358437761", "0.0279254827")
SP_GOETSCH_D = ("75.5614867", "21.5840170", "9.53997783", "1.4272431", "0.337538084", "0.0346090463",
                "0.00744002583", "-0.000210411972", "0.000119451046")


def sp_goetsch_pade(num=SP_GOETSCH_N, den=SP_GOETSCH_D):
    """Goetsch, Anand, Pandey and Johnston (2012), eq. (13) and Table II (arXiv:1112.1864):
    C_V/R ~ (N0 + N1/Tn + ... + N5/Tn^5)/(D0 + D1/Tn + ... + D8/Tn^8), Tn = T/Theta_D; with x = 1/Tn this is
    P5(x)/Q8(x)."""
    P, Qd = sp_poly(num), sp_poly(den)
    return lambda env: P(env["x"]) / Qd(env["x"])


def sp_goetsch_high_t_lemma(x0: float, num=SP_GOETSCH_N, den=SP_GOETSCH_D) -> dict:
    """Proven bounds of the Pade fit's absolute error (in units of R) and relative error for 0 < x <= x0
    (T >= Theta_D/x0).
    Lemma: E(z) = ((z/2)/sinh(z/2))^2 <= 1, and w/sinh w >= 1 - w^2/6 (because sinh w <= w/(1 - w^2/6) for
    w^2 < 6: compare the series, (2k+1)! >= 6^k), so E(z) >= (1 - z^2/24)^2 >= 1 - z^2/12. Hence
    1 - x^2/20 <= f_D(x) = 3 integral_0^1 u^2 E(ux) du <= 1, i.e. 3 f_D - 3 lies in [-3 x0^2/20, 0]. The fit minus
    3 is (P5 - 3 Q8)/Q8, a ratio of polynomials whose numerator has the small coefficients N_k - 3 D_k (formed
    exactly in ball arithmetic); it is enclosed on the ball [0, x0] by interval arithmetic."""
    X0 = arb(repr(x0))
    x = arb(0).union(X0)
    top = [arb(n) - 3 * arb(d) for n, d in zip(num, den)] + [-3 * arb(d) for d in den[len(num):]]
    s = arb(0)
    for c in reversed(top):
        s = s * x + c
    fit_minus_3 = s / acb(sp_poly(den)(acb(x))).real
    exact_minus_3 = (-3 * X0 * X0 / 20).union(arb(0))
    d = arb(sp_absup(fit_minus_3 - exact_minus_3))
    return {"range": f"0 < Theta/T <= {x0:g}", "bound_abs": sp_up(d),
            "bound_rel": sp_up(d / (3 * (1 - X0 * X0 / 20)))}


def sp_goetsch_low_t_lemma(X: float, num=SP_GOETSCH_N, den=SP_GOETSCH_D) -> dict:
    """Proven bounds of the Pade fit's absolute error (units of R) and relative error for x >= X (X >= 4;
    T <= Theta_D/X).
    Lemma: with K = 12 pi^4/5, 3 f_D(x) = (K/x^3)(1 - delta(x)),
    delta(x) = (15/pi^4) T(x) + (15/(4 pi^4)) x^4/(e^x - 1) > 0; T decreases (a tail integral) and x^4/(e^x - 1)
    decreases for x >= 4 (its derivative has the sign of 4 (1 - e^-x) - x), so 0 < delta(x) <= delta(X). The fit
    times x^3 is (N5 + N4 w + ... + N0 w^5)/(D8 + D7 w + ... + D0 w^8) with w = 1/x in (0, 1/X], enclosed on that
    ball by interval arithmetic. So fit/exact - 1 lies in [fit x^3/K] / [1 - delta(X), 1] - 1, and
    |fit - exact| <= (K/X^3) |fit x^3/K - (1 - delta)| (the factor K/x^3 decreases)."""
    Xb = arb(repr(X))
    if not Xb >= 4:
        raise ValueError("X >= 4 needed")
    K = 12 * arb.pi() ** 4 / 5
    delta = 15 * sp_debye_tail(Xb) / arb.pi() ** 4 + 15 * Xb ** 4 / (4 * arb.pi() ** 4 * (Xb.exp() - 1))
    w = acb(arb(0).union(1 / Xb))
    red = acb(sp_poly(tuple(reversed(num)))(w) / sp_poly(tuple(reversed(den)))(w)).real / K
    ex = (1 - delta).union(arb(1))
    return {"range": f"Theta/T >= {X:g}", "bound_rel": sp_absup(red / ex - 1),
            "bound_abs": sp_up(K / Xb ** 3 * arb(sp_absup(red - ex)))}


# ====================================================================================================================
# Section `friction`: Explicit approximations of the Colebrook pipe-friction equation
# ====================================================================================================================

"""Batch 4, area `friction`: explicit approximations of the Colebrook(-White) pipe friction factor.

Exact reference. The Colebrook equation for the Darcy friction factor f of turbulent pipe flow, with x = 1/sqrt(f),
Reynolds number Re and relative roughness r = eps/D:

    x = -2 log10( r/k + b x/Re ),            k = 3.7 and b = 2.51 as Colebrook printed them (1939).

It has the closed form x = -(2/ln 10) ln(c omega(a/c - ln c)), a = r/k, c = 2 b/(Re ln 10), omega the Wright omega
function (omega + ln omega = z): the same statement as nullius.published.colebrook_x, here with k and b as
parameters (Brkic and Praks state their Colebrook equation with k = 3.71), with the value enclosed on a box by its
corner values (x is monotone in Re and in r) and the derivatives in closed form (fr_colebrook_x). The tests check it
against nullius.published.colebrook_x and against an independent mpmath root. Nothing is fitted or sampled.

Inputs of every callable: env["Re"] or env["lRe"] = ln Re, and env["r"] (relative roughness), env["lr"] = ln r, or,
on the smooth-pipe strip that contains r = 0, env["u"] with r = u^2 (see fr_rpow: fractional powers of r are then
powers >= 1 of u, which have bounded derivatives at u = 0, so the box prover covers the closed box 0 <= u <= u0
with no limit argument). The boxes are swept in lRe and lr directly (not through the prover's log= option) so that
the exact reference can use d/d ln Re and d/d ln r in closed form.

Every approximation is a factory taking its printed coefficients as a tuple of decimal strings (so a test can spoil
one digit) and returning a callable env -> x = 1/sqrt(f) (names ending _x) or env -> f (names ending _f); fr_f and
fr_x convert between the two. Audited in batch 4: Moody, Jain, Chen, Round, Zigrang-Sylvester, Manadilli,
Romeo-Royo-Monzon, Fang, Brkic (two forms) and ten formulas of Praks and Brkic. For the Praks-Brkic family the
relative error is also available as one callable with Taylor-model derivative enclosures (fr_pb_err_f), which is
what makes errors near 1e-5 and below provable on the whole range. Coded and checked against plain floating point,
but not audited here (no checkable claim was found, or no whole-range proof was run): Eck, Churchill 1973,
Papaevangelou, Barr, Zigrang-Sylvester's shorter form, Serghides (both forms), Sonnad-Goudar,
Vatankhah-Kouchakzadeh, Buzzelli. All top-level names start with fr_ / FR_.
"""

def fr_n(s) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(str(s)))


def fr_ln10() -> arb:
    return arb(10).log()                                    # at the working precision of the call


def fr_log10(z):
    """log10 of a ball or jet."""
    return z.log() / fr_ln10()


def fr_ball(z) -> acb:
    return z.v if isinstance(z, D1) else z


# ----------------------------------------------------------------------------- powers on the strip r = u^2 >= 0

def fr_clip(z: acb) -> arb:
    """The real ball z intersected with [0, inf) (returned as lower and upper ends). The strip box has u >= 0; a
    ball that reaches below 0 only through outward rounding of the box's own corner is cut back to the box."""
    if not z.imag.is_zero():
        raise ValueError("a real ball is needed")
    lo, hi = arb(z.real.lower()), arb(z.real.upper())
    if hi < 0:
        raise ValueError("u is negative")
    if not lo > 0:
        lo = arb(0)
    return lo, hi


def fr_pow0(u, q):
    """u^q for u >= 0 and a real exponent q >= 1 (q a decimal string or number), on balls that may touch u = 0 and
    on jets. Theorem used: for q >= 1 both u -> u^q and its derivative u -> q u^(q-1) are continuous and
    non-decreasing on [0, inf), with value 0^q = 0 (and 0^(q-1) = 0 for q > 1, = 1 for q = 1); so each is enclosed
    on a ball by its values at the two ends."""
    qa = arb(str(q))
    if not qa >= 1:
        raise ValueError("fr_pow0 needs an exponent >= 1")

    def pw(x: arb, e: arb) -> arb:                              # x^e at one end, x >= 0, e >= 0
        if e.is_zero():
            return arb(1)
        if x.is_zero():
            return arb(0)
        return (e * x.log()).exp()

    def f(z: acb) -> acb:
        lo, hi = fr_clip(acb(z))
        return acb(pw(lo, qa).union(pw(hi, qa)))

    def df(z: acb) -> acb:
        lo, hi = fr_clip(acb(z))
        return acb(qa * pw(lo, qa - 1).union(pw(hi, qa - 1)))

    return C.smooth(f, df)(u)


def fr_r(env):
    """The relative roughness r: env['r'], or u^2 on the smooth-pipe strip."""
    if "lr" in env:
        return env["lr"].exp()
    if "u" in env:
        return env["u"] * env["u"]
    return env["r"]


def fr_rpow(env, p):
    """r^p for a decimal exponent p >= 1/2: env['r'] ** p, or u^(2p) on the strip (fr_pow0)."""
    if "lr" in env:
        return (env["lr"] * fr_n(p)).exp()
    if "u" in env:
        return fr_pow0(env["u"], arb(str(p)) * 2)
    return env["r"] ** fr_n(p)


# ----------------------------------------------------------------------------- exact: Colebrook

def fr_log_lo(x) -> float:
    """A float proven (in ball arithmetic) to be <= ln x: the lower end of a box in the coordinate ln x."""
    t = arb(str(x)).log()
    v = float(t.mid())
    while not arb(repr(v)) < t:
        v = math.nextafter(v, -math.inf)
    return v


def fr_log_hi(x) -> float:
    """A float proven to be >= ln x: the upper end of a box in the coordinate ln x."""
    t = arb(str(x)).log()
    v = float(t.mid())
    while not arb(repr(v)) > t:
        v = math.nextafter(v, math.inf)
    return v


def fr_re(env):
    """The Reynolds number: env['Re'], or exp(env['lRe']) when the box is swept in lRe = ln Re."""
    if "lRe" in env:
        return env["lRe"].exp()
    return env["Re"]


def fr_ends_of(z):
    """(lower end, upper end) of a real ball, as exact arbs."""
    z = fr_ball(z)
    if not z.imag.is_zero():
        raise ValueError("a real ball is needed")
    return arb(z.real.lower()), arb(z.real.upper())


def fr_colebrook_x(k="3.7", b="2.51"):
    """x = 1/sqrt(f) of the Colebrook equation x = -2 log10(r/k + b x/Re), exactly, with enclosures that stay tight
    on wide boxes. Inputs: env['Re'] or env['lRe'] = ln Re; env['r'], env['lr'] = ln r, or env['u'] with r = u^2.

    Closed form. With a = r/k, c = 2 b/(Re ln 10) and y = a + b x/Re the equation reads y = a - c ln y, i.e.
    y/c + ln(y/c) = a/c - ln c, so y = c omega(z), z = a/c - ln c = P + ln Re - ln(2b/ln 10), P = a/c =
    r Re ln 10/(2 b k), omega the Wright omega function (the unique real solution of omega + ln omega = z), and
    x = -(2/ln 10) ln y. Valid for every Re > 0 and r >= 0 (r = 0, the smooth pipe, included). No subtraction of
    nearly equal numbers.

    Derivatives (omega' = omega/(1 + omega), and a/c - omega = ln omega + ln c = ln y from the defining equation):
        d ln y/d ln Re = -1 + (a/c + 1)/(1 + omega) = ln y/(1 + omega),  so  dx/d ln Re = x/(1 + omega);
        d ln y/dr = 1/(k c (1 + omega)),                                 so  dx/dr = -Re/(b k (1 + omega)),
        and dx/d ln r = -(2/ln 10) P/(1 + omega).
    Monotonicity lemma. dx/dr < 0 always. dx/d ln Re has the sign of x, so if x > 0 at (Re_lo, r) it stays positive
    and increases for Re >= Re_lo. Hence on a box [Re_lo, Re_hi] x [r_lo, r_hi] with x(Re_lo, r_hi) > 0 (checked):
        x(Re_lo, r_hi) <= x <= x(Re_hi, r_lo),
    and omega(z) lies between its values at (Re_lo, r_lo) and (Re_hi, r_hi) (z increases with Re and with r; omega
    increases with z). The value is enclosed by those corners; the derivatives by the formulas above with x and
    omega so enclosed. For dx/d ln r the factor P/(1 + omega) is enclosed twice, as P/(1 + omega) and, with
    1 + omega = P + T, T = 1 + ln Re - ln(2b/ln 10) - ln omega, as 1 - T/(P + T) (tight where P is large), and the
    two enclosures are intersected."""
    kk, bb = arb(str(k)), arb(str(b))

    def g(env):
        ln10 = fr_ln10()
        kappa = ln10 / (2 * bb * kk)
        z0 = (2 * bb / ln10).log()
        # --- Reynolds number: ends of ln Re, and the factor of dx/d ln Re in the result's derivative
        if "lRe" in env:
            s = env["lRe"]
            slo, shi = fr_ends_of(s)
            seed_re = s.d if isinstance(s, D1) else None
        else:
            Re = env["Re"]
            lo, hi = fr_ends_of(Re)
            if not lo > 0:
                raise ValueError("Re must be positive")
            slo, shi = lo.log(), hi.log()
            seed_re = Re.d / fr_ball(Re) if isinstance(Re, D1) else None
        lnRe = slo.union(shi)
        Relo, Rehi = slo.exp(), shi.exp()
        ReB = Relo.union(Rehi)
        # --- roughness: ends of r, and how the derivative enters
        if "lr" in env:
            t = env["lr"]
            lo, hi = fr_ends_of(t)
            rlo, rhi = lo.exp(), hi.exp()
            seed_r, mode = (t.d if isinstance(t, D1) else None), "log"
        elif "u" in env:
            u = env["u"]
            lo, hi = fr_clip(fr_ball(u))
            rlo, rhi = lo * lo, hi * hi
            seed_r, mode = ((2 * fr_ball(u) * u.d) if isinstance(u, D1) else None), "lin"
        else:
            r = env["r"]
            rlo, rhi = fr_ends_of(r)
            if rlo < 0:
                raise ValueError("r must not be negative")
            seed_r, mode = (r.d if isinstance(r, D1) else None), "lin"
        rB = rlo.union(rhi)

        def om(slog, Rev, rv):                                  # omega(z) at one corner
            return C.wright_omega(acb(kappa * Rev * rv + slog - z0)).real

        def xv(slog, Rev, w):                                   # x = -(2/ln 10) ln(c omega) at one corner
            return -2 * (w.log() + z0 - slog) / ln10

        w_ll = om(slo, Relo, rlo)
        if slo.is_exact() and (slo - shi).is_zero() and (rlo - rhi).is_zero():
            w_hh = w_lh = w_hl = w_ll
        else:
            w_hh, w_lh, w_hl = om(shi, Rehi, rhi), om(slo, Relo, rhi), om(shi, Rehi, rlo)
        x_min, x_max = xv(slo, Relo, w_lh), xv(shi, Rehi, w_hl)
        if not x_min > 0:
            raise ValueError("x is not proven positive on this box")
        V = x_min.union(x_max)
        if seed_re is None and seed_r is None:
            return acb(V)
        Om = w_ll.union(w_hh)
        inv = 1 / (1 + Om)
        d = acb(0)
        if seed_re is not None:
            d = d + acb(V * inv) * seed_re
        if seed_r is not None:
            if mode == "log":
                P = kappa * ReB * rB
                pf = P * inv
                T = 1 + lnRe - z0 - Om.log()
                alt = 1 - T / (P + T)
                if alt.is_finite():
                    pf = pf.intersection(alt)
                d = d + acb(-2 * pf / ln10) * seed_r
            else:
                d = d + acb(-ReB * inv / (bb * kk)) * seed_r
        return D1(acb(V), d)
    return g


def fr_f(gx):
    """The Darcy friction factor f = 1/x^2 from a callable for x = 1/sqrt(f)."""
    return lambda env: 1 / gx(env) ** 2


def fr_x(gf):
    """x = 1/sqrt(f) from a callable for f."""
    return lambda env: 1 / gf(env).sqrt()


def fr_colebrook(k="3.7", b="2.51"):
    """The Darcy friction factor of the Colebrook equation, f = 1/x^2."""
    return fr_f(fr_colebrook_x(k, b))


# ----------------------------------------------------------------------------- one-logarithm formulas

FR_MOODY = ("0.0055", "20000", "1000000")


def fr_moody_f(coefs=FR_MOODY):
    """Moody 1947: f = 0.0055 [1 + (20000 r + 10^6/Re)^(1/3)]."""
    c0, c1, c2 = coefs

    def g(env):
        Re, r = fr_re(env), fr_r(env)
        return fr_n(c0) * (1 + (fr_n(c1) * r + fr_n(c2) / Re) ** acb(arb(1) / 3))
    return g


FR_ECK = ("3.715", "15")


def fr_eck_x(coefs=FR_ECK):
    """Eck 1973: x = -2 log10(r/3.715 + 15/Re)."""
    k, c = coefs
    return lambda env: -2 * fr_log10(fr_r(env) / fr_n(k) + fr_n(c) / fr_re(env))


FR_JAIN = ("1.14", "21.25", "0.9")


def fr_jain_x(coefs=FR_JAIN):
    """Jain 1976 as printed by Genic et al. 2011, eq. (8): x = 1.14 - 2 log10(r + 21.25/Re^0.9)."""
    c0, c1, p = coefs
    return lambda env: fr_n(c0) - 2 * fr_log10(fr_r(env) + fr_n(c1) / fr_re(env) ** fr_n(p))


FR_CHURCHILL73 = ("3.71", "7", "0.9")


def fr_churchill73_x(coefs=FR_CHURCHILL73):
    """Churchill 1973 as printed in the Wikipedia table: x = -2 log10(r/3.71 + (7/Re)^0.9)."""
    k, c, p = coefs
    return lambda env: -2 * fr_log10(fr_r(env) / fr_n(k) + (fr_n(c) / fr_re(env)) ** fr_n(p))


FR_ROUND = ("1.8", "0.135", "6.5")


def fr_round_x(coefs=FR_ROUND):
    """Round 1980: x = 1.8 log10[Re/(0.135 Re r + 6.5)] = -1.8 log10(0.135 r + 6.5/Re)."""
    c0, c1, c2 = coefs
    return lambda env: -fr_n(c0) * fr_log10(fr_n(c1) * fr_r(env) + fr_n(c2) / fr_re(env))


FR_MANADILLI = ("3.7", "95", "0.983", "96.82")


def fr_manadilli_x(coefs=FR_MANADILLI):
    """Manadilli 1997: x = -2 log10(r/3.7 + 95/Re^0.983 - 96.82/Re)."""
    k, c1, p, c2 = coefs

    def g(env):
        Re = fr_re(env)
        return -2 * fr_log10(fr_r(env) / fr_n(k) + fr_n(c1) / Re ** fr_n(p) - fr_n(c2) / Re)
    return g


FR_FANG = ("1.613", "0.234", "1.1007", "60.525", "1.1105", "56.291", "1.0712")


def fr_fang_f(coefs=FR_FANG):
    """Fang, Xu and Zhou 2011: f = 1.613 [ln(0.234 r^1.1007 - 60.525/Re^1.1105 + 56.291/Re^1.0712)]^-2."""
    c0, c1, p1, c2, p2, c3, p3 = coefs

    def g(env):
        Re = fr_re(env)
        z = fr_n(c1) * fr_rpow(env, p1) - fr_n(c2) / Re ** fr_n(p2) + fr_n(c3) / Re ** fr_n(p3)
        return fr_n(c0) / z.log() ** 2
    return g


FR_PAPAEVANGELOU = ("0.2479", "0.0000947", "7", "3.615", "7.366", "0.9142")


def fr_papaevangelou_f(coefs=FR_PAPAEVANGELOU):
    """Papaevangelou, Evangelides and Tzimopoulos 2010:
    f = [0.2479 - 0.0000947 (7 - log10 Re)^4] / [log10(r/3.615 + 7.366/Re^0.9142)]^2."""
    c0, c1, c2, k, c3, p = coefs

    def g(env):
        Re = fr_re(env)
        num = fr_n(c0) - fr_n(c1) * (fr_n(c2) - fr_log10(Re)) ** 4
        return num / fr_log10(fr_r(env) / fr_n(k) + fr_n(c3) / Re ** fr_n(p)) ** 2
    return g


# ----------------------------------------------------------------------------- nested-logarithm formulas

FR_CHEN = ("3.7065", "5.0452", "1.1098", "2.8257", "5.8506", "0.8981")


def fr_chen_x(coefs=FR_CHEN):
    """Chen 1979: x = -2 log10[ r/3.7065 - (5.0452/Re) log10( r^1.1098/2.8257 + 5.8506/Re^0.8981 ) ]."""
    k, c1, p1, c2, c3, p2 = coefs

    def g(env):
        Re, r = fr_re(env), fr_r(env)
        inner = fr_log10(fr_rpow(env, p1) / fr_n(c2) + fr_n(c3) / Re ** fr_n(p2))
        return -2 * fr_log10(r / fr_n(k) - fr_n(c1) / Re * inner)
    return g


FR_BARR = ("3.7", "4.518", "7", "0.52", "29", "0.7")


def fr_barr_x(coefs=FR_BARR):
    """Barr 1981: x = -2 log10{ r/3.7 + 4.518 log10(Re/7) / [Re (1 + Re^0.52 r^0.7/29)] }."""
    k, c1, c2, p1, c3, p2 = coefs

    def g(env):
        Re, r = fr_re(env), fr_r(env)
        den = Re * (1 + Re ** fr_n(p1) / fr_n(c3) * fr_rpow(env, p2))
        return -2 * fr_log10(r / fr_n(k) + fr_n(c1) * fr_log10(Re / fr_n(c2)) / den)
    return g


FR_ZIGRANG = ("3.7", "5.02", "13")


def fr_zigrang_x(coefs=FR_ZIGRANG, steps=2):
    """Zigrang and Sylvester 1982. steps = 2 (their more accurate form):
    x = -2 log10[ r/3.7 - (5.02/Re) log10( r/3.7 - (5.02/Re) log10( r/3.7 + 13/Re ) ) ];
    steps = 1 (the shorter form): x = -2 log10[ r/3.7 - (5.02/Re) log10( r/3.7 + 13/Re ) ]."""
    k, c1, c2 = coefs

    def g(env):
        Re, r = fr_re(env), fr_r(env)
        a = r / fr_n(k)
        t = fr_log10(a + fr_n(c2) / Re)
        for _ in range(steps):
            t = fr_log10(a - fr_n(c1) / Re * t)
        return -2 * t
    return g


FR_ROMEO = ("3.7065", "5.0272", "3.827", "4.567", "7.7918", "0.9924", "5.3326", "208.815", "0.9345")


def fr_romeo_x(coefs=FR_ROMEO):
    """Romeo, Royo and Monzon 2002:
    x = -2 log10{ r/3.7065 - (5.0272/Re) log10[ r/3.827 - (4.567/Re) log10( (r/7.7918)^0.9924
                                                                   + (5.3326/(208.815 + Re))^0.9345 ) ] }."""
    k1, c1, k2, c2, k3, p1, c3, c4, p2 = coefs

    def g(env):
        Re, r = fr_re(env), fr_r(env)
        rp = fr_rpow(env, p1) / fr_n(k3) ** fr_n(p1)
        t = fr_log10(rp + (fr_n(c3) / (fr_n(c4) + Re)) ** fr_n(p2))
        t = fr_log10(r / fr_n(k2) - fr_n(c2) / Re * t)
        return -2 * fr_log10(r / fr_n(k1) - fr_n(c1) / Re * t)
    return g


FR_BRKIC = ("1.816", "1.1", "2.18", "3.71")


def fr_brkic_beta(env, coefs=FR_BRKIC):
    """Brkic 2011: beta = ln{ Re / [1.816 ln(1.1 Re / ln(1 + 1.1 Re))] }."""
    c0, c1 = coefs[0], coefs[1]
    Re = fr_re(env)
    return (Re / (fr_n(c0) * (fr_n(c1) * Re / (1 + fr_n(c1) * Re).log()).log())).log()


def fr_brkic_a_x(coefs=FR_BRKIC):
    """Brkic 2011, the form with 2.18 beta/Re: x = -2 log10(2.18 beta/Re + r/3.71)."""
    return lambda env: -2 * fr_log10(fr_n(coefs[2]) * fr_brkic_beta(env, coefs) / fr_re(env)
                                     + fr_r(env) / fr_n(coefs[3]))


FR_BRKIC_B = ("1.816", "1.1", "0.4343", "3.71")


def fr_brkic_b_x(coefs=FR_BRKIC_B):
    """Brkic 2011, the form with 10^(-0.4343 beta): x = -2 log10(10^(-0.4343 beta) + r/3.71)."""
    def g(env):
        beta = fr_brkic_beta(env, coefs)
        return -2 * fr_log10((-fr_n(coefs[2]) * beta * fr_ln10()).exp() + fr_r(env) / fr_n(coefs[3]))
    return g


# ----------------------------------------------------------------------------- Serghides (Steffensen step)

def fr_phi_point(w: acb) -> acb:
    """phi(w) = ln(1 + w)/w at a real point (a narrow ball), w > -1. Away from 0 as written; for |w| <= 2^-20 by
    the series sum_{k=0..9} (-w)^k/(k + 1), whose remainder is at most |w|^10/(1 - |w|) < 2^-199."""
    if abs(w.real).lower() > arb(2) ** -20:
        return (1 + w).log() / w
    if not abs(w.real).upper() < arb(2) ** -10:
        raise ValueError("phi: a wide ball across 0")
    s = acb(0)
    for kk in range(9, -1, -1):
        s = s * (-w) + acb(arb(1) / (kk + 1))
    t = abs(w.real).upper()
    return s + acb(arb(0, 1) * arb(t) ** 10 / (1 - arb(t)))


def fr_dphi_point(w: acb) -> acb:
    """phi'(w) = [w/(1 + w) - ln(1 + w)]/w^2 at a real point. For |w| <= 2^-20 by the series
    sum_{k=1..9} (-1)^k k w^(k-1)/(k + 1), remainder at most |w|^9/(1 - |w|) < 2^-179."""
    if abs(w.real).lower() > arb(2) ** -20:
        return (w / (1 + w) - (1 + w).log()) / (w * w)
    if not abs(w.real).upper() < arb(2) ** -10:
        raise ValueError("phi': a wide ball across 0")
    s = acb(0)
    for kk in range(9, 0, -1):
        s = s * w + acb(arb((-1) ** kk * kk) / (kk + 1))
    t = abs(w.real).upper()
    return s + acb(arb(0, 1) * arb(t) ** 9 / (1 - arb(t)))


def fr_mono_ends(f, z: acb) -> acb:
    """A monotone real function on a real ball inside (-1, inf): enclosed by its two end values."""
    if not z.imag.is_zero() or not z.real > -1:
        raise ValueError("phi needs a real ball right of -1")
    lo, hi = f(acb(z.real.lower())), f(acb(z.real.upper()))
    if not (lo.is_finite() and hi.is_finite()):
        raise ValueError("phi not enclosed")
    return acb(lo.real.union(hi.real))


def fr_phi(w):
    """phi(w) = ln(1 + w)/w (phi(0) = 1), for balls and jets, w > -1.
    Lemma: phi(w) = integral_0^1 dt/(1 + w t), so phi is positive and decreasing on (-1, inf), and
    phi'(w) = -integral_0^1 t dt/(1 + w t)^2 is negative and increasing there. Hence phi and phi' are each enclosed
    on a ball by their two end values (and at w = 0 the value is the removable one, 1 and -1/2)."""
    return C.smooth(lambda z: fr_mono_ends(fr_phi_point, acb(z)), lambda z: fr_mono_ends(fr_dphi_point, acb(z)))(w)


FR_SERGHIDES = ("3.7", "12", "2.51")


def fr_serghides_x(coefs=FR_SERGHIDES):
    """Serghides 1984 (three logarithms): with g(t) = -2 log10(r/3.7 + 2.51 t/Re),
        A = -2 log10(r/3.7 + 12/Re),  B = g(A),  C = g(B),   x = A - (B - A)^2/(C - 2B + A)
    (one Steffensen step on the Colebrook iteration). The printed quotient is 0/0 on the curve 2.51 A = 12 inside the
    range (there B = A = C); it is evaluated here in the algebraically identical form
        x = A + d1/(1 - rho),   d1 = B - A = -(2/ln 10) ln(1 + (2.51 A - 12)/(Re a + 12)),   a = r/3.7,
        rho = (C - B)/(B - A) = -(2/ln 10) * 2.51/(Re a + 2.51 A) * phi(w),  w = 2.51 d1/(Re a + 2.51 A),
    phi(w) = ln(1 + w)/w (fr_phi). Proof of the identity: C - B = g(B) - g(A) = -(2/ln 10) ln[(Re a + 2.51 B)/
    (Re a + 2.51 A)] = -(2/ln 10) ln(1 + w), and (B - A)^2/(C - 2B + A) = d1^2/(d1 (rho - 1)) = -d1/(1 - rho) for
    d1 != 0. On the curve d1 = 0 the rewritten form gives x = A, the continuous extension of the printed formula."""
    k, c0, b = coefs

    def g(env):
        Re, r = fr_re(env), fr_r(env)
        ra = Re * r / fr_n(k)
        A = -2 * fr_log10(r / fr_n(k) + fr_n(c0) / Re)
        d1 = -2 * (1 + (fr_n(b) * A - fr_n(c0)) / (ra + fr_n(c0))).log() / fr_ln10()
        den = ra + fr_n(b) * A
        rho = -2 / fr_ln10() * fr_n(b) / den * fr_phi(fr_n(b) * d1 / den)
        return A + d1 / (1 - rho)
    return g


FR_SERGHIDES_SIMPLE = ("3.7", "12", "2.51", "4.781")


def fr_serghides_simple_x(coefs=FR_SERGHIDES_SIMPLE):
    """Serghides 1984, the two-logarithm form: A = -2 log10(r/3.7 + 12/Re), B = -2 log10(r/3.7 + 2.51 A/Re),
        x = 4.781 - (A - 4.781)^2/(B - 2A + 4.781).
    Coded as printed (not audited in batch 4; the quotient is nearly 0/0 on the curve A = 4.781)."""
    k, c0, b, c1 = coefs

    def g(env):
        Re, r = fr_re(env), fr_r(env)
        a = r / fr_n(k)
        A = -2 * fr_log10(a + fr_n(c0) / Re)
        B = -2 * fr_log10(a + fr_n(b) * A / Re)
        return fr_n(c1) - (A - fr_n(c1)) ** 2 / (B - 2 * A + fr_n(c1))
    return g


# ----------------------------------------------------------------------------- Lambert-W / Wright-omega based

FR_SONNAD_GOUDAR = ("0.8686", "0.4587", "0.124", "0.31", "1")


def fr_sonnad_goudar_x(coefs=FR_SONNAD_GOUDAR):
    """Sonnad and Goudar 2006: x = 0.8686 ln[ 0.4587 Re / (S - 0.31)^(S/(S + 1)) ],
    S = 0.124 Re r + ln(0.4587 Re). Vatankhah and Kouchakzadeh 2008: the same with S/(S + 0.9633)."""
    c0, c1, c2, c3, c4 = coefs

    def g(env):
        Re = fr_re(env)
        S = fr_n(c2) * Re * fr_r(env) + (fr_n(c1) * Re).log()
        return fr_n(c0) * ((fr_n(c1) * Re).log() - S / (S + fr_n(c4)) * (S - fr_n(c3)).log())
    return g


FR_VATANKHAH_K = ("0.8686", "0.4587", "0.124", "0.31", "0.9633")

FR_BUZZELLI = ("0.744", "1.41", "1.32", "3.7", "2.51", "2.18")


def fr_buzzelli_x(coefs=FR_BUZZELLI):
    """Buzzelli 2008: x = alpha - [alpha + 2 log10(beta/Re)]/(1 + 2.18/beta),
    alpha = (0.744 ln Re - 1.41)/(1 + 1.32 sqrt(r)), beta = (r/3.7) Re + 2.51 alpha."""
    c0, c1, c2, k, b, c3 = coefs

    def g(env):
        Re = fr_re(env)
        al = (fr_n(c0) * Re.log() - fr_n(c1)) / (1 + fr_n(c2) * fr_rpow(env, "0.5"))
        be = fr_r(env) / fr_n(k) * Re + fr_n(b) * al
        return al - (al + 2 * fr_log10(be / Re)) / (1 + fr_n(c3) / be)
    return g


# Praks and Brkic write the Colebrook equation (with eps/3.71) as 1/sqrt(f) = (2/ln 10) [B + y(x)], B = ln Re - ln z,
# z = 2 (2.51)/ln 10, x = A + B, A = Re r/(3.71 z), y(x) = omega(x) - x, and replace y by an explicit Y(x) with the
# rounded constants 0.8686 (2/ln 10), 0.7794 (ln z) and 8.0884 (3.71 z). Each Y below is written with +, -, *, / and
# log only, so the same code runs on balls, on jets (D1) and on Arb power series (arb_series).

def fr_const(x, s):
    """The decimal constant s in the number type that matches x (an arb for a power series, else an acb)."""
    return arb(str(s)) if isinstance(x, arb_series) else fr_n(s)


def fr_pb_y26(coefs=("1.038", "0.332")):
    """Y(x) = -ln x + 1.038 ln x/(0.332 + x)  (Praks and Brkic 2020 eq. (17))."""
    c1, c2 = coefs

    def Y(x):
        Cc = x.log()
        return -Cc + fr_const(x, c1) * Cc / (x + fr_const(x, c2))
    return Y


def fr_pb_y27(coefs=("1.0119", "2.3849")):
    """Y(x) = -ln x + 1.0119 ln x/x + (ln x - 2.3849)/x^2  (eq. (18))."""
    c1, c2 = coefs

    def Y(x):
        Cc = x.log()
        return -Cc + fr_const(x, c1) * Cc / x + (Cc - fr_const(x, c2)) / (x * x)
    return Y


def fr_pb_y28(coefs=("0.5564", "1.207")):
    """Y(x) = -ln x + ln x/(x - 0.5564 ln x + 1.207)  (eq. (19); eq. (29) uses 0.5588 and 1.2079)."""
    c1, c2 = coefs

    def Y(x):
        Cc = x.log()
        return -Cc + Cc / (x - fr_const(x, c1) * Cc + fr_const(x, c2))
    return Y


def fr_pb_y22(coefs=("0.00056",)):
    """Y(x) = -ln x + ln x/x + 0.00056  (eq. (13): the first term of the expansion of omega(x) - x plus a constant)."""
    (c1,) = coefs

    def Y(x):
        Cc = x.log()
        return -Cc + Cc / x + fr_const(x, c1)
    return Y


def fr_pb_y23(coefs=("-0.0014",)):
    """Y(x) = -ln x + ln x/x + ln x (ln x - 2)/(2 x^2) - 0.0014  (eq. (14): two terms of the expansion plus a
    constant)."""
    (c1,) = coefs

    def Y(x):
        Cc = x.log()
        return -Cc + Cc / x + Cc * (Cc - 2) / (2 * x * x) + fr_const(x, c1)
    return Y


def fr_pb_y24(coefs=("-0.000093",)):
    """Y(x) = -ln x + ln x/x + ln x (ln x - 2)/(2 x^2) + ln x (2 ln^2 x - 9 ln x + 6)/(6 x^3) - 0.000093  (eq. (15))."""
    (c1,) = coefs

    def Y(x):
        Cc = x.log()
        return (-Cc + Cc / x + Cc * (Cc - 2) / (2 * x * x) + Cc * (2 * Cc * Cc - 9 * Cc + 6) / (6 * x * x * x)
                + fr_const(x, c1))
    return Y


def fr_pb_y25(coefs=("0.3896", "0.9873", "0.8421", "0.01274", "5.882")):
    """Y(x) = -ln x + ln x/x + xi, xi = [0.3896 C (C - 1) - 0.9873]/[0.8421 x^2 + 0.01274 x C^4 + x + 5.882],
    C = ln x  (eq. (16))."""
    a1, a2, a3, a4, a5 = coefs

    def Y(x):
        Cc = x.log()
        xi = (fr_const(x, a1) * Cc * (Cc - 1) - fr_const(x, a2)) / (
            fr_const(x, a3) * x * x + fr_const(x, a4) * x * Cc * Cc * Cc * Cc + x + fr_const(x, a5))
        return -Cc + Cc / x + xi
    return Y


def fr_pb_y30(coefs=("0.5564", "1.207", "3.0636", "18.58", "19.5", "169.9", "1260", "18178"), square_of="Y"):
    """Y(x) = Yb - xi1, Yb = -ln x + ln x/(x - 0.5564 ln x + 1.207),
    xi1 = [x Yb^2 + 3.0636 x Yb + 18.58]/[19.5 (Yb^2 x^2 + x^3) + 169.9 Yb^2 + 1260 x + 18178]  (eq. (20)).
    square_of = "x": the same with 169.9 x^2 in place of the printed 169.9 Yb^2 (a variant tested because it
    reproduces the accuracy the paper quotes; an inference from the numbers, not the authors' statement)."""
    b1, b2, d1, d2, d3, d4, d5, d6 = coefs

    def Y(x):
        Cc = x.log()
        Yb = -Cc + Cc / (x - fr_const(x, b1) * Cc + fr_const(x, b2))
        xi1 = (x * Yb * Yb + fr_const(x, d1) * x * Yb + fr_const(x, d2)) / (
            fr_const(x, d3) * (Yb * Yb * x * x + x * x * x) + fr_const(x, d4) * (x * x if square_of == "x" else Yb * Yb)
            + fr_const(x, d5) * x + fr_const(x, d6))
        return Yb - xi1
    return Y


FR_PB21 = ("0.8686", "0.7794", "8.0878", "0")
FR_PB22 = ("0.8686", "0.7794", "8.0878", "0.00056")
FR_PB23 = ("0.8686", "0.7794", "8.0878", "-0.0014")
FR_PB24 = ("0.8686", "0.7794", "8.0878", "-0.000093")
FR_PB25 = ("0.86858896", "0.779397", "8.0884", "0.3896", "0.9873", "0.8421", "0.01274", "5.882")
FR_PB26 = ("0.8686", "0.7794", "8.0884", "1.038", "0.332")
FR_PB27 = ("0.8686", "0.7794", "8.0884", "1.0119", "2.3849")
FR_PB28 = ("0.8686", "0.7794", "8.0884", "0.5564", "1.207")
FR_PB29 = ("0.8685972", "0.779626", "8.0897", "0.5588", "1.2079")
FR_PB30 = ("0.868589", "0.7793975", "8.088387", "0.5564", "1.207", "3.0636", "18.58", "19.5", "169.9", "1260",
           "18178")
FR_PB_Y = {"22": fr_pb_y22, "23": fr_pb_y23, "24": fr_pb_y24, "25": fr_pb_y25, "26": fr_pb_y26, "27": fr_pb_y27,
           "28": fr_pb_y28, "30": fr_pb_y30, "30x": lambda coefs: fr_pb_y30(coefs, square_of="x")}


def fr_pb_x(kind, coefs):
    """Praks and Brkic, the printed formula: 1/sqrt(f) = c0 [B + Y(x)], A = Re r/ca, B = ln Re - cb, x = A + B,
    coefs = (c0, cb, ca, constants of Y); kind names Y: '22' (eqs. (21), (22)), '23', '24', '25', '26', '27',
    '28' (eqs. (28), (29)) or '30'. The printed constants: FR_PB21 ... FR_PB30."""
    c0, cb, ca = coefs[:3]
    Y = FR_PB_Y[kind](coefs[3:])

    def g(env):
        Re = fr_re(env)
        B = Re.log() - fr_n(cb)
        return fr_n(c0) * (B + Y(Re * fr_r(env) / fr_n(ca) + B))
    return g


def fr_pb26_x(coefs=FR_PB26):
    """Brkic and Praks 2019 eq. (5) = Praks and Brkic 2020 eq. (26):
    1/sqrt(f) = 0.8686 [B - C + 1.038 C/(0.332 + x)], A = Re r/8.0884, B = ln Re - 0.7794, x = A + B, C = ln x."""
    return fr_pb_x("26", coefs)


def fr_pb27_x(coefs=FR_PB27):
    """Praks and Brkic 2020 eq. (27): 1/sqrt(f) = 0.8686 [B - C + 1.0119 C/x + (C - 2.3849)/x^2]."""
    return fr_pb_x("27", coefs)


def fr_pb28_x(coefs=FR_PB28):
    """Praks and Brkic 2020 eq. (28): 1/sqrt(f) = 0.8686 [B - C + C/(x - 0.5564 C + 1.207)];
    eq. (29) is the same form with the constants (0.8685972, 0.779626, 8.0897, 0.5588, 1.2079) (FR_PB29)."""
    return fr_pb_x("28", coefs)


def fr_pb22_x(coefs=FR_PB22):
    """Praks and Brkic 2020 eq. (22): 1/sqrt(f) = 0.8686 [B - C + C/x + 0.00056], A = Re r/8.0878
    (eq. (21), which is Brkic and Praks 2019 eq. (3), is the same without the 0.00056: FR_PB21)."""
    return fr_pb_x("22", coefs)


def fr_omega_taylor(w0: arb, n: int) -> list:
    """Taylor coefficients s_0, ..., s_n of t -> omega(X + t), from s_0 = omega(X) (a ball; a wide ball gives
    enclosures of the coefficients at every point it covers). omega' (1 + omega) = omega; comparing the
    coefficients of t^k: (k + 1) s_{k+1} (1 + s_0) = s_k - sum_{j=0}^{k-1} (j + 1) s_{j+1} s_{k-j}."""
    sr = [arb(w0)]
    for kk in range(n):
        acc = sr[kk]
        for j in range(kk):
            acc = acc - (j + 1) * sr[j + 1] * sr[kk - j]
        sr.append(acc / ((kk + 1) * (1 + sr[0])))
    return sr


def fr_omega_q(n: int) -> list:
    """The integer polynomial q_n with omega^(n)(X) = omega q_n(omega)/(1 + omega)^(2n - 1), n >= 1 (coefficients,
    lowest power first). q_1 = 1, and differentiating with omega' = omega/(1 + omega):
    q_{n+1}(w) = (q_n(w) + w q_n'(w)) (1 + w) - (2n - 1) w q_n(w)."""
    q = [1]
    for m in range(1, n):
        a = [q[j] * (j + 1) for j in range(len(q))]                  # q + w q'
        nxt = [0] * (len(q) + 1)
        for j, c in enumerate(a):                                   # times (1 + w)
            nxt[j] += c
            nxt[j + 1] += c
        for j, c in enumerate(q):                                   # minus (2m - 1) w q
            nxt[j + 1] -= (2 * m - 1) * c
        while len(nxt) > 1 and nxt[-1] == 0:
            nxt.pop()
        q = nxt
    return q


def fr_omega_coeff(w: arb, n: int) -> arb:
    """An enclosure of omega^(n)(X)/n! for every X with omega(X) in the ball w (w > 0): the formula of fr_omega_q
    evaluated in ball arithmetic (Horner)."""
    acc = arb(0)
    for c in reversed(fr_omega_q(n)):
        acc = acc * w + c
    return w * acc / ((1 + w) ** (2 * n - 1) * arb(math.factorial(n)))


def fr_omega_coeff_bound(wlo: arb, whi: arb, n: int) -> arb:
    """A symmetric ball that contains omega^(n)(X)/n! whenever 0 < wlo <= omega(X) <= whi: from fr_omega_q,
    |omega q_n(omega)| <= whi sum_j |c_j| whi^j and (1 + omega)^(2n - 1) >= (1 + wlo)^(2n - 1)."""
    if not wlo > 0:
        raise ValueError("omega must be positive")
    top = arb(0)
    for c in reversed(fr_omega_q(n)):
        top = top * whi + abs(c)
    den = arb(1)
    for _ in range(2 * n - 1):
        den = den * (1 + wlo)
    return arb(0, 1) * arb((whi * top / (den * arb(math.factorial(n)))).upper())


def fr_omega(x: arb) -> arb:
    """omega at a real ball, by its two end values (omega is increasing)."""
    return C.wright_omega(acb(x)).real


def fr_d0_model(Y, lo: arb, hi: arb, order: int):
    """Enclosures over [lo, hi] of D0(X) = Y(X) - y(X), y(X) = omega(X) - X, and of D0'(X): a Taylor model about
    the midpoint m. By Taylor's theorem with the Lagrange remainder, for X = m + t in [lo, hi],
        D0(X) = sum_{k<n} d_k t^k + D0^(n)(xi)/n! t^n,
    d_k the Taylor coefficients at m (computed at the point m, where the subtraction Y - y loses nothing that
    128 bits cannot spare) and D0^(n)(xi)/n! inside the n-th coefficient enclosed over the whole interval (Arb power
    series of Y on the interval ball; fr_omega_coeff_bound for omega). The same for D0' with the differentiated series
    (remainder n D0^(n)(xi)/n! t^(n-1), from Taylor's theorem applied to D0')."""
    n = order
    m = arb(((lo + hi) / 2).mid())
    rad = (hi - m).union(m - lo)
    rad = arb((abs(rad) * (1 + arb(2) ** -40)).upper())
    tt = arb(0, 1) * rad
    cap = ctx.cap                                               # Arb power series are cut at ctx.cap terms
    ctx.cap = n + 2
    try:
        ym = Y(arb_series([m, 1], prec=n))
        whole = lo.union(hi)
        yb = Y(arb_series([whole, 1], prec=n + 1))
        if ym.prec < n or yb.prec < n + 1:
            raise ValueError("the power series was cut short")
        ymc, ybn = [ym[kk] for kk in range(n)], yb[n]
    finally:
        ctx.cap = cap
    sm = fr_omega_taylor(fr_omega(m), n - 1)
    d = []
    for kk in range(n):
        yk = sm[kk] - (m if kk == 0 else 1 if kk == 1 else 0)
        d.append(ymc[kk] - yk)
    dn = ybn - fr_omega_coeff_bound(fr_omega(lo), fr_omega(hi), n)   # n >= 2: no -X term in this coefficient
    pw = [arb(1)]                                               # tt^k by repeated multiplication (tt contains 0)
    for kk in range(n):
        pw.append(pw[-1] * tt)
    val, der = arb(0), arb(0)
    for kk in range(n):
        val = val + d[kk] * pw[kk]
        if kk:
            der = der + kk * d[kk] * pw[kk - 1]
    val = val + dn * pw[n]
    der = der + n * dn * pw[n - 1]
    if not (val.is_finite() and der.is_finite()):
        raise ValueError("the Taylor model of Y - y is not enclosed on this interval")
    return val, der


def fr_pb_err_f(kind, coefs, k="3.71", b="2.51", order=10):
    """h = f_approx/f_exact - 1 for a Praks-Brkic formula fr_pb_x(kind, coefs) against the Colebrook equation
    x = -2 log10(r/k + b x/Re), as ONE callable with derivative enclosures that stay tight on wide boxes (to pass
    as error= to the prover). Inputs: env['lRe'] = ln Re and env['lr'] = ln r or env['u'] = sqrt(r).

    Notation: z = 2b/ln 10, B = ln Re - ln z, P = Re r/(k z) >= 0, X = B + P, omega = omega(X), y(X) = omega - X.
    Exact (fr_colebrook_x): x_e = (2/ln 10) G with G = omega(X) - P = B + y(X).
    Formula: x_a = c0 [B + db + Y(X')], db = ln z - cb, X' = B + db + rho P = X + e, rho = k z/ca,
    e = db + (rho - 1) P. Hence, with al = c0 ln 10/2 - 1,
        E := x_a/x_e - 1 = al + (1 + al) N/G,     N = db + Y(X') - y(X),     h = (1 + E)^-2 - 1.
    Enclosures on a box (all identities exact; mean-value theorem for the two difference terms):
        N   = db + D0(X') - e/(1 + omega(xi)),                 D0 = Y - y, xi between X and X' (y' = -1/(1 + omega));
        N_X = D0'(X') + e y''(xi'),  y'' = omega/(1 + omega)^3;     N_P = (rho - 1) [D0'(X') - 1/(1 + omega(X'))];
        E_X = (1 + al) [N_X/G - N omega/((1 + omega) G^2)]   (G_X = omega' = omega/(1 + omega));
        E_X + E_P = (1 + al) [(N_X + N_P)/G + N/((1 + omega) G^2)]   (G_P = -1, and 1 - omega' = 1/(1 + omega));
        dE/dt = E_X dB/dt + (E_X + E_P) dP/dt,   dP/dt = P d(ln Re)/dt + (Re/(k z)) dr/dt.
    D0 and D0' are enclosed over the X' interval by a Taylor model (fr_d0_model); omega by its end values; G by
    the two corner values of the monotone x_e (lemma in fr_colebrook_x); B, P, X, X' by their corner values (each
    increases with Re and with r). At a point the value is computed directly as (x_e/x_a)^2 - 1."""
    c0, cb, ca = (arb(str(v)) for v in coefs[:3])
    Y = FR_PB_Y[kind](coefs[3:])
    kk, bb = arb(str(k)), arb(str(b))
    exact_x, approx_x = fr_colebrook_x(k, b), fr_pb_x(kind, coefs)

    def h(env):
        s = env["lRe"]
        rkey = "lr" if "lr" in env else "u"
        q = env[rkey]
        jets = isinstance(s, D1) or isinstance(q, D1)
        sB = fr_ball(s)
        wide = not (sB.real.rad() < arb(2) ** -60 and fr_ball(q).real.rad() < arb(2) ** -60)
        if not jets and not wide:
            v = (exact_x(env) / approx_x(env)) ** 2 - 1
            if not v.is_finite():
                raise ValueError("not enclosed at this point")
            return v
        ln10 = fr_ln10()
        zc = 2 * bb / ln10
        z0 = zc.log()
        kappa = 1 / (kk * zc)
        db, rho, al = z0 - cb, kk * zc / ca, c0 * ln10 / 2 - 1
        slo, shi = fr_ends_of(s)
        Relo, Rehi = slo.exp(), shi.exp()
        if rkey == "lr":
            lo, hi = fr_ends_of(q)
            rlo, rhi = lo.exp(), hi.exp()
        else:
            lo, hi = fr_clip(fr_ball(q))
            rlo, rhi = lo * lo, hi * hi
        Blo, Bhi = slo - z0, shi - z0
        Plo, Phi = kappa * Relo * rlo, kappa * Rehi * rhi
        Pb = Plo.union(Phi)
        Xlo, Xhi = Blo + Plo, Bhi + Phi
        X1lo, X1hi = Blo + db + rho * Plo, Bhi + db + rho * Phi
        if not (X1lo > 1 and Xlo > 1):
            raise ValueError("x is not proven above 1 on this box")
        om = fr_omega(Xlo).union(fr_omega(Xhi))                               # omega(X)
        om1 = fr_omega(X1lo).union(fr_omega(X1hi))                            # omega(X')
        both = om.union(om1)                                                    # omega between X and X'
        G = (fr_omega(Blo + kappa * Relo * rhi) - kappa * Relo * rhi).union(
            fr_omega(Bhi + kappa * Rehi * rlo) - kappa * Rehi * rlo)          # x_e ln 10/2 at its two extreme corners
        if not G > 0:
            raise ValueError("x_e is not proven positive on this box")
        d0, d0p = fr_d0_model(Y, X1lo, X1hi, order)
        e = db + (rho - 1) * Pb
        N = db + d0 - e / (1 + both)
        NX = d0p + e * both / (1 + both) ** 3
        NP = (rho - 1) * (d0p - 1 / (1 + om1))
        EX = (1 + al) * (NX / G - N * om / ((1 + om) * G * G))
        EXP = (1 + al) * ((NX + NP) / G + N / ((1 + om) * G * G))
        E = al + (1 + al) * N / G
        dB = s.d if isinstance(s, D1) else acb(0)
        dP = acb(Pb) * dB
        if isinstance(q, D1):
            if rkey == "lr":
                dP = dP + acb(Pb) * q.d
            else:
                dP = dP + acb(kappa * Relo.union(Rehi)) * 2 * fr_ball(q) * q.d
        dE = acb(EX) * dB + acb(EXP) * dP
        V = (1 + E) ** -2 - 1
        dV = acb(-2 * (1 + E) ** -3) * dE
        if not (V.is_finite() and dV.is_finite()):
            raise ValueError("not enclosed on this box")
        return D1(acb(V), dV) if jets else acb(V)
    return h


# ----------------------------------------------------------------------------- helpers for the prove script

def fr_point(Re: float, r: float) -> dict:
    """A point env of exact balls at the floats Re and r (for spot checks)."""
    return {"Re": acb(arb(repr(float(Re)))), "r": acb(arb(repr(float(r))))}


def fr_float(g, Re: float, r: float) -> float:
    """The midpoint of g at a point, as a float (MEASUREMENT helper for searches and tests; never a proof)."""
    return float(fr_ball(g(fr_point(Re, r))).real.mid())


# ====================================================================================================================
# Section `flow`: Compressible flow, infiltration and open-channel hydraulics
# ====================================================================================================================

"""Batch 4, area `flow`: fluid-mechanics and hydraulics approximations whose reference is an exact mathematical
definition, as Arb enclosures for certify.prove_ratio, with the written lemmas for the ends of each range.

Every exact reference here is EXPLICIT once the right input is chosen (no root finding is needed):

  1. Perfect-gas isentropic relations against the incompressible (Bernoulli) treatment, input the Mach number M:
     rho0/rho = (1 + a M^2)^(1/(gamma-1)), (p0 - p)/q = (2/(gamma M^2)) [(1 + a M^2)^b - 1], a = (gamma-1)/2,
     b = gamma/(gamma-1); and the series 1 + M^2/4 + M^4/40 + M^6/1600 of the latter for gamma = 7/5.
  2. Hall's rational inverse of the Prandtl-Meyer function (1975), input beta = sqrt(M^2 - 1): the map
     M -> nu(M) is a bijection of [1, oo) onto [0, nu_max), so "M from nu" is tested as hall(nu(M)) against M.
  3. Explicit approximations of Green-Ampt infiltration, input the exact dimensionless infiltration F: the map
     F -> t = F - ln(1 + F) is a bijection of (0, oo) onto itself, so "F from t" is tested as approx(t(F)) against F.
  4. Explicit approximations of the critical depth in a circular section, input eta = y_c/D: the map
     eta -> eps = alpha Q^2/(g D^5) = (theta - sin theta)^3/(512 sin(theta/2)), theta = 2 arccos(1 - 2 eta), is
     increasing, so "eta from eps" is tested as approx(eps(eta)) against eta.

Every top-level name carries the area prefix fl_ / FL_. Nothing is fitted or sampled here.
"""

def fl_n(s) -> acb:
    """A decimal number, or a fraction 'p/q', as a ball that contains it exactly as written."""
    s = str(s)
    if "/" in s:
        p, q = s.split("/")
        return acb(arb(p) / arb(q))
    return acb(arb(s))


def fl_r(s) -> arb:
    return fl_n(s).real


def fl_up(x) -> float:
    """A float that is not below the upper end of the ball x."""
    return math.nextafter(float(arb(x).upper()), math.inf)


def fl_dec(s: str) -> tuple:
    """A decimal string as an exact fraction (numerator, denominator) of Python integers."""
    s = str(s).strip()
    neg = s.startswith("-")
    s = s.lstrip("+-")
    whole, _, frac = s.partition(".")
    num = int((whole or "0") + frac)
    return (-num if neg else num), 10 ** len(frac)


def fl_dev(lo: arb, hi: arb) -> float:
    """sup |R - 1| for R in [lo, hi], rounded up."""
    return max(fl_up(abs(arb(lo) - 1)), fl_up(abs(arb(hi) - 1)))


# ============================================================================ 1. isentropic perfect gas, low Mach
#
# Perfect gas with constant ratio of specific heats gamma, brought to rest isentropically:
#     T0/T = 1 + a M^2,   rho0/rho = (1 + a M^2)^(1/(gamma-1)),   p0/p = (1 + a M^2)^b,
#     a = (gamma - 1)/2,  b = gamma/(gamma - 1).
# Dynamic pressure q = rho V^2/2 = gamma p M^2/2, so the pitot pressure coefficient is
#     Cp(M) = (p0 - p)/q = (2/(gamma M^2)) [(1 + a M^2)^b - 1].
# The incompressible (Bernoulli) treatment takes rho = rho0 and p0 - p = q, i.e. Cp = 1. A pitot tube read with the
# incompressible formula gives V_inc = sqrt(2 (p0 - p)/rho) = V sqrt(Cp), so its velocity error is sqrt(Cp) - 1.

def fl_isen(gamma="1.4") -> tuple:
    """(gamma, a, b) as balls."""
    g = fl_r(gamma)
    return g, (g - 1) / 2, g / (g - 1)


def fl_density_excess(gamma="1.4"):
    """rho0/rho - 1 = (1 + a M^2)^(1/(gamma-1)) - 1: the relative error of taking the density to be rho0."""
    g, a, _ = fl_isen(gamma)

    def h(env):
        M = env["M"]
        return (M * M * acb(a) + 1) ** acb(1 / (g - 1)) - 1
    return h


def fl_density_drop(gamma="1.4"):
    """1 - rho/rho0 = 1 - (1 + a M^2)^(-1/(gamma-1)): the density change as a fraction of the stagnation density."""
    g, a, _ = fl_isen(gamma)

    def h(env):
        M = env["M"]
        return 1 - (M * M * acb(a) + 1) ** acb(-1 / (g - 1))
    return h


def fl_pitot_cp(gamma="1.4"):
    """Cp(M) = (p0 - p)/q = (2/(gamma M^2)) [(1 + a M^2)^b - 1], exact for the isentropic perfect gas (M > 0)."""
    g, a, b = fl_isen(gamma)

    def f(env):
        M = env["M"]
        M2 = M * M
        return ((M2 * acb(a) + 1) ** acb(b) - 1) / (M2 * acb(g / 2))
    return f


def fl_pitot_velocity_error(gamma="1.4"):
    """sqrt(Cp) - 1 = V_inc/V - 1: the relative error of the speed read from a pitot tube with Bernoulli's
    incompressible formula."""
    cp = fl_pitot_cp(gamma)
    return lambda env: cp(env).sqrt() - 1


def fl_pitot_pressure_error(gamma="1.4"):
    """Cp - 1: the relative amount by which the true p0 - p exceeds the incompressible value q."""
    cp = fl_pitot_cp(gamma)
    return lambda env: cp(env) - 1


FL_IMPACT_SERIES = ("1/4", "1/40", "1/1600")       # coefficients of M^2, M^4, M^6 for gamma = 7/5


def fl_cp_series(coefs=FL_IMPACT_SERIES):
    """1 + c1 M^2 + c2 M^4 + ...: the truncated series of Cp (gamma = 7/5: 1 + M^2/4 + M^4/40 + M^6/1600)."""
    def f(env):
        M2 = env["M"] * env["M"]
        s = 0
        for c in reversed(coefs):
            s = M2 * (s + fl_n(c))
        return s + 1
    return f


def fl_cp_small_lemma(M0: float, gamma="1.4", coefs=FL_IMPACT_SERIES) -> dict:
    """Proven bounds for 0 < M <= M0.
    Lemma: with x = a M^2 and b = gamma/(gamma-1) >= 2, Taylor's theorem with the Lagrange remainder gives
    (1 + x)^b = 1 + b x + [b (b-1)/2] (1 + xi)^(b-2) x^2 for some xi in (0, x), and 1 <= (1 + xi)^(b-2) <=
    (1 + x)^(b-2). Since 2 a b/gamma = 1, Cp - 1 = [(b-1) a/2] M^2 (1 + xi)^(b-2), so
        0 < Cp - 1 <= [(b-1) a/2] M0^2 (1 + a M0^2)^(b-2) =: d.
    Then 0 < sqrt(Cp) - 1 <= sqrt(1 + d) - 1, and a series S with non-negative coefficients has 1 <= S <= S(M0), so
    S/Cp lies in [1/(1 + d), S(M0)] and |S/Cp - 1| <= max(d, S(M0) - 1)."""
    g, a, b = fl_isen(gamma)
    if not b >= 2:
        raise ValueError("the lemma needs b = gamma/(gamma-1) >= 2")
    if any(not fl_r(c) >= 0 for c in coefs):
        raise ValueError("the lemma needs series coefficients >= 0")
    m = arb(repr(M0))
    d = (b - 1) * a / 2 * m * m * (1 + a * m * m) ** (b - 2)
    S = fl_cp_series(coefs)({"M": acb(m)}).real
    return {"range": f"0 < M <= {M0:g}", "cp_minus_1": fl_up(d), "velocity": fl_up((1 + d).sqrt() - 1),
            "series": max(fl_up(d), fl_up(S - 1))}


# ============================================================================ 2. Prandtl-Meyer function, Hall 1975
#
# nu(M) = k atan(beta/k) - atan(beta), beta = sqrt(M^2 - 1), k = sqrt((gamma+1)/(gamma-1)) (Hall's 1/lambda);
# nu increases from 0 at M = 1 to nu_max = (pi/2)(k - 1) as M -> oo. Hall's rational fraction (his Eq. 16, gamma =
# 7/5) gives M from y = (nu/nu_max)^(2/3):
#     M ~ (1 + A y + B y^2 + C y^3)/(1 + D y + E y^2).
# Input here: beta in (0, oo); exact M = sqrt(1 + beta^2); the formula is evaluated at nu(beta).

FL_HALL = ("1.3604", "0.0962", "-0.5127", "-0.6722", "-0.3278")          # A, B, C, D, E (Hall 1975, Eq. 16)


def fl_pm_k(gamma="7/5") -> arb:
    g = fl_r(gamma)
    return ((g + 1) / (g - 1)).sqrt()


def fl_pm_numax(gamma="7/5") -> arb:
    return arb.pi() / 2 * (fl_pm_k(gamma) - 1)


def fl_pm_nu_ball(z: acb, gamma="7/5") -> acb:
    """nu(beta) on a real ball beta >= 0. nu'(beta) = beta^2 (1 - 1/k^2)/((1 + beta^2/k^2)(1 + beta^2)) >= 0 (k > 1),
    so nu is increasing and its two end values enclose it."""
    k = fl_pm_k(gamma)
    return _mono(lambda w: k * (w / k).atan() - w.atan(), acb(z))


def fl_pm_dnu_ball(z: acb, gamma="7/5") -> acb:
    """nu'(beta), in the cancellation-free form of fl_pm_nu_ball's docstring."""
    k2 = fl_pm_k(gamma) ** 2
    z2 = acb(z) * acb(z)
    return z2 * (1 - 1 / k2) / ((1 + z2 / k2) * (1 + z2))


def fl_pm_nu(gamma="7/5"):
    """nu as a function of beta for prove_ratio callables (ball or jet)."""
    return smooth(lambda z: fl_pm_nu_ball(z, gamma), lambda z: fl_pm_dnu_ball(z, gamma))


def fl_pm_mach(env):
    """The exact Mach number M = sqrt(1 + beta^2) (env['b'] = beta)."""
    b = env["b"]
    return (b * b + 1).sqrt()


def fl_hall_parts(y, coefs=FL_HALL) -> tuple:
    """N = 1 + A y + B y^2 + C y^3, Dn = 1 + D y + E y^2, and N - Dn = y ((A-D) + (B-E) y + C y^2) (no
    cancellation)."""
    A, B, C, D, E = (fl_n(c) for c in coefs)
    N = ((y * C + B) * y + A) * y + 1
    Dn = (y * E + D) * y + 1
    NmD = ((y * C + (B - E)) * y + (A - D)) * y
    return N, Dn, NmD


def fl_hall(coefs=FL_HALL, gamma="7/5"):
    """Hall 1975, Eq. 16: M from nu, evaluated at nu(beta) (env['b'] = beta)."""
    nu, numax = fl_pm_nu(gamma), acb(fl_pm_numax(gamma))

    def f(env):
        y = (nu(env["b"]) / numax) ** (acb(2) / 3)
        N, Dn, _ = fl_hall_parts(y, coefs)
        return N / Dn
    return f


def fl_hall_angle_error_deg(coefs=FL_HALL, gamma="7/5"):
    """nu(M_hall) - nu(M) in DEGREES: the 'uncertainty in nu' that corresponds to Hall's error in M.
    beta_hall = sqrt(M_hall^2 - 1) = sqrt((N - Dn)(N + Dn))/Dn."""
    nu, numax = fl_pm_nu(gamma), acb(fl_pm_numax(gamma))
    deg = acb(180 / arb.pi())

    def h(env):
        nb = nu(env["b"])
        y = (nb / numax) ** (acb(2) / 3)
        N, Dn, NmD = fl_hall_parts(y, coefs)
        ba = (NmD * (N + Dn)).sqrt() / Dn
        return (nu(ba) - nb) * deg
    return h


def fl_hall_small_lemma(b0: float, coefs=FL_HALL, gamma="7/5") -> dict:
    """Proven bounds for 0 < beta <= b0 (M from 1 to sqrt(1 + b0^2)).
    Lemma: nu is increasing, so 0 < nu <= nu(b0) and 0 < y <= y0 = (nu(b0)/nu_max)^(2/3). On Y = [0, y0], in
    interval arithmetic, Dn(Y) > 0 and Q(Y) = (A-D) + (B-E) Y + C Y^2 > 0 (checked below), so
    M_hall = 1 + y Q/Dn lies in [1, Mh] with Mh = 1 + y0 sup(Q/Dn); the exact M lies in [1, sqrt(1 + b0^2)]. Hence
    M_hall/M lies in [1/sqrt(1 + b0^2), Mh]. Both nu(M_hall) and nu(M) lie in [0, max(nu(b0), nu(sqrt(Mh^2 - 1)))],
    which bounds their difference."""
    A, B, C, D, E = (fl_r(c) for c in coefs)
    b = arb(repr(b0))
    numax = fl_pm_numax(gamma)
    nu0 = arb(fl_pm_nu_ball(acb(b), gamma).real.upper())
    y0 = arb(((nu0 / numax) ** (arb(2) / 3)).upper())
    Y = arb(0).union(y0)
    Dn = (Y * E + D) * Y + 1
    Q = (Y * C + (B - E)) * Y + (A - D)
    if not (Dn > 0 and Q > 0):
        raise ValueError("the lemma's sign conditions are not met for these coefficients")
    Mh = arb((1 + y0 * Q / Dn).upper())
    Mx = (1 + b * b).sqrt()
    nu_h = fl_pm_nu_ball(acb((Mh * Mh - 1).sqrt()), gamma).real
    deg = 180 / arb.pi()
    return {"range": f"0 < beta <= {b0:g} (1 < M <= {float(Mx.mid()):.9g})",
            "bound": fl_dev(1 / Mx, Mh), "bound_deg": max(fl_up(nu0 * deg), fl_up(nu_h * deg))}


def fl_hall_large_lemma(b1: float, coefs=FL_HALL, gamma="7/5") -> dict:
    """Proven bounds for beta >= b1 (M -> oo), valid when 1 + D + E = 0 EXACTLY (true of the printed coefficients:
    the fraction then has its pole at y = 1, i.e. at nu = nu_max, as the exact M has).
    Lemma. Put u = 1/beta in (0, u1], u1 = 1/b1, and t = nu_max - nu = k atan(k u) - atan(u) (from atan x = pi/2 -
    atan(1/x), x > 0). With x - x^3/3 <= atan x <= x (x >= 0):
        u [(k^2-1) - k^4 u^2/3] <= t <= u [(k^2-1) + u^2/3].
    The exact M = sqrt(1 + u^2)/u, so M t lies in [P_lo, P_hi] = [(k^2-1) - k^4 u1^2/3, ((k^2-1) + u1^2/3) sqrt(1 +
    u1^2)]. With s = t/nu_max in (0, s1] and y = (1 - s)^(2/3): the binomial series 1 - y = (2/3) s + (1/9) s^2 +
    (4/81) s^3 + ... has positive coefficients that decrease, so 2s/3 <= 1 - y <= 2s/3 + (s^2/9)/(1 - s). Because
    1 + D + E = 0, Dn(y) = (1 - y)(1 - E y), so
        M_hall t = nu_max N(y) / ( [(1 - y)/s] (1 - E y) ),
    enclosed in interval arithmetic with (1 - y)/s in [2/3, 2/3 + s1/(9 (1 - s1))] and y in [y1, 1]. The quotient of
    the two enclosures bounds M_hall/M. For the angle: nu_max - nu(M) <= t(b1) and nu_max - nu(M_hall) <= t at the
    least possible beta_hall = sqrt((R_lo b1)^2 - 1), R_lo the lower bound of M_hall/M (M >= beta >= b1)."""
    num = [fl_dec(c) for c in coefs]
    den = num[3][1] * num[4][1]
    if den + num[3][0] * num[4][1] + num[4][0] * num[3][1] != 0:
        raise ValueError("the lemma needs 1 + D + E = 0 exactly")
    A, B, C, D, E = (fl_r(c) for c in coefs)
    k2 = fl_pm_k(gamma) ** 2
    numax = fl_pm_numax(gamma)
    b = arb(repr(b1))
    u1 = 1 / b
    P_lo = arb(((k2 - 1) - k2 * k2 * u1 * u1 / 3).lower())
    P_hi = arb((((k2 - 1) + u1 * u1 / 3) * (1 + u1 * u1).sqrt()).upper())
    s1 = arb((u1 * ((k2 - 1) + u1 * u1 / 3) / numax).upper())
    if not (P_lo > 0 and s1 < 0.5):
        raise ValueError("b1 is too small for this lemma")
    q = (arb(2) / 3).union(arb(2) / 3 + s1 / (9 * (1 - s1)))
    y1 = 1 - (2 * s1 / 3 + s1 * s1 / (9 * (1 - s1)))
    Y = arb(y1.lower()).union(arb(1))
    N = ((Y * C + B) * Y + A) * Y + 1
    if not N > 0:
        raise ValueError("the numerator is not positive near y = 1")
    R = numax * N / (q * (1 - E * Y))
    lo, hi = arb(R.lower()) / P_hi, arb(R.upper()) / P_lo
    ba = (arb((lo * b).lower()) ** 2 - 1).sqrt()
    t_exact = u1 * ((k2 - 1) + u1 * u1 / 3)
    t_hall = ((k2 - 1) + 1 / (3 * ba * ba)) / ba
    deg = 180 / arb.pi()
    return {"range": f"beta >= {b1:g} (M >= {b1:g})", "bound": fl_dev(lo, hi),
            "bound_deg": max(fl_up(t_exact * deg), fl_up(t_hall * deg))}


# ============================================================================ 3. Green-Ampt infiltration
#
# Dimensionless Green-Ampt (ponded, uniform soil): t = F - ln(1 + F), with F = cumulative infiltration/(psi dtheta)
# and t = K time/(psi dtheta). F(t) = -1 - W_{-1}(-exp(-1 - t)) (Lambert W, lower branch); here the input is F and t
# is explicit.

def fl_ga_time_ball(z: acb) -> acb:
    """t(F) = F - ln(1 + F) on a real ball F > 0; t'(F) = F/(1 + F) > 0, so the two end values enclose it."""
    return _mono(lambda w: w - (1 + w).log(), acb(z))


fl_ga_time = smooth(fl_ga_time_ball, lambda z: 1 - 1 / (1 + acb(z)))          # t' = F/(1 + F) = 1 - 1/(1 + F)


def fl_ga_exact(env):
    """The exact dimensionless infiltration F (the input)."""
    return env["F"]


def fl_ga_li(c: str = "8"):
    """Li, Stevens and Simons 1976 (quadratic approximation): F ~ [t + sqrt(t^2 + 8 t)]/2, the positive root of
    F^2 - t F - 2 t = 0, which is t = F - ln(1 + F) with ln(1 + F) replaced by 2F/(2 + F)."""
    def f(env):
        t = fl_ga_time(env["F"])
        return (t + (t * t + t * fl_n(c)).sqrt()) / 2
    return f


FL_STONE = ("0.2987", "0.7913")


def fl_ga_stone(coefs=FL_STONE):
    """Stone, Hawkins and Shirley 1994: F ~ t + sqrt(2 t) - c t^p, c = 0.2987, p = 0.7913."""
    def f(env):
        t = fl_ga_time(env["F"])
        c, p = fl_n(coefs[0]), fl_n(coefs[1])
        return t + (t * 2).sqrt() - t ** p * c
    return f


def fl_ga_small_lemma(kind: str, F0: float, coefs=FL_STONE) -> dict:
    """A proven bound of |approx/F - 1| for 0 < F <= F0 < 1.
    Lemma: for 0 < F < 1 the series t = F^2/2 - F^3/3 + F^4/4 - ... alternates with decreasing terms, so
    F^2 (1/2 - F/3) <= t <= F^2/2.
    li: g(t) = [t + sqrt(t^2 + 8t)]/2 increases with t, and g(c F^2)/F = [c F + sqrt(c^2 F^2 + 8 c)]/2, so
        sqrt(1 - 2 F0/3) <= g/F <= [F0/2 + sqrt(F0^2/4 + 4)]/2.
    stone: approx/F = t/F + sqrt(2t)/F - c t^p/F with 0 <= t/F <= F0/2, sqrt(1 - 2 F0/3) <= sqrt(2t)/F <= 1 and
        0 <= c t^p/F <= c 2^(-p) F0^(2p - 1) (needs 2p > 1), so
        sqrt(1 - 2 F0/3) - c 2^(-p) F0^(2p-1) <= approx/F <= 1 + F0/2."""
    f = arb(repr(F0))
    if not f < 1:
        raise ValueError("the lemma needs F0 < 1")
    low = (1 - 2 * f / 3).sqrt()
    if kind == "li":
        lo, hi = low, (f / 2 + (f * f / 4 + 4).sqrt()) / 2
    elif kind == "stone":
        c, p = fl_r(coefs[0]), fl_r(coefs[1])
        if not (c >= 0 and 2 * p > 1):
            raise ValueError("the lemma needs c >= 0 and p > 1/2")
        lo, hi = low - c * arb(2) ** (-p) * f ** (2 * p - 1), 1 + f / 2
    else:
        raise ValueError(kind)
    return {"range": f"0 < F <= {F0:g}", "bound": fl_dev(lo, hi)}


def fl_ga_large_lemma(kind: str, F1: float, coefs=FL_STONE) -> dict:
    """A proven bound of |approx/F - 1| for F >= F1 > 0.
    Lemma: 0 < t = F - ln(1 + F) < F, and ln(1 + F)/F decreases for F > 0.
    li: t <= g(t) = [t + sqrt(t^2 + 8t)]/2 <= t + 2 (since t <= sqrt(t^2 + 8t) <= t + 4), so
        -ln(1 + F)/F <= g/F - 1 <= 2/F and |g/F - 1| <= max(ln(1 + F1)/F1, 2/F1).
    stone: approx - F = -ln(1 + F) + sqrt(2t) - c t^p with 0 <= sqrt(2t) <= sqrt(2F) and 0 <= c t^p <= c F^p, so
        |approx/F - 1| <= max(ln(1 + F1)/F1 + c F1^(p-1), sqrt(2/F1)) (needs 0 < p < 1; each term decreases in F)."""
    f = arb(repr(F1))
    if not f > 0:
        raise ValueError("the lemma needs F1 > 0")
    ln = (1 + f).log() / f
    if kind == "li":
        b = max(fl_up(ln), fl_up(2 / f))
    elif kind == "stone":
        c, p = fl_r(coefs[0]), fl_r(coefs[1])
        if not (c >= 0 and p > 0 and p < 1):
            raise ValueError("the lemma needs c >= 0 and 0 < p < 1")
        b = max(fl_up(ln + c * f ** (p - 1)), fl_up((2 / f).sqrt()))
    else:
        raise ValueError(kind)
    return {"range": f"F >= {F1:g}", "bound": b}


# ============================================================================ 4. critical depth, circular section
#
# Circular conduit of diameter D flowing partly full at depth y, eta = y/D, theta = 2 arccos(1 - 2 eta) the central
# angle of the wetted arc: area A = D^2 (theta - sin theta)/8, surface width T = D sin(theta/2). Critical flow:
# alpha Q^2/g = A^3/T, i.e.
#     eps := alpha Q^2/(g D^5) = (theta - sin theta)^3 / (512 sin(theta/2)).
# The critical depth eta_c(eps) is the inverse of this explicit, increasing function of eta on (0, 1). Input here:
# eta; theta = 4 atan(sqrt(eta/(1 - eta))) (half-angle formula: tan^2(theta/4) = (1 - cos(theta/2))/(1 +
# cos(theta/2)) = eta/(1 - eta)).

def fl_tms_ball(z: acb) -> acb:
    """theta - sin(theta) on a real ball: its derivative 1 - cos(theta) >= 0, so the end values enclose it."""
    return _mono(lambda w: w - w.sin(), acb(z))


fl_tms = smooth(fl_tms_ball, lambda z: 2 * (acb(z) / 2).sin() ** 2)        # 1 - cos = 2 sin^2(theta/2)


def fl_circ_theta(eta):
    """theta = 4 atan(sqrt(eta/(1 - eta))) = 4 atan(sqrt(1/(1/eta - 1))), 0 < eta < 1 (ball or jet)."""
    return (1 / (1 / eta - 1)).sqrt().atan() * 4


def fl_circ_eps(eta):
    """eps(eta) = (theta - sin theta)^3/(512 sin(theta/2)) (ball or jet)."""
    th = fl_circ_theta(eta)
    return fl_tms(th) ** 3 / ((th / 2).sin() * 512)


def fl_circ_exact(env):
    """The exact relative critical depth eta (the input)."""
    return env["eta"]


FL_CIRC_SWAMEE = ("0.77", "3", "0.085")
FL_CIRC_VE = ("13.6", "2.1135", "13", "2.1", "0.1156")
FL_CIRC_SHANG = ("3.83", "2.1454", "3.2", "2.1", "0.115")
FL_CIRC_VAT = ("0.9584", "0.25", "0.0106", "0.26", "0.0132", "1.863", "10.022")


def fl_circ_one_term_of_eps(e, coefs=FL_CIRC_SWAMEE):
    """(1 + c eps^-p)^-q."""
    c, p, q = (fl_n(x) for x in coefs)
    return (e ** (-p) * c + 1) ** (-q)


def fl_circ_two_term_of_eps(e, coefs=FL_CIRC_VE):
    """(1 + c1 eps^-p1 - c2 eps^-p2)^-q, written as (1 + eps^-p2 (c1 eps^-(p1-p2) - c2))^-q."""
    c1, p1, c2, p2, q = (fl_n(x) for x in coefs)
    return (e ** (-p2) * (e ** (-(p1 - p2)) * c1 - c2) + 1) ** (-q)


def fl_circ_vat_of_eps(e, coefs=FL_CIRC_VAT):
    """c0 eps^p0 (1 + c1 eps^p1 - c2 eps^p2)^q."""
    c0, p0, c1, p1, c2, p2, q = (fl_n(x) for x in coefs)
    return e ** p0 * c0 * (e ** p1 * c1 - e ** p2 * c2 + 1) ** q


def fl_circ_swamee(coefs=FL_CIRC_SWAMEE):
    """Swamee 1993: eta_c ~ (1 + 0.77 eps^-3)^-0.085 (env['eta'] = the exact eta)."""
    return lambda env: fl_circ_one_term_of_eps(fl_circ_eps(env["eta"]), coefs)


def fl_circ_vatankhah_easa(coefs=FL_CIRC_VE):
    """Vatankhah and Easa 2011: eta_c ~ (1 + 13.6 eps^-2.1135 - 13 eps^-2.1)^-0.1156."""
    return lambda env: fl_circ_two_term_of_eps(fl_circ_eps(env["eta"]), coefs)


def fl_circ_shang(coefs=FL_CIRC_SHANG):
    """Shang, Xu, Zhang and Zhao 2019, Eq. 31: eta_c ~ (1 + 3.83 eps^-2.1454 - 3.2 eps^-2.1)^-0.115."""
    return lambda env: fl_circ_two_term_of_eps(fl_circ_eps(env["eta"]), coefs)


def fl_circ_vatankhah(coefs=FL_CIRC_VAT):
    """The Vatankhah form: eta_c ~ 0.9584 eps^0.25 (1 + 0.0106 eps^0.26 - 0.0132 eps^1.863)^10.022."""
    return lambda env: fl_circ_vat_of_eps(fl_circ_eps(env["eta"]), coefs)


def fl_circ_discharge_error(approx):
    """eps(eta_approx)/eps(eta) - 1: the relative amount by which the critical-flow equation alpha Q^2/g = A^3/T is
    missed when the approximate depth is put into it (the error measure of Binh 2020, Eq. 12)."""
    return lambda env: fl_circ_eps(approx(env)) / fl_circ_eps(env["eta"]) - 1


def fl_circ_top_lemma(kind: str, coefs, eta1: str = "0.999999") -> dict:
    """A proven bound of |approx/eta - 1| for eta1 <= eta < 1 (eta1 > 1/2).
    Lemma: above the centre the area A increases with depth and the surface width T decreases, so eps = A^3/(T D^5)
    increases: eps >= eps1 = eps(eta1). Then
      one-term: (1 + c eps1^-p)^-q <= approx < 1                                       (c, p, q > 0);
      two-term: (1 + c1 eps1^-p1)^-q <= approx <= (1 - c2 eps1^-p2)^-q                 (all constants > 0),
    because 1 - c2 eps^-p2 <= 1 + c1 eps^-p1 - c2 eps^-p2 <= 1 + c1 eps^-p1 and negative powers of eps decrease.
    With eta in [eta1, 1): approx/eta lies in [a_lo, a_hi/eta1]."""
    e1b = arb(eta1)
    if not e1b > 0.5:
        raise ValueError("the lemma needs eta1 > 1/2")
    e1 = arb(fl_circ_eps(acb(e1b)).real.lower())
    c = [fl_r(x) for x in coefs]
    if any(not x > 0 for x in c):
        raise ValueError("the lemma needs positive constants")
    if kind == "one":
        lo, hi = (1 + c[0] * e1 ** (-c[1])) ** (-c[2]), arb(1)
    elif kind == "two":
        inner = 1 - c[2] * e1 ** (-c[3])
        if not inner > 0:
            raise ValueError("eta1 is too small for this lemma")
        lo, hi = (1 + c[0] * e1 ** (-c[1])) ** (-c[4]), inner ** (-c[4])
    else:
        raise ValueError(kind)
    return {"range": f"{eta1} <= eta < 1", "bound": fl_dev(lo, hi / e1b)}


def fl_circ_shallow_lemma(eta0: str, coefs=FL_CIRC_VAT) -> dict:
    """A proven bound of |approx/eta - 1| for 0 < eta <= eta0, for the Vatankhah form with leading exponent 1/4.
    Lemma: for 0 < theta <= theta0 <= 1 (alternating series with decreasing terms)
        (theta^3/6)(1 - theta^2/20) <= theta - sin(theta) <= theta^3/6,
        (theta/2)(1 - theta^2/24) <= sin(theta/2) <= theta/2,   (theta/4)(1 - theta^2/96) <= sin(theta/4) <= theta/4,
    and eta = sin^2(theta/4), eps = (theta - sin theta)^3/(512 sin(theta/2)). Since 4^8/(216 * 256) = 32/27,
        (32/27)(1 - theta0^2/20)^3 <= eps/eta^4 <= (32/27)/[(1 - theta0^2/24)(1 - theta0^2/96)^8],
    and eps <= eps0 = theta0^8/(55296 (1 - theta0^2/24)). The bracket 1 + c1 eps^p1 - c2 eps^p2 lies in
    [1 - c2 eps0^p2, 1 + c1 eps0^p1], so approx/eta = c0 (eps/eta^4)^(1/4) bracket^q is enclosed."""
    num, den = fl_dec(coefs[1])
    if 4 * num != den:
        raise ValueError("the lemma needs the leading exponent to be exactly 1/4")
    c0, _, c1, p1, c2, p2, q = (fl_r(x) for x in coefs)
    if any(not x > 0 for x in (c0, c1, p1, c2, p2, q)):
        raise ValueError("the lemma needs positive constants")
    th0 = arb(fl_circ_theta(acb(arb(eta0))).real.upper())
    if not th0 <= 1:
        raise ValueError("the lemma needs theta0 <= 1")
    t2 = th0 * th0
    r_lo = arb(32) / 27 * (1 - t2 / 20) ** 3
    r_hi = arb(32) / 27 / ((1 - t2 / 24) * (1 - t2 / 96) ** 8)
    eps0 = th0 ** 8 / (55296 * (1 - t2 / 24))
    b_lo, b_hi = 1 - c2 * eps0 ** p2, 1 + c1 * eps0 ** p1
    if not b_lo > 0:
        raise ValueError("eta0 is too large for this lemma")
    lo = c0 * r_lo ** (arb(1) / 4) * b_lo ** q
    hi = c0 * r_hi ** (arb(1) / 4) * b_hi ** q
    return {"range": f"0 < eta <= {eta0}", "bound": fl_dev(lo, hi)}


# ====================================================================================================================
# Section `heat`: Heat transfer: one-term series, lumped capacitance, fins, Stefan problem
# ====================================================================================================================

"""Batch 4, area `heat`: exact references for heat-transfer approximations, as Arb enclosures for
nullius.certify.prove_ratio. Every top-level name carries the prefix ht_ / HT_.

  - transient conduction with convection in a plane wall, a long cylinder and a sphere: the full series, every
    eigenvalue a proven root, the rest of the series bounded by a written lemma (the one-term rule "Fo > 0.2" for
    the cylinder and the sphere; the lumped-capacitance rule "Bi < 0.1")
  - fin efficiency of an annular fin of uniform thickness, insulated tip, by modified Bessel functions
    (Schmidt's tanh approximation)
  - a straight fin with a convecting tip, in closed form (the Harper-Brown corrected length)
  - the one-phase Stefan problem, lambda exp(lambda^2) erf(lambda) = Ste/sqrt(pi), a root by interval Newton
    (the quasi-steady front)

Nothing here is fitted or sampled: each enclosure is a theorem of ball arithmetic plus the lemma written in the
docstring. Floats (math, mpmath) are used for starting guesses only.
"""

def ht_n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def ht_ball(z) -> acb:
    return z.v if isinstance(z, D1) else acb(z)


def ht_lo_hi(z) -> tuple[float, float]:
    b = ht_ball(z).real
    return float(b.lower()), float(b.upper())


def ht_up(x) -> arb:
    """An exact number that is at least every point of the real ball x."""
    return arb(acb(x).real.upper())


def ht_down(x) -> arb:
    return arb(acb(x).real.lower())


# ----------------------------------------------------------------------------- Bessel functions on wide balls

def ht_j01_ball(z: acb) -> tuple[acb, acb]:
    """(J0(z), J1(z)) on a real ball z > 0 of any width. Arb's own enclosure of a wide ball is very loose, so:
    Taylor's theorem about the midpoint m, J_n(z) inside J_n(m) + J_n'(m)(z - m) + [-r^2/2, r^2/2], r the radius,
    because |J_n'(x)| <= 1 and |J_n''(x)| <= 1 for real x (Bessel's integral J_n(x) = (1/pi) int_0^pi
    cos(n t - x sin t) dt: every x-derivative of the integrand is at most 1 in size). J0' = -J1,
    J1' = J0 - J1/x. A very narrow ball uses the first-order form J_n(m) + [-r, r]."""
    z = acb(z)
    if not z.imag.is_zero():
        raise ValueError("J_n here needs a real ball")
    x = z.real
    if x.is_exact():
        return z.bessel_j(0), z.bessel_j(1)
    m = acb(x.mid())
    r = arb(x.rad().upper())
    j0, j1 = m.bessel_j(0), m.bessel_j(1)
    if r < arb(2) ** -40:
        e = acb(arb(0, 1) * r)
        return j0 + e, j1 + e
    if not m.real > 0:
        raise ValueError("the Bessel pair needs a ball right of 0")
    d, e = acb(arb(0, 1) * r), acb(arb(0, 1) * r * r / 2)
    return j0 - j1 * d + e, j1 + (j0 - j1 / m) * d + e


def ht_jn_ball(n: int, z: acb) -> acb:
    """J_n(z), n = 0 or 1, on a real ball (see ht_j01_ball)."""
    return ht_j01_ball(z)[n]


def ht_cyl_j01(z):
    """(J0(z), J1(z)) for a ball or a jet z (the chain rule with J0' = -J1, J1' = J0 - J1/z enclosed on the ball)."""
    if isinstance(z, D1):
        j0, j1 = ht_j01_ball(z.v)
        return D1(j0, -j1 * z.d), D1(j1, (j0 - j1 / z.v) * z.d)
    return ht_j01_ball(z)


# ----------------------------------------------------------------------------- transient conduction: eigenvalues
# Dimensionless temperature theta(r, Fo) of a body at uniform temperature suddenly exposed to convection (Biot number
# Bi = h L/k with L the half-thickness of the wall or the radius r0 of the cylinder or sphere; Fo = alpha t/L^2):
#     theta = sum_n C_n exp(-zeta_n^2 Fo) phi(zeta_n r/L),
#   wall:     zeta tan zeta = Bi,          C = 4 sin zeta/(2 zeta + sin 2 zeta),           phi(u) = cos u
#   cylinder: zeta J1(zeta) = Bi J0(zeta), C = 2 J1(zeta)/(zeta (J0(zeta)^2 + J1(zeta)^2)), phi(u) = J0(u)
#   sphere:   1 - zeta cot zeta = Bi,      C = 4 (sin zeta - zeta cos zeta)/(2 zeta - sin 2 zeta), phi(u) = sin u/u
# (Carslaw and Jaeger, Conduction of Heat in Solids, 2nd ed., sections 3.11, 7.7, 9.4; Incropera et al. section 5.5-5.6.)

HT_GEOMS = ("wall", "cyl", "sph")


def ht_jf(n: int, z: float) -> float:
    return float(acb(z).bessel_j(n).real.mid())


def ht_bessel_zero_float(nu: int, k: int) -> float:
    """j_(nu,k) as a float (a starting guess only); j_(1,0) = 0."""
    return 0.0 if k == 0 else float(mpmath.besseljzero(nu, k))


HT_J0Z = [ht_bessel_zero_float(0, k) for k in range(0, 14)]     # HT_J0Z[k] = j_(0,k), k >= 1 (floats, guesses only)
HT_J1Z = [ht_bessel_zero_float(1, k) for k in range(0, 14)]     # HT_J1Z[k] = j_(1,k), HT_J1Z[0] = 0


def ht_branch(geom: str, n: int) -> tuple[float, float]:
    """The interval that holds the n-th eigenvalue for every Bi > 0 (floats, for the starting guess)."""
    if geom == "cyl":
        return HT_J1Z[n - 1], HT_J0Z[n]
    return (n - 1) * math.pi, n * math.pi


def ht_g_float(geom: str, z: float, Bi: float) -> tuple[float, float]:
    """The eigenvalue equation in its pole-free form and its z-derivative, in floats."""
    if geom == "cyl":
        j0, j1 = ht_jf(0, z), ht_jf(1, z)
        return z * j1 - Bi * j0, z * j0 + Bi * j1
    s, c = math.sin(z), math.cos(z)
    return (1 - Bi) * s - z * c, z * s - Bi * c


HT_GUESS = {}           # the last float root per (geometry, n): a starting guess for the next float search only


def ht_zeta_float(geom: str, Bi: float, n: int) -> float:
    """The n-th eigenvalue in floats (a starting guess only; interval Newton does the proving): Newton steps from
    the last root found on this branch, kept inside the branch; bisection if they do not settle."""
    lo, hi = ht_branch(geom, n)
    a, b = lo + 1e-9 * (1 + lo), hi - 1e-12 * (1 + hi)
    z = HT_GUESS.get((geom, n), (a + b) / 2)
    for _ in range(12):
        g, d = ht_g_float(geom, z, Bi)
        if d == 0:
            break
        w = z - g / d
        if not a < w < b:
            break
        if abs(w - z) <= 1e-14 * (1 + z):
            HT_GUESS[(geom, n)] = w
            return w
        z = w
    ga = ht_g_float(geom, a, Bi)[0]
    for _ in range(50):
        m = (a + b) / 2
        gm = ht_g_float(geom, m, Bi)[0]
        if (gm > 0) == (ga > 0):
            a, ga = m, gm
        else:
            b = m
    HT_GUESS[(geom, n)] = (a + b) / 2
    return (a + b) / 2


def ht_cyl_F(z, Bi):
    j0, j1 = ht_j01_ball(z)
    return z * j1 - Bi * j0


def ht_cyl_Fz(z, Bi):
    j0, j1 = ht_j01_ball(z)
    return z * j0 + Bi * j1


def ht_cyl_Fp(z, Bi):
    return -ht_j01_ball(z)[0]


def ht_sph_F(z, Bi):
    return (1 - Bi) * z.sin() - z * z.cos()


def ht_sph_Fz(z, Bi):
    return z * z.sin() - Bi * z.cos()


def ht_sph_Fp(z, Bi):
    return -z.sin()


def ht_eigenvalue(geom: str, Bi, n: int):
    """zeta_n(Bi), the n-th positive eigenvalue, for a ball or jet Bi > 0.

    wall: nullius.published.eigenvalue (root of zeta sin zeta = Bi cos zeta in ((n-1) pi, (n-1) pi + pi/2)).

    sphere: f(z) = 1 - z cot z has f' = (z - sin z cos z)/sin^2 z > 0 between the poles k pi, runs from 0 (at 0+) to
    +oo on (0, pi) and from -oo to +oo on each (k pi, (k+1) pi), k >= 1. So for Bi > 0 there is exactly one root in
    each ((n-1) pi, n pi), n = 1, 2, ..., and no other positive root. The equation is used in the pole-free form
    (1 - Bi) sin z - z cos z = 0.

    cylinder: f(z) = z J1(z)/J0(z) has f' = z (J0^2 + J1^2)/J0^2 > 0 between the zeros of J0; the positive zeros of
    J0 and J1 interlace, j_(0,1) < j_(1,1) < j_(0,2) < ... (DLMF 10.21.2), so f runs from 0 to +oo on each branch
    (j_(1,n-1), j_(0,n)) (with j_(1,0) = 0) and is negative elsewhere: for Bi > 0 exactly one root per branch and no
    other. The classical enclosures (n - 1/4) pi < j_(0,n) < (n - 1/8) pi and (k + 1/8) pi < j_(1,k) < (k + 1/4) pi
    (Watson, Theory of Bessel Functions, 1944, sections 15.32-15.34) put branch n inside ((n-1) pi, n pi). (Only
    j_(0,n) < n pi and j_(1,k) > k pi are needed; these also follow from Sturm comparison of u'' + (1 + (1/4 -
    nu^2)/x^2) u = 0, u = sqrt(x) J_nu, with u'' + u = 0: consecutive zeros of J0 are less than pi apart and those
    of J1 more than pi apart, and j_(0,1) = 2.40... < pi < j_(1,1) = 3.83....) The equation is used in the pole-free
    form z J1(z) - Bi J0(z) = 0.

    In both cases a root that interval Newton proves (existence and uniqueness in its interval) and that lies in
    ((n-1) pi, n pi) is therefore zeta_n; that check is made here. zeta_n increases with Bi (f increases), so the
    float roots at the two ends of the ball give the starting interval."""
    if geom == "wall":
        return ht_wall_eigenvalue(Bi, n)
    F, Fz, Fp = (ht_cyl_F, ht_cyl_Fz, ht_cyl_Fp) if geom == "cyl" else (ht_sph_F, ht_sph_Fz, ht_sph_Fp)
    br = ht_branch(geom, n)

    def start(B):
        lo, hi = ht_lo_hi(B)
        if not lo > 0:
            raise ValueError("the eigenvalue needs Bi > 0")
        a = ht_zeta_float(geom, lo, n)
        b = ht_zeta_float(geom, hi, n) if hi > lo else a
        pad = 1e-9 * (1 + b) + 0.05 * (b - a)
        return max(a - pad, br[0] + 1e-12), min(b + pad, br[1] - 1e-12)
    z = root(F, Fz, Fp, Bi, start, refine=2)
    zb = ht_ball(z).real
    left, right = arb(n - 1) * arb.pi(), arb(n) * arb.pi()
    if not (zb.lower() > left.upper() and zb.upper() < right.lower()):
        raise ValueError("the root is not proven to lie in its branch")
    return z


def ht_coef_shape(geom: str, z, Bi=None):
    """(C_n, phi at the surface) as functions of the eigenvalue (ball or jet): phi = cos zeta, J0(zeta),
    sin(zeta)/zeta. For the sphere, when Bi is given, C_n is taken in the equivalent form
        C_n = 2 Bi sin(zeta) (zeta^2 + (1 - Bi)^2)/(zeta (zeta^2 - Bi (1 - Bi)))
    (Carslaw and Jaeger, section 9.4): at an eigenvalue zeta cos zeta = (1 - Bi) sin zeta, so sin zeta - zeta cos zeta
    = Bi sin zeta and sin^2 zeta = zeta^2/(zeta^2 + (1 - Bi)^2), 2 zeta - sin 2 zeta = 2 zeta (zeta^2 - Bi (1 - Bi))/
    (zeta^2 + (1 - Bi)^2). Unlike 4 (sin zeta - zeta cos zeta)/(2 zeta - sin 2 zeta), it has no cancellation at
    small zeta (there zeta^2 is about 3 Bi), so its enclosure on a wide ball stays tight."""
    if geom == "wall":
        return 4 * z.sin() / (2 * z + (2 * z).sin()), z.cos()
    if geom == "cyl":
        j0, j1 = ht_cyl_j01(z)
        return 2 * j1 / (z * (j0 * j0 + j1 * j1)), j0
    p = z.sin() / z
    if Bi is None:
        return 4 * (z.sin() - z * z.cos()) / (2 * z - (2 * z).sin()), p
    return 2 * Bi * p * (z * z + (1 - Bi) * (1 - Bi)) / (z * z - Bi * (1 - Bi)), p


def ht_coef(geom: str, z, Bi=None):
    return ht_coef_shape(geom, z, Bi)[0]


def ht_shape(geom: str, z):
    return ht_coef_shape(geom, z)[1]


def ht_rest_constants(geom: str, Fo_max: arb) -> arb:
    """K with: for every eigenvalue zeta >= pi, each term tau = C(zeta) phi(zeta) exp(-zeta^2 Fo) (phi = 1 at the
    centre) and its derivatives in Fo and in Bi are at most K zeta^2 exp(-zeta^2 Fo) in size, for Fo <= Fo_max.

    With |C| <= c, |dC/dzeta| <= c1, |phi| <= 1, |dphi/dzeta| <= 1 and |dzeta/dBi| <= d/zeta:
      |tau| <= c E, |dtau/dFo| = zeta^2 |tau| <= c zeta^2 E,
      |dtau/dBi| <= (d/zeta)(c1 + c + 2 zeta Fo c) E <= (d (c1 + c) + 2 d c Fo) zeta^2 E   (zeta >= 1),
    so K = max(c, d (c1 + c) + 2 d c Fo_max).

    wall: |C| <= 4/(2 zeta - 1) <= 1, |C'| <= (8 zeta + 20)/(2 zeta - 1)^2 <= 2, dzeta/dBi = cos^2 zeta/(zeta +
      sin zeta cos zeta) <= 1/(zeta - 1/2) <= 2/zeta: c = 1, c1 = 2, d = 2.
    sphere: |C| <= 4 (1 + zeta)/(2 zeta - 1) <= 3.2 and |C'| <= 4 (2 zeta^2 + 5 zeta + 4)/(2 zeta - 1)^2 <= 6 (both
      decrease in zeta; values at pi: 3.14 and 5.65), dzeta/dBi = sin^2 zeta/(zeta - sin zeta cos zeta) <= 2/zeta,
      |phi'| = |zeta cos zeta - sin zeta|/zeta^2 <= 1: c = 3.2, c1 = 6, d = 2.
    cylinder: with g = J0^2 + J1^2, g' = -2 J1^2/x and (x^2 g)' = 2 x J0^2 >= 0, so zeta sqrt(g(zeta)) >= c0 =
      pi sqrt(g(pi)) for zeta >= pi (c0 is evaluated here; about 1.31). C = 2 J1/(zeta g): |C| <= 2/(zeta sqrt g) <=
      2/c0. C' = 2 J0 (zeta g - 2 J0 J1)/(zeta^2 g^2): |C'| <= (2 + 4/zeta)/(zeta sqrt g) <= (2 + 4/pi)/c0.
      dzeta/dBi = J0^2/(zeta g) <= 1/zeta. |phi'| = |J1| <= 1: c = 2/c0, c1 = (2 + 4/pi)/c0, d = 1."""
    if geom == "wall":
        c, c1, d = arb(1), arb(2), arb(2)
    elif geom == "sph":
        c, c1, d = arb("3.2"), arb(6), arb(2)
    else:
        p = acb(arb.pi())
        g = (p.bessel_j(0) ** 2 + p.bessel_j(1) ** 2).real
        c0 = ht_down(arb.pi() * arb(g.lower()).sqrt())
        c, c1, d = 2 / c0, (2 + 4 / arb.pi()) / c0, arb(1)
    K = d * (c1 + c) + 2 * d * c * Fo_max
    return ht_up(K.max(c))


def ht_rest(geom: str, Bi, Fo, N: int):
    """A ball (or jet) containing sum_(n > N) of the terms, at the centre or at the surface, with its derivatives.
    For n - 1 = m >= N the eigenvalue lies in [m pi, (m + 1) pi] (ht_eigenvalue), so with K of ht_rest_constants
    each term and each derivative is at most K (m + 1)^2 pi^2 exp(-m^2 pi^2 Fo) <= 4 pi^2 K m^2 q^m,
    q = exp(-N pi^2 Fo_min) (m^2 >= N m), and sum_(m >= N) m^2 q^m <= 2 N^2 q^N/(1 - q)^3
    (m <= N (1 + k) for m = N + k; sum (1 + k)^2 q^k = (1 + q)/(1 - q)^3)."""
    Fb = ht_ball(Fo).real
    if not Fb.lower() > 0:
        raise ValueError("the rest of the series needs Fo > 0")
    q = ht_up((-N * arb.pi() ** 2 * arb(Fb.lower())).exp())
    K = ht_rest_constants(geom, arb(Fb.upper()))
    T = ht_up(K * 4 * arb.pi() ** 2 * 2 * N * N * q ** N / (1 - q) ** 3)
    val = acb(arb(0, 1) * T)
    if isinstance(Bi, D1) or isinstance(Fo, D1):
        dBi = ht_ball(Bi.d).abs_upper() if isinstance(Bi, D1) else arb(0)
        dFo = ht_ball(Fo.d).abs_upper() if isinstance(Fo, D1) else arb(0)
        return D1(val, acb(arb(0, 1) * T * (arb(dBi) + arb(dFo))))
    return val


def ht_series(geom: str, Bi, Fo, N: int):
    """(theta_1 at the centre, the rest R at the centre, theta_1 at the surface, the rest at the surface): the
    first term and the enclosed sum of all the others, the eigenvalues computed once."""
    Rc, Rs = ht_rest(geom, Bi, Fo, N), ht_rest(geom, Bi, Fo, N)
    first = None
    for n in range(1, N + 1):
        z = ht_eigenvalue(geom, Bi, n)
        c, p = ht_coef_shape(geom, z, Bi)
        t = c * (-(z * z) * Fo).exp()
        if n == 1:
            first = (t, t * p)
        else:
            Rc, Rs = t + Rc, t * p + Rs
    return first[0], Rc, first[1], Rs


def ht_ratios(geom: str, Bi, Fo, N: int):
    """(phi_1, a_c, a_s, b): with theta_1 = C_1 exp(-zeta_1^2 Fo) phi_1 divided out,
        a_c = R/theta_1 at the centre = sum_(n >= 2) (C_n/C_1) e_n,   e_n = exp(-(zeta_n^2 - zeta_1^2) Fo),
        a_s = R/theta_1 at the surface = sum_(n >= 2) (C_n phi_n)/(C_1 phi_1) e_n,
        b = (R_c - R_s)/(C_1 exp(-zeta_1^2 Fo)) = sum_(n >= 2) (C_n/C_1)(1 - phi_n) e_n,
    the terms n > N entering through ht_rest times exp(zeta_1^2 Fo)/C_1 (each of the two rests lies in +-T, so
    their difference lies in +-2T). Dividing the common factor out analytically keeps the enclosures tight on wide
    boxes of Fo."""
    z1 = ht_eigenvalue(geom, Bi, 1)
    c1, p1 = ht_coef_shape(geom, z1, Bi)
    grow = (z1 * z1 * Fo).exp() / c1
    rest = ht_rest(geom, Bi, Fo, N) * grow
    ac, as_, b = rest, rest / p1, rest * 2
    for n in range(2, N + 1):
        z = ht_eigenvalue(geom, Bi, n)
        c, p = ht_coef_shape(geom, z, Bi)
        t = c / c1 * (-(z * z - z1 * z1) * Fo).exp()
        ac, as_, b = t + ac, t * p / p1 + as_, t * (1 - p) + b
    return p1, ac, as_, b


def ht_theta(geom: str, x: int, N: int = 8):
    """theta at the centre (x = 0) or the surface (x = 1): env {'Bi', 'Fo'} -> ball or jet."""
    def f(env):
        s = ht_series(geom, env["Bi"], env["Fo"], N)
        return s[2 * x] + s[2 * x + 1]
    return f


HT_TERMS = 5            # for Fo >= 0.2 the rest after five terms is below 1e-15
HT_LEAD = {"wall": "4", "cyl": "2", "sph": "4"}     # the leading number of C_1 as printed (see the table above)


def ht_one_term_error(geom: str, x: int, N: int = HT_TERMS, lead: str | None = None):
    """A callable for prove_ratio(error=...): h = theta_1/theta - 1 at the centre (x = 0) or the surface (x = 1),
    inputs Bi and Fo, written as -a/(1 + a) with a = (theta - theta_1)/theta_1 (ht_ratios) so that nothing large
    cancels. lead: the leading number of C_1 used in the one-term form (default: as printed, HT_LEAD); with
    another value k the form tested is (k/k0) theta_1 and h = (k/k0 - 1 - a)/(1 + a) (for the spoiled test)."""
    scale = None if lead is None or lead == HT_LEAD[geom] else ht_n(lead) / ht_n(HT_LEAD[geom])

    def h(env):
        a = ht_ratios(geom, env["Bi"], env["Fo"], N)[1 + x]
        if scale is None:
            return -a / (1 + a)
        return (scale - 1 - a) / (1 + a)
    return h


def ht_one_term_abs_error(geom: str, x: int, N: int = HT_TERMS):
    """theta_1 - theta = -R: the error of the one-term form as a difference of dimensionless temperatures (a share
    of the starting temperature difference), for prove_ratio(error=...)."""
    def h(env):
        return -ht_series(geom, env["Bi"], env["Fo"], N)[2 * x + 1]
    return h


def ht_first_term_floor(geom: str, x: int, Bi_min: float, Bi_max: float) -> arb:
    """A proven lower bound of C_1 phi_1 (phi_1 = 1 at the centre, phi(zeta_1) at the surface) over
    Bi in [Bi_min, Bi_max]: the range is cut into pieces on a log scale, each piece halved until its enclosure is
    positive and narrow, and the least lower end of the enclosures is returned."""
    todo = [(arb(repr(Bi_min)).log(), arb(repr(Bi_max)).log())]
    best, count = None, 0
    while todo:
        lo, hi = todo.pop()
        count += 1
        if count > 200000:
            raise ValueError("the first term is not proven positive")
        try:
            B = acb(lo.union(hi).exp())
            z = ht_eigenvalue(geom, B, 1)
            v = acb(ht_coef(geom, z, B) * (ht_shape(geom, z) if x else 1)).real
            ok = v.is_finite() and v.lower() > 0 and v.upper() < 2 * v.lower()
        except (ValueError, ZeroDivisionError):
            ok = False
        if not ok:
            m = arb(((lo + hi) / 2).mid())
            todo += [(lo, m), (m, hi)]
            continue
        v = arb(v.lower())
        best = v if best is None else best.min(v)
    return best


def ht_tail_ratio(geom: str, F1: float, x: int, Bi_min: float, Bi_max: float) -> arb:
    """T with |R/theta_1| <= T for every Fo >= F1 and Bi in [Bi_min, Bi_max], at the centre or the surface.
    R/theta_1 = sum_(n >= 2) (C_n phi_n)/(C_1 phi_1) exp(-(zeta_n^2 - zeta_1^2) Fo). |C_n phi_n| <= c for n >= 2
    (zeta_n >= pi; c of ht_rest_constants: 1, 2/c0 <= 1.6, 3.2), C_1 phi_1 >= the floor of ht_first_term_floor,
    zeta_1 <= zeta_1(Bi_max) < pi and zeta_2 >= zeta_2(Bi_min) (the eigenvalues increase with Bi), and for
    m = n - 1 >= 2: zeta_n^2 - zeta_1^2 >= (m^2 - 1) pi^2 >= 3 pi^2 (m - 1). So
    T = c [exp(-(zeta_2(Bi_min)^2 - zeta_1(Bi_max)^2) F1) + s/(1 - s)]/floor, s = exp(-3 pi^2 F1)."""
    c = {"wall": arb(1), "cyl": arb("1.6"), "sph": arb("3.2")}[geom]
    if geom == "cyl":
        p = acb(arb.pi())
        g = (p.bessel_j(0) ** 2 + p.bessel_j(1) ** 2).real
        if not 2 / (arb.pi() * g.sqrt()) < c:
            raise ValueError("the cylinder coefficient bound is not confirmed")
    z1 = ht_up(ht_eigenvalue(geom, acb(arb(repr(Bi_max))), 1))
    z2 = ht_down(ht_eigenvalue(geom, acb(arb(repr(Bi_min))), 2))
    F = arb(repr(F1))
    s = ht_up((-3 * arb.pi() ** 2 * F).exp())
    floor = ht_first_term_floor(geom, x, Bi_min, Bi_max)
    return ht_up(c * ((-(z2 * z2 - z1 * z1) * F).exp() + s / (1 - s)) / floor)


def ht_one_term_tail_lemma(geom: str, F1: float, x: int, Bi_min: float, Bi_max: float) -> dict:
    """For Fo >= F1 and Bi in [Bi_min, Bi_max], with T of ht_tail_ratio:
    |theta_1/theta - 1| = |R/theta_1|/|1 + R/theta_1| <= T/(1 - T); and |theta_1 - theta| = |R| <= T theta_1 <=
    T (theta + |R|) <= T (1 + |R|) (0 < theta <= 1: the maximum principle), so |R| <= T/(1 - T) too."""
    T = ht_tail_ratio(geom, F1, x, Bi_min, Bi_max)
    if not T < 1:
        raise ValueError("F1 is too small for the tail lemma")
    b = float((T / (1 - T)).upper())
    return {"range": f"Fo >= {F1:g}, Bi in [{Bi_min:g}, {Bi_max:g}]", "bound": b, "abs_bound": b}


# ----------------------------------------------------------------------------- lumped capacitance: the spread

def ht_spread(geom: str, N: int = 6):
    """A callable for prove_ratio(error=...): s = (theta_c - theta_s)/theta_c = 1 - theta_s/theta_c, the difference
    between the centre and surface temperatures (both measured from the surroundings) as a share of the centre one.
    With the common factor C_1 exp(-zeta_1^2 Fo) divided out (ht_ratios): s = (1 - phi_1 + b)/(1 + a_c)."""
    def h(env):
        p1, ac, _, b = ht_ratios(geom, env["Bi"], env["Fo"], N)
        return (1 - p1 + b) / (1 + ac)
    return h


def ht_spread_limit(geom: str, Bi: float) -> arb:
    """1 - phi(zeta_1(Bi)): the limit of the spread as Fo -> oo (the one-term regime)."""
    z1 = ht_eigenvalue(geom, acb(arb(repr(Bi))), 1)
    return (1 - ht_shape(geom, z1)).real


def ht_spread_small_bi_lemma(geom: str, Bi_min: float) -> dict:
    """For every Fo > 0 and 0 < Bi <= Bi_min: 0 <= 1 - theta_s/theta_c <= 1 - phi(zeta_1(Bi_min))^2.

    Proof. Let psi(r) = phi(zeta_1 r) > 0 be the first eigenfunction (Laplacian psi = -zeta_1^2 psi, the same
    convection condition as theta) and w = theta exp(zeta_1^2 Fo)/psi. Then w_t = Laplacian w + 2 (grad psi/psi) .
    grad w inside and dw/dn = 0 on the surface, so by the maximum principle w stays between the least and the
    largest of its starting values 1/psi: 1 <= w <= 1/phi(zeta_1) (psi falls from 1 at the centre to phi(zeta_1)
    at the surface). Hence theta_s exp(zeta_1^2 Fo) = w_s phi(zeta_1) >= phi(zeta_1) and theta_c exp(zeta_1^2 Fo)
    = w_c <= 1/phi(zeta_1): theta_s/theta_c >= phi(zeta_1)^2. zeta_1 increases with Bi and phi (cos, J0, sin u/u)
    decreases on (0, zeta_1], so the bound is largest at Bi_min."""
    z1 = ht_eigenvalue(geom, acb(arb(repr(Bi_min))), 1)
    p = ht_shape(geom, z1).real
    return {"range": f"all Fo > 0, 0 < Bi <= {Bi_min:g}", "bound": float((1 - p * p).upper())}


def ht_spread_small_fo_lemma(geom: str, T: float, Bi_max: float, N: int = 8) -> dict:
    """For 0 < Fo <= T and 0 < Bi <= Bi_max: 0 <= 1 - theta_s/theta_c <= 1 - theta_s(Fo = T, Bi = Bi_max).

    Proof. 0 < theta <= 1 (maximum principle), so 1 - theta_s/theta_c <= 1 - theta_s (theta_c <= 1). theta does not
    rise with time: theta(., Fo + h) and theta(., Fo) solve the same problem from the starting values theta(., h) <=
    1 = theta(., 0), and the comparison principle keeps the order. theta does not rise with Bi either: for
    Bi' > Bi the difference v = theta_Bi - theta_Bi' solves the heat equation with v = 0 at the start and
    dv/dn + Bi v = (Bi' - Bi) theta_Bi' >= 0 on the surface, so v >= 0. So theta_s(Fo, Bi) >= theta_s(T, Bi_max),
    which is evaluated here by the series (N terms and the bounded rest)."""
    env = {"Bi": acb(arb(repr(Bi_max))), "Fo": acb(arb(repr(T)))}
    v = 1 - ht_theta(geom, 1, N)(env)
    return {"range": f"0 < Fo <= {T:g}, 0 < Bi <= {Bi_max:g}", "bound": float(acb(v).real.upper())}


def ht_spread_large_fo_lemma(geom: str, F1: float, Bi_min: float, Bi_max: float) -> dict:
    """For Fo >= F1 and Bi in [Bi_min, Bi_max]: 1 - theta_s/theta_c <= 1 - phi(zeta_1(Bi_max)) (1 - T_s)/(1 + T_c).
    theta_s/theta_c = phi(zeta_1) (1 + a_s)/(1 + a_c) with a = R/theta_1 at the surface and the centre,
    |a_s| <= T_s, |a_c| <= T_c (ht_tail_ratio), and phi(zeta_1(Bi)) >= phi(zeta_1(Bi_max))."""
    Ts, Tc = ht_tail_ratio(geom, F1, 1, Bi_min, Bi_max), ht_tail_ratio(geom, F1, 0, Bi_min, Bi_max)
    z1 = ht_eigenvalue(geom, acb(arb(repr(Bi_max))), 1)
    p = ht_shape(geom, z1).real
    return {"range": f"Fo >= {F1:g}, Bi in [{Bi_min:g}, {Bi_max:g}]",
            "bound": float((1 - p * (1 - Ts) / (1 + Tc)).upper())}


# ----------------------------------------------------------------------------- annular fin (Schmidt)

def ht_iv_ball(nu: int, z: acb) -> acb:
    """I_nu(x), nu = 0 or 1, on a real ball right of 0: increasing there (a power series with positive
    coefficients), so its two end values enclose it."""
    if not (z.imag.is_zero() and z.real > 0):
        raise ValueError("I_nu here needs a real ball right of 0")
    return _mono(lambda w: w.bessel_i(nu), z)


def ht_kv_ball(nu: int, z: acb) -> acb:
    """K_nu(x), nu = 0 or 1, on a real ball right of 0: decreasing there (K_nu(x) = int_0^oo exp(-x cosh t)
    cosh(nu t) dt), so its two end values enclose it. Arb may compute K from the difference of two I functions,
    which loses about 2x/ln 2 bits at argument x; the working precision is raised by that much for the call (the
    result is a rigorous ball at any precision)."""
    if not (z.imag.is_zero() and z.real > 0):
        raise ValueError("K_nu here needs a real ball right of 0")
    old = ctx.prec
    ctx.prec = old + int(3 * float(z.real.upper())) + 32
    try:
        return _mono(lambda w: w.bessel_k(nu), z)
    finally:
        ctx.prec = old


def ht_fin_values(x: acb, scaled: bool) -> dict:
    """At an exact point x > 0: the combinations of modified Bessel functions used for the annular fin and their
    derivatives, from one evaluation of I0, I1, K0, K1. Plain (scaled = False) or exponentially scaled:
      M = x K1 [sM = x e^x K1],  L = I1/x [sL = e^-x I1/x],
      P1 = I1/(x^2 K1) = L/M [sP1 = e^(-2x) P1],  P = I0/(x K1) [sP = e^(-2x) P],  Q = x^2 K1/I1 = M/L
      [sQ = e^(2x) Q],  kappa = K0/K1,  S = x kappa,
    and, from I0' = I1, I1' = I0 - I1/x, K0' = -K1, K1' = -K0 - K1/x and the Wronskian I0 K1 + I1 K0 = 1/x
    (DLMF 10.28.2):
      P1' = (1/M^2 - 2 P1)/x [sP1' = (1/sM^2 - 2 sP1)/x - 2 sP1],  P' = x P1 + P kappa [sP' = x sP1 + sP (kappa - 2)],
      Q' = (2 Q - 1/L^2)/x [sQ' = (2 sQ - 1/sL^2)/x + 2 sQ],  kappa' = kappa^2 + kappa/x - 1,
      S' = 2 kappa + x (kappa^2 - 1)."""
    i0, i1 = ht_iv_ball(0, x), ht_iv_ball(1, x)
    k0, k1 = ht_kv_ball(0, x), ht_kv_ball(1, x)
    e = x.exp() if scaled else acb(1)
    M, L = x * e * k1, i1 / (e * x)
    P1, P, Q, k = L / M, i0 / (e * M), M / L, k0 / k1
    c = 2 if scaled else 0
    return {"M": M, "L": L, "P1": P1, "P": P, "Q": Q, "kappa": k, "S": x * k, "K0": k0, "K1": k1,
            "dP1": (1 / (M * M) - 2 * P1) / x - c * P1, "dP": x * P1 + P * (k - c),
            "dQ": (2 * Q - 1 / (L * L)) / x + c * Q, "dS": 2 * k + x * (k * k - 1)}


def ht_fin_pack(z, scaled: bool, keys=("P1", "P", "Q", "S")) -> dict:
    """P1, P, Q, S (plain or scaled, see ht_fin_values) on a real ball or jet z > 0, each as a ball or jet.
    With I0 > I1 > I2 > 0 and K1 > K0 > 0 on x > 0:
      plain:  M = x K1 falls ((x K1)' = -x K0) and L = I1/x rises ((I1/x)' = I2/x), so P1 = L/M and P = I0/M rise
              and Q = M/L falls;
      scaled: sM = x e^x K1 rises ((x e^x K1)' = x e^x (K1 - K0)), sL = e^-x I1/x falls ((e^-x I1/x)' =
              e^-x (I2 - I1)/x) and e^-x I0 falls, so sP1 = sL/sM and sP = e^-x I0/sM fall and sQ = sM/sL rises.
    So M, L, P1, P, Q on a ball are enclosed by their values at its two ends (K0 and K1, which fall, likewise);
    kappa = K0/K1 and S = x kappa by the mean-value form f(m) + f'(ball)(ball - m) about the midpoint m, f' from
    the end-value enclosures of K0 and K1. The derivatives on the ball are the formulas of ht_fin_values evaluated
    on these enclosures."""
    Z = ht_ball(z)
    if not (Z.imag.is_zero() and Z.real > 0):
        raise ValueError("the fin functions need a real ball right of 0")
    if Z.real.is_exact():
        v = ht_fin_values(Z, scaled)
    else:
        lo, hi = ht_fin_values(acb(Z.real.lower()), scaled), ht_fin_values(acb(Z.real.upper()), scaled)
        v = {key: acb(lo[key].real.union(hi[key].real)) for key in ("M", "L", "P1", "P", "Q", "K0", "K1")}
        c = 2 if scaled else 0
        if "S" in keys or "P" in keys:
            m = acb(Z.real.mid())
            vm = ht_fin_values(m, scaled)
            k = v["K0"] / v["K1"]                                 # a plain enclosure of kappa on the ball
            kap = vm["kappa"] + (k * k + k / Z - 1) * (Z - m)     # the mean-value enclosure of kappa
            v["S"] = vm["S"] + (2 * k + Z * (k * k - 1)) * (Z - m)
            v["dS"] = 2 * kap + Z * (kap * kap - 1)
            v["dP"] = Z * v["P1"] + v["P"] * (kap - c)
        v["dP1"] = (1 / (v["M"] * v["M"]) - 2 * v["P1"]) / Z - c * v["P1"]
        v["dQ"] = (2 * v["Q"] - 1 / (v["L"] * v["L"])) / Z + c * v["Q"]
    if isinstance(z, D1):
        return {key: D1(v[key], v["d" + key] * z.d) for key in keys}
    return {key: v[key] for key in keys}


def ht_annular_eta(rho, w, scaled=None):
    """The efficiency of an annular fin of uniform thickness with an insulated tip (the exact solution of the
    one-dimensional fin equation; Incropera et al., section 3.6.4; Kraus, Aziz and Welty, Extended Surface Heat Transfer):
        eta = 2/(u (rho^2 - 1)) [K1(u) I1(u rho) - I1(u) K1(u rho)]/[I0(u) K1(u rho) + K0(u) I1(u rho)],
    rho = R/r (tip radius over base radius), u = m r, m = sqrt(2 h/(k t)); here the second input is
    w = m (R - r) = u (rho - 1). rho and w: balls or jets, rho > 1, w > 0. Dividing numerator and denominator by
    K1(a) I1(b) (a = u, b = u rho = a + w) and collecting the powers of u, the same number is
        eta = 2 (rho^2 - P1(a) Q(b))/((rho^2 - 1)(P(a) Q(b) + rho^2 S(a)))
            = 2 (rho^2 - sP1(a) sQ(b) E)/((rho^2 - 1)(sP(a) sQ(b) E + rho^2 S(a))),   E = exp(-2 w),
    P1 = I1/(x^2 K1), P = I0/(x K1), Q = x^2 K1/I1, S = x K0/K1 and sP1 = e^(-2x) P1, sP = e^(-2x) P,
    sQ = e^(2x) Q (ht_fin_pack). Both forms are the same number; the first gives the tighter enclosure on a wide
    box when the arguments are small (large rho), the second when they are large (rho near 1), and the choice
    (scaled: by default the second when the midpoint of rho is below 2) affects only the width of the enclosure."""
    u = w / (rho - 1)
    a, b = u, u * rho
    r2 = rho * rho
    if scaled is None:
        scaled = float(ht_ball(rho).real.mid()) < 2.0
    A, q = ht_fin_pack(a, scaled), ht_fin_pack(b, scaled, ("Q",))["Q"]
    if scaled:
        q = q * (-2 * w).exp()
    return 2 * (r2 - A["P1"] * q) / ((r2 - 1) * (A["P"] * q + r2 * A["S"]))


HT_SCHMIDT = ("0.35",)


def ht_schmidt_eta(rho, w, coefs=HT_SCHMIDT):
    """Schmidt (1949): eta ~ tanh(m r phi)/(m r phi), phi = (R/r - 1)(1 + 0.35 ln(R/r)); m r phi =
    w (1 + 0.35 ln rho)."""
    x = w * (1 + ht_n(coefs[0]) * rho.log())
    return x.tanh() / x


def ht_eta_float(rho: float, w: float) -> float:
    return float(acb(ht_annular_eta(acb(rho), acb(w))).real.mid())


HT_SCHMIDT_CAP = ("1.96", "0.35")


def ht_schmidt_cap(rho, cap=HT_SCHMIDT_CAP):
    """w_cap(rho) = 1.96/(1 + 0.35 ln rho): a curve in the (rho, w) plane that lies just beyond the line of exact
    efficiency 0.5 (ht_schmidt_cap_check proves 0.44 <= eta_exact(rho, w_cap(rho)) <= 0.5 on the range used)."""
    return ht_n(cap[0]) / (1 + ht_n(cap[1]) * rho.log())


def ht_schmidt_cap_error(env):
    """eta_exact(rho, w_cap(rho)) - 0.47, for prove_ratio(error=...) with bound 0.03: then the exact efficiency on
    the cap curve lies in [0.44, 0.5]. The exact efficiency falls strictly as w = m (R - r) rises at fixed rho: it
    is the surface mean of the excess temperature theta, theta'' + theta'/x = m^2 theta, theta = 1 at the base, no
    flux at the tip; for m2 > m1 the difference D = theta_1 - theta_2 satisfies D'' + D'/x - m1^2 D =
    -(m2^2 - m1^2) theta_2 < 0 with D = 0 at the base and D' = 0 at the tip, so D >= 0 (a negative minimum is
    impossible) and D is not identically 0: its mean is positive. Hence every fin with efficiency at least 0.5 has
    w <= w_cap(rho): the set s = w/w_cap(rho) <= 1 contains all of them."""
    rho = env["rho"]
    return ht_annular_eta(rho, ht_schmidt_cap(rho)) - ht_n("0.47")


def ht_schmidt_abs_error(coefs=HT_SCHMIDT):
    """eta_Schmidt - eta_exact (the absolute error of the efficiency) at radius ratio env['rho'] and
    w = env['s'] w_cap(rho), 0 < s <= 1, for prove_ratio(error=...). With the printed 0.35 the argument of
    Schmidt's tanh is w (1 + 0.35 ln rho) = 1.96 s exactly, and is entered that way (no dependence on rho)."""
    def h(env):
        rho, s = env["rho"], env["s"]
        w = s * ht_schmidt_cap(rho)
        if coefs[0] == HT_SCHMIDT_CAP[1]:
            x = ht_n(HT_SCHMIDT_CAP[0]) * s
            return x.tanh() / x - ht_annular_eta(rho, w)
        return ht_schmidt_eta(rho, w, coefs) - ht_annular_eta(rho, w)
    return h


def ht_schmidt_small_w_lemma(rho_min: str, rho_max: str, s_min: str, coefs=HT_SCHMIDT) -> dict:
    """For rho in [rho_min, rho_max] and 0 < w <= w0 = s_min w_cap(rho_min): |eta_Schmidt - eta_exact| <=
    max(x0^2/3, w0^2 max(rho_min^2/(2 (rho_min - 1)), rho_max^2/(2 (rho_max - 1)))), x0 = w0 (1 + 0.35 ln rho_max).

    Proof. Both efficiencies lie in (0, 1], so the difference is at most the larger of 1 - eta_Schmidt and
    1 - eta_exact. 1 - tanh(x)/x <= x^2/3 (tanh x >= x - x^3/3). For the exact one, with r the radius, r1 the base,
    r2 the tip: v = 1 - theta satisfies v'' + v'/r = -m^2 theta >= -m^2; G = m^2 g with g = (r2^2/2) ln(r/r1) -
    (r^2 - r1^2)/4 satisfies G'' + G'/r = -m^2, G(r1) = 0, G'(r2) = 0; D = G - v has (r D')' <= 0 and r D' = 0 at
    r2, so D' >= 0 and D >= D(r1) = 0. Hence 1 - theta <= m^2 g <= m^2 (r2^2/2) ln rho and, taking the surface
    mean, 1 - eta_exact <= (m r2)^2 ln(rho)/2 = w^2 rho^2 ln(rho)/(2 (rho - 1)^2) <= w^2 rho^2/(2 (rho - 1))
    (ln rho <= rho - 1); rho^2/(rho - 1) = rho + 1 + 1/(rho - 1) is convex, so on the range it is largest at an
    end. w_cap falls as rho rises, so w <= s_min w_cap(rho) <= w0."""
    lo, hi = arb(rho_min), arb(rho_max)
    w0 = arb(s_min) * ht_schmidt_cap(acb(lo)).real
    x0 = w0 * (1 + arb(coefs[0]) * hi.log())
    g = (lo * lo / (2 * (lo - 1))).max(hi * hi / (2 * (hi - 1)))
    b = (x0 * x0 / 3).max(w0 * w0 * g)
    return {"range": f"rho in [{rho_min}, {rho_max}], 0 < s <= {s_min}", "bound": float(b.upper())}


# ----------------------------------------------------------------------------- corrected fin length (Harper-Brown)

def ht_tip_exact(env):
    """A straight fin of uniform cross-section with a convecting tip (the same h as on the sides), one-dimensional
    solution: heat rate q = M (sinh mL + (h/mk) cosh mL)/(cosh mL + (h/mk) sinh mL) (Incropera et al., Table 3.4,
    case A). For a rectangular fin of thickness t, m = sqrt(2h/(kt)) and h/(mk) = sqrt(ht/(2k)) = e; for a pin fin
    of diameter D, m = sqrt(4h/(kD)) and h/(mk) = sqrt(hD/(4k)) = e. With u = mL:
    q/M = (tanh u + e)/(1 + e tanh u). Inputs: env['u'] = mL and env['b'] = ht/k (rectangular) or hD/(2k) (pin),
    e = sqrt(b/2)."""
    u, e = env["u"], (env["b"] / 2).sqrt()
    return (u.tanh() + e) / (1 + e * u.tanh())


HT_TIP_HALF = "0.5"


def ht_tip_corrected_with(half: str = HT_TIP_HALF):
    """The corrected-length form: q/M = tanh(m Lc), Lc = L + t/2 (rectangular) or L + D/4 (pin): m t/2 = m D/4 = e,
    so q/M = tanh(u + e). half: the printed 1/2 of 't/2' (Lc = L + half t, q/M = tanh(u + 2 half e))."""
    def f(env):
        u, e = env["u"], (env["b"] / 2).sqrt()
        return (u + 2 * ht_n(half) * e).tanh()
    return f


ht_tip_corrected = ht_tip_corrected_with()


def ht_tip_lemma(b_max: str) -> dict:
    """For every u = mL >= 0 and 0 < b <= b_max the relative error of the corrected-length heat rate satisfies
    0 < 1 - tanh(u + e)/[(tanh u + e)/(1 + e tanh u)] <= 1 - tanh(e_max)/e_max, e = sqrt(b/2).

    Proof. (tanh u + e)/(1 + e tanh u) = tanh(u + a) with a = atanh e > e, and tanh A - tanh B =
    sinh(A - B)/(cosh A cosh B), so the error is sinh(a - e)/(cosh(u + e) sinh(u + a)): positive, and falling as u
    rises. At u = 0 it is 1 - tanh(e)/e, which rises with e ((tanh e/e)' = (e - sinh e cosh e)/(e^2 cosh^2 e) < 0)."""
    e = (arb(b_max) / 2).sqrt()
    v = 1 - e.tanh() / e
    return {"range": f"all mL >= 0, 0 < b <= {b_max}", "bound": float(v.upper()), "at_least": float(v.lower())}


# ----------------------------------------------------------------------------- one-phase Stefan problem

def ht_stefan_F(z, S):
    return z * (z * z).exp() * z.erf() - S / arb.pi().sqrt()


def ht_stefan_Fz(z, S):
    return (1 + 2 * z * z) * (z * z).exp() * z.erf() + 2 * z / arb.pi().sqrt()


def ht_stefan_Fp(z, S):
    return acb(-1 / arb.pi().sqrt())


def ht_stefan_float(S: float) -> float:
    a, b = 0.0, 10.0
    for _ in range(70):
        m = (a + b) / 2
        if m * math.exp(min(m * m, 700.0)) * math.erf(m) * math.sqrt(math.pi) < S:
            a = m
        else:
            b = m
    return (a + b) / 2


def ht_stefan_start(P):
    lo, hi = ht_lo_hi(P)
    a, b = ht_stefan_float(lo), ht_stefan_float(hi)
    pad = 1e-9 * (1 + b) + 0.05 * (b - a)
    return max(a - pad, 0.5 * a), b + pad


def ht_stefan_lambda(env):
    """lambda(Ste): the root of lambda exp(lambda^2) erf(lambda) = Ste/sqrt(pi) (Neumann's solution of the
    one-phase Stefan problem, front at 2 lambda sqrt(alpha t); the left side increases from 0, so the root is
    unique), by interval Newton. env['S'] = Ste = c dT/L."""
    return root(ht_stefan_F, ht_stefan_Fz, ht_stefan_Fp, env["S"], ht_stefan_start)


HT_STEFAN_QS = ("2",)


def ht_stefan_quasi_steady_with(coefs=HT_STEFAN_QS):
    """The quasi-steady (quasi-stationary) front, Stefan's own solution: X = sqrt(2 k dT t/(rho L)), i.e.
    lambda ~ sqrt(Ste/2) (the temperature in the new phase taken as the steady straight line; the sensible heat
    neglected). coefs: the printed 2."""
    def f(env):
        return (env["S"] / ht_n(coefs[0])).sqrt()
    return f


ht_stefan_quasi_steady = ht_stefan_quasi_steady_with()


def ht_stefan_small_lemma(S_min: str) -> dict:
    """For 0 < Ste <= S_min: 0 <= sqrt(Ste/2)/lambda - 1 <= exp(lambda_m^2/2) - 1, lambda_m = lambda(S_min).

    Proof. With y = lambda^2, Ste = sqrt(pi) lambda exp(y) erf(lambda). (i) erf(lambda) <= 2 lambda/sqrt(pi)
    (the integrand exp(-t^2) is at most 1), so Ste <= 2 y exp(y) and sqrt(Ste/2)/lambda <= exp(y/2).
    (ii) erf(lambda) >= (2/sqrt(pi))(lambda - lambda^3/3) (exp(-t^2) >= 1 - t^2) and exp(y) >= 1 + y, so
    Ste >= 2 y (1 + y)(1 - y/3) = 2 y (1 + 2y/3 - y^2/3) >= 2 y for y <= 2: the ratio is at least 1.
    (iii) lambda exp(lambda^2) erf(lambda) increases with lambda, so lambda increases with Ste and y <= lambda_m^2
    (checked here to be at most 2)."""
    lm = ht_stefan_lambda({"S": acb(arb(S_min))}).real
    y = ht_up(lm * lm)
    if not y < 2:
        raise ValueError("S_min is too large for the small-Stefan lemma")
    return {"range": f"0 < Ste <= {S_min}", "bound": float(((y / 2).exp() - 1).upper())}


# ====================================================================================================================
# Section `mech`: Pendulum period, ellipse perimeter, column effective-length factors
# ====================================================================================================================

"""Batch 4, area mech: exact references, approximations and lemmas for mechanics, geometry and structural formulas.

Three families, every top-level name carrying the prefix me_ / ME_:

1. The period of a simple pendulum against its amplitude theta0. Exact: T/T0 = (2/pi) K(m), m = sin^2(theta0/2),
   K the complete elliptic integral of the first kind (parameter m), enclosed by nullius.published2a.ellip_k
   (Gauss 2F1, monotone in m, with its derivative). Approximations: the small-angle period T0, Bernoulli's
   T0 (1 + theta0^2/16), Kidd-Fogg, Molina, Lima-Arun, Ganley, the arithmetic-geometric-mean iterates of
   Carvalhaes and Suppes, and Lima's 2008 weighted formula. The input is the amplitude in DEGREES (env['d']), so
   that the ends of the quoted ranges (96.11 degrees and so on) are exact decimals.
2. The perimeter of an ellipse with semi-axes a >= b. Exact: P/a = 4 E(m), m = 1 - (b/a)^2, E the complete elliptic
   integral of the second kind, enclosed by nullius.published2a.ellip_e. The input is x = b/a in (0, 1].
3. The effective-length factor K of a framed column (the alignment charts). Exact: the root of the transcendental
   chart equations (Dumonteil 1992, Eqs. 2 and 7), enclosed by interval Newton (nullius.certify.root). The inputs
   are a = G_A/(1 + G_A) and b = G_B/(1 + G_B) in [0, 1] (0: fully fixed end, 1: hinged end), so that the whole
   range 0 <= G <= infinity is a closed square; near the corner G_A, G_B -> infinity of the sway case a second
   chart in p = 1/G_A, r = 1/G_B is used.

mpmath / math floats are used for starting guesses of the interval Newton method only, never in a proof."""

def me_n(s) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(str(s)))


def me_ball(z) -> acb:
    return z.v if isinstance(z, D1) else acb(z)


def me_pi() -> acb:
    return acb(arb.pi())


def me_hull(lo, hi) -> acb:
    """The real ball spanning two real balls."""
    return acb(acb(lo).real.union(acb(hi).real))


def me_lo(z) -> arb:
    return arb(acb(z).real.lower())


def me_hi(z) -> arb:
    return arb(acb(z).real.upper())


# ----------------------------------------------------------------------------- removable singularities

def me_sinc(z):
    """sin z / z. On a jet or a ball right of 0: as written. On a real ball that reaches 0 (the small-angle lemma):
    the alternating series sin z / z = 1 - z^2/6 + z^4/120 - ..., whose terms decrease for |z| <= 1, gives
    1 - Z^2/6 <= sin z / z <= 1 for |z| <= Z <= 1."""
    if isinstance(z, D1):
        return z.sin() / z
    z = acb(z)
    if z.real > 0:
        return z.sin() / z
    Z = arb(abs(z.real).upper())
    if not Z <= 1:
        raise ValueError("sin z / z near 0 is enclosed here only for |z| <= 1")
    return me_hull(1 - Z * Z / 6, 1)


def me_logratio(a):
    """L(a) = -ln a / (1 - a) for 0 < a < 1 (L -> 1 as a -> 1). On a jet or a ball left of 1: as written. On a real
    ball that reaches 1: with u = 1 - a, L = -ln(1 - u)/u = 1 + u/2 + u^2/3 + ..., so 1 <= L <= 1/(1 - u) = 1/a."""
    if isinstance(a, D1):
        return -a.log() / (1 - a)
    a = acb(a)
    if (1 - a).real > 0:
        return -a.log() / (1 - a)
    if not a.real > 0:
        raise ValueError("-ln a/(1 - a) needs a > 0")
    return me_hull(1, 1 / me_lo(a))


def me_rpow(x, y):
    """x^y for x >= 0 and a real exponent y > 0. On a jet or a ball right of 0: as written. On a real ball that
    reaches 0 (the flat-ellipse lemma): x^y increases with x, so it lies in [0, X^y] for 0 <= x <= X."""
    if isinstance(x, D1):
        return x ** acb(y)
    x = acb(x)
    if x.real > 0:
        return x ** acb(y)
    return me_hull(0, me_hi(x) ** acb(y).real)


# ============================================================================= 1. the simple pendulum

def me_theta(env):
    """The amplitude theta0 in radians from env['d'] in degrees."""
    return env["d"] * (me_pi() / 180)


def me_pend_exact(env):
    """T/T0 = (2/pi) K(sin^2(theta0/2)): the exact period of the simple pendulum over its small-angle period
    (K with parameter m = k^2; Lima and Arun 2006, Eq. 5; any mechanics text)."""
    t = me_theta(env)
    m = (t / 2).sin() ** 2
    return ellip_k(m) * (2 / me_pi())


def me_pend_exact_a(env):
    """The same T/T0 with a = cos(theta0/2) as the input (env['a'], 0 < a < 1): (2/pi) K(1 - a^2). Used near the
    inverted position theta0 -> 180 degrees, where a -> 0 is swept on a log scale."""
    a = env["a"]
    return ellip_k(1 - a * a) * (2 / me_pi())


def me_pend_small(env):
    """The small-angle period: T/T0 = 1."""
    return acb(1)


def me_pend_bernoulli(c="16"):
    """Bernoulli 1749: T/T0 = 1 + theta0^2/16 (theta0 in radians)."""
    def f(env):
        t = me_theta(env)
        return 1 + t * t / me_n(c)
    return f


def me_pend_kidd_fogg(p="0.5"):
    """Kidd and Fogg 2002: T/T0 = [cos(theta0/2)]^(-1/2)."""
    def f(env):
        return (me_theta(env) / 2).cos() ** (-me_n(p))
    return f


def me_pend_molina(e="0.375"):
    """Molina 1997 (also Parwani 2004): T/T0 = (sin theta0 / theta0)^(-3/8)."""
    def f(env):
        return me_sinc(me_theta(env)) ** (-me_n(e))
    return f


def me_pend_lima_arun(scale="1"):
    """Lima and Arun 2006, Eq. 9: T/T0 = -ln a/(1 - a), a = cos(theta0/2). 'scale' multiplies the result (1 as
    published; a test spoils it)."""
    def f(env):
        return me_logratio((me_theta(env) / 2).cos()) * me_n(scale)
    return f


def me_pend_ganley(c="0.75"):
    """Ganley 1985 (as printed by Gatland 2007, Eq. 4): T/T0 = [alpha / sin alpha]^(1/2), alpha = sqrt(3/4) theta0."""
    def f(env):
        alpha = me_theta(env) * me_n(c).sqrt()
        return (1 / me_sinc(alpha)) ** me_n("0.5")
    return f


def me_pend_agm(n: int, lead=None):
    """Carvalhaes and Suppes 2008, Eqs. 18a-18c: T_n/T0 = 1/a_n, a_n the arithmetic mean after n steps of the
    arithmetic-geometric mean of 1 and q = cos(theta0/2):
    T1/T0 = 2/(1 + q), T2/T0 = 4/(1 + q + 2 q^(1/2)), T3/T0 = 8/(1 + q + 2 q^(1/2) + 2^(3/2) q^(1/4) (1 + q)^(1/2)).
    'lead' is the leading constant 2, 4, 8 (a test spoils it)."""
    def f(env):
        q = (me_theta(env) / 2).cos()
        den = 1 + q
        if n >= 2:
            den = den + 2 * q ** me_n("0.5")
        if n >= 3:
            den = den + acb(8).sqrt() * q ** me_n("0.25") * (1 + q) ** me_n("0.5")
        return me_n(lead if lead is not None else 2 ** n) / den
    return f


def me_lima2008_of_a(a, r="7.17"):
    """Lima 2008 as a function of a = cos(theta0/2): (r a^2 L + k^2 C)/(r a^2 + k^2), k^2 = 1 - a^2,
    L = -ln a/(1 - a) (Lima-Arun), C = (2/pi) ln(4/a) (Cromer's large-angle form), r = 7.17."""
    k2 = 1 - a * a
    L = me_logratio(a)
    C = (4 / a).log() * (2 / me_pi())
    ra2 = me_n(r) * a * a
    return (ra2 * L + k2 * C) / (ra2 + k2)


def me_pend_lima2008(r="7.17"):
    """Lima 2008 (Eur. J. Phys. 29, 1091), as printed in Wikipedia 'Pendulum (mechanics)': input env['d'] degrees."""
    def f(env):
        return me_lima2008_of_a((me_theta(env) / 2).cos(), r)
    return f


def me_pend_lima2008_a(r="7.17"):
    """The same formula with a = cos(theta0/2) as the input (env['a'])."""
    def f(env):
        return me_lima2008_of_a(env["a"], r)
    return f


def me_pend_small_lemma(approx, delta_deg: float) -> dict:
    """A proven bound of |approx/exact - 1| for amplitudes 0 < theta0 <= delta (delta in degrees, at most 10).
    Lemma. T/T0 = (2/pi) K(m) = sum_(n>=0) c_n m^n with c_n = (binom(2n, n)/4^n)^2, c_0 = 1 and 0 < c_n <= 1
    (the Gauss series 2F1(1/2, 1/2; 1; m)). Hence 1 <= T/T0 <= 1 + m + m^2 + ... = 1/(1 - m) = 1/cos^2(theta0/2),
    and 1/cos^2 increases with theta0. The approximation is enclosed over the whole ball 0 <= theta0 <= delta by
    ball arithmetic (me_sinc and me_logratio enclose their removable singularities at theta0 = 0). The ratio then
    lies between A_min cos^2(delta/2) and A_max."""
    if not 0 < delta_deg <= 10:
        raise ValueError("the small-angle lemma is written for 0 < delta <= 10 degrees")
    d = acb(arb(0).union(arb(str(delta_deg))))
    A = acb(approx({"d": d})).real
    half = arb(str(delta_deg)) * arb.pi() / 360
    lo = arb(A.lower()) * half.cos() ** 2
    hi = arb(A.upper())
    b = abs(lo - 1).max(abs(hi - 1))
    if not b.is_finite():
        raise ValueError("the small-angle enclosure is not finite")
    return {"range": f"0 < theta0 <= {delta_deg:g} degrees", "bound": float(b.upper())}


def me_pend_inverted_lemma(a_max: float, r="7.17") -> dict:
    """A proven bound of |Lima2008/exact - 1| for 0 < a = cos(theta0/2) <= a_max (amplitudes from 2 acos(a_max)
    up to, not including, 180 degrees).
    Lemma. DLMF 19.12.1: for 0 < k' < 1, K = sum_(m>=0) ((1/2)_m/m!)^2 k'^(2m) [ln(1/k') + d(m)], with
    d(0) = 2 ln 2 and d(m+1) = d(m) - 2/((2m+1)(2m+2)) = psi(1+m) - psi(1/2+m) > 0, so 0 < d(m) <= 2 ln 2; and
    ((1/2)_m/m!)^2 <= 1/4 for m >= 1. Hence, with a = k',
        0 <= K - ln(4/a) <= (1/4) ln(4/a) a^2/(1 - a^2),
    that is exact = (2/pi) K lies in C [1, 1 + a^2/(4 (1 - a^2))], C = (2/pi) ln(4/a) (Cromer's form).
    The formula is C + w (L - C) with weight w = r a^2/(r a^2 + 1 - a^2) <= r a^2/(1 - a^2), and
    0 < L = -ln a/(1 - a) <= ln(4/a)/(1 - a) = (pi/2) C/(1 - a), so |formula/C - 1| <= w (pi/2)/(1 - a) =: s.
    Both a^2/(4(1 - a^2)) and s increase with a, so at a_max they bound the whole range:
        (1 - s)/(1 + a^2/(4(1 - a^2))) - 1 <= formula/exact - 1 <= s."""
    a = arb(str(a_max))
    if not (a > 0 and a < arb("0.5")):
        raise ValueError("the lemma is written for 0 < a_max < 0.5")
    s = arb(str(r)) * a * a / (1 - a * a) * (arb.pi() / 2) / (1 - a)
    t = a * a / (4 * (1 - a * a))
    lo = (1 - s) / (1 + t) - 1
    b = abs(lo).max(s)
    return {"range": f"0 < cos(theta0/2) <= {a_max:g} (theta0 from {math.degrees(2 * math.acos(a_max)):.6f} "
                     "degrees up to 180 degrees)", "bound": float(b.upper())}


# ============================================================================= 2. the perimeter of an ellipse

def me_ell_exact(env):
    """P/a = 4 E(1 - x^2), x = b/a: the exact perimeter of the ellipse over its semi-major axis."""
    x = env["x"]
    return 4 * ellip_e(1 - x * x)


def me_ell_h(x):
    """h = ((a - b)/(a + b))^2 = ((1 - x)/(1 + x))^2."""
    return ((1 - x) / (1 + x)) ** 2


def me_ell_ramanujan1(c="3"):
    """Ramanujan 1914, first formula: P ~ pi [3(a + b) - sqrt((3a + b)(a + 3b))]."""
    def f(env):
        x = env["x"]
        return me_pi() * (me_n(c) * (1 + x) - ((3 + x) * (1 + 3 * x)).sqrt())
    return f


def me_ell_ramanujan2(ten="10"):
    """Ramanujan 1914, second formula: P ~ pi (a + b) [1 + 3h/(10 + sqrt(4 - 3h))]."""
    def f(env):
        x = env["x"]
        h = me_ell_h(x)
        return me_pi() * (1 + x) * (1 + 3 * h / (me_n(ten) + (4 - 3 * h).sqrt()))
    return f


def me_ell_ynot_y() -> acb:
    """The YNOT exponent y = ln 2 / ln(pi/2) = 1.5349285..."""
    return acb(2).log() / (me_pi() / 2).log()


def me_ell_ynot(y=None):
    """The YNOT formula (Maertens 2000): P ~ 4 (a^y + b^y)^(1/y), y = ln 2/ln(pi/2) (exact for the circle and the
    flat ellipse). y: None for the exact exponent, or a decimal string (a test spoils it)."""
    def f(env):
        yy = me_ell_ynot_y() if y is None else me_n(y)
        return 4 * (1 + me_rpow(env["x"], yy)) ** (1 / yy)
    return f


def me_ell_zafary(four="4"):
    """Zafary 2009: P ~ 4 (a + b) (pi/4)^(4ab/(a + b)^2). 'four' is the 4 in the exponent."""
    def f(env):
        x = env["x"]
        e = me_n(four) * x / ((1 + x) * (1 + x))
        return 4 * (1 + x) * ((me_pi() / 4).log() * e).exp()
    return f


ME_CANTRELL_P = "0.825056176207"


def me_ell_cantrell(p=ME_CANTRELL_P):
    """Cantrell 2001: P ~ 4(a + b) - 2(4 - pi) ab/H_p, H_p = [(a^p + b^p)/2]^(1/p) the Hoelder mean, with the
    exponent p = 0.825056176207 printed on the Numericana page."""
    def f(env):
        x = env["x"]
        pp = me_n(p)
        hp = ((1 + me_rpow(x, pp)) / 2) ** (1 / pp)
        return 4 * (1 + x) - 2 * (4 - me_pi()) * x / hp
    return f


def me_ell_flat_lemma(approx, delta: float) -> dict:
    """A proven bound of |approx/exact - 1| for 0 <= x = b/a <= delta (the flat end, the degenerate ellipse x = 0
    included: P = 4a).
    Lemma. E(1 - x^2) = integral_0^(pi/2) sqrt(cos^2 t + x^2 sin^2 t) dt, and
    cos t <= sqrt(cos^2 t + x^2 sin^2 t) <= sqrt(cos^2 t + x^2) <= cos t + x, so 1 <= E <= 1 + (pi/2) x: the exact
    P/a lies in [4, 4 + 2 pi delta]. The approximation is enclosed over the ball 0 <= x <= delta by ball arithmetic
    (me_rpow encloses x^y at 0). The ratio lies between A_min/(4 + 2 pi delta) and A_max/4."""
    if not 0 < delta <= 0.01:
        raise ValueError("the flat-end lemma is written for 0 < delta <= 0.01")
    x = acb(arb(0).union(arb(str(delta))))
    A = acb(approx({"x": x})).real
    lo = arb(A.lower()) / (4 + 2 * arb.pi() * arb(str(delta)))
    hi = arb(A.upper()) / 4
    b = abs(lo - 1).max(abs(hi - 1))
    if not b.is_finite():
        raise ValueError("the flat-end enclosure is not finite")
    return {"range": f"0 <= b/a <= {delta:g}", "bound": float(b.upper())}


# ============================================================================= 3. effective-length factor K

def me_k_lin(c0, c1, c2, a, b):
    """c0 ab + c1 s + c2 q with s = a(1 - b) + b(1 - a) and q = (1 - a)(1 - b), that is
    f(a, b) = ab X + (a + b) Y + c2 with X = c0 - 2 c1 + c2, Y = c1 - c2. With a = G_A/(1 + G_A),
    b = G_B/(1 + G_B): G_A G_B = ab/q and G_A + G_B = s/q, so f = q (c0 G_A G_B + c1 (G_A + G_B) + c2).
    f is bilinear, so with a0, b0 the midpoints of the balls the identity
        f(a, b) = f(a0, b0) + (a - a0)(b0 X + Y) + (b - b0)(a X + Y)
    is exact; it is used to enclose f on balls (each difference enters once: no cancellation is lost). On a jet in
    a (or b) the derivative is b X + Y (or a X + Y)."""
    X, Y = c0 - 2 * c1 + c2, c1 - c2
    av, bv = me_ball(a), me_ball(b)
    a0, b0 = acb(av.real.mid()), acb(bv.real.mid())
    val = a0 * (b0 * X + Y) + b0 * Y + c2 + (av - a0) * (b0 * X + Y) + (bv - b0) * (av * X + Y)
    if isinstance(a, D1) or isinstance(b, D1):
        d = acb(0)
        if isinstance(a, D1):
            d = d + (bv * X + Y) * a.d
        if isinstance(b, D1):
            d = d + (av * X + Y) * b.d
        return D1(val, d)
    return val


def me_k_dispatch(env, solve):
    """The chart equations are symmetric in the two ends. The prover differentiates one input at a time (that
    input is a jet D1, the other a ball): the jet, if any, is passed as the parameter of the interval Newton
    method and the other end as a fixed ball."""
    a, b = env["a"], env["b"]
    if isinstance(b, D1) and not isinstance(a, D1):
        return solve(b, me_ball(a))
    return solve(a, me_ball(b))


def me_k_start(ufloat, other):
    """A starting interval for the root over the parameter ball P and the fixed ball 'other': the float roots at
    the two corners (the root moves monotonically with the end restraints), padded generously (ball arithmetic
    over a box widens the Newton step). Interval Newton then proves the root, or refuses and the prover splits
    the box; the float values carry no weight in the proof."""
    def start(P):
        lo_c = ufloat(float(me_hi(P)), float(me_hi(other)))
        hi_c = ufloat(float(me_lo(P)), float(me_lo(other)))
        lo_c, hi_c = min(lo_c, hi_c), max(lo_c, hi_c)
        pad = 0.5 * (hi_c - lo_c) + 1e-9 * hi_c
        return lo_c - pad, hi_c + pad
    return start


def me_k_mv(parts, u, k: int):
    """The k-th u-derivatives of the three parts of a chart equation on a real ball u, by the mean-value form
    g(u) in g(m) + g'(U)(U - m) (m the midpoint of the ball U), intersected with the plain ball evaluation: both
    enclose g on U, and the mean-value form is much tighter on wide balls."""
    u = acb(u)
    direct = parts(u, k)
    if u.real.rad() < arb(2) ** -100:
        return direct
    m = acb(u.real.mid())
    out = []
    for d, c, g in zip(direct, parts(m, k), parts(u, k + 1)):
        mv = acb(c + g * (u - m)).real
        d = acb(d).real
        out.append(acb(mv.intersection(d)) if mv.is_finite() and d.is_finite() else acb(d))
    return tuple(out)


# ---- braced frames (sidesway inhibited)

ME_FRENCH_BRACED = ("3", "1.4", "0.64", "3", "2.0", "1.28")


def me_kb_french(c=ME_FRENCH_BRACED):
    """The French rule for braced frames (Dumonteil 1992, Eq. 3):
    K = [3 G_A G_B + 1.4 (G_A + G_B) + 0.64]/[3 G_A G_B + 2.0 (G_A + G_B) + 1.28],
    written with a, b: (3ab + 1.4 s + 0.64 q)/(3ab + 2.0 s + 1.28 q) (numerator and denominator times q)."""
    def f(env):
        a, b = env["a"], env["b"]
        return (me_k_lin(me_n(c[0]), me_n(c[1]), me_n(c[2]), a, b)
                / me_k_lin(me_n(c[3]), me_n(c[4]), me_n(c[5]), a, b))
    return f


def me_kb_parts(u, k: int):
    """A = u^2 sin u/4, B = (sin u - u cos u)/2, C = 2(1 - cos u)/u - sin u (k = 0), or their first (k = 1) or
    second (k = 2) derivatives in u (u > 0)."""
    su, cu = u.sin(), u.cos()
    if k == 0:
        return u * u * su / 4, (su - u * cu) / 2, 2 * (1 - cu) / u - su
    if k == 1:
        return (2 * u * su + u * u * cu) / 4, u * su / 2, 2 * su / u - 2 * (1 - cu) / (u * u) - cu
    return ((2 * su + 4 * u * cu - u * u * su) / 4, (su + u * cu) / 2,
            2 * cu / u - 4 * su / (u * u) + 4 * (1 - cu) / (u * u * u) + su)


def me_kb_F(u, a, b, k: int = 0):
    """Dumonteil 1992, Eq. 2 (the 'sidesway inhibited' alignment chart), u = pi/K:
        (G_A G_B/4) u^2 + ((G_A + G_B)/2)(1 - u/tan u) + 2 tan(u/2)/u - 1 = 0,
    multiplied by q sin u (q = (1 - a)(1 - b) >= 0), which makes it entire in u and finite at hinged ends:
        F = ab A + s B + q C,  A = u^2 sin u/4, B = (sin u - u cos u)/2, C = 2 (1 - cos u)/u - sin u
    (tan(u/2) sin u = 1 - cos u). The factor sin u adds no root in [pi, 2 pi] other than true ones:
    F(pi) = s pi/2 + 4q/pi vanishes only for a = b = 1 (both ends hinged, where K = 1 is the true value), and
    F(2 pi) = -s pi vanishes only for s = 0. k = 1: dF/du."""
    A, B, C = me_k_mv(me_kb_parts, u, k)
    return me_k_lin(A, B, C, a, b)


def me_kb_Fu(u, a, b):
    return me_kb_F(u, a, b, 1)


def me_kb_Fa(u, a, b):
    """dF/da = b (A - 2B + C) + (B - C)."""
    A, B, C = me_k_mv(me_kb_parts, u, 0)
    return b * (A - 2 * B + C) + (B - C)


def me_kb_french_float(a: float, b: float, c=ME_FRENCH_BRACED) -> float:
    s, q = a + b - 2 * a * b, (1 - a) * (1 - b)
    c = [float(v) for v in c]
    return (c[0] * a * b + c[1] * s + c[2] * q) / (c[3] * a * b + c[4] * s + c[5] * q)


def me_kb_u_float(a: float, b: float) -> float:
    """A float estimate of the root u = pi/K in [pi, 2 pi] (a starting guess only): Newton from the French rule."""
    a, b = min(max(a, 0.0), 1.0), min(max(b, 0.0), 1.0)
    s, q = a + b - 2 * a * b, (1 - a) * (1 - b)
    u = math.pi / me_kb_french_float(a, b)
    for _ in range(8):
        su, cu = math.sin(u), math.cos(u)
        F = a * b / 4 * u * u * su + s / 2 * (su - u * cu) + q * (2 * (1 - cu) / u - su)
        Fu = (a * b / 4 * (2 * u * su + u * u * cu) + s / 2 * u * su
              + q * (2 * su / u - 2 * (1 - cu) / (u * u) - cu))
        if Fu == 0:
            break
        u = min(max(u - F / Fu, 3.0), 6.4)
    return u


def me_kb_u(env):
    """u = pi/K for the braced column: the root of me_kb_F in [pi, 2 pi], by interval Newton (existence and
    uniqueness in the starting interval proven). That the lowest buckling mode has pi <= u <= 2 pi is classical:
    stiffer end restraints raise every buckling load, the hinged-hinged column has u = pi, 2 pi, ... and the
    fixed-fixed column (no sway) has lowest u = 2 pi."""
    def solve(p, other):
        return root(lambda z, P: me_kb_F(z, P, other), lambda z, P: me_kb_Fu(z, P, other),
                    lambda z, P: me_kb_Fa(z, P, other), p, me_k_start(me_kb_u_float, other))
    return me_k_dispatch(env, solve)


def me_kb_exact(env):
    """K = pi/u of the braced column (0.5 <= K <= 1)."""
    return me_pi() / me_kb_u(env)


def me_kb_rel_error(c=ME_FRENCH_BRACED, shift="0"):
    """h - shift, h = K_French/K_exact - 1 = K_French u/pi - 1 for the braced column. A shift moves the zero so
    that the most negative error can be bounded tightly on its own."""
    ap = me_kb_french(c)
    return lambda env: ap(env) * me_kb_u(env) / me_pi() - 1 - me_n(shift)


# ---- sway frames (sidesway uninhibited), chart 1: a, b

ME_FRENCH_SWAY = ("1.6", "4.0", "7.5")


def me_ks_french(c=ME_FRENCH_SWAY):
    """The French rule for sway frames (Dumonteil 1992, Eq. 8):
    K = sqrt([1.6 G_A G_B + 4.0 (G_A + G_B) + 7.5]/[G_A + G_B + 7.5]) = sqrt((1.6ab + 4.0 s + 7.5 q)/(s + 7.5 q))."""
    def f(env):
        a, b = env["a"], env["b"]
        return (me_k_lin(me_n(c[0]), me_n(c[1]), me_n(c[2]), a, b)
                / me_k_lin(acb(0), acb(1), me_n(c[2]), a, b)).sqrt()
    return f


def me_ks_parts(u, k: int):
    """X = u sin u, Y = -6 cos u, Z = -36 sin u/u (F = ab X + s Y + q Z) (k = 0), or their first (k = 1) or second
    (k = 2) derivatives in u (u > 0)."""
    su, cu = u.sin(), u.cos()
    if k == 0:
        return u * su, -6 * cu, -36 * su / u
    if k == 1:
        return su + u * cu, 6 * su, -36 * (u * cu - su) / (u * u)
    return 2 * cu - u * su, 6 * cu, -36 * (2 * su - 2 * u * cu - u * u * su) / (u * u * u)


def me_ks_F(u, a, b, k: int = 0):
    """Dumonteil 1992, Eq. 7 (the 'sidesway uninhibited' alignment chart), u = pi/K:
        (G_A G_B u^2 - 36)/(6 (G_A + G_B)) = u/tan u,
    multiplied by 6 (G_A + G_B) q sin u / u: F = ab u sin u - 6 s cos u - 36 q sin u/u. On (0, pi) the left side of
    the chart equation does not decrease with u and u/tan u strictly decreases from 1 to -infinity, so the root in
    (0, pi] is unique (the factor sin u/u is positive on (0, pi) and vanishes at pi only, where F = 6s, zero only
    for a = b = 0, both ends fixed, where u = pi, K = 1, is the true value); K = pi/u >= 1. k = 1: dF/du."""
    X, Y, Z = me_k_mv(me_ks_parts, u, k)
    return me_k_lin(X, Y, Z, a, b)


def me_ks_Fu(u, a, b):
    return me_ks_F(u, a, b, 1)


def me_ks_Fa(u, a, b):
    """dF/da = b (X - 2Y + Z) + (Y - Z)."""
    X, Y, Z = me_k_mv(me_ks_parts, u, 0)
    return b * (X - 2 * Y + Z) + (Y - Z)


def me_ks_u_float(a: float, b: float) -> float:
    """A float estimate of the sway root u in (0, pi] (a starting guess only): Newton from the French rule."""
    a, b = min(max(a, 0.0), 1.0), min(max(b, 0.0), 1.0)
    s, q = a + b - 2 * a * b, (1 - a) * (1 - b)
    c = [float(v) for v in ME_FRENCH_SWAY]
    den = s + c[2] * q
    if den <= 0:
        return 1e-3
    u = math.pi / math.sqrt((c[0] * a * b + c[1] * s + c[2] * q) / den)
    for _ in range(8):
        su, cu = math.sin(u), math.cos(u)
        F = a * b * u * su - 6 * s * cu - 36 * q * su / u
        Fu = a * b * (su + u * cu) + 6 * s * su - 36 * q * (u * cu - su) / (u * u)
        if Fu == 0:
            break
        u = min(max(u - F / Fu, 1e-3), 3.3)
    return u


def me_ks_u(env):
    """u = pi/K for the sway column in the chart a, b (away from a = b = 1), by interval Newton."""
    def solve(p, other):
        return root(lambda z, P: me_ks_F(z, P, other), lambda z, P: me_ks_Fu(z, P, other),
                    lambda z, P: me_ks_Fa(z, P, other), p, me_k_start(me_ks_u_float, other))
    return me_k_dispatch(env, solve)


def me_ks_exact(env):
    """K = pi/u of the sway column (K >= 1)."""
    return me_pi() / me_ks_u(env)


def me_ks_rel_error(c=ME_FRENCH_SWAY):
    """h = K_French/K_exact - 1 = K_French u/pi - 1 in the chart a, b."""
    ap = me_ks_french(c)
    return lambda env: ap(env) * me_ks_u(env) / me_pi() - 1


# ---- sway frames, chart 2: p = 1/G_A, r = 1/G_B near (0, 0) (both ends nearly hinged, K -> infinity)

def me_c2(w: acb) -> acb:
    """c2(w) = sqrt(w) cot(sqrt(w)) on a real ball inside [0, pi^2). From u cot u = 1 - 2 sum_(n>=1) zeta(2n)
    (u/pi)^(2n) (DLMF 4.19.6), c2(w) = 1 - 2 sum zeta(2n) w^n/pi^(2n): every coefficient after the first is
    negative, so c2 decreases on [0, pi^2) and its two end values enclose it; c2(0) = 1."""
    w = acb(w)
    lo, hi = me_lo(w), me_hi(w)
    if not hi < arb("9.8"):
        raise ValueError("c2 is enclosed here only for w < 9.8 < pi^2")

    def at(x: arb) -> arb:
        if not x > 0:
            return arb(1)
        s = x.sqrt()
        return s * s.cos() / s.sin()
    return me_hull(at(hi), at(lo))


def me_dc2(w: acb) -> acb:
    """c2'(w) = (sin s cos s - s)/(2 s sin^2 s), s = sqrt(w), on a real ball inside [0, pi^2). By the same series
    c2'(w) = -2 sum n zeta(2n) w^(n-1)/pi^(2n) is negative and decreasing; c2'(0) = -2 zeta(2)/pi^2 = -1/3."""
    w = acb(w)
    lo, hi = me_lo(w), me_hi(w)
    if not hi < arb("9.8"):
        raise ValueError("c2' is enclosed here only for w < 9.8 < pi^2")

    def at(x: arb) -> arb:
        if not x > 0:
            return -arb(1) / 3
        s = x.sqrt()
        return (s.sin() * s.cos() - s) / (2 * s * s.sin() ** 2)
    return me_hull(at(hi), at(lo))


def me_harm(p: acb, r: acb) -> acb:
    """h = p r/(p + r) = 1/(G_A + G_B) on real balls p, r >= 0 (h = 0 where p r = 0): it increases with p and with
    r, so the values at the lower and upper corners enclose it."""
    def at(x: arb, y: arb) -> arb:
        if not (x > 0 and y > 0):
            return arb(0)
        return x * y / (x + y)
    return me_hull(at(me_lo(p).max(arb(0)), me_lo(r).max(arb(0))), at(me_hi(p), me_hi(r)))


def me_dharm(p: acb, r: acb) -> acb:
    """dh/dp = r^2/(p + r)^2 on real balls p, r >= 0: between 0 and 1, decreasing in p and increasing in r, so
    enclosed by its values at (p_max, r_min) and (p_min, r_max); where a corner is the origin the trivial bound
    0 or 1 is used."""
    def at(x: arb, y: arb, trivial: int) -> arb:
        if not (x + y > 0):
            return arb(trivial)
        return (y / (x + y)) ** 2
    zero = arb(0)
    return me_hull(at(me_hi(p), me_lo(r).max(zero), 0), at(me_lo(p).max(zero), me_hi(r), 1))


def me_ks2_F(v, p, r):
    """Chart 2 of the sway equation. With sigma = p + r = 1/G_A + 1/G_B and h = pr/(p + r) = 1/(G_A + G_B), Eq. 7
    divided by G_A G_B reads u^2 = sigma (36 h + 6 u cot u). With v = u^2/sigma (finite and positive as sigma -> 0):
        F = v - 36 h - 6 c2(sigma v) = 0,   dF/dv = 1 - 6 sigma c2'(sigma v) >= 1."""
    return v - 36 * me_harm(p, r) - 6 * me_c2((p + r) * v)


def me_ks2_Fv(v, p, r):
    return 1 - 6 * (p + r) * me_dc2((p + r) * v)


def me_ks2_Fp(v, p, r):
    return -36 * me_dharm(p, r) - 6 * v * me_dc2((p + r) * v)


def me_ks2_v_float(h: float, sg: float) -> float:
    """A float estimate of the root v for given h and sigma (a starting guess only)."""
    h, sg = max(h, 0.0), max(sg, 0.0)
    v = 36 * h + 6
    for _ in range(12):
        w = sg * v
        if w < 1e-12:
            c, dc = 1 - w / 3, -1 / 3
        else:
            s = math.sqrt(w)
            c, dc = s / math.tan(s), (math.sin(s) * math.cos(s) - s) / (2 * s * math.sin(s) ** 2)
        v = v - (v - 36 * h - 6 * c) / (1 - 6 * sg * dc)
    return v


def me_ks2_v(env):
    """v = u^2/sigma in chart 2 (env['p'] = 1/G_A, env['r'] = 1/G_B, both >= 0), by interval Newton. v increases
    with h and decreases with sigma; the starting interval takes the float roots at (h_min, sigma_max) and
    (h_max, sigma_min) over the box (h and sigma taken as independent, as the ball arithmetic does), padded."""
    def solve(pj, other):
        def start(P):
            P = acb(P)
            hb, sb = me_harm(P, other), P + other
            lo_c = me_ks2_v_float(float(me_lo(hb)), float(me_hi(sb)))
            hi_c = me_ks2_v_float(float(me_hi(hb)), float(me_lo(sb)))
            pad = 0.5 * (hi_c - lo_c) + 1e-9 * hi_c
            return lo_c - pad, hi_c + pad
        return root(lambda z, P: me_ks2_F(z, P, other), lambda z, P: me_ks2_Fv(z, P, other),
                    lambda z, P: me_ks2_Fp(z, P, other), pj, start)
    p, r = env["p"], env["r"]
    if isinstance(r, D1) and not isinstance(p, D1):
        return solve(r, me_ball(p))
    return solve(p, me_ball(r))


def me_ks2_rel_error(c=ME_FRENCH_SWAY):
    """h = K_French/K_exact - 1 in chart 2. K_exact = pi/u with u^2 = sigma v, and (numerator and denominator of
    Eq. 8 divided by G_A G_B, with pr = h sigma)
        K_French^2 = (1.6 + 4.0 sigma + 7.5 h sigma)/(sigma (1 + 7.5 h)),
    so (K_French/K_exact)^2 = (1.6 + 4.0 sigma + 7.5 h sigma) v/(pi^2 (1 + 7.5 h)): finite at p = r = 0, where
    v = 6 and the ratio is sqrt(9.6)/pi. On a jet in p the jet of h = pr/(p + r) is (me_harm, me_dharm)."""
    def f(env):
        p, r = env["p"], env["r"]
        v = me_ks2_v(env)
        if isinstance(p, D1):
            h = D1(me_harm(p.v, me_ball(r)), me_dharm(p.v, me_ball(r)) * p.d)
        elif isinstance(r, D1):
            h = D1(me_harm(me_ball(p), r.v), me_dharm(r.v, me_ball(p)) * r.d)
        else:
            h = me_harm(p, r)
        sg = p + r
        c0, c1, c2 = me_n(c[0]), me_n(c[1]), me_n(c[2])
        ratio2 = (c0 + c1 * sg + c2 * h * sg) * v / (me_pi() ** 2 * (1 + c2 * h))
        return ratio2.sqrt() - 1
    return f


# ====================================================================================================================
# Section `rf`: Coils, elliptic-integral ratio, stripline, skin effect, loop inductance
# ====================================================================================================================

"""Electrical and radio-frequency approximations with an exact mathematical reference (batch 4, area rf).

Every function takes an env {input: ball or jet} (see certify.prove_ratio) and returns a ball or jet containing the
exact value at every point of the ball; the lemmas return {"range", "bound"} with the proof in the docstring.

  - single-layer coil (cylindrical current sheet): Nagaoka's coefficient k_N (Lorenz's closed form, reused from
    published2a) against
      * Lundin's 1985 handbook formula (two branches)
      * Wheeler's 1982 continuous formula and its re-fitted versions (Knight, Rosenbaum), Weaver's extension
      * the asymptotic one-coefficient form of Wheeler's long-coil formula, k = 1/(1 + 0.45 d/l)
    with a short-coil lemma from the logarithmic expansions of K and E (DLMF 19.12.1)
  - ratio of complete elliptic integrals K(k)/K'(k) (coplanar waveguide, coplanar strips, stripline): Hilberg's
    logarithmic approximation, with its exact error from Jacobi's theta functions
  - centred zero-thickness stripline: Cohn's exact impedance 30 pi K(k)/K(k'), k = sech(pi w/(2b)), against the
    closed form 30 pi/(w_e/b + 0.441)
  - skin effect in a solid round wire: Z/R_dc = (w/2) I0(w)/I1(w), w = (1 + i) a/delta (Kelvin functions), against
      * IEC 60287 skin-effect factor x^4/(192 + 0.8 x^4)
      * Knight's internal-inductance formula ACA3.74ML
    with a small-argument lemma (alternating Kelvin series) and a large-argument lemma (Hankel expansion with the
    error bounds of DLMF 10.40(iii))
  - circular loop of round wire: Maxwell's exact mutual inductance of two equal coaxial circles a wire radius
    apart against mu r (ln(8 r/r_w) - 2)
"""

def rf_n(s) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(str(s)))


def rf_ball(z) -> acb:
    return z.v if isinstance(z, D1) else acb(z)


def rf_pi() -> acb:
    return acb(arb.pi())


def rf_up(x) -> float:
    """A float not below the upper end of a real ball."""
    x = arb(x)
    return float(arb(x.upper()).upper()) if x.is_finite() else float("inf")


def rf_abs_up(x) -> arb:
    """The largest absolute value on a real ball, as an exact number."""
    x = arb(x)
    return arb(abs(arb(x.lower())).upper()).max(arb(abs(arb(x.upper())).upper()))


def rf_hull0(top) -> arb:
    """The interval [0, top]."""
    return arb(0).union(arb(arb(top).upper()))


# ----------------------------------------------------------------------------- ln(1 + u)/u

def rf_l1p_ball(u: acb) -> acb:
    """g(u) = ln(1 + u)/u on a real ball u > -1/2 (g(0) = 1). g(u) = integral_0^1 dt/(1 + u t) decreases in u, so its
    two end values enclose it. Near 0: |g(u) - 1 + u/2| <= u^2 for |u| <= 1/2 (the series sum_(k>=2) |u|^k/(k+1))."""
    def point(z):
        z = acb(z)
        if abs(z.real) < arb("1e-12"):
            return acb(1 - z.real / 2 + arb(0, 1) * z.real * z.real)
        return (1 + z).log() / z
    if not (u.imag.is_zero() and u.real > -0.5):
        raise ValueError("ln(1+u)/u is enclosed here for a real ball u > -1/2")
    return _mono(point, u)


def rf_l1p_prime_ball(u: acb) -> acb:
    """g'(u) = -integral_0^1 t/(1 + u t)^2 dt on a real ball u > -1/2: negative and increasing in u (the integrand
    falls in u), so its two end values enclose it. Near 0: |g'(u) + 1/2 - 2u/3| <= 2 u^2 for |u| <= 1/2 (the series
    sum_(k>=2) (k+1)|u|^k/(k+2))."""
    def point(z):
        z = acb(z)
        if abs(z.real) < arb("1e-6"):
            return acb(arb(-0.5) + 2 * z.real / 3 + arb(0, 2) * z.real * z.real)
        return (z / (1 + z) - (1 + z).log()) / (z * z)
    if not (u.imag.is_zero() and u.real > -0.5):
        raise ValueError("the derivative of ln(1+u)/u is enclosed here for a real ball u > -1/2")
    return _mono(point, u)


rf_l1p = smooth(rf_l1p_ball, rf_l1p_prime_ball)


# ----------------------------------------------------------------------------- single-layer coils

def rf_coil_long(env):
    """Nagaoka's coefficient k_N as a function of x = diameter/length (0 <= x; analytic at x = 0, k_N(0) = 1)."""
    return nagaoka(env["x"])


def rf_coil_short(env):
    """Nagaoka's coefficient k_N as a function of y = length/diameter (y > 0)."""
    return nagaoka_short(env["y"])


RF_LUNDIN = ("0.383901", "0.017108", "0.258952", "0.093842", "0.002029", "-0.000801")


def rf_lundin_f1(x, coefs=RF_LUNDIN):
    """Lundin 1985 eq. (11): f1(x) = (1 + 0.383901 x + 0.017108 x^2)/(1 + 0.258952 x)."""
    return (1 + rf_n(coefs[0]) * x + rf_n(coefs[1]) * x * x) / (1 + rf_n(coefs[2]) * x)


def rf_lundin_f2(x, coefs=RF_LUNDIN):
    """Lundin 1985 eq. (12): f2(x) = 0.093842 x + 0.002029 x^2 - 0.000801 x^3."""
    return ((rf_n(coefs[5]) * x + rf_n(coefs[4])) * x + rf_n(coefs[3])) * x


def rf_lundin_long(env, coefs=RF_LUNDIN):
    """Lundin 1985 eq. (9), 2a <= b: k = f1(x^2) - 4 x/(3 pi), x = 2a/b = diameter/length."""
    x = env["x"]
    return rf_lundin_f1(x * x, coefs) - 4 * x / (3 * rf_pi())


def rf_lundin_short(env, coefs=RF_LUNDIN):
    """Lundin 1985 eq. (10), 2a > b, as a Nagaoka coefficient: L = mu0 n^2 a {[ln(8a/b) - 1/2] f1 + f2} equals
    mu0 n^2 pi a^2 k/b with k = (2 y/pi) {[ln(4/y) - 1/2] f1(y^2) + f2(y^2)}, y = b/(2a) = length/diameter."""
    y = env["y"]
    y2 = y * y
    return 2 * y / rf_pi() * (((4 / y).log() - rf_n("0.5")) * rf_lundin_f1(y2, coefs) + rf_lundin_f2(y2, coefs))


def rf_w82_k0() -> acb:
    """Wheeler's short-coil constant 1/(ln(8/pi) - 1/2) = 2.30038..."""
    return 1 / ((8 / rf_pi()).log() - rf_n("0.5"))


def rf_w82_k2() -> acb:
    """Wheeler's long-coil constant 24/(3 pi^2 - 16) = 1.76356..."""
    return 24 / (3 * rf_pi() ** 2 - 16)


# (k0, k1, k2[, w1, w2, v]); None = the analytic constant. Knight 2013, section 8d (table) and 8e.
RF_W82_WHEELER = ("2.3004", "3.2", "1.7636")                       # Wheeler 1982 eq. (7) with its printed constants
RF_W82_KNIGHT_3244 = (None, "3.244", None)                         # W82-7.1
RF_W82_KNIGHT_ASYM = (None, "3.2219", "1.7793")                    # W82-7.2
RF_W82_ROSENBAUM = ("2.303", "3.213", "1.784")                     # W82-7R
RF_W82_KNIGHT_RUNOUT = ("2.3056", "3.2009", "1.7904")              # W82-7.3
RF_W82_WEAVER = (None, "3.437", None, "-0.47", "0.755", "1.44")    # W82-7W
RF_W82_WEAVER_5DP = ("2.30038", "3.437", "1.76356", "-0.47", "0.755", "1.44")   # as on Weaver's page (eq. 34)


def rf_w82_consts(coefs):
    k0 = rf_w82_k0() if coefs[0] is None else rf_n(coefs[0])
    k2 = rf_w82_k2() if coefs[2] is None else rf_n(coefs[2])
    return k0, rf_n(coefs[1]), k2


def rf_w82_long(coefs=RF_W82_WHEELER):
    """Wheeler 1982 eq. (7) in x = d/l: with z = 2/(pi x),
    k = z [ln(1 + 1/z) + 1/(k0 + k1/x + k2/x^2 + w1/(w2 + x)^v)]
      = g(pi x/2) + (2/pi) x/(k0 x^2 + k1 x + k2 + w1 x^2/(w2 + x)^v),  g(u) = ln(1 + u)/u,
    which has no 0/0 at x = 0 (the infinitely long coil). The w-term is Weaver's extension (absent for Wheeler)."""
    k0, k1, k2 = rf_w82_consts(coefs)

    def f(env):
        x = env["x"]
        den = k0 * x * x + k1 * x + k2
        if len(coefs) > 3:
            den = den + rf_n(coefs[3]) * x * x / (rf_n(coefs[4]) + x) ** rf_n(coefs[5])
        return rf_l1p(rf_pi() * x / 2) + 2 / rf_pi() * x / den
    return f


def rf_w82_short(coefs=RF_W82_WHEELER):
    """The same formula in y = l/d: z = 2 y/pi, k = z [ln(1 + 1/z) + 1/(k0 + k1 y + k2 y^2 + w1/(w2 + 1/y)^v)]."""
    k0, k1, k2 = rf_w82_consts(coefs)

    def f(env):
        y = env["y"]
        z = 2 * y / rf_pi()
        p = k0 + k1 * y + k2 * y * y
        if len(coefs) > 3:
            p = p + rf_n(coefs[3]) / (rf_n(coefs[4]) + 1 / y) ** rf_n(coefs[5])
        return z * ((1 + 1 / z).log() + 1 / p)
    return f


def rf_w25a(env, c="0.45"):
    """The asymptotic one-coefficient version of Wheeler's long-coil formula (Ramo, Whinnery and Van Duzer 1965;
    'Wheeler 25a' in Knight 2013): k = 1/(1 + 0.45 x), x = d/l."""
    return 1 / (1 + rf_n(c) * env["x"])


def rf_log_bound(a, c, A, C, p1, p0, n1, n0, L0) -> float:
    """sup over L >= L0 of |(L a + c)/(L A + C + rem) - 1|, where a, c, A, C are real balls (each value anywhere in
    its ball, independently) and -(n1 L + n0) <= rem <= p1 L + p0 with p1, p0, n1, n0 >= 0.
    Proof: the numerator L (a - A) + (c - C) - rem is at most L u + v in size, u = max|a - A| + max(p1, n1),
    v = max|c - C| + max(p0, n0); the denominator is at least L d1 + d0, d1 = A_low - n1, d0 = C_low - n0, which
    must be positive at L0 with d1 > 0. (L u + v)/(L d1 + d0) is a Moebius function of L with its pole left of L0,
    so it is monotone on [L0, oo): its supremum is the larger of its value at L0 and its limit u/d1."""
    a, c, A, C, L0 = arb(a), arb(c), arb(A), arb(C), arb(L0)
    p1, p0, n1, n0 = (arb(arb(t).upper()) for t in (p1, p0, n1, n0))
    if not (p1 >= 0 and p0 >= 0 and n1 >= 0 and n0 >= 0):
        raise ValueError("the remainder bounds must be non-negative")
    u = rf_abs_up(a - A) + p1.max(n1)
    v = rf_abs_up(c - C) + p0.max(n0)
    d1 = arb(A.lower()) - n1
    d0 = arb(C.lower()) - n0
    den0 = arb(L0.lower()) * d1 + d0
    if not (d1 > 0 and den0 > 0):
        raise ValueError("the denominator is not proven positive")
    at0 = (arb(L0.upper()) * u + v) / den0
    return rf_up(at0.max(u / d1))


def rf_ke_tails(lam, kp2):
    """Upper bounds (T_K, T_E) of the tails in the logarithmic expansions of K and E near k = 1 (DLMF 19.12.1),
    with lam = ln(4/k') and kp2 = k'^2 < 1:
        K(k) = ln(4/k') + T_K,                       0 <= T_K <= (lam - 1) (k'^2/4)/(1 - k'^2),
        E(k) = 1 + (k'^2/2)(ln(4/k') - 1/2) + T_E,   0 <= T_E <= (3/16)(lam - 13/12) k'^4/(1 - k'^2).
    Proof. DLMF 19.12.1: K = sum_m c_m k'^(2m) (ln(1/k') + d(m)), c_m = ((1/2)_m/m!)^2, and
    E = 1 + (1/2) sum_m e_m k'^(2m+2) (ln(1/k') + d(m) - h(m)), e_m = (1/2)_m (3/2)_m/((2)_m m!),
    h(m) = 1/((2m+1)(2m+2)), d(m) = psi(1+m) - psi(1/2+m) = sum_(j>=m) 2 h(j) (d(0) = 2 ln 2,
    d(m+1) = d(m) - 2 h(m), d -> 0). c_m and e_m are positive and decrease (c_1 = 1/4, e_1 = 3/8); d(m) and
    d(m) - h(m) are positive and decrease (d(m) - h(m) - d(m+1) + h(m+1) = h(m) + h(m+1) > 0). So for 0 < k' < 1
    every term is positive, and the terms m >= 1 are at most the m = 1 coefficient times a geometric series:
    T_K <= (1/4)(ln(1/k') + d(1)) k'^2/(1 - k'^2), d(1) = 2 ln 2 - 1, and
    T_E <= (1/2)(3/8)(ln(1/k') + d(1) - 1/12) k'^4/(1 - k'^2)."""
    lam, kp2 = arb(lam), arb(kp2)
    return (lam - 1) * kp2 / 4 / (1 - kp2), arb(3) / 16 * (lam - arb(13) / 12) * kp2 * kp2 / (1 - kp2)


def rf_coil_short_parts(delta: str):
    """Nagaoka's coefficient for 0 < y = l/d <= delta, as (pi/(2y)) k_N = L A + C + rem with L = ln(4/y) and
    0 <= rem <= p1 L: returns the balls (A, C) over (0, delta] and the number p1.
    Proof. With k^2 = 1/(1 + y^2), k'^2 = y^2/(1 + y^2), s = sqrt(1 + y^2): k_N = (4 s/(3 pi y)) N,
    N = y^2 K + (1 - y^2) E - k (Lorenz's form, as in published2a.nagaoka). Put K = lam + T_K and
    E = 1 + (k'^2/2)(lam - 1/2) + T_E (rf_ke_tails), lam = ln(4/k') = L + ln s, and (1 - k)/y^2 = 1/(s (s + 1)):
        N/y^2 = lam (3 + y^2)/(2 (1 + y^2)) - (1 - y^2)/(4 (1 + y^2)) + 1/(s (s + 1)) - 1 + T_K + (1 - y^2) T_E/y^2,
    and (pi/(2y)) k_N = (2 s/3) N/y^2. So A = s (3 + y^2)/(3 (1 + y^2)),
    C = (2 s/3) [ln s (3 + y^2)/(2 (1 + y^2)) - (1 - y^2)/(4 (1 + y^2)) + 1/(s (s + 1)) - 1] (A -> 1, C -> -1/2),
    and rem = (2 s/3) [T_K + (1 - y^2) T_E/y^2] with T_K <= (y^2/4)(lam - 1), T_E/y^2 <= (3/16)(lam - 13/12)
    y^2/(1 + y^2); since ln s - 1 < 0 for y <= 1, rem <= (2 s/3)(7 y^2/16) L =: p1 L."""
    d = arb(delta)
    if not (d > 0 and d <= arb("0.5")):
        raise ValueError("the short-coil lemma needs 0 < delta <= 0.5")
    y2 = rf_hull0(d * d)
    s = (1 + y2).sqrt()
    A = s * (3 + y2) / (3 * (1 + y2))
    C = 2 * s / 3 * (s.log() * (3 + y2) / (2 * (1 + y2)) - (1 - y2) / (4 * (1 + y2)) + 1 / (s * (s + 1)) - 1)
    p1 = arb((2 * s / 3 * 7 * d * d / 16).upper())
    return A, C, p1


def rf_lundin_short_lemma(delta: str, coefs=RF_LUNDIN) -> dict:
    """A proven bound of |Lundin/k_N - 1| for 0 < l/d <= delta. (pi/(2y)) times Lundin's short-coil form is
    L f1(y^2) + [f2(y^2) - f1(y^2)/2], L = ln(4/y); f1 and f2 are enclosed on y^2 in [0, delta^2] by ball arithmetic;
    the exact side is rf_coil_short_parts; the bound is rf_log_bound."""
    d = arb(delta)
    A, C, p1 = rf_coil_short_parts(delta)
    y2 = acb(rf_hull0(d * d))
    f1 = rf_lundin_f1(y2, coefs).real
    f2 = rf_lundin_f2(y2, coefs).real
    b = rf_log_bound(f1, f2 - f1 / 2, A, C, p1, 0, 0, 0, (4 / d).log())
    return {"range": f"0 < l/d <= {delta}", "bound": b}


def rf_w82_short_lemma(delta: str, coefs=RF_W82_WHEELER) -> dict:
    """A proven bound of |formula/k_N - 1| for 0 < l/d <= delta, for the Wheeler 1982 eq. (7) family.
    (pi/(2y)) k = ln(1 + pi/(2y)) + 1/p(y) = L + c(y), L = ln(4/y), c(y) = ln(pi/8) + ln(1 + 2y/pi) + 1/p(y),
    p(y) = k0 + k1 y + k2 y^2 + w1 t(y), t(y) = y^v/(1 + w2 y)^v (Weaver's term; 0 <= t <= delta^v and
    0 <= t'(y) = v y^(v-1)/(1 + w2 y)^(v+1) <= v delta^(v-1), v > 1). c is enclosed on [0, delta] by the mean-value
    form c(0) + c'([0, delta]) [0, delta], c' = (2/pi)/(1 + 2y/pi) - p'(y)/p(y)^2 (the two terms of c' nearly cancel,
    which plain ball arithmetic on c would miss). The exact side is rf_coil_short_parts; the bound is
    rf_log_bound."""
    d = arb(delta)
    A, C, p1 = rf_coil_short_parts(delta)
    y = rf_hull0(d)
    k0, k1, k2 = (z.real for z in rf_w82_consts(coefs))
    p = k0 + k1 * y + k2 * y * y
    dp = k1 + 2 * k2 * y
    if len(coefs) > 3:
        v = arb(coefs[5])
        if not v > 1:
            raise ValueError("the lemma needs Weaver's exponent above 1")
        p = p + arb(coefs[3]) * rf_hull0(d ** v)
        dp = dp + arb(coefs[3]) * rf_hull0(v * d ** (v - 1))
    c0 = (arb.pi() / 8).log() + 1 / k0
    dc = 2 / arb.pi() / (1 + 2 * y / arb.pi()) - dp / (p * p)
    b = rf_log_bound(arb(1), c0 + dc * y, A, C, p1, 0, 0, 0, (4 / d).log())
    return {"range": f"0 < l/d <= {delta}", "bound": b}


# ----------------------------------------------------------------------------- loop of round wire

def rf_loop_exact(env):
    """Maxwell's mutual inductance of two equal coaxial circular filaments of radius r a distance g apart, divided
    by mu r: M/(mu r) = (2/k - k) K(k) - (2/k) E(k), k^2 = 4 r^2/(4 r^2 + g^2) (Maxwell, Treatise, art. 701). With
    g = r_w (the geometric mean distance of a thin circular tube of current from itself) this is the external
    inductance of a round-wire loop. Input R = r/r_w: k^2 = 1/(1 + rho^2), rho = 1/(2R)."""
    R = env["R"]
    rho2 = 1 / (4 * R * R)
    s = (1 + rho2).sqrt()                                   # s = 1/k
    m = 1 / (1 + rho2)
    return (2 * s - 1 / s) * ellip_k(m) - 2 * s * ellip_e(m)


def rf_loop_approx(env, two="2", eight="8"):
    """The classical loop formula (Maxwell; Rayleigh and Niven; Rosa and Grover): L/(mu r) = ln(8 r/r_w) - 2."""
    return (rf_n(eight) * env["R"]).log() - rf_n(two)


def rf_loop_lemma(R0: str, two="2", eight="8") -> dict:
    """A proven bound of |approx/exact - 1| for r/r_w >= R0 (R0 >= 2).
    Proof. With rho = 1/(2R), s = sqrt(1 + rho^2) = 1/k, k'^2 = rho^2/(1 + rho^2), lam = ln(4/k') = L + ln s,
    L = ln(8R): K = lam + T_K, E = 1 + (rho^2/(2 s^2))(lam - 1/2) + T_E (rf_ke_tails), so
        exact = (2s - 1/s) K - 2 s E = s L + [s ln s - 2 s + rho^2/(2 s)] + rem
    (the coefficient of lam is 2s - 1/s - rho^2/s = s), rem = (2s - 1/s) T_K - 2 s T_E, with
    0 <= T_K <= (rho^2/4)(lam - 1) <= (rho^2/4) L and 0 <= T_E <= (3/16) rho^4 L. The approximation is
    L' - two with L' = ln(eight R) = L + ln(eight/8). The bound is rf_log_bound."""
    R0b = arb(R0)
    if not R0b >= 2:
        raise ValueError("the loop lemma needs R0 >= 2")
    rho2 = rf_hull0(1 / (4 * R0b * R0b))
    rho2_top = arb(rho2.upper())
    s = (1 + rho2).sqrt()
    A = s
    C = s * s.log() - 2 * s + rho2 / (2 * s)
    p1 = (2 * s - 1 / s) * rho2_top / 4
    n1 = 2 * s * 3 / 16 * rho2_top * rho2_top
    c = (arb(eight) / 8).log() - arb(two)
    b = rf_log_bound(arb(1), c, A, C, p1, 0, n1, 0, (8 * R0b).log())
    return {"range": f"r/r_w >= {R0}", "bound": b}


# ----------------------------------------------------------------------------- K/K' (Hilberg)

def rf_kratio(env):
    """K(k)/K'(k) = K(k)/K(sqrt(1 - k^2)), 0 < k < 1 (each K through Gauss's 2F1, enclosed by its end values)."""
    k = env["k"]
    k2 = k * k
    return ellip_k(k2) / ellip_k(1 - k2)


def rf_hilberg_upper(env, two="2"):
    """Hilberg 1969, for 1/sqrt(2) <= k < 1: K/K' ~ (1/pi) ln(2 (1 + sqrt k)/(1 - sqrt k))."""
    sk = env["k"].sqrt()
    return (rf_n(two) * (1 + sk) / (1 - sk)).log() / rf_pi()


def rf_hilberg_lower(env, two="2"):
    """Hilberg 1969, for 0 < k <= 1/sqrt(2): K/K' ~ pi/ln(2 (1 + sqrt k')/(1 - sqrt k')), k' = sqrt(1 - k^2)."""
    k = env["k"]
    skp = (1 - k * k).sqrt().sqrt()
    return rf_pi() / (rf_n(two) * (1 + skp) / (1 - skp)).log()


def rf_hilberg_lemma(k1: str) -> dict:
    """A proven bound of the relative error of Hilberg's formula on k1 <= k < 1 (upper branch) and, by the symmetry
    k <-> k', on 0 < k <= sqrt(1 - k1^2) (lower branch).
    Proof. Let q' = exp(-pi K/K') be the nome of the complementary modulus. Jacobi: sqrt(k) = theta4(q')/theta3(q')
    (DLMF 22.2.2 with k and k' exchanged), theta3 = 1 + 2 sum q^(n^2), theta4 = 1 + 2 sum (-1)^n q^(n^2). Hence
        2 (1 + sqrt k)/(1 - sqrt k) = 2 (theta3 + theta4)/(theta3 - theta4) = T(q')/q',
        T(q) = (1 + 2 q^4 + 2 q^16 + ...)/(1 + q^8 + q^24 + ...),
    so the upper-branch formula equals [ln(1/q') + ln T(q')]/pi while K/K' = ln(1/q')/pi exactly: the relative error
    is ln T(q')/ln(1/q') > 0. For the lower branch (nome q of k, K'/K = ln(1/q)/pi) the formula is
    pi/[ln(1/q) + ln T(q)] and the relative error is -ln T/(ln(1/q) + ln T), smaller in size. Since
    1 < T(q) <= 1 + 2 q^4/(1 - q^12) (q^(4 n^2) <= q^(4 + 12 (n - 1))), both are at most
        e(q) = 2 q^4/((1 - q^12) ln(1/q)),
    which increases with q on (0, 1); and q' = exp(-pi K/K') decreases as k grows (K/K' increases). So on
    k >= k1 the error is at most e(q'(k1)), with q'(k1) enclosed from the elliptic integrals."""
    k = acb(arb(k1))
    if not (k.real > 0 and k.real < 1):
        raise ValueError("the lemma needs 0 < k1 < 1")
    ratio = rf_ball(rf_kratio({"k": k})).real
    q = arb((-arb.pi() * ratio).exp().upper())
    b = 2 * q ** 4 / ((1 - q ** 12) * (1 / q).log())
    return {"range": f"{k1} <= k < 1 (and 0 < k <= sqrt(1 - {k1}^2) for the lower branch)", "bound": rf_up(b)}


def rf_hilberg_limit() -> arb:
    """The exact supremum of the relative error over 0 < k < 1, reached at k = 1/sqrt(2) (q = exp(-pi)) from the
    upper branch: ln T(q)/pi, with T = (1 + 2 sum_(n>=1) q^(4 n^2))/(1 + sum_(n>=1) q^(4 n (n+1))) enclosed by
    (1 + 2 q^4)/(1 + q^8 + q^24/(1 - q^24)) <= T <= (1 + 2 q^4 + 2 q^16/(1 - q^20))/(1 + q^8)
    (the exponents 4 n^2 step by at least 20 from 16 on, and 4 n (n+1) by at least 24 from 24 on)."""
    q = (-arb.pi()).exp()
    lo = ((1 + 2 * q ** 4) / (1 + q ** 8 + q ** 24 / (1 - q ** 24))).log() / arb.pi()
    hi = ((1 + 2 * q ** 4 + 2 * q ** 16 / (1 - q ** 20)) / (1 + q ** 8)).log() / arb.pi()
    return lo.union(hi)


# ----------------------------------------------------------------------------- stripline

def rf_strip_exact(env):
    """Cohn's exact characteristic impedance of a centred zero-thickness strip of width w between ground planes b
    apart, as Z0 sqrt(eps_r)/(30 pi) = K(k)/K(k'), k = sech(pi w/(2b)), k' = tanh(pi w/(2b)) (conformal mapping;
    Cohn 1954). Input w = w/b."""
    u = rf_pi() * env["w"] / 2
    return ellip_k(1 / u.cosh() ** 2) / ellip_k(u.tanh() ** 2)


def rf_strip_approx(c="0.441", knee="0.35", narrow=True):
    """The usual closed form, as Z0 sqrt(eps_r)/(30 pi) = 1/(w_e/b + 0.441), with w_e/b = w/b for w/b >= 0.35 and
    w_e/b = w/b - (0.35 - w/b)^2 below (narrow=True); zero strip thickness."""
    def f(env):
        w = env["w"]
        we = w - (rf_n(knee) - w) ** 2 if narrow else w
        return 1 / (we + rf_n(c))
    return f


def rf_strip_wide_lemma(X: str, c="0.441") -> dict:
    """A proven bound of |approx/exact - 1| for w/b >= X (X >= 0.35, where w_e = w).
    Proof. With q the nome of k, K'/K = ln(1/q)/pi, and k = 4 sqrt(q) prod_(n>=1) ((1 + q^(2n))/(1 + q^(2n-1)))^4
    (k = theta2^2/theta3^2 as infinite products, DLMF 20.4/22.2): ln(1/q) = 2 ln(4/k) - 8 S,
    S = sum_(n>=1) [ln(1 + q^(2n-1)) - ln(1 + q^(2n))], an alternating series of decreasing terms, 0 <= S <= q.
    With k = sech(u), u = pi w/2: 2 ln(4/k)/pi = w + c* + lam, c* = 2 ln 2/pi, lam = (2/pi) ln(1 + exp(-pi w)) in
    [0, (2/pi) exp(-pi X)]. So 1/exact = K'/K lies in [w + c* + lam - 8 q/pi, w + c* + lam], and
    approx/exact - 1 = (1/exact - w - c)/(w + c) lies between (c* - c - 8 qX/pi)/(w + c) and
    (c* - c + lamX)/(w + c), where q <= qX = q(X) because q grows with k and k falls with w. Both are largest in
    size at w = X."""
    Xb = arb(X)
    if not Xb >= arb("0.35"):
        raise ValueError("the wide-strip lemma needs X >= 0.35")
    cs = 2 * arb(2).log() / arb.pi()
    ex = rf_ball(rf_strip_exact({"w": acb(Xb)})).real            # K/K' at X
    qX = arb((-arb.pi() / ex).exp().upper())
    lamX = 2 / arb.pi() * (-arb.pi() * Xb).exp()
    lo = cs - arb(c) - 8 * qX / arb.pi()
    hi = cs - arb(c) + lamX
    b = rf_abs_up(lo).max(rf_abs_up(hi)) / (Xb + arb(c))
    return {"range": f"w/b >= {X}", "bound": rf_up(b)}


# ----------------------------------------------------------------------------- skin effect in a round wire

def rf_skin_point(x: arb) -> acb:
    """G(x) = Z_internal/R_dc = (w/2) I0(w)/I1(w), w = x exp(i pi/4), at a narrow real ball x > 0. (With k = (1 -
    i)/delta and wire radius a: Z/R_dc = (k a/2) J0(k a)/J1(k a) and J0(z)/J1(z) = i I0(i z)/I1(i z); x = sqrt(2)
    a/delta is the Kelvin argument. Re G = R_ac/R_dc; Im G = omega L_internal/R_dc.)"""
    t = arb(x) / arb(2).sqrt()
    w = acb(t, t)
    return w / 2 * w.bessel_i(0) / w.bessel_i(1)


def rf_skin_rhs(x: acb, G: acb) -> acb:
    """dG/dx = (2 G - 2 G^2 + i x^2/2)/x: from I0' = I1, I1' = I0 - I1/w, G = (w/2) I0/I1, dw/dx = w/x."""
    return (2 * G - 2 * G * G + acb(0, 1) * x * x / 2) / x


def rf_skin_G(x: acb) -> acb:
    """G on a real ball x > 0 of any width. Arb's Bessel enclosures of a wide ball are very loose, so the wide ball is
    handled through the differential equation G' = F(x, G) (rf_skin_rhs), with m the midpoint and r the radius:
    if a disc B = G(m) + {|z| <= rho} satisfies |F(X, B)| r < rho for the whole ball X, then the solution through
    (m, G(m)) stays inside B on X (the a-priori enclosure of validated ODE integration: were it to leave B, at the
    first exit point x1 it would have |G(x1) - G(m)| = rho, but |G(x1) - G(m)| <= sup|F| |x1 - m| < rho). Then
    G(X) lies in B1 = G(m) + F(X, B) (X - m) (mean-value form; a disc is convex), and, B1 being a set that contains
    the solution on X, also in G(m) + F(X, B1) (X - m). A failure raises ValueError and the prover splits the box."""
    x = acb(x)
    if not (x.imag.is_zero() and x.real > 0):
        raise ValueError("the skin-effect ratio is enclosed here for a real ball x > 0")
    r = arb(x.real.rad())
    m = arb(x.real.mid())
    Gm = rf_skin_point(m)
    if not Gm.is_finite():
        raise ValueError("the Bessel ratio is not enclosed at the midpoint")
    if r.is_zero():
        return Gm
    rho = arb(rf_skin_rhs(acb(m), Gm).abs_upper()) * r * 2 + arb(2) ** -100
    square = lambda rad: acb(arb(0, 1) * rad, arb(0, 1) * rad)      # contains the disc of that radius
    for _ in range(8):
        F = rf_skin_rhs(x, Gm + square(rho))
        if not F.is_finite():
            break
        need = arb((arb(F.abs_upper()) * r).upper())
        if need < rho:
            F2 = rf_skin_rhs(x, Gm + F * (x - acb(m)))               # the same argument on the smaller set
            return Gm + (F2 if F2.is_finite() else F) * (x - acb(m))
        rho = need * 2
    raise ValueError("no a-priori enclosure of the skin-effect ratio on this ball")


def rf_skin_dG(x: acb) -> acb:
    return rf_skin_rhs(acb(x), rf_skin_G(x))


rf_skin_re = smooth(lambda x: acb(rf_skin_G(x).real), lambda x: acb(rf_skin_dG(x).real))
rf_skin_im = smooth(lambda x: acb(rf_skin_G(x).imag), lambda x: acb(rf_skin_dG(x).imag))


def rf_skin_rac(env):
    """R_ac/R_dc of a solid round wire as a function of x = sqrt(2) a/delta (the Kelvin argument; IEC's x_s)."""
    return rf_skin_re(env["x"])


def rf_skin_theta(env):
    """Internal inductance over its dc value mu/(8 pi): Theta = (8/x^2) Im G (omega L_dc/R_dc = x^2/8)."""
    x = env["x"]
    return 8 * rf_skin_im(x) / (x * x)


def rf_iec_skin(env, c192="192", c08="0.8"):
    """IEC 60287-1-1 skin-effect factor for x_s <= 2.8, as R_ac/R_dc = 1 + y_s, y_s = x^4/(192 + 0.8 x^4)."""
    x4 = env["x"] ** 4
    return 1 + x4 / (rf_n(c192) + rf_n(c08) * x4)


RF_ACA = ("3.74", "0.02369", "0.2824", "1.4754", "2.793", "0.8955", "0.27445")


def rf_aca_theta(coefs=RF_ACA, sign=1):
    """Knight's ACA3.74ML internal-inductance formula as Theta = L_i/L_i(dc):
    Theta = (4 delta/d) [1 - exp(-(d/(4 delta))^3.74)]^(1/3.74)/(1 + sign y),
    y = 0.02369/(1 + 0.2824 (z^1.4754 - z^-2.793)^2)^0.8955, z = (0.27445/sqrt 2)(d/delta) = 0.27445 x.
    sign = -1 is the formula exactly as printed in Knight 2013 (eq. 6.1 and 6.4: 'd (1 - y)' in the denominator);
    sign = +1 is the form that reproduces the accuracy quoted beside it."""
    n, c1, c2, e1, e2, e3, cz = (rf_n(c) for c in coefs)

    def f(env):
        x = env["x"]
        u = x * rf_n(2).sqrt() / 4                          # d/(4 delta)
        z = cz * x
        y = c1 / (1 + c2 * (z ** e1 - z ** (-e2)) ** 2) ** e3
        return (1 - (-(u ** n)).exp()) ** (1 / n) / u / (1 + sign * y)
    return f


def rf_kelvin_small(x0: str):
    """Balls (F, Theta) containing R_ac/R_dc and the internal-inductance ratio for every 0 < x <= x0 (x0 <= 1).
    Proof. I0(x e^(i pi/4)) = ber x + i bei x. With q = (x/2)^4: ber = a(q), bei = (x/2)^2 b(q),
    bei' = (x/2) beta(q), ber' = -(x/2)^3 gamma(q), where a = sum (-q)^k/((2k)!)^2, b = sum (-q)^k/((2k+1)!)^2,
    beta = sum (2k+1)(-q)^k/((2k+1)!)^2, gamma = sum (2k+2)(-q)^k/((2k+2)!)^2. Then
        R_ac/R_dc = (x/2)(ber bei' - bei ber')/(ber'^2 + bei'^2) = (a beta + q b gamma)/(beta^2 + q gamma^2),
        Theta = (8/x^2)(x/2)(ber ber' + bei bei')/(ber'^2 + bei'^2) = 2 (b beta - a gamma)/(beta^2 + q gamma^2).
    For 0 <= q <= 1/16 each series alternates with terms of decreasing size, so six terms and an error of at most
    the seventh enclose it (Leibniz); the quotients are then evaluated in ball arithmetic on q in [0, q0]."""
    xb = arb(x0)
    if not (xb > 0 and xb <= 1):
        raise ValueError("the small-argument lemma needs 0 < x0 <= 1")
    q0 = arb(((xb / 2) ** 4).upper())
    q = rf_hull0(q0)

    def series(term):
        s = arb(0)
        for k in range(6):
            s += term(k) * (-q) ** k
        return s + arb(0, 1) * arb((term(6) * q0 ** 6).upper())
    fac = lambda j: arb(math.factorial(j))
    a = series(lambda k: 1 / fac(2 * k) ** 2)
    b = series(lambda k: 1 / fac(2 * k + 1) ** 2)
    beta = series(lambda k: (2 * k + 1) / fac(2 * k + 1) ** 2)
    gamma = series(lambda k: (2 * k + 2) / fac(2 * k + 2) ** 2)
    den = beta * beta + q * gamma * gamma
    return (a * beta + q * b * gamma) / den, 2 * (b * beta - a * gamma) / den


def rf_skin_large(X: str) -> acb:
    """A complex ball D with G(x) = w/2 + D(x), D(x) in D, for every x >= X (X >= 4); D is close to 1/4.
    Proof. DLMF 10.40.10-12: K_nu(z) = sqrt(pi/(2z)) e^(-z) [sum_(k<l) a_k(nu)/z^k + R_l], with
    |R_l| <= 2 |a_l(nu)| V exp(|nu^2 - 1/4| V1), V <= |z|^-l for |ph z| <= pi/2 and V <= chi(l) |z|^-l for
    pi/2 <= |ph z| <= pi (V1 the same with l = 1), chi(1) = pi/2, chi(2) = 2; a_1 = (4 nu^2 - 1)/8,
    a_2 = (4 nu^2 - 1)(4 nu^2 - 9)/128. DLMF 10.34.2 (m = -1): pi i I_nu(w) = K_nu(w e^(-pi i)) - e^(nu pi i)
    K_nu(w). For ph w = pi/4 the first argument has phase -3 pi/4, so with l = 2 there and l = 1 for K_nu(w):
        I_nu(w) = e^w/sqrt(2 pi w) N_nu,   N_nu = 1 - a_1(nu)/w + E_nu,
        |E_nu| <= 4 |a_2| |w|^-2 exp(|nu^2 - 1/4| (pi/2)/|w|) + e^(-sqrt(2) x) (1 + 2 |a_1| |w|^-1
                  exp(|nu^2 - 1/4|/|w|))        (|w| = x, 2 Re w = sqrt(2) x).
    Then G - w/2 = (w/2)(N_0 - N_1)/N_1 = [1/4 + (w/2)(E_0 - E_1)]/N_1 (a_1(0) = -1/8, a_1(1) = 3/8). The bounds of
    |E_nu| and of x |E_nu| decrease in x for x >= 4, so they are taken at x = X; 1/w = t e^(-i pi/4) with t in
    [0, 1/X]."""
    Xb = arb(X)
    if not Xb >= 4:
        raise ValueError("the large-argument lemma needs X >= 4")
    T = 1 / Xb
    tail = (-arb(2).sqrt() * Xb).exp()

    def E(nu):
        a1 = abs(arb(4 * nu * nu - 1) / 8)
        a2 = abs(arb((4 * nu * nu - 1) * (4 * nu * nu - 9)) / 128)
        v = abs(arb(4 * nu * nu - 1)) / 4
        return arb((4 * a2 * T * T * (v * arb.pi() / 2 * T).exp() + tail * (1 + 2 * a1 * T * (v * T).exp())).upper())
    E0, E1 = E(0), E(1)
    t = rf_hull0(T)
    iw = acb(t / arb(2).sqrt(), -t / arb(2).sqrt())            # 1/w
    disc = lambda rad: acb(arb(0, 1) * rad, arb(0, 1) * rad)
    N1 = 1 - arb(3) / 8 * iw + disc(E1)
    return (arb(1) / 4 + disc(Xb / 2 * (E0 + E1))) / N1


def rf_iec_small_lemma(x0: str, c192="192", c08="0.8") -> dict:
    """A proven bound of |IEC/exact - 1| for 0 < x <= x0: the exact ratio is enclosed by rf_kelvin_small, the formula
    1 + x^4/(192 + 0.8 x^4) on x^4 in [0, x0^4] by ball arithmetic."""
    F, _ = rf_kelvin_small(x0)
    x4 = rf_hull0(arb(x0) ** 4)
    ap = 1 + x4 / (arb(c192) + arb(c08) * x4)
    return {"range": f"0 < x <= {x0}", "bound": rf_up(rf_abs_up(ap / F - 1))}


def rf_aca_y(z: arb, coefs=RF_ACA) -> arb:
    n, c1, c2, e1, e2, e3, cz = (arb(c) for c in coefs)
    return c1 / (1 + c2 * (z ** e1 - z ** (-e2)) ** 2) ** e3


def rf_aca_small_lemma(x0: str, coefs=RF_ACA, sign=1) -> dict:
    """A proven bound of |ACA/exact - 1| for 0 < x <= x0 (needs 0.27445 x0 <= 1).
    Proof. With u = d/(4 delta) and t = u^n: (4 delta/d)(1 - e^-t)^(1/n) = ((1 - e^-t)/t)^(1/n) lies in
    [(1 - t0/2)^(1/n), 1] (1 - t/2 <= (1 - e^-t)/t <= 1). For z <= 1, z^-e2 - z^e1 >= 0 falls as z grows, so y
    grows with z and 0 < y <= y(z0). The exact Theta is enclosed by rf_kelvin_small."""
    n, cz = arb(coefs[0]), arb(coefs[6])
    xb = arb(x0)
    z0 = cz * xb
    if not z0 <= 1:
        raise ValueError("the small-argument lemma needs z0 <= 1")
    _, Th = rf_kelvin_small(x0)
    t0 = (xb * arb(2).sqrt() / 4) ** n
    f0 = ((1 - t0 / 2) ** (1 / n)).union(arb(1))
    y = rf_hull0(rf_aca_y(z0, coefs))
    ap = f0 / (1 + sign * y)
    return {"range": f"0 < x <= {x0}", "bound": rf_up(rf_abs_up(ap / Th - 1))}


def rf_aca_large_lemma(X: str, coefs=RF_ACA, sign=1) -> dict:
    """A proven bound of |ACA/exact - 1| for x >= X (needs 0.27445 X >= 1).
    Proof. Exact: Theta = (8/x^2) Im G = (2 sqrt 2/x)(1 + 2 sqrt 2 Im D/x), D from rf_skin_large (Im(w/2) =
    x/(2 sqrt 2)). Formula: (2 sqrt 2/x) g, g = (1 - e^-t)^(1/n)/(1 + sign y), t = (x sqrt 2/4)^n >= t(X), so
    (1 - e^-t)^(1/n) in [(1 - e^-t(X))^(1/n), 1]; for z >= 1, z^e1 - z^-e2 >= 0 grows with z, so y falls and
    0 < y <= y(z(X))."""
    n, cz = arb(coefs[0]), arb(coefs[6])
    Xb = arb(X)
    z0 = cz * Xb
    if not z0 >= 1:
        raise ValueError("the large-argument lemma needs z(X) >= 1")
    D = rf_skin_large(X)
    ex = 1 + 2 * arb(2).sqrt() * D.imag * rf_hull0(1 / Xb)
    t0 = (Xb * arb(2).sqrt() / 4) ** n
    f0 = ((1 - (-t0).exp()) ** (1 / n)).union(arb(1))
    y = rf_hull0(rf_aca_y(z0, coefs))
    ap = f0 / (1 + sign * y)
    return {"range": f"x >= {X}", "bound": rf_up(rf_abs_up(ap / ex - 1))}
