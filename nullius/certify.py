"""Proven error bounds: the largest error of a formula over a whole range, guaranteed, not sampled.

Nullius's "largest error" is measured at 400 points: strong, but a formula could be worse between two of them.
This module proves a bound instead. It evaluates the pure form's master trees (nullius.pure) with Arb ball
arithmetic (python-flint): every number is a ball, a midpoint and a radius that is guaranteed to contain the true
value, and every operation returns a ball that contains every possible result.

The range of the swept variable (the parameter, or the first input) is split into pieces. On a piece with centre c
and half-width r every quantity is carried as a Taylor model: a polynomial in t = x - c of degree below n, with
tight coefficients, plus a ball that contains everything the polynomial leaves out, for every x of the piece. Sums
and products of models are exact polynomial arithmetic with the cut-off part moved into the ball; a function of a
model is its Taylor polynomial at the model's centre value plus Lagrange's remainder, the n-th Taylor coefficient
of the function as a ball over the model's whole range. Because the polynomials are added and multiplied exactly,
quantities that nearly cancel (as in a Lorenz number at high degeneracy) cancel in the polynomial and not in wide
balls. The error h(x) = formula/exact - 1 is then inside its model's range. A piece is accepted when that range
lies inside the bound, and split in two otherwise. When every piece is accepted, the bound is PROVEN for the whole
range (the other inputs at the stated values). When the error at a single point is certainly above the bound, the
bound is REFUTED, with that point as the witness.

Rigorous pieces beyond plain ball arithmetic, each one a theorem and not an estimate:
  - Fermi-Dirac integrals, polylogarithms of a negative argument and Bessel K over a wide ball: these are monotone,
    so the two end values enclose them (Arb's own polylogarithm and Bessel enclosures are loose on wide balls).
  - an infinite sum whose terms fall off like a power of 1/n: the first N terms one by one, and the rest from the
    terms' Taylor expansion in u = 1/n about u = 0 with Lagrange's remainder over [0, 1/N], summed with Hurwitz
    zeta values: sum_(n>=N) n^-s = zeta(s, N).
  - an integrand with a removable singularity where the integration variable is 0, of the kind (exp(w) - 1)/t^p:
    exp(w) - 1 is rewritten as w * phi(w), phi(w) = (exp(w) - 1)/w entire and enclosed by its series with a proven
    tail, and the powers of t are cancelled exactly, by counting them.
What still cannot be evaluated rigorously (the root of an equation, an integral to infinity, an integrand that
contains the swept variable, a sum whose terms do not fall off like a power of 1/n) is reported as not provable,
never estimated.
"""
from __future__ import annotations

import math
import time
from fractions import Fraction

from flint import acb, acb_series, arb, ctx

PREC = 160            # working bits (about 48 digits)
ORDER = 6             # the order n of the Taylor models
TAIL_TERMS = 12       # terms of the expansion in 1/n used for the rest of an infinite sum


class NotProvable(Exception):
    """The definition uses something Arb cannot yet evaluate rigorously here."""


_CONST = {"pi": lambda: arb.pi(), "E": lambda: arb(1).exp(), "euler_gamma": lambda: arb.const_euler()}
_OO = {"const": "oo"}


def _num(s: str) -> acb:
    q = Fraction(s)
    return acb(arb(q.numerator) / q.denominator)


def _nan() -> acb:
    return acb(arb("nan"))


def _finite(x) -> bool:
    if isinstance(x, acb_series):
        return all(c.is_finite() for c in x.coeffs())
    return x.is_finite()


def _exact_int(z):
    """The whole number an exact ball is, or None."""
    if isinstance(z, acb) and z.imag.is_zero() and z.real.is_exact():
        u = z.real.unique_fmpz()
        if u is not None and arb(u) == z.real:
            return int(u)
    return None


def _real_exact(z) -> bool:
    return isinstance(z, acb) and z.imag.is_zero() and z.real.is_exact()


# ----------------------------------------------------------------------------- monotone special functions


def _mono(f, x: acb) -> acb:
    """f over the real ball x, for an f that is real and monotone there: its two end values enclose it."""
    if not x.imag.is_zero() or x.real.is_exact():
        return f(x)
    lo, hi = f(acb(x.real.lower())), f(acb(x.real.upper()))
    if not (lo.is_finite() and hi.is_finite()):
        return _nan()
    return acb(_real(lo).union(_real(hi)))


def _g(s: acb, eta: acb) -> acb:
    """g_s(eta) = -Li_s(-exp(eta)), so that the Fermi-Dirac integral is F_j = Gamma(j + 1) g_(j+1).
    For real s > 0, g_s(eta) = 1/Gamma(s) * integral_0^oo x^(s-1)/(exp(x - eta) + 1) dx, which increases with eta
    (the integrand does, at every x); g_0 is the logistic function 1/(1 + exp(-eta)), increasing too."""
    f = lambda e: -((-(e.exp())).polylog(s))
    if _real_exact(s) and s.real >= 0:
        return _mono(f, eta)
    return f(eta)


def _g_coefs(s: acb, eta: acb, n: int) -> list:
    """The first n Taylor coefficients of g_s at eta: g_(s-k)(eta)/k!, because d g_s/d eta = g_(s-1).
    Orders 0, -1, -2 ...: derivatives of the logistic function, from its own power series."""
    out, logistic = [], None
    for k in range(n):
        o = s - k
        i = _exact_int(o)
        if i is not None and i <= 0:
            if logistic is None:
                logistic = 1 / (1 + (-acb_series([eta, 1], prec=n)).exp())
            v = logistic[-i] * math.factorial(-i)
        else:
            v = _g(o, eta)
        out.append(v / math.factorial(k))
    return out


def _li(s: acb, z: acb) -> acb:
    """Li_s(z). On the negative real axis and for real s >= 0 it is monotone in z (it is -g_s(log(-z)))."""
    if _real_exact(s) and s.real >= 0 and z.imag.is_zero() and z.real < 0:
        return _mono(lambda w: w.polylog(s), z)
    return z.polylog(s)


def _k(nu: acb, x: acb) -> acb:
    """Bessel K_nu(x). For real nu and x > 0, K_nu(x) = integral_0^oo exp(-x cosh t) cosh(nu t) dt decreases
    with x."""
    if _real_exact(nu) and x.imag.is_zero() and x.real > 0:
        return _mono(lambda w: w.bessel_k(nu), x)
    return x.bessel_k(nu)


def _compose(coefs: list, w: acb_series) -> acb_series:
    """f(w) as a power series, from the Taylor coefficients of f at the constant term of w."""
    cs = w.coeffs() or [acb(0)]
    d = acb_series([acb(0)] + cs[1:], prec=w.prec)        # w minus its constant term, exactly
    out = acb_series([coefs[-1]], prec=w.prec)
    for c in reversed(coefs[:-1]):
        out = out * d + c
    return out


# ----------------------------------------------------------------------------- Taylor models


class _Piece:
    """A piece of the range: the order n and the balls T^k for T = [-r, r], the offset from the centre."""

    def __init__(self, n: int, r: arb):
        self.n = n
        self.T, rk = [acb(1)], arb(1)
        for _ in range(1, 2 * n):
            rk = rk * r
            self.T.append(acb(arb(0, 1) * rk))               # t^k is inside [-r^k, r^k]


def _cut_free(b: acb) -> bool:
    """A ball on which sqrt, log and fractional powers are analytic along the real line: right of 0, or exactly
    real and left of 0 (there they continue analytically along the axis)."""
    return bool(b.real > 0 or (b.imag.is_zero() and b.real < 0))


class TM:
    """A Taylor model on a piece: the value is p[0] + p[1] t + ... + p[n-1] t^(n-1) + (something inside the ball
    e), for every offset t in [-r, r]."""
    __slots__ = ("p", "e", "k")

    def __init__(self, p: list, e: acb, k: _Piece):
        self.p, self.e, self.k = p, e, k

    def spread(self, whole: bool = True) -> acb:
        """A ball that contains value - p[0] on the whole piece (whole False: the polynomial's part of it only)."""
        out = self.e if whole else acb(0)
        for i in range(1, self.k.n):
            out = out + self.p[i] * self.k.T[i]
        return out

    def range(self) -> acb:
        return self.p[0] + self.spread()

    def __add__(self, o):
        if isinstance(o, TM):
            return TM([a + b for a, b in zip(self.p, o.p)], self.e + o.e, self.k)
        if isinstance(o, Jet):
            return NotImplemented
        return TM([self.p[0] + o] + self.p[1:], self.e, self.k)

    __radd__ = __add__

    def __neg__(self):
        return TM([-c for c in self.p], -self.e, self.k)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, Jet):
            return NotImplemented
        if not isinstance(o, TM):
            return TM([c * o for c in self.p], self.e * o, self.k)
        n, T = self.k.n, self.k.T
        low, high = [acb(0)] * n, acb(0)
        for i, a in enumerate(self.p):
            for j, b in enumerate(o.p):
                if i + j < n:
                    low[i + j] = low[i + j] + a * b
                else:
                    high = high + a * b * T[i + j]          # the cut-off part, over the whole piece
        # (P1 + e1)(P2 + e2) = P1 P2 + (P1 + e1) e2 + P2 e1
        return TM(low, high + self.range() * o.e + (o.p[0] + o.spread(False)) * self.e, self.k)

    __rmul__ = __mul__

    def apply(self, fun, guard=None):
        """fun of this model. fun(s, top) takes a power series s = [z, 1] and returns the Taylor series of the
        function at z; top says that only the last coefficient is needed. The Taylor polynomial at the centre
        value plus Lagrange's remainder: fun(z) = sum_(k<n) c_k(z0) (z - z0)^k + R (z - z0)^n, with R inside the
        hull of the n-th coefficient over the segment from z0 to z, and so inside its ball over the range."""
        n = self.k.n
        spread = self.spread()
        rng = self.p[0] + spread
        if not rng.is_finite() or (guard is not None and not guard(rng)):
            raise ValueError("a function is not analytic on the range of its argument on this piece")
        at0 = fun(acb_series([self.p[0], 1], prec=n), False)
        over = fun(acb_series([rng, 1], prec=n + 1), True)
        for s, need in ((at0, n), (over, n + 1)):
            if isinstance(s, acb_series) and s.prec < need:  # never read a coefficient that was cut off as 0
                raise NotProvable("a power series was cut short")
        c = [at0[i] for i in range(n)] if isinstance(at0, acb_series) else [at0] + [acb(0)] * (n - 1)
        top = over[n] if isinstance(over, acb_series) else acb(0)
        if not (top.is_finite() and all(x.is_finite() for x in c)):
            raise ValueError("a function is not enclosed on the range of its argument on this piece")
        d = TM([acb(0)] + self.p[1:], self.e, self.k)
        out = TM([c[n - 1]] + [acb(0)] * (n - 1), acb(0), self.k)
        for x in reversed(c[:n - 1]):
            out = out * d + x
        out.e = out.e + top * spread ** n
        return out

    def inv(self):
        return self.apply(lambda s, top: 1 / s)

    def __truediv__(self, o):
        if isinstance(o, TM):
            return self * o.inv()
        return TM([c / o for c in self.p], self.e / o, self.k)

    def __rtruediv__(self, o):
        return self.inv() * o

    def exp(self):
        return self.apply(lambda s, top: s.exp())

    def log(self):
        return self.apply(lambda s, top: s.log(), _cut_free)

    def sqrt(self):
        return self.apply(lambda s, top: s.sqrt(), _cut_free)

    def __pow__(self, n):
        if isinstance(n, TM):
            return (n * self.log()).exp()
        if isinstance(n, int):
            if n < 0:
                return self.apply(lambda s, top: s ** n)
            if n == 0:
                return TM([acb(1)] + [acb(0)] * (self.k.n - 1), acb(0), self.k)
            out = None
            for bit in bin(n)[2:]:
                if out is not None:
                    out = out * out
                if bit == "1":
                    out = self if out is None else out * self
            return out
        return self.apply(lambda s, top: s ** n, _cut_free)

    def __rpow__(self, o):
        return (self * acb(o).log()).exp()


# ----------------------------------------------------------------------------- power series with a valuation
# For a bound variable t (the index of a sum through u = 1/n, or an integration variable near 0): a value is kept
# as t^v * U, v a whole number and U a truncated power series in the offset from a base ball, held as a list of
# ring elements (balls, or power series in the swept variable). Powers of t then cancel exactly, by counting.


def _ps_mul(a, b, m):
    out = []
    for k in range(m):
        s = a[0] * b[k]
        for i in range(1, k + 1):
            s = s + a[i] * b[k - i]
        out.append(s)
    return out


def _ps_inv(a, m):
    i0 = 1 / a[0]
    out = [i0]
    for k in range(1, m):
        s = a[1] * out[k - 1]
        for i in range(2, k + 1):
            s = s + a[i] * out[k - i]
        out.append(-(i0 * s))
    return out


def _ps_pow(a, q: Fraction, m, an):
    """a^q for a rational q, from a p' = q a' p; the constant term of a must not contain 0."""
    e = acb(arb(q.numerator) / q.denominator)
    p0 = a[0].pow(e, analytic=True) if (an and isinstance(a[0], acb)) else a[0] ** e
    i0 = 1 / a[0]
    out = [p0]
    for k in range(1, m):
        s = None
        for i in range(1, k + 1):
            w = q * i - (k - i)
            term = (a[i] * out[k - i]) * w.numerator / w.denominator
            s = term if s is None else s + term
        out.append(i0 * s / k)
    return out


def _ps_exp(a, m):
    out = [a[0].exp()]
    for k in range(1, m):
        s = None
        for i in range(1, k + 1):
            term = (a[i] * out[k - i]) * i
            s = term if s is None else s + term
        out.append(s / k)
    return out


def _ps_log(a, m, an):
    i0 = 1 / a[0]
    out = [a[0].log(analytic=True) if (an and isinstance(a[0], acb)) else a[0].log()]
    for k in range(1, m):
        s = a[k]
        for i in range(1, k):
            s = s - (out[i] * a[k - i]) * i / k
        out.append(i0 * s)
    return out


def _phi_coef(z: acb, j: int) -> acb:
    """The j-th Taylor coefficient at z of phi(z) = (exp(z) - 1)/z, for |z| <= 1:
    phi^(j)(z)/j! = 1/j! * sum_k z^k/(k! (j + k + 1)), from phi(z) = integral_0^1 exp(s z) ds.
    The terms from k = K on are at most |z|^K exp(|z|)/(K! (j + K + 1)) in all, because k! >= K! (k - K)!."""
    K = 50
    s, p = acb(0), acb(1)
    for k in range(K):
        s = s + p / (math.factorial(k) * (j + k + 1))
        p = p * z
    a = arb(z.abs_upper())
    bound = arb((a ** K * a.exp() / (math.factorial(K) * (j + K + 1))).upper())
    return (s + acb(arb(0, 1), arb(0, 1)) * bound) / math.factorial(j)


def _phi(w: list, m: int) -> list:
    """phi(w) = (exp(w) - 1)/w for a power series w with ball coefficients."""
    if not all(isinstance(c, acb) for c in w):
        raise NotProvable("exp(w) - 1 near w = 0 with the swept variable inside")
    if w[0].abs_lower() > 0.5:                              # away from 0: as written
        e = _ps_exp(w, m)
        return _ps_mul([e[0] - 1] + e[1:], _ps_inv(w, m), m)
    if not w[0].abs_upper() <= 1:
        return [_nan()] * m
    d = [acb(0)] + w[1:]
    out = [_phi_coef(w[0], m - 1)] + [acb(0)] * (m - 1)
    for j in range(m - 2, -1, -1):
        out = _ps_mul(out, d, m)
        out[0] = out[0] + _phi_coef(w[0], j)
    return out


class _Var:
    """A bound variable t near a base ball: the series of t itself, the series length, whether t > 0, and whether
    an integrator needs the result to be analytic on the ball."""

    def __init__(self, base, m: int, positive: bool, an: bool = False):
        self.m, self.positive, self.an = m, positive, an
        self.t = ([base, acb(1)] + [acb(0)] * m)[:m]
        self.one = [acb(1)] + [acb(0)] * (m - 1)
        self._powers = {0: self.one, 1: self.t}

    def power(self, d: int) -> list:
        if d not in self._powers:
            self._powers[d] = _ps_mul(self.power(d - 1), self.t, self.m)
        return self._powers[d]


class Jet:
    """t^v * U for a bound variable t (see _Var)."""
    __slots__ = ("v", "u", "k", "expo")

    def __init__(self, v: int, u: list, k: _Var, expo=None):
        self.v, self.u, self.k, self.expo = v, u, k, expo     # expo: this is exp(expo), expo vanishing at t = 0

    def _lift(self, o):
        if isinstance(o, Jet):
            return o
        return Jet(0, [o] + [acb(0)] * (self.k.m - 1), self.k)

    def series(self, d: int = None) -> list:
        """U times t^d (d = v: the value itself, for v >= 0)."""
        d = self.v if d is None else d
        if d < 0:
            raise ValueError("a pole at the bound variable's singular point")
        return self.u if d == 0 else _ps_mul(self.u, self.k.power(d), self.k.m)

    def __add__(self, o):
        o = self._lift(o)
        v = min(self.v, o.v)
        return Jet(v, [x + y for x, y in zip(self.series(self.v - v), o.series(o.v - v))], self.k)

    __radd__ = __add__

    def __neg__(self):
        return Jet(self.v, [-c for c in self.u], self.k)

    def __mul__(self, o):
        if isinstance(o, Jet):
            return Jet(self.v + o.v, _ps_mul(self.u, o.u, self.k.m), self.k)
        return Jet(self.v, [c * o for c in self.u], self.k)

    __rmul__ = __mul__

    def __pow__(self, n):
        if isinstance(n, Fraction):
            return self.powq(n)
        if not isinstance(n, int):
            raise NotProvable("a power of the bound variable that is not a fixed number")
        u, m = self.k.one, self.k.m
        base = self.u if n >= 0 else _ps_inv(self.u, m)
        for _ in range(abs(n)):
            u = _ps_mul(u, base, m)
        return Jet(self.v * n, u, self.k)

    def __rpow__(self, o):
        raise NotProvable("a power with the bound variable in the exponent")

    def powq(self, q: Fraction):
        if q.denominator == 1:
            return self ** int(q)
        if self.v and (not self.k.positive or (self.v * q).denominator != 1):
            raise NotProvable("a fractional power of the bound variable at its singular point")
        return Jet(int(self.v * q), _ps_pow(self.u, q, self.k.m, self.k.an), self.k)

    def fn(self, f: str):
        if f == "sqrt":
            return self.powq(Fraction(1, 2))
        if f == "exp":
            if self.v < 0:
                raise NotProvable("exp() of something unbounded at the bound variable's singular point")
            return Jet(0, _ps_exp(self.series(), self.k.m), self.k, expo=self if self.v >= 1 else None)
        if f == "log":
            if self.v:
                raise NotProvable("log() of something that vanishes or is unbounded at the bound variable's "
                                  "singular point")
            return Jet(0, _ps_log(self.u, self.k.m, self.k.an), self.k)
        raise NotProvable(f"{f}() of the bound variable at its singular point has no rigorous evaluation here yet")

    def expm1(self):
        """exp(w) - 1 = w * phi(w), for this = exp(w) with w vanishing at t = 0."""
        w = self.expo
        return Jet(w.v, _ps_mul(w.u, _phi(w.series(), self.k.m), self.k.m), self.k)


def _pair_expm1(a: list) -> list:
    """In a sum: every exp(w) with w vanishing at the singular point, paired with a term -1, becomes w * phi(w)."""
    a = list(a)
    while True:
        e = next((i for i, x in enumerate(a) if isinstance(x, Jet) and x.expo is not None), None)
        o = next((i for i, x in enumerate(a) if isinstance(x, acb) and x.is_exact() and x == -1), None)
        if e is None or o is None:
            return a
        a[e] = a[e].expm1()
        del a[o]


# ----------------------------------------------------------------------------- sums and integrals

_ZETA = {}


def _hurwitz(s: int, n: int) -> acb:
    """sum_(k >= n) k^-s"""
    key = (s, n, ctx.prec)
    if key not in _ZETA:
        _ZETA[key] = acb(s).zeta(acb(n))
    return _ZETA[key]


def _tail(body: dict, env: dict, var: str, n: int, m: int = TAIL_TERMS):
    """sum_(k >= n) body(k), rigorously, for terms that are a power series in u = 1/k times u^v, v >= 2.
    body(1/u) = u^v (c_0 + c_1 u + ... + c_(m-1) u^(m-1) + R(u) u^m), with c_j the Taylor coefficients at u = 0 and
    R(u), by Lagrange, inside the m-th coefficient taken over the ball [0, 1/n]. Summed over k >= n with
    sum k^-s = zeta(s, n): the c_j exactly, the remainder as its ball times zeta(v + m, n) (a ball is convex).
    Returns (the tail, the remainder's part of it)."""
    def run(base, length):
        k = _Var(base, length, True)
        j = ball(body, {**env, var: Jet(-1, k.one, k)})
        if not isinstance(j, Jet):
            raise NotProvable("an infinite sum whose terms do not depend on its index")
        return j
    at0 = run(acb(0), m)
    if at0.v < 2:
        raise NotProvable(f"an infinite sum whose terms do not fall off like 1/n^2 or faster (they go like "
                          f"n^{-at0.v})")
    over = run(acb(arb(0).union(arb(1) / n)), m + 1)
    v = at0.v
    rem = over.u[m] * _hurwitz(v + m, n)
    out = rem
    for j in range(m):
        out = out + at0.u[j] * _hurwitz(v + j, n)
    return out, rem


def _negligible(rem, out) -> bool:
    """The remainder's part is far inside the sum's own radius, or below 2^-64 of the sum."""
    def one(r, o):
        if not (r.is_finite() and o.is_finite()):
            return False
        size = r.abs_upper()
        return bool(size <= o.abs_lower() * arb(2) ** -64 or size <= o.rad() / 16)
    if isinstance(out, acb_series):
        return all(one(rem[i], out[i]) for i in range(out.prec))
    return one(rem, out)


def _nsum(t: dict, env: dict, an: bool):
    if an:
        return _nan()
    if any(isinstance(v, Jet) for v in env.values()):
        raise NotProvable("a sum inside an integral or another sum")
    var = t["var"]
    body, lo_t, hi_t = t["args"]
    moving = [k for k in sorted(_syms(body) - {var}) if isinstance(env.get(k), TM)]
    if len(moving) > 1:
        raise NotProvable("a sum that depends on the swept variable through more than one quantity")
    if moving:                                              # the sum as a function of that one quantity
        q = moving[0]
        return env[q].apply(lambda s, top: _nsum(t, {**env, q: s}, an))
    lo = _exact_int(ball(lo_t, env))
    if lo is None:
        raise NotProvable("a sum that does not start at a whole number")
    term = lambda k: ball(body, {**env, var: acb(k)})
    if hi_t != _OO:
        hi = _exact_int(ball(hi_t, env))
        if hi is None or hi - lo > 100000:
            raise NotProvable("a sum that does not end at a whole number, or of more than 100000 terms")
        out = acb(0)
        for k in range(lo, hi + 1):
            out = out + term(k)
        return out
    head, k, n = acb(0), lo, max(lo, 0) + 16
    for step in range(4):                                   # the first N terms one by one; N grows until the
        while k < n:                                        # rest's remainder no longer matters
            head = head + term(k)
            k += 1
        last = step == 3
        try:
            tail, rem = _tail(body, env, var, n)
        except (ValueError, ZeroDivisionError):
            if last:
                raise
            n *= 4
            continue
        out = head + tail
        if last or _negligible(rem, out):
            break
        n *= 4
    if not _finite(out):
        raise ValueError("the sum is not enclosed on this piece")
    return out


def _syms(t) -> set:
    if "sym" in t:
        return {t["sym"]}
    out = set()
    for x in t.get("args", []):
        out |= _syms(x)
    return out


def _integrand(body: dict, env: dict, var: str, x: acb, an: bool) -> acb:
    """The integrand on the ball x. Where plain ball arithmetic fails on a ball that contains 0 (0/0 at a removable
    singularity), it is evaluated again with the powers of the variable counted and cancelled exactly."""
    try:
        v = ball(body, {**env, var: x}, an)
    except (ValueError, ZeroDivisionError):
        v = _nan()
    if v.is_finite() or not x.contains(0):
        return v
    try:
        j = ball(body, {**env, var: Jet(1, [acb(1)], _Var(x, 1, False, an))}, an)
        return j.series()[0] if isinstance(j, Jet) else j
    except (ValueError, ZeroDivisionError, NotProvable):
        return _nan()


def _integral(t: dict, env: dict, an: bool):
    if an:
        return _nan()
    if any(isinstance(v, Jet) for v in env.values()):
        raise NotProvable("an integral inside an integral or a sum")
    var = t["var"]
    body, lo_t, hi_t = t["args"]
    lo, hi = ball(lo_t, env), ball(hi_t, env)
    if any(isinstance(env.get(k), (TM, acb_series)) for k in _syms(body) - {var}):
        raise NotProvable("an integrand that depends on the swept variable")
    if isinstance(lo, acb_series) or isinstance(hi, acb_series):
        raise NotProvable("an integral whose limit depends on the swept variable inside a sum")
    lo0, hi0 = (x.p[0] if isinstance(x, TM) else x for x in (lo, hi))
    refused = []

    def g_(x, analytic):
        try:
            return _integrand(body, env, var, x, bool(analytic))
        except NotProvable as exc:                          # not through Arb's integrator: raised again below
            refused.append(exc)
            return _nan()
    out = acb.integral(g_, lo0, hi0)
    if refused:
        raise refused[0]
    if not out.is_finite():
        raise NotProvable("the integral could not be enclosed (a singular point in the range)")

    def moved(s, top):                                      # integral from b0 to b of g, as a series at b:
        g = ball(body, {**env, var: acb_series([s[0], 1], prec=max(s.prec - 1, 1))})   # d/db = g(b)
        return acb_series([acb(0)] + [(g[k - 1] if isinstance(g, acb_series) else (g if k == 1 else acb(0))) / k
                                      for k in range(1, s.prec)], prec=s.prec)
    for lim, sign in ((hi, 1), (lo, -1)):                   # a limit that moves with the swept variable
        if isinstance(lim, TM):
            out = out + sign * lim.apply(moved)
    return out


# ----------------------------------------------------------------------------- the evaluator


def ball(t: dict, env: dict, an: bool = False):
    """The value of a master tree with every symbol given in env: as a ball when every symbol is a ball; as a power
    series (acb_series) when a symbol is given as a series; as a Taylor model (TM) on a piece of the range when the
    swept variable is given as one; as a Jet when a bound variable is.
    an: an integrator needs the value to be analytic on the ball (anything else must come back not finite)."""
    if "num" in t:
        return _num(t["num"])
    if "const" in t:
        if t["const"] == "oo":
            raise NotProvable("an infinite limit")
        return acb(_CONST[t["const"]]())
    if "sym" in t:
        if t["sym"] not in env:
            raise NotProvable(f"no value for the symbol {t['sym']}")
        return env[t["sym"]]
    if "op" in t:
        if t["op"] == "^":
            base, e = ball(t["args"][0], env, an), t["args"][1]
            if "num" in e:
                q = Fraction(e["num"])
                if q.denominator == 1:
                    return base ** int(q)                   # integer powers: exact rules, no logarithm
                if isinstance(base, Jet):
                    return base.powq(q)
                ex = _num(e["num"])
            else:
                ex = ball(e, env, an)
            if isinstance(base, Jet) or isinstance(ex, Jet):
                raise NotProvable("a power of the bound variable that is not a fixed number")
            if an and isinstance(base, acb) and isinstance(ex, acb):
                return base.pow(ex, analytic=True)
            if isinstance(ex, TM) and not isinstance(base, TM):
                return (ex * base.log()).exp()
            return base ** ex
        a = [ball(x, env, an) for x in t["args"]]
        if t["op"] == "+":
            if any(isinstance(x, Jet) for x in a):
                a = _pair_expm1(a)
            out = a[0]
            for x in a[1:]:
                out = out + x
            return out
        out = a[0]
        for x in a[1:]:
            out = out * x
        return out
    f, a = t["fn"], t["args"]
    if f == "nsum":
        return _nsum(t, env, an)
    if f == "integral":
        return _integral(t, env, an)
    if f == "root":
        raise NotProvable("root() has no rigorous evaluation here yet")
    x = [ball(v, env, an) for v in a]
    u = x[-1]
    if any(isinstance(v, Jet) for v in x):
        if len(x) != 1:
            raise NotProvable(f"{f}() of the bound variable at its singular point has no rigorous evaluation here "
                              "yet")
        return u.fn(f)
    if any(isinstance(v, (TM, acb_series)) for v in x[:-1]):
        raise NotProvable(f"an order of {f}() that depends on the swept variable")
    if isinstance(u, TM):
        if f in ("asin", "acos"):
            raise NotProvable(f"{f}() of the swept variable")
        return u.apply(lambda s, top: _fn(f, x[:-1], s, False), _GUARD.get(f))
    return _fn(f, x[:-1], u, an)


_GUARD = {"log": _cut_free, "sqrt": _cut_free,              # where each function is analytic along the real line
          "atan": lambda b: bool(abs(b.imag) < 1), "lambertw": lambda b: bool(b.real > -0.36),
          "polylog": lambda b: bool(b.real < 1), "fermi": lambda b: bool(abs(b.imag) < 3),
          "besselk": lambda b: bool(b.real > 0)}


def _fn(f: str, orders: list, u, an: bool):
    """A function of a ball, or of a power series (then: its Taylor series)."""
    ser = isinstance(u, acb_series)
    if f == "exp":
        return u.exp()
    if f == "log":
        return u.log(analytic=True) if (an and not ser) else u.log()
    if f == "sqrt":
        return u.sqrt(analytic=True) if (an and not ser) else u.sqrt()
    if f in ("sin", "cos", "tan", "gamma", "erf", "erfc", "zeta"):       # entire or meromorphic
        return getattr(u, f)()
    if f in ("sinh", "cosh", "tanh"):
        if not ser:
            return getattr(u, f)()
        if f == "tanh":
            e = (2 * u).exp()
            return (e - 1) / (e + 1)
        e = u.exp()
        return (e - 1 / e) / 2 if f == "sinh" else (e + 1 / e) / 2
    if an:                                                  # branch cuts, or not analytic at all
        return _nan()
    if f in ("atan", "lambertw"):
        return getattr(u, f)()
    if f in ("asin", "acos"):
        if ser:
            raise NotProvable(f"{f}() of the swept variable")
        return getattr(u, f)()
    if f == "abs":
        if not ser:
            return acb(abs(u))
        if u[0].real > 0:
            return u
        if u[0].real < 0:
            return -u
        raise ValueError("abs() at a possible kink")
    if f == "fermi":                                        # F_j(eta) = Gamma(j + 1) g_(j+1)(eta)
        gj = (orders[0] + 1).gamma()
        return gj * (_compose(_g_coefs(orders[0] + 1, u[0], u.prec), u) if ser else _g(orders[0] + 1, u))
    if f == "polylog":                                      # in w = log z: d Li_s/dw = Li_(s-1)
        if not ser:
            return _li(orders[0], u)
        return _compose([_li(orders[0] - k, u[0]) / math.factorial(k) for k in range(u.prec)], u.log())
    if f == "besselk":
        if not ser:
            return _k(orders[0], u)
        coefs = []                                          # K_nu' = -(K_(nu-1) + K_(nu+1))/2, k times over
        for k in range(u.prec):
            s = acb(0)
            for i in range(k + 1):
                s = s + math.comb(k, i) * _k(orders[0] - k + 2 * i, u[0])
            coefs.append(s * (-1) ** k / (2 ** k * math.factorial(k)))
        return _compose(coefs, u)
    raise NotProvable(f"{f}() has no rigorous evaluation here yet")


def _real(z: acb) -> arb:
    if not z.imag.contains(0):
        raise NotProvable("the value is not real on this piece")
    return z.real


def _const_balls(names) -> dict:
    """The SI constants as balls that contain their exact values."""
    import mpmath as mp
    from .spec import constant
    out = {}
    for c in names:
        v = constant(c, 60)
        mid = arb(mp.nstr(v, 55))                          # 55-digit midpoint
        out[c] = acb(mid + arb(0, 1) * abs(mid) * arb("1e-50"))     # a relative radius covering the rounding
    return out


def _variable(c: arb, r: arb, order: int) -> TM:
    """The swept variable on the piece [c - r, c + r], as a Taylor model: c + t."""
    k = _Piece(order, r)
    return TM(([acb(c), acb(1)] + [acb(0)] * order)[:order], k.T[1] if order == 1 else acb(0), k)


def _error(ex, formula, env: dict):
    """formula/exact - 1 with the symbols as given in env: a ball, or a Taylor model on a piece."""
    env = dict(env)
    if isinstance(ex, dict) and "parameter" in ex:
        for k, t in ex["inputs"].items():
            env[k] = ball(t, env)
        y = ball(ex["target"], env)
    else:
        y = ball(ex, env)
    h = ball(formula["definition"], env) / y - 1
    if isinstance(h, TM):
        h = h.range()
    if not h.is_finite():
        raise ValueError("not enclosed on this piece")
    return _real(h)


def _up(x: arb) -> float:
    """A float that is certainly not below the ball."""
    return math.nextafter(float(x.upper()), math.inf)


def prove(pure_entry: dict, formula: dict, bound: float, sweep: tuple[str, float, float], fixed: dict,
          max_pieces: int = 20000, seconds: float = 600, order: int = ORDER, scout: int = 33) -> dict:
    """Prove |formula / exact - 1| <= bound for the swept variable in [lo, hi], the other inputs at `fixed`.
    pure_entry: the exact definition's pure form; formula: a pure form of a formula on record (its fitted constants,
    if any, under "fitted"). The result says proven True, or False with the reason; "refuted" when the bound is
    certainly false, with the point where the error is certainly larger."""
    ctx.prec = PREC
    ctx.cap = max(ctx.cap, order + 2)
    if order < 1:
        raise ValueError("the order must be at least 1")
    ex = pure_entry["definition"]
    consts = _const_balls(set(pure_entry["constants"]) | set(formula["constants"]))
    fitted = {k: acb(arb(str(v))) for k, v in (formula.get("fitted") or {}).items()}
    name, lo, hi = sweep
    start = time.time()
    base = {**consts, **fitted, **{k: acb(arb(str(v))) for k, v in fixed.items()}}
    pieces, accepted, worst, least = [(arb(lo), arb(hi))], 0, arb(0), arb(0)

    def refuted(at: arb, here: arb) -> dict:
        return {"proven": False, "refuted": True, "pieces_accepted": accepted,
                "error_at_least": float(here.lower()), "witness": {name: float(at.mid())},
                "reason": f"the bound is false: at {name} = {float(at.mid()):.12g} the error is at least "
                          f"{float(here.lower()):.6g}"}
    # first the error at single points, each a proven value: the two ends and points spread evenly and (for a
    # positive range) geometrically between them. A bound that is false is usually refuted here, at once.
    span, steps = arb(hi) - arb(lo), max(scout - 1, 1)
    points = [arb(lo), arb(hi)] + [arb(lo) + span * i / steps for i in range(1, steps)]
    if lo > 0 and scout > 1:
        points += [arb(lo) * ((arb(hi) / arb(lo)).log() * i / steps).exp() for i in range(1, steps)]
    for at in points if scout else ():
        try:
            here = abs(_error(ex, formula, {**base, name: acb(at)}))
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if here.lower() > bound:
            return refuted(at, here)
        if here.lower() > least.lower():
            least = here
    while pieces:
        if time.time() - start > seconds or accepted + len(pieces) > max_pieces:
            return {"proven": False, "reason": f"not settled within {seconds:g} s / {max_pieces} pieces",
                    "pieces_accepted": accepted, "pieces_left": len(pieces),
                    "error_at_least": float(least.lower())}
        a, b = pieces.pop()
        c, r = (a + b) / 2, arb(((b - a) / 2).upper())
        try:
            here = abs(_error(ex, formula, {**base, name: acb(c)}))    # the error at the centre, tightly
            if here.lower() > bound:                                    # certainly above the bound: refuted
                return refuted(c, here)
            if here.lower() > least.lower():
                least = here
            err = abs(_error(ex, formula, {**base, name: _variable(c, r, order)}))    # ... and over the piece
        except NotProvable:
            raise
        except (ValueError, ZeroDivisionError, OverflowError):         # a division by a ball that contains zero,
            err = arb("inf")                                           # and the like: split the piece
        if err.is_finite() and err.upper() <= bound:
            accepted += 1
            if err.upper() > worst.upper():
                worst = arb(err.upper())
            continue
        if (b - a).upper() < arb(10) ** -30:
            return {"proven": False, "reason": f"a piece near {name} = {float(a.mid()):.6g} cannot be settled: the "
                    "bound is not met there, or the arithmetic cannot separate it", "pieces_accepted": accepted,
                    "error_at_least": float(least.lower())}
        m = (a + b) / 2
        pieces += [(a, m), (m, b)]
    return {"proven": True, "bound": bound, "largest_enclosed_error": _up(worst), "pieces": accepted,
            "error_at_least": float(least.lower()), "order": order,
            "range": {name: [lo, hi]}, "fixed": fixed, "seconds": round(time.time() - start, 1)}


def _round_up(x: float, digits: int = 2) -> float:
    """x rounded up to so many significant digits."""
    from decimal import ROUND_CEILING, Decimal
    d = Decimal(repr(float(x)))
    return float(d.quantize(Decimal(1).scaleb(d.adjusted() - digits + 1), rounding=ROUND_CEILING))


def _fitted(best: dict) -> dict:
    """The values of a formula's fitted constants: the ones its test values were computed with."""
    names = [k for k, v in best.get("symbols", {}).items() if v.get("meaning") == "fitted constant"]
    out = {}
    for k in names:
        seen = {tv["at"][k] for tv in best.get("test_values", []) if k in tv.get("at", {})}
        if len(seen) != 1:
            raise NotProvable(f"the fitted constant {k} has no single value on record")
        out[k] = seen.pop()
    return out


def for_library(ledger_dir, log=print, seconds: float = 900, only=None) -> dict:
    """For every pure form with a formula on record: the tightest error bound Nullius can PROVE for its most exact
    formula over the spec's range. Writes <ledger>/library/certified/<id>.json. only: the ids to do (all if None)."""
    import json
    from pathlib import Path
    from .spec import Spec
    ledger_dir = Path(ledger_dir)
    out_dir = ledger_dir / "library" / "certified"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {p.stem: p for p in (ledger_dir / "library" / "specs").glob("**/*.json")}
    results = {}
    for p in sorted((ledger_dir / "library" / "pure").glob("*.json")):
        try:
            entry = json.loads(p.read_text())
        except ValueError:                                  # a file being rewritten right now: not certified this run
            log(f"  {p.stem}: skipped, its pure form could not be read")
            continue
        sid = entry["id"]
        if not entry.get("formulas_on_record") or sid not in specs or (only and sid not in only):
            continue
        sp_ = Spec.load(specs[sid])
        best = entry["formulas_on_record"][0]
        measured = best["largest_error_at_test_points"]
        if measured < 1e-25:
            rec = {"id": sid, "formula": best["record"], "proven": True, "bound": 0.0, "note":
                   "the formula is the exact definition itself"}
        else:
            if sp_.param:
                sweep = (sp_.param, *sp_.data["exact"]["range"])
                fixed = {i["name"]: i["range"][0] for i in sp_.independent}
            else:
                first = sp_.independent[0]
                sweep = (first["name"], *first["range"])
                fixed = {i["name"]: i["range"][0] for i in sp_.independent[1:]}
            rec = {"id": sid, "formula": best["record"], "fingerprint": best["fingerprint"], "proven": False,
                   "measured_at_test_points": measured}
            rec["attempts"] = []

            def attempt(bound):
                r = prove(entry["exact_definition"], {**best, "fitted": fitted}, bound, sweep, fixed,
                          max_pieces=400000, seconds=seconds)
                rec["attempts"].append({"bound": bound, "proven": r["proven"], **({} if r["proven"] else
                                        {"why_not": r["reason"]})})
                return r
            try:
                fitted = _fitted(best)
                if fitted:
                    rec["fitted"] = fitted
                floor = 0.0                                 # the error is proven to be at least this somewhere
                for factor in (1.2, 2, 5, 20, 20, 20):
                    # from the test points; and never below what an earlier attempt proved the error to reach
                    bound = _round_up(max(measured * factor, floor * 1.1))
                    if any(x["bound"] == bound for x in rec["attempts"]):
                        continue
                    r = attempt(bound)
                    floor = max(floor, r.get("error_at_least", 0.0))
                    if r["proven"]:
                        rec.update(r)
                        rec.pop("reason", None)             # a failed tighter attempt is history, not a doubt
                        break
                    rec["reason"] = r["reason"]
                # the proof itself says how large the error really gets (floor): try to prove a bound just above it
                for margin in (1.02, 1.1) if rec.get("proven") and floor > 1e-25 else ():
                    tighter = _round_up(floor * margin)
                    if tighter >= rec["bound"] or any(x["bound"] == tighter for x in rec["attempts"]):
                        continue
                    r = attempt(tighter)
                    if r["proven"]:
                        rec.update(r)
                        break
            except NotProvable as exc:
                if not rec.get("proven"):
                    rec["reason"] = f"not yet provable: {exc}"
            except Exception as exc:  # noqa: BLE001 - a failure of the prover is never a proof
                if not rec.get("proven"):
                    rec["reason"] = f"not proven: the prover failed ({type(exc).__name__}: {str(exc)[:160]})"
            if rec.get("proven") and sp_.param:
                lo_x, _ = sp_.value({**fixed, sp_.param: sweep[1]})
                hi_x, _ = sp_.value({**fixed, sp_.param: sweep[2]})
                rec["covers"] = {k: sorted([float(lo_x[k]), float(hi_x[k])]) for k in sp_.dependent}
        rec["method"] = ("Arb ball arithmetic (python-flint), Taylor form: on every piece of the range, the error's "
                         "Taylor coefficients at the centre plus a ball bound of the next coefficient over the "
                         "piece (Lagrange's remainder); infinite sums by their first terms plus a proven bound "
                         "of the rest; monotone special functions enclosed by their end values")
        rec["certified"] = time.strftime("%Y-%m-%d")
        (out_dir / f"{sid}.json").write_text(json.dumps(rec, indent=1) + "\n")
        results[sid] = rec
        log(f"  {sid}: " + (f"PROVEN: error <= {rec['bound']:.2g} ({rec.get('pieces', 0)} pieces)" if rec.get("proven")
                             else rec.get("reason", "not proven")))
    return results
