"""Proven values: a master tree (nullius.pure) at one exact point, in ball arithmetic (Arb, through python-flint).

Every number is a ball, a midpoint and a radius guaranteed to contain the true value, and every step returns a ball
that contains every value the step could give. The last ball is therefore a proof: the true value lies between its
two ends. enclose() raises the working precision until every number in the ball rounds to the same decimal of the
digits asked for, so that each of those digits is proven. Inputs are exact fractions (a test input is a decimal, and
a decimal is a fraction); no float64 number is ever involved.

What is a theorem here and not an estimate:
  - an integral over a range on which the integrand is analytic: Arb's own integrator (it asks for analyticity
    explicitly, and every function with a branch cut answers "not a number" unless its argument is certainly clear of
    the cut, so a cut is never crossed unnoticed);
  - an integral up to a point where the integrand is singular or 0/0, or up to infinity, and the tail of an infinite
    sum: the end piece is enclosed from the integrand's expansion at that end (class Lead): finitely many terms
    c * t^p with proven coefficients, plus a remainder that is bounded for every point of the piece, times, where it
    has one, an exponential that is bounded the same way. The terms are integrated (or summed, with Hurwitz zeta
    values) exactly, the remainder as its ball;
  - the root of an equation: searched for numerically, then proven by the interval Newton step: on a small interval
    the derivative is certainly not zero, so there is at most one root, and the step maps the interval into itself,
    so there is one. The ball returned contains it.
Anything else raises NotProvable, with the reason. Nothing is ever estimated and called proven.
"""
from __future__ import annotations

import json
import math
import time
from decimal import Decimal
from fractions import Fraction

from .certify import NotProvable, _g_coefs      # certify says how to install python-flint if it is missing
from .pure import substitute, uses
from .testvalues import CTX, rounded

from flint import acb, arb, arb_series, ctx, fmpq, fmpz

F0, F1, HALF = Fraction(0), Fraction(1), Fraction(1, 2)
MAX_BITS = 6000
MAX_TERMS = 400_000          # terms of one finite sum, or of the head of an infinite one


class OutOfTime(NotProvable):
    """The proof was stopped by its time limit: it says nothing about the value."""


class NoRule(NotProvable):
    """There is no rigorous rule here for an expression: trying again further out, or with more digits, cannot help."""


# ---------------------------------------------------------------------------------------------- small tree builders
def _num(q) -> dict:
    q = Fraction(q)
    return {"num": str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"}


def _add(*a) -> dict:
    a = [x for x in a if x != {"num": "0"}]
    return {"num": "0"} if not a else a[0] if len(a) == 1 else {"op": "+", "args": list(a)}


def _mul(*a) -> dict:
    if any(x == {"num": "0"} for x in a):
        return {"num": "0"}
    a = [x for x in a if x != {"num": "1"}]
    return {"num": "1"} if not a else a[0] if len(a) == 1 else {"op": "*", "args": list(a)}


def _pow(b, e) -> dict:
    return {"op": "^", "args": [b, e if isinstance(e, dict) else _num(e)]}


def _fn(f, *a) -> dict:
    return {"fn": f, "args": list(a)}


def diff(t: dict, x: str) -> dict:
    """The derivative of a tree with respect to the symbol x, as a tree."""
    if not uses(t, x):
        return _num(0)
    if "sym" in t:
        return _num(1)
    a = t["args"]
    if t.get("op") == "+":
        return _add(*[diff(y, x) for y in a])
    if t.get("op") == "*":
        return _add(*[_mul(*a[:i], diff(y, x), *a[i + 1:]) for i, y in enumerate(a) if uses(y, x)])
    if t.get("op") == "^":
        b, e = a
        out = []
        if uses(b, x):
            out.append(_mul(e, _pow(b, _num(Fraction(e["num"]) - 1) if "num" in e else _add(e, _num(-1))), diff(b, x)))
        if uses(e, x):
            out.append(_mul(t, _fn("log", b), diff(e, x)))
        return _add(*out)
    f = t["fn"]
    if f == "integral":
        body, lo, hi = a
        v = t["var"]
        out = []
        if uses(body, x):
            out.append({"fn": f, "var": v, "args": [diff(body, x), lo, hi]})
        if uses(hi, x):
            out.append(_mul(substitute(body, v, hi), diff(hi, x)))
        if uses(lo, x):
            out.append(_mul(_num(-1), substitute(body, v, lo), diff(lo, x)))
        return _add(*out)
    if f == "nsum":
        if uses(a[1], x) or uses(a[2], x):
            raise NotProvable("the derivative of a sum with respect to its limits")
        return {"fn": f, "var": t["var"], "args": [diff(a[0], x), a[1], a[2]]}
    if f in ("root", "nprod"):
        raise NotProvable(f"the derivative of {f}()")
    if any(uses(y, x) for y in a[:-1]):
        raise NotProvable(f"the derivative of {f}() with respect to its order")
    u, du = a[-1], diff(a[-1], x)
    one = _num(1)

    def sq(y):
        return _pow(y, 2)
    table = {
        "exp": lambda: t, "log": lambda: _pow(u, -1), "sqrt": lambda: _mul(_num(HALF), _pow(u, _num(-HALF))),
        "sin": lambda: _fn("cos", u), "cos": lambda: _mul(_num(-1), _fn("sin", u)),
        "tan": lambda: _add(one, sq(t)), "tanh": lambda: _pow(_fn("cosh", u), -2),
        "sinh": lambda: _fn("cosh", u), "cosh": lambda: _fn("sinh", u),
        "atan": lambda: _pow(_add(one, sq(u)), -1), "atanh": lambda: _pow(_add(one, _mul(_num(-1), sq(u))), -1),
        "asin": lambda: _pow(_add(one, _mul(_num(-1), sq(u))), _num(-HALF)),
        "acos": lambda: _mul(_num(-1), _pow(_add(one, _mul(_num(-1), sq(u))), _num(-HALF))),
        "asinh": lambda: _pow(_add(one, sq(u)), _num(-HALF)),
        "acosh": lambda: _pow(_add(_num(-1), sq(u)), _num(-HALF)),
        "erf": lambda: _mul(_num(2), _pow({"const": "pi"}, _num(-HALF)), _fn("exp", _mul(_num(-1), sq(u)))),
        "erfc": lambda: _mul(_num(-2), _pow({"const": "pi"}, _num(-HALF)), _fn("exp", _mul(_num(-1), sq(u)))),
        "gamma": lambda: _mul(t, _fn("digamma", u)), "loggamma": lambda: _fn("digamma", u),
        "lambertw": lambda: _mul(t, _pow(_mul(u, _add(one, t)), -1)),
        # F_j(x) = -gamma(j + 1) Li_(j+1)(-e^x), for every j > -1 (j F_(j-1) would be 0 times infinity at j = 0)
        "fermi": lambda: _mul(_num(-1), _fn("gamma", _add(a[0], one)),
                              _fn("polylog", a[0], _mul(_num(-1), _fn("exp", u)))),
        "polylog": lambda: _mul(_fn("polylog", _add(a[0], _num(-1)), u), _pow(u, -1)),
        "besselk": lambda: _mul(_num(-HALF), _add(_fn(f, _add(a[0], _num(-1)), u), _fn(f, _add(a[0], one), u))),
        "besseli": lambda: _mul(_num(HALF), _add(_fn(f, _add(a[0], _num(-1)), u), _fn(f, _add(a[0], one), u))),
    }
    for g in ("besselj", "bessely"):
        table[g] = lambda: _mul(_num(HALF), _add(_fn(f, _add(a[0], _num(-1)), u),
                                                 _mul(_num(-1), _fn(f, _add(a[0], one), u))))
    if f not in table:
        raise NotProvable(f"the derivative of {f}()")
    return _mul(table[f](), du)


# ---------------------------------------------------------------------------------------------- exact constants
PI = (("pi", 1),)


class K:
    """A real constant: a ball, and, where it is known, what it is exactly: q times a product of powers of named
    numbers, m = ((name, power), ...). "pi" is one name; any other constant that is not a fraction (acosh of an input,
    say) may be given its own text as its name, so that the same number met twice is known to be the same: x - x is
    then 0 and x/x is 1, not a small ball around them. more: for a sum of several such products, {m: q} (q is then
    None: it is not one product, but two such sums can still be told to be equal)."""
    __slots__ = ("b", "q", "m", "more")

    def __init__(self, b=None, q=None, m=(), more=None):
        self.q, self.m, self.more = q, (m if q else ()), more
        if b is None:
            b = _ball(q)
            if self.m:
                if any(n != "pi" for n, _ in self.m):
                    raise AssertionError("a named number needs its ball")
                b = b * arb.pi() ** self.m[0][1]
        self.b = b

    @property
    def zero(self) -> bool:
        return self.q is not None and self.q == 0

    @property
    def fraction(self):
        """The value as a fraction, or None."""
        return self.q if self.q is not None and not self.m else None

    def same(self, o) -> bool:
        return self.q == o.q and self.m == o.m if self.q is not None else self.more is not None and self.more == o.more

    def products(self):
        """{m: q}: the value as a sum of known products, or None."""
        return {self.m: self.q} if self.q is not None else self.more

    def __add__(self, o):
        if self.zero:
            return o
        if o.zero:
            return self
        if self.q is not None and o.q is not None and self.m == o.m:
            q = self.q + o.q
            return K(q=q) if not self.m or not q else K(self.b / _ball(self.q) * _ball(q), q, self.m)
        a, b = self.products(), o.products()
        if a is None or b is None or len(a) + len(b) > 12:
            return K(self.b + o.b)
        out = dict(a)
        for m, q in b.items():
            out[m] = out.get(m, F0) + q
        out = {m: q for m, q in out.items() if q}
        if not out:
            return K(q=F0)
        if len(out) == 1:
            (m, q), = out.items()
            return K(self.b + o.b if m else None, q, m)
        return K(self.b + o.b, more=out)

    def __mul__(self, o):
        if self.zero or o.zero:
            return K(q=F0)
        if self.q is not None and o.q is not None:
            m = dict(self.m)
            for n, p in o.m:
                m[n] = m.get(n, 0) + p
            m = tuple(sorted((n, p) for n, p in m.items() if p))
            q = self.q * o.q
            return K(q=q) if not m else K(self.b * o.b, q, m)
        for x, y in ((self, o), (o, self)):
            if x.q is not None and y.more is not None:       # a known product times a known sum, term by term
                more = {}
                for m, q in y.more.items():
                    both = dict(m)
                    for n, p in x.m:
                        both[n] = both.get(n, 0) + p
                    more[tuple(sorted((n, p) for n, p in both.items() if p))] = q * x.q
                return K(x.b * y.b, more=more)
        return K(self.b * o.b)

    def __neg__(self):
        return K(-self.b, None if self.q is None else -self.q, self.m,
                 None if self.more is None else {m: -q for m, q in self.more.items()})

    def inv(self):
        return K(1 / self.b, 1 / self.q if self.q else None, tuple((n, -p) for n, p in self.m))

    def power(self, p: Fraction):
        """self^p, for a fraction p and (if p is not whole) a value certainly above 0."""
        if p.denominator == 1:
            n = int(p)
            if self.q is not None and abs(n) < 4096:
                return K(None if not self.m else self.b ** n, self.q ** n, tuple((s, e * n) for s, e in self.m))
            if self.more is not None and n:                  # a known sum, as a number with a name of its own
                return K(self.b ** n, F1, ((f"({sorted((m, str(q)) for m, q in self.more.items())})", n),))
            return K(self.b ** n)
        if self.fraction == 1:
            return self
        if self.fraction is not None and p.denominator < 64 and abs(p.numerator) < 64:
            r = _exact_root(self.q, p.denominator)
            if r is not None:
                return K(q=r ** p.numerator)
        return K(self.b ** _ball(p))


def _ball(q: Fraction) -> arb:
    return arb(fmpq(q.numerator, q.denominator))


def _exact_root(q: Fraction, n: int):
    """The exact n-th root of a fraction >= 0, or None."""
    if q < 0:
        return None
    parts = []
    for v in (q.numerator, q.denominator):
        r = int(fmpz(v).root(n))
        if r ** n != v:
            return None
        parts.append(r)
    return Fraction(parts[0], parts[1])


_COS = {F0: F1, Fraction(1, 3): HALF, HALF: F0, Fraction(2, 3): -HALF, F1: -F1}


def _cos_pi(q: Fraction):
    """cos(q*pi) where it is a fraction, else None."""
    q = abs(q) % 2
    return _COS.get(2 - q if q > 1 else q)


_AT_ZERO = {"exp": 1, "cosh": 1, "cos": 1, "erfc": 1, "sin": 0, "tan": 0, "atan": 0, "sinh": 0, "tanh": 0, "asinh": 0,
            "asin": 0, "atanh": 0, "erf": 0, "lambertw": 0}


def _exact_fn(f: str, v: K):
    """f at an exactly known argument, where its value is known exactly: as a K, else None."""
    if v.q is None:
        return None
    if not v.q and f in _AT_ZERO:
        return K(q=Fraction(_AT_ZERO[f]))
    if v.m == PI and f in ("sin", "cos", "tan"):
        c, s = _cos_pi(v.q), _cos_pi(v.q - HALF)
        if f == "cos" and c is not None:
            return K(q=c)
        if f == "sin" and s is not None:
            return K(q=s)
        if f == "tan" and s == 0:
            return K(q=F0)
        return None
    if v.m:
        return None
    q = v.q
    if f == "log" and q == 1 or f == "loggamma" and q in (1, 2) or f == "acosh" and q == 1 or f == "acos" and q == 1:
        return K(q=F0)
    if f == "abs":
        return K(q=abs(q))
    if f == "sqrt":
        r = _exact_root(q, 2)
        return None if r is None else K(q=r)
    if f in ("gamma", "factorial") and q.denominator == 1 and 0 < q + (f == "factorial") < 400:
        return K(q=Fraction(math.factorial(int(q) - (f == "gamma"))))
    if f == "floor":
        return K(q=Fraction(math.floor(q)))
    if f == "ceil":
        return K(q=Fraction(math.ceil(q)))
    return None


# ---------------------------------------------------------------------------------------------- Taylor coefficients
def _series(f: str, orders: list, s, m: int):
    """f of a real power series s (its first m coefficients)."""
    if f in ("exp", "sin", "cos", "tan", "atan", "erf", "erfc", "gamma", "lambertw", "asin", "acos", "log", "sqrt", "zeta"):
        return getattr(s, f)()
    if f == "loggamma":
        return s.lgamma()
    if f in ("sinh", "cosh", "tanh"):
        a, b = s.exp(), (-s).exp()
        return (a - b) / 2 if f == "sinh" else (a + b) / 2 if f == "cosh" else (a - b) / (a + b)
    if f == "asinh":
        return (s + (s * s + 1).sqrt()).log()
    if f == "acosh":
        return (s + (s * s - 1).sqrt()).log()
    if f == "atanh":
        return ((1 + s).log() - (1 - s).log()) / 2
    raise NoRule(f"{f}() of a variable at the end of its range has no rigorous expansion here yet")


def _coefs(f: str, orders: list, c: arb, m: int) -> list:
    """The first m Taylor coefficients of f at every point of the ball c."""
    if f == "fermi":
        ctx.cap = max(ctx.cap, m + 2)
        g = _g_coefs(acb(orders[0].b + 1), acb(c), m)
        return [(x * (acb(orders[0].b) + 1).gamma()).real for x in g]
    ctx.cap = max(ctx.cap, m + 2)
    out = _series(f, orders, arb_series([c, 1], prec=m), m)
    if isinstance(out, arb_series):
        if out.prec < m:                                     # a coefficient that was cut off would be read as 0
            raise NotProvable("a power series was cut short")
        return [out[i] for i in range(m)]
    return [arb(out)] + [arb(0)] * (m - 1)


# ---------------------------------------------------------------------------------------------- expansions at an end
class Lead:
    """What an expression is for every t in (0, eps], as an expansion at t = 0:

        exp( sum_q e[q] t^-q ) * ( sum_p a[p] t^p  +  r t^w ),    q > 0,  every p < w,

    with a[p] constants (K) and r a ball that contains, for every t of the range, the number that makes the
    equation true (it may differ from one t to another); so may the e[q]. The bound variable is end +- t near a
    finite end, 1/t at infinity. All values are real."""
    __slots__ = ("e", "a", "w", "r", "k", "low")

    def __init__(self, k, a=None, w=None, r=None, e=None, low=None):
        self.low = low                                       # a proven lower bound above 0 of the value, or None
        self.k, self.a = k, {p: c for p, c in (a or {}).items() if not c.zero}
        self.w, self.r, self.e = w, r, {q: c for q, c in (e or {}).items() if not c.zero}
        # self.w None: no remainder at all

    @property
    def v(self):
        """The lowest exponent (None for an exact 0)."""
        return min(self.a) if self.a else self.w

    def part(self, rest: bool = True) -> arb:
        """(terms + remainder)/t^v over the whole range."""
        v, out = self.v, arb(0)
        for p, c in self.a.items():
            out = out + c.b * self.k.upto(p - v)
        if rest and self.w is not None:
            out = out + self.r * self.k.upto(self.w - v)
        return out

    def _fold(self, a: dict, w, r, e):
        """A Lead with at most k.m terms: terms at or above w, and those beyond the first m, join the remainder."""
        keep = sorted(p for p in a if not a[p].zero)
        cut = keep[self.k.m] if len(keep) > self.k.m else None
        if cut is not None and (w is None or cut < w):
            nw = cut
        else:
            nw = w
        if nw is None:
            return Lead(self.k, a, None, None, e)
        rest = arb(0) if w is None else r * self.k.upto(w - nw)
        for p in keep:
            if p >= nw:
                rest = rest + a[p].b * self.k.upto(p - nw)
        return Lead(self.k, {p: a[p] for p in keep if p < nw}, nw, rest, e)

    def scale(self, c: K):
        if c.zero:
            return Lead(self.k)
        return Lead(self.k, {p: x * c for p, x in self.a.items()}, self.w, None if self.w is None else self.r * c.b, self.e,
                    arb((self.low * c.b).lower()) if self.low is not None and c.b > 0 else None)

    def __neg__(self):
        return self.scale(K(q=-F1))

    def __mul__(self, o):
        if self.v is None or o.v is None:
            return Lead(self.k)
        e = dict(self.e)
        for q, c in o.e.items():
            e[q] = e[q] + c if q in e else c
        a = {}
        for p, x in self.a.items():
            for s, y in o.a.items():
                a[p + s] = a[p + s] + x * y if p + s in a else x * y
        rem = []
        if self.w is not None:
            rem.append((self.w + o.v, self.r * o.part()))
        if o.w is not None and self.a:
            rem.append((o.w + self.v, o.r * self.part(False)))
        if not rem:
            return self._fold(a, None, None, e)
        w = min(x[0] for x in rem)
        r = arb(0)
        for ww, rr in rem:
            r = r + rr * self.k.upto(ww - w)
        return self._fold(a, w, r, e)

    def __add__(self, o):
        if self.v is None:
            return o
        if o.v is None:
            return self
        out = self._sum(o)
        for x, y in ((self, o), (o, self)):
            if x.low is not None and not y.e and y.v >= 0:
                low = arb((x.low + y.part() * self.k.upto(y.v)).lower())
                if low > 0:
                    out.low = low
        return out

    def _sum(self, o):
        if _same_exp(self.e, o.e):
            a = dict(self.a)
            for p, c in o.a.items():
                a[p] = a[p] + c if p in a else c
            ws = [x for x in (self.w, o.w) if x is not None]
            if not ws:
                return self._fold(a, None, None, self.e)
            w, r = min(ws), arb(0)
            for x in (self, o):
                if x.w is not None:
                    r = r + x.r * self.k.upto(x.w - w)
            return self._fold(a, w, r, self.e)
        d = {q: -c for q, c in self.e.items()}                # o/self's exponential
        for q, c in o.e.items():
            d[q] = d[q] + c if q in d else c
        big, small = self, o
        lam = _decay(d, self.k)
        if lam is None:
            lam = _decay({q: -c for q, c in d.items()}, self.k)
            big, small = o, self
        if lam is None:
            raise NotProvable("a sum of exponentials neither of which certainly dominates")
        n = Fraction(self.k.m) + max(F0, (big.v or F0) - (small.v or F0))
        bound = _exp_bound(lam, n, self.k)                    # exp(...) is in [0, bound] * t^n
        rest = Lead(self.k, None, small.v + n, small.part() * arb(0).union(bound), big.e)
        return big + rest

    def inv(self):
        return self.power(-F1)

    def power(self, p: Fraction):
        """self^p for a fixed fraction p."""
        if p == 0:
            return Lead(self.k, {F0: K(q=F1)})
        if p.denominator == 1 and 0 < p <= 64:
            out, n = None, int(p)
            for bit in bin(n)[2:]:
                out = out * out if out is not None else None
                if bit == "1":
                    out = self if out is None else out * self
            return out
        if self.v is None:
            if p > 0:
                return self
            raise NotProvable("a division by an expression that is 0")
        e = {q: c * K(q=p) for q, c in self.e.items()}
        if not self.a:                                       # known by its size only
            if self.r > 0:
                return Lead(self.k, None, self.w * p, self.r ** _ball(p), e)
            if p > 0 and self.r >= 0:
                return Lead(self.k, None, self.w * p, arb(0).union(arb(self.r.upper()) ** _ball(p)), e)
            if self.low is not None:
                return Lead(self.k, None, F0, arb(0).union(self.low ** _ball(p)))
            raise NotProvable("a power of something known only by its size")
        v = self.v
        c = self.a[v]
        if c.b.contains(0):
            raise NotProvable("a power of an expression whose leading term cannot be told from 0")
        if not c.b > 0:
            if p.denominator != 1:
                raise NotProvable("a fractional power of a negative number")
        lead, ci = c.power(p), c.inv()
        u = Lead(self.k, {q - v: x * ci for q, x in self.a.items() if q != v},
                 None if self.w is None else self.w - v, None if self.w is None else self.r * ci.b)

        def coefs(x, m):                                     # (1 + x)^p: binomial coefficients
            base = 1 + x
            if not base > 0:
                raise NotProvable("a power of an expression that may vanish before the end of the range")
            return [_ball(_binom(p, i)) * base ** _ball(p - i) for i in range(m)]
        s = _compose(lambda m: [K(q=_binom(p, i)) for i in range(m)], lambda h, m: coefs(h, m + 1)[m], u, self.k)
        out = s.scale(lead)
        return Lead(self.k, {q + v * p: x for q, x in out.a.items()}, None if out.w is None else out.w + v * p, out.r, e)


def _binom(p: Fraction, i: int) -> Fraction:
    out = F1
    for j in range(i):
        out = out * (p - j) / (j + 1)
    return out


def _same_exp(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(a[q].same(b[q]) for q in a)


def _decay(e: dict, k):
    """(lam, q): sum e[q] t^-q <= -lam t^-q for every t of the range, with lam > 0; None if not certain."""
    if not e:
        return None
    q = max(e)
    top = arb(e[q].b.upper())
    for s, c in e.items():
        if s != q:
            u = arb(c.b.upper())
            if u > 0 or u.contains(0):
                top = top + abs(u) * k.eps ** _ball(q - s)
    top = arb(top.upper())
    return (-top, q) if top < 0 else None


def _exp_bound(lam, n: Fraction, k) -> arb:
    """The largest value of t^-n exp(-lam t^-q) for t in (0, eps]."""
    l_, q = lam
    n = Fraction(n)
    at_end = k.eps ** _ball(-n) * (-l_ * k.eps ** _ball(-q)).exp()
    if n <= 0 or l_ * k.eps ** _ball(-q) * _ball(q) > _ball(n):
        return at_end                                        # falling towards t = 0 on the whole range
    peak = (_ball(n) / (l_ * _ball(q) * arb(1).exp())) ** _ball(n / q)
    return peak.max(at_end)


def _compose(coefs, top, u: Lead, k) -> Lead:
    """sum coefs[i] u^i, with Lagrange's remainder top(hull, m) u^m, for a Lead u that vanishes at t = 0."""
    if u.v is None:
        return Lead(k, {F0: coefs(1)[0]})
    if u.e or u.v <= 0:
        raise NotProvable("a function of something that does not settle at the end of the range")
    m = max(1, min(k.m + 2, math.ceil(Fraction(k.order) / u.v)))
    size = u.part()
    hull = arb(0).union(size * k.upto(u.v))
    c = coefs(m)
    rem = top(hull, m)
    if not (rem.is_finite() and all(x.b.is_finite() for x in c)):
        raise NotProvable("a function that is not enclosed near the end of the range")
    out = Lead(k, {F0: c[m - 1]})
    for x in reversed(c[:m - 1]):
        out = out * u + Lead(k, {F0: x})
    return out + Lead(k, None, u.v * m, rem * size ** m)


class _End:
    """One end of a range: the eps of the piece next to it, how many terms an expansion keeps, and to what order."""

    def __init__(self, eps: arb, m: int = 14, order: int = 14):
        self.eps, self.m, self.order = eps, m, order
        self._up = {}

    def upto(self, p: Fraction) -> arb:
        """t^p for t in (0, eps], p >= 0."""
        if p == 0:
            return arb(1)
        if p < 0:
            raise AssertionError("a remainder of lower order than its expansion")
        if p not in self._up:
            self._up[p] = arb(0).union(self.eps ** _ball(Fraction(p)))
        return self._up[p]


# ---------------------------------------------------------------------------------------------- the evaluator
def _nan() -> acb:
    return acb(arb("nan"))


def _clear(z) -> bool:
    """Certainly off the cut along the negative real axis (and off 0)."""
    return bool(z.real > 0) or bool(z.imag > 0) or bool(z.imag < 0)


def _strip(z) -> bool:
    """Certainly off the cuts up and down the imaginary axis from +-i."""
    return bool(abs(z.imag) < 1) or bool(z.real > 0) or bool(z.real < 0)


def _unit(z) -> bool:
    """Certainly off the cuts along the real axis outside (-1, 1)."""
    return bool(abs(z.real) < 1) or bool(z.imag > 0) or bool(z.imag < 0)


def _named(f: str, c: K, value: arb) -> K:
    """f(c), known to be the same number wherever f meets the same c (cos is even, sin is odd)."""
    if c.q is None or value.contains(0):
        return K(value)
    if f == "exp":                                           # exp(q x) is exp(x)^q
        return K(value, F1, ((f"exp({c.m})", c.q),))
    q, sign = c.q, 1
    if f in ("cos", "cosh", "abs"):
        q = abs(q)
    elif f in ("sin", "tan", "sinh", "tanh", "atan", "asinh", "erf") and q < 0:
        q, sign = -q, -1
    return K(value, Fraction(sign), ((f"{f}({q} {c.m})", 1),))


class Env(dict):
    """Symbol -> ball. exact: symbol -> K, for those known exactly. moving: the variables of integration."""

    def __init__(self, balls=(), exact=(), moving=frozenset()):
        super().__init__(balls)
        self.exact, self.moving = dict(exact), moving

    def bind(self, name: str, ball, exact: K | None = None, moving: bool = False) -> "Env":
        out = Env(self, self.exact, self.moving | {name} if moving else self.moving - {name})
        out[name] = ball
        out.exact.pop(name, None)
        if exact is not None:
            out.exact[name] = exact
        return out


class Evaluator:
    """Master trees in balls, at the working precision `bits`."""

    def __init__(self, bits: int, deadline: float | None = None):
        self.bits, self.deadline = bits, deadline
        ctx.prec = bits
        self.pending = None
        self.memo = {}
        self.calls = 0

    def tick(self):
        if self.deadline is not None and time.process_time() > self.deadline:
            raise OutOfTime("the proof ran out of time")

    # ------------------------------------------------------------------------------------------ exact values
    def exact(self, t: dict, env: Env):
        """The tree's exact value q * pi^p as a K, or None."""
        if "num" in t:
            return K(q=Fraction(t["num"]))
        if "const" in t:
            return K(q=F1, m=PI) if t["const"] == "pi" else None
        if "sym" in t:
            return env.exact.get(t["sym"])
        if "op" in t:
            if t["op"] == "^":
                b = self.exact(t["args"][0], env)
                e = self.exact(t["args"][1], env) if b is not None else None
                if e is None or e.m:
                    return None
                if e.q.denominator == 1 and abs(e.q) <= 4096:
                    if not b.q and e.q <= 0:
                        return K(q=F1) if e.q == 0 else None
                    if max(abs(b.q.numerator), b.q.denominator).bit_length() * abs(int(e.q)) > 20000:
                        return None
                    return b.power(e.q)
                if b.m or e.q.denominator > 64 or abs(e.q.numerator) > 64:
                    return None
                r = _exact_root(b.q, e.q.denominator)
                return None if r is None or (not r and e.q < 0) else K(q=r ** e.q.numerator)
            out = None
            for x in t["args"]:
                v = self.exact(x, env)
                if v is None:
                    if t["op"] == "*" and not any("var" in y for y in _walk(t)) and self._vanishes(t["args"], env):
                        return K(q=F0)
                    return None
                out = v if out is None else out + v if t["op"] == "+" else out * v
                if out.q is None or max(abs(out.q.numerator), out.q.denominator).bit_length() > 20000:
                    return None
            return out
        f = t["fn"]
        if f in ("integral", "root", "nsum", "nprod"):
            return None
        v = [self.exact(x, env) for x in t["args"]]
        if any(x is None for x in v):
            return None
        if len(v) == 1:
            return _exact_fn(f, v[0])
        if any(x.m for x in v):
            return None
        from . import exactlang as X
        import sympy as sp
        if f in ("gcd", "lcm", "mod", "binomial", "beta"):
            try:
                return K(q=X.exact(sp.Function(f)(*[sp.Rational(x.q.numerator, x.q.denominator) for x in v]), {}))
            except (X.NotExact, X.ExactError):
                return None
        return None

    def _vanishes(self, factors: list, env: Env) -> bool:
        """Whether a product has a factor that is exactly 0 and every other one is finite."""
        zero = [y for y in factors if (c := self.exact(y, env)) is not None and c.zero]
        return bool(zero) and all(self.ball(y, env).is_finite() for y in factors)

    # ------------------------------------------------------------------------------------------ balls
    def ball(self, t: dict, env: Env, an: bool = False) -> acb:
        """The tree's value as a complex ball. an: the integrator needs it analytic on the balls given; whatever is not
        certainly so comes back as "not a number"."""
        if "num" in t:
            return acb(_ball(Fraction(t["num"])))
        if "const" in t:
            if t["const"] == "oo":
                raise NotProvable("an infinite value inside the arithmetic")
            return acb({"pi": arb.pi, "E": arb.const_e, "euler_gamma": arb.const_euler}[t["const"]]())
        if "sym" in t:
            if t["sym"] not in env:
                raise NotProvable(f"no value for the symbol {t['sym']}")
            return env[t["sym"]]
        a = t["args"]
        if "op" in t:
            if t["op"] == "+":
                out = self.ball(a[0], env, an)
                for x in a[1:]:
                    out = out + self.ball(x, env, an)
                return out
            if t["op"] == "*":
                out = self.ball(a[0], env, an)
                for x in a[1:]:
                    out = out * self.ball(x, env, an)
                return out
            return self._power(a[0], a[1], env, an)
        f = t["fn"]
        if f in ("integral", "nsum", "nprod", "root"):
            k = self._constant_key(t, env)
            if k is None:                                       # it moves with a variable of integration
                return getattr(self, "_" + f)(t, env, an)
            if k not in self.memo:                              # a constant: computed once, and analytic as it stands
                self.memo[k] = getattr(self, "_" + f)(t, env, False)
            return self.memo[k]
        return self._function(f, a, env, an)

    def _constant_key(self, t, env):
        """A key for an integral, sum or root that does not depend on a variable of integration: its text and the
        exact ball of every symbol in it, so that the same one is computed once. None if it does."""
        free = _names(t) - _bound(t)
        if free & env.moving:
            return None

        def ends(b):
            return [str(y) for x in (b.real, b.imag) for part in (x.mid(), x.rad()) for y in part.man_exp()]
        return json.dumps([_plain(t, {}), [(n, ends(env[n])) for n in sorted(free) if n in env]])

    def _power(self, b, e, env, an) -> acb:
        ex = self.exact(e, env)
        if ex is not None and not ex.m and ex.q < 0 and ex.q.denominator == 1 and b.get("fn") in ("sinh", "cosh"):
            z = self.ball(b["args"][0], env, an)                # 1/sinh, 1/cosh: closed on wide balls, never 1/(a ball
            return (z.csch() if b["fn"] == "sinh" else z.sech()) ** int(-ex.q)       # that seems to contain 0)
        base = self.ball(b, env, an)
        if ex is not None and not ex.m and ex.q < 0 and b.get("op") == "+" and (not base.is_finite() or base.contains(0)):
            got = self._scaled(b["args"], env, an)
            if got is not None:                                 # (exp(u) s)^p = exp(p u) s^p: for a whole p always, and
                u, s = got                                      # for any p where no angle leaves (-pi, pi)
                if ex.q.denominator == 1:
                    return s ** int(ex.q) * (u * int(ex.q)).exp() if not s.contains(0) else _nan()
                if abs(u.imag) < 1 and s.real > 0:
                    return s.pow(acb(ex.b), analytic=an) * (u * acb(ex.b)).exp()
        if ex is not None and not ex.m and ex.q.denominator == 1 and abs(ex.q) <= 10 ** 9:
            n = int(ex.q)
            try:
                return base ** n                                # whole powers: exact rules, no logarithm, no cut
            except ZeroDivisionError:
                return _nan()
        if ex is not None and not ex.m and ex.q == HALF:
            return base.sqrt(analytic=an)
        return base.pow(self.ball(e, env, an), analytic=an)

    def _scaled(self, terms, env, an):
        """(u, s) with sum(terms) = exp(u) * s, u the largest exponent among the terms: on a wide ball a sum like
        1 + exp(x) then keeps its distance from 0, which the ball of exp(x) alone does not."""
        rows = []
        for t in terms:
            factors = t["args"] if t.get("op") == "*" else [t]
            up = [x["args"][0] for x in factors if x.get("fn") == "exp"]
            rows.append((self.ball(_add(*up), env, an) if up else acb(0),
                         self.ball(_mul(*[x for x in factors if x.get("fn") != "exp"]), env, an)))
        if not all(u.is_finite() and c.is_finite() for u, c in rows) or len(rows) > 12:
            return None
        u = max((r[0] for r in rows), key=lambda z: float(z.real.mid()) if abs(z) < arb(10) ** 300 else 1e300)
        if u.is_zero():
            return None
        out = acb(0)
        for w, c in rows:
            out = out + (c if w is u else c * (w - u).exp())
        return u, out

    def _function(self, f, a, env, an) -> acb:
        if f in ("floor", "ceil", "mod", "gcd", "lcm", "bernoulli", "harmonic") or (f in ("factorial", "binomial") and not an):
            v = self.exact({"fn": f, "args": a}, env)
            if v is not None:
                return acb(v.b)
        x = [self.ball(v, env, an) for v in a]
        z = x[-1]
        whole = self.exact(a[0], env) if len(a) > 1 else None
        whole = whole is not None and not whole.m and whole.q.denominator == 1
        if f in ("exp", "sin", "cos", "tan", "sinh", "cosh", "tanh", "gamma", "digamma", "erf", "erfc", "zeta"):
            return getattr(z, f)()                              # entire or meromorphic (a pole: not finite)
        if f in ("log", "sqrt"):
            if f == "log" and a[0].get("op") == "+" and (not z.is_finite() or z.contains(0)):
                got = self._scaled(a[0]["args"], env, an)
                if got is not None and abs(got[0].imag) < 1 and got[1].real > 0:
                    return got[0] + got[1].log(analytic=an)
            return getattr(z, f)(analytic=an)
        if f == "loggamma":
            return _nan() if an and not _clear(z) else z.lgamma()
        if f in ("asin", "acos", "atanh"):
            return _nan() if an and not _unit(z) else getattr(z, f)()
        if f == "atan":
            return _nan() if an and not _strip(z) else z.atan()
        if f in ("asinh", "acosh"):
            one = 1 if f == "asinh" else -1
            if z.real > (0 if one == 1 else 1):                 # no cut there for either root (z*z + 1 and z*z - 1 have a
                got = getattr(z, f)()                           # real part above 0 or an imaginary part of z's sign)
                return got if got.is_finite() else (z + ((z - 1).sqrt(analytic=an) * (z + 1).sqrt(analytic=an)
                                                         if one < 0 else (z * z + 1).sqrt(analytic=an))).log(analytic=an)
            return _nan() if an and not (_strip(z) if one == 1 else _clear(z - 1)) else getattr(z, f)()
        if f == "lambertw":
            return _nan() if an and not _clear(z + acb(-1).exp()) else z.lambertw()
        if f == "polylog":
            return _nan() if an and not _clear(1 - z) else z.polylog(x[0])
        if f == "fermi":
            if an and not abs(z.imag) < 3:
                return _nan()
            return -(x[0] + 1).gamma() * (-(z.exp())).polylog(x[0] + 1)
        if f in ("besselj", "besseli"):
            if an and not (whole or _clear(z)):
                return _nan()
            return z.bessel_j(x[0]) if f == "besselj" else z.bessel_i(x[0])
        if f in ("besselk", "bessely"):
            if an and not _clear(z):
                return _nan()
            return z.bessel_k(x[0]) if f == "besselk" else z.bessel_y(x[0])
        if f == "factorial":
            return (z + 1).gamma()
        if f == "harmonic":
            return (z + 1).digamma() + acb(arb.const_euler())
        if f == "binomial":
            return (x[0] + 1).gamma() * (z + 1).rgamma() * (x[0] - z + 1).rgamma()
        if f == "beta":
            return x[0].gamma() * z.gamma() * (x[0] + z).rgamma()
        if f in ("lowergamma", "uppergamma", "gammap", "gammaq") and not an:
            s = x[0]
            low = f in ("lowergamma", "gammap")
            out = z.gamma_lower(s) if low else z.gamma_upper(s)
            return out / s.gamma() if f in ("gammap", "gammaq") else out
        if f in ("betainc", "betareg") and not an:
            out = z.beta_lower(x[0], x[1])
            return out * (x[0] + x[1]).gamma() * x[0].rgamma() * x[1].rgamma() if f == "betareg" else out
        if an:                                                  # abs, floor ...: nowhere analytic
            return _nan()
        if f == "abs":
            return acb(abs(z))
        if f in ("floor", "ceil"):
            n = (z.real.floor() if f == "floor" else z.real.ceil()).unique_fmpz() if z.imag.contains(0) else None
            if n is None:
                raise NotProvable(f"{f}() of a value that cannot be told from a whole number")
            return acb(n)
        if f == "mod":
            q = (x[0] / z).real.floor().unique_fmpz()
            if q is None:
                raise NotProvable("mod() at a value that cannot be told from a whole multiple")
            return x[0] - z * acb(q)
        raise NotProvable(f"{f}() has no rigorous evaluation here yet")

    # ------------------------------------------------------------------------------------------ expansions
    def constant(self, t: dict, env: Env) -> K:
        """A subtree without the bound variable, as a constant that knows as much of what it is as can be told."""
        c = self.exact(t, env)
        if c is not None:
            return c
        if t.get("op") == "*":
            c = K(q=F1)
            for y in t["args"]:
                c = c * self.constant(y, env)
            return c
        if t.get("op") == "^":
            e = self.exact(t["args"][1], env)
            if e is not None and not e.m and e.q.denominator == 1:
                b = self.constant(t["args"][0], env)
                if b.b.contains(0) and e.q < 0:
                    raise NotProvable("a division by a constant that cannot be told from 0")
                return b.power(e.q)
        if t.get("op") == "+":
            c = K(q=F0)
            for y in t["args"]:
                c = c + self.constant(y, env)
            if c.products() is not None:
                return c
        z = self.ball(t, env)
        if not z.is_finite() or not z.imag.contains(0):
            raise NotProvable("a constant inside an integrand or a sum that is not a finite real number")
        if "fn" in t and len(t["args"]) == 1:
            return _named(t["fn"], self.constant(t["args"][0], env), z.real)
        return K(z.real, F1, ((self.name(t, env), 1),)) if not z.real.contains(0) else K(z.real)

    def vanishes(self, t: dict, env: Env) -> bool:
        """Whether a tree's value is exactly 0 because its terms cancel, each known to be the same number."""
        try:
            return self.constant(t, env).zero
        except (NotProvable, ZeroDivisionError, ValueError):
            return False

    def name(self, t: dict, env: Env) -> str:
        """A subtree's text, with the value of every symbol that is known exactly in its place: the index of a sum has
        one name and many values, and two of them are not one number."""
        return json.dumps(_plain(t, {n: f"={c.q} {c.m}" for n, c in env.exact.items()}))

    def lead(self, t: dict, var: str, x: Lead, env: Env) -> Lead:
        """The tree as an expansion at the end of the range of `var`, whose own expansion is x."""
        k = x.k
        if not uses(t, var):
            return Lead(k, {F0: self.constant(t, env)})
        if "sym" in t:
            return x
        a = t["args"]
        if t.get("op") == "+":
            out = self._modulus(t, var, x, env)
            if out is not None:
                return out
            out = self.lead(a[0], var, x, env)
            for y in a[1:]:
                out = out + self.lead(y, var, x, env)
            return out
        if t.get("op") == "*":
            out = None
            for y in _pair_gammas(_flat(a), var):
                f = y if isinstance(y, Lead) else self.lead(y, var, x, env) if isinstance(y, dict) else y(self, x, env)
                out = f if out is None else out * f
            return out
        if t.get("fn") == "gamma" or t.get("op") == "^" and a[0].get("fn") == "gamma" and x.v < 0:
            try:
                return _pair_gammas([t], var)[0](self, x, env)
            except (NotProvable, TypeError):
                if x.v < 0:
                    raise
        if t.get("op") == "^":
            if uses(a[1], var):
                if uses(a[0], var):
                    return self._of("exp", [], self.lead(a[1], var, x, env) * self._of("log", [], self.lead(a[0], var, x, env)))
                b = self.lead(a[0], var, x, env)
                if b.v is None:                              # 0^n = 0 for n > 0
                    n = self.lead(a[1], var, x, env)
                    if n.v is not None and n.v < 0 and _sign(n) > 0:
                        return Lead(k)
                b = b.a.get(F0)
                if b is None or b.b.contains(0):
                    raise NotProvable("a power of 0 with the variable in the exponent")
                n = self.lead(a[1], var, x, env)
                if b.q is not None and not b.m and abs(b.q) == 1:
                    size = Lead(k, {F0: K(q=F1)})
                else:
                    name = f"log|{b.q}|{b.m}" if b.q is not None else None
                    size = self._of("exp", [], n.scale(K(abs(b.b).log(), F1 if name else None, ((name, 1),) if name else ())))
                if b.b > 0:
                    return size
                return size * Lead(k, None, F0, arb(0, 1))     # the sign of a negative base: between -1 and 1
            p = self.exact(a[1], env)
            base = self.lead(a[0], var, x, env)
            if p is None or p.m:
                return self._of("exp", [], self.lead(a[1], var, x, env) * self._of("log", [], base))
            return base.power(p.q)
        f = t["fn"]
        if f == "nsum" and not uses(a[1], var) and not uses(a[2], var):
            lo, hi = self.exact(a[1], env), self.exact(a[2], env)
            if lo is None or hi is None or lo.q.denominator != 1 or hi.q.denominator != 1 or hi.q - lo.q > 400:
                raise NoRule("a sum inside an integrand")
            out = Lead(k)
            for n in range(int(lo.q), int(hi.q) + 1):
                self.tick()
                out = out + self.lead(a[0], var, x, env.bind(t["var"], acb(n), K(q=Fraction(n))))
            return out
        if f in ("integral", "nsum", "nprod", "root"):
            raise NoRule(f"{f}() inside an integrand or a sum, at the end of its range")
        if any(uses(y, var) for y in a[:-1]):
            raise NoRule(f"{f}() whose order depends on the variable, at the end of its range")
        orders = []
        for y in a[:-1]:
            orders.append(self.constant(y, env))
        if f == "exp":                                       # exp(p log u + rest) = u^p exp(rest)
            out, rest = None, []
            for y in a[0]["args"] if a[0].get("op") == "+" else [a[0]]:
                logs = [z for z in (y["args"] if y.get("op") == "*" else [y]) if z.get("fn") == "log" and uses(z, var)]
                p = self.exact(_mul(*[z for z in y["args"] if z is not logs[0]]), env) \
                    if len(logs) == 1 and y.get("op") == "*" else K(q=F1) if logs else None
                if p is not None and p.fraction is not None:
                    g = self.lead(logs[0]["args"][0], var, x, env).power(p.q)
                    out = g if out is None else out * g
                else:
                    rest.append(y)
            if out is not None:
                return out * self._of("exp", [], self.lead(_add(*rest), var, x, env)) if rest else out
        return self._of(f, orders, self.lead(a[-1], var, x, env))

    def _of(self, f: str, orders: list, u: Lead) -> Lead:
        """f of an expansion."""
        k = u.k
        one = Lead(k, {F0: K(q=F1)})
        if f == "sqrt":
            return u.power(HALF)
        if f == "factorial":
            return self._of("gamma", [], u + one)
        if u.v is None:
            u = Lead(k, {F0: K(q=F0)})
            c = _exact_fn(f, K(q=F0))
            if c is None:
                raise NotProvable(f"{f}(0)")
            return Lead(k, {F0: c})
        if u.e and f in ("besselj", "besseli", "bessely") and _decay(u.e, k) is not None and u.a:
            return self._bessel0(f, orders[0], u)
        if u.e and f != "log":
            lam = _decay(u.e, k)
            if lam is not None:                             # u itself is smaller than every power
                n = Fraction(k.m) + max(F0, -u.v)
                u = Lead(k, None, u.v + n, u.part() * arb(0).union(_exp_bound(lam, n, k)))
        if f == "exp":
            if u.e:
                raise NotProvable("an exponential of an exponential")
            grow = {-p: c for p, c in u.a.items() if p < 0}
            rest = Lead(k, {p: c for p, c in u.a.items() if p >= 0}, u.w, u.r)
            if u.w is not None and u.w < 0:
                grow[-u.w] = K(u.r)
                rest = Lead(k, {p: c for p, c in u.a.items() if p >= 0})
            out = self._of_settled("exp", [], rest) if rest.v is not None else one
            return Lead(k, out.a, out.w, out.r, grow)
        if f == "log":
            return self._log(u)
        growing = bool(u.e) and _decay({q: -c for q, c in u.e.items()}, k) is not None
        if u.e and not growing:
            raise NotProvable("an exponential whose direction is not certain")
        if not growing and u.v >= 0:
            if f in ("besselj", "besseli", "bessely") and u.v > 0:
                return self._bessel0(f, orders[0], u)
            return self._of_settled(f, orders, u)
        # u runs to infinity
        if f in ("sin", "cos"):
            return Lead(k, None, F0, arb(0, 1))
        if f in ("sinh", "cosh"):
            a, b = self._of("exp", [], u), self._of("exp", [], -u)
            return (a + (b if f == "cosh" else -b)).scale(K(q=HALF))
        if f == "tanh":
            a, b = self._of("exp", [], u), self._of("exp", [], -u)
            return (a + (-b)) * (a + b).inv()
        sign = _sign(u)
        if f == "atan":
            return Lead(k, {F0: K(q=HALF * sign, m=PI)}) + -self._of("atan", [], u.inv())
        if f == "asinh":
            if sign < 0:
                return -self._of(f, [], -u)
            return self._log(u + (u * u + one).power(HALF))
        if f == "acosh" and sign > 0:
            return self._log(u + (u * u + -one).power(HALF))
        if f in ("erfc", "erf"):
            if sign > 0:
                g = self._of("exp", [], -(u * u)) * Lead(k, None, F0, arb(0).union(arb(1)))
            else:
                g = Lead(k, {F0: K(q=Fraction(2))}) + -(self._of("exp", [], -(u * u)) * Lead(k, None, F0, arb(0).union(arb(1))))
            return g if f == "erfc" else one + -g
        if f == "digamma" and sign > 0:                      # log x - 1/x < digamma(x) < log x for x > 0
            return self._log(u) + u.inv() * Lead(k, None, F0, arb(0).union(arb(-1)))
        if f == "besselj" and orders[0].b >= 0 and sign > 0:  # |J_nu(x)| <= 1 for x > 0 and nu >= 0 (DLMF 10.14.1)
            return Lead(k, None, F0, arb(0, 1))
        if f == "besselk" and sign > 0:
            # sqrt(2x/pi) exp(x) K_nu(x) runs monotonically to 1 (down for |nu| > 1/2, up below)
            lo = self._smallest(u)
            end = ((2 * lo / arb.pi()).sqrt() * lo.exp() * acb(lo).bessel_k(acb(orders[0].b)).real)
            return (u.power(-HALF) * self._of("exp", [], -u)).scale(K((arb.pi() / 2).sqrt())) * \
                Lead(k, None, F0, arb(1).union(end))
        raise NoRule(f"{f}() of something that runs to infinity has no rigorous bound here yet")

    def _smallest(self, u: Lead) -> arb:
        """A lower bound of an expansion that runs to +infinity, over the range."""
        if u.e:
            raise NotProvable("the size of an exponential")
        out = arb((u.part() * u.k.eps ** _ball(u.v)).lower())
        if not out > 0:
            raise NotProvable("an expression that is not certainly large at the end of the range")
        return out

    def _of_settled(self, f: str, orders: list, u: Lead) -> Lead:
        """f(c + u) for an expansion that settles at the constant c."""
        k = u.k
        c = u.a.get(F0, K(q=F0))
        rest = Lead(k, {p: x for p, x in u.a.items() if p != 0}, u.w, u.r)
        if u.w is not None and u.w <= 0:                      # it stays in a ball, and so does the function
            out = _coefs(f, orders, u.part(), 1)[0] if f != "abs" else abs(u.part())
            if not out.is_finite():
                raise NotProvable("a function of something known only by its size")
            return Lead(k, None, F0, out)
        if f == "abs":
            if c.b > 0:
                return u
            if c.b < 0:
                return -u
            return u if _sign(u) > 0 else -u
        # at the ends of their domains these are singular, but built from functions that are not
        one = Lead(k, {F0: K(q=F1)})
        edge = c.fraction is not None and abs(c.q) == 1
        if f == "acosh" and edge:
            return self._log(u + (u * u + -one).power(HALF))
        if f == "acos" and edge and c.q == 1:
            return self._of("atan", [], ((one + -u) * (one + u).inv()).power(HALF)).scale(K(q=Fraction(2)))
        if f == "asin" and edge and c.q == 1:
            return Lead(k, {F0: K(q=HALF, m=PI)}) + -self._of("acos", [], u)
        if f == "atanh" and edge:
            return (self._log(one + u) + -self._log(one + -u)).scale(K(q=HALF))
        if f == "tan" and c.q is not None and c.m == PI and (c.q - HALF).denominator == 1:
            return self._of("sin", [], u) * self._of("cos", [], u).inv()
        first = None
        if not orders:
            first = _exact_fn(f, c)
            if first is None:
                first = _named(f, c, _coefs(f, orders, c.b, 1)[0])

        def coefs(m):
            out = [K(x) for x in _coefs(f, orders, c.b, m)]
            if first is not None:
                out[0] = first
            return _exact_odd(f, c, out)
        return _compose(coefs, lambda h, m: _coefs(f, orders, c.b + h, m + 1)[m], rest, k)

    def _log(self, u: Lead) -> Lead:
        """log of an expansion exp(E) t^v (c + ...): E + v log t + log(c + ...)."""
        k = u.k
        if u.v is None or not u.a:
            raise NotProvable("a logarithm of something known only by its size")
        v, c = u.v, u.a[u.v]
        if not c.b > 0:
            raise NotProvable("a logarithm of something not certainly positive at the end of the range")
        ci = c.inv()
        s = Lead(k, {p - v: x * ci for p, x in u.a.items() if p != v}, None if u.w is None else u.w - v,
                 None if u.w is None else u.r * ci.b)
        out = _compose(lambda m: [K(q=F0)] + [K(q=Fraction((-1) ** (i + 1), i)) for i in range(1, m)],
                       lambda h, m: _coefs("log", [], 1 + h, m + 1)[m], s, k)
        if c.fraction != 1:
            out = out + Lead(k, {F0: _named("log", c, c.b.log())})
        if v:
            d = Fraction(1, 8)                              # |log t| <= size * t^(-1/8) on (0, eps]
            size = -k.eps.log() * k.eps ** _ball(d) if -k.eps.log() > _ball(1 / d) else 1 / (_ball(d) * arb(1).exp())
            if not k.eps < 1:
                raise NotProvable("a logarithm on a range that reaches 1")
            out = out + Lead(k, None, -d, -arb(0).union(size) * _ball(v))
        if u.e:
            return out + Lead(k, {-q: x for q, x in u.e.items()})
        if v < 0:
            low = arb(self._smallest(u).log().lower())
            out.low = low if low > 0 else None
        return out

    def _bessel0(self, f: str, nu: K, u: Lead) -> Lead:
        """J, I and Y of something that vanishes at the end of the range, from their series at 0."""
        k = u.k
        w = (u * u).scale(K(q=Fraction(1, 4)))
        if w.e:
            w = _collapse(w, Fraction(k.m))
        sgn = 1 if f == "besseli" else -1
        if f in ("besselj", "besseli"):
            if nu.fraction is None or nu.q <= -1:
                raise NoRule("a Bessel function of this order near 0")
            n = nu.q

            def term(i):
                d = F1
                for j in range(1, i + 1):
                    d = d * j * (n + j)
                return Fraction(sgn ** i) / d
            # the m-th coefficient over |w| <= h is at most exp(h)/(m! (nu + 1)_m)
            s = _compose(lambda m: [K(q=term(i)) for i in range(m)],
                         lambda h, m: arb(0, 1) * abs(_ball(term(m))) * arb(abs(h).upper()).exp(), w, k)
            return s * u.scale(K(q=HALF)).power(n).scale(K((1 + _ball(n)).rgamma())) if n else s
        if nu.fraction not in (0, 1):
            raise NoRule("a Bessel function of the second kind of this order near 0")
        if not w.part().abs_upper() * k.eps ** _ball(w.v) < arb(1):
            raise NotProvable("a Bessel function of the second kind: the range near 0 is too wide")
        j = self._bessel0("besselj", nu, u)
        log_ = self._log(u.scale(K(q=HALF)))
        two = K(q=Fraction(2), m=(("pi", -1),))
        if nu.q == 0:                                       # (2/pi)((log(z/2) + gamma) J0 + w - ...), |rest| <= 2 w
            return ((log_ + Lead(k, {F0: K(arb.const_euler())})) * j + w * Lead(k, None, F0, arb(0, 2))).scale(two)
        return (log_ * j + -u.inv() + u * Lead(k, None, F0, arb(0, 2))).scale(two)

    def _modulus(self, t: dict, var: str, x: Lead, env: Env):
        """J_nu(z)^2 + Y_nu(z)^2 for z that runs to infinity and nu >= 0: z times it runs monotonically to 2/pi (DLMF
        10.18: down for nu > 1/2, up below), so it lies between 2/pi and its value at the near end of the range."""
        squares = {}
        for y in t["args"]:
            if y.get("op") == "^" and y["args"][1] == {"num": "2"} and y["args"][0].get("fn") in ("besselj", "bessely"):
                squares[y["args"][0]["fn"]] = y["args"][0]["args"]
        if len(t["args"]) != 2 or len(squares) != 2 or squares["besselj"] != squares["bessely"]:
            return None
        nu, z = squares["besselj"]
        if uses(nu, var):
            return None
        nu, z = self.constant(nu, env), self.lead(z, var, x, env)
        if z.e or z.v is None or z.v >= 0 or not nu.b >= 0:
            return None
        near = self._smallest(z)
        there = near * (acb(near).bessel_j(acb(nu.b)) ** 2 + acb(near).bessel_y(acb(nu.b)) ** 2).real
        return z.inv() * Lead(x.k, None, F0, there.union(2 / arb.pi()))

    # ------------------------------------------------------------------------------------------ integrals
    def _integral(self, t: dict, env: Env, an: bool) -> acb:
        var = t["var"]
        body, lo_t, hi_t = t["args"]

        def limit(e):
            if e == {"const": "oo"}:
                return math.inf
            if e.get("op") == "*" and {"const": "oo"} in e["args"]:
                return -math.inf
            return self.ball(e, env, an)
        lo, hi = limit(lo_t), limit(hi_t)
        nested = an or any(not (v.real.rad() < abs(v).upper() * arb(2) ** -30 + arb(2) ** -900 and v.imag.is_zero())
                           for n, v in env.items() if n in _names(body))
        calls = [0]

        def g(z, analytic=False):
            calls[0] += 1
            if calls[0] % 16 == 0:
                self.tick()
            try:
                return self.ball(body, env.bind(var, z, moving=True), an or bool(analytic))
            except (ZeroDivisionError, ValueError, ArithmeticError):
                return _nan()

        def path(z, analytic):
            if self.pending is not None:
                return _nan()
            try:
                return g(z, analytic)
            except BaseException as exc:                        # kept, and raised once Arb has returned
                self.pending = exc
                return _nan()

        def arb_integral(a, b, rel, tol, limit=5_000_000):
            out = acb.integral(path, a, b, rel_tol=rel, abs_tol=tol, eval_limit=limit,
                               depth_limit=4 * self.bits)
            if self.pending is not None:
                exc, self.pending = self.pending, None
                raise exc
            return out
        rel = arb(2) ** (12 - self.bits)
        if nested:
            if any(isinstance(v, float) for v in (lo, hi)):
                raise NotProvable("an infinite integral inside an integral")
            if not (lo.is_finite() and hi.is_finite()):
                return _nan()
            # on a wide ball of the outer variable no inner goal below that width can be met: do not try
            wide = arb(2) ** (20 - self.bits)
            for n in _names(body) & env.moving:
                v = env[n]
                r = (v.real.rad() + v.imag.rad() + abs(v.imag.mid())) / (abs(v).upper() + arb(2) ** -900)
                wide = wide.max(arb(r.mid()) / 16)
            return arb_integral(lo, hi, arb(wide.mid()), arb(0), 2000 + 20 * self.bits)
        ends = {}
        for side, e, sign in ((0, lo, 1), (1, hi, -1)):
            if isinstance(e, float):
                ends[side] = "infinite"
                continue
            other = hi if side == 0 else lo
            width = abs(other.real - e.real) if not isinstance(other, float) else arb(1)
            if width.is_zero():
                return acb(0)
            near = g(acb(arb(e.real.mid(), (width.upper() * arb(2) ** -24 + e.real.rad()).upper()),
                         arb(0, (width.upper() * arb(2) ** -24).upper())), True)
            if not near.is_finite():
                ends[side] = "singular"
        if not ends:
            return self._path(arb_integral, g, lo, hi, rel)
        return self._open_integral(t, env, lo, hi, ends, arb_integral, g, rel)

    def _scale(self, g, a, b) -> arb:
        """The rough size of an integral, from 24 points: it only sets how small the error should be made."""
        big = arb(0)
        for i in range(24):
            x = a + (b - a) * arb(2 * i + 1) / 48
            v = g(acb(x.mid()))
            if v.is_finite():
                big = big.max(abs(v).mid() * abs(b - a).mid() / 24) if not big.is_nan() else big
        return arb(big.mid())

    def _path(self, arb_integral, g, a, b, rel, size=None):
        size = self._scale(g, a.real, b.real) if size is None else size
        out = arb_integral(a, b, rel, size * rel)
        if not out.is_finite():
            raise NotProvable("an integral that could not be enclosed (a singular point on the path)")
        return out

    def _open_integral(self, t, env, lo, hi, ends, arb_integral, g, rel) -> acb:
        """An integral with an end that is infinite, or where the integrand is singular or 0/0: the piece next to each
        such end from the integrand's expansion there, the rest by Arb."""
        var, body = t["var"], t["args"][0]
        ex = [self.exact(x, env) if not isinstance(v, float) else None for x, v in zip(t["args"][1:], (lo, hi))]
        K_ = [ex[i] if ex[i] is not None else (self.constant(t["args"][1 + i], env) if not isinstance(v, float) else None)
              for i, v in enumerate((lo, hi))]
        finite = [None if isinstance(v, float) else v.real for v in (lo, hi)]
        if lo == math.inf or hi == -math.inf or (None not in finite and finite[1] < finite[0]):
            swap = {**t, "args": [body, t["args"][2], t["args"][1]]}
            return -self._open_integral(swap, env, hi, lo, {1 - i: v for i, v in ends.items()}, arb_integral, g, rel)
        if None not in finite and not finite[0] < finite[1]:
            raise NotProvable("an integral over a range that cannot be told from nothing")
        # where the middle starts and stops
        if finite[0] is None and finite[1] is None:
            mid = arb(0)
        elif finite[1] is None:
            mid = finite[0] + 1
        elif finite[0] is None:
            mid = finite[1] - 1
        else:
            mid = (finite[0] + finite[1]) / 2
        why = []

        def piece(side, eps):
            """The integral over the piece next to one end (t in (0, eps])."""
            k = _End(eps)
            if ends[side] == "infinite":
                x = Lead(k, {Fraction(-1): K(q=F1 if side else -F1)})
            else:
                x = Lead(k, {F0: K_[side], F1: K(q=F1 if side == 0 else -F1)})
            f = self.lead(body, var, x, env)
            return _integrate_end(f, ends[side] == "infinite")
        size = arb(0)
        done, at = {}, {}
        # the size of the whole, roughly: the middle with generous ends
        spans = []
        for side in (0, 1):
            if ends.get(side) == "infinite":
                spans += [(mid + (2 * side - 1) * (arb(4) ** i if i else 0), mid + (2 * side - 1) * arb(4) ** (i + 1))
                          for i in range(0, 8)]
            elif side in ends:
                w = mid - finite[side]
                spans += [(finite[side] + w / arb(8) ** (i + 1), finite[side] + w / arb(8) ** i) for i in range(0, 6)]
            else:
                spans.append((finite[side], mid))
        for a, b in spans:
            s = self._scale(g, a, b)
            if s.is_finite():
                size = size + s
        target = size * arb(2) ** (-(self.bits * 3) // 4)
        for side, kind in ends.items():
            if kind == "infinite":
                start = 3 + max(0, int(float(abs(mid).upper().log() / arb(2).log())) if abs(mid) > 1 else 0)
                tries = [arb(2) ** -(start + i) for i in range(0, 64)] + [arb(2) ** -(64 + start + 8 * i) for i in range(1, 60)]
            else:
                w = abs(mid - finite[side])
                tries = [w * arb(2) ** -(1 + i) for i in range(0, 24)] + [w * arb(2) ** -(24 + 4 * i * i) for i in range(1, 24)]
            best = None
            misses = 0
            for eps in tries:
                self.tick()
                eps = arb(eps.mid())
                try:
                    v = piece(side, eps)
                except (NotProvable, ZeroDivisionError, ValueError) as exc:
                    if isinstance(exc, (OutOfTime, NoRule)):
                        raise
                    why.append(str(exc))
                    continue
                if not v.is_finite():
                    continue
                if best is None or v.rad() < best[0].rad():
                    best, misses = (v, eps), 0
                else:
                    misses += 1
                if v.rad() <= target or misses > 12:
                    break
            if best is None:
                raise NotProvable("an integral with an end that has no rigorous bound here: "
                                  + (why[-1] if why else "its end piece is not finite"))
            done[side], at[side] = best
            if kind == "infinite" and best[1] < arb(2) ** -24 and any(
                    y.get("fn") in ("sin", "cos", "besselj", "bessely") and uses(y, var) for y in _walk(body)):
                raise NoRule("an integrand that oscillates and falls only like a power: millions of waves to integrate")
        # the middle, in pieces that shrink towards a singular end and grow towards infinity
        cuts = []
        for side in (0, 1):
            sgn = 1 if side == 0 else -1
            if side not in ends:
                cuts.append(finite[side])
                continue
            if ends[side] == "infinite":
                far = 1 / at[side] * (1 if side else -1)
                pts = [far]
                step = 1 / at[side]
                while step > 64 * (1 + abs(mid)):
                    step = step / 16
                    pts.append(arb((step * (1 if side else -1)).mid()))
            else:
                pts = [finite[side] + sgn * at[side]]
                step = at[side]
                w = abs(mid - finite[side])
                while step * 64 < w:
                    step = step * 16
                    pts.append(arb((finite[side] + sgn * step).mid()))
            cuts += pts if side == 0 else pts[::-1]
        total = acb(sum(done.values(), arb(0)))
        for a, b in zip(cuts, cuts[1:]):
            v = arb_integral(acb(a), acb(b), rel, size * rel)
            if not v.is_finite():
                raise NotProvable("an integral that could not be enclosed (a singular point on the path)")
            total = total + v
        return total

    # ------------------------------------------------------------------------------------------ sums
    def _whole(self, t, env, what):
        v = self.exact(t, env)
        if v is None or v.m or v.q.denominator != 1:
            raise NotProvable(f"a {what} whose limits are not whole numbers")
        return int(v.q)

    def _nprod(self, t, env, an):
        return self._nsum(t, env, an, True)

    def _nsum(self, t, env, an, product: bool = False) -> acb:
        var = t["var"]
        body, lo_t, hi_t = t["args"]
        lo = self._whole(lo_t, env, "sum")

        def term(n):
            if n % 16 == 0:
                self.tick()
            try:
                return self.ball(body, env.bind(var, acb(n), K(q=Fraction(n))), an)
            except ZeroDivisionError:
                return _nan()
        if hi_t != {"const": "oo"}:
            hi = self._whole(hi_t, env, "sum")
            if hi - lo > MAX_TERMS:
                raise NotProvable("a sum of too many terms")
            out = acb(1 if product else 0)
            for n in range(lo, hi + 1):
                out = out * term(n) if product else out + term(n)
            return out
        if an or product:
            raise NotProvable("an infinite sum inside an integrand")
        head, n, stop = acb(0), lo, max(lo, 0) + 16
        best, why = None, "its tail is not finite"
        while True:
            while n < stop:
                head = head + term(n)
                n += 1
            if not head.is_finite():
                raise NotProvable("a sum with a term that is not finite")
            try:
                k = _End(arb(1) / n, *((14, 14) if n < 2048 else (40, 40)))
                tail = _sum_end(self.lead(body, var, Lead(k, {Fraction(-1): K(q=F1)}), env), n)
                if tail.is_finite():
                    out = head + acb(tail)
                    if best is None or out.real.rad() < best.real.rad():
                        best = out
                    if tail.rad() <= abs(out).upper() * arb(2) ** (-(self.bits * 3) // 4) or tail.rad() <= head.real.rad():
                        return out
            except (NotProvable, ZeroDivisionError, ValueError) as exc:
                if isinstance(exc, (OutOfTime, NoRule)):
                    raise
                why = str(exc)
                if n > 6000 and best is None:
                    raise NotProvable(f"an infinite sum with no rigorous bound on its tail here: {why}") from None
            if n > 200_000:
                if best is not None:
                    return best
                raise NotProvable(f"an infinite sum with no rigorous bound on its tail here: {why}")
            stop = n * 2 if n < 4096 else n + 4096

    # ------------------------------------------------------------------------------------------ roots
    def _root(self, t, env, an) -> acb:
        """root(f, x, x0): found from x0 by the secant method, as mpmath does, then proven (see the module's text)."""
        if an:
            raise NotProvable("a root inside an integrand")
        var = t["var"]
        body, start = t["args"]

        def f(x: arb) -> arb:
            self.tick()
            v = self.ball(body, env.bind(var, acb(x)))
            if not v.is_finite() or not v.imag.contains(0):
                raise NotProvable("a root of a function that is not finite and real near the root")
            return v.real
        x0 = self.ball(start, env)
        if not x0.is_finite() or not x0.imag.contains(0):
            raise NotProvable("a root search from a value that is not a real number")
        full = ctx.prec
        a = arb(x0.real.mid())
        r = None
        low = Evaluator(min(full, 128), self.deadline)
        try:
            # the search, at a low precision: which root is found does not depend on the last digits
            def rough(x):
                v = low.ball(body, env.bind(var, acb(x)))
                if not v.is_finite() or not v.imag.contains(0):
                    raise NotProvable("a root search that leaves the domain of its function")
                return arb(v.real.mid())

            def step(b, c):
                """c and the function there, or, where it has no real value, a point closer to b where it has."""
                for _ in range(60):
                    try:
                        return c, rough(c)
                    except NotProvable as exc:
                        if isinstance(exc, (OutOfTime, NoRule)):
                            raise
                        c = arb(((b + c) / 2).mid())
                raise NotProvable("a root search that leaves the domain of its function")
            fa = rough(a)
            b, fb = step(a, arb((a + arb(1) / 4).mid()))
            for _ in range(100):
                if fb.is_zero() or (fb - fa).is_zero():
                    break
                c = arb((b - fb * (b - a) / (fb - fa)).mid())
                a, fa = b, fb
                if abs(c - a) <= abs(c) * arb(2) ** -60:
                    b = c
                    break
                b, fb = step(a, c)
            else:
                raise NotProvable("a root search that did not settle")
            r = b
        finally:
            ctx.prec = full
        d = diff(body, var)
        # polish, then prove, at the full precision
        good = 50
        slope = self.ball(d, env.bind(var, acb(r))).real
        while good < full:
            r = arb((r - f(r) / slope.mid()).mid())
            good = good * 2
            if good < full and slope.rel_accuracy_bits() < good:
                slope = self.ball(d, env.bind(var, acb(r))).real
        fr = f(r)
        spread = (abs(fr) / abs(arb(slope.mid()))).upper() * 4 + abs(r).upper() * arb(2) ** (16 - full)
        for _ in range(6):
            wide = arb(r, arb(spread.upper()))
            s = self.ball(d, env.bind(var, acb(wide)))
            if s.is_finite() and s.imag.contains(0) and not s.real.contains(0):
                step = fr / s.real
                if abs(step).upper() < arb(spread.upper()):
                    whole = self.ball(body, env.bind(var, acb(wide)))
                    if whole.is_finite() and whole.imag.contains(0):
                        # exactly one root in `wide`. It is also caught between two points where the function has
                        # opposite signs, so that its being there does not rest on the derivative
                        out = r - step
                        for widen in (2, 16, 256):
                            a, b = (arb((out.mid() + s_ * widen * (out.rad() + abs(out) * arb(2) ** (4 - full))).mid())
                                    for s_ in (-1, 1))
                            if not (wide.contains(a) and wide.contains(b)):
                                break
                            fa, fb = f(a), f(b)
                            if (fa > 0 and fb < 0) or (fa < 0 and fb > 0):
                                return acb(a.union(b))
                        raise NotProvable("a root at which the function does not certainly change its sign")
            spread = spread * 16
        raise NotProvable("a root that could not be isolated (a multiple root, or a function too flat there)")


def _exact_odd(f: str, c: K, out: list) -> list:
    """The Taylor coefficients at 0 that are exactly 0 (an even or odd function), and the simple exact ones."""
    if c.q != 0:
        return out
    odd = {"sin", "tan", "atan", "sinh", "tanh", "asinh", "asin", "atanh", "erf"}
    for i in range(len(out)):
        if (f in odd and i % 2 == 0) or (f in ("cos", "cosh") and i % 2):
            out[i] = K(q=F0)
        elif f in ("exp", "sinh", "cosh"):
            out[i] = K(q=Fraction(1, math.factorial(i)))
        elif f in ("sin", "cos"):
            out[i] = K(q=Fraction((-1) ** (i // 2), math.factorial(i)))
    return out


def _sign(u: Lead) -> int:
    """The sign of an expansion over the whole range, where it is certain."""
    p = u.part() if u.v is not None else arb(0)
    if p > 0:
        return 1
    if p < 0:
        return -1
    raise NotProvable("an expression whose sign at the end of the range is not certain")


def _flat(args: list) -> list:
    """The factors of a product, with products inside it opened."""
    return [z for y in args for z in (_flat(y["args"]) if y.get("op") == "*" else [y])]


def _pair_gammas(args: list, var: str) -> list:
    """The factors of a product, with gamma(n + a)^(+-1) bounded as n runs to infinity (see _gamma_factors)."""
    gam, rest = [], []
    for y in args:
        p, g = (Fraction(y["args"][1]["num"]), y["args"][0]) if y.get("op") == "^" and "num" in y["args"][1] else (F1, y)
        if g.get("fn") in ("gamma", "factorial") and uses(g, var) and p.denominator == 1:
            gam.append((g["args"][0] if g["fn"] == "gamma" else _add(g["args"][0], _num(1)), int(p)))
        elif g.get("fn") == "exp" and any(z.get("fn") == "loggamma" and uses(z, var) for z in _walk(g)) and p == 1 \
                and g["args"][0].get("op") == "+":
            other = []
            for z in g["args"][0]["args"]:
                s, lg = (1, z) if z.get("fn") == "loggamma" else (None, None)
                if z.get("op") == "*" and len(z["args"]) == 2 and z["args"][0] == {"num": "-1"} \
                        and z["args"][1].get("fn") == "loggamma":
                    s, lg = -1, z["args"][1]
                if lg is not None and uses(lg, var):
                    gam.append((lg["args"][0], s))
                else:
                    other.append(z)
            if other:
                rest.append(_fn("exp", _add(*other)))
        else:
            rest.append(y)
    return rest + ([_gamma_factors(gam, var)] if gam else [])


def _walk(t):
    yield t
    for x in t.get("args", []):
        yield from _walk(x)


def _gamma_factors(gam: list, var: str):
    """A bound for a product of gamma(beta n + a)^(+-1) as n runs to infinity. A numerator's gamma is divided by a
    denominator's with the same beta: gamma(x + s)/gamma(x) for s >= 0 and x >= 2 is at most (x + s)^s (the mean
    value theorem for log gamma, whose derivative at y is at most log y), and for s < 0 its inverse is at least 1. A
    gamma left over in a denominator is bounded from below by the tangent of log gamma, which is convex:
    log gamma(x) >= log gamma(x0) + digamma(x0) (x - x0)."""
    def build(ev, x, env):
        k = x.k
        up, down = [], []
        for arg, p in gam:
            u = ev.lead(arg, var, x, env)
            if u.e or u.w is not None or set(u.a) - {Fraction(-1), F0} or Fraction(-1) not in u.a:
                raise NoRule("gamma() of something that is not linear in the variable")
            b, c = u.a[Fraction(-1)], u.a.get(F0, K(q=F0))
            if not b.b > 0 or b.q is None:
                raise NotProvable("gamma() of something that runs to minus infinity")
            (up if p > 0 else down).extend([(b, c, arg)] * abs(p))
        out = Lead(k, {F0: K(q=F1)})
        for b, c, _ in up:
            i = next((i for i, (b2, _, _) in enumerate(down) if b2.q == b.q), None)
            if i is None:
                raise NoRule("gamma() that grows without one to divide it")
            c2 = down.pop(i)[1]
            s = c.b - c2.b
            low = b.b / k.eps + (c.b.min(c2.b))
            if not low > 2:
                raise NotProvable("gamma(): the range is not far enough out")
            if s <= 0:
                out = out * Lead(k, None, F0, arb(0).union(arb(1)))
            else:
                n = Fraction(math.ceil(float(s.upper()) * 8 + 1e-9), 8)
                top = (b.b + (abs(c.b) + abs(c2.b)) * k.eps).max(arb(1))       # (x + s) t <= top, and t <= 1
                if not k.eps < 1:
                    raise NotProvable("gamma(): the range is not far enough out")
                out = out * Lead(k, None, -n, arb(0).union(top ** _ball(n)))
        for b, c, arg in down:
            x0 = b.b / k.eps + c.b
            if not x0 > 2:
                raise NotProvable("gamma(): the range is not far enough out")
            psi = x0.digamma()
            const = (psi * (x0 - c.b) - x0.lgamma()).exp()
            name = f"digamma {ev.name(arg, env)} {k.eps.mid().man_exp()}"
            out = out * Lead(k, None, F0, arb(0).union(const), {F1: K(-psi * b.b, -b.q, ((name, 1),))})
        return out
    return build


def _collapse(f: Lead, extra: Fraction) -> Lead:
    """An expansion with a falling exponential, as a remainder of a high power of t."""
    if not f.e:
        return f
    lam = _decay(f.e, f.k)
    if lam is None:
        raise NotProvable("an integrand or a term that does not certainly fall")
    n = extra + max(F0, -f.v)
    return Lead(f.k, None, f.v + n, f.part() * arb(0).union(_exp_bound(lam, n, f.k)))


def _integrate_end(f: Lead, infinite: bool) -> arb:
    """The integral over the piece next to the end: of f dt for t in (0, eps], or of f dt/t^2 at infinity."""
    if f.v is None:
        return arb(0)
    f = _collapse(f, Fraction(8))
    shift = F1 if infinite else -F1                           # t^p dt/t^2 -> t^(p-1)/(p-1);  t^p dt -> t^(p+1)/(p+1)
    if f.v <= shift:
        raise NotProvable("an integrand that does not fall fast enough at the end of its range")
    out = arb(0)
    for p, c in f.a.items():
        out = out + c.b * f.k.eps ** _ball(p - shift) / _ball(p - shift)
    if f.w is not None:
        out = out + f.r * f.k.eps ** _ball(f.w - shift) / _ball(f.w - shift)
    return out


def _sum_end(f: Lead, n: int) -> arb:
    """The sum of f over the whole numbers from n on, t = 1/index: sum of k^-p = zeta(p, n)."""
    if f.v is None:
        return arb(0)
    f = _collapse(f, Fraction(8))
    if f.v <= 1:
        raise NotProvable("terms that do not fall fast enough (or whose signs would have to be counted on)")
    out = arb(0)
    for p, c in f.a.items():
        out = out + c.b * _ball(p).zeta(arb(n))
    if f.w is not None:
        out = out + f.r * _ball(f.w).zeta(arb(n))
    return out


def _bound(t: dict) -> set:
    """The variables bound inside a tree (a pure form names each of them once, so none is also free)."""
    return {x["var"] for x in _walk(t) if "var" in x}


_NAMES = {}


def _names(t: dict) -> set:
    k = id(t)
    if k not in _NAMES or _NAMES[k][0] is not t:
        if len(_NAMES) > 5000:
            _NAMES.clear()
        _NAMES[k] = (t, {x["sym"] for x in _walk(t) if "sym" in x})
    return _NAMES[k][1]


def _plain(t, names: dict):
    """The tree with its bound variables numbered from its own top, without how a number was written: two copies of
    one integral, sum or root are then the same text."""
    if "sym" in t:
        return names.get(t["sym"], t["sym"])
    if "num" in t:
        return [t["num"]]
    if "const" in t:
        return [t["const"], 0]
    inner = {**names, t["var"]: f"#{len(names)}"} if "var" in t else names
    return [t.get("op") or t["fn"]] + [_plain(x, inner if i == 0 else names) for i, x in enumerate(t["args"])]


# ---------------------------------------------------------------------------------------------- the proof of a value
def bounds(x: arb, digits: int) -> tuple[Decimal, Decimal]:
    """Two decimals of about `digits` digits between which every number of the ball lies."""
    if x.is_zero():
        return Decimal(0), Decimal(0)
    mid, rad, e = (int(v) for v in x.mid_rad_10exp(digits))
    lo, hi = mid - rad, mid + rad
    before = ctx.prec
    ctx.prec = before + 4 * digits + 64
    try:
        ten = arb(10) ** fmpz(e)
        if not (arb(fmpz(lo)) * ten <= x and x <= arb(fmpz(hi)) * ten):
            lo, hi = lo - 1, hi + 1                            # an end of the ball that is the decimal itself
            if not (arb(fmpz(lo)) * ten <= x and x <= arb(fmpz(hi)) * ten):
                raise ArithmeticError("the decimal bounds do not hold the ball")
    finally:
        ctx.prec = before
    return _decimal(lo, e), _decimal(hi, e)


def _decimal(n: int, e: int) -> Decimal:
    return Decimal((int(n < 0), tuple(int(c) for c in str(abs(n))), e))


def enclose(tree: dict, values: dict, constants: dict, digits: int = 30, seconds: float = 60.0,
            derived: dict | None = None) -> tuple[Decimal, Decimal, int]:
    """(lower, upper, digits): two decimals between which the tree's true value at the point is proven to lie, so close that
    every number between them rounds to the same decimal of `digits` digits (both equal to the value where it is an
    exact decimal). The digits returned are the ones asked for, or fewer where the value is too close to the middle
    between two decimals of that many for any enclosure to tell them apart. values: symbol -> Fraction (exact
    inputs); constants: symbol -> its tree (exact decimals and pi); derived: symbol -> tree, quantities computed first
    from the others, in order (a parametric form's inputs).
    Raises NotProvable, with the reason, when the value is not proven."""
    before = ctx.prec
    deadline = time.process_time() + seconds                  # processor time: the same on a busy machine
    bits = max(160, int(digits * 3.33) + 70)
    said = None
    failures = 0
    try:
        while bits <= MAX_BITS:
            ev = Evaluator(bits, deadline)
            env = Env({n: acb(_ball(q)) for n, q in values.items()}, {n: K(q=q) for n, q in values.items()})
            for group in (constants, derived or {}):
                for n, t in group.items():
                    q = ev.exact(t, env)
                    env = env.bind(n, acb(q.b) if q is not None else _real_ball(ev.ball(t, env)), q)
            q = ev.exact(tree, env)
            if q is not None and not q.m:
                return *_exact_bounds(q.q, digits), digits
            try:
                v = _real_ball(ev.ball(tree, env))
                for more in (8, 24):                           # 24: where the digits after the last one are 4999 ... or
                    lo, hi = bounds(v.real, digits + more)     # 5000 ..., and eight of them do not tell
                    apart = (lo > 0) == (hi > 0) and lo and hi                                       # from 0
                    if lo == hi or (apart and rounded(lo, digits) == rounded(hi, digits)):
                        return lo, hi, digits
                if apart and CTX.subtract(hi, lo) < CTX.abs(lo).scaleb(-digits - 16, CTX):
                    n = next(n for n in range(digits - 1, 0, -1) if rounded(lo, n) == rounded(hi, n))
                    return lo, hi, n                           # the value is the middle itself, or as good as
                if not apart and ev.vanishes(tree, env):
                    return Decimal(0), Decimal(0), digits
                said = (f"at {bits} bits the enclosure is still too wide"
                        + ("" if apart else " (the value cannot be told from 0)"))
                failures = 0
            except OutOfTime:
                raise NotProvable("the proof ran out of time" + (f" ({said})" if said else "")) from None
            except NotProvable as exc:
                said = str(exc)
                failures += 1
                if failures >= 2 or isinstance(exc, NoRule):   # more precision did not help
                    raise
            bits = bits * 8 // 5
        raise NotProvable(said)
    finally:
        ctx.prec = before


def _real_ball(v: acb) -> acb:
    if not v.is_finite():
        raise NotProvable("the value could not be enclosed")
    if not v.imag.contains(0):
        raise NotProvable("the value is not real")
    return acb(v.real)


def _exact_bounds(q: Fraction, digits: int) -> tuple[Decimal, Decimal]:
    """An exact fraction as its own two bounds where it is a decimal of reasonable length, else the decimals of
    digits + 8 digits (or a few more) on both sides of it."""
    if not q:
        return Decimal(0), Decimal(0)
    d = q.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    e = len(str(abs(q.numerator))) - len(str(q.denominator)) - digits - 8
    if d == 1:
        exact = q * Fraction(10) ** (20 - e)
        if exact.denominator == 1:
            return (_decimal(int(exact), e - 20),) * 2
    while True:
        n = math.floor(q / Fraction(10) ** e)
        lo, hi = _decimal(n, e), _decimal(n + 1, e)
        if rounded(lo, digits) == rounded(hi, digits):
            return lo, hi
        e -= 8
