"""A proof that two expressions are equal, for the one family where a finite check IS a proof: polynomials.

A polynomial in one variable of degree at most d that is zero at d + 1 different points is zero everywhere. For
several variables: a polynomial of degree at most d_i in each variable x_i that is zero on a grid of (d_1 + 1) x ... x
(d_m + 1) points is zero everywhere. So if both sides of an identity are polynomials with fraction coefficients, a
bound on their degrees is read off the way they are written, and the two sides agree in exact arithmetic at every
point of such a grid, the identity is proven for every value of the variables.

degrees() reads the bound. It knows three facts beyond + - * and whole-number powers:

  * a sum over k from a fixed whole number L up to n + c, of a polynomial in k and the variables, is a polynomial in
    n for every whole number n >= L - c - 1, of degree (degree in n) + (degree in k) + 1 (Faulhaber); this is what
    makes 1^3 + 2^3 + ... + n^3 = (n(n+1)/2)^2 provable by a finite check;
  * a sum or product with fixed bounds is a polynomial if each term is;
  * binomial(x, j) with a fixed whole number j >= 0 is a polynomial in x of degree j.

Anything else (a variable in an exponent or a denominator, pi, a function of a variable) is "not a polynomial here":
no proof is attempted, and the statement stays "checked". A proof is never claimed from a numerical agreement.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import sympy as sp

from . import exactlang as X

MAX_GRID, MAX_DEGREE = 6000, 200


class NotPolynomial(Exception):
    pass


def _const(e, fixed: dict) -> Fraction:
    """The exact value of an expression with no variable in it."""
    try:
        return X.exact(e, fixed)
    except (X.NotExact, X.ExactError) as exc:
        raise NotPolynomial(str(exc)) from None


def degrees(e, variables: set, fixed: dict, valid: dict) -> dict:
    """{variable: degree bound} of e as a polynomial in `variables`; `fixed` gives exact values to every other name.
    valid collects {variable: n0}: the polynomial is the expression only for whole numbers n >= n0 of that variable.
    Raises NotPolynomial."""
    X._tick()                                             # inside X.limits: a proof search has a budget too
    names = {s.name for s in e.free_symbols}
    if not (names & variables):
        _const(e, fixed)                                  # must be a fraction: the grid check is exact arithmetic
        return {}
    if e.is_Symbol:
        return {e.name: 1}
    if e.is_Add or e.is_Mul:
        out = {}
        for a in e.args:
            for k, d in degrees(a, variables, fixed, valid).items():
                out[k] = max(out.get(k, 0), d) if e.is_Add else out.get(k, 0) + d
        return out
    if e.is_Pow:
        n = _const(e.args[1], fixed) if not ({s.name for s in e.args[1].free_symbols} & variables) else None
        if n is None or n.denominator != 1 or n < 0 or n > MAX_DEGREE:
            raise NotPolynomial("a power that is not a fixed whole number >= 0")
        return {k: d * int(n) for k, d in degrees(e.args[0], variables, fixed, valid).items()}
    if isinstance(e, sp.Function):
        name, a = e.func.__name__, e.args
        if name == "binomial":
            j = _const(a[1], fixed) if not ({s.name for s in a[1].free_symbols} & variables) else None
            if j is None or j.denominator != 1 or j < 0 or j > MAX_DEGREE:
                raise NotPolynomial("binomial with a lower index that is not a fixed whole number >= 0")
            # binomial(x, j) = x (x-1) ... (x-j+1) / j! for every x: exactlang computes it as that product for a
            # fraction or a negative whole number, and as 0 for a whole number 0 <= x < j, where the product is 0 too
            return {k: d * int(j) for k, d in degrees(a[0], variables, fixed, valid).items()}
        if name in ("nsum", "nprod"):
            var = a[1].name
            if var in variables or var in fixed:
                raise NotPolynomial("a bound variable with the name of another quantity")
            if {s.name for s in a[2].free_symbols} & variables:
                raise NotPolynomial("a lower bound that depends on a variable")
            lo = _const(a[2], fixed)
            if lo.denominator != 1:
                raise NotPolynomial("a bound that is not a whole number")
            hi_names = {s.name for s in a[3].free_symbols} & variables
            if not hi_names:
                hi = _const(a[3], fixed)
                if hi.denominator != 1 or hi - lo > 400:
                    raise NotPolynomial("fixed bounds too far apart")
                out = {}
                for k in range(int(lo), int(hi) + 1):
                    for v, d in degrees(a[0], variables, {**fixed, var: Fraction(k)}, valid).items():
                        out[v] = max(out.get(v, 0), d) if name == "nsum" else out.get(v, 0) + d
                return out
            if name == "nprod" or len(hi_names) != 1:
                raise NotPolynomial("a product up to a variable, or a bound in two variables")
            n = next(iter(hi_names))
            shift = sp.expand(a[3] - sp.Symbol(n))            # the bound must be n + c exactly
            if shift.free_symbols - {s for s in a[3].free_symbols if s.name not in variables}:
                raise NotPolynomial("an upper bound that is not n + c")
            c = _const(shift, fixed)
            if c.denominator != 1:
                raise NotPolynomial("an upper bound that is not n + a whole number")
            body = degrees(a[0], variables | {var}, fixed, valid)
            inner_from = valid.pop(var, None)                 # an inner sum up to k + c' is a polynomial in k only
            if inner_from is not None and lo < inner_from:    # from some k on: every k of this sum must be there
                raise NotPolynomial("an inner sum that is not a polynomial over the whole outer range")
            dk = body.pop(var, 0)
            body[n] = body.get(n, 0) + dk + 1
            start = int(lo - c) - 1                           # from here on the (possibly empty) sum is Faulhaber's
            valid[n] = start if valid.get(n) is None else max(valid[n], start)
            return body
    raise NotPolynomial(f"{type(e).__name__}: {str(e)[:40]}")


def prove_equal(lhs, rhs, variables: list[str], kinds: dict, lows: dict, fixed: dict | None = None,
                max_grid: int = MAX_GRID) -> dict | None:
    """A proof that lhs = rhs for every value of the variables, or None (no proof; nothing is claimed either way).
    kinds: {variable: "integer" | "real"}; lows: the lowest value of each whole-number variable in the domain (None if
    unbounded below); fixed: exact values of the other names. Returns {"degrees", "grid_points", "valid_from"}."""
    fixed = dict(fixed or {})
    valid: dict = {}
    try:
        dl = degrees(lhs, set(variables), fixed, valid)
        dr = degrees(rhs, set(variables), fixed, valid)
    except X.TooMuchWork:
        raise
    except (NotPolynomial, RecursionError, X.ExactError):
        return None
    deg = {v: max(dl.get(v, 0), dr.get(v, 0)) for v in variables}
    start = {}
    for v in variables:
        n0 = valid.get(v)
        if n0 is not None:
            # the sides are polynomials in v only for whole numbers v >= n0: the domain must lie inside that
            if kinds.get(v) != "integer" or lows.get(v) is None or lows[v] < n0:
                return None
            start[v] = max(n0, 0)
        else:
            start[v] = 0
    size = 1
    for v in variables:
        size *= deg[v] + 1
        if size > max_grid:
            return None
    try:
        for t in itertools.product(*[range(start[v], start[v] + deg[v] + 1) for v in variables]):
            env = {**fixed, **{v: Fraction(x) for v, x in zip(variables, t)}}
            if X.exact(lhs, env) != X.exact(rhs, env):
                return None
    except X.TooMuchWork:
        raise
    except (X.NotExact, X.ExactError):
        return None
    return {"degrees": deg, "grid_points": size, "valid_from": {v: n for v, n in valid.items() if n is not None}}
