"""A small, safe language for exact definitions, evaluated by Nullius itself to any precision.

A formula's exact definition is often not a closed form: an integral, an infinite sum, a special function, the
root of an equation, or a relation through a parameter. Specs for the formula library are written by AI agents, so
the definition is never run as code: it is parsed with a whitelist (names, numbers, operators, the functions below)
into a SymPy tree, and that tree is evaluated here with mpmath.

Functions, beyond + - * / ** and parentheses:
  exp log sqrt sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh abs erf erfc
  gamma(x)  loggamma(x)  zeta(s)  polylog(s, x)  besselk(n, x)  besseli(n, x)  besselj(n, x)  bessely(n, x)
  lambertw(x)  fermi(j, eta)            complete Fermi-Dirac integral: integral_0^oo x^j/(1 + exp(x - eta)) dx
  integral(f, t, a, b)                  integral of f over t from a to b (a, b may be oo or -oo)
  nsum(f, n, a, b)                      sum of f over the integer n from a to b (b may be oo)
  root(f, x, guess)                     the x near guess at which f = 0
Constants: pi, E (Euler's number), oo, euler_gamma, and the named physical constants a spec declares.
"""
from __future__ import annotations

import builtins
import keyword
import re

import mpmath as mp
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

MAX_LEN, MAX_TOKENS, MAX_DEPTH = 2000, 800, 60
GUARD = 20     # extra working digits: some methods (polylog of half-integer order, sums, quadrature) lose digits

ONE_ARG = {"exp": mp.exp, "log": mp.log, "sqrt": mp.sqrt, "sin": mp.sin, "cos": mp.cos, "tan": mp.tan,
           "asin": mp.asin, "acos": mp.acos, "atan": mp.atan, "sinh": mp.sinh, "cosh": mp.cosh, "tanh": mp.tanh,
           "asinh": mp.asinh, "acosh": mp.acosh, "atanh": mp.atanh, "abs": mp.fabs, "erf": mp.erf,
           "erfc": mp.erfc, "gamma": mp.gamma, "loggamma": mp.loggamma, "zeta": mp.zeta, "lambertw": mp.lambertw}
TWO_ARG = {"polylog": mp.polylog, "besselk": mp.besselk, "besseli": mp.besseli, "besselj": mp.besselj,
           "bessely": mp.bessely, "fermi": lambda j, eta: -mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(eta))}
BINDING = {"integral": 4, "nsum": 4, "root": 3}          # functions that bind a variable (their second argument)
FUNCTIONS = set(ONE_ARG) | set(TWO_ARG) | set(BINDING)
CONSTANTS = {"pi": sp.pi, "E": sp.E, "oo": sp.oo, "inf": sp.oo, "euler_gamma": sp.EulerGamma}

_BOUND = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]{0,11}|_b\d{1,3})$")   # _b1, _b2 ...: the pure form's bound variables
_TOKEN = re.compile(r"(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_]\w*)"
                    r"|(?P<op>\*\*|[-+*/(),^])|(?P<ws>\s+)")


class ExactError(ValueError):
    """An exact definition is unreadable, unsafe or cannot be evaluated."""


def parse(text: str, names: set[str], internal: bool = False) -> sp.Expr:
    """Parse with a whitelist: the given variable names, the functions and constants above, numbers, operators."""
    text = str(text).replace("^", "**")
    limit_len, limit_tokens = (MAX_LEN * 20, MAX_TOKENS * 20) if internal else (MAX_LEN, MAX_TOKENS)
    if not text.strip() or len(text) > limit_len:
        raise ExactError(f"expression empty or longer than {limit_len} characters")
    allowed, pos, count, seen = set(names) | FUNCTIONS | set(CONSTANTS), 0, 0, set()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ExactError(f"illegal text {text[pos:pos + 12]!r}")
        name = m.group("name")
        if name and name not in allowed:
            # a variable bound by integral / nsum / root; checked below to be bound. Every name is pinned to a
            # plain Symbol in the local namespace, so none can reach a Python builtin.
            if not _BOUND.match(name) or keyword.iskeyword(name) or name in dir(builtins):
                raise ExactError(f"unknown name {name!r}")
            seen.add(name)
        if m.group("num") and len(m.group("num")) > 60:
            raise ExactError("numeric literal too long")
        count += not m.group("ws")
        pos = m.end()
    if count > limit_tokens:
        raise ExactError(f"more than {limit_tokens} tokens")
    local = {n: sp.Symbol(n) for n in set(names) | seen}
    local.update({f: sp.Function(f) for f in FUNCTIONS})
    local.update(CONSTANTS)
    try:
        expr = parse_expr(text, local_dict=local, global_dict={"Integer": sp.Integer, "Float": sp.Float,
                                                                 "Rational": sp.Rational, "Symbol": sp.Symbol,
                                                                 "Function": sp.Function, "Add": sp.Add,
                                                                 "Mul": sp.Mul, "Pow": sp.Pow},
                          transformations=standard_transformations, evaluate=False)
    except Exception as exc:  # noqa: BLE001 - malformed input
        raise ExactError(f"cannot parse {text[:80]!r}: {exc}") from None
    if not isinstance(expr, sp.Basic):
        raise ExactError("not a mathematical expression")
    _check(expr, 0)
    free = free_names(expr)
    if free - set(names):
        raise ExactError(f"unknown name(s) {sorted(free - set(names))}: not declared and not bound by integral, "
                         "nsum or root")
    return expr


def free_names(e) -> set[str]:
    """Names not bound by integral / nsum / root."""
    if e.is_Symbol:
        return {e.name}
    if isinstance(e, sp.Function) and e.func.__name__ in BINDING:
        var = e.args[1].name
        inner = free_names(e.args[0]) - {var}
        return inner.union(*(free_names(x) for x in e.args[2:]))
    out = set()
    for x in e.args:
        out |= free_names(x)
    return out


def _check(e, depth):
    if depth > MAX_DEPTH:
        raise ExactError("expression nested too deeply")
    # Numbers are kept unevaluated here, but SymPy computes an exact numeric power the moment anything rebuilds it
    # (9**9**9 has 369 million digits): every numeric subtree is bounded as in the referee's own language (units:
    # integer powers up to MAX_EXP, exact values up to MAX_BITS bits).
    if (e.is_Pow or e.is_Add or e.is_Mul) and not e.free_symbols:
        from .units import DimError, _exact
        try:
            _exact(e)
        except DimError as exc:
            raise ExactError(str(exc)) from None
    if isinstance(e, sp.Function) and e.func.__name__ in FUNCTIONS:
        name, n = e.func.__name__, len(e.args)
        want = 1 if name in ONE_ARG else 2 if name in TWO_ARG else BINDING[name]
        if n != want:
            raise ExactError(f"{name}() takes {want} argument(s), got {n}")
        if name in BINDING and not isinstance(e.args[1], sp.Symbol):
            raise ExactError(f"{name}(): the second argument must be the variable it runs over")
    for a in e.args:
        _check(a, depth + 1)


def functions_used(expr: sp.Expr) -> set[str]:
    return {f.func.__name__ for f in expr.atoms(sp.Function) if f.func.__name__ in FUNCTIONS}


def evaluate(expr: sp.Expr, env: dict, digits: int = 30):
    """The value of expr with every free name given in env, at `digits` significant digits."""
    with mp.workdps(digits + GUARD):                     # guard digits: polylog of half-integer order, quadrature
        v = _ev(expr, {k: v if isinstance(v, (mp.mpf, mp.mpc)) else mp.mpf(v) for k, v in env.items()})
        if isinstance(v, mp.mpc):                 # polylog and friends leave a rounding-level imaginary part
            if abs(v.imag) > mp.mpf(10) ** (-digits // 2) * max(1, abs(v.real)):
                raise ExactError(f"the value is complex: {mp.nstr(v, 8)}")
            v = v.real
    with mp.workdps(digits):
        return +v                                        # rounded to the digits asked for


def _nsum(f, lo, hi):
    """An infinite sum, computed by three independent methods of which two must agree, or it is refused.
    Each method can be silently wrong on its own: Richardson-Shanks acceleration was 26% wrong on the BCS
    critical-field sum at y = 1e6, and Euler-Maclaurin 2e-19 wrong on the same sum at y = 1e-8. The methods: Euler-
    Maclaurin, Richardson-Shanks, and the first 2000 terms summed directly with the rest by Euler-Maclaurin."""
    if hi != mp.inf and hi - lo <= 100000:
        return mp.fsum(f(lo + k) for k in range(int(hi - lo) + 1))
    tol = mp.mpf(10) ** (-(mp.mp.dps - 8))
    close = lambda x, y: x is not None and y is not None and \
        abs(x - y) <= tol * max(abs(x), abs(y), mp.mpf(10) ** (-mp.mp.dps))

    def attempt(fn):
        try:
            return fn()
        except Exception:  # noqa: BLE001 - a method that fails is simply not a vote
            return None
    euler = attempt(lambda: mp.nsum(f, [lo, hi], method="e"))
    accel = attempt(lambda: mp.nsum(f, [lo, hi], method="r+s"))
    if close(euler, accel):
        return euler
    head = 2000
    direct = attempt(lambda: mp.fsum(f(lo + k) for k in range(head)) + mp.nsum(f, [lo + head, hi], method="e"))
    for x, y in ((euler, direct), (accel, direct)):     # any two of three independent methods must agree
        if close(x, y):
            return direct
    raise ExactError("an infinite sum does not converge reliably: three methods give "
                     + ", ".join(mp.nstr(v, 12) if v is not None else "no value" for v in (euler, accel, direct)))


def _careful(body, env, v):
    """The integrand at a quadrature node. Nodes crowd towards the ends of the range (to 1e-60 and closer), where an
    integrand like t^5 exp(t)/(exp(t) - 1)^2 cancels catastrophically (exp(t) - 1 rounds to 0): there it is
    evaluated again with enough extra digits for the cancellation to be exact."""
    try:
        return _ev(body, env)
    except ZeroDivisionError:
        extra = int(-mp.log10(abs(v))) + 20 if v not in (0, mp.inf, -mp.inf) and abs(v) < 1 else 60
        with mp.workdps(mp.mp.dps + extra):
            env2 = {k: +x for k, x in env.items()}
            return +_ev(body, env2)


def _ev(e, env):
    if e.is_Symbol:
        if e.name not in env:
            raise ExactError(f"no value for {e.name}")
        return env[e.name]
    if e is sp.oo:
        return mp.inf
    if e is -sp.oo or e == -sp.oo:
        return -mp.inf
    if e is sp.pi:
        return +mp.pi
    if e is sp.E:
        return mp.e
    if e is sp.EulerGamma:
        return +mp.euler
    if e.is_Integer:
        return mp.mpf(int(e))
    if e.is_Rational:
        return mp.mpf(int(e.p)) / int(e.q)
    if e.is_Float:
        return mp.mpf(str(e))
    if e.is_Add:
        return mp.fsum(_ev(a, env) for a in e.args)
    if e.is_Mul:
        out = mp.mpf(1)
        for a in e.args:
            out *= _ev(a, env)
        return out
    if e.is_Pow:
        return mp.power(_ev(e.args[0], env), _ev(e.args[1], env))
    if isinstance(e, sp.Function):
        name, a = e.func.__name__, e.args
        if name in ONE_ARG:
            return ONE_ARG[name](_ev(a[0], env))
        if name in TWO_ARG:
            return TWO_ARG[name](_ev(a[0], env), _ev(a[1], env))
        if name == "integral":
            var = a[1].name
            lo, hi = _ev(a[2], env), _ev(a[3], env)
            return mp.quad(lambda v: _careful(a[0], {**env, var: v}, v), [lo, hi])
        if name == "nsum":
            var = a[1].name
            lo, hi = _ev(a[2], env), _ev(a[3], env)
            return _nsum(lambda v: _ev(a[0], {**env, var: v}), lo, hi)
        if name == "root":
            var = a[1].name
            return mp.findroot(lambda v: _ev(a[0], {**env, var: v}), _ev(a[2], env))
    if e.is_Number:
        return mp.mpf(str(sp.N(e, 40)))
    raise ExactError(f"cannot evaluate {type(e).__name__}: {str(e)[:60]}")
