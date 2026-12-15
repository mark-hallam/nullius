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
Mathematics and statistics (whole numbers and fractions are computed exactly, as fractions, wherever every input is
one; nsum and nprod with whole-number bounds are then exact finite sums and products):
  factorial(n)  binomial(n, k)  floor(x)  ceil(x)  gcd(a, b)  lcm(a, b)  mod(a, b)   (gcd, lcm: whole numbers only)
  bernoulli(n)  the Bernoulli number B_n with B_1 = -1/2      harmonic(n)  H_n = 1 + 1/2 + ... + 1/n
  digamma(x)    beta(a, b) = gamma(a)*gamma(b)/gamma(a + b)
  lowergamma(a, x)  uppergamma(a, x)    the incomplete gamma functions: integral of t^(a-1)*exp(-t) over [0, x], [x, oo)
  gammap(a, x)  gammaq(a, x)            the same divided by gamma(a) (regularised: gammap + gammaq = 1)
  betainc(a, b, x)                      the incomplete beta function: integral of t^(a-1)*(1-t)^(b-1) over [0, x]
  betareg(a, b, x)                      the same divided by beta(a, b) (regularised)
  nprod(f, n, a, b)                     product of f over the integer n from a to b (finite; empty product = 1)
Constants: pi, E (Euler's number), oo, euler_gamma, and the named physical constants a spec declares.
"""
from __future__ import annotations

import builtins
import contextlib
import keyword
import math
import re
import threading
import time
from fractions import Fraction

import mpmath as mp
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations



class ExactError(ValueError):
    """An exact definition is unreadable, unsafe or cannot be evaluated."""


MAX_LEN, MAX_TOKENS, MAX_DEPTH = 2000, 800, 60
GUARD = 20     # extra working digits: some methods (polylog of half-integer order, sums, quadrature) lose digits

ONE_ARG = {"exp": mp.exp, "log": mp.log, "sqrt": mp.sqrt, "sin": mp.sin, "cos": mp.cos, "tan": mp.tan,
           "asin": mp.asin, "acos": mp.acos, "atan": mp.atan, "sinh": mp.sinh, "cosh": mp.cosh, "tanh": mp.tanh,
           "asinh": mp.asinh, "acosh": mp.acosh, "atanh": mp.atanh, "abs": mp.fabs, "erf": mp.erf,
           "erfc": mp.erfc, "gamma": mp.gamma, "loggamma": mp.loggamma, "zeta": mp.zeta, "lambertw": mp.lambertw}
TWO_ARG = {"polylog": mp.polylog, "besselk": mp.besselk, "besseli": mp.besseli, "besselj": mp.besselj,
           "bessely": mp.bessely, "fermi": lambda j, eta: -mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(eta))}
BINDING = {"integral": 4, "nsum": 4, "root": 3, "nprod": 4}   # functions that bind a variable (their second argument)

# ---------------------------------------------------------------------------- mathematics and statistics (0.18)
MAX_POWER_MAG = 20_000      # no exponent above 2^MAX_POWER_MAG, ever: a whole-number power is computed by squaring,
#                             once for every bit of the exponent, and 9^(9^(9^9)) has more digits than there are atoms
MAX_MAG = 1_000_000         # inside `limits` (the mathematics kinds): no argument above 2^MAX_MAG to a function whose
#                             cost or value grows with it (exp, gamma, sin ...). A formula's own checks, outside
#                             `limits`, compute as they always did: lambertw(exp(400000)) is a number of 560000 bits
#                             and a perfectly good argument.
HARMLESS = {"log", "lambertw", "sqrt", "abs", "asinh", "acosh", "atan", "erf", "tanh"}   # cheap however large x is
MAX_EXACT_BITS = 200_000    # an exact fraction larger than this is computed with digits instead
MAX_INDEX = 20_000          # largest n of an exact factorial, harmonic or Bernoulli number, k of an exact binomial
MAX_DIRECT = 100_000        # most terms of a finite sum or product


def _whole(x, what: str) -> int:
    """x as a Python integer, or an ExactError: gcd, lcm and the index of a Bernoulli number mean nothing else."""
    if not (isinstance(x, mp.mpf) and mp.isfinite(x) and mp.isint(x)) or mp.mag(x) > 4096:
        raise ExactError(f"{what} needs whole numbers (of at most 4096 bits), got {mp.nstr(x, 12)}")
    return int(x)


def _step(x, up: bool):
    """floor (or ceil) of a computed number. A number that cannot be told from a whole number at the working
    precision has no sound floor: 2.9999...9 and 3.0000...1 differ only in digits that are rounding, and their floors
    differ by one. Such a point is refused instead of guessed, even if rounding made it land on the whole number
    (whole numbers and fractions never come here: they are computed exactly)."""
    if not (isinstance(x, mp.mpf) and mp.isfinite(x)):
        raise ExactError(f"floor or ceil of {mp.nstr(x, 12)}")
    near = mp.nint(x)
    if abs(x - near) <= mp.mpf(10) ** (-(mp.mp.dps - GUARD) // 2) * max(1, abs(x)):
        raise ExactError(f"floor or ceil of {mp.nstr(x, 20)}: too close to a whole number to tell at this precision")
    return mp.ceil(x) if up else mp.floor(x)


def _mod(a, b):
    if b == 0:
        raise ExactError("mod by zero")
    return a - b * _step(a / b, False)


def _bernoulli(n):
    n = _whole(n, "bernoulli()")
    if not 0 <= n <= 1_000_000:
        raise ExactError("bernoulli(n) needs 0 <= n <= 1000000")
    return mp.bernoulli(n)


MATH_ONE = {"factorial": mp.factorial, "floor": lambda x: _step(x, False), "ceil": lambda x: _step(x, True),
            "bernoulli": _bernoulli, "harmonic": mp.harmonic, "digamma": mp.digamma}
MATH_TWO = {"binomial": mp.binomial, "beta": mp.beta, "mod": _mod,
            "gcd": lambda a, b: mp.mpf(math.gcd(_whole(a, "gcd()"), _whole(b, "gcd()"))),
            "lcm": lambda a, b: mp.mpf(math.lcm(_whole(a, "lcm()"), _whole(b, "lcm()"))),
            "lowergamma": lambda a, x: mp.gammainc(a, 0, x), "uppergamma": lambda a, x: mp.gammainc(a, x, mp.inf),
            "gammap": lambda a, x: mp.gammainc(a, 0, x, regularized=True),
            "gammaq": lambda a, x: mp.gammainc(a, x, mp.inf, regularized=True)}
THREE_ARG = {"betainc": lambda a, b, x: mp.betainc(a, b, 0, x),
             "betareg": lambda a, b, x: mp.betainc(a, b, 0, x, regularized=True)}
# Functions added in 0.18. A quantity a spec declares under one of these names (33 library specs have an input called
# beta) is that quantity, as it always was: there the function of the same name cannot be used.
NEW_FUNCTIONS = set(MATH_ONE) | set(MATH_TWO) | set(THREE_ARG) | {"nprod"}
ONE_ARG.update(MATH_ONE)
TWO_ARG.update(MATH_TWO)
FUNCTIONS = set(ONE_ARG) | set(TWO_ARG) | set(THREE_ARG) | set(BINDING)

# A limit on the work of one evaluation, for checks that evaluate at many points (the mathematics kinds): terms of
# sums and products and values of integrands are counted, and the clock is read at each. Outside `limits` nothing
# is counted, as before 0.18.
_WORK = threading.local()
# The clock of `limits` is the processor time this process has used, not the time on the wall: a check then does the
# same work, and gives the same result, on a machine that is busy with other things.
clock = time.process_time


@contextlib.contextmanager
def limits(terms: int | None = None, seconds: float | None = None):
    """Inside: an evaluation that needs more than `terms` terms, or runs past `seconds`, raises ExactError."""
    old = getattr(_WORK, "state", None)
    _WORK.state = [terms, clock() + seconds if seconds is not None else None]
    if old is not None:                                  # nested: never looser than the outer limit
        if old[0] is not None:
            _WORK.state[0] = old[0] if terms is None else min(terms, old[0])
        if old[1] is not None:
            _WORK.state[1] = old[1] if _WORK.state[1] is None else min(_WORK.state[1], old[1])
    given = _WORK.state[0]
    try:
        yield
    finally:
        if old is not None and old[0] is not None and given is not None:
            old[0] -= given - _WORK.state[0]             # work done inside counts against the outer limit too
        _WORK.state = old


@contextlib.contextmanager
def method(quad=None, total=None, root=None):
    """Inside: integrals, sums and root searches are computed by the functions given, so that a value can be computed
    a second time another way (nullius.testvalues). quad(f, lo, hi), total(f, lo, hi), root(f, start)."""
    old = getattr(_WORK, "method", None)
    _WORK.method = (quad, total, root)
    try:
        yield
    finally:
        _WORK.method = old


def _method(k: int, usual):
    m = getattr(_WORK, "method", None)
    return (m[k] if m is not None else None) or usual


class TooMuchWork(ExactError):
    """An evaluation stopped by `limits`: not a wrong value, a value not computed. out_of_time: stopped by the clock
    (which depends on the machine) and not by the count of terms (which does not)."""
    out_of_time = False


def _tick(n: int = 1):
    st = getattr(_WORK, "state", None)
    if st is None:
        return
    if st[0] is not None:
        st[0] -= n
        if st[0] < 0:
            raise TooMuchWork("the evaluation needs more terms than a check may spend on one point")
    if st[1] is not None and clock() > st[1]:
        exc = TooMuchWork("the evaluation ran out of time")
        exc.out_of_time = True
        raise exc
CONSTANTS = {"pi": sp.pi, "E": sp.E, "oo": sp.oo, "inf": sp.oo, "euler_gamma": sp.EulerGamma}

_BOUND = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]{0,11}|_b\d{1,3})$")   # _b1, _b2 ...: the pure form's bound variables
_TOKEN = re.compile(r"(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_]\w*)"
                    r"|(?P<op>\*\*|[-+*/(),^])|(?P<ws>\s+)")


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
    local.update({f: sp.Function(f) for f in FUNCTIONS if not (f in NEW_FUNCTIONS and f in names)})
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
                         "nsum, nprod or root")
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
        want = 1 if name in ONE_ARG else 2 if name in TWO_ARG else 3 if name in THREE_ARG else BINDING[name]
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
        full = {k: v if isinstance(v, (mp.mpf, mp.mpc)) else mp.mpf(v.numerator) / v.denominator
                if isinstance(v, Fraction) else mp.mpf(v) for k, v in env.items()}
        if functions_used(expr) & STEPPED:
            # floor, ceil and mod jump at whole numbers: their arguments are computed exactly wherever the inputs
            # are exact (whole numbers, fractions, and a float as the binary fraction it is)
            full[_EXACT] = {k: Fraction(v) for k, v in env.items()
                            if isinstance(v, (int, Fraction, float)) and not isinstance(v, bool)
                            and (not isinstance(v, float) or math.isfinite(v))}
            full[_EXACT].update({k: int(v) for k, v in env.items()
                                 if isinstance(v, mp.mpf) and mp.isint(v) and mp.mag(v) < 4096})
        v = _ev(expr, full)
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
        except TooMuchWork:                              # stopped by a limit: not a vote against, not a value
            raise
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


_EXACT = "\x00exact"                  # in an evaluation's env: the names whose values are exact fractions
STEPPED = {"floor", "ceil", "mod"}


def _bind(env, var, v):
    """env with the bound variable set to v (and, where exact values are tracked, to its exact value or to none)."""
    out = {**env, var: v}
    known = env.get(_EXACT)
    if known is not None:
        known = dict(known)
        if isinstance(v, mp.mpf) and mp.isint(v) and mp.mag(v) < 4096:
            known[var] = int(v)
        else:
            known.pop(var, None)
        out[_EXACT] = known
    return out


def _careful(body, env, v):
    """The integrand at a quadrature node. Nodes crowd towards the ends of the range (to 1e-60 and closer), where an
    integrand like t^5 exp(t)/(exp(t) - 1)^2 cancels catastrophically (exp(t) - 1 rounds to 0): there it is
    evaluated again with enough extra digits for the cancellation to be exact."""
    try:
        return _ev(body, env)
    except ZeroDivisionError:
        extra = int(-mp.log10(abs(v))) + 20 if v not in (0, mp.inf, -mp.inf) and abs(v) < 1 else 60
        with mp.workdps(mp.mp.dps + extra):
            env2 = {k: x if k == _EXACT else +x for k, x in env.items()}
            return +_ev(body, env2)


def _sized(v, cap: int = MAX_MAG):
    """An exponent, or a function's argument, refused if it is beyond 2^cap: computing with it would never end."""
    if isinstance(v, mp.mpf) and v and mp.isfinite(v) and mp.mag(v) > cap:
        raise ExactError("a value is astronomically large")
    return v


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
        return mp.power(_ev(e.args[0], env), _sized(_ev(e.args[1], env), MAX_POWER_MAG))
    if isinstance(e, sp.Function):
        name, a = e.func.__name__, e.args
        if name in STEPPED and env.get(_EXACT) is not None:
            try:
                q = _ex(e, env[_EXACT])                  # exact inputs: the exact floor, no rounding to doubt
                return mp.mpf(q.numerator) / q.denominator
            except NotExact:
                pass
        if name in ONE_ARG or name in TWO_ARG or name in THREE_ARG:
            v = [_ev(x, env) for x in a]
            if getattr(_WORK, "state", None) is not None and name not in HARMLESS:
                for x in v:
                    _sized(x)
            return (ONE_ARG.get(name) or TWO_ARG.get(name) or THREE_ARG[name])(*v)
        if name == "integral":
            var = a[1].name
            lo, hi = _ev(a[2], env), _ev(a[3], env)

            def integrand(v):
                _tick()
                return _careful(a[0], _bind(env, var, v), v)
            return _method(0, lambda f, a_, b_: mp.quad(f, [a_, b_]))(integrand, lo, hi)
        if name == "nsum":
            var = a[1].name
            lo, hi = _ev(a[2], env), _ev(a[3], env)

            def term(v):
                _tick()
                return _ev(a[0], _bind(env, var, v))
            return _method(1, _nsum)(term, lo, hi)
        if name == "nprod":
            var = a[1].name
            lo, hi = _ev(a[2], env), _ev(a[3], env)
            if not (mp.isfinite(lo) and mp.isfinite(hi)) or hi - lo > MAX_DIRECT:
                raise ExactError(f"nprod(): a product has finite bounds and at most {MAX_DIRECT} factors")
            out = mp.mpf(1)
            for k in range(int(hi - lo) + 1 if hi >= lo else 0):
                _tick()
                out *= _ev(a[0], _bind(env, var, lo + k))
            return out
        if name == "root":
            var = a[1].name
            return _method(2, mp.findroot)(lambda v: _ev(a[0], _bind(env, var, v)), _ev(a[2], env))
    if e.is_Number:
        return mp.mpf(str(sp.N(e, 40)))
    raise ExactError(f"cannot evaluate {type(e).__name__}: {str(e)[:60]}")


# ------------------------------------------------------------------------------------------ exact arithmetic
# Whole numbers and fractions are computed exactly, as fractions, wherever the expression allows: + - * /, whole-
# number powers, roots of perfect powers, factorial, binomial, floor, ceil, gcd, lcm, mod, abs, Bernoulli and
# harmonic numbers, gamma and beta at whole numbers, and finite sums and products over a whole-number index. A
# decimal written in an expression is the exact fraction of its digits (0.1 is 1/10). Anything else (pi, exp, an
# integral) is NotExact, and the caller computes with digits instead.

class NotExact(Exception):
    """The expression is not a fraction computable in exact arithmetic at this point."""


def as_fraction(v) -> Fraction | None:
    """A point's coordinate as an exact fraction: an int, a Fraction, a string "3/10" or "0.3", or a float (the
    exact fraction of its shortest decimal, so 0.1 is 1/10). None for anything else (an mpf already rounded)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, Fraction)):
        return Fraction(v)
    if isinstance(v, float):
        return Fraction(repr(v)) if math.isfinite(v) else None
    if isinstance(v, str):
        try:
            return Fraction(v.strip())
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _bits(q: Fraction) -> int:
    return max(abs(q.numerator), q.denominator).bit_length()


def _small(q: Fraction) -> Fraction:
    if _bits(q) > MAX_EXACT_BITS:
        raise NotExact("the exact value is too long")
    return q


def _int_arg(q: Fraction, what: str) -> int:
    if q.denominator != 1:
        raise NotExact(f"{what} of a fraction")
    return q.numerator


def _nth_root(q: Fraction, n: int) -> Fraction:
    """The exact n-th root of a fraction that is a perfect n-th power, else NotExact."""
    if q < 0:
        raise NotExact("a root of a negative number")
    parts = []
    for x in (q.numerator, q.denominator):
        r, exact_root = sp.integer_nthroot(x, n)
        if not exact_root:
            raise NotExact("not a perfect power")
        parts.append(int(r))
    return Fraction(parts[0], parts[1])


_HARMONIC = [Fraction(0)]


def _harmonic_exact(n: int) -> Fraction:
    while len(_HARMONIC) <= n:
        _HARMONIC.append(_HARMONIC[-1] + Fraction(1, len(_HARMONIC)))
    return _HARMONIC[n]


def exact(expr: sp.Expr, env: dict) -> Fraction:
    """The value of expr as an exact fraction. env: every free name as an int or Fraction. Raises NotExact where the
    value is not a fraction this arithmetic reaches, ExactError where the expression has no value (0/0, a pole)."""
    return _ex(expr, env)


def exact_or_none(expr: sp.Expr, env: dict) -> Fraction | None:
    try:
        return _ex(expr, env)
    except NotExact:
        return None


def _ex(e, env) -> Fraction:
    if e.is_Symbol:
        v = env.get(e.name)
        if not isinstance(v, (int, Fraction)) or isinstance(v, bool):
            raise NotExact(e.name)
        return Fraction(v)
    if e.is_Integer:
        return Fraction(int(e))
    if e.is_Rational:
        return Fraction(int(e.p), int(e.q))
    if e.is_Float:
        return Fraction(str(e))
    if e.is_Add:
        out = Fraction(0)
        for a in e.args:
            out += _ex(a, env)
        return _small(out)
    if e.is_Mul:
        out, later = Fraction(1), None
        for a in e.args:
            try:
                out *= _ex(a, env)
            except NotExact as exc:                      # 0 * pi is still not computed here: the factor may have no
                later = exc                              # value at all (0 * log(0))
        if later:
            raise later
        return _small(out)
    if e.is_Pow:
        b, x = _ex(e.args[0], env), _ex(e.args[1], env)
        if x.denominator != 1:
            if x.denominator > 64:
                raise NotExact("a high root")
            b, x = _nth_root(b, x.denominator), Fraction(x.numerator)
        n = x.numerator
        if b == 0 and n < 0:
            raise ExactError("division by zero")
        if b == 0 and n == 0:
            return Fraction(1)                           # the empty product, as in a polynomial's x^0
        if _bits(b) * abs(n) > MAX_EXACT_BITS:
            raise NotExact("the exact power is too long")
        return b ** n
    if isinstance(e, sp.Function):
        name, a = e.func.__name__, e.args
        if name in ("nsum", "nprod"):
            var = a[1].name
            lo, hi = _ex(a[2], env), _ex(a[3], env)      # oo is NotExact: an infinite sum is computed with digits
            if lo.denominator != 1 or hi.denominator != 1:
                raise NotExact("bounds that are not whole numbers")
            lo, hi = lo.numerator, hi.numerator
            if hi - lo >= MAX_DIRECT:
                raise NotExact("too many terms")
            out = Fraction(0) if name == "nsum" else Fraction(1)
            inner = dict(env)
            for k in range(lo, hi + 1):
                _tick()
                inner[var] = k
                t = _ex(a[0], inner)
                out = out + t if name == "nsum" else out * t
                if _bits(out) > MAX_EXACT_BITS:
                    raise NotExact("the exact value is too long")
            return out
        if name in BINDING:
            raise NotExact(name)
        v = [_ex(x, env) for x in a]
        if name == "abs":
            return abs(v[0])
        if name == "sqrt":
            return _nth_root(v[0], 2)
        if name == "floor":
            return Fraction(math.floor(v[0]))
        if name == "ceil":
            return Fraction(math.ceil(v[0]))
        if name == "factorial" or name == "gamma":
            n = _int_arg(v[0], name) - (name == "gamma")
            if n < 0:
                raise ExactError(f"{name}() at a pole")
            if n > MAX_INDEX:
                raise NotExact("too long")
            return Fraction(math.factorial(n))
        if name == "binomial":
            n, k = v
            if k.denominator != 1:
                raise NotExact("binomial with a fractional lower index")
            k = k.numerator
            if n.denominator == 1 and n >= 0:
                if not 0 <= k <= n:
                    return Fraction(0)
                small = min(k, n.numerator - k)
                if small > MAX_INDEX or small * n.numerator.bit_length() > MAX_EXACT_BITS:
                    raise NotExact("too long")
                return Fraction(math.comb(n.numerator, k))
            if k < 0:
                raise NotExact("binomial with a negative lower index")
            if k > MAX_INDEX:
                raise NotExact("too long")
            out = Fraction(1)
            for i in range(k):                           # n (n-1) ... (n-k+1) / k!, for any fraction n
                out = out * (n - i) / (i + 1)
            return _small(out)
        if name == "beta":
            p, q = _int_arg(v[0], name), _int_arg(v[1], name)
            if p <= 0 or q <= 0:
                raise NotExact("beta outside the positive whole numbers")
            if p + q > MAX_INDEX:
                raise NotExact("too long")
            return Fraction(math.factorial(p - 1) * math.factorial(q - 1), math.factorial(p + q - 1))
        if name in ("gcd", "lcm"):
            if v[0].denominator != 1 or v[1].denominator != 1:
                raise ExactError(f"{name}() needs whole numbers")
            return Fraction((math.gcd if name == "gcd" else math.lcm)(v[0].numerator, v[1].numerator))
        if name == "mod":
            if v[1] == 0:
                raise ExactError("mod by zero")
            return v[0] - v[1] * math.floor(v[0] / v[1])
        if name == "bernoulli":
            n = _int_arg(v[0], name)
            if n < 0:
                raise ExactError("bernoulli(n) needs n >= 0")
            if n > 2000:
                raise NotExact("too long")
            p, q = mp.bernfrac(n)                        # B_1 = -1/2
            return Fraction(int(p), int(q))
        if name == "harmonic":
            n = _int_arg(v[0], name)
            if n < 0:
                raise ExactError("harmonic(n) at a pole")
            if n > MAX_INDEX:
                raise NotExact("too long")
            return _harmonic_exact(n)
        if name == "exp" and v[0] == 0:
            return Fraction(1)
        if name == "log" and v[0] == 1:
            return Fraction(0)
    raise NotExact(type(e).__name__)
