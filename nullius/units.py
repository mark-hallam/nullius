"""Units, dimensions and safe parsing of candidate expressions.

Candidate laws arrive as text (from Claude or a person). They are tokenised
against a whitelist, parsed *unevaluated*, and checked for size and for numeric
powers that would explode (9**9**9) before SymPy is allowed to evaluate them.
"""
from __future__ import annotations

import re
from fractions import Fraction

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, rationalize, standard_transformations

BASE = ("kg", "m", "s", "A", "K", "mol", "cd")  # SI base units = dimension axes
FUNCS = {"exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos,
         "tan": sp.tan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh}
NUMBERS = {"pi": sp.pi}
ONE = (sp.Integer(0),) * 7
MAX_LEN, MAX_TOKENS, MAX_DEPTH, MAX_EXP, MAX_BITS = 600, 400, 60, 1000, 20000

_TOKEN = re.compile(r"(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_]\w*)"
                    r"|(?P<op>\*\*|[-+*/(),])|(?P<ws>\s+)")
_GLOBALS = {"Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational,
            "Symbol": sp.Symbol, "Function": sp.Function, "Add": sp.Add, "Mul": sp.Mul, "Pow": sp.Pow}
_UNIT_SYMS = {b: sp.Symbol(b, positive=True) for b in BASE}
_TRANSFORMS = standard_transformations + (rationalize,)


class DimError(ValueError):
    """An expression is unreadable, unsafe, ill-formed or not dimensionally consistent."""


def _exact(x) -> Fraction | None:
    """Exact rational value of a numeric subtree, None if irrational (pi, exp(1)...).
    Raises DimError instead of computing astronomically large numbers."""
    if x.is_Rational:
        return Fraction(int(x.p), int(x.q))
    if x.is_Add or x.is_Mul:
        vals = [_exact(a) for a in x.args]
        if any(v is None for v in vals):
            return None
        out = Fraction(0) if x.is_Add else Fraction(1)
        for v in vals:
            out = out + v if x.is_Add else out * v
        return out
    if x.is_Pow:
        b, e = _exact(x.args[0]), _exact(x.args[1])
        if b is None or e is None or e.denominator != 1:
            return None
        if abs(e.numerator) > MAX_EXP:
            raise DimError(f"numeric power {e} is too large")
        if b == 0 and e < 0:
            raise DimError("division by zero")
        if max(abs(b.numerator), b.denominator).bit_length() * abs(e.numerator) > MAX_BITS:
            raise DimError("numeric constant is astronomically large")
        return b ** e.numerator
    return None


def _guard(x, depth=0):
    if depth > MAX_DEPTH:
        raise DimError("expression is nested too deeply")
    if x.is_Pow and not x.args[1].free_symbols:
        v = _exact(x.args[1])
        if v is not None and (abs(v.numerator) > MAX_EXP or v.denominator > MAX_EXP):
            raise DimError(f"exponent {v} is outside the allowed range")
    if not x.free_symbols and (x.is_Add or x.is_Mul or x.is_Pow):
        _exact(x)
    for a in x.args:
        _guard(a, depth + 1)


def parse(text: str, symbols: dict[str, sp.Symbol]) -> sp.Expr:
    """Parse `text` allowing only the given symbols, whitelisted functions and pi."""
    text = str(text).replace("^", "**")
    if not text.strip():
        raise DimError("empty expression")
    if len(text) > MAX_LEN:
        raise DimError(f"expression longer than {MAX_LEN} characters")
    allowed = set(symbols) | set(FUNCS) | set(NUMBERS)
    pos, count = 0, 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise DimError(f"illegal text {text[pos:pos + 12]!r}")
        if m.group("name") and m.group("name") not in allowed:
            raise DimError(f"unknown name {m.group('name')!r}; allowed: {sorted(allowed)}")
        if m.group("num"):
            mant, _, expo = m.group("num").lower().partition("e")
            if len(mant.replace(".", "")) > 40 or (expo and abs(int(expo)) > 400):
                raise DimError(f"numeric literal {m.group('num')[:20]!r} is out of range")
        count += not m.group("ws")
        pos = m.end()
    if count > MAX_TOKENS:
        raise DimError(f"expression has more than {MAX_TOKENS} tokens")
    local = {**symbols, **FUNCS, **NUMBERS}
    try:
        raw = parse_expr(text, local_dict=dict(local), global_dict=dict(_GLOBALS),
                         transformations=_TRANSFORMS, evaluate=False)
    except DimError:
        raise
    except Exception as exc:  # SyntaxError, TypeError from malformed input
        raise DimError(f"cannot parse {text!r}: {exc}") from None
    if not isinstance(raw, sp.Basic):
        raise DimError(f"not a mathematical expression: {text!r}")
    _guard(raw)  # only now is it safe to let SymPy evaluate
    try:
        return parse_expr(text, local_dict=dict(local), global_dict=dict(_GLOBALS), transformations=_TRANSFORMS)
    except Exception as exc:
        raise DimError(f"cannot evaluate {text!r}: {exc}") from None


def parse_unit(text: str) -> tuple:
    """'kg*m**2/s**2' -> exponent vector over (kg, m, s, A, K, mol, cd)."""
    text = str(text).strip()
    if text in ("", "1", "dimensionless"):
        return ONE
    expr = parse(text, _UNIT_SYMS)
    coeff, rest = expr.as_coeff_Mul()
    if coeff != 1:
        raise DimError(f"unit {text!r} contains a numeric factor")
    dims = list(ONE)
    for base, power in sp.powsimp(rest, force=True).as_powers_dict().items():
        if base == 1:
            continue
        if base not in _UNIT_SYMS.values() or not power.is_Rational:
            raise DimError(f"unit {text!r}: {base}**{power} is not an SI base unit power")
        dims[BASE.index(str(base))] += power
    return tuple(dims)


def fmt(d: tuple) -> str:
    parts = [b if p == 1 else f"{b}^{p}" for b, p in zip(BASE, d) if p != 0]
    return " ".join(parts) or "dimensionless"


def _add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def dim_of(expr: sp.Expr, dims: dict) -> tuple:
    """Dimension of a SymPy expression given symbol dimensions (Python-side diagnostics;
    the Lean kernel makes the actual decision)."""
    if expr.is_Symbol:
        return dims[expr]
    if expr.is_Number or expr.is_NumberSymbol:
        return ONE
    if expr.is_Add:
        ds = [dim_of(a, dims) for a in expr.args]
        for term, d in zip(expr.args[1:], ds[1:]):
            if d != ds[0]:
                raise DimError(f"adds [{fmt(ds[0])}] to [{fmt(d)}] (term {term})")
        return ds[0]
    if expr.is_Mul:
        out = ONE
        for a in expr.args:
            out = _add(out, dim_of(a, dims))
        return out
    if expr.is_Pow:
        base, ex = expr.args
        db = dim_of(base, dims)
        if ex.is_Rational:
            return tuple(p * ex for p in db)
        de = dim_of(ex, dims)
        if db != ONE or de != ONE:
            raise DimError(f"({base})**({ex}): a non-numeric power needs a dimensionless base "
                           f"and exponent, got [{fmt(db)}]**[{fmt(de)}]")
        return ONE
    if isinstance(expr, sp.Function) and expr.func.__name__ in FUNCS:
        for a in expr.args:
            d = dim_of(a, dims)
            if d != ONE:
                raise DimError(f"{expr.func.__name__}() of a dimensional quantity [{fmt(d)}]")
        return ONE
    raise DimError(f"unsupported construct: {expr}")
