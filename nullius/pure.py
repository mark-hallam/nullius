"""The pure form of a formula: one exact master, every other form generated from it and checked against it.

The master is an expression tree in JSON (format "nullius-formula/1"):

  {"num": "3/5", "written": "0.6"}      an exact rational; "written" keeps the digits of a decimal as written (a
                                         decimal in a formula is a tuned number unless shown to be theory)
  {"const": "pi" | "E" | "euler_gamma" | "oo"}
  {"sym": "T"}                           a quantity, described in the top-level "symbols" (unit, meaning, range)
  {"op": "+" | "*" | "^", "args": [...]}
  {"fn": "besselk", "args": [...]}       a function of the language (definitions in "functions")
  {"fn": "integral" | "nsum" | "root", "var": "_b1", "args": [...]}   a bound variable, renamed _b1, _b2 ... in order,
                                         so the same integral written with t or with u is the same tree

The tree is canonical: two writings of the same expression that SymPy puts in the same normal order (a*b and b*a)
give the same tree, and so the same fingerprint (sha256 of the tree, the symbols' units and the constants). The
canonical tree is accepted only if it agrees with the formula as written at every test point to 1e-40.

Generated from the master, never copied by hand: the text form (Nullius's exact language, which parses back to the
same tree), LaTeX and presentation MathML for people, and Python code with mpmath that computes the formula to any
precision. check() proves the round trip (text -> tree -> the same fingerprint) and that the Python code and the
tree give the same value at every test point; LaTeX and MathML are display forms, printed from the same tree.

Test values: inputs and the exact value to 30 digits at 20 points, so any copy of the formula, in any program, can be
checked against the original.
"""
from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction

import mpmath as mp
import sympy as sp

from . import exactlang as X

FORMAT = "nullius-formula/1"
FUNCTION_DEFINITIONS = {
    "fermi": "fermi(j, eta) = integral from 0 to oo of x^j / (1 + exp(x - eta)) dx (the complete Fermi-Dirac "
             "integral, without the 1/Gamma(j+1) normalisation)",
    "integral": "integral(f, t, a, b): the integral of f over t from a to b",
    "nsum": "nsum(f, n, a, b): the sum of f over the integers n from a to b",
    "root": "root(f, x, x0): the root x of f = 0 nearest x0, found by Newton's method from x0",
    "zeta": "zeta(s): the Riemann zeta function", "gamma": "gamma(x): the Euler gamma function",
    "loggamma": "loggamma(x): log of the gamma function", "polylog": "polylog(s, x): the polylogarithm Li_s(x)",
    "besselk": "besselk(n, x): the modified Bessel function of the second kind K_n(x)",
    "besseli": "besseli(n, x): the modified Bessel function of the first kind I_n(x)",
    "besselj": "besselj(n, x): the Bessel function of the first kind J_n(x)",
    "bessely": "bessely(n, x): the Bessel function of the second kind Y_n(x)",
    "lambertw": "lambertw(x): the principal branch W_0 of the Lambert W function",
    "log": "log(x): the natural logarithm", "erf": "erf(x): the error function", "erfc": "erfc(x) = 1 - erf(x)",
    "abs": "abs(x): the absolute value",
}
_DECIMAL = re.compile(r"(?<![A-Za-z_\d.])(\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?")


class PureError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- tree <-> SymPy
def _written_decimals(text: str) -> dict:
    """Exact value -> the decimal as written, for every decimal literal in the text."""
    out = {}
    for m in re.finditer(r"(?<![A-Za-z_\d.])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?)", text):
        out[Fraction(m.group(1))] = m.group(1)
    return out


def canonical(text: str, names: set[str]) -> sp.Expr:
    """The expression as SymPy's normal form, with every decimal as the exact rational of its written digits."""
    expr = X.parse(text, names)                          # the whitelist and the binding rules
    # A written decimal (a tuned number unless shown to be theory) is held apart while the expression is
    # normalised, so that it never merges with exact numbers: (2*sinh(s/2)/0.7)^(29/5) must not become
    # 6400000/117649*sinh(s/2)^(29/5), where the tuned 0.7 can no longer be seen.
    exact = expr.xreplace({f: decimal_symbol(f) for f in expr.atoms(sp.Float)})

    def rebuild(e):                                      # bottom up, with SymPy's evaluation: its normal form
        if not e.args:
            return e
        args = [rebuild(a) for a in e.args]
        if isinstance(e, sp.Function) and e.func.__name__ in SYMPY_FUNCTIONS:
            return SYMPY_FUNCTIONS[e.func.__name__](*args)   # sqrt(x) is x^(1/2), always, as SymPy writes it
        return e.func(*args)
    return rebuild(exact)


# The standard functions in SymPy's own form, so that each has one way of being written (SymPy itself turns
# x^(1/2) into sqrt and 1/exp(x) into exp(-x)); the special functions of the language stay as named.
SYMPY_FUNCTIONS = {"sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
                   "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh,
                   "tanh": sp.tanh, "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh, "abs": sp.Abs}


def decimal_symbol(f) -> sp.Symbol:
    """The placeholder for a decimal: its exact value, named so it sorts and prints as itself."""
    q = Fraction(str(f))
    return sp.Symbol(f"_dec_{q.numerator}_{q.denominator}")


def _is_decimal(name: str):
    if name.startswith("_dec_"):
        p, q = name[5:].split("_")
        return Fraction(int(p), int(q))
    return None


def _rename(expr: sp.Expr) -> sp.Expr:
    """Bound variables renamed _b1, _b2 ... in order of appearance, outermost first."""
    count = [0]

    def walk(e):
        if isinstance(e, sp.Function) and e.func.__name__ in X.BINDING:
            count[0] += 1
            new = sp.Symbol(f"_b{count[0]}")
            old = e.args[1]
            body = walk(e.args[0].xreplace({old: new}))
            return e.func(body, new, *[walk(a) for a in e.args[2:]], evaluate=False)
        if e.args:
            return e.func(*[walk(a) for a in e.args], evaluate=False)
        return e
    return walk(expr)


_RANK = {"num": 0, "const": 1, "sym": 2, "op": 3, "fn": 4}


def _ordered(args) -> list:
    """The fixed order of the terms of a sum or the factors of a product: numbers, constants, symbols, powers and
    products, functions; ties broken by the subtree itself. SymPy's own order depends on how an expression was
    built, so it is not used."""
    return sorted(args, key=lambda t: (_RANK[next(k for k in _RANK if k in t)], json.dumps(t, sort_keys=True)))


def to_tree(e, written: dict) -> dict:
    if e.is_Symbol:
        q = _is_decimal(e.name)
        if q is not None:                              # a written decimal, kept apart: a number, flagged
            node = {"num": f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)}
            node["written"] = written.get(q, str(float(q)))
            node["tuned"] = True
            return node
        return {"sym": e.name}
    if e is sp.pi:
        return {"const": "pi"}
    if e is sp.E:
        return {"const": "E"}
    if e is sp.EulerGamma:
        return {"const": "euler_gamma"}
    if e is sp.oo:
        return {"const": "oo"}
    if e is sp.zoo or e is sp.nan:
        raise PureError("the expression has no finite value")
    if e.is_Rational:
        q = Fraction(int(e.p), int(e.q))
        node = {"num": f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)}
        if q in written:
            node["written"] = written[q]
        elif -q in written:
            node["written"] = "-" + written[-q]
        return node
    if e.is_Add:
        return {"op": "+", "args": _ordered(to_tree(a, written) for a in e.args)}
    if e.is_Mul:
        return {"op": "*", "args": _ordered(to_tree(a, written) for a in e.args)}
    if e.is_Pow and e.args[0] is sp.E:                 # SymPy may write exp(x) as E^x
        return {"fn": "exp", "args": [to_tree(e.args[1], written)]}
    if e.is_Pow:
        return {"op": "^", "args": [to_tree(e.args[0], written), to_tree(e.args[1], written)]}
    if isinstance(e, sp.Function) and e.func.__name__ in X.FUNCTIONS:
        name = e.func.__name__
        if name in X.BINDING:
            return {"fn": name, "var": e.args[1].name,
                    "args": [to_tree(e.args[0], written)] + [to_tree(a, written) for a in e.args[2:]]}
        return {"fn": name, "args": [to_tree(a, written) for a in e.args]}
    if isinstance(e, sp.Function):                     # SymPy's own exp, log, sqrt ... after evaluation
        name = {"Abs": "abs"}.get(type(e).__name__, type(e).__name__)
        if name in X.FUNCTIONS:
            return {"fn": name, "args": [to_tree(a, written) for a in e.args]}
    raise PureError(f"cannot represent {type(e).__name__}: {str(e)[:60]}")


# ---------------------------------------------------------------------------------------------- printers
_PREC = {"+": 1, "*": 2, "^": 3}


def _neg_power(x: dict) -> bool:
    """A power to move under a fraction bar. A power of a plain number (3^(-1/2)) stays as written: SymPy rewrites
    1/sqrt(3) as sqrt(3)/3, so it would not read back as the same tree."""
    base = x.get("args", [{}])[0] if x.get("op") == "^" else {}
    return x.get("op") == "^" and x["args"][1].get("num", "").startswith("-") and ("num" not in base or "written" in base)


def _inverse(x: dict) -> dict:
    """x^(-n) -> x^n (x^(-1) -> x)."""
    n = x["args"][1]["num"][1:]
    return x["args"][0] if n == "1" else {"op": "^", "args": [x["args"][0], {"num": n}]}


def _negative(x: dict) -> bool:
    if x.get("num", "").startswith("-"):
        return True
    return x.get("op") == "*" and x["args"][0].get("num", "").startswith("-")


def _negate(x: dict) -> dict:
    if "num" in x:
        out = {"num": x["num"][1:]}
        if x.get("written", "").startswith("-"):
            out["written"] = x["written"][1:]
        return out
    first = _negate(x["args"][0])
    rest = x["args"][1:]
    if first.get("num") == "1" and rest:
        return rest[0] if len(rest) == 1 else {"op": "*", "args": rest}
    return {"op": "*", "args": [first] + rest}


def text(t: dict, parent: int = 0) -> str:
    """Nullius's exact language, written the way people write it (a/b, a - b); parses back to the same tree."""
    if "sym" in t:
        return t["sym"]
    if "const" in t:
        return t["const"]
    if "num" in t:
        s = t.get("written") or t["num"]                 # a decimal is printed as it was written
        return f"({s})" if (("/" in s and parent >= 2) or (s.startswith("-") and parent >= 1)) else s
    if "op" in t:
        op, a = t["op"], t["args"]
        if op == "+":
            a = sorted(a, key=_negative)                 # a positive term first: exp(x) - 1, not (-1) + exp(x)
            s = text(a[0], 1) if not _negative(a[0]) else f"-{text(_negate(a[0]), 2)}"
            for x in a[1:]:
                s += f" - {text(_negate(x), 2)}" if _negative(x) else f" + {text(x, 1)}"
            return f"({s})" if parent >= 1 else s
        if op == "*":
            if _negative(t) and parent >= 1:
                return f"(-{text(_negate(t), 2)})" if _negate(t) != t else text(t)
            num = [x for x in a if not _neg_power(x)]
            den = [_inverse(x) for x in a if _neg_power(x)]
            sign = ""
            if num and num[0].get("num") == "-1":
                sign, num = "-", num[1:]
            top = "*".join(text(x, 2) for x in num) or "1"
            if den:
                bottom = "*".join(text(x, 2) for x in den)
                s = f"{sign}{top}/{bottom if len(den) == 1 and 'op' not in den[0] or len(den) == 1 and den[0].get('op') == '^' or len(den) == 1 and 'fn' in den[0] else '(' + bottom + ')'}"
            else:
                s = sign + top
            return f"({s})" if parent >= 3 or (sign and parent >= 1) else s
        b, ex = a
        if ex.get("num") == "1/2":
            return f"sqrt({text(b)})"
        if _neg_power(t):
            out = f"1/{text(_inverse(t), 3)}"
            return f"({out})" if parent >= 2 else out
        out = f"{text(b, 4)}^{text(ex, 4)}"
        return f"({out})" if parent >= 4 else out
    if t["fn"] in X.BINDING:
        body, *rest = t["args"]
        return f"{t['fn']}({text(body)}, {t['var']}, {', '.join(text(x) for x in rest)})"
    return f"{t['fn']}({', '.join(text(x) for x in t['args'])})"


GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "kappa", "lambda", "mu", "nu", "xi",
         "rho", "sigma", "tau", "phi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda", "Sigma", "Phi",
         "Psi", "Omega"}


def _latex_sym(name: str) -> str:
    base, _, sub = name.partition("_")
    b = f"\\{base}" if base in GREEK else (base if len(base) == 1 else f"\\mathrm{{{base}}}")
    return f"{b}_{{{sub}}}" if sub else b


def _split(a: list) -> tuple[str, list, list]:
    """A product as (sign, numerator factors, denominator factors), the way people write it."""
    num = [x for x in a if not _neg_power(x)]
    den = [_inverse(x) for x in a if _neg_power(x)]
    sign = ""
    if num and num[0].get("num", "").startswith("-"):
        sign = "-"
        first = _negate(num[0])
        num = ([first] if first.get("num") != "1" else []) + num[1:]
    if num and "/" in num[0].get("num", "") and "written" not in num[0]:      # 3/32 * x  ->  3x / 32
        p, q = num[0]["num"].split("/")
        num = ([{"num": p}] if p != "1" else []) + num[1:]
        den = [{"num": q}] + den
    return sign, num, den


def latex(t: dict, parent: int = 0) -> str:
    """LaTeX, for people: fractions, minus signs, roots and function names as printed in a paper."""
    if "sym" in t:
        return _latex_sym(t["sym"]) if not t["sym"].startswith("_b") else f"u_{{{t['sym'][2:]}}}"
    if "const" in t:
        return {"pi": "\\pi", "E": "e", "euler_gamma": "\\gamma", "oo": "\\infty"}[t["const"]]
    if "num" in t:
        if "written" in t:
            return t["written"]
        p, _, q = t["num"].partition("/")
        return (f"\\frac{{{p.lstrip('-')}}}{{{q}}}" if q else p.lstrip("-")) if not p.startswith("-") or parent == 0 \
            else f"-{latex({'num': t['num'][1:]}, 0)}"
    if "op" in t:
        op, a = t["op"], t["args"]
        if op == "+":
            a = sorted(a, key=_negative)
            out = latex(a[0], 1) if not _negative(a[0]) else "-" + latex(_negate(a[0]), 2)
            for x in a[1:]:
                out += (" - " + latex(_negate(x), 2)) if _negative(x) else (" + " + latex(x, 1))
            return f"\\left({out}\\right)" if parent >= 2 else out
        if op == "*":
            sign, num, den = _split(a)
            top = " ".join(latex(x, 2) for x in num) or "1"
            out = sign + (f"\\frac{{{top}}}{{{' '.join(latex(x, 2) for x in den)}}}" if den else top)
            return f"\\left({out}\\right)" if (parent >= 3 or (sign and parent >= 1)) else out
        b, ex = a
        if ex.get("num") == "1/2":
            return f"\\sqrt{{{latex(b)}}}"
        if _neg_power(t):
            return f"\\frac{{1}}{{{latex(_inverse(t), 2)}}}"
        base = latex(b, 4)
        if "op" in b or ("num" in b and "/" in b["num"]):
            base = f"\\left({latex(b)}\\right)"
        return f"{base}^{{{latex(ex)}}}"
    f, a = t["fn"], t["args"]
    var = lambda: (f"u_{{{t['var'][2:]}}}")
    if f == "integral":
        return f"\\int_{{{latex(a[1])}}}^{{{latex(a[2])}}} {latex(a[0])} \\, d{var()}"
    if f == "nsum":
        return f"\\sum_{{{var()}={latex(a[1])}}}^{{{latex(a[2])}}} {latex(a[0], 2)}"
    if f == "root":
        return f"\\operatorname{{root}}_{{{var()} \\approx {latex(a[1])}}}\\left[{latex(a[0])} = 0\\right]"
    if f == "fermi":
        return f"\\mathcal{{F}}_{{{latex(a[0])}}}\\left({latex(a[1])}\\right)"
    if f in ("besselk", "besseli", "besselj", "bessely"):
        return f"{f[-1].upper()}_{{{latex(a[0])}}}\\left({latex(a[1])}\\right)"
    if f == "zeta":
        return f"\\zeta\\left({latex(a[0])}\\right)"
    if f == "gamma":
        return f"\\Gamma\\left({latex(a[0])}\\right)"
    if f == "polylog":
        return f"\\operatorname{{Li}}_{{{latex(a[0])}}}\\left({latex(a[1])}\\right)"
    if f == "abs":
        return f"\\left|{latex(a[0])}\\right|"
    if f == "exp":
        return f"e^{{{latex(a[0])}}}"
    name = {"log": "\\ln", "sin": "\\sin", "cos": "\\cos", "tan": "\\tan", "sinh": "\\sinh",
            "cosh": "\\cosh", "tanh": "\\tanh"}.get(f, f"\\operatorname{{{f}}}")
    return f"{name}\\left({', '.join(latex(x) for x in a)}\\right)"


def mathml(t: dict, lhs: str | None = None) -> str:
    """Presentation MathML, displayed natively by browsers: fractions, minus signs and roots as in print."""
    def mi(s):
        return f"<mi>{s}</mi>"

    def row(*xs):
        return "<mrow>" + "".join(xs) + "</mrow>"

    def par(x):
        return row("<mo>(</mo>", x, "<mo>)</mo>")

    def sym(name):
        if name.startswith("_b"):
            return f"<msub><mi>u</mi><mn>{name[2:]}</mn></msub>"
        base, _, sub = name.partition("_")
        b = mi(f"&{base};" if base in GREEK else base)
        return f"<msub>{b}{mi(sub)}</msub>" if sub else b

    def go(t, parent=0):
        if "sym" in t:
            return sym(t["sym"])
        if "const" in t:
            return mi({"pi": "&#x3C0;", "E": "e", "euler_gamma": "&#x3B3;", "oo": "&#x221E;"}[t["const"]])
        if "num" in t:
            if "written" in t:
                return f"<mn>{t['written']}</mn>"
            p, _, q = t["num"].lstrip("-").partition("/")
            x = f"<mfrac><mn>{p}</mn><mn>{q}</mn></mfrac>" if q else f"<mn>{p}</mn>"
            return row("<mo>&#x2212;</mo>", x) if t["num"].startswith("-") else x
        if "op" in t:
            op, a = t["op"], t["args"]
            if op == "+":
                a = sorted(a, key=_negative)
                parts = [go(a[0], 1) if not _negative(a[0]) else row("<mo>&#x2212;</mo>", go(_negate(a[0]), 2))]
                for x in a[1:]:
                    parts += (["<mo>&#x2212;</mo>", go(_negate(x), 2)] if _negative(x) else ["<mo>+</mo>", go(x, 1)])
                out = row(*parts)
                return par(out) if parent >= 2 else out
            if op == "*":
                sign, num, den = _split(a)
                top = row(*sum(([go(x, 2), "<mo>&#x2062;</mo>"] for x in num), [])[:-1]) if num else "<mn>1</mn>"
                out = f"<mfrac>{top}{row(*sum(([go(x, 2), '<mo>&#x2062;</mo>'] for x in den), [])[:-1])}</mfrac>" \
                    if den else top
                if sign:
                    out = row("<mo>&#x2212;</mo>", out)
                return par(out) if (parent >= 3 or (sign and parent >= 1)) else out
            b, ex = a
            if ex.get("num") == "1/2":
                return f"<msqrt>{go(b)}</msqrt>"
            if _neg_power(t):
                return f"<mfrac><mn>1</mn>{go(_inverse(t), 2)}</mfrac>"
            base = go(b, 4)
            if "op" in b or ("num" in b and "/" in b["num"]):
                base = par(go(b))
            return f"<msup>{base}{go(ex)}</msup>"
        f, a = t["fn"], t["args"]
        if f == "integral":
            return row(f"<msubsup><mo>&#x222B;</mo>{go(a[1])}{go(a[2])}</msubsup>", go(a[0]), "<mo>d</mo>",
                       sym(t["var"]))
        if f == "nsum":
            return row(f"<munderover><mo>&#x2211;</mo>{row(sym(t['var']), '<mo>=</mo>', go(a[1]))}{go(a[2])}"
                       "</munderover>", go(a[0], 2))
        if f == "exp":
            return f"<msup>{mi('e')}{go(a[0])}</msup>"
        if f in ("besselk", "besseli", "besselj", "bessely"):
            return row(f"<msub>{mi(f[-1].upper())}{go(a[0])}</msub>", par(go(a[1])))
        if f == "fermi":
            return row(f"<msub><mi mathvariant=\"script\">F</mi>{go(a[0])}</msub>", par(go(a[1])))
        if f == "abs":
            return row("<mo>|</mo>", go(a[0]), "<mo>|</mo>")
        name = {"zeta": "&#x3B6;", "gamma": "&#x393;", "log": "ln", "polylog": "Li"}.get(f, f)
        return row(mi(name), par(row(*sum(([go(x), "<mo>,</mo>"] for x in a), [])[:-1])))
    body = go(t)
    if lhs:
        body = row(sym(lhs), "<mo>=</mo>", body)
    return f'<math display="block">{body}</math>'


def python(t: dict, args: list[str]) -> str:
    """A Python function of `args` computing the formula with mpmath (constants passed as keyword arguments)."""
    def go(t):
        if "sym" in t:
            return t["sym"]
        if "const" in t:
            return {"pi": "mp.pi", "E": "mp.e", "euler_gamma": "mp.euler", "oo": "mp.inf"}[t["const"]]
        if "num" in t:
            p, _, q = t["num"].partition("/")
            return f"mp.mpf({p})/{q}" if q else f"mp.mpf({p})"
        if "op" in t:
            op, a = t["op"], t["args"]
            if op == "+":
                return "(" + " + ".join(go(x) for x in a) + ")"
            if op == "*":
                return "(" + " * ".join(go(x) for x in a) + ")"
            return f"mp.power({go(a[0])}, {go(a[1])})"
        f, a = t["fn"], t["args"]
        if f == "integral":
            return f"mp.quad(lambda {t['var']}: {go(a[0])}, [{go(a[1])}, {go(a[2])}])"
        if f == "nsum":
            return f"mp.nsum(lambda {t['var']}: {go(a[0])}, [{go(a[1])}, {go(a[2])}])"
        if f == "root":
            return f"mp.findroot(lambda {t['var']}: {go(a[0])}, {go(a[1])})"
        if f == "fermi":
            return f"mp.re(-mp.gamma({go(a[0])} + 1) * mp.polylog({go(a[0])} + 1, -mp.exp({go(a[1])})))"
        name = {"abs": "fabs"}.get(f, f)
        return f"mp.{name}({', '.join(go(x) for x in a)})"
    return f"def f({', '.join(args)}):\n    return {go(t)}\n"


# ---------------------------------------------------------------------------------------------- the pure form
def fingerprint(definition, symbols: dict, constants: list[str]) -> str:
    core = {"definition": definition, "units": {k: v.get("unit") for k, v in sorted(symbols.items())},
            "constants": sorted(constants)}
    return "nff1:" + hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tree_of(src: str, names: set[str]) -> tuple[dict, sp.Expr, sp.Expr]:
    written = _written_decimals(src)
    raw = X.parse(src, names)
    canon = _rename(canonical(src, names))
    tree = to_tree(canon, written)
    numeric = canon.xreplace({x: sp.Rational(_is_decimal(x.name).numerator, _is_decimal(x.name).denominator)
                              for x in canon.free_symbols if _is_decimal(x.name) is not None})
    return tree, raw, numeric


def build(src_def, symbols: dict, constants: list[str], param: str | None = None, kind: str = "exact definition",
          points: list[dict] | None = None, env=None, target_name: str | None = None) -> dict:
    """The pure form of a formula. src_def: the expression text, or for a parametric formula
    {"target": text, "inputs": {name: text}}. points: test points (independent inputs, and the parameter)."""
    names = set(symbols) | set(constants) | ({param} if param else set())
    if isinstance(src_def, dict):
        tt, raw_t, canon_t = _tree_of(src_def["target"], names)
        deps = {k: _tree_of(v, names) for k, v in src_def["inputs"].items()}
        definition = {"target": tt, "inputs": {k: v[0] for k, v in deps.items()}, "parameter": param}
        raws = {"__target": (raw_t, canon_t), **{k: (v[1], v[2]) for k, v in deps.items()}}
    else:
        tt, raw_t, canon_t = _tree_of(src_def, names)
        definition, raws = tt, {"__target": (raw_t, canon_t)}
    used = set()

    def collect(t):
        if isinstance(t, dict):
            if "fn" in t:
                used.add(t["fn"])
            for v in t.values():
                collect(v)
        elif isinstance(t, list):
            for v in t:
                collect(v)
    collect(definition)
    pure = {"format": FORMAT, "kind": kind, "symbols": symbols, "constants": constants,
            "functions": {f: FUNCTION_DEFINITIONS.get(f, f) for f in sorted(used)},
            "definition": definition,
            "fingerprint": fingerprint(definition, symbols, constants)}
    pure["text"] = _texts(definition)
    pure["latex"] = _apply(definition, latex)
    pure["mathml"] = {k: mathml(t, k.split(":", 1)[1] if k.startswith("input:") else target_name)
                      for k, t in _parts(definition).items()}
    pure["python"] = {k: python(t, sorted(_free(t))) for k, t in _parts(definition).items()}
    if points is not None:
        pure["test_values"], pure["checks"] = _test_and_check(pure, raws, points, env or {}, names)
    return pure


def _free(t) -> set:
    """Names the tree uses that are not bound inside it."""
    if "sym" in t:
        return {t["sym"]}
    out = set()
    for x in t.get("args", []):
        out |= _free(x)
    return out - ({t["var"]} if "var" in t else set())


def _parts(definition) -> dict:
    if "target" in definition and "parameter" in definition:
        return {"target": definition["target"], **{f"input:{k}": v for k, v in definition["inputs"].items()}}
    return {"target": definition}


def _apply(definition, printer):
    return {k: printer(t) for k, t in _parts(definition).items()}


def _texts(definition):
    return _apply(definition, text)


def _test_and_check(pure, raws, points, env, names):
    """Test values at the points, and the checks that every generated form agrees with the master."""
    checks = []
    parts = _parts(pure["definition"])
    worst = {"canonical vs as written": 0.0, "python vs tree": 0.0}
    round_trip = all(_tree_of(src, names)[0] == t for src, t in
                     ((pure["text"][k], parts[k]) for k in parts))
    checks.append({"check": "text form parses back to the same tree", "passed": round_trip})
    values = []
    ns = {"mp": mp, "__builtins__": {}}
    funcs = {}
    for k, code in pure["python"].items():
        loc = {}
        exec(compile(code, f"<nullius pure {k}>", "exec"), ns, loc)   # code Nullius printed from the whitelisted tree
        funcs[k] = loc["f"]
    for p in points:
        e = {**env, **{k: mp.mpf(v) if not isinstance(v, mp.mpf) else v for k, v in p.items()}}
        with mp.workdps(50):
            vals = {}
            for k in ["input:" + n for n in raws if n != "__target"] + ["target"]:
                key = k.split(":", 1)[1] if k.startswith("input:") else "__target"
                raw, canon = raws[key]
                a = X.evaluate(raw, e, 50)
                b = X.evaluate(canon, e, 50)
                c = funcs[k](**{n: e[n] for n in funcs[k].__code__.co_varnames[:funcs[k].__code__.co_argcount]})
                c = c.real if isinstance(c, mp.mpc) else c
                scale = max(abs(a), mp.mpf(10) ** -60)
                worst["canonical vs as written"] = max(worst["canonical vs as written"], float(abs(a - b) / scale))
                worst["python vs tree"] = max(worst["python vs tree"], float(abs(c - b) / scale))
                vals[k] = b
                if k.startswith("input:"):
                    e[k.split(":", 1)[1]] = b
            values.append({"at": {k: mp.nstr(v, 30) for k, v in p.items()},
                           **({"inputs": {k.split(":", 1)[1]: mp.nstr(v, 30) for k, v in vals.items() if k != "target"}}
                              if len(vals) > 1 else {}),
                           "value": mp.nstr(vals["target"], 30)})
    for name, w in worst.items():
        checks.append({"check": f"{name}: agree at every test point to 1e-40", "passed": w < 1e-40,
                       "largest_difference": w})
    return values, checks


def from_spec(spec, n_points: int = 20) -> dict:
    """The pure form of a library spec's exact definition."""
    from .spec import CONSTANTS, constant_values
    d = spec.data
    symbols = {i["name"]: {k: i[k] for k in ("unit", "meaning", "range") if k in i} for i in d["inputs"]}
    symbols[d["target"]["name"]] = {"unit": d["target"]["unit"], "meaning": d["target"].get("meaning", ""),
                                    "role": "target"}
    ex = d["exact"]
    src = {"target": ex["target"], "inputs": ex["inputs"]} if spec.param else ex["expression"]
    if spec.param:
        symbols[spec.param] = {"unit": "1", "meaning": "parameter", "range": ex["range"]}
    target_sym = d["target"]["name"]
    defs = {k: v for k, v in symbols.items() if k != target_sym}
    pts = spec.grid(n_points)
    vals = constant_values(60)
    pure = build(src, defs, list(spec.constants), spec.param, points=pts,
                 env={c: vals[c] for c in spec.constants}, target_name=target_sym)
    pure["target"] = {"name": target_sym, **symbols[target_sym]}
    pure["constant_values"] = {c: CONSTANTS[c][0] for c in spec.constants}
    return pure


def law_text(expression: str) -> str:
    """A referee law (Python/SymPy syntax) in Nullius's exact language."""
    s = re.sub(r"\bzeta(\d+)\b", r"zeta(\1)", expression)
    return re.sub(r"\bbesselk([01])\(", r"besselk(\1, ", s)


def from_law(expression: str, inputs: dict, constants: list[str], params: dict | None = None,
             points: list[dict] | None = None, target_name: str | None = None) -> dict:
    """The pure form of a judged formula (a ledger record): inputs {name: {"unit":...}}; params are its fitted
    constants, which are symbols of the formula."""
    from .spec import constant_values
    symbols = dict(inputs)
    symbols.update({p: {"unit": v.get("unit", "1"), "meaning": "fitted constant"} for p, v in (params or {}).items()})
    vals = constant_values(60)
    return build(law_text(expression), symbols, constants, kind="closed form", points=points,
                 env={c: vals[c] for c in constants}, target_name=target_name)


def for_library(specs_dir, ledger_dir, out_dir, log=print) -> dict:
    """Write the pure form of every spec's exact definition, and of every formula in the ledger that passed for that
    problem (with the exact value and the formula's value at every test point), to out_dir/<id>.json."""
    from pathlib import Path
    from . import ledger as L
    from .spec import CONSTANTS, load_dir
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done, failed = 0, []
    for sid, sp_ in sorted(load_dir(specs_dir).items()):
        try:
            entry = {"id": sid, "exact_definition": from_spec(sp_), "formulas_on_record": []}
            pts = sp_.grid(20)
            inputs = {i["name"]: {k: i[k] for k in ("unit", "meaning") if k in i} for i in sp_.inputs}
            exact_at = [sp_.value(p, 30) for p in pts]
            recs = {}
            if ledger_dir and (Path(ledger_dir) / "ledger" / sid).exists():
                for r in L.read(Path(ledger_dir), sid):
                    if r.get("survived"):
                        recs[r["fingerprint"]] = r
            for r in recs.values():
                txt = law_text(r["expression"])
                used = X.free_names(X.parse(txt, set(inputs) | set(CONSTANTS) | set(r.get("params") or {})))
                consts = sorted(used & set(CONSTANTS) - set(inputs))
                fitted = {k: v[0] for k, v in (r.get("fitted") or {}).items()}
                pf = from_law(r["expression"], inputs, consts, r.get("params"),
                              points=[{**{k: v for k, v in xs.items()}, **fitted} for xs, _ in exact_at],
                              target_name=sp_.data["target"]["name"])
                worst = 0.0
                for tv, (_, y) in zip(pf["test_values"], exact_at):
                    with mp.workdps(40):
                        worst = max(worst, float(abs(mp.mpf(tv["value"]) / y - 1)))
                    tv["exact"] = mp.nstr(y, 30)
                pf["record"] = {"id": r["id"], "name": r["name"], "fingerprint": r["fingerprint"]}
                pf["largest_error_at_test_points"] = worst
                entry["formulas_on_record"].append(pf)
            entry["formulas_on_record"].sort(key=lambda p: p["largest_error_at_test_points"])
            entry["all_checks_passed"] = all(c["passed"] for c in entry["exact_definition"]["checks"]) and all(
                c["passed"] for p in entry["formulas_on_record"] for c in p["checks"])
            (out_dir / f"{sid}.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n")
            done += 1
            log(f"  {sid}: {'all checks passed' if entry['all_checks_passed'] else 'A CHECK FAILED'}, "
                f"{len(entry['formulas_on_record'])} formula(s) on record")
        except Exception as exc:  # noqa: BLE001 - recorded; the entry is not written
            failed.append(f"{sid}: {type(exc).__name__}: {str(exc)[:200]}")
            log(f"  {sid}: FAILED: {failed[-1]}")
    return {"written": done, "failed": failed}
