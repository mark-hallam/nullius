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

Generated from the master, never copied by hand: the text form (Nullius's exact language), LaTeX and presentation
MathML for people, and Python code with mpmath that computes the formula to any precision. Every form is checked:
the text, the LaTeX and the MathML are each read back (by readers that know exactly the notation printed here) and
must give the identical master tree, and the Python code must give the same value as the tree at every test point.

Test values: up to 20 points, so any copy of the formula, in any program, can be checked against the original. Each
input is a short exact decimal (a count is a whole number), the value is the value at exactly that decimal, and each
says how it is known: proven to its digits, with the two decimals it lies between, or computed twice, separately, and
cut to the digits on which the two agree. The target is 30 digits. See nullius.testvalues, which makes and checks them.
"""
from __future__ import annotations

import hashlib
import math
import json
import re
from fractions import Fraction

import mpmath as mp
import sympy as sp

from . import exactlang as X
from . import testvalues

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
    "factorial": "factorial(n) = n! = gamma(n + 1)", "binomial": "binomial(n, k): the binomial coefficient n choose k",
    "floor": "floor(x): the largest whole number not above x", "ceil": "ceil(x): the smallest whole number not below x",
    "gcd": "gcd(a, b): the greatest common divisor of two whole numbers",
    "lcm": "lcm(a, b): the least common multiple of two whole numbers",
    "mod": "mod(a, b) = a - b*floor(a/b)", "bernoulli": "bernoulli(n): the Bernoulli number B_n, with B_1 = -1/2",
    "harmonic": "harmonic(n): the harmonic number H_n = 1 + 1/2 + ... + 1/n (digamma(n + 1) + euler_gamma)",
    "digamma": "digamma(x): the logarithmic derivative of the gamma function",
    "beta": "beta(a, b) = gamma(a)*gamma(b)/gamma(a + b)",
    "lowergamma": "lowergamma(a, x): integral from 0 to x of t^(a-1)*exp(-t) dt",
    "uppergamma": "uppergamma(a, x): integral from x to oo of t^(a-1)*exp(-t) dt",
    "gammap": "gammap(a, x) = lowergamma(a, x)/gamma(a) (regularised)",
    "gammaq": "gammaq(a, x) = uppergamma(a, x)/gamma(a) (regularised)",
    "betainc": "betainc(a, b, x): integral from 0 to x of t^(a-1)*(1-t)^(b-1) dt",
    "betareg": "betareg(a, b, x) = betainc(a, b, x)/beta(a, b) (regularised)",
    "nprod": "nprod(f, n, a, b): the product of f over the integers n from a to b (1 if there are none)",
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


def canonical(text: str, names: set[str], internal: bool = False) -> sp.Expr:
    """The expression as SymPy's normal form, with every decimal as the exact rational of its written digits."""
    expr = X.parse(text, names, internal)                # the whitelist and the binding rules
    # A written decimal (a tuned number unless shown to be theory) is held apart while the expression is
    # normalised, so that it never merges with exact numbers: (2*sinh(s/2)/0.7)^(29/5) must not become
    # 6400000/117649*sinh(s/2)^(29/5), where the tuned 0.7 can no longer be seen.
    from sympy.core.parameters import distribute
    with distribute(False):
        exact = expr.xreplace({f: decimal_symbol(f) for f in expr.atoms(sp.Float)})

    def rebuild(e):                                      # bottom up, with SymPy's evaluation: its normal form
        if not e.args:
            return e
        args = [rebuild(a) for a in e.args]
        if isinstance(e, sp.Function) and e.func.__name__ in SYMPY_FUNCTIONS:
            return SYMPY_FUNCTIONS[e.func.__name__](*args)   # sqrt(x) is x^(1/2), always, as SymPy writes it
        out = e.func(*args)
        if out.is_Pow and out.base.is_Mul and out.exp.is_Integer:
            # (a*b)^n = a^n * b^n exactly for a whole number n: one normal form for (13*x)/(1728*y) and
            # (13/1728)*x/y. Not done for fractional n, where it can be false for negative numbers.
            out = sp.Mul(*[sp.Pow(f_, out.exp) for f_ in out.base.args])
        return out
    with distribute(False):                              # SymPy would turn 1728*(1 + x) into 1728 + 1728*x, so the
        return rebuild(exact)                            # normal form would depend on how a formula is written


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


def _minus(s: str, t: dict) -> str:
    """-s for a leading term t. A leading minus binds to the first factor alone, and -(a + b)*x would be read as
    (-a - b)*x, another tree: there the minus is put outside the whole product."""
    first = t["args"][0] if t.get("op") == "*" else {}
    return f"-({s})" if first.get("op") == "+" else f"-{s}"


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
            s = text(a[0], 1) if not _negative(a[0]) else _minus(text(_negate(a[0]), 2), _negate(a[0]))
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
            if sign and num and num[0].get("op") == "+" and len(num) + len(den) >= 2:
                # -(a + b)*x would be read as (-a - b)*x, another tree: the minus is put outside the whole product
                s = f"-({s[1:]})"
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
        return {"pi": "\\pi", "E": "\\mathrm{e}", "euler_gamma": "\\gamma", "oo": "\\infty"}[t["const"]]
    if "num" in t:
        if "written" in t:
            return t["written"]
        p, _, q = t["num"].partition("/")
        body = f"\\frac{{{p.lstrip('-')}}}{{{q}}}" if q else p.lstrip("-")
        return f"-{body}" if p.startswith("-") else body       # a negative number keeps its sign, wherever it sits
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
        if "op" in b or ("num" in b and ("/" in b["num"] or b["num"].startswith("-"))):
            base = f"\\left({latex(b)}\\right)"
        return f"{{{base}}}^{{{latex(ex)}}}"                  # braced base: {e}^{2} is a power of e, e^{x} is exp
    f, a = t["fn"], t["args"]
    var = lambda: (f"u_{{{t['var'][2:]}}}")
    if f == "integral":
        return f"\\int_{{{latex(a[1])}}}^{{{latex(a[2])}}} {latex(a[0])} \\, d{var()}"
    if f == "nsum":
        return f"\\sum_{{{var()}={latex(a[1])}}}^{{{latex(a[2])}}} \\left[{latex(a[0])}\\right]"
    if f == "nprod":
        return f"\\prod_{{{var()}={latex(a[1])}}}^{{{latex(a[2])}}} \\left[{latex(a[0])}\\right]"
    if f == "factorial":
        simple = "sym" in a[0] or ("num" in a[0] and a[0]["num"].isdigit() and "written" not in a[0])
        return f"{latex(a[0])}!" if simple else f"\\left({latex(a[0])}\\right)!"
    if f == "binomial":
        return f"\\binom{{{latex(a[0])}}}{{{latex(a[1])}}}"
    if f in ("floor", "ceil"):
        return f"\\left\\l{f} {latex(a[0])} \\right\\r{f}"
    if f == "beta":
        return f"\\mathrm{{B}}\\left({latex(a[0])}, {latex(a[1])}\\right)"
    if f == "root":
        return f"\\operatorname{{root}}_{{{var()} \\approx {latex(a[1])}}}\\left[{latex(a[0])} = 0\\right]"
    if f == "fermi":
        return f"\\mathcal{{F}}_{{{latex(a[0])}}}\\left({latex(a[1])}\\right)"
    if f in ("besselk", "besseli", "besselj", "bessely"):
        return f"\\operatorname{{{f[-1].upper()}}}_{{{latex(a[0])}}}\\left({latex(a[1])}\\right)"
    if f == "zeta":
        return f"\\zeta\\left({latex(a[0])}\\right)"
    if f == "gamma":
        return f"\\Gamma\\left({latex(a[0])}\\right)"
    if f == "polylog":
        return f"\\operatorname{{Li}}_{{{latex(a[0])}}}\\left({latex(a[1])}\\right)"
    if f == "abs":
        return f"\\left|{latex(a[0])}\\right|"
    if f == "exp":
        return f"\\mathrm{{e}}^{{{latex(a[0])}}}"
    name = {"log": "\\ln", "sin": "\\sin", "cos": "\\cos", "tan": "\\tan", "sinh": "\\sinh",
            "cosh": "\\cosh", "tanh": "\\tanh"}.get(f, f"\\operatorname{{{f}}}")
    return f"{name}\\left({', '.join(latex(x) for x in a)}\\right)"


def _xml(s) -> str:
    """Text for an XML element: names are plain identifiers (spec.SYMBOL), escaped all the same."""
    from html import escape
    return escape(str(s), quote=True)


def mathml(t: dict, lhs: str | None = None) -> str:
    """Presentation MathML, displayed natively by browsers: fractions, minus signs and roots as in print."""
    def mi(s):
        return f"<mi>{_xml(s)}</mi>"

    def row(*xs):
        return "<mrow>" + "".join(xs) + "</mrow>"

    def par(x):
        return row("<mo>(</mo>", x, "<mo>)</mo>")

    def sym(name):
        if name.startswith("_b"):
            return f"<msub><mi>u</mi><mn>{_xml(name[2:])}</mn></msub>"
        base, _, sub = name.partition("_")
        b = f"<mi>&{base};</mi>" if base in GREEK else mi(base)
        return f"<msub>{b}{mi(sub)}</msub>" if sub else b

    def go(t, parent=0):
        if "sym" in t:
            return sym(t["sym"])
        if "const" in t:
            if t["const"] == "E":
                return '<mi mathvariant="normal">e</mi>'
            return "<mi>" + {"pi": "&#x3C0;", "euler_gamma": "&#x3B3;", "oo": "&#x221E;"}[t["const"]] + "</mi>"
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
        if f == "nprod":
            return row(f"<munderover><mo>&#x220F;</mo>{row(sym(t['var']), '<mo>=</mo>', go(a[1]))}{go(a[2])}"
                       "</munderover>", go(a[0], 2))
        if f == "factorial":
            simple = "sym" in a[0] or ("num" in a[0] and a[0]["num"].isdigit() and "written" not in a[0])
            return row(go(a[0]) if simple else par(go(a[0])), "<mo>!</mo>")
        if f == "binomial":
            return par(f'<mfrac linethickness="0">{go(a[0])}{go(a[1])}</mfrac>')
        if f in ("floor", "ceil"):
            lo, hi = ("&#x230A;", "&#x230B;") if f == "floor" else ("&#x2308;", "&#x2309;")
            return row(f"<mo>{lo}</mo>", go(a[0]), f"<mo>{hi}</mo>")
        if f == "exp":
            return f'<msup><mi mathvariant="normal">e</mi>{go(a[0])}</msup>'
        if f in ("besselk", "besseli", "besselj", "bessely"):
            return row(f'<msub><mi mathvariant="normal">{f[-1].upper()}</mi>{go(a[0])}</msub>', par(go(a[1])))
        if f == "fermi":
            return row(f"<msub><mi mathvariant=\"script\">F</mi>{go(a[0])}</msub>", par(go(a[1])))
        if f == "abs":
            return row("<mo>|</mo>", go(a[0]), "<mo>|</mo>")
        if f == "root":                                  # root(f, x, x0): the variable is shown, as in the text form
            return row('<mi mathvariant="normal">root</mi>',
                       par(row(go(a[0]), "<mo>,</mo>", sym(t["var"]), "<mo>,</mo>", go(a[1]))))
        name = {"zeta": "&#x3B6;", "gamma": "&#x393;", "log": "ln", "polylog": "Li"}.get(f, f)
        return row(f'<mi mathvariant="normal">{name}</mi>', par(row(*sum(([go(x), "<mo>,</mo>"] for x in a), [])[:-1])))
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
        if f == "nprod":
            return f"mp.nprod(lambda {t['var']}: {go(a[0])}, [{go(a[1])}, {go(a[2])}])"
        if f in _PY_FORMS:
            used.add(f)
            return _PY_FORMS[f].format(*[go(x) for x in a])
        name = {"abs": "fabs"}.get(f, f)
        return f"mp.{name}({', '.join(go(x) for x in a)})"
    used: set = set()
    body = go(t)
    helpers = "".join(_PY_HELPERS[h] for h in ("gcd", "lcm") if h in used or (h == "gcd" and "lcm" in used))
    return f"{helpers}def f({', '.join(args)}):\n    return {body}\n"


# The functions that are not one mpmath call of the same name. gcd and lcm get a helper printed with the function
# (Euclid's algorithm on mpmath numbers), so the code stays self-contained: mpmath and nothing else.
_PY_FORMS = {"mod": "({0} - {1} * mp.floor({0} / {1}))", "gcd": "_gcd({0}, {1})", "lcm": "_lcm({0}, {1})",
             "bernoulli": "mp.bernoulli(int({0}))",
             "lowergamma": "mp.gammainc({0}, 0, {1})", "uppergamma": "mp.gammainc({0}, {1}, mp.inf)",
             "gammap": "mp.gammainc({0}, 0, {1}, regularized=True)",
             "gammaq": "mp.gammainc({0}, {1}, mp.inf, regularized=True)",
             "betainc": "mp.betainc({0}, {1}, 0, {2})", "betareg": "mp.betainc({0}, {1}, 0, {2}, regularized=True)"}
_PY_HELPERS = {
    "gcd": "def _gcd(a, b):\n    a, b = mp.fabs(a), mp.fabs(b)\n    while b:\n        a, b = b, a - b * mp.floor(a / b)\n"
           "    return a\n\n\n",
    "lcm": "def _lcm(a, b):\n    return mp.fabs(a * b) / _gcd(a, b) if a and b else mp.mpf(0)\n\n\n"}


# ---------------------------------------------------------------------------------------------- the pure form
def fingerprint(definition, symbols: dict, constants: list[str]) -> str:
    core = {"definition": definition, "units": {k: v.get("unit") for k, v in sorted(symbols.items())},
            "constants": sorted(constants)}
    return "nff1:" + hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tree_of(src: str, names: set[str], internal: bool = False) -> tuple[dict, sp.Expr, sp.Expr]:
    written = _written_decimals(src)
    raw = X.parse(src, names, internal)
    canon = _rename(canonical(src, names, internal))
    tree = to_tree(canon, written)
    numeric = canon.xreplace({x: sp.Rational(_is_decimal(x.name).numerator, _is_decimal(x.name).denominator)
                              for x in canon.free_symbols if _is_decimal(x.name) is not None})
    return tree, raw, numeric


def build(src_def, symbols: dict, constants: list[str], param: str | None = None, kind: str = "exact definition",
          points: list[dict] | None = None, env=None, target_name: str | None = None, seconds: float = 60.0,
          values: bool = True) -> dict:
    """The pure form of a formula. src_def: the expression text, or for a parametric formula
    {"target": text, "inputs": {name: text}}. points: test points (independent inputs, and the parameter), each input
    a fraction, a whole number, a decimal as text, or a float, which is read as its shortest decimal. seconds: the
    limit on proving one value. values False: only the checks at the points are made, no test values."""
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
        rows, pure["checks"], digits = _test_and_check(pure, raws, points, env or {}, names, seconds, values)
        pure["test_values"] = rows
        pure["test_values_version"] = testvalues.VERSION
        pure["test_value_checks"] = [c for c in pure["checks"] if "largest_difference" in c]
        if digits is not None:
            pure["python_digits"] = digits
    return pure


def _free(t) -> set:
    """Names the tree uses that are not bound inside it."""
    if "sym" in t:
        return {t["sym"]}
    out = set()
    for x in t.get("args", []):
        out |= _free(x)
    return out - ({t["var"]} if "var" in t else set())


def uses(t: dict, name: str) -> bool:
    """Whether the tree uses the symbol free (not bound inside it)."""
    if "sym" in t:
        return t["sym"] == name
    if t.get("var") == name:
        return any(uses(x, name) for x in t["args"][1:])
    return any(uses(x, name) for x in t.get("args", []))


def substitute(t: dict, name: str, by: dict) -> dict:
    if "sym" in t:
        return by if t["sym"] == name else t
    if "args" not in t or not uses(t, name):
        return t
    return {**t, "args": [substitute(x, name, by) if not (t.get("var") == name and i == 0) else x
                          for i, x in enumerate(t["args"])]}


def _parts(definition) -> dict:
    if "target" in definition and "parameter" in definition:
        return {"target": definition["target"], **{f"input:{k}": v for k, v in definition["inputs"].items()}}
    return {"target": definition}


def _apply(definition, printer):
    return {k: printer(t) for k, t in _parts(definition).items()}


def _texts(definition):
    return _apply(definition, text)


def worse(worst: float, x) -> float:
    """The larger of a running worst error and a new one, where an error that is not a finite number (NaN, infinity)
    is the worst possible: max(0.0, nan) is 0.0 in Python, which would turn a failed evaluation into a perfect one."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.inf
    return math.inf if not math.isfinite(x) else max(worst, x)


def _shown(q: Fraction) -> str:
    """An exact input as text: a decimal, or p/q where it is not one (an entry of mathematics)."""
    try:
        return testvalues.text(q)
    except testvalues.ValueProblem:
        return str(q)


def _compare(raws, funcs, deps, at: dict, env: dict, work: int) -> tuple[dict, dict]:
    """The relative differences between the formula as written, its canonical tree and the Python code at one point,
    with `work` digits, and what the Python code gives."""
    with mp.workdps(work + 20):
        e = {**env, **{k: testvalues.to_mpf(q) for k, q in at.items()}}
    gaps, code = {"canonical vs as written": 0.0, "python vs tree": 0.0}, {}
    with mp.workdps(work):
        for k in ["input:" + n for n in deps] + ["target"]:
            raw, canon = raws[k.split(":", 1)[1] if k.startswith("input:") else "__target"]
            exact_e = {**e, **at}                            # floor, ceil and mod are exact at exact inputs
            a = X.evaluate(raw, exact_e, work)
            b = X.evaluate(canon, exact_e, work)
            with mp.workdps(work + 20):
                c = funcs[k](**{n: e[n] for n in funcs[k].__code__.co_varnames[:funcs[k].__code__.co_argcount]})
            c = c.real if isinstance(c, mp.mpc) else c
            scale = max(abs(a), mp.mpf(10) ** -60)
            gaps["canonical vs as written"] = worse(gaps["canonical vs as written"], abs(a - b) / scale)
            gaps["python vs tree"] = worse(gaps["python vs tree"], abs(c - b) / scale)
            code[k] = c
            if k.startswith("input:"):
                e[k.split(":", 1)[1]] = b
    return gaps, code


def _test_and_check(pure, raws, points, env, names, seconds: float = 60.0, with_values: bool = True):
    """Test values at the points, the checks that every generated form agrees with the master, and the digits to which
    the Python code, working at 50 digits, gives the test values."""
    checks = []
    parts = _parts(pure["definition"])
    worst = {"canonical vs as written": 0.0, "python vs tree": 0.0}
    round_trip = all(_tree_of(src, names)[0] == t for src, t in
                     ((pure["text"][k], parts[k]) for k in parts))
    checks.append({"check": "text form parses back to the same tree", "passed": round_trip})
    for label, reader, forms in (("LaTeX", latex_read, pure["latex"]), ("MathML", mathml_read, pure["mathml"])):
        try:
            ok = all(_tree_of(reader(forms[k], names), names, internal=True)[0] == parts[k] for k in parts)
            note = ""
        except Exception as exc:  # noqa: BLE001 - a form that cannot be read back fails its check
            ok, note = False, f"{type(exc).__name__}: {str(exc)[:160]}"
        checks.append({"check": f"{label} form reads back to the same tree", "passed": ok, **({"note": note} if note else {})})
    values = []
    funcs = {}
    for k, code in pure["python"].items():
        # code Nullius printed from the whitelisted tree; its own namespace, so that a helper it defines (_gcd) is
        # visible to it, with mpmath and int() and nothing else
        ns = {"mp": mp, "__builtins__": {"int": int}}
        exec(compile(code, f"<nullius pure {k}>", "exec"), ns)
        funcs[k] = ns["f"]
    deps = [n for n in raws if n != "__target"]
    digits = None
    for p in points:
        at = {k: testvalues.from_mpf(v) if isinstance(v, mp.mpf) else X.as_fraction(v) for k, v in p.items()}
        for work in (50, 110):                               # more digits where a formula cancels that many at the point
            gaps, code = _compare(raws, funcs, deps, at, env, work)
            if not 1e-40 <= max(gaps.values()) < 1e-20:      # larger than that, it is the method and not rounding
                break
        for name, gap in gaps.items():
            worst[name] = worse(worst[name], gap)
        if not with_values:
            continue
        row = {"at": {k: _shown(q) for k, q in at.items()}}
        trees = {n: parts["input:" + n] for n in deps}
        exprs = {n: raws[n][1] for n in deps}
        how = {}
        for i, n in enumerate(deps):
            before = deps[:i]
            how[n] = testvalues.known(trees[n], exprs[n], at, pure["constants"],
                                      ({m: trees[m] for m in before}, {m: exprs[m] for m in before}) if before else None,
                                      seconds)
        if deps:
            row["inputs"] = {n: h["value"] for n, h in how.items()}
            row["inputs_known"] = {n: {k: v for k, v in h.items() if k != "value"} for n, h in how.items()}
        row.update(testvalues.known(parts["target"], raws["__target"][1], at, pure["constants"],
                                    (trees, exprs) if deps else None, seconds))
        values.append(row)
        for k, v in [("target", row), *(("input:" + n, h) for n, h in how.items())]:
            got = testvalues.digits_in_common(code[k], v)
            digits = got if digits is None else min(digits, got)
    for name, w in worst.items():
        checks.append({"check": f"{name}: agree at every test point to 1e-40", "passed": w < 1e-40,
                       "largest_difference": w})
    return values, checks, digits


def from_math_spec(spec, n_points: int = 20) -> dict:
    """The pure form of an entry of mathematics or statistics (nullius.kinds): one master tree for each expression of
    its statement ("parts": lhs and rhs, definition and closed form, pmf, cdf, mean ...), each printed as text, LaTeX,
    MathML and Python and read back, exactly as a formula's definition is. Test values are exact fractions wherever
    the expression is exact at the point."""
    from fractions import Fraction
    from .spec import CONSTANTS, constant_values, unit_of
    d = spec.data
    symbols = {i["name"]: {"unit": unit_of(i), **{k: i[k] for k in ("meaning", "range", "domain") if k in i}}
               for i in spec.inputs}
    variate = getattr(spec, "x", None)
    if variate:
        v = d["variate"]
        symbols[variate] = {"unit": unit_of(v), "role": "variate", **{k: v[k] for k in ("meaning", "domain", "support")
                                                                     if k in v}}
    target = d.get("target") if isinstance(d.get("target"), dict) else None
    texts = {k: v for k, v in spec.texts().items() if k in spec.parts or k.startswith("parameter:")}
    exprs = {**spec.parts, **{f"parameter:{k}": e for k, e in getattr(spec, "dist_params", {}).items()}}
    vals = constant_values(60)
    env = {c: vals[c] for c in spec.constants}
    grid = spec.grid(n_points)
    pts = [{k: X.as_fraction(v) for k, v in p.items()} for p in grid]
    parts, checks = {}, {}
    for name, src in texts.items():
        used = {s_.name for s_ in exprs[name].free_symbols}
        b = build(src, symbols, list(spec.constants), points=[p for p in pts if used <= set(p) | set(env)], env=env,
                  target_name=None, values=False)
        parts[name] = b
        for c in b["checks"]:
            got = checks.setdefault(c["check"], {"check": c["check"], "passed": True})
            got["passed"] = got["passed"] and c["passed"]
            if "largest_difference" in c:
                got["largest_difference"] = worse(got.get("largest_difference", 0.0), c["largest_difference"])
            if c.get("note"):
                got["note"] = f"{name}: {c['note']}"
    definition = {"parts": {k: b["definition"] for k, b in parts.items()}}
    relation = spec.texts().get("relation")
    if relation:
        definition["relation"] = relation
    if variate:
        ends = []
        for k, e in enumerate(spec.support):
            if e.has(sp.oo) or e.has(sp.S.NegativeInfinity):
                ends.append({"const": "oo"} if k else {"op": "*", "args": [{"num": "-1"}, {"const": "oo"}]})
            else:
                ends.append(_tree_of(str(d["variate"]["support"][k]), set(symbols) | set(spec.constants))[0])
        definition["support"] = ends
    functions = {}
    for b in parts.values():
        functions.update(b["functions"])
    values = []
    for p in grid:
        point = {k: X.as_fraction(v) for k, v in p.items()}
        row = {"at": {k: str(q) for k, q in point.items()}, "values": {}}
        for name, e in exprs.items():
            if not {s_.name for s_ in e.free_symbols} <= set(point) | set(env):
                continue
            try:
                with X.limits(400_000, 20):
                    v = spec._value(e, {k: point[k] for k in point}, (30, 30))
                    if v.exact:
                        row["values"][name] = {"exact": str(v.q)}
                    else:
                        tree = parts[name]["definition"]
                        h = testvalues.known(tree, testvalues.expression(tree, symbols, spec.constants), point,
                                             spec.constants, None, 20)
                        row["values"][name] = {"digits": h.pop("value"), "digits_known": h.pop("digits"), **h}
            except (X.ExactError, testvalues.ValueProblem) as exc:
                row["values"][name] = {"no_value": str(exc)[:120]}
        values.append(row)
    pure = {"format": FORMAT, "kind": spec.kind, "symbols": symbols, "constants": list(spec.constants),
            "functions": dict(sorted(functions.items())), "definition": definition,
            "fingerprint": fingerprint(definition, symbols, list(spec.constants)),
            "text": {k: b["text"]["target"] for k, b in parts.items()},
            "latex": {k: b["latex"]["target"] for k, b in parts.items()},
            "mathml": {k: b["mathml"]["target"] for k, b in parts.items()},
            "python": {k: b["python"]["target"] for k, b in parts.items()},
            "test_values": values, "test_values_version": testvalues.VERSION, "checks": list(checks.values()),
            "constant_values": {c: CONSTANTS[c][0] for c in spec.constants}}
    if relation:
        pure["relation"] = relation
    if target:
        pure["target"] = {"name": target["name"], "unit": unit_of(target), "meaning": target.get("meaning", ""),
                          "role": "target"}
    return pure


def symbols_of(spec) -> dict:
    """The quantities of a spec's definition, as its pure form lists them: the inputs, the target, the parameter."""
    from .spec import unit_of
    d = spec.data
    symbols = {i["name"]: {k: i[k] for k in ("unit", "meaning", "range") if k in i} for i in d["inputs"]}
    symbols[d["target"]["name"]] = {"unit": unit_of(d["target"]), "meaning": d["target"].get("meaning", ""),
                                    "role": "target"}
    if spec.param:
        symbols[spec.param] = {"unit": "1", "meaning": "parameter", "range": d["exact"]["range"]}
    return symbols


def from_spec(spec, n_points: int = 20, seconds: float = 60.0) -> dict:
    """The pure form of a library spec's exact definition. seconds: the limit on proving one test value."""
    from .spec import CONSTANTS, constant_values
    if spec.kind != "formula":
        return from_math_spec(spec, n_points)
    d = spec.data
    symbols = symbols_of(spec)
    ex = d["exact"]
    src = {"target": ex["target"], "inputs": ex["inputs"]} if spec.param else ex["expression"]
    target_sym = d["target"]["name"]
    defs = {k: v for k, v in symbols.items() if k != target_sym}
    pts = spec.points(n_points)
    vals = constant_values(140)
    pure = build(src, defs, list(spec.constants), spec.param, points=pts,
                 env={c: vals[c] for c in spec.constants}, target_name=target_sym, seconds=seconds)
    pure["target"] = {"name": target_sym, **symbols[target_sym]}
    pure["constant_values"] = {c: CONSTANTS[c][0] for c in spec.constants}
    return pure


def law_text(expression: str) -> str:
    """A referee law (Python/SymPy syntax) in Nullius's exact language."""
    s = re.sub(r"\bzeta(\d+)\b", r"zeta(\1)", expression)
    return re.sub(r"\bbesselk([01])\(", r"besselk(\1, ", s)


def from_law(expression: str, inputs: dict, constants: list[str], params: dict | None = None,
             points: list[dict] | None = None, target_name: str | None = None, seconds: float = 60.0) -> dict:
    """The pure form of a judged formula (a ledger record): inputs {name: {"unit":...}}; params are its fitted
    constants, which are symbols of the formula."""
    from .spec import constant_values
    symbols = dict(inputs)
    symbols.update({p: {"unit": v.get("unit", "1"), "meaning": "fitted constant"} for p, v in (params or {}).items()})
    vals = constant_values(140)
    return build(law_text(expression), symbols, constants, kind="closed form", points=points,
                 env={c: vals[c] for c in constants}, target_name=target_name, seconds=seconds)


def record_points(spec, definition: dict, n: int = 20) -> list[dict]:
    """The inputs at which a formula on record is compared with the exact definition: an exact decimal for every
    declared input. For a parametric definition the input that the parameter gives is itself a short decimal (the
    parameter is then the root of an equation: see exact_at)."""
    pts = spec.points(n)
    if not spec.param:
        return [{i["name"]: p[i["name"]] for i in spec.inputs} for p in pts]
    (dep,), y = _one_dependent(spec), spec.param
    out, ys = [], [p[y] for p in pts]
    for p in pts:
        def given(v):
            with mp.workdps(60):
                return testvalues.from_mpf(spec.value({**p, y: v}, 40)[0][dep])
        near = min((z for z in ys if z != p[y]), key=lambda z: abs(z - p[y]))      # towards the next point: inside
        lo, hi = sorted((given(p[y]), given(p[y] + (near - p[y]) / 50)))
        x = testvalues._nearest((lo + hi) / 2, (hi - lo) / 2, lo, hi, None)
        out.append({i["name"]: x if i["name"] == dep else p[i["name"]] for i in spec.inputs})
    return out


def _one_dependent(spec) -> list[str]:
    if len(spec.dependent) != 1:
        raise PureError("a formula on record of a definition that gives more than one input through its parameter")
    return list(spec.dependent)


def exact_at(spec, definition: dict, at: dict, start: Fraction | None = None) -> tuple[dict, dict, dict]:
    """(tree, values, derived trees) from which the exact definition's value at the declared inputs `at` is found. For
    a parametric definition the parameter is the root of input(parameter)/input - 1 = 0, searched from `start`, or,
    where none is given, from between the two values of the parameter's grid that the input lies between."""
    if not spec.param:
        return definition, dict(at), {}
    (dep,), y = _one_dependent(spec), spec.param
    if start is None:
        def off(v):
            with mp.workdps(30):
                got = spec.value({**{k: q for k, q in at.items() if k != dep}, y: v}, 15)[0][dep]
                return testvalues.from_mpf(got) / at[dep] - 1
        ys = [X.as_fraction(p[y]) for p in spec.grid(24)]
        gaps = [off(v) for v in ys]
        i = next((i for i in range(len(ys) - 1) if gaps[i] * gaps[i + 1] <= 0), None)
        if i is None:
            start = min(zip(gaps, ys), key=lambda g: abs(g[0]))[1]
        else:
            lo, hi, g = ys[i], ys[i + 1], gaps[i]
            for _ in range(8):
                mid = (lo + hi) / 2 if lo * hi <= 0 or hi < 4 * lo else X.as_fraction(math.sqrt(lo * hi))
                h = off(mid)
                lo, hi, g = (lo, mid, g) if g * h <= 0 else (mid, hi, h)
            start = (lo + hi) / 2
    start = testvalues.number(testvalues.rounded(start, 10))
    tree = substitute(definition["inputs"][dep], y, {"sym": "_b999"})
    eq = {"op": "+", "args": [{"num": "-1"}, {"op": "*", "args": [
        {"op": "^", "args": [_number(at[dep]), {"num": "-1"}]}, tree]}]}
    return definition["target"], dict(at), {y: {"fn": "root", "var": "_b999", "args": [eq, _number(start)]}}


def _number(q: Fraction) -> dict:
    return {"num": str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"}


def library_entry(sp_, recs: list[dict], seconds: float = 60.0) -> dict:
    """The library's file for one spec: the pure form of its definition, and of every formula on record for it
    (recs: ledger records), with the exact value at each of its test points."""
    from .spec import CONSTANTS
    if sp_.kind != "formula":
        # an entry of mathematics or statistics: its statement's pure form, and its status as validate() words
        # it ("proven", "checked at N points ...", "refuted"): the wording the library shows
        result = sp_.validate()
        entry = {"id": sp_.id, "kind": sp_.kind, "statement": from_spec(sp_), "status": result["status"],
                 "validated": result["passed"], "formulas_on_record": []}
        entry["all_checks_passed"] = all(c["passed"] for c in entry["statement"]["checks"])
        return entry
    entry = {"id": sp_.id, "exact_definition": from_spec(sp_, seconds=seconds), "formulas_on_record": []}
    definition = entry["exact_definition"]["definition"]
    inputs = {i["name"]: {k: i[k] for k in ("unit", "meaning") if k in i} for i in sp_.inputs}
    pts = record_points(sp_, definition) if recs else []
    starts = [p[sp_.param] for p in sp_.points(20)] if recs and sp_.param else [None] * len(pts)
    names, found = {sp_.param} if sp_.param else set(), {}

    def exact(p, start):
        """The exact definition's value at the inputs p (the same for every formula that is tested there)."""
        key = tuple(sorted((k, str(q)) for k, q in p.items()))
        if key not in found:
            tree, at, derived = exact_at(sp_, definition, p, start)
            found[key] = testvalues.known(tree, testvalues.expression(tree, inputs, sp_.constants, names), at,
                                          sp_.constants, (derived, {k: testvalues.expression(t, inputs, sp_.constants, names)
                                                                    for k, t in derived.items()}) if derived else None, seconds)
        return found[key]
    for r in recs:
        txt = law_text(r["expression"])
        used = X.free_names(X.parse(txt, set(inputs) | set(CONSTANTS) | set(r.get("params") or {})))
        consts = sorted(used & set(CONSTANTS) - set(inputs))
        fitted = {k: X.as_fraction(float(v[0])) for k, v in (r.get("fitted") or {}).items()}
        pf = from_law(r["expression"], inputs, consts, r.get("params"), points=[{**p, **fitted} for p in pts],
                      target_name=sp_.data["target"]["name"], seconds=seconds)
        worst = 0.0
        for tv, p, start in zip(pf["test_values"], pts, starts):
            # at the inputs the formula was given: a fitted constant may stand for an input (blackbody: T)
            y = exact({k: fitted.get(k, q) for k, q in p.items()}, start)
            worst = worse(worst, testvalues.relative(testvalues.quantity(tv["value"]), testvalues.quantity(y["value"])))
            tv["exact"] = y["value"]
            tv["exact_known"] = {k: v for k, v in y.items() if k != "value"}
        pf["record"] = {"id": r["id"], "name": r["name"], "fingerprint": r["fingerprint"]}
        pf["largest_error_at_test_points"] = pf["largest_error_at_test_values"] = worst
        entry["formulas_on_record"].append(pf)
    entry["formulas_on_record"].sort(key=lambda p: p["largest_error_at_test_points"])
    entry["all_checks_passed"] = all(c["passed"] for c in entry["exact_definition"]["checks"]) and all(
        c["passed"] for p in entry["formulas_on_record"] for c in p["checks"])
    return entry


def on_record(ledger_dir, sid: str) -> list[dict]:
    """The ledger's records for a problem that a library entry shows: those that survived, one for each record id."""
    from pathlib import Path
    from . import ledger as L
    recs = {}
    if ledger_dir and (Path(ledger_dir) / "ledger" / sid).exists():
        for r in L.read(Path(ledger_dir), sid):
            if r.get("survived"):
                recs[r["fingerprint"]] = r
        # one formula per record id: a later record with the same id replaces the earlier wording, and a
        # replaced wording is never "on record" (else it could be proven and shown for the formula that
        # replaced it)
        latest = {}
        for r in recs.values():
            if r["id"] not in latest or str(r.get("time", "")) > str(latest[r["id"]].get("time", "")):
                latest[r["id"]] = r
        recs = {r["fingerprint"]: r for r in latest.values()}
    return list(recs.values())


def for_library(specs_dir, ledger_dir, out_dir, log=print) -> dict:
    """Write the pure form of every spec's exact definition, and of every formula in the ledger that passed for that
    problem (with the exact value and the formula's value at every test point), to out_dir/<id>.json."""
    from pathlib import Path
    from .spec import load_dir
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done, failed = 0, []
    for sid, sp_ in sorted(load_dir(specs_dir).items()):
        try:
            entry = library_entry(sp_, on_record(ledger_dir, sid))
            (out_dir / f"{sid}.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n")
            done += 1
            log(f"  {sid}: {'all checks passed' if entry['all_checks_passed'] else 'A CHECK FAILED'}" + (
                f"; {entry['status']['level']}" if "status" in entry else
                f", {len(entry['formulas_on_record'])} formula(s) on record"))
        except Exception as exc:  # noqa: BLE001 - recorded; the entry is not written
            failed.append(f"{sid}: {type(exc).__name__}: {str(exc)[:200]}")
            log(f"  {sid}: FAILED: {failed[-1]}")
    return {"written": done, "failed": failed}


# ---------------------------------------------------------------------------------------------- read-back
# LaTeX and MathML are read back into the exact language and must give the identical master tree, so every
# generated form is checked, not just printed. The readers know exactly the notation this module prints.

def _latex_tokens(s: str) -> list[str]:
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            out.append(" ")
            while i < len(s) and s[i].isspace():
                i += 1
            continue
        if c == "\\":
            j = i + 1
            while j < len(s) and s[j].isalpha():
                j += 1
            if j == i + 1:                                 # \, \; and the like
                j += 1
            out.append(s[i:j])
            i = j
            continue
        if c.isdigit() or (c == "." and i + 1 < len(s) and s[i + 1].isdigit()):
            j = i
            while j < len(s) and (s[j].isdigit() or s[j] == "."):
                j += 1
            if j < len(s) and s[j] in "eE" and j + 1 < len(s) and (s[j + 1].isdigit() or s[j + 1] in "+-"):
                j += 2
                while j < len(s) and s[j].isdigit():
                    j += 1
            out.append(s[i:j])
            i = j
            continue
        out.append(c)
        i += 1
    return out


class _LatexReader:
    FUN = {"\\ln": "log", "\\sin": "sin", "\\cos": "cos", "\\tan": "tan", "\\sinh": "sinh", "\\cosh": "cosh",
           "\\tanh": "tanh", "\\zeta": "zeta", "\\Gamma": "gamma"}

    def __init__(self, s, names):
        self.t = [x for x in _latex_tokens(s)]
        self.i = 0
        self.syms = sorted(((_latex_tokens(_latex_sym(n)), n) for n in names), key=lambda x: -len(x[0]))

    def peek(self, k=0):
        j, n = self.i, 0
        while j < len(self.t):
            if self.t[j] != " ":
                if n == k:
                    return self.t[j]
                n += 1
            j += 1
        return None

    def skip(self):
        while self.i < len(self.t) and self.t[self.i] == " ":
            self.i += 1

    def take(self, want=None):
        self.skip()
        if self.i >= len(self.t):
            raise PureError("LaTeX ended early")
        tok = self.t[self.i]
        if want is not None and tok != want:
            raise PureError(f"LaTeX: expected {want!r}, found {tok!r}")
        self.i += 1
        return tok

    def raw(self) -> str:
        """The text inside {...}, unparsed: a name."""
        self.take("{")
        out = ""
        while self.peek() != "}":
            out += self.take()
        self.take("}")
        return out

    def group(self):
        self.take("{")
        e = self.expr()
        self.take("}")
        return e

    def expr(self):
        out = ""
        self.skip()
        if self.peek() == "-":
            self.take()
            out = f"-({self.term()})"
        else:
            out = f"({self.term()})"
        while self.peek() in ("+", "-"):
            op = self.take()
            out += f" {op} ({self.term()})"
        return out

    def term(self):
        parts = [self.factor()]
        while True:
            p = self.peek()
            if p is None or p in ("+", "-", "}", "\\right", "=", ",", "\\,", "\\approx"):
                break
            parts.append(self.factor())
        return "*".join(f"({x})" for x in parts)

    def factor(self):
        base = self.atom()
        while self.peek() == "!":
            self.take()
            base = f"factorial({base})"
        if self.peek() == "^":
            self.take()
            base = f"({base})^({self.group()})"
        return base

    def match_symbol(self):
        self.skip()
        for toks, name in self.syms:
            k, j = 0, self.i
            ok = True
            for tk in toks:
                while j < len(self.t) and self.t[j] == " " and tk != " ":
                    j += 1
                if j >= len(self.t) or self.t[j] != tk:
                    ok = False
                    break
                j += 1
            if ok and toks:
                self.i = j
                return name
        return None

    def bound(self):
        self.take("u")
        self.take("_")
        return "_b" + self.group().strip("()")

    def atom(self):
        p = self.peek()
        if p == "\\frac":
            self.take()
            a = self.group()
            b = self.group()
            return f"({a})/({b})"
        if p == "\\sqrt":
            self.take()
            return f"sqrt({self.group()})"
        if p == "\\left":
            self.take()
            d = self.take()
            e = self.expr()
            self.take("\\right")
            self.take({"(": ")", "|": "|", "[": "]", "\\lfloor": "\\rfloor", "\\lceil": "\\rceil"}[d])
            return {"|": f"abs({e})", "\\lfloor": f"floor({e})", "\\lceil": f"ceil({e})"}.get(d, f"({e})")
        if p == "\\binom":
            self.take()
            a = self.group()
            b = self.group()
            return f"binomial({a}, {b})"
        if p == "\\mathrm" and self.peek(1) == "{" and self.peek(2) == "B" and self.peek(3) == "}" \
                and self.peek(4) == "\\left":
            for _ in range(4):
                self.take()
            self.take("\\left")
            self.take("(")
            a = self.expr()
            self.take(",")
            b = self.expr()
            self.take("\\right")
            self.take(")")
            return f"beta({a}, {b})"
        if p == "{":
            return f"({self.group()})"
        if p == "\\mathrm" and self.peek(1) == "{" and self.peek(2) == "e" and self.peek(3) == "}":
            for _ in range(4):
                self.take()
            if self.peek() == "^":
                self.take()
                return f"exp({self.group()})"
            return "E"
        if p == "\\mathcal":
            self.take()
            self.raw()                                      # F
            self.take("_")
            j = self.group()
            self.take("\\left")
            self.take("(")
            x = self.expr()
            self.take("\\right")
            self.take(")")
            return f"fermi({j}, {x})"
        if p == "\\operatorname":
            self.take()
            name = self.raw()
            if name == "root":
                self.take("_")
                self.take("{")
                v = self.bound()
                self.take("\\approx")
                x0 = self.expr()
                self.take("}")
                self.take("\\left")
                self.take("[")
                body = self.expr()
                self.take("=")
                self.take("0")
                self.take("\\right")
                self.take("]")
                return f"root({body}, {v}, {x0})"
            sub = None
            if self.peek() == "_":
                self.take()
                sub = self.group()
            self.take("\\left")
            self.take("(")
            args = [self.expr()]
            while self.peek() == ",":
                self.take()
                args.append(self.expr())
            self.take("\\right")
            self.take(")")
            fn = {"K": "besselk", "I": "besseli", "J": "besselj", "Y": "bessely", "Li": "polylog"}.get(name, name)
            return f"{fn}({', '.join(([sub] if sub else []) + args)})"
        if p in self.FUN and self.peek(1) == "\\left":
            self.take()
            self.take("\\left")
            self.take("(")
            x = self.expr()
            self.take("\\right")
            self.take(")")
            return f"{self.FUN[p]}({x})"
        if p == "\\int":
            self.take()
            self.take("_")
            lo = self.group()
            self.take("^")
            hi = self.group()
            body = self.expr()
            self.take("\\,")
            self.take("d")
            v = self.bound()
            return f"integral({body}, {v}, {lo}, {hi})"
        if p in ("\\sum", "\\prod"):
            self.take()
            self.take("_")
            self.take("{")
            v = self.bound()
            self.take("=")
            lo = self.expr()
            self.take("}")
            self.take("^")
            hi = self.group()
            self.take("\\left")
            self.take("[")
            body = self.expr()
            self.take("\\right")
            self.take("]")
            return f"{'nsum' if p == chr(92) + 'sum' else 'nprod'}({body}, {v}, {lo}, {hi})"
        if p == "\\pi":
            self.take()
            return "pi"
        if p == "\\gamma":
            self.take()
            return "euler_gamma"
        if p == "\\infty":
            self.take()
            return "oo"
        if p == "u" and self.peek(1) == "_":
            return self.bound()
        name = self.match_symbol()
        if name:
            return name
        tok = self.take()
        if tok[0].isdigit() or tok[0] == ".":
            return tok
        raise PureError(f"LaTeX: cannot read {tok!r}")


def latex_read(s: str, names) -> str:
    r = _LatexReader(s, names)
    out = r.expr()
    r.skip()
    if r.i != len(r.t):
        raise PureError(f"LaTeX: unread text {''.join(r.t[r.i:])[:40]!r}")
    return out


def mathml_read(s: str, names) -> str:
    """Presentation MathML as printed by mathml(), read back into the exact language."""
    import html as _html
    import xml.etree.ElementTree as ET
    root = ET.fromstring(_html.unescape(s))
    symbol_of = {}
    for n in names:
        base, _, sub = n.partition("_")
        shown = _html.unescape(f"&{base};") if base in GREEK else base
        symbol_of[(shown, sub)] = n

    def mi_text(e):
        t = (e.text or "").replace("\u0000", "")
        return t

    def sym(e):
        if e.tag == "mi":
            t = mi_text(e)
            return symbol_of.get((t, ""), {"π": "pi", "γ": "euler_gamma", "∞": "oo"}.get(t, t))
        if e.tag == "msub":
            b, sb = e[0], e[1]
            if b.tag == "mi" and mi_text(b) == "u" and sb.tag == "mn":
                return "_b" + sb.text
            return symbol_of.get((mi_text(b), mi_text(sb)), f"{mi_text(b)}_{mi_text(sb)}")
        raise PureError(f"MathML: not a symbol: {e.tag}")

    def is_mo(e, ch):
        return e.tag == "mo" and (e.text or "") == ch

    def seq(items):
        """A row's children: terms separated by + and -, factors by invisible times or juxtaposition."""
        items = [x for x in items if not is_mo(x, "⁢")]
        out, i, sign = [], 0, "+"
        cur = []
        while i < len(items):
            x = items[i]
            if x.tag == "mo" and x.text in ("+", "−") and cur:
                out.append((sign, cur))
                sign, cur = ("+" if x.text == "+" else "-"), []
            elif x.tag == "mo" and x.text == "−" and not cur and not out:
                sign = "-"
            elif is_mo(x, "("):
                depth, j = 1, i + 1
                while depth:
                    depth += 1 if is_mo(items[j], "(") else -1 if is_mo(items[j], ")") else 0
                    j += 1
                inner = items[i + 1:j - 1]
                if cur and cur[-1][0] == "fn":
                    args, part = [], []
                    for y in inner[0] if len(inner) == 1 and inner[0].tag == "mrow" else inner:
                        if is_mo(y, ","):
                            args.append(seq(part))
                            part = []
                        else:
                            part.append(y)
                    args.append(seq(part))
                    cur[-1] = ("v", f"{cur[-1][1]}({', '.join(args)})")
                else:
                    cur.append(("v", f"({seq(inner)})"))
                i = j
                continue
            elif cur and cur[-1][0] == "fn" and x.tag == "mrow" and len(x) and is_mo(x[0], "(") and is_mo(x[-1], ")"):
                inner = list(x)[1:-1]
                if len(inner) == 1 and inner[0].tag == "mrow":
                    inner = list(inner[0])
                args, part = [], []
                for y in inner:
                    if is_mo(y, ","):
                        args.append(seq(part))
                        part = []
                    else:
                        part.append(y)
                args.append(seq(part))
                head = cur[-1][1]
                cur[-1] = ("v", f"{head}{', '.join(args)})" if head.endswith(", ") else f"{head}({', '.join(args)})")
                i += 1
                continue
            elif is_mo(x, "!"):
                cur[-1] = ("v", f"factorial({cur[-1][1]})")
            elif x.tag == "mo" and x.text in ("⌊", "⌈"):
                close, depth, j = {"⌊": "⌋", "⌈": "⌉"}[x.text], 1, i + 1
                while depth:
                    depth += 1 if is_mo(items[j], x.text) else -1 if is_mo(items[j], close) else 0
                    j += 1
                cur.append(("v", f"{'floor' if x.text == '⌊' else 'ceil'}({seq(items[i + 1:j - 1])})"))
                i = j
                continue
            elif is_mo(x, "|"):
                j = i + 1
                while not is_mo(items[j], "|"):
                    j += 1
                cur.append(("v", f"abs({seq(items[i + 1:j])})"))
                i = j + 1
                continue
            elif x.tag == "msubsup" and is_mo(x[0], "∫"):
                j = i + 1
                while not is_mo(items[j], "d"):
                    j += 1
                v = sym(items[j + 1])
                cur.append(("v", f"integral({seq(items[i + 1:j])}, {v}, {node(x[1])}, {node(x[2])})"))
                i = j + 2
                continue
            elif x.tag == "munderover" and (is_mo(x[0], "∑") or is_mo(x[0], "∏")):
                under = list(x[1])
                v, lo = sym(under[0]), seq(under[2:])
                cur.append(("v", f"{'nsum' if is_mo(x[0], '∑') else 'nprod'}({node(items[i + 1])}, {v}, {lo}, "
                                 f"{node(x[2])})"))
                i += 2
                continue
            else:
                cur.append(classify(x))
            i += 1
        if cur:
            out.append((sign, cur))
        text = ""
        for sg, fac in out:
            prod = "*".join(f"({v})" for kind, v in fac)
            text += (" - " if sg == "-" else (" + " if text else "")) + f"({prod})" if text or sg == "+" else f"-({prod})"
        return text or "0"

    def classify(e):
        if e.tag == "mi" and e.get("mathvariant") == "normal":
            t = mi_text(e)
            if t == "e":
                return ("v", "E")
            return ("fn", {"ln": "log", "ζ": "zeta", "Γ": "gamma", "Li": "polylog"}.get(t, t))
        if e.tag == "msub" and e[0].tag == "mi" and e[0].get("mathvariant") in ("script", "normal") and \
                not (mi_text(e[0]) == "u" and e[1].tag == "mn"):
            fn = {"F": "fermi", "K": "besselk", "I": "besseli", "J": "besselj", "Y": "bessely"}[mi_text(e[0])]
            return ("fn", f"{fn}({node(e[1])}, ")                 # the argument follows in parentheses
        if e.tag in ("mi", "msub"):
            return ("v", sym(e))
        return ("v", node(e))

    def node(e):
        tag = e.tag
        if tag in ("mrow", "math"):
            kids = list(e)
            if len(kids) >= 2 and is_mo(kids[1], "=") and tag == "math":
                kids = kids[2:]
            if tag == "math" and len(kids) == 1 and kids[0].tag == "mrow":
                inner = list(kids[0])
                if len(inner) >= 2 and is_mo(inner[1], "="):
                    return seq(inner[2:])
            return seq(kids)
        if tag == "mn":
            return e.text
        if tag in ("mi", "msub"):
            k = classify(e)
            if k[0] == "fn":
                raise PureError("MathML: a function without its argument")
            return k[1]
        if tag == "mfrac" and e.get("linethickness") == "0":
            return f"binomial({node(e[0])}, {node(e[1])})"
        if tag == "mfrac":
            return f"({node(e[0])})/({node(e[1])})"
        if tag == "msqrt":
            return f"sqrt({seq(list(e))})"
        if tag == "msup":
            if e[0].tag == "mi" and e[0].get("mathvariant") == "normal" and mi_text(e[0]) == "e":
                return f"exp({node(e[1])})"
            return f"({node(e[0])})^({node(e[1])})"
        raise PureError(f"MathML: cannot read <{tag}>")

    return node(root)
