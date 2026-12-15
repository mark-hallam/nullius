"""Test values: exact inputs, and a formula's value there with a statement of how it is known.

Every pure form carries test values, so that any copy of the formula, in any program, can be checked against it. One:

    {"at": {"Theta": "450", "T": "77.4"},          the inputs: exact decimals, as text. "77.4" is 774/10, not the
                                                    float64 number nearest to it; a count is a whole number
     "value": "0.0155501615245535838653398239676", the value at exactly those inputs, to `digits` significant digits
     "digits": 30,                                  (trailing zeros are not written: "0.5" with digits 30 is 0.500...)
     "certainty": "proven",
     "lower": "...", "upper": "..."}                the true value lies between these two decimals

certainty says how the value is known:
  "proven"    every step was ball arithmetic (nullius.balls): the true value is enclosed between `lower` and `upper`,
              and every number between them rounds to `value` at `digits` digits (a half to the even digit).
  "computed"  two separate computations (other working precision; for integrals other pieces and another rule, for sums
              and roots another method) round to the same `value` at `digits` digits, and at no more. No bounds are
              given.
A parametric form also has "inputs" (the quantities its parameter gives, as text) with "inputs_known", the same four
facts for each; a formula on record has "exact", the exact definition's value at the same inputs, with "exact_known".

The shape before 0.20 ({"at", "value"} with no certainty) is still read: old() tells the two apart, and
check_values() judges each as what it is. An old value is the value at the float64 number each printed input rounds to.
"""
from __future__ import annotations

import decimal
import logging
import math
import re
from decimal import Decimal
from fractions import Fraction

import mpmath as mp
import sympy as sp

from . import exactlang as X

DIGITS = 30                        # what every value aims for
SECONDS = 60.0                     # for one proof
VERSION = 2                        # the shape described above ("test_values_version" of a pure form)
_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,15})?")
_PHONE = re.compile(r"(?<!\d)04\d{8}(?!\d)")         # a run of digits that reads as a telephone number


class ValueProblem(ValueError):
    """A test value that is malformed, or cannot be computed."""


def available() -> bool:
    """Whether values can be proven here (python-flint is installed)."""
    try:
        import flint  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------------------------- decimals
# Inputs are fractions. Values are Decimals: a formula's value may be 1e-65686426726, which no fraction can hold.
CTX = decimal.Context(prec=120, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN, rounding=decimal.ROUND_HALF_EVEN,
                      traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow])


def number(text) -> Fraction:
    """The exact fraction an input's decimal names (or a fraction "p/q", in an entry of mathematics)."""
    s = str(text).strip()
    if "/" in s and re.fullmatch(r"[+-]?\d+/0*[1-9]\d*", s):
        return Fraction(s)
    d = quantity(text)
    if d and abs(d.adjusted()) > 1000:
        raise ValueProblem(f"not an input: {s[:40]!r}")
    return Fraction(d)


def quantity(text) -> Decimal:
    """The exact decimal a value's text names."""
    if not isinstance(text, str) or len(text) > 400 or not _DECIMAL.fullmatch(text.strip()):
        raise ValueProblem(f"not a decimal: {str(text)[:40]!r}")
    return Decimal(text.strip())


def _plain(n: int, e: int) -> str:
    """n * 10^e written out when it is of ordinary size, with an exponent otherwise; trailing zeros dropped."""
    if n == 0:
        return "0"
    while n % 10 == 0:
        n, e = n // 10, e + 1
    sign, d = ("-" if n < 0 else ""), str(abs(n))
    lead = len(d) - 1 + e
    sci = sign + d[0] + ("." + d[1:] if len(d) > 1 else "") + f"e{lead}"
    if not -5 <= lead <= 20:
        return sci
    if e >= 0:
        out = d + "0" * e
    elif lead >= 0:
        out = d[:lead + 1] + "." + d[lead + 1:]
    else:
        out = "0." + "0" * (-lead - 1) + d
    return sci if _PHONE.search(out) else sign + out


def text(q) -> str:
    """An exact decimal (a Decimal, or a fraction that is one) as text. ValueProblem if the fraction is not a decimal."""
    if isinstance(q, Decimal):
        sign, digits, e = q.as_tuple()
        return _plain((-1 if sign else 1) * int("".join(map(str, digits)) or "0"), e)
    d, twos, fives = q.denominator, 0, 0
    while d % 2 == 0:
        d, twos = d // 2, twos + 1
    while d % 5 == 0:
        d, fives = d // 5, fives + 1
    if d != 1:
        raise ValueProblem(f"{q} is not a decimal")
    e = max(twos, fives)
    return _plain(int(q * Fraction(10) ** e), -e)


def rounded(q, digits: int) -> str:
    """A Decimal or a fraction to `digits` significant digits, a half to the even digit."""
    if not q:
        return "0"
    if isinstance(q, Decimal):
        return text(decimal.Context(prec=digits, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN,
                                    rounding=decimal.ROUND_HALF_EVEN).plus(q))
    e = len(str(abs(q.numerator))) - len(str(q.denominator)) - digits
    for _ in range(4):
        n = round(q / Fraction(10) ** e)
        size = len(str(abs(n)))
        if size == digits or abs(n) == 10 ** digits:
            return _plain(n, e)
        e += size - digits
    raise ArithmeticError("rounding did not settle")


def from_mpf(x) -> Fraction:
    """The exact value of an mpmath number, every digit it holds (mp.mpf(x) would round it to the precision in force)."""
    if not mp.isfinite(x) or abs(mp.mag(x) if x else 0) > 20000:
        raise ValueProblem("the number is not finite, or far too large or small for an input")
    sign, man, exp, _ = x._mpf_
    q = Fraction(int(man)) * Fraction(2) ** exp
    return -q if sign else q


def to_decimal(x) -> Decimal:
    """An mpmath number as a Decimal, to 60 digits."""
    if not mp.isfinite(x):
        raise ValueProblem("the value is not finite")
    with mp.workdps(70):
        return Decimal(mp.nstr(x, 60, strip_zeros=False).replace(" ", ""))


def relative(a: Decimal, b: Decimal) -> Decimal:
    """|a - b| / |b|."""
    return CTX.divide(CTX.abs(CTX.subtract(a, b)), CTX.abs(b))


def to_mpf(q: Fraction):
    return mp.mpf(q.numerator) / q.denominator


# ---------------------------------------------------------------------------------------------- the test points
def _nearest(x: Fraction, room: Fraction, lo, hi, step) -> Fraction:
    """The shortest decimal within `room` of x and inside [lo, hi] (a multiple of `step`, where there is one)."""
    if step is not None:                                     # a count: the grid gives whole ones (Spec.grid)
        if abs(x) > 10 ** 6:                                 # a large one: a short one nearby
            short = _nearest(x, room, lo, hi, None)
            return short if (short / step).denominator == 1 else x
        return x
    if not x:
        return x
    for d in range(1, 18):
        q = number(rounded(x, d))
        if abs(q - x) <= room and (lo is None or q >= lo) and (hi is None or q <= hi):
            return q
    return x


def points(spec, n: int = 20) -> list[dict]:
    """The test points of a spec's exact definition: the points of its grid, each input an exact decimal (as a
    Fraction). An input inside its range is moved to the shortest decimal close by (within a fiftieth of the distance
    to the next value that input takes), the ends of a range stay what the spec states, and a count is a whole number
    (see Spec.counts). Where a closed form is 0 at the point (two simple ratios that are equal, or an end of a range), one
    input is moved a little: a value of 0 checks nothing. A point met before (few whole numbers fit some ranges) takes other values of the other inputs
    from the same grid, and is left out when none are left."""
    grid = [{k: X.as_fraction(v) for k, v in p.items()} for p in spec.grid(n)]
    steps = dict(getattr(spec, "counts", {}) or {})
    ranges = {i["name"]: i.get("range") for i in spec.inputs}
    if spec.param:
        ranges[spec.param] = spec.data["exact"]["range"]
    out, rooms = [dict(p) for p in grid], {}
    for k in grid[0]:
        seen = sorted({p[k] for p in grid})
        ends = [None if isinstance(v, str) and "oo" in v else X.as_fraction(v) for v in ranges.get(k) or ()] or [None, None]
        moved = {}
        for i, x in enumerate(seen):
            gaps = [abs(x - y) for y in seen[max(0, i - 1):i + 2] if y != x]
            room = rooms[k, x] = min(gaps) / 50 if gaps else abs(x) / 1000
            step = steps.get(k)
            if step is None and x in ends:
                moved[x] = x
            else:
                moved[x] = _nearest(x, room, ends[0], ends[1], step)
        for p in out:
            p[k] = moved[p[k]]
    final, main = [], next(iter(grid[0]))
    for j, (p, q) in enumerate(zip(out, grid)):
        if p in final and len(p) > 2:
            for s in range(1, n):
                r = {k: v if k == main else out[(j + s * i) % len(out)][k] for i, (k, v) in enumerate(p.items())}
                if r not in final:
                    p = r
                    break
        if spec.domain is not None and spec.domain.why_not({k: v for k, v in p.items() if k != spec.param}) is not None:
            p = {k: Fraction(str(float(v))) if v.denominator != 1 else v for k, v in q.items()}
        if spec.closed and _vanishes(spec, p):
            p = _moved(spec, p, q, rooms, steps, ranges) or p
        if p not in final:
            final.append(p)
    return final


def _moved(spec, p: dict, grid_point: dict, rooms: dict, steps: dict, ranges: dict) -> dict | None:
    """The point with one input moved, inside its range, to where a closed form is not 0."""
    for k, x in grid_point.items():
        lo, hi = ([None if isinstance(v, str) and "oo" in v else X.as_fraction(v) for v in ranges.get(k) or ()] + [None, None])[:2]
        for way in (1, -1) if k not in steps else ():
            v = _nearest(x + way * rooms[k, x], rooms[k, x] / 3, lo, hi, None)
            r = {**p, k: v}
            if (lo is None or v >= lo) and (hi is None or v <= hi) and not _vanishes(spec, r) and (
                    spec.domain is None or spec.domain.why_not({n: y for n, y in r.items() if n != spec.param}) is None):
                return r
    return None


def _vanishes(spec, p: dict) -> bool:
    """Whether a closed form has no value at p, or is 0 there, or only what rounding leaves of 0: that moves with the
    digits, and a value that is truly small does not."""
    try:
        a, b = (spec.value(p, d)[1] for d in (25, 45))
        return not mp.isfinite(a) or not a or abs(a - b) > abs(a) / 2
    except Exception:  # noqa: BLE001 - no value here
        return True


# ---------------------------------------------------------------------------------------------- one value
def constant_tree(name: str) -> dict:
    """A physical constant of a spec (nullius.spec.CONSTANTS) as an exact tree: decimals by definition, and pi."""
    if name not in _CONSTANTS:
        from .pure import _free, _tree_of, substitute
        from .spec import CONSTANTS
        t = _tree_of(CONSTANTS[name][0], set(CONSTANTS))[0]
        for other in _free(t):
            t = substitute(t, other, constant_tree(other))
        _CONSTANTS[name] = t
    return _CONSTANTS[name]


_CONSTANTS: dict = {}


def _entry(value: str, digits: int, certainty: str, lo: Decimal | None = None, hi: Decimal | None = None) -> dict:
    out = {"value": value, "digits": digits, "certainty": certainty}
    if certainty == "proven":
        out.update(lower=text(lo), upper=text(hi))
    return out


def proven(tree: dict, at: dict, constants, derived: dict | None = None, seconds: float = SECONDS,
           digits: int = DIGITS) -> dict:
    """The tree's value at the exact inputs `at`, proven to `digits` digits, or NotProvable with the reason."""
    from .balls import enclose
    lo, hi, digits = enclose(tree, at, {c: constant_tree(c) for c in constants}, digits, seconds, derived)
    a, b = rounded(lo, digits), rounded(hi, digits)
    if a != b:
        raise ArithmeticError("the enclosure does not settle the digits")
    return _entry(a, digits, "proven", lo, hi)


def computed(expr: sp.Expr, at: dict, constants, derived: dict | None = None, digits: int = DIGITS) -> dict:
    """The value on which two separate computations agree, cut to the digits on which they do. expr, derived: trees of
    the exact language (nullius.exactlang)."""
    a, b = (_compute(expr, at, constants, derived, digits, way) for way in (0, 1))
    return agreed(a, b, digits)


def agreed(a: Decimal, b: Decimal, digits: int = DIGITS) -> dict:
    """What two computed values have in common: b to the digits on which a rounds to the same decimal."""
    if a == b == 0:
        return _entry("0", digits, "computed")
    if not a or not b:
        raise ValueProblem("two computations do not agree on a single digit")
    n = _digits(relative(a, b), digits)
    while n > 0 and rounded(a, n) != rounded(b, n):
        n -= 1
    if n < 1:
        raise ValueProblem("two computations do not agree on a single digit")
    return _entry(rounded(b, n), n, "computed")


def _digits(gap: Decimal, most: int) -> int:
    """To how many digits a relative difference leaves two numbers alike: the largest n with 2 gap <= 10^-n."""
    if not gap:
        return most
    return max(0, min(most, math.floor(-CTX.log10(2 * gap))))


def digits_in_common(x, v: dict) -> int:
    """To how many digits a computed number (mpmath) gives a stated value: DIGITS where it gives all that are stated."""
    if not mp.isfinite(x):
        return 0
    a, b = to_decimal(x), quantity(v["value"])
    if quantity(rounded(a, v["digits"])) == b or (not b and abs(a) < Decimal("1e-45")):
        return DIGITS
    if not a or not b:
        return 0
    got = _digits(relative(a, b), DIGITS)
    return DIGITS if got >= v["digits"] - 1 else got


def _compute(expr, at, constants, derived, digits, way: int) -> Decimal:
    from .spec import constant_values
    work = digits + (12 if way == 0 else 27)
    vals = constant_values(work + 30)
    with mp.workdps(work + 30):
        env = {**{c: vals[c] for c in constants}, **at}
    with X.method(_quad(way), _sum(way), _root(way)):
        for k, e in (derived or {}).items():
            env[k] = X.evaluate(e, env, work)
        return to_decimal(X.evaluate(expr, env, work))


# ---- the two ways of computing: they share the integrand and nothing else
def _quad(way: int):
    rule = "tanh-sinh" if way == 0 else "gauss-legendre"
    cut = mp.mpf(1) / 2 if way == 0 else mp.mpf(5) / 13          # where a piece is split: never the same nodes twice

    def whole(f, a, b, size, depth, ends, left_to_do):
        """One piece, split where the rule's own estimate of its error is too large. ends: whether a, b are ends of
        the range, where an integrand may be singular: the pieces next to them may shrink (or, towards infinity, grow)
        much further than any other. left_to_do: how many more pieces this integral may take. A value that stops short
        of the goal is not a wrong one: the other computation shows how many of its digits hold."""
        goal = mp.mpf(10) ** (-(mp.mp.dps - X.GUARD - 4))
        v, err = mp.quad(f, [a, b], error=True, method=rule, maxdegree=6 if way == 0 else 5)
        left_to_do[0] -= 1                                   # (rounding may keep every piece from the goal, for ever)
        if err <= goal * max(size, abs(v)) or depth <= (0 if not any(ends) else -80) or left_to_do[0] < 0:
            return v
        if mp.isinf(b):
            m = a + (4 if way == 0 else 3) * (1 + abs(a))
        else:
            m = a + (b - a) * (1 - cut if ends[1] and not ends[0] else cut)
        left = whole(f, a, m, max(size, abs(v)) if mp.isfinite(v) else size, depth - 1, (ends[0], False), left_to_do)
        return left + whole(f, m, b, max(size, abs(left)), depth - 1, (False, ends[1]), left_to_do)

    def quad(f, lo, hi):
        if lo == hi:
            return mp.mpf(0)
        if lo > hi:
            return -quad(f, hi, lo)
        if mp.isinf(lo):
            return quad(lambda x: f(-x), -hi, mp.inf) if not mp.isinf(hi) else \
                quad(lambda x: f(-x), mp.mpf(0), mp.inf) + quad(f, mp.mpf(0), mp.inf)
        if mp.isinf(hi):
            edges = [lo, lo + 1, lo + 8] if way == 0 else [lo, lo + mp.mpf(3) / 5, lo + 5, lo + 21]
            edges.append(waves(f, edges[-1]) or mp.inf)
        else:
            edges = [lo + (hi - lo) * q for q in ((0, mp.mpf(1) / 3, 1) if way == 0 else (0, mp.mpf(1) / 7, mp.mpf(5) / 8, 1))]
            edges[-1] = hi
        total, left_to_do = mp.mpf(0), [1500]
        for a, b in zip(edges, edges[1:]):
            total += whole(f, a, b, abs(total), 18, (a == lo, b == hi), left_to_do)
        if mp.isinf(hi) and not mp.isinf(edges[-1]):           # the rest, wave by wave: a series that settles like one
            total += settle(f, edges[-1])                      # in powers of 1/k, taken to its limit
        return total

    def settle(f, start):
        """The integral from `start` on of an integrand that repeats its wave while it falls like a power: the partial
        sums over whole waves, taken to their limit by Levin's transformation (way 0), or as a polynomial in the
        reciprocal of the place reached, at 0 (way 1, over waves twice as long)."""
        step = (2 + 2 * way) * mp.pi

        def wave(k):
            return mp.quad(f, [start + step * (k + mp.mpf(q) / 8) for q in range(9)], method=rule, maxdegree=5)
        if way == 0:
            terms = [wave(k) for k in range(44)]
            with mp.workdps(2 * mp.mp.dps):
                return mp.levin(method="levin", variant="u").update(terms)[0]
        sums, at, total = [], [], mp.mpf(0)
        for k in range(44):
            total += wave(k)
            if k >= 3 and k % 2:
                sums.append(total)
                at.append(1 / (start + step * (k + 1)))
        with mp.workdps(2 * mp.mp.dps):
            for j in range(1, len(sums)):                    # Neville's scheme, at 0
                for i in range(len(sums) - 1, j - 1, -1):
                    sums[i] = (at[i - j] * sums[i] - at[i] * sums[i - 1]) / (at[i - j] - at[i])
            return sums[-1]

    def waves(f, c):
        """Where to begin summing wave by wave, for an integrand that oscillates and falls only like a power of x (the
        usual rules do not see its far waves); None for any other."""
        far = [abs(f(c + x)) for x in (mp.mpf(211) / 2, mp.mpf(2003) / 2)]
        near = max(abs(f(c + mp.mpf(x) / 7)) for x in range(1, 12))
        if max(far) <= near * mp.mpf(10) ** (-mp.mp.dps):
            return None                                      # falls like an exponential
        turns, last = 0, None
        for i in range(60):                                  # six waves, ten points to a wave, far out
            d = mp.sign(f(c + 1000 + (i + 1) * mp.pi / 5) - f(c + 1000 + i * mp.pi / 5))
            turns += last is not None and d != last
            last = d
        return mp.pi * (4 + 3 * way + mp.ceil(c / mp.pi)) if turns >= 4 else None
    return quad


def _sum(way: int):
    def direct(f, lo):
        """The sum of terms that end up falling at least geometrically, until they no longer count; None if they do not."""
        tol = mp.mpf(10) ** (-(mp.mp.dps - 4))
        total, size, small, last = mp.mpf(0), mp.mpf(0), 0, []
        for k in range(3000):
            t = f(lo + k)
            total += t
            size = max(size, abs(total))
            small = small + 1 if abs(t) <= tol * size else 0
            if small >= 4:
                return total
            last = (last + [abs(t)])[-40:]
            if k in (400, 1500) and last[0] and last[-1] > last[0] * mp.mpf("0.2"):
                return None                                  # falling like a power, not like an exponential
        return None

    def total(f, lo, hi):
        if hi != mp.inf:
            return X._nsum(f, lo, hi)
        if way == 0:
            v = direct(f, lo)
            return v if v is not None else X._nsum(f, lo, hi)
        try:
            head = 37
            return mp.fsum(f(lo + k) for k in range(head)) + X._nsum(f, lo + head, hi)
        except X.TooMuchWork:
            raise
        except X.ExactError:
            v = direct(lambda k: f(k), lo + 5)
            if v is None:
                raise
            return v + mp.fsum(f(lo + k) for k in range(5))
    return total


def _root(way: int):
    def root(f, x0):
        r = mp.findroot(f, x0)
        if way == 0:
            return r
        near = r * (1 + mp.mpf(10) ** -6) if r else mp.mpf(10) ** -6
        return mp.findroot(f, (near, near * (1 + mp.mpf(10) ** -5) if near else mp.mpf(10) ** -5))     # the same root, reached anew
    return root


def known(tree: dict, expr: sp.Expr, at: dict, constants, derived: tuple | None = None, seconds: float = SECONDS,
          digits: int = DIGITS) -> dict:
    """The value of a formula at exact inputs, and how it is known: proven where it can be, else computed. tree and
    expr are the same formula, as a master tree and in the exact language; derived: (trees, expressions) of a
    parametric form's inputs."""
    if available():
        from .balls import NotProvable
        try:
            return proven(tree, at, constants, derived[0] if derived else None, seconds, digits)
        except NotProvable as exc:
            logging.getLogger(__name__).info("not proven at %s: %s", {k: str(v) for k, v in at.items()}, exc)
    return computed(expr, at, constants, derived[1] if derived else None, digits)


# ---------------------------------------------------------------------------------------------- judging stored values
def old(pure: dict) -> bool:
    """Whether a pure form's test values have the shape before 0.20 (no certainty)."""
    rows = pure.get("test_values") or []
    return "test_values_version" not in pure and not any("certainty" in r for r in rows if isinstance(r, dict))


def _known_parts(row: dict):
    """(name, the four facts) for every value a row of the new shape states."""
    yield "value", {k: row.get(k) for k in ("value", "digits", "certainty", "lower", "upper") if k in row}
    for k, v in (row.get("inputs") or {}).items():
        yield f"input {k}", {"value": v, **((row.get("inputs_known") or {}).get(k) or {})}
    if "exact" in row:
        yield "exact", {"value": row["exact"], **(row.get("exact_known") or {})}


def form_problems(v: dict) -> list[str]:
    """Every way one stated value contradicts itself, without computing anything."""
    out = []
    try:
        value = quantity(v.get("value"))
    except (ValueProblem, TypeError) as exc:
        return [str(exc)]
    d = v.get("digits")
    if isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= 1000:
        return [f"digits {str(d)[:20]!r} must be a whole number from 1"]
    shown = len(re.split(r"[eE]", v["value"])[0].lstrip("+-").replace(".", "").lstrip("0").rstrip("0"))
    if shown > d:
        out.append(f"{shown} digits are printed and {d} are stated to be known")
    if v.get("certainty") == "proven":
        try:
            lo, hi = quantity(v.get("lower")), quantity(v.get("upper"))
        except (ValueProblem, TypeError):
            return out + ["a proven value must state the two ends of its enclosure"]
        if lo > hi:
            return out + ["the enclosure runs backwards"]
        if quantity(rounded(lo, d)) != value or quantity(rounded(hi, d)) != value:
            out.append(f"the enclosure [{v['lower']}, {v['upper']}] does not give the stated value to {d} digits")
    elif v.get("certainty") == "computed":
        if "lower" in v or "upper" in v:
            out.append("a computed value states bounds that nothing proves")
    else:
        out.append(f"certainty {str(v.get('certainty'))[:20]!r} must be 'proven' or 'computed'")
    return out


def judge(v: dict, tree: dict, expr: sp.Expr, at: dict, constants, derived: tuple | None = None,
          seconds: float = SECONDS) -> str | None:
    """Why a stated value (the new shape) is not what Nullius finds at its exact inputs, or None. A proven value is
    proven again: the new enclosure and the stated one must both hold the true value, so they must overlap, and the
    new one must give the same digits. Where it cannot be proven here (python-flint is not installed, or the proof runs
    out of time) it is computed, twice, and must agree as far as the two computations do. A computed value is computed
    again the same two ways, which must agree with it and with each other to the stated digits."""
    bad = form_problems(v)
    if bad:
        return "; ".join(bad)
    value, d = quantity(v["value"]), v["digits"]
    if v["certainty"] == "proven" and available():
        from .balls import NotProvable, enclose
        try:
            lo, hi, d_ = enclose(tree, at, {c: constant_tree(c) for c in constants}, d, seconds,
                                 derived[0] if derived else None)
            if d_ < d:
                return f"only {d_} digits of it can be told, and {d} are stated"
        except NotProvable:
            pass
        else:
            if hi < quantity(v["lower"]) or lo > quantity(v["upper"]):
                return f"the true value is between {text(lo)} and {text(hi)}, outside the stated enclosure"
            if quantity(rounded(lo, d)) != value or quantity(rounded(hi, d)) != value:
                return f"the true value is {rounded(lo, d)} to {d} digits, not {v['value']}"
            return None
    again = computed(expr, at, constants, derived[1] if derived else None, max(d, DIGITS))       # as it was made
    got, n = quantity(again["value"]), again["digits"]
    if v["certainty"] == "computed" and n < d - 1:           # (the last digit may round either way)
        return f"two computations agree on {n} digits ({again['value']}), and {d} are stated"
    unit = Decimal((0, (1,), (value.adjusted() if value else 0) - min(n, d) + 1))     # one unit of the last digit in common
    if CTX.abs(CTX.subtract(got, value)) > unit:
        return f"computed again it is {again['value']}" + (
            f", not {v['value']}" if v["certainty"] == "computed" else ", outside the stated enclosure")
    return None


OLD_TOLERANCE = mp.mpf(10) ** -12      # an old value is the value at the float64 input: compared as one


def expression(tree: dict, symbols=(), constants=(), extra=()) -> sp.Expr:
    """A master tree as an expression of the exact language, node for node (not by way of its text, which a few trees
    do not read back from), ready to be evaluated. A name that is not declared is a ValueProblem."""
    allowed = set(symbols) | set(constants) | set(extra)

    def go(t, bound):
        if "num" in t:
            q = Fraction(t["num"])
            return sp.Rational(q.numerator, q.denominator)
        if "const" in t:
            return X.CONSTANTS[t["const"]]
        if "sym" in t:
            if t["sym"] not in allowed and t["sym"] not in bound:
                raise ValueProblem(f"the symbol {str(t['sym'])[:40]!r} is not declared")
            return sp.Symbol(t["sym"])
        inner = bound | {t["var"]} if "var" in t else bound
        a = [go(x, inner if i == 0 else bound) for i, x in enumerate(t["args"])]
        if t.get("op") in ("+", "*", "^"):
            return {"+": sp.Add, "*": sp.Mul, "^": sp.Pow}[t["op"]](*a, evaluate=False)
        if t.get("fn") not in X.FUNCTIONS:
            raise ValueProblem(f"unknown function {str(t.get('fn'))[:40]!r}")
        if "var" in t:
            a.insert(1, sp.Symbol(t["var"]))
        return sp.Function(t["fn"])(*a, evaluate=False)
    return go(tree, frozenset())


def check_values(pure: dict, rows=None, exact_of=None, seconds: float = SECONDS) -> list[str]:
    """Every problem with the test values stored in a pure form: each is computed again at its stated inputs. rows: the
    positions to check (all if None). exact_of(row) -> the exact definition's value at a formula-on-record's inputs, as
    (tree, expr, at, constants, derived), to judge its "exact". Both shapes are read; an old one is judged as the
    value at the float64 numbers its inputs round to, to 12 digits."""
    definition = pure["definition"]
    parametric = "target" in definition and "parameter" in definition
    tree = definition["target"] if parametric else definition
    deps = definition["inputs"] if parametric else {}
    extra = (definition["parameter"],) if parametric else ()
    expr = expression(tree, pure["symbols"], pure["constants"], extra)
    dep_expr = {k: expression(t, pure["symbols"], pure["constants"], extra) for k, t in deps.items()}
    values, out = pure.get("test_values") or [], []
    ancient = old(pure)
    whole = [k for k, s in pure["symbols"].items() if s.get("domain") in ("integer", "natural")] + sum_counts(tree, deps)
    for i in range(len(values)) if rows is None else rows:
        row = values[i]
        try:
            at = {k: number(v) for k, v in row["at"].items()}
            if ancient:
                out += [f"test value {i + 1}: {p}" for p in _judge_old(row, expr, dep_expr, pure)]
                continue
            bad = [k for k in whole if k in at and at[k].denominator != 1]
            if bad:
                out.append(f"test value {i + 1}: " + ", ".join(f"{k} = {row['at'][k]}" for k in bad)
                           + ": a count is a whole number")
                continue
            derived = (deps, dep_expr) if deps else None
            for name, v in _known_parts(row):
                if name == "value":
                    why = judge(v, tree, expr, at, pure["constants"], derived, seconds)
                elif name == "exact":
                    if exact_of is None:
                        why = "; ".join(form_problems(v)) or None
                    else:
                        why = judge(v, *exact_of(row), seconds)
                else:
                    k = name.split(" ", 1)[1]
                    before = {n: t for n, t in list(deps.items())[:list(deps).index(k)]}
                    why = judge(v, deps[k], dep_expr[k], at, pure["constants"],
                                (before, {n: dep_expr[n] for n in before}), seconds)
                if why:
                    out.append(f"test value {i + 1}" + ("" if name == "value" else f" ({name})") + f": {why}")
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            out.append(f"test value {i + 1}: {type(exc).__name__}: {str(exc)[:200]}")
    return out


def _judge_old(row: dict, expr, dep_expr: dict, pure: dict) -> list[str]:
    """An old-shape row, judged as it was made: at the float64 number each input rounds to (or at the 30 digits given),
    and by the method it was made with. That shows a changed value, not a method that was wrong: only the new shape,
    with its proofs and second computations, shows that."""
    from .spec import constant_values
    vals = constant_values(60)
    env = {c: vals[c] for c in pure["constants"]}
    with mp.workdps(60):
        for k, v in row["at"].items():
            digits = re.sub(r"\D", "", v.split("e")[0].lstrip("+-0."))
            env[k] = mp.mpf(float(v)) if len(digits) <= 17 else mp.mpf(v)          # longer: given to 30 digits as such
    out = []
    with mp.workdps(50):
        for k, e in dep_expr.items():
            env[k] = X.evaluate(e, env, 40)
        y, stated = X.evaluate(expr, env, 40), mp.mpf(row["value"])
        if abs(y - stated) > OLD_TOLERANCE * max(abs(y), mp.mpf(10) ** -300):
            out.append(f"computed again it is {mp.nstr(y, 15)}, not {row['value']}")
    return out


def sum_counts(tree: dict, deps: dict | None = None) -> list[str]:
    """The symbols that are counts by the formula itself: they are (a whole number more or less than) a limit of a sum
    or a product, so the formula has no value unless they are whole."""
    out = set()

    def linear(t):
        """The symbols of a limit such as n, N - 1 or 2*n: whole only if they are."""
        if "sym" in t:
            return {t["sym"]}
        if t.get("op") in ("+", "*") and all("sym" in x or "/" not in x.get("num", "/") for x in t["args"]):
            return {x["sym"] for x in t["args"] if "sym" in x}
        return set()

    def walk(t, bound):
        if t.get("fn") in ("nsum", "nprod"):
            for x in t["args"][1:]:
                out.update(linear(x) - bound)
        inner = bound | ({t["var"]} if "var" in t else set())
        for i, x in enumerate(t.get("args", [])):
            walk(x, inner if i == 0 else bound)
    for t in [tree, *(deps or {}).values()]:
        walk(t, set())
    return sorted(out)
