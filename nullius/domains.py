"""Where a statement holds: the domain of its inputs, and the points a check evaluates it at.

An input of a spec has a domain:

    {"name": "x", "range": [0, 10]}                              a real number (the default), as before 0.18
    {"name": "n", "domain": "integer", "range": [0, "oo"]}       a whole number, here every n >= 0
    {"name": "n", "domain": "natural"}                           a whole number n >= 0 (range [1, "oo"] for n >= 1)
    {"name": "p", "domain": "probability"}                       a real number in [0, 1]
    {"name": "x", "domain": "real", "range": ["-oo", "oo"]}      every real number

and the spec may tie inputs together with "constraints": ["k <= n", "p + q <= 1", "x > 0"]. A constraint is linear
in the inputs (each side a sum of inputs times fixed fractions), so a domain is always a box cut by half-spaces: it
has no holes, and a statement cannot be made true by cutting out the one point where it fails ((n - 7)^2 > 0 is
refused).

A check cannot visit an infinite domain. points() gives what it does visit, the same list every time for the same
seed (so the referee computes exactly what the builder computed):

  * every tuple of whole-number inputs in a window from the low end of their ranges (for one input: about the first
    400 values), or the whole domain when it is finite and small: `finite` says which;
  * a few far larger whole numbers, as probes;
  * for real inputs: the ends of the range, simple values (0, 1/2, 1 ...) and fractions drawn from the range.

Every coordinate is an exact fraction, so a statement in whole numbers and fractions is checked in exact arithmetic.
outside() gives points just beyond the domain: where a statement fails there, the domain is doing work, and the
status says so (a narrowed domain can hide a counterexample; it cannot hide that it was narrowed).
"""
from __future__ import annotations

import hashlib
import itertools
import math
from fractions import Fraction

from . import exactlang as X

KINDS = {"real": "real", "integer": "integer", "natural": "integer", "probability": "real"}
RELATIONS = ("<=", ">=", "<", ">")
INT_BUDGET, MIXED_INT_BUDGET, FINITE_BUDGET = 400, 40, 5000
REAL_POINTS, PROBES = 60, (500, 1000, 5000, 20000, 100000, 1000000)
SIMPLE = [Fraction(x) for x in ("0", "1", "1/2", "-1", "2", "1/3", "1/10", "9/10", "-1/2", "3", "10", "-2", "100",
                                "1/100", "-10", "1/1000", "1000")]


class DomainError(ValueError):
    """A domain is unreadable, empty, or not a box cut by linear constraints."""


def bound(x):
    """A range bound: a fraction, or None for an infinite one ("oo", "-oo", "inf")."""
    if isinstance(x, str) and x.strip().lstrip("+-") in ("oo", "inf", "infinity"):
        return None
    if isinstance(x, float) and math.isinf(x):
        return None
    q = X.as_fraction(x)
    if q is None:
        raise DomainError(f"range bound {str(x)[:40]!r} is not a number, a fraction or oo")
    return q


def number(q: Fraction):
    """A fraction as it goes into JSON: a whole number as an int, a short decimal as a float, else "p/q"."""
    if q.denominator == 1:
        return q.numerator
    f = float(q)
    return f if Fraction(repr(f)) == q else f"{q.numerator}/{q.denominator}"


def show(point: dict) -> str:
    return ", ".join(f"{k} = {v}" for k, v in point.items())


def _draw(seed: str, i: int, n: int) -> int:
    """The i-th number below n of a fixed sequence made from the seed (the same on every machine, for ever)."""
    return int.from_bytes(hashlib.sha256(f"{seed}|{i}".encode()).digest()[:8], "big") % n


def affine(expr, names) -> tuple[dict, Fraction]:
    """expr as sum(coefficient * input) + constant, exactly; DomainError if it is not linear in the inputs."""
    if expr.is_Symbol:
        if expr.name not in names:
            raise DomainError(f"a constraint may use only the inputs, not {expr.name!r}")
        return {expr.name: Fraction(1)}, Fraction(0)
    if not expr.free_symbols:
        try:
            return {}, X.exact(expr, {})
        except (X.NotExact, X.ExactError):
            raise DomainError(f"a constraint's numbers must be whole numbers or fractions ({str(expr)[:40]})") from None
    if expr.is_Add:
        co, c = {}, Fraction(0)
        for a in expr.args:
            ca, cc = affine(a, names)
            c += cc
            for k, v in ca.items():
                co[k] = co.get(k, Fraction(0)) + v
        return co, c
    if expr.is_Mul:
        parts = [affine(a, names) for a in expr.args]
        moving = [p for p in parts if p[0]]
        if len(moving) > 1:
            raise DomainError(f"a constraint must be linear in the inputs ({str(expr)[:40]} is not)")
        scale = Fraction(1)
        for co, c in parts:
            if not co:
                scale *= c
        if not moving:
            return {}, scale
        co, c = moving[0]
        return {k: v * scale for k, v in co.items()}, c * scale
    raise DomainError(f"a constraint must be linear in the inputs ({str(expr)[:40]} is not)")


class Domain:
    def __init__(self, inputs: list, constraints: list | None = None):
        self.names, self.kind, self.lo, self.hi, self.declared = [], {}, {}, {}, {}
        for i in inputs:
            name, dom = i["name"], i.get("domain", "real")
            if dom not in KINDS:
                raise DomainError(f"input {name!r}: domain {str(dom)[:30]!r} is not one of {', '.join(KINDS)}")
            default = {"natural": [0, "oo"], "probability": [0, 1]}.get(dom)
            rng = i.get("range", default)
            if not (isinstance(rng, list) and len(rng) == 2):
                raise DomainError(f"input {name!r} needs a range [low, high] (a bound may be \"oo\" or \"-oo\")")
            lo, hi = bound(rng[0]), bound(rng[1])
            if KINDS[dom] == "integer":
                lo = None if lo is None else Fraction(math.ceil(lo))
                hi = None if hi is None else Fraction(math.floor(hi))
            if dom == "natural" and (lo is None or lo < 0):
                raise DomainError(f"input {name!r}: a natural number is not below 0")
            if dom == "probability" and (lo is None or hi is None or lo < 0 or hi > 1):
                raise DomainError(f"input {name!r}: a probability lies in [0, 1]")
            if lo is not None and hi is not None and lo > hi:
                raise DomainError(f"input {name!r}: the range is empty")
            self.names.append(name)
            self.kind[name], self.lo[name], self.hi[name], self.declared[name] = KINDS[dom], lo, hi, dom
        self.constraints, self.text = [], []
        for c in constraints or []:
            if not isinstance(c, str) or len(c) > 200:
                raise DomainError("a constraint is a short text like 'k <= n'")
            rel = next((r for r in RELATIONS if r in c), None)
            if rel is None or c.count(rel) != 1 or "=" in c.replace("<=", "").replace(">=", ""):
                raise DomainError(f"constraint {c[:60]!r} must be one of a <= b, a < b, a >= b, a > b")
            left, right = c.split(rel)
            try:
                (cl, kl), (cr, kr) = (affine(X.parse(s, set(self.names)), set(self.names)) for s in (left, right))
            except X.ExactError as exc:
                raise DomainError(f"constraint {c[:60]!r}: {exc}") from None
            sign = 1 if rel in (">=", ">") else -1           # stored as: sum(co * x) + const >= 0 (or > 0)
            co = {k: sign * (cl.get(k, 0) - cr.get(k, 0)) for k in set(cl) | set(cr)}
            co = {k: v for k, v in co.items() if v}
            if not co:
                raise DomainError(f"constraint {c[:60]!r} names no input")
            self.constraints.append((co, sign * (kl - kr), rel in ("<", ">")))
            self.text.append(" ".join(c.split()))
        self.integers = [n for n in self.names if self.kind[n] == "integer"]
        self.reals = [n for n in self.names if self.kind[n] == "real"]

    # ------------------------------------------------------------------------------------------ membership
    def why_not(self, point: dict, ranges: bool = True) -> str | None:
        """Why the point is not in the domain (None if it is). ranges=False: only the kind of each input and the
        constraints are checked, for a limit's point, which lies beyond the sampled range by design."""
        for n in self.names:
            if n not in point:
                return f"no value for {n}"
            q = X.as_fraction(point[n])
            if q is None:
                return f"{n} = {str(point[n])[:30]} is not a number"
            if self.kind[n] == "integer" and q.denominator != 1:
                return f"{n} = {q} is not a whole number"
            hard_lo = Fraction(0) if self.declared[n] in ("natural", "probability") else None
            hard_hi = Fraction(1) if self.declared[n] == "probability" else None
            lo, hi = (self.lo[n], self.hi[n]) if ranges else (hard_lo, hard_hi)
            if (lo is not None and q < lo) or (hi is not None and q > hi):
                return f"{n} = {q} is outside {self._range_text(n)}"
        for (co, c, strict), txt in zip(self.constraints, self.text):
            v = sum(k * X.as_fraction(point[n]) for n, k in co.items()) + c
            if v < 0 or (strict and v == 0):
                return f"it breaks {txt}"
        return None

    def exact_point(self, point: dict) -> dict:
        return {n: X.as_fraction(point[n]) for n in self.names}

    def _range_text(self, n) -> str:
        lo, hi = self.lo[n], self.hi[n]
        return f"{'-oo' if lo is None else lo} to {'oo' if hi is None else hi}"

    def describe(self) -> str:
        parts = [f"{n}: {'whole numbers' if self.kind[n] == 'integer' else 'real numbers'} {self._range_text(n)}"
                 for n in self.names]
        return "; ".join(parts) + (f"; with {', '.join(self.text)}" if self.text else "")

    # ------------------------------------------------------------------------------------------ points
    def _window(self, n, width: int) -> list[int]:
        lo, hi = self.lo[n], self.hi[n]
        if lo is not None and hi is not None:
            return list(range(int(lo), min(int(hi), int(lo) + width) + 1))
        if lo is not None:
            return list(range(int(lo), int(lo) + width + 1))
        if hi is not None:
            return list(range(int(hi) - width, int(hi) + 1))
        return list(range(-(width // 2), width - width // 2 + 1))

    def _size(self) -> int | None:
        """How many tuples of whole-number inputs the box holds, None if infinitely many."""
        total = 1
        for n in self.integers:
            if self.lo[n] is None or self.hi[n] is None:
                return None
            total *= int(self.hi[n] - self.lo[n]) + 1
            if total > 10 ** 9:
                return total
        return total

    def _real_values(self, n, seed: str, count: int) -> list[Fraction]:
        lo, hi = self.lo[n], self.hi[n]
        inside = lambda q: (lo is None or q >= lo) and (hi is None or q <= hi)
        out = [q for q in (lo, hi) if q is not None]
        if lo is not None and hi is not None:
            out += [lo + (hi - lo) * f for f in (Fraction(1, 2), Fraction(1, 4), Fraction(3, 4), Fraction(1, 100),
                                                 Fraction(99, 100))]
        out += [q for q in SIMPLE if inside(q)]
        i = 0
        while len(out) < count + 24 and i < 4 * count + 100:
            r = Fraction(_draw(f"{seed}|{n}", i, 100001), 100000)
            i += 1
            if lo is not None and hi is not None:
                if lo > 0 and hi / lo > 1000:                  # many decades: spread evenly in the logarithm
                    q = Fraction(repr(float(lo) * (float(hi) / float(lo)) ** float(r))).limit_denominator(10 ** 6)
                else:
                    q = lo + (hi - lo) * r
            else:                                              # an endless range: sizes from 1/1000 to 1000000
                mag = Fraction(10) ** (_draw(f"{seed}|{n}|m", i, 10) - 3) * (1 + 9 * r)
                q = lo + mag if lo is not None else hi - mag if hi is not None else mag * (1 if i % 2 else -1)
            if inside(q):
                out.append(q)
        seen, uniq = set(), []
        for q in out:
            if q not in seen:
                seen.add(q)
                uniq.append(q)
        return uniq

    def points(self, seed: str, int_budget: int | None = None, real_points: int = REAL_POINTS) -> dict:
        """{"points": [...], "probes": [...], "finite": bool, "integers_up_to": {name: M}, "windows": {...}}: see the
        module text. Raises DomainError if the domain has too few points to test anything."""
        mixed = bool(self.reals)
        budget = int_budget or (MIXED_INT_BUDGET if mixed else INT_BUDGET)
        size = self._size()
        finite = not mixed and size is not None and size <= FINITE_BUDGET
        tuples, upto = [()], {}
        if self.integers:
            if finite or (size is not None and size <= budget):
                wins = {n: self._window(n, 10 ** 9) for n in self.integers}
            else:
                width = max(int(budget ** (1 / len(self.integers))) - 1, 2)
                wins = {n: self._window(n, width) for n in self.integers}
            tuples = [t for t in itertools.product(*[wins[n] for n in self.integers])
                      if self._feasible_ints(dict(zip(self.integers, t)))]
            upto = {n: wins[n][-1] for n in self.integers}
        pts = []
        if not mixed:
            pts = [dict(zip(self.integers, map(Fraction, t))) for t in tuples]
        else:
            if len(tuples) > budget:                         # the smallest tuples, then evenly spaced ones
                step = (len(tuples) - 10) / (budget - 10)
                tuples = tuples[:10] + [tuples[10 + int(j * step)] for j in range(budget - 10)]
            per = max(real_points // max(len(tuples), 1), 6) if self.integers else real_points
            vals = {n: self._real_values(n, seed, real_points) for n in self.reals}
            for ti, t in enumerate(tuples):
                base, got, j = dict(zip(self.integers, map(Fraction, t))), 0, 0
                while got < per and j < 40 * per:
                    # the first tries walk every real input through its simple values together (all at the low end,
                    # all at the high end ...), the rest mix them
                    p = {**base, **{n: vals[n][(j if j < 4 else _draw(f"{seed}|{ti}|{n}", j, len(vals[n])))
                                             % len(vals[n])] for n in self.reals}}
                    j += 1
                    if self.why_not(p) is None and p not in pts[-per:]:
                        pts.append(p)
                        got += 1
        if len(pts) < (1 if finite else 8):
            raise DomainError(f"the domain ({self.describe()}) holds too few points to test a statement on"
                              if pts or not finite else f"the domain ({self.describe()}) is empty")
        probes = []
        if not finite:
            for n in self.integers:
                far = [(self.lo[n] + big) if self.lo[n] is not None else (self.hi[n] - big) for big in PROBES]
                if self.lo[n] is not None and self.hi[n] is not None:      # a bounded range: its middle and its end
                    far = [(self.lo[n] + self.hi[n]) // 2, self.hi[n]] + far
                for v in far:
                    if (self.hi[n] is not None and v > self.hi[n]) or (self.lo[n] is not None and v < self.lo[n]) \
                            or v <= upto.get(n, v - 1):
                        continue
                    for base in (pts[len(pts) // 2], pts[-1]):
                        p = {**base, n: Fraction(v)}
                        if self.why_not(p) is None and p not in probes:
                            probes.append(p)
                            break
        return {"points": pts, "probes": probes, "finite": finite, "integers_up_to": upto}

    def _feasible_ints(self, ints: dict) -> bool:
        """False only if a constraint among whole-number inputs alone is broken."""
        for co, c, strict in self.constraints:
            if all(k in ints for k in co):
                v = sum(q * ints[k] for k, q in co.items()) + c
                if v < 0 or (strict and v == 0):
                    return False
        return True

    def outside(self, seed: str, inside: list[dict]) -> list[dict]:
        """Points just beyond the domain: one input moved past an end of its range (or to a simple value outside it),
        or across a constraint, the others left at a point of the domain."""
        out = []
        if not inside:
            return out
        bases = [inside[len(inside) // 3], inside[-1]]
        for n in self.names:
            lo, hi = self.lo[n], self.hi[n]
            width = (hi - lo) if lo is not None and hi is not None and hi > lo else Fraction(1)
            if self.kind[n] == "integer":
                cand = ([lo - 1, lo - 2] if lo is not None else []) + \
                       ([hi + 1, hi + 2, hi + 10, 2 * hi + 1] if hi is not None else [])
                cand += [Fraction(j) for j in range(0, 21)]
            else:
                cand = ([lo - width / 2, lo - width, lo - 10 * width] if lo is not None else []) + \
                       ([hi + width / 2, hi + width, hi + 10 * width] if hi is not None else [])
                cand += [q for q in SIMPLE]
            for v in cand:
                if self.declared[n] == "natural" and v < 0:
                    continue                                   # not a smaller domain: a different kind of number
                for base in bases:
                    p = {**base, n: Fraction(v)}
                    if self.why_not(p) is not None and p not in out:
                        out.append(p)
                        break
        for co, c, strict in self.constraints:                 # across each constraint: swap two tied inputs
            ks = [k for k in co if k in self.names]
            if len(ks) == 2:
                for base in bases:
                    p = {**base, ks[0]: base[ks[1]], ks[1]: base[ks[0]]}
                    if self.why_not(p) is not None and p not in out and all(
                            self.kind[k] != "integer" or p[k].denominator == 1 for k in ks):
                        out.append(p)
        return out[:60]
