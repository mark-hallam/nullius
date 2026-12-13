"""Mathematics and statistics in the formula library: the kinds of entry beyond "a formula for a quantity".

A spec with no "kind" is a formula (nullius.spec), judged exactly as before 0.18. A spec with one of these kinds is
judged here, by the same referee (Spec(data).validate()), with checks that fit what the entry claims:

  "identity"      lhs = rhs for every input in a domain
      {"kind": "identity", "inputs": [...], "constraints": [...],
       "identity": {"lhs": "nsum(k^3, k, 1, n)", "rhs": "(n*(n + 1)/2)^2", "source": "<where it is published>"}}
  "inequality"    lhs <= rhs (or <, >=, >) on a domain, with the points where it is tight, if stated
      {"kind": "inequality", "inputs": [...],
       "inequality": {"lhs": "sqrt(a*b)", "relation": "<=", "rhs": "(a + b)/2", "source": "...",
                      "equality": [{"at": {"a": 3, "b": 3}}]}}
  "closed-form"   a sequence, sum or product (the definition) and its closed form, as a quantity
      {"kind": "closed-form", "target": {"name": "S"}, "inputs": [...],
       "exact": {"expression": "nsum(k^2, k, 1, n)"},
       "closed_form": {"expression": "n*(n + 1)*(2*n + 1)/6", "source": "..."},
       "known_values": [{"at": {"n": 10}, "value": 385, "source": "OEIS A000330"}]}
  "distribution"  a probability distribution: its density, and what is claimed about it
      {"kind": "distribution", "variate": {"name": "k", "domain": "integer", "support": ["0", "n"]},
       "parameters": [{"name": "n", "domain": "integer", "range": [1, 40]}, {"name": "p", "domain": "probability"}],
       "pmf": "binomial(n, k)*p^k*(1 - p)^(n - k)"   (or "pdf" for a real variate),
       "cdf": "betareg(n - k, k + 1, 1 - p)"   (P(X <= x) for x in the support below its top end, where it is 1),
       "mean": "n*p", "variance": "n*p*(1 - p)"   (or "undefined"),
       "quantiles": [{"at": {"n": 20, "p": 0.5}, "p": 0.95, "value": 14, "source": "<a published table>"}],
       "known_values": [{"of": "cdf", "at": {"n": 20, "p": 0.5, "k": 10}, "value": 0.5881, "tolerance": 1e-4,
                         "source": "..."}]}
  "statistic"     an estimator or test statistic: a formula, with the distribution it is stated to follow
      {"kind": "statistic", "target": {"name": "t"}, "inputs": [...], "exact": {"expression": "..."},
       "distribution": {"name": "Student's t", "ref": "<library id of the distribution>",
                        "parameters": {"nu": "n - 1"}, "under": "<the assumptions>", "source": "..."},
       "critical_values": [{"at": {"n": 10}, "p": 0.975, "value": 2.262, "source": "<a published table>"}],
       "known_values": [{"at": {...}, "value": ..., "source": "<a worked example in a textbook>"}]}

Inputs carry domains (nullius.domains): whole numbers, probabilities, ranges that may run to "oo", and linear
constraints between inputs. A quantity without a "unit" is a pure number; none has to be invented.

What a check here guarantees, and what it does not. Every evaluation is exact, in fractions, wherever the expression
and the point allow, and to 50 digits (compared with 30) elsewhere. A statement "for every input" is evaluated at
the points of nullius.domains, searched for a counterexample, and probed just outside its domain. That is evidence,
and it is reported as evidence: the result's "status" says what was done, in words the library shows as they are:

  level "proven"          Nullius proved it: the domain is finite and every point was checked exactly, or both sides
                          are polynomials and agree at enough points to force equality (nullius.polyproof);
  level "proven in part"  proven for the whole numbers of a window (each a polynomial identity in the real inputs),
                          checked beyond it;
  level "checked"         holds at N points, M of them exactly, including every whole number up to K; no
                          counterexample found. Never called a proof. A published proof the spec cites is named as
                          cited, not as checked;
  level "refuted"         a point where it fails, with both values;
  level "not established" a check failed or could not be performed.

A check that was not performed is never listed as passed: it is listed under "not_checked", with the reason.
"""
from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import mpmath as mp

from . import exactlang as X
from . import polyproof
from .domains import Domain, DomainError, bound, number, show
from .spec import (CONSTANTS, MAX_VALUE_TOLERANCE, SELF_MADE, ZERO, Spec, SpecError, _dims, _tolerance, _unit,
                   constant_values, is_name, is_symbol, name_problems, unit_of)

KINDS = ("identity", "inequality", "closed-form", "distribution", "statistic")
DIGITS = (30, 50)
EQUAL = mp.mpf(10) ** -40          # two values computed to 50 digits are "equal" within this, of the size of their terms
STABLE = mp.mpf(10) ** -25         # the same value at 30 and at 50 digits
POINT_TERMS, POINT_SECONDS, SPEC_SECONDS = 400_000, 30, 120
MIN_POINTS = 20                    # an infinite domain is not tested on fewer points than this
NORMALISED = mp.mpf(10) ** -20     # a density's total, a cdf against its integral, a moment against its closed form
OPPOSITE = {"<=": ">", "<": ">=", ">=": "<", ">": "<="}


def _mpf(q):
    return mp.mpf(q.numerator) / q.denominator if isinstance(q, Fraction) else mp.mpf(q)


def _short(v, n: int = 12) -> str:
    if isinstance(v, Fraction):
        s = str(v)
        return s if len(s) <= 40 else f"{mp.nstr(_mpf(v), n)} (a fraction of {len(s)} characters)"
    return mp.nstr(v, n)


def _within(diff: float) -> str:
    """A largest difference in words: 0.0 means no difference in the 50 digits computed, not an exact equality."""
    return "equal in all 50 digits computed" if diff < 1e-45 else f"within {diff:.1e}"


def _how(r: dict) -> str:
    """How a distribution's totals were decided over its parameter points: exactly, or to what difference."""
    if r["exact"] == r["n"]:
        return "all exactly, in fractions"
    return (f"{r['exact']} exactly, in fractions; the rest {_within(r['worst'])} "
            f"(allowed {float(NORMALISED):.0e})")


def _infinite(e) -> bool:
    import sympy as sp
    return e.has(sp.oo) or e.has(sp.S.NegativeInfinity)


def _direct_sum(term, lo, dps: int):
    """The sum of term(k) for k = lo, lo + 1 ... of a series whose terms end up falling at least geometrically (a pmf
    with exponential or faster tails): summed term by term until ten terms in a row have each been at most half the
    one before and below the working precision of the total. None if that does not happen in 100000 terms (a
    power-law tail): the caller then uses the accelerated methods of nullius.exactlang."""
    total, prev, run, eps = mp.mpf(0), None, 0, mp.mpf(10) ** -(dps + 5)
    for j in range(100_000):
        t = term(lo + j)
        total += t
        falling = prev is not None and abs(t) <= abs(prev) / 2 and abs(t) <= eps * abs(total)
        run = run + 1 if falling else 0
        if run >= 10:
            return total
        prev = t
    return None


# "computed from the pmf above" anchors nothing either: spec.SELF_MADE, with the words these kinds use for their own
# statement
SELF_MADE_HERE = re.compile(r"(computed|calculated|derived|evaluated|obtained|summed|integrated|follows)\s+(directly\s+)?"
                            r"(from|with|using|by)\s+(the|this|its|our)?\s*(pmf|pdf|cdf|density|mass function|"
                            r"expression|identity|inequality|statement|closed form|sum|product|series|entry|"
                            r"left|right|lhs|rhs|two sides)", re.I)


def outside_source(text) -> bool:
    """A source that is given and does not say the value was computed from the spec's own statement."""
    return bool(text) and isinstance(text, str) and len(text.strip()) >= 8 and not SELF_MADE.search(text) \
        and not SELF_MADE_HERE.search(text)


class Value:
    """An expression's value at a point: exact (a fraction) or to 30 and to 50 digits."""
    __slots__ = ("q", "lo", "hi", "size")

    def __init__(self, q=None, lo=None, hi=None, size=None):
        self.q, self.lo, self.hi, self.size = q, lo, hi, size

    @property
    def exact(self) -> bool:
        return self.q is not None

    @property
    def best(self):
        with mp.workdps(DIGITS[1]):
            return _mpf(self.q) if self.exact else self.hi

    def stable(self) -> float:
        """The relative difference between the value at 30 and at 50 digits (0 for an exact value)."""
        if self.exact:
            return 0.0
        with mp.workdps(DIGITS[1] + 10):
            scale = max(abs(self.hi), self.size or 0)
            return float(abs(self.lo - self.hi) / scale) if scale else float(abs(self.lo - self.hi))


class MathSpec(Spec):
    """A library entry of one of KINDS. The same interface as Spec where it means something (validate, value, grid),
    so the builder, the referee and the pure forms treat every entry alike."""
    kind = ""
    statement_keys: tuple = ()

    def __init__(self, data: dict, path: Path | None = None):
        self.data, self.path = data, path
        for key in ("id", "title", "computes", "fields") + self.required:
            if key not in data:
                raise SpecError(f"a spec of kind {self.kind!r} has no {key!r}")
        if not is_name(data["id"]):
            raise SpecError(f"the spec id {str(data['id'])[:80]!r} must match ^[a-z0-9-]{{3,60}}$ (lower-case letters, "
                            "digits and hyphens)")
        self.id = data["id"]
        bad = [p for p in name_problems(data) if " name " in p]
        if bad:
            raise SpecError("; ".join(bad))
        self.inputs = self._inputs()
        if not isinstance(self.inputs, list) or not all(isinstance(i, dict) and is_symbol(i.get("name"))
                                                        for i in self.inputs):
            raise SpecError("inputs must be a list of {\"name\": ..., \"domain\": ..., \"range\": [...]}")
        if len({i["name"] for i in self.inputs}) != len(self.inputs):
            raise SpecError("two inputs have the same name")
        self.constants = list(data.get("constants", []))
        for c in self.constants:
            if c not in CONSTANTS:
                raise SpecError(f"unknown constant {c!r}; available: {', '.join(CONSTANTS)}")
        self.form, self.param, self.dependent, self.independent = "explicit", None, {}, self.inputs
        self.names = {i["name"] for i in self.inputs} | set(self.constants)
        try:
            self.domain = Domain(self.inputs, data.get("constraints"))
        except DomainError as exc:
            raise SpecError(str(exc)) from None
        self.parts: dict = {}
        self._setup()
        self.target = self.parts.get(self.primary) if self.primary else None
        self.seed = hashlib.sha256(json.dumps([self.kind, self.id, self.texts()], sort_keys=True).encode()).hexdigest()
        self._consts = None

    required: tuple = ()
    primary: str | None = None

    def _inputs(self):
        return self.data.get("inputs", [])

    def _setup(self):
        raise NotImplementedError

    def _parse(self, text, extra: set | None = None):
        if not isinstance(text, str):
            raise SpecError(f"an expression must be text, got {str(text)[:40]!r}")
        return X.parse(text, self.names | (extra or set()))

    def texts(self) -> dict:
        """The statement's expressions as written: {part name: text}."""
        raise NotImplementedError

    # ------------------------------------------------------------------------------- Spec's interface
    @property
    def closed(self) -> bool:
        return True                                        # nothing for the hunt to improve

    def to_pack(self, cache):
        raise SpecError(f"a spec of kind {self.kind!r} is not a hunt problem")

    def grid(self, n: int) -> list[dict]:
        pts = self._points()["points"]
        step = max(len(pts) // n, 1)
        return [{k: number(v) for k, v in p.items()} for p in pts[::step][:n]]

    def exact_point(self, at: dict, ranges: bool = True, domain: Domain | None = None) -> dict:
        """A stated point as exact fractions, or SpecError if it is not a point of the domain."""
        domain = domain or self.domain
        if not isinstance(at, dict):
            raise SpecError("'at' must give a value for every input")
        why = domain.why_not(at, ranges)
        if why:
            raise SpecError(f"the point {show(at)} is not in the domain: {why}")
        return domain.exact_point(at)

    def value(self, point: dict, digits: int = 30, of: str | None = None):
        """(inputs, value of one part) at a point; of: the part (default: the entry's main one)."""
        name = of or self.primary
        if name not in self.parts:
            raise SpecError(f"this entry has no part {str(name)[:30]!r}; it has {', '.join(self.parts)}")
        p = {k: X.as_fraction(v) if X.as_fraction(v) is not None else v for k, v in point.items()}
        with X.limits(POINT_TERMS, POINT_SECONDS):
            v = self._value(self.parts[name], p, (digits, digits))
        with mp.workdps(digits):
            return {k: p[k] for k in p}, (+_mpf(v.q) if v.exact else +v.hi)

    # ------------------------------------------------------------------------------- evaluation
    def _env(self, point: dict) -> dict:
        if self._consts is None:
            vals = constant_values()
            self._consts = {c: vals[c] for c in self.constants}
        return {**self._consts, **point}

    def _value(self, expr, point: dict, digits=DIGITS, size: bool = False) -> Value:
        """Exact where the expression and the point allow, else at both precisions. Raises X.ExactError (no value
        here), X.TooMuchWork (not computed)."""
        if not self.constants or not ({s.name for s in expr.free_symbols} & set(self.constants)):
            q = X.exact_or_none(expr, point)
            if q is not None:
                return Value(q=q)
        env = self._env(point)
        try:
            lo = X.evaluate(expr, env, digits[0])
            hi = X.evaluate(expr, env, digits[1]) if digits[1] != digits[0] else lo
        except X.ExactError:
            raise
        except (ZeroDivisionError, ValueError, OverflowError, TypeError, ArithmeticError, mp.libmp.NoConvergence) as exc:
            raise X.ExactError(f"{type(exc).__name__}: {str(exc)[:120]}") from None
        if not (isinstance(hi, mp.mpf) and mp.isfinite(hi) and mp.isfinite(lo)):
            raise X.ExactError(f"no finite value ({mp.nstr(hi, 8)})")
        return Value(lo=lo, hi=hi, size=self._size(expr, env) if size else None)

    def _size(self, expr, env):
        """The size of an expression's terms: for a sum, the sum of the sizes of its terms. 'Equal to 1e-40' is
        measured against this, so that sin(x)^2 + cos(x)^2 - 1 = 0 holds although its value is all rounding."""
        if not expr.is_Add:
            return None
        with mp.workdps(DIGITS[0]):
            try:
                return mp.fsum(abs(X.evaluate(a, env, 20)) for a in expr.args)
            except Exception:  # noqa: BLE001 - no size, no slack
                return None

    def _compare(self, a, b, point: dict) -> dict:
        """Both values at a point and their signed difference b - a, decided exactly or to 50 digits.
        {"exact": bool, "a": Value, "b": Value, "sign": -1 | 0 | 1, "difference": float (relative)}; sign 0 means
        equal exactly, or equal within 1e-40 of the size of the terms."""
        va, vb = self._value(a, point), self._value(b, point)
        if va.exact and vb.exact:
            d = vb.q - va.q
            scale = max(abs(va.q), abs(vb.q))
            return {"exact": True, "a": va, "b": vb, "sign": (d > 0) - (d < 0),
                    "difference": float(abs(d) / scale) if scale else 0.0}
        with mp.workdps(DIGITS[1] + 10):
            x, y = va.best, vb.best
            d = y - x
            scale = max(abs(x), abs(y))
            if abs(d) > EQUAL * scale:                     # maybe a cancelling sum: measure against its terms
                env = self._env(point)
                for v, e in ((va, a), (vb, b)):
                    if not v.exact:
                        v.size = self._size(e, env)
                scale = max(scale, va.size or 0, vb.size or 0)
            tie = abs(d) <= EQUAL * scale
            return {"exact": False, "a": va, "b": vb, "sign": 0 if tie else (1 if d > 0 else -1),
                    "difference": float(abs(d) / scale) if scale else 0.0}

    def _points(self) -> dict:
        if getattr(self, "_pts", None) is None:
            try:
                self._pts = self.domain.points(self.seed)
            except DomainError as exc:
                raise SpecError(str(exc)) from None
        return self._pts

    # ------------------------------------------------------------------------------- shared checks
    def _start(self) -> tuple[list, callable]:
        checks = []

        def add(name, ok, note):
            checks.append({"check": name, "passed": bool(ok), "note": str(note)[:600]})
        add("parses with only the declared names", True, f"{len(self.names)} names")
        bad = name_problems(self.data)
        add("id, fields and link targets are well-formed names", not bad,
            "; ".join(bad)[:300] if bad else "lower-case letters, digits and hyphens, 3 to 60 characters")
        return checks, add

    def _dimensions(self, extra: dict | None = None) -> dict:
        d = {i["name"]: _unit(unit_of(i)) for i in self.inputs}
        d.update({c: _unit(CONSTANTS[c][1]) for c in self.constants})
        d.update(extra or {})
        return d

    def _units(self, add, groups: list[tuple[str, list]], extra: dict | None = None, target: str | None = None):
        """Units: within each group every expression has the same units (and the target's, if given)."""
        try:
            d = self._dimensions(extra)
            for label, exprs in groups:
                got = [_dims(e, d) for e in exprs]
                want = _unit(target) if target is not None else got[0]
                if any(g != want for g in got):
                    raise SpecError(f"{label}: the units do not agree")
            pure = all(v == ZERO for v in d.values()) and (target is None or _unit(target) == ZERO)
            add("units are consistent", True, "every quantity is a pure number: there are no units to convert"
                if pure else "; ".join(label for label, _ in groups))
        except (SpecError, X.ExactError, ValueError) as exc:
            add("units are consistent", False, str(exc)[:300])

    def _published(self, add, expr_of, values: list, default: str | None = None) -> int:
        """Published values: each reproduced (exactly when it is given as a whole number or a fraction and the
        definition is exact there, else to its tolerance) and each with its source. Returns how many come from an
        outside source."""
        outside = 0
        for kv in values:
            src = kv.get("source") if isinstance(kv, dict) else None
            label = f"published value ({str(src or 'no source')[:120]})"
            try:
                part = kv.get("of", default)
                expr, dom = expr_of(part)
                p = self.exact_point(kv["at"], ranges=False, domain=dom)
                with X.limits(POINT_TERMS, POINT_SECONDS):
                    v = self._value(expr, p)
                want = kv["value"]
                given = X.as_fraction(want) if isinstance(want, (int, str)) else None
                if isinstance(want, str) and given is None:
                    raise SpecError(f"the value {want[:30]!r} is not a number or a fraction")
                if given is not None and v.exact and "tolerance" not in kv:
                    ok, note = v.q == given, f"exact {_short(v.q)} vs published {want} (compared exactly)"
                else:
                    with mp.workdps(40):
                        w = _mpf(given) if given is not None else mp.mpf(want)
                        rel = float(abs(v.best / w - 1)) if w != 0 else float(abs(v.best))
                    tol = _tolerance(kv.get("tolerance", 1e-4), MAX_VALUE_TOLERANCE)
                    ok, note = rel <= tol, f"exact {_short(v.best)} vs published {want} ({rel:.1e}, allowed {tol:g})"
                add(label, ok and bool(src), note)
                outside += bool(ok and outside_source(src))
            except Exception as exc:  # noqa: BLE001 - a value that cannot be computed fails its check
                add(label, False, f"{type(exc).__name__}: {str(exc)[:200]}")
        return outside

    def _finish(self, checks, status: dict, not_checked: list) -> dict:
        passed = all(c["passed"] for c in checks)
        if not passed and status.get("level") != "refuted":
            # what the computation found stays on record ("finding"); the entry itself is not established
            status = {**status, "level": "not established", "finding": status.get("summary"),
                      "summary": "Not established: failed " + "; ".join(c["check"] for c in checks if not c["passed"])[:300]}
        status["domain"] = self.domain.describe() if self.inputs else "no inputs"
        proof = self.data.get("proof")
        if isinstance(proof, dict) and proof.get("source") and status["level"] in ("checked", "proven in part"):
            status["published_proof"] = {"source": str(proof["source"])[:300], "checked_by_nullius": False}
            status["summary"] += f" A published proof is cited ({str(proof['source'])[:160]}); Nullius has not checked it."
        if not_checked:
            status["not_checked"] = not_checked
        return {"id": self.id, "kind": self.kind, "passed": passed, "checks": checks, "status": status}

    def judge_test(self, test: dict) -> tuple[str, str]:
        """A reviewer's test, computed: ("stands" | "refuted" | "untested", note). {"at", "value" | "form", "of"}: the
        named part's value there against the reviewer's; kinds with a statement also take {"at", "fails": true} (a
        point of the domain where the reviewer says the statement is false)."""
        if "value" not in test and "form" not in test:
            return "untested", "the test gives no value or law"
        _, y = self.value(test["at"], 30, test.get("of"))
        if "value" in test:
            want = _mpf(X.as_fraction(test["value"])) if X.as_fraction(test["value"]) is not None else mp.mpf(test["value"])
        else:
            want = X.evaluate(self._parse(test["form"], set(test["at"]) - self.names),
                              self._env({k: X.as_fraction(v) for k, v in test["at"].items()}), 30)
        rel = float(abs(y / want - 1)) if want != 0 else float(abs(y))
        return ("refuted" if rel <= 1e-3 else "stands"), f"the spec gives {mp.nstr(y, 15)} ({rel:.1e} from the test)"


# ------------------------------------------------------------------------------------------------ statements
class _Statement(MathSpec):
    """An entry that claims a relation between two expressions over a domain: identity, inequality, closed form."""
    relation = "="
    a_name, b_name = "lhs", "rhs"

    def texts(self) -> dict:
        return {self.a_name: self._text[0], self.b_name: self._text[1], "relation": self.relation}

    def holds(self, sign: int) -> bool | None:
        """Whether the relation holds given the sign of rhs - lhs (0: equal to 40 digits or exactly); None: a strict
        inequality that 50 digits cannot decide."""
        r = self.relation
        if r == "=":
            return sign == 0
        if r == "<=":
            return sign >= 0
        if r == ">=":
            return sign <= 0
        return sign > 0 if r == "<" else sign < 0

    def _judge(self, point: dict) -> dict:
        c = self._compare(self.parts[self.a_name], self.parts[self.b_name], point)
        ok = self.holds(c["sign"])
        if c["sign"] == 0 and not c["exact"] and self.relation in ("<", ">"):
            ok = None                                      # indistinguishable at 50 digits: not a pass, not a refutation
        c["holds"] = ok
        return c

    def judge_test(self, test: dict) -> tuple[str, str]:
        if "value" in test or "form" in test:
            return super().judge_test(test)
        if test.get("fails") is not True:
            return "untested", "the test gives no value, law or claim that the statement fails"
        p = self.exact_point(test["at"])                   # a claimed counterexample must be a point of the domain
        with X.limits(POINT_TERMS, POINT_SECONDS):
            c = self._judge(p)
        if c["holds"]:
            return "refuted", "the statement holds at the reviewer's point"
        return "stands", f"at {show(test['at'])}: {self.a_name} = {_short(c['a'].best)}, {self.b_name} = {_short(c['b'].best)}"

    def _sweep(self) -> dict:
        """The statement at every point of the domain's list, then the probes, within the time allowed."""
        pts = self._points()
        out = {"total": 0, "exact": 0, "digits": 0, "ties": 0, "unstable": [], "worst_stable": 0.0, "skipped": 0,
               "undecided": [], "errors": [], "counterexample": None, "margins": [], "largest_difference": 0.0,
               "finite": pts["finite"], "integers_up_to": pts["integers_up_to"], "probes": 0, "not_reached": 0,
               "window_skipped": 0}
        deadline = X.clock() + SPEC_SECONDS
        with X.limits(seconds=SPEC_SECONDS):
            for kind, plist in (("points", pts["points"]), ("probes", pts["probes"])):
                for i, p in enumerate(plist):
                    if X.clock() >= deadline:       # (a slow special function is not stopped mid-value)
                        out["not_reached"] += len(plist) - i
                        break
                    try:
                        with X.limits(POINT_TERMS, POINT_SECONDS if kind == "points" else 5):
                            c = self._judge(p)
                    except X.TooMuchWork as exc:
                        # out of time, for the whole check or for one point of the window: the rest is not reached,
                        # and the entry fails (a result must not depend on how fast the machine is)
                        if X.clock() >= deadline or (exc.out_of_time and kind == "points"):
                            out["not_reached"] += len(plist) - i
                            break
                        out["skipped"] += 1                # this one point costs too much: not computed, not counted
                        out["window_skipped"] += kind == "points"
                        if kind == "points" and out["total"] == 0 and out["skipped"] >= 5:
                            # not even the first points can be computed: the rest would only burn the same time
                            out["errors"].append("the statement costs too much to evaluate, even at the first "
                                                 f"{out['skipped']} points of its domain")
                            return out
                        continue
                    except (X.ExactError, SpecError) as exc:
                        if kind == "probes":               # a far point this arithmetic cannot reach (a sum of a
                            out["skipped"] += 1            # million terms): not computed, not counted
                        else:
                            out["errors"].append(f"no value at {show(p)}: {str(exc)[:120]}")
                            if len(out["errors"]) >= 25:   # the entry has failed: the other points add nothing
                                out["not_reached"] += len(plist) - i - 1
                                return out
                        continue
                    out["total"] += 1
                    out["probes"] += kind == "probes"
                    out["exact" if c["exact"] else "digits"] += 1
                    for v in (c["a"], c["b"]):
                        s = v.stable()
                        out["worst_stable"] = max(out["worst_stable"], s)
                        if s > STABLE and len(out["unstable"]) < 3:
                            out["unstable"].append(f"{show(p)} ({s:.1e})")
                    if self.relation == "=":
                        out["largest_difference"] = max(out["largest_difference"], c["difference"])
                    elif c["sign"] == 0:
                        out["ties"] += 1
                    if c["holds"] is None:
                        out["undecided"].append(show(p))
                    elif not c["holds"] and out["counterexample"] is None:
                        out["counterexample"] = self._counter(p, c)
                    if self.domain.reals:
                        out["margins"].append((self._margin(c["a"].best, c["b"].best), i, kind))
        return out

    def _margin(self, x, y) -> float:
        """How far the statement is from failing, given its two values: below 0 it fails. Measured against
        |x| + |y| + 1, so that it still slopes towards a failure when one side is 0 (0 <= f(x))."""
        with mp.workdps(20):
            scale = abs(x) + abs(y) + 1
            if self.relation == "=":
                return float(-abs(y - x) / scale)
            return float((-1 if self.relation in (">=", ">") else 1) * (y - x) / scale)

    def _counter(self, p: dict, c: dict) -> dict:
        said = lambda v: _short(v.q) if v.exact else _short(v.hi, 25)
        return {"at": {k: number(v) for k, v in p.items()}, self.a_name: said(c["a"]), self.b_name: said(c["b"]),
                "computed": "exactly" if c["exact"] else "to 50 digits"}

    def _search(self, sweep: dict) -> int:
        """From the points where the statement came closest to failing, step each real input towards failure. Returns
        the number of further points evaluated; a counterexample found is written into sweep."""
        if not self.domain.reals or sweep["counterexample"]:
            return 0
        pts = self._points()
        starts = [(pts["points"] if kind == "points" else pts["probes"])[i]
                  for _, i, kind in sorted(sweep["margins"])[:4]]
        a, b = self.parts[self.a_name], self.parts[self.b_name]
        tried = 0

        def margin(p):
            """How far the statement is from failing at p (below 0: it fails), cheaply, at 20 digits."""
            env = self._env(p)
            return self._margin(X.evaluate(a, env, 20), X.evaluate(b, env, 20))
        try:
            with X.limits(seconds=20):
                stop = X.clock() + 20
                for start in starts:
                    if X.clock() >= stop:
                        break
                    cur, best = dict(start), None
                    for n in self.domain.reals:
                        lo, hi = self.domain.lo[n], self.domain.hi[n]
                        step = ((hi - lo) / 8) if lo is not None and hi is not None and hi > lo else max(abs(cur[n]), 1) / 4
                        for _ in range(14):
                            for cand in (cur[n] + step, cur[n] - step):
                                q = {**cur, n: Fraction(cand).limit_denominator(10 ** 9)}
                                if self.domain.why_not(q) is not None:
                                    continue
                                tried += 1
                                try:
                                    with X.limits(POINT_TERMS, 5):
                                        m = margin(q)
                                        if best is None:
                                            best = margin(cur)
                                        if m < best:
                                            best, cur = m, q
                                            if m < (-1e-30 if self.relation == "=" else 0):
                                                c = self._judge(q)
                                                if c["holds"] is False:
                                                    sweep["counterexample"] = self._counter(q, c)
                                                    return tried
                                except X.TooMuchWork:
                                    raise
                                except Exception:  # noqa: BLE001 - no value at a trial point: try the next
                                    continue
                            step /= 2
        except X.TooMuchWork:
            pass
        return tried

    def _outside(self) -> dict:
        """The statement just outside its domain: how many such points were tried, and where it fails there."""
        tried, fails = 0, []
        try:
            with X.limits(seconds=15):
                stop = X.clock() + 15
                for p in self.domain.outside(self.seed, self._points()["points"]):
                    if X.clock() >= stop:
                        break
                    try:
                        with X.limits(50_000, 3):
                            c = self._judge(p)
                    except (X.ExactError, SpecError):
                        continue                           # no value out there: says nothing
                    tried += 1
                    if c["holds"] is False and len(fails) < 3:
                        fails.append({k: number(v) for k, v in p.items()})
        except X.TooMuchWork:
            pass
        return {"probed": tried, "fails_at": fails}

    def _prove(self, sweep: dict) -> dict | None:
        """A proof, where one exists: exhaustion of a finite domain, or the polynomial identity theorem."""
        clean = not sweep["errors"] and not sweep["skipped"] and not sweep["not_reached"] and not sweep["undecided"] \
            and not sweep["counterexample"]
        if sweep["finite"] and clean and sweep["exact"] == sweep["total"]:
            return {"level": "proven", "method": "exhaustion",
                    "text": f"the domain has {sweep['total']} point(s) and the statement holds, in exact arithmetic, "
                            "at every one"}
        if self.relation != "=" or self.constants:
            return None
        a, b = self.parts[self.a_name], self.parts[self.b_name]
        dom = self.domain
        lows = {n: (None if dom.lo[n] is None else int(dom.lo[n])) for n in dom.integers}
        pr = polyproof.prove_equal(a, b, dom.names, dom.kind, lows)
        if pr:
            return {"level": "proven", "method": "polynomial identity", "degrees": pr["degrees"],
                    "grid_points": pr["grid_points"],
                    "text": "both sides are polynomials in " + ", ".join(dom.names) + " (of degree at most "
                            + ", ".join(f"{d} in {v}" for v, d in pr["degrees"].items()) + "); they agree, in exact "
                            f"arithmetic, at all {pr['grid_points']} point(s) of a grid with one more value of each "
                            "variable than its degree, and two such polynomials that agree there are the same polynomial"}
        if dom.integers and dom.reals:                      # for each tuple of whole numbers: a polynomial identity
            from itertools import product
            width = max(int(40 ** (1 / len(dom.integers))) - 1, 2)
            tuples = [t for t in product(*[dom._window(n, width) for n in dom.integers])
                      if dom._feasible_ints(dict(zip(dom.integers, t)))]
            done, budget = [], polyproof.MAX_GRID
            for t in tuples:
                fixed = {n: Fraction(v) for n, v in zip(dom.integers, t)}
                pr = polyproof.prove_equal(a, b, dom.reals, dom.kind, {}, fixed, max_grid=min(budget, 2000))
                if not pr:
                    break
                budget -= pr["grid_points"]
                done.append(t)
                if budget <= 0:
                    break
            if len(done) >= 2:
                first, last = (show(dict(zip(dom.integers, t))) for t in (done[0], done[-1]))
                return {"level": "proven in part", "method": "polynomial identity, one for each whole-number input",
                        "proven_for": len(done), "first": first, "last": last,
                        "text": f"for each of the {len(done)} choice(s) of the whole-number input(s) from {first} to "
                                f"{last}, both sides are polynomials in {', '.join(dom.reals)} that agree, in exact "
                                "arithmetic, on a grid large enough to force them to be the same polynomial"}
        return None

    def _statement_checks(self, add, not_checked: list) -> dict:
        """The sweep, the search, the probe outside and the proof search; adds the checks; returns the status."""
        A, B, rel = self.a_name, self.b_name, self.relation
        said = f"{A} {rel} {B}"
        try:
            sweep = self._sweep()
        except SpecError as exc:
            add(f"{said} at every point checked", False, str(exc)[:300])
            return {"level": "not established", "summary": f"Not established: {str(exc)[:200]}"}
        searched = self._search(sweep)
        n, cx = sweep["total"], sweep["counterexample"]
        enough = n >= (1 if sweep["finite"] else MIN_POINTS)
        counted = (f"{n} point(s): {sweep['exact']} exactly, in fractions, and {sweep['digits']} to 50 digits"
                   + (f"; {sweep['skipped']} far point(s) too costly to compute, not counted" if sweep["skipped"] else "")
                   + (f"; {sweep['not_reached']} point(s) not reached in the time allowed" if sweep["not_reached"] else ""))
        if cx:
            add(f"{said} at every point checked", False,
                f"fails at {show(cx['at'])}: {A} = {cx[A]}, {B} = {cx[B]} ({cx['computed']})")
        elif sweep["errors"]:
            add(f"{said} at every point checked", False, "; ".join(sweep["errors"][:3])
                + " (a point of the domain where a side has no value: correct the domain or the expression)")
        elif sweep["not_reached"]:
            add(f"{said} at every point checked", False,
                f"the check ran out of computing time before every point was reached ({counted}): write the "
                "expressions in a form that evaluates faster")
        elif sweep["undecided"]:
            add(f"{said} at every point checked", False,
                f"at {sweep['undecided'][0]} the two sides are equal to 40 digits: a strict inequality is not decided there")
        else:
            add(f"{said} at every point checked", enough, counted if enough else
                f"only {n} point(s) could be evaluated; at least {MIN_POINTS} are needed ({counted})")
        add("values are stable: exact, or the same at 30 and 50 digits", not sweep["unstable"],
            f"differs at {'; '.join(sweep['unstable'])}" if sweep["unstable"] else
            f"{sweep['exact']} exact; {sweep['digits']} to digits, largest difference {sweep['worst_stable']:.1e}")
        if self.domain.reals:
            add("a search from the closest points finds no counterexample", not cx,
                f"{searched} further point(s) tried" + (f"; fails at {show(cx['at'])}" if cx else ""))
        else:
            not_checked.append("counterexample search between the points: there are no real inputs to move; every "
                               "whole number of the window was evaluated instead")
        outside = self._outside() if not cx else {"probed": 0, "fails_at": []}
        upto = sweep["integers_up_to"]
        status = {"points": {"total": n, "exact": sweep["exact"], "to_50_digits": sweep["digits"],
                             "skipped": sweep["skipped"], "not_reached": sweep["not_reached"], "searched": searched},
                  "integers_up_to": upto, "outside_domain": outside}
        if self.relation != "=":
            status["equal_at"] = sweep["ties"]
        if cx:
            status.update(level="refuted", counterexample=cx,
                          summary=f"Refuted: at {show(cx['at'])}, {A} = {cx[A]} and {B} = {cx[B]} ({cx['computed']}).")
            return status
        proof = None
        if enough:
            try:
                with X.limits(terms=3_000_000, seconds=25):   # a proof search that does not finish proves nothing
                    proof = self._prove(sweep)
            except X.TooMuchWork:
                proof = None
        whole = ""
        if upto and not sweep["window_skipped"] and not sweep["not_reached"]:
            first = {k: min(p[k] for p in self._points()["points"]) for k in upto}
            whole = (", including every whole-number choice " + " and ".join(
                f"{k} from {first[k]} to {m}" for k, m in upto.items())
                + (" allowed by the constraints" if self.domain.constraints else ""))
        checked = (f"{said} holds at all {n} points checked ({sweep['exact']} exactly, in fractions; "
                   f"{sweep['digits']} to 50 digits){whole}"
                   + (f"; a search of {searched} further points found no counterexample" if searched else "")
                   + (f"; {sweep['skipped'] + sweep['not_reached']} further point(s) of the list could not be "
                      "computed in the time allowed and are not counted" if sweep["skipped"] + sweep["not_reached"]
                      else ""))
        if proof and proof["level"] == "proven":
            status.update(level="proven", method=proof["method"], proof=proof,
                          summary=f"Proven by Nullius ({proof['method']}): {proof['text']}.")
        elif proof:
            status.update(level="proven in part", method=proof["method"], proof=proof,
                          summary=f"Proven in part ({proof['method']}): {proof['text']}. Beyond that, checked, not "
                                  f"proven: {checked}.")
        else:
            status.update(level="checked", method="numerical check",
                          summary=f"Checked, not proven: {checked}. A numerical check is not a proof.")
        if outside["fails_at"]:
            status["summary"] += (f" Outside the stated domain the statement fails (at "
                                  f"{show(outside['fails_at'][0])}): the domain is part of the claim.")
        return status

    def _source_check(self, add, block: dict, what: str):
        add(f"anchored: the {what} has an outside source", outside_source(block.get("source")),
            str(block.get("source") or "no source given")[:200] if outside_source(block.get("source")) else
            f"every {what} needs the book, paper or table it is taken from (not 'derived from the definition')")


class Identity(_Statement):
    kind, required = "identity", ("inputs", "identity")
    primary = "lhs"

    def _setup(self):
        st = self.data[self.kind]
        if not isinstance(st, dict) or not all(isinstance(st.get(k), str) for k in ("lhs", "rhs")):
            raise SpecError(f"'{self.kind}' needs \"lhs\" and \"rhs\"")
        self._text = (st["lhs"], st["rhs"])
        self.parts = {"lhs": self._parse(st["lhs"]), "rhs": self._parse(st["rhs"])}
        if not self.inputs:
            raise SpecError("a statement about no inputs is a number, not an identity: give it as a closed form")

    def validate(self, digits=DIGITS, samples: int = 5) -> dict:
        checks, add = self._start()
        not_checked: list = []
        self._units(add, [("the two sides", [self.parts["lhs"], self.parts["rhs"]])])
        defn = [re.sub(r"\s+", "", t) for t in self._text]
        add("the two sides are different expressions", defn[0] != defn[1],
            "a statement whose sides are written the same says nothing" if defn[0] == defn[1] else "they differ")
        status = self._statement_checks(add, not_checked)
        self._source_check(add, self.data[self.kind], self.kind)
        self._extra(add, not_checked)
        vals = self.data.get("known_values", [])
        if vals:
            self._published(add, lambda of: (self.parts[of or "lhs"], self.domain), vals)
        return self._finish(checks, status, not_checked)

    def _extra(self, add, not_checked):
        pass


class Inequality(Identity):
    kind, required = "inequality", ("inputs", "inequality")

    def _setup(self):
        super()._setup()
        self.relation = self.data[self.kind].get("relation", "<=")
        if self.relation not in OPPOSITE:
            raise SpecError("an inequality's relation is one of <=, <, >=, >")

    def _extra(self, add, not_checked):
        eq = self.data[self.kind].get("equality")
        if not eq:
            not_checked.append("tightness: no point of equality is stated")
            return
        for item in eq if isinstance(eq, list) else [eq]:
            try:
                p = self.exact_point(item["at"])
                with X.limits(POINT_TERMS, POINT_SECONDS):
                    c = self._compare(self.parts["lhs"], self.parts["rhs"], p)
                add(f"tight: equality at {show(item['at'])}", c["sign"] == 0 and self.relation in ("<=", ">="),
                    ("the two sides are equal " + ("exactly" if c["exact"] else "to 40 digits")) if c["sign"] == 0 else
                    f"lhs = {_short(c['a'].best)}, rhs = {_short(c['b'].best)}: not equal there")
            except Exception as exc:  # noqa: BLE001
                add("tight: equality at the stated point", False, f"{type(exc).__name__}: {str(exc)[:200]}")


class ClosedForm(_Statement):
    kind, required = "closed-form", ("target", "inputs", "exact", "closed_form")
    primary = "definition"
    a_name, b_name = "definition", "closed_form"

    def _setup(self):
        ex, cf = self.data["exact"], self.data["closed_form"]
        if not (isinstance(ex, dict) and isinstance(ex.get("expression"), str) and isinstance(cf, dict)
                and isinstance(cf.get("expression"), str)):
            raise SpecError("a closed form needs exact.expression (the definition) and closed_form.expression")
        self._text = (ex["expression"], cf["expression"])
        self.parts = {"definition": self._parse(ex["expression"]), "closed_form": self._parse(cf["expression"])}

    def validate(self, digits=DIGITS, samples: int = 5) -> dict:
        checks, add = self._start()
        not_checked: list = []
        self._units(add, [("the definition and the closed form", list(self.parts.values()))],
                    target=unit_of(self.data["target"]))
        defn = [re.sub(r"\s+", "", t) for t in self._text]
        add("the closed form is a different expression from the definition", defn[0] != defn[1],
            "the closed form only restates the definition" if defn[0] == defn[1] else "they differ")
        if self.inputs:
            status = self._statement_checks(add, not_checked)
        else:                                               # a constant: one value, no domain to sweep
            try:
                with X.limits(POINT_TERMS, POINT_SECONDS):
                    c = self._judge({})
                add("definition = closed_form", bool(c["holds"]),
                    f"{_short(c['a'].best, 30)} against {_short(c['b'].best, 30)} ("
                    + ("exactly" if c["exact"] else "to 50 digits") + ")")
                status = ({"level": "proven", "method": "exact arithmetic",
                           "summary": "Proven by Nullius (exact arithmetic): both sides are the same fraction."}
                          if c["exact"] and c["holds"] else
                          {"level": "checked", "method": "numerical check",
                           "summary": "Checked, not proven: the two sides agree to 40 digits. A numerical check is "
                                      "not a proof."} if c["holds"] else
                          {"level": "refuted", "counterexample": self._counter({}, c),
                           "summary": "Refuted: the two sides differ."})
            except X.ExactError as exc:
                add("definition = closed_form", False, str(exc)[:200])
                status = {"level": "not established", "summary": "Not established."}
        self._source_check(add, self.data["closed_form"], "closed form")
        vals = self.data.get("known_values", [])
        outside = self._published(add, lambda of: (self.parts[of or "definition"], self.domain), vals)
        add("anchored: at least one published value from an outside source", outside >= 1,
            f"{outside} of {len(vals)} published value(s) reproduced and from an outside source (a term of the "
            "sequence from a table such as the OEIS, a handbook or a paper)")
        return self._finish(checks, status, not_checked)


# ------------------------------------------------------------------------------------------------ distributions
class Distribution(MathSpec):
    kind, required = "distribution", ("variate", "parameters")
    primary = "cdf"

    def _inputs(self):
        return self.data.get("parameters", [])

    def _setup(self):
        d, v = self.data, self.data["variate"]
        if not (isinstance(v, dict) and is_symbol(v.get("name")) and isinstance(v.get("support"), list)
                and len(v["support"]) == 2):
            raise SpecError("'variate' needs a name and a support [low, high] (expressions in the parameters, or oo)")
        self.x = v["name"]
        if self.x in self.names:
            raise SpecError("the variate has the name of a parameter")
        self.discrete = v.get("domain", "real") in ("integer", "natural")
        if ("pmf" in d) == ("pdf" in d) or ("pmf" in d) != self.discrete:
            raise SpecError("give \"pmf\" for a whole-number variate or \"pdf\" for a real one (exactly one of them)")
        self.density = "pmf" if self.discrete else "pdf"
        with_x = {self.x}
        self.parts = {self.density: self._parse(d[self.density], with_x)}
        self._texts = {self.density: d[self.density]}
        if isinstance(d.get("cdf"), str):
            self.parts["cdf"] = self._parse(d["cdf"], with_x)
            self._texts["cdf"] = d["cdf"]
        self.undefined = set()
        for m in ("mean", "variance"):
            if m not in d:
                raise SpecError(f"a distribution states its {m}: an expression in the parameters, or \"undefined\"")
            if d[m] == "undefined":
                self.undefined.add(m)
            else:
                self.parts[m] = self._parse(d[m])
                self._texts[m] = d[m]
        self.support = [self._parse(str(s)) for s in v["support"]]
        self._texts["support"] = [str(s) for s in v["support"]]
        if "cdf" not in self.parts:
            self.primary = self.density
        # a point of the cdf or the density: the parameters and the variate
        self.full = Domain(self.inputs + [{"name": self.x, "domain": "integer" if self.discrete else "real",
                                           "range": ["-oo", "oo"]}], d.get("constraints"))

    def texts(self) -> dict:
        return self._texts

    def value(self, point: dict, digits: int = 30, of: str | None = None):
        name = of or self.primary
        if name in (self.density, "cdf") and self.x not in point:
            raise SpecError(f"a value of the {name} needs the variate {self.x} in 'at'")
        return super().value(point, digits, of)

    def grid(self, n: int) -> list[dict]:
        out = []
        for p in super().grid(n) if self.inputs else [{}]:
            theta = {k: X.as_fraction(v) for k, v in p.items()}
            hi = self._bounds(theta)[1]
            xs = [x for x in self._xs(theta) if hi is None or x < hi] or self._xs(theta)   # the cdf is for x below the top
            for x in xs[:: max(len(xs) // 3, 1)][:3]:
                out.append({**p, self.x: number(x)})
        return out[:n]

    def _bounds(self, theta: dict):
        """The support at a parameter point: (low, high) as fractions, None for an infinite end."""
        out = []
        for e in self.support:
            if _infinite(e):
                out.append(None)
                continue
            q = X.exact_or_none(e, theta)
            if q is None:
                raise SpecError("the ends of the support must be whole numbers or fractions of the parameters, or oo")
            out.append(q)
        if out[0] is not None and out[1] is not None and out[0] > out[1]:
            raise SpecError("the support is empty")
        return out

    def _total(self, expr, theta: dict, lo, hi, weight=None, digits=DIGITS) -> Value:
        """Sum (pmf) or integral (pdf) of expr * weight(x) over [lo, hi] of the variate. Exact for a finite sum of
        fractions; else at both precisions."""
        x = self.x
        if self.discrete:
            if lo is not None and hi is not None and hi - lo <= 5000:
                try:
                    tot = Fraction(0)
                    for k in range(int(lo), int(hi) + 1):
                        X._tick()
                        tot += X.exact(expr, {**theta, x: Fraction(k)}) * (weight(Fraction(k)) if weight else 1)
                    return Value(q=tot)
                except X.NotExact:
                    pass
            if lo is None:
                raise SpecError("a whole-number variate needs a support with a lowest value")

            def total(d):
                env = self._env(theta)
                with mp.workdps(d + X.GUARD):
                    base = {n: _mpf(v) if isinstance(v, Fraction) else v for n, v in env.items()}

                    def term(k):
                        X._tick()
                        return X._ev(expr, {**base, x: k}) * (weight(k) if weight else 1)
                    v = _direct_sum(term, _mpf(lo), d) if hi is None else None
                    if v is None:
                        v = X._nsum(term, _mpf(lo), mp.inf if hi is None else _mpf(hi))
                with mp.workdps(d):
                    return +v
        else:
            mid = self._middle(theta, lo, hi)

            def total(d):
                env = self._env(theta)
                with mp.workdps(d + X.GUARD):
                    base = {n: _mpf(v) if isinstance(v, Fraction) else v for n, v in env.items()}

                    def f(t):
                        X._tick()
                        return X._careful(expr, {**base, x: t}, t) * (weight(t) if weight else 1)
                    ends = [-mp.inf if lo is None else _mpf(lo)] + [_mpf(m) for m in mid] + \
                           [mp.inf if hi is None else _mpf(hi)]
                    v = mp.quad(f, ends)
                with mp.workdps(d):
                    return +v
        a = total(digits[0])
        b = total(digits[1]) if digits[1] != digits[0] else a
        if isinstance(b, mp.mpc) or not (mp.isfinite(a) and mp.isfinite(b)):
            raise X.ExactError("the total is not a finite real number")
        return Value(lo=a, hi=b)

    def _middle(self, theta, lo, hi) -> list:
        """Break points for the quadrature: around where the mass is (the stated mean and spread, if any)."""
        pts = []
        try:
            m = self._value(self.parts["mean"], theta, (20, 20)).best if "mean" in self.parts else None
            s = mp.sqrt(self._value(self.parts["variance"], theta, (20, 20)).best) if "variance" in self.parts else None
        except Exception:  # noqa: BLE001 - a guess at where to split, nothing more
            m = s = None
        if m is None:
            m = mp.mpf(0) if lo is None and hi is None else (_mpf(lo) + 1 if lo is not None and hi is None else
                                                              _mpf(hi) - 1 if lo is None else (_mpf(lo) + _mpf(hi)) / 2)
        s = s if s else mp.mpf(1)
        for c in (-8, -3, -1, 0, 1, 3, 8, 30):
            t = m + c * s
            if (lo is None or t > _mpf(lo)) and (hi is None or t < _mpf(hi)):
                pts.append(Fraction(mp.nstr(t, 8)))
        return sorted(set(pts))

    def _xs(self, theta: dict) -> list[Fraction]:
        """Variate values at which the cdf is compared with the summed or integrated density."""
        lo, hi = self._bounds(theta)
        if self.discrete:
            top = int(hi) if hi is not None else int(lo) + 40
            ks = list(range(int(lo), min(top, int(lo) + 40) + 1))
            return [Fraction(k) for k in ks]
        mid = self._middle(theta, lo, hi)
        inner = [m for m in mid if (lo is None or m > lo) and (hi is None or m < hi)]
        return inner[:8] or [Fraction(0)]

    def validate(self, digits=DIGITS, samples: int = 5) -> dict:
        checks, add = self._start()
        not_checked: list = []
        d, x, dens = self.data, self.x, self.density
        xu = {x: _unit(unit_of(d["variate"]))}
        try:
            dims = self._dimensions(xu)
            inv = tuple(-p for p in xu[x])
            if _dims(self.parts[dens], dims) != (ZERO if self.discrete else inv):
                raise SpecError(f"the {dens} must have the units of 1/{x}" if not self.discrete else
                                "a probability mass is a pure number")
            if "cdf" in self.parts and _dims(self.parts["cdf"], dims) != ZERO:
                raise SpecError("a cdf is a pure number")
            if "mean" in self.parts and _dims(self.parts["mean"], dims) != xu[x]:
                raise SpecError(f"the mean must have the units of {x}")
            if "variance" in self.parts and _dims(self.parts["variance"], dims) != tuple(2 * p for p in xu[x]):
                raise SpecError(f"the variance must have the units of {x} squared")
            for e in self.support:
                if not _infinite(e) and _dims(e, dims) != xu[x]:
                    raise SpecError(f"the support must have the units of {x}")
            add("units are consistent", True, "every quantity is a pure number: there are no units to convert"
                if all(v == ZERO for v in dims.values()) else f"{dens}, cdf, mean, variance and support against {x}")
        except (SpecError, X.ExactError, ValueError) as exc:
            add("units are consistent", False, str(exc)[:300])
        try:
            thetas = [{}]
            if self.inputs:                                # spread over the window, and the far ends of the ranges
                got = self.domain.points(self.seed, int_budget=8, real_points=10)
                thetas = got["points"][:: max(len(got["points"]) // 9, 1)][:9] + got["probes"][:3]
        except DomainError as exc:
            add("the parameters have a domain", False, str(exc)[:300])
            thetas = []
        res = {k: {"n": 0, "exact": 0, "worst": 0.0, "bad": []} for k in ("total", "sign", "cdf", "mean", "variance")}
        unstable, worst_stable = [], 0.0

        def record(key, v: Value, want, theta, where=""):
            """A computed total against what it should be (a fraction, or a Value)."""
            nonlocal worst_stable
            r = res[key]
            r["n"] += 1
            wv = want if isinstance(want, Value) else Value(q=Fraction(want))
            if v.exact and wv.exact:
                r["exact"] += 1
                ok, diff = v.q == wv.q, float(abs(v.q - wv.q))
            else:
                with mp.workdps(DIGITS[1]):
                    diff = float(abs(v.best - wv.best) / max(1, abs(wv.best)))
                ok = diff <= NORMALISED
            for val in (v, wv):
                if not val.exact:                           # a mean of 0 is all rounding: measured against 1
                    with mp.workdps(DIGITS[1]):
                        val.size = max(mp.mpf(1), abs(wv.best))
                s = val.stable()
                worst_stable = max(worst_stable, s)
                if s > float(mp.mpf(10) ** -18) and len(unstable) < 3:
                    unstable.append(f"{key} at {show(theta) or 'the only point'}{where} ({s:.1e})")
            r["worst"] = max(r["worst"], diff)
            if not ok and len(r["bad"]) < 2:
                r["bad"].append(f"at {show(theta) or 'the only point'}{where}: {_short(v.best, 22)} against "
                                f"{_short(wv.best, 22)}")
        try:
            with X.limits(seconds=SPEC_SECONDS):
                stop = X.clock() + SPEC_SECONDS
                for theta in thetas:
                    if X.clock() >= stop:
                        res["total"]["bad"].append("the checks did not finish in the time allowed")
                        break
                    try:
                        lo, hi = self._bounds(theta)
                        with X.limits(POINT_TERMS, POINT_SECONDS):
                            record("total", self._total(self.parts[dens], theta, lo, hi), 1, theta)
                        xs = self._xs(theta)
                        for xv in xs:                           # never negative, on the support
                            with X.limits(POINT_TERMS, 5):
                                v = self._value(self.parts[dens], {**theta, x: xv}, (20, 20))
                            res["sign"]["n"] += 1
                            if (v.q if v.exact else v.hi) < 0 and len(res["sign"]["bad"]) < 2:
                                res["sign"]["bad"].append(f"{dens} = {_short(v.best)} at {show({**theta, x: xv})}")
                        if "cdf" in self.parts:
                            inner = [v for v in xs if hi is None or v < hi]     # at the top end the cdf is 1
                            for xv in inner[:: max(len(inner) // 6, 1)]:
                                with X.limits(POINT_TERMS, POINT_SECONDS):
                                    part = self._total(self.parts[dens], theta, lo, xv)
                                    record("cdf", self._value(self.parts["cdf"], {**theta, x: xv}), part, theta,
                                           f", {x} = {xv}")
                        mean = None
                        if "mean" in self.parts:
                            with X.limits(POINT_TERMS, POINT_SECONDS):
                                mean = self._value(self.parts["mean"], theta)
                                record("mean", self._total(self.parts[dens], theta, lo, hi, weight=lambda t: t), mean, theta)
                        if "variance" in self.parts and mean is not None:
                            mu = mean.q if mean.exact else mean.hi
                            with X.limits(POINT_TERMS, POINT_SECONDS):
                                record("variance", self._total(self.parts[dens], theta, lo, hi,
                                                               weight=lambda t: (t - mu) ** 2),
                                       self._value(self.parts["variance"], theta), theta)
                    except X.TooMuchWork:
                        raise
                    except (X.ExactError, SpecError, ZeroDivisionError, ValueError, mp.libmp.NoConvergence) as exc:
                        res["total"]["bad"].append(f"at {show(theta)}: {type(exc).__name__}: {str(exc)[:120]}")
        except X.TooMuchWork as exc:
            res["total"]["bad"].append(f"the checks did not finish: {exc}")
        how = "sums" if self.discrete else "integrates"

        def told(key, what):
            r = res[key]
            if r["bad"]:
                return "; ".join(r["bad"])
            return f"{what} at {r['n']} point(s): {_how(r)}"
        add(f"the {dens} {how} to 1 over its support", res["total"]["n"] >= 1 and not res["total"]["bad"],
            told("total", f"total 1 at every parameter point checked,"))
        add(f"the {dens} is never negative on its support", res["sign"]["n"] >= 1 and not res["sign"]["bad"],
            "; ".join(res["sign"]["bad"]) or f"{res['sign']['n']} point(s) of the support")
        if "cdf" in self.parts:
            add(f"the cdf is the {'sum' if self.discrete else 'integral'} of the {dens} from the low end of the support",
                res["cdf"]["n"] >= 1 and not res["cdf"]["bad"], told("cdf", "agree"))
        else:
            not_checked.append("cdf: none is stated")
        for m in ("mean", "variance"):
            if m in self.parts:
                add(f"the {m} is its closed form", res[m]["n"] >= 1 and not res[m]["bad"],
                    told(m, f"the {m} computed from the {dens} agrees with the stated one"))
            elif m in self.undefined:
                not_checked.append(f"{m}: stated to be undefined; that it does not exist is not checked")
            if m == "variance" and "variance" in self.parts and "mean" not in self.parts:
                not_checked.append("variance: not checked without a stated mean")
        add("values are stable: exact, or the same at 30 and 50 digits", not unstable,
            f"differs: {'; '.join(unstable)}" if unstable else f"largest difference {worst_stable:.1e}")
        n_out = self._quantiles(add, d.get("quantiles", []))
        vals = d.get("known_values", [])
        n_out += self._published(add, lambda of: (self.parts[of or self.primary], self.full
                                                  if (of or self.primary) in (dens, "cdf") else self.domain),
                                 vals, self.primary)
        add("anchored: at least one table value (a quantile or a published value) from an outside source", n_out >= 1,
            f"{n_out} reproduced and from an outside source, of {len(d.get('quantiles', []))} quantile(s) and "
            f"{len(vals)} published value(s)")
        r = res["total"]
        status = {"level": "checked", "method": "numerical check",
                  "points": {"parameter_points": r["n"], "normalised_exactly_at": r["exact"]},
                  "summary": (f"Checked, not proven: at {r['n']} choice(s) of the parameters the {dens} {how} to 1 "
                              f"({_how(r)})"
                              + (", the cdf matches the summed or integrated density" if "cdf" in self.parts else "")
                              + "".join(f", the {m} matches its closed form" for m in ("mean", "variance")
                                        if m in self.parts)
                              + f"; {n_out} table value(s) from outside sources are reproduced. This is a check at "
                              "those points, not a proof for every value of the parameters.")}
        return self._finish(checks, status, not_checked)

    def _cdf_at(self, theta: dict, xv: Fraction) -> Value:
        lo, hi = self._bounds(theta)
        if hi is not None and xv >= hi:
            return Value(q=Fraction(1))
        if lo is not None and xv < lo:
            return Value(q=Fraction(0))
        if "cdf" in self.parts:
            return self._value(self.parts["cdf"], {**theta, self.x: xv})
        lo, _ = self._bounds(theta)
        return self._total(self.parts[self.density], theta, lo, xv)

    def quantile_check(self, at: dict, p, value, tolerance=None) -> tuple[bool, str]:
        """Is `value` the p-quantile at the parameters `at`? Decided from the cdf alone, which never decreases: for a
        real variate the cdf must pass p between value*(1 - tol) and value*(1 + tol); for a whole-number variate the
        quantile is the smallest k with cdf(k) >= p."""
        theta = self.exact_point(at, ranges=False)
        pq, vq = X.as_fraction(p), X.as_fraction(value)
        if pq is None or vq is None or not 0 < pq < 1:
            raise SpecError("a quantile needs a probability p strictly between 0 and 1 and a value")
        with X.limits(POINT_TERMS, POINT_SECONDS):
            if self.discrete:
                if vq.denominator != 1:
                    raise SpecError("the quantile of a whole-number variate is a whole number")
                at_k, below = self._cdf_at(theta, vq).best, self._cdf_at(theta, vq - 1).best
                ok = at_k >= _mpf(pq) > below
                return ok, f"cdf({vq - 1}) = {mp.nstr(below, 10)} < {p} <= cdf({vq}) = {mp.nstr(at_k, 10)}" if ok else \
                    f"cdf({vq - 1}) = {mp.nstr(below, 10)}, cdf({vq}) = {mp.nstr(at_k, 10)}: {vq} is not the smallest k with cdf >= {p}"
            tol = Fraction(repr(_tolerance(1e-4 if tolerance is None else tolerance, MAX_VALUE_TOLERANCE)))
            half = abs(vq) * tol if vq else tol
            a, b = self._cdf_at(theta, vq - half).best, self._cdf_at(theta, vq + half).best
            ok = a <= _mpf(pq) <= b
            return ok, (f"the cdf passes {p} between {mp.nstr(_mpf(vq - half), 10)} and {mp.nstr(_mpf(vq + half), 10)} "
                        f"(it runs from {mp.nstr(a, 10)} to {mp.nstr(b, 10)} there)")

    def _quantiles(self, add, items: list) -> int:
        outside = 0
        for q in items:
            src = q.get("source") if isinstance(q, dict) else None
            label = f"published quantile ({str(src or 'no source')[:120]})"
            try:
                ok, note = self.quantile_check(q["at"], q["p"], q["value"], q.get("tolerance"))
                add(label, ok and bool(src), note)
                outside += bool(ok and outside_source(src))
            except Exception as exc:  # noqa: BLE001
                add(label, False, f"{type(exc).__name__}: {str(exc)[:200]}")
        return outside

    def judge_test(self, test: dict) -> tuple[str, str]:
        if "p" in test and "value" in test:                 # a quantile from a table
            ok, note = self.quantile_check(test["at"], test["p"], test["value"], test.get("tolerance"))
            return ("refuted" if ok else "stands"), note
        return super().judge_test(test)


# ------------------------------------------------------------------------------------------------ statistics
class Statistic(MathSpec):
    kind, required = "statistic", ("target", "inputs", "exact", "distribution")
    primary = "statistic"

    def _setup(self):
        ex, dist = self.data["exact"], self.data["distribution"]
        if not (isinstance(ex, dict) and isinstance(ex.get("expression"), str)):
            raise SpecError("a statistic needs exact.expression")
        if not (isinstance(dist, dict) and isinstance(dist.get("name"), str) and dist["name"].strip()):
            raise SpecError("'distribution' names the distribution the statistic is stated to follow")
        self.parts = {"statistic": self._parse(ex["expression"])}
        self._texts = {"statistic": ex["expression"]}
        self.dist_params = {}
        params = dist.get("parameters") or {}
        if not isinstance(params, dict):
            raise SpecError("distribution.parameters maps each parameter of the distribution to an expression in the inputs")
        for k, v in params.items():
            if not is_symbol(k):
                raise SpecError(f"distribution parameter name {str(k)[:30]!r} is not a plain name")
            self.dist_params[k] = self._parse(str(v))
            self._texts[f"parameter:{k}"] = str(v)
        if dist.get("ref") is not None and not is_name(dist["ref"]):
            raise SpecError("distribution.ref must be a library id")

    def texts(self) -> dict:
        return self._texts

    def reference(self):
        """The library's spec of the stated distribution, if this spec sits in a library that has it."""
        ref = self.data["distribution"].get("ref")
        if not ref or self.path is None:
            return None
        here = Path(self.path).parent
        for cand in [here / f"{ref}.json"] + sorted(here.parent.glob(f"*/{ref}.json")):
            if cand.exists():
                try:
                    sp_ = Spec.load(cand)
                except Exception:  # noqa: BLE001 - an unreadable reference is no reference
                    return None
                return sp_ if isinstance(sp_, Distribution) else None
        return None

    def validate(self, digits=DIGITS, samples: int = 5) -> dict:
        checks, add = self._start()
        not_checked: list = []
        d, dist = self.data, self.data["distribution"]
        self._units(add, [("the statistic", [self.parts["statistic"]])], target=unit_of(d["target"]))
        try:
            dims = self._dimensions()
            for k, e in self.dist_params.items():
                _dims(e, dims)
        except (SpecError, X.ExactError, ValueError) as exc:
            add("the distribution's parameters have consistent units", False, str(exc)[:300])
        n = exact = costly = 0
        unstable, errors, worst = [], [], 0.0
        try:
            pts = self._points()
            with X.limits(seconds=SPEC_SECONDS):
                stop = X.clock() + SPEC_SECONDS
                for p in pts["points"][:200]:
                    if X.clock() >= stop:
                        errors.append("the check ran out of computing time before every point was reached")
                        break
                    try:
                        with X.limits(POINT_TERMS, POINT_SECONDS):
                            v = self._value(self.parts["statistic"], p)
                            for e in self.dist_params.values():
                                self._value(e, p, (20, 20))
                    except X.TooMuchWork:
                        costly += 1
                        if n == 0 and costly >= 5:
                            errors.append("the statistic costs too much to evaluate, even at the first points of its domain")
                            break
                        continue
                    except X.ExactError as exc:
                        errors.append(f"no value at {show(p)}: {str(exc)[:100]}")
                        continue
                    n += 1
                    exact += v.exact
                    worst = max(worst, v.stable())
                    if v.stable() > STABLE and len(unstable) < 3:
                        unstable.append(f"{show(p)} ({v.stable():.1e})")
        except (SpecError, X.TooMuchWork) as exc:
            errors.append(str(exc)[:200])
        add("the statistic has a value at every point of its domain checked", n >= 8 and not errors,
            "; ".join(errors[:3]) or f"{n} point(s), {exact} exactly, in fractions")
        add("values are stable: exact, or the same at 30 and 50 digits", not unstable,
            f"differs at {'; '.join(unstable)}" if unstable else f"largest difference {worst:.1e}")
        add("anchored: the stated distribution has an outside source", outside_source(dist.get("source")),
            str(dist.get("source") or "no source given")[:200])
        vals = d.get("known_values", [])
        outside = self._published(add, lambda of: (self.parts["statistic"], self.domain), vals)
        add("anchored: at least one worked value from an outside source", outside >= 1,
            f"{outside} of {len(vals)} published value(s) reproduced and from an outside source (a worked example in "
            "a textbook or a standard)")
        ref, crit, confirmed = self.reference(), d.get("critical_values", []), 0
        if dist.get("ref") and ref is None:
            not_checked.append(f"stated distribution: {dist['ref']} is not in this library, so no critical value could "
                               "be checked against it")
        elif not dist.get("ref"):
            not_checked.append("stated distribution: no library entry is named for it (distribution.ref)")
        if ref is not None:
            missing = {i["name"] for i in ref.inputs} - set(self.dist_params)
            add(f"the stated distribution ({ref.id}) gets every one of its parameters", not missing,
                f"missing: {', '.join(sorted(missing))}" if missing else ", ".join(
                    f"{k} = {v}" for k, v in (dist.get("parameters") or {}).items()) or "it has none")
            for c in crit:
                src = c.get("source") if isinstance(c, dict) else None
                label = f"published critical value ({str(src or 'no source')[:120]})"
                try:
                    p = {k: X.as_fraction(v) for k, v in c["at"].items()}
                    theta = {}
                    for k, e in self.dist_params.items():
                        q = X.exact_or_none(e, p)
                        if q is None:
                            raise SpecError(f"the parameter {k} is not a whole number or fraction at {show(c['at'])}")
                        theta[k] = number(q)
                    ok, note = ref.quantile_check(theta, c["p"], c["value"], c.get("tolerance"))
                    add(label, ok and bool(src), f"{ref.id} with {show(theta)}: {note}")
                    confirmed += bool(ok and outside_source(src))
                except Exception as exc:  # noqa: BLE001
                    add(label, False, f"{type(exc).__name__}: {str(exc)[:200]}")
        elif crit:
            not_checked.append(f"{len(crit)} critical value(s): not checked, for want of the distribution's entry")
        not_checked.append("that the statistic follows the stated distribution under the stated assumptions: this is a "
                           "theorem of statistics, cited, not checked here")
        status = {"level": "checked", "method": "numerical check",
                  "points": {"total": n, "exact": exact},
                  "stated_distribution": {"name": dist["name"], "ref": dist.get("ref"), "found": ref is not None,
                                          "critical_values_confirmed": confirmed},
                  "summary": (f"Checked, not proven: the formula evaluates at {n} point(s) of its domain and reproduces "
                              f"{outside} published value(s)"
                              + (f"; {confirmed} published critical value(s) agree with the library's {ref.id}"
                                 if ref is not None and crit else "")
                              + f". That it follows the {dist['name']} distribution is cited ("
                              f"{str(dist.get('source') or 'no source')[:120]}), not checked by Nullius.")}
        return self._finish(checks, status, not_checked)


CLASSES = {c.kind: c for c in (Identity, Inequality, ClosedForm, Distribution, Statistic)}
