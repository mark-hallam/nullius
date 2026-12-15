"""Formula specs: one JSON file per formula, the unit of the Nullius formula library.

A spec says what a formula computes, its exact definition (in nullius.exactlang, evaluated by Nullius to any
precision, never run as code), the limits and published values that anchor that definition, the formulas in use, its
lineage and its links. A spec that passes validate() becomes a library entry and, through to_pack(), a problem the
hunt can work on with no hand-written code: its exact points are computed from the definition.

    {"id": "bloch-gruneisen", "title": "...", "computes": "...", "fields": ["materials"],
     "target": {"name": "rho", "unit": "kg*m**3/(s**3*A**2)", "meaning": "resistivity"},
     "inputs": [{"name": "T", "unit": "K", "meaning": "temperature", "range": [1, 1000], "scale": "log"}, ...],
     "constants": ["k_B"],
     "exact": {"form": "explicit", "expression": "A*(T/Theta)^5*integral(t^5*exp(t)/(exp(t)-1)^2, t, 0, Theta/T)"}
         or {"form": "parametric", "parameter": "eta", "range": [-20, 40], "scale": "linear",
             "inputs": {"S": "k_B/e*(2*fermi(1, eta)/fermi(0, eta) - eta)"}, "target": "..."},
     "limits": [{"name": "high temperature", "at": {"T": 1000, "Theta": 100, "A": 1}, "form": "A*T/(4*Theta)",
                 "tolerance": 0.01}],
     "known_values": [{"at": {...}, "value": 124.43, "tolerance": 1e-4, "source": "..."}],
     "in_use": [{"name": "...", "expression": "...", "source": "..."}],
     "lineage": [{"stage": "...", "what": "...", "source": "..."}],
     "links": [{"to": "<library id>", "type": "uses | built on | limit of | same structure | ...", "note": "..."}],
     "sources": ["..."]}

An input may carry a domain (nullius.domains): {"name": "n", "domain": "integer", "range": [1, 200]} is a whole
number, "natural" a whole number >= 0, "probability" a real number in [0, 1]; "constraints": ["k <= n"] ties inputs
together. The points a check evaluates then respect them. A quantity without a "unit" is a pure number. A limit may be
given along a sequence instead of at one point: {"name": "large n", "as": {"n": "oo"}, "at": {<the other inputs>},
"form": "...", "tolerance": 1e-3}; the form must then approach the definition steadily along n = 16, 32, 64 ...
A spec with "kind": "identity" | "inequality" | "closed-form" | "distribution" | "statistic" is an entry of
mathematics or statistics, with its own format and checks: see nullius.kinds.

An input that counts things, or numbers them (slits, electrons, a quantum number), takes whole numbers only at every
point Nullius draws, declared or not: see Spec.counts. Every point it draws for a check or a test value is exact.

The six checks (validate): it parses with only the declared names; its units are consistent; it evaluates to the
same value at 30 and 50 digits; every stated limit holds; every published value is reproduced; and at least one
limit and one published value with its source are given, so the definition is anchored outside the spec itself.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np

from . import exactlang as X

# SI constants a spec may use: (value, unit, meaning). Values are exact strings, or expressions in exact ones, so that
# identities between them (R/F = k_B/e) hold to every digit: exact by definition since 2019, or CODATA 2022.
CONSTANTS = {
    "h": ("6.62607015e-34", "kg*m**2/s", "Planck constant"),
    "hbar": ("h/(2*pi)", "kg*m**2/s", "reduced Planck constant"),
    "k_B": ("1.380649e-23", "kg*m**2/(s**2*K)", "Boltzmann constant"),
    "e": ("1.602176634e-19", "A*s", "elementary charge"),
    "c": ("299792458", "m/s", "speed of light"),
    "N_A": ("6.02214076e23", "1/mol", "Avogadro constant"),
    "R": ("N_A*k_B", "kg*m**2/(s**2*K*mol)", "molar gas constant"),
    "F": ("N_A*e", "A*s/mol", "Faraday constant"),
    "G": ("6.67430e-11", "m**3/(kg*s**2)", "gravitational constant (CODATA 2022)"),
    "m_e": ("9.1093837139e-31", "kg", "electron mass (CODATA 2022)"),
    "m_p": ("1.67262192595e-27", "kg", "proton mass (CODATA 2022)"),
    "eps0": ("8.8541878188e-12", "s**4*A**2/(kg*m**3)", "vacuum permittivity (CODATA 2022)"),
    "mu0": ("1.25663706127e-6", "kg*m/(s**2*A**2)", "vacuum permeability (CODATA 2022)"),
    "sigma_SB": ("2*pi^5*k_B^4/(15*h^3*c^2)", "kg/(s**3*K**4)", "Stefan-Boltzmann constant"),
    "g_n": ("9.80665", "m/s**2", "standard gravity"),
}


@functools.lru_cache(maxsize=512)
def constant(name: str, digits: int = 60):
    """The constant's value to `digits` digits."""
    with mp.workdps(digits):
        names = set(CONSTANTS)
        env = {}
        for k in ("h", "k_B", "e", "c", "N_A"):
            env[k] = mp.mpf(CONSTANTS[k][0])
        return X.evaluate(X.parse(CONSTANTS[name][0], names), env, digits)


def constant_values(digits: int = 60) -> dict:
    return {k: constant(k, digits) for k in CONSTANTS}


N_DATA, N_DENSE, CYCLE = 80, 400, 4
SELF_MADE = re.compile(r"(computed|calculated|derived|evaluated|follows)\s+(directly\s+)?(from|with|using|by)\s+(the|this|"
                       r"its|our)?\s*(stated|spec|own|closed|definition|formula|exact|above|same)|identity of the "
                       r"definition|by definition", re.I)
NOT_CLOSED = {"integral", "nsum", "root", "fermi", "polylog", "lambertw"}
FLOOR = 1e-3


class SpecError(ValueError):
    pass


# An id, a field name and a link target name a file or folder of the library and appear in its pages and links: they
# are lower-case letters, digits and hyphens only, 3 to 60 characters, so that none can climb out of the library's
# folders, carry markup or impersonate another entry with look-alike characters.
NAME = re.compile(r"[a-z0-9-]{3,60}")
# A field is a category shown to readers ("condensed matter"): lower-case words, digits, spaces and hyphens; its folder
# is the same words joined by hyphens.
FIELD = re.compile(r"[a-z0-9][a-z0-9 -]{1,59}")


# A quantity's name (target, input, parameter) is printed into LaTeX, MathML and Lean: a plain identifier only.
SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,30}")


def is_symbol(x) -> bool:
    return isinstance(x, str) and SYMBOL.fullmatch(x) is not None


def unit_of(quantity: dict) -> str:
    """A quantity's unit; one declared without a unit is a pure number (no unit has to be invented for a count, a
    probability or an index)."""
    return quantity.get("unit", "1") if isinstance(quantity, dict) else "1"


def folder_of(field: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", field.lower()).strip("-")


def is_name(x) -> bool:
    return isinstance(x, str) and NAME.fullmatch(x) is not None


def name_problems(data: dict) -> list[str]:
    """Every id, field name and link target of a spec that is not a well-formed library name."""
    out = []
    if not is_name(data.get("id")):
        out.append(f"id {str(data.get('id'))[:80]!r} must match ^[a-z0-9-]{{3,60}}$")
    fields = data.get("fields")
    if not isinstance(fields, list) or not fields:
        out.append("fields must be a non-empty list")
    else:
        out += [f"field {str(f)[:80]!r} must match ^[a-z0-9][a-z0-9 -]{{1,59}}$" for f in fields
                if not (isinstance(f, str) and FIELD.fullmatch(f))]
    target = data.get("target")
    named = [("target", target.get("name") if isinstance(target, dict) else None)] \
        if "target" in data or data.get("kind") in (None, "formula") else []
    named += [("input", i.get("name") if isinstance(i, dict) else None) for i in (data.get("inputs") or [])]
    if data.get("kind") == "distribution":
        variate = data.get("variate")
        named.append(("variate", variate.get("name") if isinstance(variate, dict) else None))
        named += [("parameter", i.get("name") if isinstance(i, dict) else None) for i in (data.get("parameters") or [])
                  if isinstance(data.get("parameters"), list)]
    exact = data.get("exact")
    if isinstance(exact, dict) and exact.get("form") == "parametric":
        named.append(("parameter", exact.get("parameter")))
    out += [f"{kind} name {str(n)[:80]!r} must match ^[A-Za-z][A-Za-z0-9_]{{0,30}}$" for kind, n in named
            if not is_symbol(n)]
    links = data.get("links", [])
    if not isinstance(links, list):
        out.append("links must be a list")
    else:
        for link in links:
            to = link.get("to") if isinstance(link, dict) else None
            if not is_name(to):
                out.append(f"link target {str(to)[:80]!r} must be a library id matching ^[a-z0-9-]{{3,60}}$")
    return out


# ------------------------------------------------------------------------------------------------- units
def _unit(text: str) -> tuple:
    from .units import parse_unit
    return tuple(Fraction(int(x.p), int(x.q)) if hasattr(x, "p") else Fraction(x) for x in parse_unit(text))


ZERO = (Fraction(0),) * 7


def _dims(e, d: dict):
    """Dimension of an exactlang tree; variables bound by integral / nsum / root are dimensionless."""
    import sympy as sp
    if e.is_Symbol:
        return d.get(e.name, ZERO)
    if e.is_Number or e in (sp.pi, sp.E, sp.EulerGamma, sp.oo):
        return ZERO
    if e.is_Add:
        ds = [_dims(a, d) for a in e.args]
        for a, x in zip(e.args[1:], ds[1:]):
            if x != ds[0]:
                raise SpecError(f"adds quantities of different units (term {str(a)[:50]})")
        return ds[0]
    if e.is_Mul:
        out = ZERO
        for a in e.args:
            out = tuple(p + q for p, q in zip(out, _dims(a, d)))
        return out
    if e.is_Pow:
        base, ex = e.args
        db = _dims(base, d)
        if ex.is_number:                                 # (3/2) parsed unevaluated is 3*2**(-1): evaluate it
            ex = _rebuild(ex)
        if ex.is_Rational:
            return tuple(p * Fraction(int(ex.p), int(ex.q)) for p in db)
        if db != ZERO or _dims(ex, d) != ZERO:
            raise SpecError(f"a non-numeric power needs a dimensionless base and exponent ({str(e)[:50]})")
        return ZERO
    if isinstance(e, sp.Function):
        name, a = e.func.__name__, e.args
        if name in X.BINDING:
            inner = {**d, a[1].name: ZERO}
            for lim in a[2:]:
                if _dims(lim, d) != ZERO:
                    raise SpecError(f"{name}(): the limits must be dimensionless")
            body = _dims(a[0], inner)
            return ZERO if name == "root" else body
        if name == "abs":
            return _dims(a[0], d)
        if name == "sqrt":
            return tuple(p / 2 for p in _dims(a[0], d))
        for x in a:
            if _dims(x, d) != ZERO:
                raise SpecError(f"{name}() of a quantity with units")
        return ZERO
    raise SpecError(f"cannot find the units of {str(e)[:50]}")


def _rebuild(e):
    return e.func(*[_rebuild(a) for a in e.args]) if e.args else e


# A limit or published value checks the definition only to its tolerance: one large enough passes anything. The caps
# are the loosest any library spec uses (a limit's asymptotic form to 10%, a published value to 30%).
MAX_LIMIT_TOLERANCE, MAX_VALUE_TOLERANCE = 0.1, 0.3


def _tolerance(x, cap: float) -> float:
    """A stated tolerance: a finite number above zero and at most cap, or a SpecError (the check fails)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not (0 < x <= cap):
        raise SpecError(f"tolerance {str(x)[:40]} must be a number above 0 and at most {cap:g}")
    return float(x)


# ------------------------------------------------------------------------------------------------- counts
# A quantity that counts things (slits, turns, electrons) or numbers them (a quantum number, a mode) has no value at
# 4.67, and the formula may have none either (a sum to 4.67). A spec that declares a domain says so itself. For the
# others it is read from the formula (a limit of a sum or product) and from what the spec says the quantity means.
COUNTS = re.compile(r"\bnumber of\b|\bquantum number|\b(?:atomic|mass|proton|neutron|charge|mode|harmonic) numbers?\b"
                    r"|\bvalence\b(?![- ]band)|\b(?:mode|level|state|step|zero|Maslov) index\b|\bwhole numbers?\b|\binteger\b"
                    r"|\b(?:diffraction|reflection|modulator|mode|Pad\S+) order\b", re.I)
NOT_COUNTS = re.compile(r"\b(?:mean|average) (?:\w+ )?number|number of transfer units|pure number of|(?:Abbe |f-)number|\(real\b|"
                        r"\bper unit\b", re.I)


def whole_number(x: float, step: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    """The multiple of step nearest to x inside [lo, hi]. Never 0 in place of a number that is not (an uncharged ion
    is another case, and often one where a formula has no value) unless the range starts or ends there."""
    out = round(Fraction(repr(float(x))) / step) * step
    if not out and x and lo < 0 < hi:
        out = step if x > 0 else -step
    if out < lo:
        out += step * -((out - lo) // step)
    if out > hi:
        out -= step * -((hi - out) // step)
    return Fraction(out)


def _sum_limits(e, bound=frozenset()) -> set:
    """The names that are (a whole number more or less than) a limit of a sum or a product in an expression: the
    formula has no value unless they are whole."""
    import sympy as sp
    out = set()
    if isinstance(e, sp.Function) and e.func.__name__ in ("nsum", "nprod"):
        bound = bound | {e.args[1].name}
        for lim in e.args[2:]:
            terms = lim.args if lim.is_Add or lim.is_Mul else (lim,)
            if all(t.is_Symbol or (not t.free_symbols and _rebuild(t).is_Integer) for t in terms):
                out |= {t.name for t in terms if t.is_Symbol} - bound
    for a in e.args:
        out |= _sum_limits(a, bound)
    return out


# ------------------------------------------------------------------------------------------------- the spec
class Spec:
    kind = "formula"

    def __new__(cls, data=None, path=None):
        # An entry of mathematics or statistics ("kind": "identity" ...) is judged by its own class (nullius.kinds):
        # Spec(data) gives that class, so the builder and the referee judge every kind through the same call.
        if cls is Spec and isinstance(data, dict) and data.get("kind") not in (None, "formula"):
            from .kinds import CLASSES
            if data["kind"] not in CLASSES:
                raise SpecError(f"unknown kind {str(data['kind'])[:40]!r}; a spec is a formula (no kind) or one of "
                                f"{', '.join(CLASSES)}")
            return object.__new__(CLASSES[data["kind"]])
        return object.__new__(cls)

    def __init__(self, data: dict, path: Path | None = None):
        self.data, self.path = data, path
        for key in ("id", "title", "computes", "fields", "target", "inputs", "exact"):
            if key not in data:
                raise SpecError(f"the spec has no {key!r}")
        if not is_name(data["id"]):
            raise SpecError(f"the spec id {str(data['id'])[:80]!r} must match ^[a-z0-9-]{{3,60}}$ (lower-case letters, "
                            "digits and hyphens)")
        self.id = data["id"]
        bad = [p for p in name_problems(data) if " name " in p]
        if bad:
            raise SpecError("; ".join(bad))
        self.inputs = data["inputs"]
        self.constants = [c for c in data.get("constants", [])]
        for c in self.constants:
            if c not in CONSTANTS:
                raise SpecError(f"unknown constant {c!r}; available: {', '.join(CONSTANTS)}")
        ex = data["exact"]
        self.form = ex.get("form", "explicit")
        self.param = ex.get("parameter") if self.form == "parametric" else None
        self.names = {i["name"] for i in self.inputs} | set(self.constants) | ({self.param} if self.param else set())
        self.target = X.parse(ex["target"] if self.form == "parametric" else ex["expression"], self.names)
        self.dependent = {k: X.parse(v, self.names) for k, v in (ex.get("inputs") or {}).items()} if self.param else {}
        for k in self.dependent:
            if k not in {i["name"] for i in self.inputs}:
                raise SpecError(f"parametric input {k!r} is not a declared input")
        self.independent = [i for i in self.inputs if i["name"] not in self.dependent]
        # Domains (0.18): only a spec that declares one (an input's "domain", or "constraints") is read with them;
        # every other spec is read exactly as before.
        self.domain = None
        if "constraints" in data or any("domain" in i for i in self.inputs):
            from .domains import Domain, DomainError
            if self.param and any("domain" in i for i in self.inputs if i["name"] in self.dependent):
                raise SpecError("a parametric input takes the values its expression gives: it has no domain of its own")
            try:
                self.domain = Domain(self.independent, data.get("constraints"))
            except DomainError as exc:
                raise SpecError(str(exc)) from None
            for i in self.independent:
                if self.domain.lo[i["name"]] is None or self.domain.hi[i["name"]] is None:
                    raise SpecError(f"input {i['name']!r} of a formula needs a finite range to draw its points from")
            return
        for i in self.independent:
            if not (isinstance(i.get("range"), list) and len(i["range"]) == 2):
                raise SpecError(f"input {i['name']!r} needs a range [low, high]")

    @property
    def counts(self) -> dict:
        """The independent inputs that are counts, with the step between two values: 1, or 1/2 for an angular momentum
        (a declared domain; a limit of a sum or product in the formula; or what the spec says the input means)."""
        if getattr(self, "_counts", None) is None:
            out = {}
            names = [i["name"] for i in self.independent]
            if self.domain is not None:
                out = {n: Fraction(1) for n in names if self.domain.kind[n] == "integer"}
            else:
                for i in self.independent:
                    ends = [X.as_fraction(v) for v in i["range"]]
                    said = str(i.get("meaning", ""))
                    if unit_of(i).strip() != "1" or None in ends or not COUNTS.search(said) or NOT_COUNTS.search(said):
                        continue
                    if all(v.denominator == 1 for v in ends):
                        out[i["name"]] = Fraction(1)
                    elif all(v.denominator <= 2 for v in ends) and "quantum number" in said:
                        out[i["name"]] = Fraction(1, 2)
            for e in (self.target, *self.dependent.values()):
                out.update({n: Fraction(1) for n in _sum_limits(e) if n in names})
            self._counts = out
        return self._counts

    def _whole(self, name: str, xs: list) -> list:
        """The values an input is given, as whole numbers where it is a count (each once)."""
        step = self.counts.get(name)
        if step is None:
            return xs
        lo, hi = next([X.as_fraction(v) for v in i["range"]] for i in self.independent if i["name"] == name)
        out = [whole_number(x, step, lo, hi) for x in xs]
        return [int(q) if q.denominator == 1 else float(q) for q in out]

    @property
    def closed(self) -> bool:
        """The exact definition is itself a closed form: nothing for the hunt to improve."""
        used = X.functions_used(self.target).union(*(X.functions_used(e) for e in self.dependent.values()))
        return not self.param and not (used & NOT_CLOSED)

    @classmethod
    def load(cls, path: Path) -> "Spec":
        return cls(json.loads(Path(path).read_text()), Path(path))

    def env(self, point: dict) -> dict:
        vals = constant_values()
        out = {c: vals[c] for c in self.constants}
        out.update(point)
        return out

    def value(self, point: dict, digits: int = 30):
        """(inputs, target) at a point: the point gives every independent input, and the parameter if any."""
        env = self.env(point)
        with mp.workdps(digits):
            for k, e in self.dependent.items():
                env[k] = X.evaluate(e, env, digits)
            y = X.evaluate(self.target, env, digits)
        return {i["name"]: env[i["name"]] for i in self.inputs}, y

    def grid(self, n: int) -> list[dict]:
        """n points: the first independent input (or the parameter) swept, the others cycled over CYCLE values. A count
        takes whole numbers only."""
        def sweep(lo, hi, scale, m):
            return (np.geomspace(lo, hi, m) if scale == "log" else np.linspace(lo, hi, m)).tolist()
        if self.domain is not None:
            return self._domain_grid(n, sweep)
        if self.param:
            ex = self.data["exact"]
            main, rest = (self.param, *ex["range"], ex.get("scale", "linear")), self.independent
        else:
            first = self.independent[0]
            main, rest = (first["name"], *first["range"], first.get("scale", "linear")), self.independent[1:]
        xs = self._whole(main[0], sweep(main[1], main[2], main[3], n))
        cyc = {i["name"]: self._whole(i["name"], sweep(*i["range"], i.get("scale", "linear"), CYCLE)) for i in rest}
        return [{main[0]: x, **{k: v[j % CYCLE] for k, v in cyc.items()}} for j, x in enumerate(xs)]

    def points(self, n: int = 20) -> list[dict]:
        """n test points with exact inputs: grid(), each input a short exact decimal (nullius.testvalues.points)."""
        from .testvalues import points
        return points(self, n)

    def _domain_grid(self, n: int, sweep) -> list[dict]:
        """grid() for a spec with domains: the same sweep, with whole-number inputs on whole numbers (each once) and
        every point inside the constraints."""
        dom = self.domain

        def values(i, m):
            name = i["name"]
            xs = sweep(float(dom.lo[name]), float(dom.hi[name]), i.get("scale", "linear"), m)
            if dom.kind[name] == "integer":
                xs = sorted({int(round(x)) for x in xs})
            return xs
        if self.param:
            ex = self.data["exact"]
            main, rest = (self.param, sweep(*ex["range"], ex.get("scale", "linear"), n)), self.independent
        else:
            main, rest = (self.independent[0]["name"], values(self.independent[0], n)), self.independent[1:]
        cyc = {i["name"]: values(i, CYCLE) for i in rest}
        out = []
        for j, x in enumerate(main[1]):
            for shift in range(CYCLE):                     # the cycled inputs, moved on until the constraints hold
                p = {main[0]: x, **{k: v[(j + shift) % len(v)] for k, v in cyc.items()}}
                if dom.why_not({k: v for k, v in p.items() if k != self.param}) is None:
                    out.append(p)
                    break
        if not out:
            raise SpecError(f"no point of the grid lies in the domain ({dom.describe()})")
        return out

    def _in_domain(self, at: dict) -> str | None:
        """Why a stated point (of a limit or a published value) is not one the inputs can take: a whole-number input
        that is not whole, a probability outside [0, 1], a broken constraint. The sampled range is not a bound here."""
        if self.domain is None:
            return None
        if not all(k in at for k in self.domain.names):
            return "it does not give every independent input"
        return self.domain.why_not(at, ranges=False)

    def _sequence_limit(self, lim: dict, digits: int) -> tuple[bool, str]:
        """A limit along a sequence: "as": {"n": "oo"} (or "-oo", or a number approached from above or "from":
        "below"). The form must come within the tolerance of the definition at the far end AND get steadily closer
        on the way: one far point within tolerance shows nothing about a limit. Measured, never called a proof."""
        from .domains import bound
        (name, to), = lim["as"].items()
        if name not in {i["name"] for i in self.independent} and name != self.param:
            raise SpecError(f"'as' names {name!r}, which is not an independent input")
        whole = self.domain is not None and self.domain.kind.get(name) == "integer"
        target = bound(to)
        start = Fraction(str(lim.get("start", 16)))
        if target is None:
            sign = -1 if str(to).strip().startswith("-") else 1
            seq = [sign * start * 2 ** j for j in range(9)]
        else:
            if whole:
                raise SpecError(f"{name} is a whole number: it can only run to oo or -oo")
            sign = -1 if lim.get("from") == "below" else 1
            seq = [target + sign * (1 / start) / 2 ** j for j in range(9)]
        if whole and any(x.denominator != 1 for x in seq):
            raise SpecError("'start' must be a whole number for a whole-number input")
        form = X.parse(lim["form"], self.names)
        rels, used = [], []
        try:
            with X.limits(terms=2_000_000, seconds=60):
                for x in seq:
                    at = {**lim.get("at", {}), name: int(x) if x.denominator == 1 else x}
                    why = self._in_domain({k: v for k, v in at.items() if k != self.param})
                    if why:
                        raise SpecError(f"the point {name} = {x} of the sequence is not in the domain: {why}")
                    xs, y = self.value(at, digits)
                    f = X.evaluate(form, self.env({**at, **xs}), digits)
                    with mp.workdps(40):
                        rels.append(float(abs(f / y - 1)) if y != 0 else float(abs(f)))
                    used.append(x)
        except X.TooMuchWork:
            pass                                             # the sequence stops where a term costs too much
        if len(rels) < 5:
            raise SpecError(f"only {len(rels)} term(s) of the sequence could be computed; at least 5 are needed")
        tol = _tolerance(lim.get("tolerance", 1e-3), MAX_LIMIT_TOLERANCE)
        floor = 10.0 ** (5 - digits)                         # below this a difference is rounding, not approach
        steady = all(b <= a or b <= floor for a, b in zip(rels[-5:], rels[-4:]))
        return rels[-1] <= tol and steady, (
            f"along {name} = {', '.join(str(x) for x in used[:2])} ... {used[-1]} the form's relative difference from "
            f"the definition went {rels[0]:.1e} -> {rels[-1]:.1e} (allowed {tol:g} at the end; "
            f"{'falling steadily' if steady else 'NOT falling steadily: ' + ', '.join(f'{r:.1e}' for r in rels[-5:])}); "
            "measured along the sequence, not a proof of the limit")

    # -------------------------------------------------------------------------- the six checks
    def validate(self, digits=(30, 50), samples: int = 5) -> dict:
        checks = []

        def add(name, ok, note):
            checks.append({"check": name, "passed": bool(ok), "note": note})

        def shown(p):
            return {k: str(v) if v.denominator == 1 else float(v) for k, v in p.items()}

        def exactly(at):
            """A stated point, each number as the decimal written (0.1 is one tenth)."""
            return {k: v if X.as_fraction(v) is None else X.as_fraction(v) for k, v in at.items()}

        add("parses with only the declared names", True, f"{len(self.names)} names")
        bad = name_problems(self.data)
        add("id, fields and link targets are well-formed names", not bad,
            "; ".join(bad)[:300] if bad else "lower-case letters, digits and hyphens, 3 to 60 characters")
        try:
            d = {i["name"]: _unit(unit_of(i)) for i in self.inputs}
            d.update({c: _unit(CONSTANTS[c][1]) for c in self.constants})
            if self.param:
                d[self.param] = ZERO
            for k, e in self.dependent.items():
                if _dims(e, d) != d[k]:
                    raise SpecError(f"the parametric expression for {k} does not have the units of {k}")
            got, want = _dims(self.target, d), _unit(unit_of(self.data["target"]))
            if got != want:
                raise SpecError(f"the exact definition has units {got}, the target {unit_of(self.data['target'])}")
            for lim in self.data.get("limits", []):
                if _dims(X.parse(lim["form"], self.names), d) != want:
                    raise SpecError(f"limit {lim.get('name')!r} does not have the target's units")
            add("units are consistent", True, "target, parametric inputs and limits")
        except (SpecError, X.ExactError, ValueError) as exc:
            add("units are consistent", False, str(exc)[:300])
        if self.domain is not None:
            stated = [(f"limit {lim.get('name', '')!r}", lim["at"]) for lim in self.data.get("limits", [])
                      if "as" not in lim and isinstance(lim.get("at"), dict)]
            stated += [("a published value", kv["at"]) for kv in self.data.get("known_values", [])
                       if isinstance(kv.get("at"), dict)]
            out_ = [f"{what} at {at}: {why}" for what, at in stated
                    for why in [self._in_domain({k: v for k, v in at.items() if k != self.param})] if why]
            add("every stated point is one the inputs can take", not out_,
                "; ".join(out_)[:300] if out_ else f"{len(stated)} point(s) within: {self.domain.describe()}")
        pts = self.points(samples)                           # exact decimals, not float64 numbers
        worst, bad = 0.0, None
        for p in pts:
            try:
                (_, a), (_, b) = self.value(p, digits[0]), self.value(p, digits[1])
                if not (mp.isfinite(a) and mp.isfinite(b)) or b == 0:
                    bad = f"no finite value at {shown(p)}"
                    break
                with mp.workdps(digits[1] + 10):
                    worst = max(worst, float(abs(a / b - 1)))
            except Exception as exc:  # noqa: BLE001 - a definition that does not evaluate fails the check
                bad = f"{type(exc).__name__} at {shown(p)}: {str(exc)[:200]}"
                break
        add(f"same value at {digits[0]} and {digits[1]} digits", bad is None and worst < 10.0 ** (2 - digits[0]),
            bad or f"largest difference {worst:.1e} over {samples} points")
        lims = self.data.get("limits", [])
        for lim in lims:
            if isinstance(lim, dict) and "as" in lim:
                try:
                    ok, note = self._sequence_limit(lim, digits[0])
                    add(f"limit: {lim.get('name', '')}", ok, note)
                except Exception as exc:  # noqa: BLE001
                    add(f"limit: {lim.get('name', '')}", False, str(exc)[:200])
                continue
            try:
                at = exactly(lim["at"])
                _, y = self.value(at, digits[0])
                f = X.evaluate(X.parse(lim["form"], self.names), self.env({**at, **self.value(at)[0]}))
                with mp.workdps(40):
                    rel = float(abs(f / y - 1))
                tol = _tolerance(lim.get("tolerance", 1e-3), MAX_LIMIT_TOLERANCE)
                add(f"limit: {lim.get('name', '')}", rel <= tol, f"form vs exact {rel:.2e} (allowed {tol:g})")
            except Exception as exc:  # noqa: BLE001
                add(f"limit: {lim.get('name', '')}", False, str(exc)[:200])
        vals = self.data.get("known_values", [])
        for kv in vals:
            try:
                _, y = self.value(exactly(kv["at"]), digits[0])
                rel = float(abs(y / mp.mpf(kv["value"]) - 1))
                tol = _tolerance(kv.get("tolerance", 1e-4), MAX_VALUE_TOLERANCE)
                add(f"published value ({kv.get('source', 'no source')})", rel <= tol and bool(kv.get("source")),
                    f"exact {mp.nstr(y, 10)} vs published {kv['value']} ({rel:.1e}, allowed {tol:g})")
            except Exception as exc:  # noqa: BLE001
                add(f"published value ({kv.get('source', '')})", False, str(exc)[:200])
        external = [v for v in vals if v.get("source") and not SELF_MADE.search(str(v["source"]))]
        add("anchored: at least one limit (none needed for an exact closed form) and one published value from an "
            "outside source", (bool(lims) or self.closed) and bool(external),
            f"{len(lims)} limit(s), {len(external)} of {len(vals)} published value(s) from an outside source "
            "(a value computed from the spec's own definition anchors nothing)")
        defn = re.sub(r"\s+", "", str(self.data["exact"].get("expression") or self.data["exact"].get("target")))
        empty = [lim.get("name", "") for lim in lims if re.sub(r"\s+", "", str(lim.get("form", ""))) == defn]
        add("every limit is a different law from the definition", not empty,
            f"limit(s) that only restate the definition: {', '.join(empty)}" if empty else f"{len(lims)} limit(s)")
        return {"id": self.id, "passed": all(c["passed"] for c in checks), "checks": checks}

    # -------------------------------------------------------------------------- the spec as a hunt problem
    def data_file(self, cache: Path) -> Path:
        """Exact points, computed once and cached by the spec's own hash."""
        tag = hashlib.sha256(json.dumps(self.data, sort_keys=True).encode()).hexdigest()[:16]
        if self.domain is None and self.counts:              # drawn on whole numbers since 0.20: not the older points
            tag += "-whole"
        path = Path(cache) / f"{self.id}-{tag}.csv"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            names = [i["name"] for i in self.inputs]
            rows = []
            for kind, n in (("data", N_DATA), ("dense", N_DENSE)):
                for p in self.grid(n):
                    xs, y = self.value(p, 30)
                    rows.append([kind] + [mp.nstr(xs[k], 20) for k in names] + [mp.nstr(y, 20)])
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["kind"] + names + [self.data["target"]["name"]])
                w.writerows(rows)
        return path

    def to_pack(self, cache: Path):
        from .engine import Pack, Sym
        from .packs._exact import simulate_exact
        path = self.data_file(cache)
        names, tname = [i["name"] for i in self.inputs], self.data["target"]["name"]

        def rows(kind):
            r = [x for x in csv.DictReader(open(path)) if x["kind"] == kind]
            return {k: np.array([float(x[k]) for x in r]) for k in names}, np.array([float(x[tname]) for x in r])

        def load():
            Xd, y = rows("data")
            return {"X": Xd, "y": y, "sy": np.zeros(len(y)), "sx": {}, "train": np.arange(len(y)) % 2 == 0,
                    "labels": [", ".join(f"{k} = {Xd[k][i]:.4g}" for k in names) for i in range(len(y))]}
        load.data_path = path

        def far():
            out = []
            for lim in self.data.get("limits", []):
                if "as" in lim:                            # a limit along a sequence has no single far point
                    continue
                xs, y = self.value(lim["at"], 30)
                f = X.evaluate(X.parse(lim["form"], self.names), self.env({**lim["at"], **xs}))
                with mp.workdps(40):
                    if abs(y - f) <= mp.mpf(1e-12) * abs(y):   # no deviation left to compare an approach with:
                        continue                               # the point is checked by validate() only
                out.append((lim.get("name", "limit"), {k: np.array([float(xs[k])]) for k in names}, float(y), float(f)))
            return out

        use = (self.data.get("in_use") or [{}])[0]
        return Pack(
            name=self.id, title=self.data["title"],
            question=(f"Find a closed-form law for {tname}: {self.data['computes']}. The exact relation is "
                      f"{self.data['exact'].get('expression') or self.data['exact'].get('target')}"
                      + (f" with {', '.join(f'{k} = {v}' for k, v in self.data['exact']['inputs'].items())}, "
                         f"{self.param} running over {self.data['exact']['range']}" if self.param else "")
                      + (f". The formula in use ({use.get('name')}): {use.get('expression')}" if use else "")
                      + ". Wanted: the most exact closed form, good to 0.1% or better everywhere."),
            target=Sym(tname, unit_of(self.data["target"]), self.data["target"].get("meaning", "")),
            inputs=[Sym(i["name"], unit_of(i), i.get("meaning", "")) for i in self.inputs],
            constants=[Sym(c, CONSTANTS[c][1], CONSTANTS[c][2], float(constant(c))) for c in self.constants],
            load=load, simulate=simulate_exact(lambda: rows("dense"), far), floor=FLOOR,
            reference=use.get("expression", ""),
            data_note=f"{N_DATA} points of the exact relation (30-digit arithmetic, from the spec); 0.1% floor; "
                      "fits on even rows, scored on odd rows.",
            sim_note=f"Largest relative error over {N_DENSE} exact points below 0.1%, and the deviation from each "
                     "stated limit must match the exact deviation to 2%.")


def load_dir(directory: Path) -> dict[str, Spec]:
    out = {}
    for p in sorted(Path(directory).glob("**/*.json")):
        try:
            s = Spec.load(p)
            out[s.id] = s
        except (SpecError, X.ExactError, KeyError, json.JSONDecodeError):
            continue
    return out
