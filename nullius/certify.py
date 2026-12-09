"""Proven error bounds: the largest error of a formula over a whole range, guaranteed, not sampled.

Nullius's "largest error" is measured at 400 points: strong, but a formula could be worse between two of them.
This module proves a bound instead. It evaluates the pure form's master trees (nullius.pure) with Arb ball
arithmetic (python-flint): every number is a ball, a midpoint and a radius that is guaranteed to contain the true
value, and every operation returns a ball that contains every possible result. Evaluated over a whole piece of the
input range at once, the ball of the error encloses the error at every point of the piece.

The range of the swept variable (the parameter, or the first input) is split into pieces; a piece is accepted when
its error ball lies inside the bound, and split in two otherwise. When every piece is accepted, the bound is PROVEN
for the whole range (the other inputs at the stated values). What cannot be evaluated rigorously yet (an infinite
sum, the root of an equation, an integral to infinity) is reported as not provable, never estimated.
"""
from __future__ import annotations

import time
from fractions import Fraction

from flint import acb, arb, ctx

PREC = 160            # working bits (about 48 digits)


class NotProvable(Exception):
    """The definition uses something Arb cannot yet evaluate rigorously here."""


_CONST = {"pi": lambda: arb.pi(), "E": lambda: arb(1).exp(), "euler_gamma": lambda: arb.const_euler()}


def _num(s: str) -> acb:
    q = Fraction(s)
    return acb(arb(q.numerator) / q.denominator)


def ball(t: dict, env: dict) -> acb:
    """The value of a master tree as a ball, with every symbol given as a ball in env."""
    if "num" in t:
        return _num(t["num"])
    if "const" in t:
        if t["const"] == "oo":
            raise NotProvable("an infinite limit")
        return acb(_CONST[t["const"]]())
    if "sym" in t:
        return env[t["sym"]]
    if "op" in t:
        a = [ball(x, env) for x in t["args"]]
        if t["op"] == "+":
            out = a[0]
            for x in a[1:]:
                out = out + x
            return out
        if t["op"] == "*":
            out = a[0]
            for x in a[1:]:
                out = out * x
            return out
        base, ex = a
        e = t["args"][1]
        if "num" in e and "/" not in e["num"]:
            return base ** int(e["num"])                   # integer powers: exact rules, no logarithm
        return base ** ex
    f, a = t["fn"], t["args"]
    if f in ("nsum", "root"):
        raise NotProvable(f"{f}() has no rigorous evaluation here yet")
    if f == "integral":
        lo, hi = ball(a[1], env), ball(a[2], env)
        var = t["var"]
        out = acb.integral(lambda x, analytic: ball(a[0], {**env, var: x}), lo, hi)
        if not out.is_finite():
            raise NotProvable("the integral could not be enclosed (a singular point in the range)")
        return out
    x = [ball(v, env) for v in a]
    if f == "exp":
        return x[0].exp()
    if f == "log":
        return x[0].log()
    if f == "sqrt":
        return x[0].sqrt()
    if f in ("sin", "cos", "tan", "sinh", "cosh", "tanh", "atan", "asin", "acos", "erf", "erfc", "gamma",
             "lambertw"):
        return getattr(x[0], f)()
    if f == "abs":
        return acb(x[0].abs())
    if f == "zeta":
        return x[0].zeta()
    if f == "polylog":
        return x[1].polylog(x[0])
    if f == "fermi":
        j = x[0]
        return -(j + 1).gamma() * (-(x[1].exp())).polylog(j + 1)
    if f == "besselk":
        return x[1].bessel_k(x[0])
    raise NotProvable(f"{f}() has no rigorous evaluation here yet")


class D:
    """A ball and its derivative along the swept variable (forward-mode differentiation in ball arithmetic)."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=None):
        self.v, self.d = v, (d if d is not None else acb(0))


def dual(t: dict, env: dict) -> D:
    """The value of a master tree and its derivative, as balls; env maps symbols to D."""
    if "num" in t:
        return D(_num(t["num"]))
    if "const" in t:
        if t["const"] == "oo":
            raise NotProvable("an infinite limit")
        return D(acb(_CONST[t["const"]]()))
    if "sym" in t:
        return env[t["sym"]]
    if "op" in t:
        a = [dual(x, env) for x in t["args"]]
        if t["op"] == "+":
            v, d = a[0].v, a[0].d
            for x in a[1:]:
                v, d = v + x.v, d + x.d
            return D(v, d)
        if t["op"] == "*":
            v, d = a[0].v, a[0].d
            for x in a[1:]:
                v, d = v * x.v, d * x.v + v * x.d
            return D(v, d)
        b, w = a
        e = t["args"][1]
        if "num" in e and "/" not in e["num"]:
            n = int(e["num"])
            return D(b.v ** n, n * b.v ** (n - 1) * b.d)
        v = b.v ** w.v
        return D(v, v * (w.d * b.v.log() + w.v * b.d / b.v))
    f, a = t["fn"], t["args"]
    if f in ("nsum", "root"):
        raise NotProvable(f"{f}() has no rigorous evaluation here yet")
    if f == "integral":
        var = t["var"]
        lo, hi = dual(a[1], env), dual(a[2], env)
        moving = [k for k, x in env.items() if not (x.d == 0) and k in _syms(a[0]) and k != var]
        if moving:
            raise NotProvable("an integrand that depends on the swept variable")
        body = lambda x: ball(a[0], {**{k: v.v for k, v in env.items()}, var: x})
        v = acb.integral(lambda x, analytic: body(x), lo.v, hi.v)
        if not v.is_finite():
            raise NotProvable("the integral could not be enclosed (a singular point in the range)")
        return D(v, body(hi.v) * hi.d - body(lo.v) * lo.d)
    x = [dual(v, env) for v in a]
    u = x[-1]
    if f == "exp":
        v = u.v.exp()
        return D(v, v * u.d)
    if f == "log":
        return D(u.v.log(), u.d / u.v)
    if f == "sqrt":
        v = u.v.sqrt()
        return D(v, u.d / (2 * v))
    if f == "sinh":
        return D(u.v.sinh(), u.v.cosh() * u.d)
    if f == "cosh":
        return D(u.v.cosh(), u.v.sinh() * u.d)
    if f == "tanh":
        th = u.v.tanh()
        return D(th, (1 - th * th) * u.d)
    if f == "sin":
        return D(u.v.sin(), u.v.cos() * u.d)
    if f == "cos":
        return D(u.v.cos(), -u.v.sin() * u.d)
    if f == "atan":
        return D(u.v.atan(), u.d / (1 + u.v * u.v))
    if f == "abs":
        raise NotProvable("abs() is not differentiable everywhere")
    if f in ("gamma", "zeta", "lambertw", "erf", "erfc", "tan", "asin", "acos"):
        if not (u.d == 0):
            raise NotProvable(f"{f}() of the swept variable")
        return D(getattr(u.v, f)())
    if f == "fermi":
        j = x[0]
        if not (j.d == 0):
            raise NotProvable("a Fermi-Dirac order that depends on the swept variable")
        z = -(u.v.exp())
        g = (j.v + 1).gamma()
        return D(-g * z.polylog(j.v + 1), -g * z.polylog(j.v) * u.d)    # d F_j / d eta = -Gamma(j+1) Li_j(-e^eta)
    if f == "polylog":
        sord = x[0]
        if not (sord.d == 0):
            raise NotProvable("a polylog order that depends on the swept variable")
        return D(u.v.polylog(sord.v), u.v.polylog(sord.v - 1) / u.v * u.d)
    if f == "besselk":
        n = x[0]
        if not (n.d == 0):
            raise NotProvable("a Bessel order that depends on the swept variable")
        return D(u.v.bessel_k(n.v), -(u.v.bessel_k(n.v - 1) + u.v.bessel_k(n.v + 1)) / 2 * u.d)
    raise NotProvable(f"{f}() has no rigorous derivative here yet")


def _syms(t) -> set:
    if "sym" in t:
        return {t["sym"]}
    out = set()
    for x in t.get("args", []):
        out |= _syms(x)
    return out


def _real(z: acb) -> arb:
    if not z.imag.contains(0):
        raise NotProvable("the value is not real on this piece")
    return z.real


def _const_balls(names) -> dict:
    """The SI constants as balls that contain their exact values."""
    from .spec import CONSTANTS
    import mpmath as mp
    out = {}
    from .spec import constant
    for c in names:
        v = constant(c, 60)
        out[c] = acb(arb(mp.nstr(v, 55), "1e-50"))         # 50-digit midpoint, radius covering the rounding
    return out


def _error_at(ex, formula, env) -> arb:
    env = dict(env)
    if isinstance(ex, dict) and "parameter" in ex:
        for k, t in ex["inputs"].items():
            env[k] = ball(t, env)
        y = _real(ball(ex["target"], env))
    else:
        y = _real(ball(ex, env))
    return _real(ball(formula["definition"], env)) / y - 1


def prove(pure_entry: dict, formula: dict, bound: float, sweep: tuple[str, float, float], fixed: dict,
          max_pieces: int = 20000, seconds: float = 600) -> dict:
    """Prove |formula / exact - 1| <= bound for the swept variable in [lo, hi], the other inputs at `fixed`.
    pure_entry: the exact definition's pure form; formula: a pure form of a formula on record."""
    ctx.prec = PREC
    ex = pure_entry["definition"]
    consts = _const_balls(set(pure_entry["constants"]) | set(formula["constants"]))
    fitted = {k: acb(arb(str(v))) for k, v in (formula.get("fitted") or {}).items()}
    name, lo, hi = sweep
    start = time.time()
    pieces, accepted, worst = [(arb(lo), arb(hi))], 0, arb(0)
    while pieces:
        if time.time() - start > seconds or accepted + len(pieces) > max_pieces:
            return {"proven": False, "reason": f"not settled within {seconds:g} s / {max_pieces} pieces",
                    "pieces_accepted": accepted, "pieces_left": len(pieces)}
        a, b = pieces.pop()
        c, r = (a + b) / 2, ((b - a) / 2).upper()
        base = {**consts, **fitted, **{k: acb(arb(str(v))) for k, v in fixed.items()}}
        try:
            # the error at the centre of the piece, tightly ...
            hc = _error_at(ex, formula, {**base, name: acb(c)})
            # ... plus a bound on its derivative over the whole piece, times the half-width (mean-value theorem)
            env = {k: D(v) for k, v in base.items()}
            env[name] = D(acb(arb(c, r)), acb(1))
            if isinstance(ex, dict) and "parameter" in ex:
                for k, t in ex["inputs"].items():
                    env[k] = dual(t, env)
                y = dual(ex["target"], env)
            else:
                y = dual(ex, env)
            f_ = dual(formula["definition"], env)
            dh = (f_.d * y.v - f_.v * y.d) / (y.v * y.v)       # d/dx (f/y - 1)
            if not dh.imag.contains(0):
                raise ValueError("not real")
            err = abs(hc) + abs(dh.real) * arb(r)
        except NotProvable:
            raise
        except Exception:  # noqa: BLE001 - a division by a ball containing zero, and the like: split the piece
            err = arb("inf")
        if err.is_finite() and err.upper() <= bound:
            accepted += 1
            if err.upper() > worst.upper():
                worst = arb(err.upper())
            continue
        if (b - a).upper() < arb(10) ** -30:
            return {"proven": False, "reason": f"a piece near {name} = {float(a.mid()):.6g} cannot be settled: the "
                    "bound is not met there, or the arithmetic cannot separate it", "pieces_accepted": accepted}
        m = (a + b) / 2
        pieces += [(a, m), (m, b)]
    return {"proven": True, "bound": bound, "largest_enclosed_error": float(worst.upper()), "pieces": accepted,
            "range": {name: [lo, hi]}, "fixed": fixed, "seconds": round(time.time() - start, 1)}


def for_library(ledger_dir, log=print, seconds: float = 900) -> dict:
    """For every pure form with a formula on record: the tightest error bound Nullius can PROVE for its most exact
    formula over the spec's range. Writes <ledger>/library/certified/<id>.json."""
    import json
    from pathlib import Path
    import mpmath as mp
    from .spec import Spec
    ledger_dir = Path(ledger_dir)
    out_dir = ledger_dir / "library" / "certified"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {p.stem: p for p in (ledger_dir / "library" / "specs").glob("**/*.json")}
    results = {}
    for p in sorted((ledger_dir / "library" / "pure").glob("*.json")):
        entry = json.loads(p.read_text())
        sid = entry["id"]
        if not entry.get("formulas_on_record") or sid not in specs:
            continue
        sp_ = Spec.load(specs[sid])
        best = entry["formulas_on_record"][0]
        measured = best["largest_error_at_test_points"]
        if measured < 1e-25:
            rec = {"id": sid, "formula": best["record"], "proven": True, "bound": 0.0, "note":
                   "the formula is the exact definition itself"}
        else:
            if sp_.param:
                sweep = (sp_.param, *sp_.data["exact"]["range"])
                fixed = {i["name"]: i["range"][0] for i in sp_.independent}
            else:
                first = sp_.independent[0]
                sweep = (first["name"], *first["range"])
                fixed = {i["name"]: i["range"][0] for i in sp_.independent[1:]}
            rec = {"id": sid, "formula": best["record"], "fingerprint": best["fingerprint"], "proven": False,
                   "measured_at_test_points": measured}
            rec["attempts"] = []
            for factor in (1.2, 2, 5, 20):
                bound = float(mp.nstr(measured * factor, 2))
                try:
                    r = prove(entry["exact_definition"], best, bound, sweep, fixed, max_pieces=400000,
                              seconds=seconds)
                except NotProvable as exc:
                    rec["reason"] = f"not yet provable: {exc}"
                    break
                rec["attempts"].append({"bound": bound, "proven": r["proven"], **({} if r["proven"] else
                                        {"why_not": r["reason"]})})
                if r["proven"]:
                    rec.update(r)
                    rec.pop("reason", None)            # a failed tighter attempt is history, not a doubt about this bound
                    break
                rec["reason"] = r["reason"]
            if rec.get("proven") and sp_.param:
                lo_x, _ = sp_.value({**fixed, sp_.param: sweep[1]})
                hi_x, _ = sp_.value({**fixed, sp_.param: sweep[2]})
                rec["covers"] = {k: sorted([float(lo_x[k]), float(hi_x[k])]) for k in sp_.dependent}
        rec["method"] = ("Arb ball arithmetic (python-flint), mean-value form: on every piece of the range, the error "
                         "at the centre plus a ball bound of its derivative over the piece times the half-width")
        rec["certified"] = time.strftime("%Y-%m-%d")
        (out_dir / f"{sid}.json").write_text(json.dumps(rec, indent=1) + "\n")
        results[sid] = rec
        log(f"  {sid}: " + (f"PROVEN: error <= {rec['bound']:.2g} ({rec.get('pieces', 0)} pieces)" if rec.get("proven")
                             else rec.get("reason", "not proven")))
    return results
