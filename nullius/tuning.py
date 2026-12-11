"""Tuned numbers: what they are, how many, and what that makes a result.

A tuned number (fitted constant) is a number chosen to make a formula match the data, not derived from theory.
Adding tuned numbers always improves the fit to exact data, so it is never a breakthrough on its own. Nullius
therefore counts every one of them, says plainly what each is and where it was tuned, and gives a result one of
two labels:

  Every tuned number must be pinned down by the data: it may move by no more than STABLE across the extra checks'
  splits, whatever the label. Its uncertainty from the data gate is reported but does not decide: that figure is
  scaled to the problem's error floor (0.1%), far above these formulas' errors, so it overstates the looseness.

  new formula   a better formula in its own right: no more tuned numbers than the formula in use, and at least
                MARGIN times more accurate than the formula in use and than every law on record that uses no more
                tuned numbers. Only this counts as a finding.
  better fit    more tuned numbers than that, but each one earns its place (the error falls by at least
                PER_CONSTANT for every extra tuned number, against the best law on record with fewer) and each is
                stable (moves by under STABLE across the extra checks' splits and is pinned to within PINNED by
                the data). Useful to engineers; reported as a fit, never as a finding or a discovery.

Counted as tuned: every declared fitted constant; every decimal written into the formula that is not a whole number
(0.6, 0.752114255), unless it is a recognised exact constant written to 7 or more digits; and every power written as
a fraction with a denominator divisible by 5 (87/10). A constant from theory must be written exactly (fractions, pi,
sqrt, exp, euler_gamma, zeta3 ... zeta11), or it is treated as tuned. Not caught: a tuned whole number (a switch
steepness of 5, Kim's 116); the proposer is told the rule.
"""
from __future__ import annotations

import math
import re

MARGIN = 2.0          # a new formula: at least this many times more accurate
PER_CONSTANT = 3.0    # a better fit: at least this much more accurate per extra tuned number
STABLE = 0.01         # largest relative change of a tuned number across the splits
PINNED = 0.10         # reported only (see above)

_NUM = re.compile(r"(?<![A-Za-z_\d.])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)")


def _exact_table():
    import itertools
    import mpmath as mp
    with mp.workdps(30):
        base = {"pi": mp.pi, "exp(euler_gamma)": mp.exp(mp.euler), "zeta3": mp.zeta(3), "zeta5": mp.zeta(5)}
        out = []
        for a, b, c, d in itertools.product(range(-2, 3), range(-2, 3), range(-1, 2), range(-1, 2)):
            core = base["pi"] ** a * base["exp(euler_gamma)"] ** b * base["zeta3"] ** c * base["zeta5"] ** d
            for p_ in range(1, 13):
                for q in range(1, 13):
                    if math.gcd(p_, q) == 1:
                        out.append((core * p_ / q, f"{p_}/{q}*pi^{a}*exp(euler_gamma)^{b}*zeta3^{c}*zeta5^{d}"))
        return out


_TABLE = None
# SI-defined physical constants (exact by definition since 2019) and simple ratios of them, in the units formulas
# quote them in: a formula that writes k_B in eV/K as 8.617333262e-5 has not tuned anything.
SI_EXACT = [(1.380649e-23, "k_B (J/K)"), (1.602176634e-19, "e (C)"), (6.62607015e-34, "h (J s)"),
            (1.380649e-23 / 1.602176634e-19, "k_B/e (eV/K)"), (6.02214076e23, "N_A (1/mol)"),
            (299792458.0, "c (m/s)")]
EXACT_DIGITS = 7      # a decimal is recognised as an exact constant only when written to at least this many digits


def exact_constant(literal: str) -> str | None:
    """The exact constant a long decimal equals (to all the digits written), from a small table of products of
    rationals, pi, exp(euler_gamma), zeta(3) and zeta(5), or an SI-defined physical constant; None if it matches nothing. Short decimals are never
    recognised: at 7+ digits a chance match in this table is under 1 in 500."""
    global _TABLE
    mant = literal.lower().split("e")[0].replace(".", "").lstrip("0")
    if len(mant.rstrip("0")) < EXACT_DIGITS:
        return None
    if _TABLE is None:
        _TABLE = _exact_table()
    x = float(literal)
    if not math.isfinite(x) or x == 0.0:                  # 1.234567e400 overflows to inf: no constant is that
        return None
    tol = 0.6 * 10.0 ** (math.floor(math.log10(abs(x))) - (len(mant) - 1))
    for v, name in SI_EXACT:
        if abs(v - x) <= 0.6 * 10.0 ** (math.floor(math.log10(abs(v))) - (len(mant) - 1)):
            return name
    for v, name in _TABLE:
        if abs(float(v) - x) <= tol:
            return name
    return None


_FRAC_POWER = re.compile(r"\*\*\s*\(\s*(\d+)\s*/\s*(\d+)\s*\)")


def hidden(expression: str) -> list[str]:
    """Distinct numbers written into the formula that count as tuned:
      - every decimal that is not a whole number and not a recognised exact constant (0.6, 0.705, 0.752114255);
      - every power written as a fraction whose denominator is a multiple of 5 (87/10, 191/20, 51/5): a decimal
        in disguise, the way a tuned steepness is usually written. Theory's own fractional powers (1/2, 2/3, 3/2)
        are not caught by this.
    Not caught: a tuned whole number (a switch steepness of 5, Kim's 116); the proposer is told the rule."""
    out = []
    for m in _NUM.finditer(expression):
        lit = m.group(1)
        if float(lit).is_integer() or lit in out or exact_constant(lit) is not None:
            continue
        out.append(lit)
    for m in _FRAC_POWER.finditer(expression):
        p_, q = int(m.group(1)), int(m.group(2))
        lit = f"{p_}/{q}"
        if q % 5 == 0 and p_ % q != 0 and lit not in out:
            out.append(lit)
    return out


def _value(lit: str) -> float:
    p_, _, q = lit.partition("/")
    return float(p_) / float(q) if q else float(lit)


def count(expression: str, params: dict) -> int:
    return len(params or {}) + len(hidden(expression))


def describe(expression: str, params: dict, fitted: dict | None, spread: dict | None, data_range: str) -> list[dict]:
    """One entry per tuned number: what it is, its value, how well the data pins it, how much it moved across the
    splits, and its limitation."""
    out = []
    for p in params or {}:
        val, sig = (list(fitted[p]) + [None])[:2] if fitted and p in fitted else (None, None)
        rel = abs(sig / val) if val not in (None, 0) and sig is not None and math.isfinite(sig) else None
        out.append({"name": p, "kind": "declared fitted constant", "value": val,
                    "relative_uncertainty": rel, "moved_across_splits": (spread or {}).get(p),
                    "limitation": f"tuned to the data over {data_range}; not derived from theory, so the formula is "
                                  "not guaranteed outside that range"})
    for lit in hidden(expression):
        out.append({"name": lit, "kind": "number written into the formula", "value": _value(lit),
                    "relative_uncertainty": None, "moved_across_splits": None,
                    "limitation": f"a number written into the formula, tuned unless it comes from theory (then it "
                                  f"is written exactly, as a fraction, pi, sqrt or a named constant); trusted only "
                                  f"over {data_range}"})
    return out


def classify(err: float, n_tuned: int, in_use_err: float | None, in_use_tuned: int | None,
             survivors: list[tuple[float, int]], tuned: list[dict]) -> dict:
    """'new formula', 'better fit' or 'no improvement', with the reason in words.
    survivors: (largest error, tuned count) of every law on record."""
    if in_use_err is None:
        return {"label": "no improvement", "why": "no formula in use is on record for this problem to compare with"}
    loose = [t["name"] for t in tuned if t["kind"] == "declared fitted constant"
             and t["moved_across_splits"] is not None and t["moved_across_splits"] > STABLE]
    if loose:                     # applies to every label: a number the data cannot pin down is not a result
        return {"label": "no improvement", "why": "tuned number(s) not pinned down by the data: " + ", ".join(loose)}
    k_ref = in_use_tuned or 0
    simpler = [e for e, k in survivors if k <= n_tuned]
    bar = min([in_use_err] + simpler)
    if n_tuned <= k_ref:
        if err * MARGIN <= bar:
            return {"label": "new formula", "why": f"{bar / err:.1f} times more accurate than the formula in use and "
                    f"every law on record, with {n_tuned} tuned number(s) (the formula in use has {k_ref})"}
        return {"label": "no improvement", "why": f"not {MARGIN:g} times better than the best comparable law "
                f"({bar:.3g} vs {err:.3g})"}
    fewer = [(e, k) for e, k in survivors if k < n_tuned] + [(in_use_err, k_ref)]
    worst_ratio, against = math.inf, None
    for e, k in fewer:
        need = PER_CONSTANT ** (n_tuned - k)
        ratio = e / err / need if err > 0 else math.inf
        if ratio < worst_ratio:
            worst_ratio, against = ratio, (e, k)
    if worst_ratio < 1:
        e, k = against
        return {"label": "no improvement", "why": f"{n_tuned - k} extra tuned number(s) bought only {e / err:.2g}x "
                f"(at least {PER_CONSTANT ** (n_tuned - k):.0f}x needed) over a law with {k}"}
    return {"label": "better fit", "why": f"{n_tuned} tuned numbers, each earning at least {PER_CONSTANT:g}x and "
            "stable across the splits; a fit, not a new formula"}
