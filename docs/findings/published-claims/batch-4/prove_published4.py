# Proven two-sided error bounds for a fourth batch of published approximation formulas (batch 4).
# Run with the Nullius environment:
#   python prove_published4.py            (every section; writes results.json beside this file)
#   python prove_published4.py heat rf    (only these sections; the others are kept)
# Every "proven_upper_bound" is PROVEN (Arb ball arithmetic: nullius.certify.prove_ratio, plus the written lemmas in
# nullius.published4 for the parts of a range that run to an end); every "witness_lower_bound" is PROVEN at its
# witness point. The search that finds the witness is a measurement, but the value at the witness is not. Figures
# labelled MEASURED (from the literature or from a plain floating-point grid) are never used as proofs.
import json
import math
import re
import sys
import time
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

from flint import acb, arb, ctx

import nullius
from nullius import certify as C
from nullius import published4 as Q

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE, Path(nullius.__file__).resolve().parent.parent / "docs" / "findings" / "published-claims"):
    if (_p / "audit_rule.py").exists():                      # the one rule, shared by every batch and by the website
        sys.path.insert(0, str(_p))
        break
import audit_rule as R  # noqa: E402
ctx.prec = 128

# ----------------------------------------------------------------------------- printing proven numbers
# Rule: a proven LOWER bound is printed rounded DOWN and a proven UPPER bound rounded UP, so no printed figure says
# more than was proven. Every lower bound (the error at a witness point) and every upper bound (a proven ceiling, a
# lemma bound) that the prover returns is recorded here; settle() then checks every printed number of four or more
# significant digits in a log line or a verdict text against them and corrects one that was rounded the wrong way.
LOWER, UPPER, FIXES = set(), set(), []
_NUM = re.compile(r"(?<![\w.])(\d+\.\d+)(e[-+]?\d+)?(\s?%|\s?pp[mM]\b)?")


def _record(r):
    if isinstance(r, dict):
        if isinstance(r.get("error_at_least"), float) and r["error_at_least"] > 0:
            LOWER.add(r["error_at_least"])
        if r.get("proven") and isinstance(r.get("bound"), float):
            UPPER.add(r["bound"])
    return r


def _record_entry(e):
    """The lower and upper bounds stored anywhere in an entry, by the names of their fields."""
    if isinstance(e, dict):
        for k, v in e.items():
            if isinstance(v, float) and v > 0:
                if k in ("witness_lower_bound", "error_at_least"):
                    LOWER.add(v)
                elif k in ("proven_upper_bound", "box_bound", "bound"):
                    UPPER.add(v)
            else:
                _record_entry(v)
    elif isinstance(e, list):
        for v in e:
            _record_entry(v)


def _wrap(name):
    f = getattr(C, name)

    def g(*a, **kw):
        out = f(*a, **kw)
        if name == "error_at":
            if out > 0:
                LOWER.add(out)
        elif name == "worst_point":
            if out[1] > 0:
                LOWER.add(out[1])
        else:
            _record(out)
        return out
    g.__name__, g.__doc__ = f.__name__, f.__doc__
    setattr(C, name, g)


for _name in ("prove_ratio", "certify_ratio", "error_at", "worst_point"):
    _wrap(_name)


def settle(text: str) -> str:
    """text with every printed number that is a recorded bound rounded the right way (see the rule above)."""
    def fix(m):
        mant, expo, unit = m.group(1), m.group(2) or "", m.group(3) or ""
        if len(mant.replace(".", "").lstrip("0")) < 4:
            return m.group(0)
        scale = Decimal(10) ** int(expo[1:]) if expo else Decimal(1)
        if unit.strip() == "%":
            scale *= Decimal("0.01")
        elif unit.strip().lower() == "ppm":
            scale *= Decimal("1e-6")
        v = Decimal(mant)
        q = Decimal(1).scaleb(v.as_tuple().exponent)                 # one unit in the last printed place
        lo = [Decimal(repr(x)) / scale for x in LOWER]
        hi = [Decimal(repr(x)) / scale for x in UPPER]
        lo = [x for x in lo if abs(v - x) < q]
        hi = [x for x in hi if abs(v - x) < q]
        if not (lo or hi) or any(v <= x for x in lo) or any(v >= x for x in hi):
            return m.group(0)
        cand = [(abs(v - x), x, ROUND_FLOOR) for x in lo] + [(abs(v - x), x, ROUND_CEILING) for x in hi]
        _, x, rounding = min(cand, key=lambda t: t[0])
        new = format(x.quantize(q, rounding=rounding), "f") + expo + unit
        FIXES.append((m.group(0), new, "down" if rounding == ROUND_FLOOR else "up"))
        return new
    return _NUM.sub(fix, text)


def log(*a):
    print(settle(" ".join(str(x) for x in a)), flush=True)

EARLIER_IDS = {
    'voigt-olivero-longbothum', 'cooper-jacob', 'heisler-one-term-plane-wall', 'colebrook-swamee-jain',
    'colebrook-haaland', 'shah-london-rectangular-duct', 'roark-rectangle-torsion', 'forbes-schottky-nordheim-v',
    'wheeler-single-layer-coil', 'sato-ishii-cylinder-demagnetizing-factor', 'hertz-contact-brewe-hamrock',
    'peters-mandel', 'peters-mandel-sevn-reprint', 'peters-high-e', 'peters-low-e', 'peters-bare-rule', 'peters-lu',
    'peters-zwick', 'randles-sevcik-peak', 'blasius-fpp0', 'thomas-fermi-slope', 'wlc-marko-siggia', 'wlc-bouchiat',
    'wlc-petrosyan', 'sir-mt', 'water-waves-fenton-mckee', 'water-waves-hunt', 'water-waves-guo',
    'sersic-ciotti-bertin', 'sersic-capaccioli', 'sersic-macarthur', 'henry-ohshima', 'lmtd-approximations'}

VERDICTS = ("claim holds", "holds only to rounding", "claim too optimistic", "slightly too optimistic",
            "proven error supplied", "as printed (correction case)", "not judged")


def run(label, exact, approx, box, logs=(), seconds=1800, **kw):
    """Two-sided: a witness point (error proven >= error_at_least there) and a bound proven over the whole box, the
    bound tried just above the witness value first (certify_ratio). error=h (with exact = approx = None) is used for
    an absolute error or an algebraically rearranged relative error."""
    t = time.time()
    r = C.certify_ratio(exact, approx, box, log=logs, seconds=seconds, **kw)
    r["label"], r["wall_seconds"] = label, round(time.time() - t, 1)
    _record(r)
    log(f"  {label}: proven={r['proven']} bound={r.get('bound')} at_least={_sig(r['error_at_least'], 6, ROUND_FLOOR)} "
        f"witness={r['witness']} ({r['wall_seconds']} s)")
    if not r["proven"]:
        raise SystemExit(f"not proven: {label}: {r.get('reason')}")
    return r


def cover(label, exact, approx, bound, box, logs=(), seconds=3600, **kw):
    """A plain proof that |error| <= bound on a box (no witness search): for a part of the range where the error is
    far below the whole-range bound."""
    t = time.time()
    r = C.prove_ratio(exact, approx, bound, box, log=logs, seconds=seconds, **kw)
    r["label"], r["wall_seconds"] = label, round(time.time() - t, 1)
    log(f"  {label}: proven={r['proven']} bound={bound} boxes={r.get('boxes')} ({r['wall_seconds']} s)")
    if not r["proven"]:
        raise SystemExit(f"not proven: {label}: {r.get('reason')}")
    return r


def pct(x, d=4):
    """A percentage for a text. A recorded lower bound is rounded down and a recorded upper bound up; any other
    figure (a claim, a measured value) to nearest."""
    if x in LOWER and x not in UPPER:
        return pct_down(x, d)
    if x in UPPER and x not in LOWER:
        return pct_up(x, d)
    return f"{100 * x:.{d}g}%"


def pct_down(x, d=4):
    """A proven LOWER bound as a percentage, rounded DOWN to d significant figures."""
    return R.pct_down(x, d)


def pct_up(x, d=4):
    """A proven UPPER bound as a percentage, rounded UP to d significant figures."""
    return R.pct_up(x, d)


_sig = R.sig


def two_sided(r, *lemmas, extra=(), kind="relative"):
    """The entry's two-sided fields from the main run r, the lemma bounds (floats) and any extra cover runs. The
    printed witness is rounded down and the printed ceiling up, so neither overstates what was proven."""
    B = max([r["bound"], *lemmas, *[e["bound"] for e in extra]])
    W = r["error_at_least"]
    LOWER.add(W)
    UPPER.update(float(x) for x in (B, r["bound"], *lemmas))
    out = {"error_kind": kind, "proven_upper_bound": B, "witness_lower_bound": W,
           "witness_point": r["witness"], "box_bound": r["bound"], "lemma_bounds": list(lemmas)}
    if kind == "relative":
        out["proven_upper_bound_pct"] = _sig(B, 5, ROUND_CEILING, 100) + "%"
        out["witness_lower_bound_pct"] = _sig(W, 5, ROUND_FLOOR, 100) + "%"
    else:
        out["proven_upper_bound_text"] = _sig(B, 5, ROUND_CEILING)
        out["witness_lower_bound_text"] = _sig(W, 5, ROUND_FLOOR)
    return out


# ----------------------------------------------------------------------------- the one labelling rule
RULE = {
    "applies_to": "every claim of every entry; the labels are derived by code (label_for, combine) from the quoted "
                  "figure q, one unit u in its last quoted digit, and the proven interval [W, B] for the same "
                  "quantity, range and formula as printed (W: error proven to be reached; B: proven ceiling)",
    "labels": {
        "holds": "B <= q: the proven ceiling is at or below the quoted figure.",
        "holds only to rounding": "B > q, but B agrees with q at the digits quoted: B <= q + u/2 (B rounded to the "
                                  "quoted digits gives q). For a figure that its source gives as a measured or "
                                  "tabulated value and not as a guarantee, a difference of at most one unit in the "
                                  "last quoted digit counts as agreement (B <= q + u): such a figure may have been "
                                  "cut and not rounded, or sampled between its points. In every case the proven "
                                  "ceiling must also be within 10% of the quoted figure (B <= 1.10 q): a figure "
                                  "quoted to one digit and overshot by more than a tenth is not called rounding, "
                                  "whatever it rounds to.",
        "slightly too optimistic": "not 'holds only to rounding', and the proven excess is at most a tenth of "
                                   "the quoted figure (W <= 1.10 q).",
        "too optimistic": "not 'holds only to rounding', and the error is proven to pass the quoted figure by "
                          "more than a tenth of it (W > 1.10 q). This includes a figure quoted to one digit that "
                          "the proven error rounds to but overshoots by more than a tenth.",
        "as printed (correction case)": "the formula as printed does not meet the quoted figure (it would be "
                                        "'slightly too optimistic' or 'too optimistic'), but a single change that "
                                        "we name (one constant or one symbol, as in another printing or as the "
                                        "numbers indicate) does meet it (it would be 'holds' or 'holds only to "
                                        "rounding'): a probable misprint or a coefficient rounded in the copy "
                                        "read, not an over-claim. Both figures are given, and the corrected one "
                                        "is marked proven or computed.",
        "proven error supplied": "no figure is quoted for this formula, quantity and range in a source that was "
                                 "opened: the proven error is supplied and nothing is judged.",
    },
    "digits": "Where a source quotes a number n of correct digits, the tests are made on the digit count "
              "d = -log10(error): holds if d(B) >= n; holds only to rounding if d(B) >= n - 1/2; slightly too "
              "optimistic if d(W) >= n - 1; otherwise too optimistic.",
    "exact_expression": "Where a source gives the worst error as an exact expression and not as a rounded figure, "
                        "the claim holds when that value lies inside the proven interval (W <= q <= B): the proof "
                        "then confirms it to the width of the interval.",
    "entry_label": "An entry carries the least favourable label among its label-setting claims. Where the original "
                   "source's own accuracy statement for the formula was read and judged, it alone sets the label; "
                   "figures that later sources give for the same formula are judged and shown but do not set it. "
                   "Where no original statement was read, the later sources' figures set the label, and the entry "
                   "says they come from later sources. A figure quoted for a narrower range or a single point of "
                   "the entry's formula is judged against the error proven on that range or at that point. If the "
                   "least favourable label is 'slightly too optimistic' or 'too optimistic' and another "
                   "label-setting claim, or another reading of the same claim, holds (or holds to rounding), the "
                   "label says so: '(one claim or reading; another holds)', and both are stated. A computed figure "
                   "never turns a label into 'holds' or 'holds only to rounding'; where the kinder reading rests "
                   "on a computed figure the label says '(one reading; another holds on a computed figure, not "
                   "proven)'. An entry none of whose claims carries a judged figure is 'proven error supplied'.",
    "kindest_reading": "Each claim is judged on the kindest reading that is accurate: the quantity, range and error "
                       "measure its source uses where that can be told. A claim taken from a later source "
                       "(Wikipedia, a review, a textbook table) is marked 'later source' and is not attributed to "
                       "the original author.",
    "status_of_figures": "'proven': both ends by the two-sided machinery (lower bounds printed rounded down, "
                         "ceilings rounded up). 'computed, not proven': a 50-digit scan by the independent checker "
                         "or by us; such a figure is always labelled so and never sets a label.",
    "undecided": "If the quoted figure, or the limit of agreement, lies strictly inside [W, B], the proof is "
                 "tightened until it does not; no label is given on an undecided comparison.",
}
# The rule as code is audit_rule.py (one copy for every batch, beside the batches in docs/findings/published-claims;
# the website's tools/audit_rule.py is the same file). Nothing of it is written a second time here.
Undecided, unit_of, label_for, combine = R.Undecided, R.unit_of, R.label_for, R.combine
ORDER, SHORT = R.ORDER, R.SHORT
assert R.ROUNDING_CAP == 0.10, "RULE['labels'] describes a cap of 10%: audit_rule.py must apply the same"


class Label(str):
    """A verdict word that remembers the numbers it was derived from (kept through + with a plain string)."""

    def __new__(cls, text, data=None):
        o = super().__new__(cls, text)
        o.data = dict(data or {})
        return o

    def __add__(self, other):
        return Label(str(self) + str(other), self.data)

    def __radd__(self, other):
        return Label(str(other) + str(self), self.data)


def judge_rule(q, W, B, unit=None, measured=False) -> Label:
    """label_for as a Label that carries its inputs, for the sections' verdict lines."""
    unit = unit_of(q) if unit is None else unit
    data = {"q": q, "W": W, "B": B, "unit": unit, "measured": measured}
    try:
        return Label(label_for(q, W, B, unit, measured), data)
    except Undecided as exc:                       # stage 2 reports it; nothing is labelled on an undecided comparison
        return Label("undecided", {**data, "undecided": str(exc)})


def _digits(x, d, rounding) -> str:
    """x to d significant digits, rounded the given way, written as Python's own 'g' format writes a number."""
    q = Decimal(repr(float(x)))
    if q == 0:
        return "0"
    q = q.quantize(Decimal(1).scaleb(q.adjusted() - d + 1), rounding=rounding)
    return f"{float(q):.{d}g}"


def low(x, d=5) -> str:
    """A proven lower bound for a sentence, to d digits, rounded DOWN."""
    LOWER.add(float(x))
    return _digits(x, d, ROUND_FLOOR)


def high(x, d=4) -> str:
    """A proven ceiling for a sentence, to d digits, rounded UP."""
    UPPER.add(float(x))
    return _digits(x, d, ROUND_CEILING)


def pc1(num, den, up: bool, excess: bool = False) -> str:
    """num/den (or num/den - 1 with excess) as a percentage to one decimal, in decimal arithmetic: rounded UP for a
    ceiling ('at most'), DOWN for a lower bound ('at least')."""
    q = Decimal(repr(float(num))) / Decimal(repr(float(den))) * 100 - (100 if excess else 0)
    return format(q.quantize(Decimal("0.1"), rounding=ROUND_CEILING if up else ROUND_FLOOR), "f")


REQUIRED = ("id", "area", "title", "plain", "formula", "exact", "citation", "claims", "original_wording",
            "prior_error_analysis", "stated_range", "proven_range", "error_kind", "proven_upper_bound",
            "witness_lower_bound", "witness_point", "lemmas", "runs", "verdicts", "verdict", "claim_text",
            "range_text", "spoiled_test")


def check_entry(e: dict) -> None:
    """Refuses an entry that is not in the agreed shape or is not two-sided and tight."""
    miss = [k for k in REQUIRED if k not in e]
    if miss:
        raise SystemExit(f"{e.get('id')}: missing fields {miss}")
    if e["id"] in EARLIER_IDS:
        raise SystemExit(f"{e['id']}: id already used by an earlier batch")
    W, B = e["witness_lower_bound"], e["proven_upper_bound"]
    if not (0 < W <= B):
        raise SystemExit(f"{e['id']}: not two-sided: W = {W}, B = {B}")
    if B > W * 1.0101 and not e.get("not_tight_reason"):
        raise SystemExit(f"{e['id']}: B/W = {B / W:.4f} is above 1.01; tighten it or give 'not_tight_reason'")
    for c in e["claims"]:
        if not (c.get("wording") and c.get("source")):
            raise SystemExit(f"{e['id']}: a claim needs 'wording' and 'source' (and 'url' where there is one)")
    for v in e["verdicts"]:
        if not any(v["verdict"].startswith(x) for x in VERDICTS):
            raise SystemExit(f"{e['id']}: verdict wording {v['verdict']!r} must start with one of {VERDICTS}")


# ====================================================================================================================
# Section `hastings`: Handbook approximations (Abramowitz and Stegun): error function, normal distribution, exponential integral, elliptic integrals, gamma, elementary functions
# ====================================================================================================================

def section_hastings():
    """Area "hastings": the printed error bounds of the polynomial and rational approximations in Abramowitz and
    Stegun's Handbook of Mathematical Functions (mostly from Hastings 1955), each proven two-sided against the
    exact function over the whole printed range."""
    formulas, skipped = [], []
    import math
    from decimal import Decimal

    SCAN = "https://personal.math.ubc.ca/~cbm/aands/page_{}.htm"
    HANDBOOK = ("M. Abramowitz and I. A. Stegun (eds.), Handbook of Mathematical Functions, National Bureau of "
                "Standards Applied Mathematics Series 55 (1964)")
    HAST = "C. Hastings, Jr., Approximations for Digital Computers, Princeton University Press (1955)"
    CARL = ("B. Carlson and M. Goldstein, Rational Approximation of Functions, Los Alamos Scientific Laboratory "
            "report LA-1943 (1955)")
    WIKI_ERF = "https://en.wikipedia.org/wiki/Error_function"

    def cs(c):
        return ", ".join(c)

    def sig(fig: str) -> int:
        return len(Decimal(fig).as_tuple().digits)

    def judge(fig: str, strict: bool, W: float, B: float, who: str):
        """The verdict on one printed bound, by the one rule of the batch (judge_rule)."""
        claim = float(fig)
        rel = "<" if strict else "<="
        text = f"|eps| {rel} {fig} ({who})"
        v = judge_rule(claim, W, B, unit_of(fig))
        if v == "claim holds":
            return {"claim": text, "verdict": v, "excess_over_claim": B / claim - 1,
                    "why": f"the largest |eps| over the whole range lies between {low(W)} and {high(B)}, "
                           f"that is {pc1(B, claim, True)}% of the printed figure at most"}
        over = W / claim - 1
        return {"claim": text, "verdict": v, "excess_over_claim": over,
                "why": f"|eps| is at least {low(W)} at the witness point, at least {pc1(W, claim, False, excess=True)}% above the "
                       f"printed {fig}, and at most {high(B)} anywhere in the range"}

    def build(sp):
        """Runs the pieces of one formula and assembles its entry."""
        log(f"{sp['num']}  {sp['title']}")
        runs = [run(f"{sp['num']} {lab}", None, None, box, logs, error=h, **kw)
                for lab, h, box, logs, kw in sp["pieces"]]
        main = max(runs, key=lambda r: r["error_at_least"])
        rest = [r for r in runs if r is not main]
        lem = sp.get("lemmas", [])
        ts = two_sided(main, *[l["bound"] for l, _ in lem], extra=rest, kind="absolute")
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        page = sp["page"]
        claims = [{"wording": sp["wording"], "source": f"{HANDBOOK}, formula {sp['num']}, p. {page} (original)",
                   "url": SCAN.format(page), "claimed_error": float(sp["fig"]), "kind": "absolute"}]
        verdicts = [judge(sp["fig"], sp["strict"], W, B, f"handbook {sp['num']}")]
        for c in sp.get("more_claims", []):
            claims.append({k: v for k, v in c.items() if k not in ("fig", "strict", "who")}
                          | {"claimed_error": float(c["fig"]), "kind": "absolute"})
            verdicts.append(judge(c["fig"], c["strict"], W, B, c["who"]))
        v0 = verdicts[0]
        overall = (f"{v0['verdict']}: printed bound {sp['fig']}, proven largest error between {low(W)} and {high(B)}"
                   + (f" (at least {pc1(W, float(sp['fig']), False, excess=True)}% above the printed bound)"
                      if v0["excess_over_claim"] > 0 else ""))
        where = sp.get("where", lambda w: "")(main["witness"])
        if sp.get("runs_note"):
            where = (where + " " + sp["runs_note"](runs)).strip()
        e = {
            "id": sp["id"], "area": "hastings", "title": sp["title"], "plain": sp["plain"],
            "formula": sp["formula"], "exact": sp["exact"], "citation": sp["citation"], "claims": claims,
            "original_wording": (f"FOUND: read on the scanned page {page} of the handbook ({SCAN.format(page)}); "
                                 f"in plain-text transcription: \"{sp['wording']}\". The handbook's own source "
                                 f"({sp['src_short']}) was not read; the handbook's printed bound is the claim "
                                 "tested, with the coefficients exactly as printed there."),
            "prior_error_analysis": sp["prior"] or (
                "none found: the handbook's figure is copied widely without a derivation. Ours is a proof of a "
                "known figure." if v0["verdict"] == "claim holds" else
                "none found: the handbook's figure is copied widely without a derivation, and no published "
                "statement of the true largest error of the formula as printed was found."),
            "stated_range": sp["stated_range"], "proven_range": sp["proven_range"],
            **ts,
            "lemmas": [{"range": l["range"], "bound": l["bound"], "statement": st} for l, st in lem],
            "runs": runs, "verdicts": verdicts, "verdict": overall,
            "claim_text": f"|eps| {'<' if sp['strict'] else '<='} {sp['fig']} (A&S {sp['num']})",
            "range_text": sp["range_text"], "spoiled_test": sp["spoiled_test"],
            "notes": (sp.get("notes", "") + (" " if sp.get("notes") and where else "") + where).strip()
                     or "The error is absolute, exactly as the handbook defines eps.",
        }
        if sp.get("measured"):
            e["measured"] = {"label": "MEASURED (sampled on a grid of points; each sampled value is enclosed by "
                                      "ball arithmetic, but the largest over the grid is not a proven maximum)",
                             **sp["measured"]()}
        if sp.get("second_reading"):
            what, h2, box2 = sp["second_reading"]
            r2 = run(f"{sp['num']} second reading ({what.split(':')[0]})", None, None, box2, (), error=h2)
            e["second_reading"] = {"what": what, "witness_lower_bound": r2["error_at_least"],
                                   "proven_upper_bound": r2["bound"], "witness_point": r2["witness"],
                                   "status": "proven"}
            e["runs"] = e["runs"] + [r2]
        log(f"    -> {overall}")
        formulas.append(e)

    AE = Q.as_abs_error

    def sample_max(f, lo: float, hi: float, n: int = 2000):
        """MEASURED: the largest |f| over n + 1 equally spaced points of [lo, hi] (not a proof)."""
        old, best, at = ctx.prec, 0.0, None
        ctx.prec = 128
        try:
            for i in range(n + 1):
                x = arb(lo) + (arb(hi) - arb(lo)) * i / n
                v = abs(float(acb(f(acb(x))).real.mid()))
                if v > best:
                    best, at = v, float(x.mid())
        finally:
            ctx.prec = old
        return best, at
    ABS_NOTE = "The error is absolute, exactly as the handbook defines eps(x) (function = formula + eps)."

    # ------------------------------------------------------------------ error function, p. 299
    wiki_erf = ("The handbook's figure is repeated as the 'maximum error' in Wikipedia, 'Error function', "
                f"numerical approximations ({WIKI_ERF}), with the same coefficients (cross-checked here, all "
                "digits agree) and without a derivation. No published error analysis of the figure was found; "
                "ours is a proof of a known figure.")
    T_ERF = "test_as_erf_bounds_two_sided_and_spoiled_coefficient_refused"
    for num, cf, fig, form in (("7.1.25", Q.AS_7_1_25, "2.5e-5", "t"), ("7.1.26", Q.AS_7_1_26, "1.5e-7", "t"),
                               ("7.1.27", Q.AS_7_1_27, "5e-4", 4), ("7.1.28", Q.AS_7_1_28, "3e-7", 16)):
        if form == "t":
            ap, lem = Q.as_erf_t(cf), Q.as_erf_t_tail(6, cf)
            n = len(cf) - 1
            ftxt = (f"erf x ~ 1 - (a1 t + ... + a{n} t^{n}) exp(-x^2), t = 1/(1 + p x); p = {cf[0]}; "
                    f"a1..a{n} = {cs(cf[1:])}")
            word = (f"erf x = 1 - (a1 t + ... + a{n} t^{n}) e^(-x^2) + eps(x), t = 1/(1 + p x), |eps(x)| <= "
                    f"{fig.replace('e', ' x 10^')}  [Rational Approximations (0 <= x < oo)]")
            lst = ("for x >= 6: |approx - erf| <= erfc(6) + (sum |a_k| tmax^k) exp(-36), tmax = 1/(1 + 6p), because "
                   "erfc and exp(-x^2) decrease and 0 < t <= tmax (as_erf_t_tail)")
            title = f"Error function, {n}-term formula in t = 1/(1 + p x) (Abramowitz and Stegun {num}; Hastings 1955)"
        else:
            ap, lem = Q.as_erf_pow(cf, form), Q.as_erf_pow_tail(6, cf, form)
            n = len(cf)
            ftxt = f"erf x ~ 1 - 1/(1 + a1 x + ... + a{n} x^{n})^{form}; a1..a{n} = {cs(cf)}"
            word = (f"erf x = 1 - 1/[1 + a1 x + ... + a{n} x^{n}]^{form} + eps(x), |eps(x)| <= "
                    f"{fig.replace('e', ' x 10^')}  [Rational Approximations (0 <= x < oo)]")
            lst = (f"for x >= 6: approx - erf = erfc x - D(x)^-{form} is a difference of two positive decreasing "
                   f"quantities (all a_k > 0), so |approx - erf| <= max(erfc 6, D(6)^-{form}) (as_erf_pow_tail)")
            title = (f"Error function, formula with a {form}th power of a polynomial (Abramowitz and Stegun {num}; "
                     "Hastings 1955)")
        build({
            "num": num, "id": f"as-{num.replace('.', '-')}-erf", "title": title, "page": 299,
            "plain": "A quick formula for the error function erf(x) (the bell-curve integral), used in engineering "
                     "and statistics code where a library erf is not at hand; the handbook prints its largest "
                     "error.",
            "formula": ftxt, "exact": "erf(x), Arb ball arithmetic (the jet uses erf' = 2 exp(-x^2)/sqrt(pi))",
            "citation": f"{HAST}, as printed in {HANDBOOK}, formula {num}, p. 299", "src_short": "Hastings 1955",
            "wording": word, "fig": fig, "strict": False, "prior": wiki_erf
            + (" The same coefficients appear in J. D. Cook's stand-alone erf code "
               "(https://www.johndcook.com/blog/python_erf/), which gives no error figure." if num == "7.1.26" else ""),
            "stated_range": "0 <= x < infinity", "range_text": "0 <= x < oo",
            "proven_range": "0 <= x <= 6 by the box prover; x >= 6 by the tail lemma: the whole printed range",
            "pieces": [("on [0, 6]", AE(ap, Q.as_erf_exact), {"x": (0, 6)}, (), {})],
            "lemmas": [(lem, lst)], "spoiled_test": T_ERF, "notes": ABS_NOTE,
        })

    # ------------------------------------------------------------------ normal distribution, p. 932
    T_NORM = "test_as_normal_bounds_two_sided_and_spoiled_coefficient_refused"
    wiki_norm = ("Wikipedia, 'Normal distribution', numerical approximations "
                 "(https://en.wikipedia.org/wiki/Normal_distribution) repeats this formula (as Zelen and Severo "
                 "1964) with the same coefficients (cross-checked here) and the same figure, 'absolute error "
                 "|eps(x)| < 7.5 x 10^-8', without a derivation. No published error analysis of the figure was "
                 "found; ours is a proof of a known figure.")
    none_found = None                     # filled in by build() once the verdict is known
    for num, cf, fig, form in (("26.2.16", Q.AS_26_2_16, "1e-5", "t"), ("26.2.17", Q.AS_26_2_17, "7.5e-8", "t"),
                               ("26.2.18", Q.AS_26_2_18, "2.5e-4", 4), ("26.2.19", Q.AS_26_2_19, "1.5e-7", 16)):
        if form == "t":
            ap, lem = Q.as_q_t(cf), Q.as_q_t_tail(8, cf)
            n = len(cf) - 1
            ftxt = (f"P(x) ~ 1 - Z(x) (a1 t + ... + a{n} t^{n}), t = 1/(1 + p x), Z(x) = exp(-x^2/2)/sqrt(2 pi); "
                    f"p = {cf[0]}; coefficients {cs(cf[1:])}")
            word = (f"P(x) = 1 - Z(x)(a1 t + ... + a{n} t^{n}) + eps(x), t = 1/(1 + p x), |eps(x)| < "
                    f"{fig.replace('e', ' x 10^')}  [0 <= x < oo]")
            lst = ("for x >= 8: |Z(x)(a1 t + ...) - Q(x)| <= Q(8) + Z(8) sum |a_k| tmax^k, tmax = 1/(1 + 8p) "
                   "(as_q_t_tail)")
            title = (f"Normal distribution function, {n}-term formula in t = 1/(1 + p x) (Abramowitz and Stegun "
                     f"{num}; Hastings 1955)" + (", the Zelen-Severo formula" if num == "26.2.17" else ""))
        else:
            ap, lem = Q.as_q_pow(cf, form), Q.as_q_pow_tail(8, cf, form)
            n = len(cf)
            ftxt = f"P(x) ~ 1 - (1/2)(1 + c1 x + ... + c{n} x^{n})^-{form}; coefficients {cs(cf)}"
            word = (f"P(x) = 1 - (1/2)(1 + c1 x + ... + c{n} x^{n})^-{form} + eps(x), |eps(x)| < "
                    f"{fig.replace('e', ' x 10^')}  [0 <= x < oo]")
            lst = (f"for x >= 8: approx - Q = D(x)^-{form}/2 - Q(x) is a difference of two positive decreasing "
                   f"quantities, so its size is at most max(Q(8), D(8)^-{form}/2) (as_q_pow_tail)")
            title = (f"Normal distribution function, formula with a {form}th power of a polynomial (Abramowitz and "
                     f"Stegun {num}; Hastings 1955)")
        build({
            "num": num, "id": f"as-{num.replace('.', '-')}-normal-cdf", "title": title, "page": 932,
            "plain": "A quick formula for the area under the normal (bell) curve up to x, used in statistics, "
                     "finance and engineering code and in pocket calculators; the handbook prints its largest error.",
            "formula": ftxt,
            "exact": "P(x) = 1 - Q(x), Q(x) = erfc(x/sqrt 2)/2 (Arb); the error of P is minus the error of the "
                     "bracketed approximation of Q, which is what is enclosed",
            "citation": f"{HAST}, as printed in {HANDBOOK}, formula {num}, p. 932", "src_short": "Hastings 1955",
            "wording": word, "fig": fig, "strict": True, "prior": wiki_norm if num == "26.2.17" else none_found,
            "stated_range": "0 <= x < infinity", "range_text": "0 <= x < oo",
            "proven_range": "0 <= x <= 8 by the box prover; x >= 8 by the tail lemma: the whole printed range",
            "pieces": [("on [0, 8]", AE(ap, Q.as_Q_exact), {"x": (0, 8)}, (), {})],
            "lemmas": [(lem, lst)], "spoiled_test": T_NORM, "notes": ABS_NOTE,
        })
    for num, cf, fig in (("26.2.20", Q.AS_26_2_20, "2.7e-3"), ("26.2.21", Q.AS_26_2_21, "2.3e-4")):
        top = 2 * (len(cf) - 1)
        build({
            "num": num, "id": f"as-{num.replace('.', '-')}-normal-density", "page": 932 if num == "26.2.20" else 933,
            "title": f"Normal density, reciprocal of an even polynomial of degree {top} (Abramowitz and Stegun {num}; "
                     "Hastings 1955)",
            "plain": "A formula for the height of the normal (bell) curve that needs no exponential, from the same "
                     "handbook table as the area formulas.",
            "formula": f"Z(x) ~ 1/(c0 + c2 x^2 + ... + c{top} x^{top}); coefficients {cs(cf)}",
            "exact": "Z(x) = exp(-x^2/2)/sqrt(2 pi) (Arb)",
            "citation": f"{HAST}, as printed in {HANDBOOK}, formula {num}, p. {932 if num == '26.2.20' else 933}",
            "src_short": "Hastings 1955",
            "wording": f"Z(x) = (c0 + c2 x^2 + ... + c{top} x^{top})^-1 + eps(x), |eps(x)| < "
                       f"{fig.replace('e', ' x 10^')}  [0 <= x < oo]",
            "fig": fig, "strict": True, "prior": none_found,
            "stated_range": "0 <= x < infinity", "range_text": "0 <= x < oo",
            "proven_range": "0 <= x <= 10 by the box prover; x >= 10 by the tail lemma: the whole printed range",
            "pieces": [("on [0, 10]", AE(Q.as_z_rat(cf), Q.as_Z_exact), {"x": (0, 10)}, (), {})],
            "lemmas": [(Q.as_z_rat_tail(10, cf),
                        "for x >= 10: the denominator D(x) >= D(10) > 0 (each negative coefficient is dominated by "
                        "the next one from x = 10 on) and 0 < Z(x) <= Z(10), so |1/D - Z| <= max(Z(10), 1/D(10)) "
                        "(as_z_rat_tail)")],
            "spoiled_test": T_NORM, "notes": ABS_NOTE,
        })

    # ------------------------------------------------------------------ inverse normal, p. 933
    T_INV = "test_as_inverse_normal_two_sided_and_spoiled_coefficient_refused"
    voutier = ("P. M. Voutier, 'A New Approximation to the Normal Distribution Quantile Function', arXiv:1002.0567 "
               "(2010), https://arxiv.org/abs/1002.0567, quotes the handbook's figure for 26.2.23 ('max absolute "
               "error less than 4.5 x 10^-4') and remarks that the error graph on Hastings' Sheet 68 shows the "
               "formula is close to the best of its form; no proof or independent maximum is given. Ours is a "
               "proof of a known figure.")
    voutier22 = ("P. M. Voutier, arXiv:1002.0567 (2010), https://arxiv.org/abs/1002.0567, identifies 26.2.22 and "
                 "26.2.23 as Hastings' Sheets 67 and 68 and discusses the accuracy of 26.2.23 only; no error "
                 "analysis of 26.2.22 was found. Ours is a proof of a known figure.")
    for num, cf, fig in (("26.2.22", Q.AS_26_2_22, "3e-3"), ("26.2.23", Q.AS_26_2_23, "4.5e-4")):
        h = Q.as_inv_error(cf)
        nn, dd = cf
        build({
            "num": num, "id": f"as-{num.replace('.', '-')}-inverse-normal", "page": 933,
            "title": f"Inverse normal distribution (normal quantile), rational formula in t = sqrt(ln(1/p^2)) "
                     f"(Abramowitz and Stegun {num}; Hastings 1955)",
            "plain": "A quick formula for the point of the normal (bell) curve that leaves a given tail probability "
                     "p, used to turn random numbers into normal deviates and to look up critical values without "
                     "tables.",
            "formula": f"x_p ~ t - (c0 + c1 t + ...)/(1 + d1 t + ...), t = sqrt(ln(1/p^2)); numerator "
                       f"{cs(nn)}; denominator {cs(dd)}",
            "exact": "x_p defined by Q(x_p) = p. The sweep is over x = x_p >= 0 with p = Q(x) exactly (a bijection "
                     "of [0, oo) and (0, 1/2]), so no equation is solved; t^2 = -2 ln Q(x) = x^2 + ln(2 pi) - 2 ln "
                     "R(x) with Mills' ratio R = Q/Z enclosed by Arb (erfc, or the confluent hypergeometric U for "
                     "x >= 4), and the error is formed as M/(t + x) - g(t), free of cancellation",
            "citation": f"{HAST}, Sheets 67 and 68, as printed in {HANDBOOK}, formula {num}, p. 933",
            "src_short": "Hastings 1955",
            "wording": f"x_p = t - (c0 + c1 t + ...)/(1 + d1 t + ...) + eps(p), t = sqrt(ln(1/p^2)), |eps(p)| < "
                       f"{fig.replace('e', ' x 10^')}  [Rational Approximations for x_p where Q(x_p) = p, 0 < p <= .5]",
            "fig": fig, "strict": True, "prior": voutier if num == "26.2.23" else voutier22,
            "stated_range": "0 < p <= 0.5", "range_text": "0 < p <= 0.5",
            "proven_range": "x_p in [0, 8], [8, 38] and [38, 1e7] by the box prover (p from 0.5 down to Q(1e7), "
                            "about 10^(-2.17e13)); x_p >= 1e7 (all smaller p > 0) by the tail lemma: the whole "
                            "printed range",
            "pieces": [("x_p in [0, 8]", h, {"x": (0, 8)}, (), {}),
                       ("x_p in [8, 38]", h, {"x": (8, 38)}, ("x",), {}),
                       ("x_p in [38, 1e7]", h, {"x": (38, 1e7)}, ("x",), {})],
            "runs_note": lambda rs: ("On 0 <= x_p <= 38 alone, that is for every p >= Q(38) (about 2.9e-316, so "
                                     "for every normal double-precision p), the proven largest error lies between "
                                     f"{low(max(r['error_at_least'] for r in rs[:2]))} and "
                                     f"{high(max(r['bound'] for r in rs[:2]))}."),
            "lemmas": [(Q.as_inv_tail(1e7, cf),
                        "for x_p >= 1e7: 0 < t - x_p < [ln(2 pi) + 2 ln x - 2 ln(1 - 1/x^2)]/(2x), decreasing in x "
                        "(from (1/x)(1 - 1/x^2) < R(x) < 1/x), and 0 < g(t) < (sum c_k/d_(k+1))/x; the error is "
                        "the difference of these two positive numbers (as_inv_tail)")],
            "spoiled_test": T_INV,
            "notes": "The error is absolute in x_p, as the handbook defines eps(p). The witness point is given as "
                     "x_p; p = Q(x_p).",
            "where": lambda w: (f"Witness x_p = {w['x']:.6g}, that is p = Q(x_p) = "
                                + (f"{0.5 * math.erfc(w['x'] / math.sqrt(2)):.4g}." if w["x"] < 37 else
                                   f"about 10^{-(w['x'] ** 2 / 2 + math.log(w['x'] * math.sqrt(2 * math.pi))) / math.log(10):.0f}"
                                   " (far below the smallest double-precision number).")),
        })

    # ------------------------------------------------------------------ exponential integral, p. 231
    T_E1 = "test_as_e1_bounds_two_sided_and_spoiled_coefficient_refused"
    wiki_e1 = ("Wikipedia, 'Exponential integral', approximations (https://en.wikipedia.org/wiki/Exponential_integral) "
               "lists 5.1.53 and 5.1.56 together as the 'Allen and Hastings' approximation with the coefficients "
               "rounded to five decimals (they agree with the handbook's digits) and without an accuracy figure. "
               "No published error analysis was found.")
    build({
        "num": "5.1.53", "id": "as-5-1-53-exponential-integral", "page": 231,
        "title": "Exponential integral E1 for small argument, polynomial for E1(x) + ln x (Abramowitz and Stegun "
                 "5.1.53; Allen 1954)",
        "plain": "A polynomial for the exponential integral E1(x) at small x (after the logarithm is split off), "
                 "used for the Theis well function in groundwater work and in heat-transfer and radiation codes.",
        "formula": f"E1(x) + ln x ~ a0 + a1 x + ... + a5 x^5; a0..a5 = {cs(Q.AS_5_1_53)}",
        "exact": "E1(x) + ln x = -gamma + Ein(x), Ein(x) = sum_(n>=1) (-1)^(n+1) x^n/(n n!) (A&S 5.1.11): 40 terms "
                 "and a proven remainder; no logarithm is evaluated, so x = 0 is included",
        "citation": "E. E. Allen, Note 169, Mathematical Tables and Other Aids to Computation 8, 240 (1954), as "
                    f"printed in {HANDBOOK}, formula 5.1.53, p. 231",
        "src_short": "Allen 1954",
        "wording": "E1(x) + ln x = a0 + a1 x + a2 x^2 + a3 x^3 + a4 x^4 + a5 x^5 + eps(x), |eps(x)| < 2 x 10^-7  "
                   "[0 <= x <= 1]",
        "fig": "2e-7", "strict": True, "prior": wiki_e1,
        "stated_range": "0 <= x <= 1", "range_text": "0 <= x <= 1",
        "proven_range": "0 <= x <= 1 by the box prover: the whole printed range, both ends included",
        "pieces": [("on [0, 1]", AE(Q.as_e1_poly(), Q.as_e1_plus_log_exact), {"x": (0, 1)}, (), {})],
        "spoiled_test": T_E1, "notes": ABS_NOTE,
    })
    for num, cf, fig, lo, hi, src, short in (
            ("5.1.54", Q.AS_5_1_54, "5e-5", 1, 1e5, HAST, "Hastings 1955"),
            ("5.1.55", Q.AS_5_1_55, "1e-7", 10, 1e5,
             "C. Hastings, Jr., Note 143, Mathematical Tables and Other Aids to Computation 7, 68 (1953)",
             "Hastings 1953"),
            ("5.1.56", Q.AS_5_1_56, "2e-8", 1, 1e6, HAST, "Hastings 1955")):
        n = len(cf[0]) - 1
        build({
            "num": num, "id": f"as-{num.replace('.', '-')}-exponential-integral", "page": 231,
            "title": f"Exponential integral E1 for x >= {lo}, ratio of two polynomials of degree {n} for "
                     f"x exp(x) E1(x) (Abramowitz and Stegun {num}; {short})",
            "plain": "A ratio of two polynomials for the exponential integral E1(x) at larger x, used for the Theis "
                     "well function in groundwater work and in heat-transfer and radiation codes.",
            "formula": f"x exp(x) E1(x) ~ (x^{n} + a1 x^{n - 1} + ... + a{n})/(x^{n} + b1 x^{n - 1} + ... + b{n}); "
                       f"a1..a{n} = {cs(cf[0][1:])}; b1..b{n} = {cs(cf[1][1:])}",
            "exact": "x exp(x) E1(x) with Arb's E1; increasing and concave (integral representation), so it and "
                     "its derivative are enclosed on a box by their end values",
            "citation": f"{src}, as printed in {HANDBOOK}, formula {num}, p. 231", "src_short": short,
            "wording": f"x e^x E1(x) = (x^{n} + a1 x^{n - 1} + ... + a{n})/(x^{n} + b1 x^{n - 1} + ... + b{n}) + "
                       f"eps(x), |eps(x)| < {'10^-7' if num == '5.1.55' else fig.replace('e', ' x 10^')}  "
                       f"[{lo} <= x < oo]",
            "fig": fig, "strict": True, "prior": (wiki_e1 + " Ours is a proof of a known figure.") if num == "5.1.56" else none_found,
            "stated_range": f"{lo} <= x < infinity", "range_text": f"{lo} <= x < oo",
            "proven_range": f"{lo} <= x <= {hi:g} by the box prover; x >= {hi:g} by the tail lemma: the whole "
                            "printed range",
            "pieces": [(f"on [{lo}, {hi:g}]", AE(Q.as_e1_rat(cf), Q.as_xexe1_exact), {"x": (lo, hi)}, ("x",), {})],
            "lemmas": [(Q.as_e1_rat_tail(hi, cf),
                        f"for x >= {hi:g}, u = 1/x: x exp(x) E1(x) = 1 - u + 2 theta u^2 with 0 < theta < 1 (two "
                        "integrations by parts), so |approx - exact| <= sum_k |a_k - b_k + b_(k-1)| u^k + b_n "
                        "u^(n+1) + 2 u^2 (as_e1_rat_tail)")],
            "spoiled_test": T_E1,
            "notes": "The error is absolute in x exp(x) E1(x), exactly as the handbook defines eps(x).",
        })

    # ------------------------------------------------------------------ complete elliptic integrals, pp. 591-592
    T_ELL = "test_as_elliptic_bounds_two_sided_and_spoiled_coefficient_refused"
    for num, cf, fig, kind, strict, page in (("17.3.33", Q.AS_17_3_33, "3e-5", "K", False, 591),
                                             ("17.3.34", Q.AS_17_3_34, "2e-8", "K", False, 591),
                                             ("17.3.35", Q.AS_17_3_35, "4e-5", "E", True, 592),
                                             ("17.3.36", Q.AS_17_3_36, "2e-8", "E", True, 592)):
        n = len(cf[0]) - 1
        kindname = "first" if kind == "K" else "second"
        build({
            "num": num, "id": f"as-{num.replace('.', '-')}-elliptic-{kind.lower()}", "page": page,
            "title": f"Complete elliptic integral of the {kindname} kind {kind}(m), polynomials of degree {n} in "
                     f"m1 = 1 - m with a logarithm (Abramowitz and Stegun {num}; Hastings 1955)",
            "plain": f"A quick formula for the complete elliptic integral {kind}(m), which appears in pendulum "
                     "periods, coil inductance, magnetic fields of loops and ellipse perimeters; used where no "
                     "library routine is at hand.",
            "formula": f"{kind}(m) ~ [a0 + a1 m1 + ... + a{n} m1^{n}] + [b0 + b1 m1 + ... + b{n} m1^{n}] ln(1/m1), "
                       f"m1 = 1 - m; a0..a{n} = {cs(cf[0])}; b0..b{n} = {cs(cf[1])}",
            "exact": f"{kind}(m): for m1 <= 0.5 its expansion about m = 1 (DLMF 19.12.1 - 19.12.3), "
                     f"{Q.AS_ELLIP_TERMS + 1} terms and a proven remainder, subtracted from the formula coefficient "
                     "by coefficient; for m1 >= 0.5 the Gauss hypergeometric function (Arb; nullius.published2a)",
            "citation": f"{HAST}, as printed in {HANDBOOK}, formula {num}, p. {page}", "src_short": "Hastings 1955",
            "wording": f"{kind}(m) = [a0 + a1 m1 + ... + a{n} m1^{n}] + [b0 + b1 m1 + ... + b{n} m1^{n}] ln(1/m1) "
                       f"+ eps(m), |eps(m)| {'<' if strict else '<='} {fig.replace('e', ' x 10^')}  [Polynomial "
                       "Approximations (0 <= m < 1)]",
            "fig": fig, "strict": strict, "prior": none_found,
            "stated_range": "0 <= m < 1 (m1 = 1 - m in (0, 1])", "range_text": "0 <= m < 1",
            "proven_range": "m1 in [1e-9, 0.5] and [0.5, 1] by the box prover; 0 < m1 <= 1e-9 (m up to 1, where K "
                            "has its logarithmic singularity) by the lemma: the whole printed range",
            "pieces": [("m1 in [1e-9, 0.5] (series about m = 1)", Q.as_ellip_error_series(kind, cf),
                        {"m1": (1e-9, 0.5)}, ("m1",), {}),
                       ("m1 in [0.5, 1] (hypergeometric)", AE(Q.as_ellip_approx(cf), Q.as_ellip_exact(kind)),
                        {"m1": (0.5, 1)}, (), {})],
            "lemmas": [(Q.as_ellip_small_lemma(kind, cf, 1e-9),
                        "for 0 < m1 <= 1e-9: the coefficient of ln(1/m1) at m1 = 0 is exact, so |exact - approx| <= "
                        "sum_j |P_j - A_j| m1^j + ln(1/m1) sum_(j>=1) |S_j - B_j| m1^j + remainder, every term "
                        "largest at m1 = 1e-9 (as_ellip_small_lemma)")],
            "spoiled_test": T_ELL,
            "notes": "The error is absolute, exactly as the handbook defines eps(m).",
            "where": lambda w: f"Witness m1 = {w['m1']:.6g}, that is m = {1 - w['m1']:.6g}.",
        })

    # ------------------------------------------------------------------ gamma function, p. 257
    T_GAM = "test_as_gamma_bounds_two_sided_and_spoiled_coefficient_refused"
    for num, cf, fig in (("6.1.35", Q.AS_6_1_35, "5e-5"), ("6.1.36", Q.AS_6_1_36, "3e-7")):
        n = len(cf) - 1
        build({
            "num": num, "id": f"as-{num.replace('.', '-')}-gamma", "page": 257,
            "title": f"Gamma function on one unit interval, polynomial of degree {n} for Gamma(x + 1) (Abramowitz "
                     f"and Stegun {num}; Hastings 1955)",
            "plain": "A polynomial for the gamma function (the factorial between whole numbers) on 0 <= x <= 1; "
                     "other arguments are reached by the recurrence. Used in small numerical libraries.",
            "formula": f"Gamma(x + 1) = x! ~ 1 + a1 x + ... + a{n} x^{n}; a1..a{n} = {cs(cf[1:])}",
            "exact": "Gamma(x + 1) (Arb); Gamma' is increasing (Gamma'' > 0), so it is enclosed on a box by its "
                     "end values",
            "citation": f"{HAST}, as printed in {HANDBOOK}, formula {num}, p. 257", "src_short": "Hastings 1955",
            "wording": f"Gamma(x + 1) = x! = 1 + a1 x + ... + a{n} x^{n} + eps(x), |eps(x)| <= "
                       f"{fig.replace('e', ' x 10^')}  [0 <= x <= 1]",
            "fig": fig, "strict": False, "prior": none_found,
            "stated_range": "0 <= x <= 1", "range_text": "0 <= x <= 1",
            "proven_range": "0 <= x <= 1 by the box prover: the whole printed range",
            "pieces": [("on [0, 1]", AE(Q.as_gamma1_poly(cf), Q.as_gamma1_exact), {"x": (0, 1)}, (), {})],
            "spoiled_test": T_GAM, "notes": ABS_NOTE,
        })

    # ------------------------------------------------------------------ elementary functions, chapter 4
    T_LOG = "test_as_logarithm_bounds_two_sided_and_spoiled_coefficient_refused"
    T_EXP = "test_as_exponential_bounds_two_sided_and_spoiled_coefficient_refused"
    T_CIR = "test_as_circular_bounds_two_sided_and_spoiled_coefficient_refused"
    T_INC = "test_as_inverse_circular_bounds_two_sided_and_spoiled_coefficient_refused"
    half_pi, quarter_pi, ln2 = math.pi / 2, math.pi / 4, math.log(2)

    def odd(cf):
        return cs(cf[1::2])

    ch4 = [
        ("4.1.41", "log10", 68, "6e-4", False, HAST, "Hastings 1955",
         "Common logarithm, two-term formula in t = (x - 1)/(x + 1)",
         f"log10 x ~ a1 t + a3 t^3, t = (x - 1)/(x + 1); a1, a3 = {odd(Q.AS_4_1_41)}",
         "log10 x = a1 t + a3 t^3 + eps(x), t = (x - 1)/(x + 1), |eps(x)| <= 6 x 10^-4  [1/sqrt(10) <= x <= sqrt(10)]",
         "1/sqrt(10) <= x <= sqrt(10)", Q.as_log10_error(Q.AS_4_1_41), {"s": (-1, 1)},
         "log10 x; swept over s in [-1, 1] with x = 10^(s/2), so log10 x = s/2 and t = tanh(s ln(10)/4) exactly",
         lambda w: f"Witness s = {w['s']:.6g}, that is x = 10^(s/2) = {10 ** (w['s'] / 2):.6g}.", T_LOG),
        ("4.1.42", "log10", 68, "1e-7", False, HAST, "Hastings 1955",
         "Common logarithm, five-term formula in t = (x - 1)/(x + 1)",
         f"log10 x ~ a1 t + a3 t^3 + a5 t^5 + a7 t^7 + a9 t^9, t = (x - 1)/(x + 1); a1..a9 = {odd(Q.AS_4_1_42)}",
         "log10 x = a1 t + a3 t^3 + a5 t^5 + a7 t^7 + a9 t^9 + eps(x), t = (x - 1)/(x + 1), |eps(x)| <= 10^-7  "
         "[1/sqrt(10) <= x <= sqrt(10)]",
         "1/sqrt(10) <= x <= sqrt(10)", Q.as_log10_error(Q.AS_4_1_42), {"s": (-1, 1)},
         "log10 x; swept over s in [-1, 1] with x = 10^(s/2), so log10 x = s/2 and t = tanh(s ln(10)/4) exactly",
         lambda w: f"Witness s = {w['s']:.6g}, that is x = 10^(s/2) = {10 ** (w['s'] / 2):.6g}.", T_LOG),
        ("4.1.43", "ln1p", 68, "1e-5", False, HAST, "Hastings 1955",
         "Natural logarithm ln(1 + x), polynomial of degree 5",
         f"ln(1 + x) ~ a1 x + ... + a5 x^5; a1..a5 = {cs(Q.AS_4_1_43[1:])}",
         "ln(1 + x) = a1 x + a2 x^2 + a3 x^3 + a4 x^4 + a5 x^5 + eps(x), |eps(x)| <= 1 x 10^-5  [0 <= x <= 1]",
         "0 <= x <= 1", Q.as_ln1p_error(Q.AS_4_1_43), {"x": (0, 1)}, "ln(1 + x) (Arb)", None, T_LOG),
        ("4.1.44", "ln1p", 69, "3e-8", False, HAST, "Hastings 1955",
         "Natural logarithm ln(1 + x), polynomial of degree 8",
         f"ln(1 + x) ~ a1 x + ... + a8 x^8; a1..a8 = {cs(Q.AS_4_1_44[1:])}",
         "ln(1 + x) = a1 x + a2 x^2 + ... + a8 x^8 + eps(x), |eps(x)| <= 3 x 10^-8  [0 <= x <= 1]",
         "0 <= x <= 1", Q.as_ln1p_error(Q.AS_4_1_44), {"x": (0, 1)}, "ln(1 + x) (Arb)", None, T_LOG),
    ]
    for num, cf, fig in (("4.2.43", Q.AS_4_2_43, "3e-3"), ("4.2.44", Q.AS_4_2_44, "3e-5"),
                         ("4.2.45", Q.AS_4_2_45, "2e-10")):
        n = len(cf) - 1
        ch4.append((num, "expm", 71, fig, False, CARL, "Carlson and Goldstein 1955",
                    f"Exponential exp(-x) on 0 <= x <= ln 2, polynomial of degree {n}",
                    f"exp(-x) ~ 1 + a1 x + ... + a{n} x^{n}; a1..a{n} = {cs(cf[1:])}",
                    f"e^(-x) = 1 + a1 x + ... + a{n} x^{n} + eps(x), |eps(x)| <= {fig.replace('e', ' x 10^')}  "
                    "[0 <= x <= ln 2]",
                    "0 <= x <= ln 2", Q.as_series_abs_error("expm", cf), {"s": (0, 1)},
                    "exp(-x) by its power series (31 terms and a proven remainder), subtracted from the polynomial "
                    "coefficient by coefficient; swept over s in [0, 1] with x = s ln 2",
                    lambda w: f"Witness s = {w['s']:.6g}, that is x = s ln 2 = {w['s'] * ln2:.6g}.", T_EXP))
    for num, cf, fig, strict in (("4.2.46", Q.AS_4_2_46, "7e-4", False), ("4.2.47", Q.AS_4_2_47, "5e-8", True)):
        n = len(cf) - 1
        ch4.append((num, "pow10", 71, fig, strict, HAST, "Hastings 1955",
                    f"Power of ten 10^x on 0 <= x <= 1, square of a polynomial of degree {n}",
                    f"10^x ~ (1 + a1 x + ... + a{n} x^{n})^2; a1..a{n} = {cs(cf[1:])}",
                    f"10^x = (1 + a1 x + ... + a{n} x^{n})^2 + eps(x), |eps(x)| {'<' if strict else '<='} "
                    f"{fig.replace('e', ' x 10^')}  [0 <= x <= 1]",
                    "0 <= x <= 1", Q.as_pow10_error(cf), {"x": (0, 1)}, "10^x = exp(x ln 10) (Arb)", None, T_EXP))
    trig = {"sinc": ("sin(x)/x", "sin x / x", half_pi, "pi/2", "Sine, sin(x)/x"),
            "cos": ("cos x", "cos x", half_pi, "pi/2", "Cosine"),
            "tanx": ("tan(x)/x", "tan x / x", quarter_pi, "pi/4", "Tangent, tan(x)/x"),
            "xcot": ("x cot x", "x cot x", quarter_pi, "pi/4", "Cotangent, x cot x")}
    for num, kind, cf, fig in (("4.3.96", "sinc", Q.AS_4_3_96, "2e-4"), ("4.3.97", "sinc", Q.AS_4_3_97, "2e-9"),
                               ("4.3.98", "cos", Q.AS_4_3_98, "9e-4"), ("4.3.99", "cos", Q.AS_4_3_99, "2e-9"),
                               ("4.3.100", "tanx", Q.AS_4_3_100, "1e-3"), ("4.3.101", "tanx", Q.AS_4_3_101, "2e-8"),
                               ("4.3.102", "xcot", Q.AS_4_3_102, "3e-5"), ("4.3.103", "xcot", Q.AS_4_3_103, "4e-10")):
        fn, fword, top, toptxt, nm = trig[kind]
        n = 2 * (len(cf) - 1)
        ch4.append((num, kind, 76, fig, False, CARL, "Carlson and Goldstein 1955",
                    f"{nm} on 0 <= x <= {toptxt}, even polynomial of degree {n}",
                    f"{fn} ~ 1 + a2 x^2 + ... + a{n} x^{n}; a2..a{n} = {cs(cf[1:])}",
                    f"{fword} = 1 + a2 x^2 + ... + a{n} x^{n} + eps(x), |eps(x)| <= {fig.replace('e', ' x 10^')}  "
                    f"[0 <= x <= {toptxt}]",
                    f"0 <= x <= {toptxt}", Q.as_series_abs_error(kind, cf), {"s": (0, 1)},
                    f"{fn} by its power series in x^2 (31 terms and a proven remainder), subtracted from the "
                    f"polynomial coefficient by coefficient, so no 0/0 is formed at x = 0; swept over s in [0, 1] "
                    f"with x = s {toptxt}",
                    (lambda top, toptxt: lambda w: f"Witness s = {w['s']:.6g}, that is x = s {toptxt} = "
                                                   f"{w['s'] * top:.6g}.")(top, toptxt), T_CIR))
    for num, cf, fig in (("4.4.45", Q.AS_4_4_45, "5e-5"), ("4.4.46", Q.AS_4_4_46, "2e-8")):
        n = len(cf) - 1
        ch4.append((num, "asin", 81, fig, False, HAST, "Hastings 1955",
                    f"Arcsine on 0 <= x <= 1, pi/2 minus sqrt(1 - x) times a polynomial of degree {n}",
                    f"arcsin x ~ pi/2 - sqrt(1 - x)(a0 + a1 x + ... + a{n} x^{n}); a0..a{n} = {cs(cf)}",
                    f"arcsin x = pi/2 - (1 - x)^(1/2) (a0 + a1 x + ... + a{n} x^{n}) + eps(x), |eps(x)| <= "
                    f"{fig.replace('e', ' x 10^')}  [0 <= x <= 1]",
                    "0 <= x <= 1", Q.as_asin_error(cf), {"u": (0, 1)},
                    "arcsin x = pi/2 - 2 arctan(u/sqrt(2 - u^2)), u = sqrt(1 - x) (Arb's arctan); swept over u in "
                    "[0, 1], where the error is smooth and pi/2 cancels exactly",
                    lambda w: f"Witness u = {w['u']:.6g}, that is x = 1 - u^2 = {1 - w['u'] ** 2:.6g}.", T_INC))
    ch4 += [
        ("4.4.47", "atan", 81, "1e-5", False, HAST, "Hastings 1955",
         "Arctangent on -1 <= x <= 1, odd polynomial of degree 9",
         f"arctan x ~ a1 x + a3 x^3 + a5 x^5 + a7 x^7 + a9 x^9; a1..a9 = {odd(Q.AS_4_4_47)}",
         "arctan x = a1 x + a3 x^3 + a5 x^5 + a7 x^7 + a9 x^9 + eps(x), |eps(x)| <= 10^-5  [-1 <= x <= 1]",
         "-1 <= x <= 1", Q.as_atan_poly_error(Q.AS_4_4_47), {"x": (-1, 1)}, "arctan x (Arb)", None, T_INC),
        ("4.4.48", "atan", 81, "5e-3", False,
         "C. Hastings, Jr., Note 143, Mathematical Tables and Other Aids to Computation (1953)", "Hastings 1953",
         "Arctangent on -1 <= x <= 1, the one-constant formula x/(1 + 0.28 x^2)",
         f"arctan x ~ x/(1 + {Q.AS_4_4_48} x^2)",
         "arctan x = x/(1 + .28 x^2) + eps(x), |eps(x)| <= 5 x 10^-3  [-1 <= x <= 1]",
         "-1 <= x <= 1", Q.as_atan_rat_error(), {"x": (-1, 1)}, "arctan x (Arb)", None, T_INC),
        ("4.4.49", "atanc", 81, "2e-8", False, CARL, "Carlson and Goldstein 1955",
         "Arctangent, arctan(x)/x on 0 <= x <= 1, even polynomial of degree 16",
         f"arctan(x)/x ~ 1 + a2 x^2 + ... + a16 x^16; a2..a16 = {cs(Q.AS_4_4_49[1:])}",
         "arctan x / x = 1 + sum_(k=1..8) a_2k x^2k + eps(x), |eps(x)| <= 2 x 10^-8  [0 <= x <= 1]",
         "0 <= x <= 1", Q.as_atanc_error(Q.AS_4_4_49), {"x": (0, 1)},
         "arctan(x)/x (value 1 at x = 0), decreasing; its derivative -phi(x)/x^2 with phi(x) = arctan x - "
         "x/(1 + x^2) increasing and at most (2/3) x^3, so both are enclosed on any box from x = 0 on", None, T_INC),
    ]
    plain4 = {
        "log10": "A short formula for the common logarithm over one decade around 1, from the handbook's table of "
                 "polynomial approximations used in early computer libraries and still copied into embedded code.",
        "ln1p": "A polynomial for ln(1 + x) on 0 <= x <= 1, from the handbook's table of approximations used in "
                "early computer libraries and still copied into embedded code.",
        "expm": "A polynomial for exp(-x) on 0 <= x <= ln 2 (other arguments by halving and doubling), from the "
                "handbook's table of approximations used in early computer libraries.",
        "pow10": "A formula for 10^x on 0 <= x <= 1 (the antilogarithm), from the handbook's table of approximations "
                 "used in early computer libraries.",
        "sinc": "A polynomial for the sine on the first quarter turn, from the handbook's table of approximations "
                "used in early computer libraries and still copied into embedded and graphics code.",
        "cos": "A polynomial for the cosine on the first quarter turn, from the handbook's table of approximations "
               "used in early computer libraries and still copied into embedded and graphics code.",
        "tanx": "A polynomial for the tangent on 0 <= x <= pi/4, from the handbook's table of approximations used "
                "in early computer libraries.",
        "xcot": "A polynomial for the cotangent on 0 <= x <= pi/4, from the handbook's table of approximations used "
                "in early computer libraries.",
        "asin": "A formula for the arcsine (and so the arccosine) on 0 <= x <= 1, widely copied into graphics "
                "shaders and embedded code.",
        "atan": "A short formula for the arctangent on -1 <= x <= 1, widely copied into embedded, signal-processing "
                "and graphics code.",
        "atanc": "A polynomial for the arctangent on 0 <= x <= 1, from the handbook's table of approximations used "
                 "in early computer libraries.",
    }
    nvidia = ("NVIDIA's Cg Toolkit reference implementation of acos (https://developer.nvidia.com/w/cg/acos.html) "
              "uses these four coefficients, cites the handbook, and states 'Absolute error <= 6.7e-5' in place of "
              "the handbook's 5 x 10^-5, without a derivation. The largest error proven here agrees with that "
              "figure up to truncation in its second digit; ours is a proof of a known figure.")
    short_name = {"log10": "log10", "ln1p": "ln", "expm": "exp", "pow10": "pow10", "sinc": "sin", "cos": "cos",
                  "tanx": "tan", "xcot": "cot", "asin": "arcsin", "atan": "arctan", "atanc": "arctan"}
    for (num, fam, page, fig, strict, src, short, title, formula, wording, rng, h, box, exact, where, test) in ch4:
        sp = {
            "num": num, "id": f"as-{num.replace('.', '-')}-{short_name[fam]}",
            "page": page, "title": f"{title} (Abramowitz and Stegun {num}; {short})", "plain": plain4[fam],
            "formula": formula, "exact": exact, "citation": f"{src}, as printed in {HANDBOOK}, formula {num}, p. {page}",
            "src_short": short, "wording": wording, "fig": fig, "strict": strict,
            "prior": nvidia if num == "4.4.45" else none_found,
            "stated_range": rng, "range_text": rng,
            "proven_range": f"{rng} by the box prover: the whole printed range, both ends included",
            "pieces": [("whole range", h, box, (), {})], "spoiled_test": test, "notes": ABS_NOTE,
        }
        if where:
            sp["where"] = where
        if fam == "pow10":
            sp["measured"] = (lambda h: lambda: (lambda m: {
                "relative_error_max": m[0], "at_x": m[1],
                "text": f"the relative error eps(x)/10^x is at most {m[0]:.4g} on the grid (largest near x = "
                        f"{m[1]:.3g}); the handbook defines eps as the absolute error"})(
                sample_max(lambda x: h({"x": x}) / (x * acb(arb(10).log())).exp(), 0, 1)))(h)
        if fam == "tanx":
            sp["measured"] = (lambda h: lambda: (lambda m: {
                "x_times_eps_max": m[0], "at_s": m[1],
                "text": f"x eps(x), the error of the formula read as one for tan x itself, is at most {m[0]:.4g} "
                        "on the grid; the handbook defines eps for tan(x)/x"})(
                sample_max(lambda sv: h({"s": sv}) * sv * acb(arb.pi() / 4), 0, 1)))(h)
        if fam == "tanx":
            sp["second_reading"] = ("error of tan x itself: x times the printed polynomial against tan x, that is "
                                    "x eps(x)", (lambda h: lambda env: h(env) * env["s"] * acb(arb.pi() / 4))(h), box)
        if fam == "asin":
            sp["measured"] = (lambda h: lambda: (lambda m: {
                "eps_over_sqrt_max": m[0], "at_u": m[1],
                "text": f"eps(x)/sqrt(1 - x), the error of the bracketed polynomial as an approximation of "
                        f"arccos(x)/sqrt(1 - x), is at most {m[0]:.4g} on the grid and nearly equal-ripple; at "
                        "x = 0 it equals eps(0) = pi/2 - a0"})(
                sample_max(lambda u: h({"u": u}) / u, 0.001, 1)))(h)
        if num == "4.3.102":
            sp["notes"] = (ABS_NOTE + " The scanned printing marks this formula with an asterisk (a correction "
                           "made in that printing); the formula as it stands in the scan is what is tested.")
        if num == "4.4.45":
            sp["more_claims"] = [{"wording": "Absolute error <= 6.7e-5", "fig": "6.7e-5", "strict": False,
                                  "source": "NVIDIA Cg Toolkit documentation, acos reference implementation "
                                            "(secondary; same coefficients, citing the handbook)",
                                  "url": "https://developer.nvidia.com/w/cg/acos.html", "who": "NVIDIA Cg acos"}]
        build(sp)

    skipped += [
        {"formula": "Abramowitz and Stegun 5.2.36 - 5.2.39 (auxiliary functions f and g of the sine and cosine "
                    "integrals) and 7.3.32 - 7.3.33 (auxiliary functions of the Fresnel integrals)",
         "why": "left for a later batch: optional in the task; each needs its own exact reference with a proven "
                "enclosure on wide boxes and an end-of-range lemma, and the pages were not read here"},
        {"formula": "Abramowitz and Stegun 9.4.x and 9.8.x (Bessel functions)",
         "why": "assigned to another area of this batch"},
        {"formula": "Abramowitz and Stegun 4.1.45, 4.2.48, 4.3.104 (Chebyshev-series coefficient tables of Clenshaw)",
         "why": "the handbook prints coefficients without an error bound, so there is no claim to test"},
        {"formula": "Abramowitz and Stegun 26.2.24 - 26.2.25 (bounds P1..P4 on the normal distribution)",
         "why": "stated as inequalities with a figure of error curves, not as an error bound with a number"},
    ]
    return formulas, skipped


# ====================================================================================================================
# Section `bessel`: Handbook approximations (Abramowitz and Stegun): Bessel and Kelvin functions
# ====================================================================================================================

def section_bessel():
    formulas, skipped = [], []
    PREC = 192
    HB = ("M. Abramowitz and I. A. Stegun (eds.), Handbook of Mathematical Functions, National Bureau of Standards "
          "Applied Mathematics Series 55 (1964); read in the tenth printing (December 1972, with corrections)")
    ALLEN = ("E. E. Allen, Analytical approximations, Math. Tables Aids Comp. 8 (1954) 240-241, and Polynomial "
             "approximations to some modified Bessel functions, Math. Tables Aids Comp. 10 (1956) 162-164")
    url = lambda page: f"https://personal.math.ubc.ca/~cbm/aands/page_{page}.htm"
    FOOT = ("footnote 2 on p. 369 of the handbook: the equations 9.4.1 to 9.4.6 and 9.8.1 to 9.8.8 'were checked at "
            "the National Physical Laboratory by systematic tabulation; new bounds for the errors, epsilon, given "
            "here were obtained as a result'")
    PRIOR_ALLEN = ("The printed bound is itself the outcome of a published numerical check (" + FOOT + "): a "
                   "tabulation, not a proof. No later independent re-check of the bound was found; software "
                   "documentation repeats the handbook's figure (for 9.8.1 and 9.8.2 for example the futuredsp "
                   "library, https://docs.rs/crate/futuredsp/0.0.9/source/src/math/special_funs.rs). Ours is a "
                   "proof of a known figure.")
    PRIOR_KELVIN = ("none found: the handbook gives no source or method for the bounds of 9.11.1 to 9.11.14 on "
                    "pp. 384-385, and no later check was found")
    def ORIG(number, page, claim, kelvin):
        src = ("The handbook names no source or method for the Kelvin-function approximations and their bounds, so "
               "the handbook is the original source of the figure tested." if kelvin else
               "The handbook states that its bounds are new ones obtained at the National Physical Laboratory (they "
               "are not Allen's), so the handbook is the original source of the figure tested.")
        return (f"FOUND: read from the scan of p. {page} of the handbook (tenth printing, December 1972): "
                f"'|epsilon| < {claim}' is printed under {number}, with the range printed above the formula. {src} "
                "No misprint affecting these formulas turned up in the errata searched. Transcription check: the "
                "measured error of every formula sits just under its printed bound, which a wrong digit would "
                "generally break; the coefficients of 9.8.1 and 9.8.2 also agree with an independent open-source "
                "transcription (futuredsp).")

    def sci(v):
        m, e = f"{v:.3e}".split("e")
        return f"{float(m):g}e{int(e)}"

    def poly_text(coefs, var, first=0, step=1):
        out = []
        for k, c in enumerate(coefs):
            p = first + step * k
            term = c if p == 0 else f"{c} {var}" if p == 1 else f"{c} {var}^{p}"
            out.append(term if not out else (" - " + term[1:] if term.startswith("-") else " + " + term))
        return "".join(out)

    def judge(claim, W, B):
        return judge_rule(claim, W, B)

    def entry(number, eid, title, plain, formula, exact, claim, page, rng, proven_range, r, lemmas, prior, spoiled,
              citation, notes=None):
        ts = two_sided(r, *[l["bound"] for l in lemmas], kind="absolute")
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        v = judge(claim, W, B)
        x0 = r["witness"]["x"]
        why = (f"|epsilon| is proven to lie between {low(W)} and {high(B)} at its worst (largest at x = {x0:.6g}), "
               f"{'below' if B < claim else 'above'} the printed {sci(claim)}; the proven ceiling is at most "
               f"{pc1(B, claim, True)}% of the printed bound")
        e = {"id": eid, "area": "bessel", "title": title, "plain": plain, "formula": formula, "exact": exact,
             "citation": citation,
             "claims": [{"wording": f"|epsilon| < {sci(claim)} (printed under {number}; epsilon is the term added to "
                                    f"the polynomial, an absolute error), range {rng}",
                         "source": f"Abramowitz and Stegun, Handbook of Mathematical Functions, {number}, p. {page} "
                                   "(original source of the bound)",
                         "url": url(page), "claimed_error": claim, "kind": "absolute"}],
             "original_wording": ORIG(number, page, sci(claim), number.startswith("9.11")),
             "prior_error_analysis": prior,
             "stated_range": rng, "proven_range": proven_range, **ts,
             "lemmas": [{"range": l["range"], "bound": l["bound"], "statement": l["statement"]} for l in lemmas],
             "runs": [r],
             "verdicts": [{"claim": f"|epsilon| < {sci(claim)} for {rng} (handbook, {number})", "verdict": v,
                           "why": why}],
             "verdict": f"{v}: proven worst |epsilon| between {low(W)} and {high(B)}, printed bound {sci(claim)}",
             "claim_text": f"|epsilon| < {sci(claim)} (A&S {number}, p. {page})",
             "range_text": rng, "spoiled_test": spoiled}
        if notes:
            e["notes"] = notes
        formulas.append(e)
        log(f"  -> {eid}: [{W:.5g}, {B:.4g}] vs {sci(claim)}: {v}")

    # ------------------------------------------------------------------ family (A): ranges that reach 0
    CIT_A = HB + f"; 9.4.x and 9.8.x from {ALLEN}"
    SERIES = ("an entire function of x, enclosed by its power series in x^2/4 to 40 terms (bs_entire_coeffs: "
              "{ref}) with a proven tail below 1e-40 (bs_entire_tail); the series is checked against Arb's Bessel "
              "functions in the tests")
    small = [
        ("9.4.1", "bessel-as-9-4-1-j0", "Bessel function J0 for |x| <= 3 (Abramowitz and Stegun 9.4.1; Allen 1954)",
         "A six-term polynomial for the Bessel function J0, used in countless engineering programs for vibration, "
         "diffraction and signal-processing calculations when a library routine is not at hand.",
         "J0(x)", "J0(x): " + SERIES.format(ref="DLMF 10.2.2"), 5e-8, 369, "-3 <= x <= 3", True),
        ("9.4.2", "bessel-as-9-4-2-y0", "Bessel function Y0 for 0 < x <= 3 (Abramowitz and Stegun 9.4.2; Allen 1954)",
         "The companion formula for the second-kind Bessel function Y0 near the origin: the logarithmic part is "
         "written with the exact J0 and the rest is a polynomial.",
         "Y0(x) - (2/pi) ln(x/2) J0(x)",
         "Y0(x) - (2/pi) ln(x/2) J0(x), with the exact J0 as the handbook prints it: "
         + SERIES.format(ref="DLMF 10.8.2"), 1.4e-8, 369, "0 < x <= 3", False),
        ("9.4.4", "bessel-as-9-4-4-j1", "Bessel function J1 for |x| <= 3 (Abramowitz and Stegun 9.4.4; Allen 1954)",
         "A polynomial for J1(x)/x, the form used to compute the Bessel function J1 (Airy diffraction pattern, "
         "FM sidebands) for small arguments.",
         "J1(x)/x", "J1(x)/x (value 1/2 at x = 0): " + SERIES.format(ref="DLMF 10.2.2"), 1.3e-8, 370,
         "-3 <= x <= 3", True),
        ("9.4.5", "bessel-as-9-4-5-y1", "Bessel function Y1 for 0 < x <= 3 (Abramowitz and Stegun 9.4.5; Allen 1954)",
         "The companion formula for x Y1(x) near the origin, with the logarithmic part written with the exact J1.",
         "x Y1(x) - (2/pi) x ln(x/2) J1(x)",
         "x Y1(x) - (2/pi) x ln(x/2) J1(x), with the exact J1 as the handbook prints it: "
         + SERIES.format(ref="DLMF 10.8.1 with n = 1"), 1.1e-7, 370, "0 < x <= 3", False),
        ("9.8.1", "bessel-as-9-8-1-i0", "Modified Bessel function I0 for |x| <= 3.75 (Abramowitz and Stegun 9.8.1; "
         "Allen 1956)",
         "The polynomial behind the widely copied routine for the modified Bessel function I0 (Kaiser windows, "
         "von Mises distributions, heat conduction in cylinders) for small arguments.",
         "I0(x)", "I0(x): " + SERIES.format(ref="DLMF 10.25.2"), 1.6e-7, 378, "-3.75 <= x <= 3.75", True),
        ("9.8.3", "bessel-as-9-8-3-i1", "Modified Bessel function I1 for |x| <= 3.75 (Abramowitz and Stegun 9.8.3; "
         "Allen 1956)",
         "The polynomial for I1(x)/x behind the widely copied routine for the modified Bessel function I1 for "
         "small arguments.",
         "I1(x)/x", "I1(x)/x (value 1/2 at x = 0): " + SERIES.format(ref="DLMF 10.25.2"), 8e-9, 378,
         "-3.75 <= x <= 3.75", True),
        ("9.8.5", "bessel-as-9-8-5-k0", "Modified Bessel function K0 for 0 < x <= 2 (Abramowitz and Stegun 9.8.5; "
         "Allen 1956)",
         "The small-argument formula for the modified Bessel function K0 (well hydraulics, screened potentials, "
         "fin heat transfer): a logarithm times the exact I0 plus a polynomial.",
         "K0(x) + ln(x/2) I0(x)",
         "K0(x) + ln(x/2) I0(x), with the exact I0 as the handbook prints it: " + SERIES.format(ref="DLMF 10.31.2"),
         1e-8, 379, "0 < x <= 2", False),
        ("9.8.7", "bessel-as-9-8-7-k1", "Modified Bessel function K1 for 0 < x <= 2 (Abramowitz and Stegun 9.8.7; "
         "Allen 1956)",
         "The small-argument formula for x K1(x): a logarithm times the exact I1 plus a polynomial.",
         "x K1(x) - x ln(x/2) I1(x)",
         "x K1(x) - x ln(x/2) I1(x), with the exact I1 as the handbook prints it: "
         + SERIES.format(ref="DLMF 10.31.1 with n = 1"), 8e-9, 379, "0 < x <= 2", False),
        ("9.11.1", "bessel-as-9-11-1-ber", "Kelvin function ber x for |x| <= 8 (Abramowitz and Stegun 9.11.1)",
         "A polynomial for the Kelvin function ber, used for the skin effect in round conductors and for "
         "oscillating viscous flow in pipes.",
         "ber x", "ber x = Re I0(x e^(i pi/4)): " + SERIES.format(ref="DLMF 10.65.2"), 1e-9, 384,
         "-8 <= x <= 8", True),
        ("9.11.2", "bessel-as-9-11-2-bei", "Kelvin function bei x for |x| <= 8 (Abramowitz and Stegun 9.11.2)",
         "A polynomial for the Kelvin function bei, the partner of ber in skin-effect and pulsating-flow formulas.",
         "bei x", "bei x = Im I0(x e^(i pi/4)): " + SERIES.format(ref="DLMF 10.65.2"), 6e-9, 384,
         "-8 <= x <= 8", True),
        ("9.11.3", "bessel-as-9-11-3-ker", "Kelvin function ker x for 0 < x <= 8 (Abramowitz and Stegun 9.11.3)",
         "The formula for the Kelvin function ker: logarithmic terms written with the exact ber and bei, plus a "
         "polynomial.",
         "ker x + ln(x/2) ber x - (pi/4) bei x",
         "ker x + ln(x/2) ber x - (pi/4) bei x, with the exact ber and bei as the handbook prints it: "
         + SERIES.format(ref="DLMF 10.65.5"), 1e-8, 384, "0 < x <= 8", False),
        ("9.11.4", "bessel-as-9-11-4-kei", "Kelvin function kei x for 0 < x <= 8 (Abramowitz and Stegun 9.11.4)",
         "The formula for the Kelvin function kei: logarithmic terms written with the exact bei and ber, plus a "
         "polynomial.",
         "kei x + ln(x/2) bei x + (pi/4) ber x",
         "kei x + ln(x/2) bei x + (pi/4) ber x, with the exact ber and bei as the handbook prints it: "
         + SERIES.format(ref="DLMF 10.65.5"), 3e-9, 384, "0 < x <= 8", False),
        ("9.11.5", "bessel-as-9-11-5-ber-prime", "Derivative ber' x for |x| <= 8 (Abramowitz and Stegun 9.11.5)",
         "A polynomial for the derivative of the Kelvin function ber, needed for current density and loss "
         "formulas in round conductors.",
         "ber' x", "ber' x, the derivative of the power series of ber term by term: "
         + SERIES.format(ref="DLMF 10.65.2"), 2.1e-8, 384, "-8 <= x <= 8", True),
        ("9.11.6", "bessel-as-9-11-6-bei-prime", "Derivative bei' x for |x| <= 8 (Abramowitz and Stegun 9.11.6)",
         "A polynomial for the derivative of the Kelvin function bei.",
         "bei' x", "bei' x, the derivative of the power series of bei term by term: "
         + SERIES.format(ref="DLMF 10.65.2"), 7e-8, 384, "-8 <= x <= 8", True),
        ("9.11.7", "bessel-as-9-11-7-ker-prime", "Derivative ker' x for 0 < x <= 8 (Abramowitz and Stegun 9.11.7)",
         "The formula for the derivative of the Kelvin function ker: terms written with the exact ber, ber' and "
         "bei', plus x times a polynomial.",
         "ker' x + ln(x/2) ber' x + ber(x)/x - (pi/4) bei' x",
         "ker' x + ln(x/2) ber' x + ber(x)/x - (pi/4) bei' x, with the exact ber, ber', bei' as the handbook prints "
         "it: the derivative of the entire part of ker, " + SERIES.format(ref="DLMF 10.65.5"), 8e-8, 384,
         "0 < x <= 8", False),
        ("9.11.8", "bessel-as-9-11-8-kei-prime", "Derivative kei' x for 0 < x <= 8 (Abramowitz and Stegun 9.11.8)",
         "The formula for the derivative of the Kelvin function kei: terms written with the exact bei, bei' and "
         "ber', plus x times a polynomial.",
         "kei' x + ln(x/2) bei' x + bei(x)/x + (pi/4) ber' x",
         "kei' x + ln(x/2) bei' x + bei(x)/x + (pi/4) ber' x, with the exact bei, bei', ber' as the handbook prints "
         "it: the derivative of the entire part of kei, " + SERIES.format(ref="DLMF 10.65.5"), 7e-8, 385,
         "0 < x <= 8", False),
    ]
    log("family (A): ranges that reach 0")
    for number, eid, title, plain, lhs, exact, claim, page, rng, symmetric in small:
        coefs, scale, key, end, first, step, odd = Q.BS_SMALL[number]
        box = {"x": (-end if symmetric else 0, end)}
        r = run(f"A&S {number}", None, None, box, error=Q.bs_small_error(number), prec=PREC)
        var = {"3": "(x/3)", "3.75": "t", "2": "(x/2)", "8": "(x/8)"}[scale]
        p = poly_text(coefs, var, 2 * first, 2 * step)
        formula = f"{lhs} = " + (f"x [{p}]" if odd else p) + " + epsilon" + (", t = x/3.75" if scale == "3.75" else "")
        kelvin = number.startswith("9.11")
        pr = (f"the closed interval {box['x'][0]:g} <= x <= {end:g} by the box prover in one run (the quantity is an "
              "entire function, so x = 0 needs no separate treatment"
              + ("" if symmetric else "; the closed interval contains the stated range") + "); no lemma is needed")
        entry(number, eid, title, plain, formula, exact, claim, page, rng, pr, r, [],
              PRIOR_KELVIN if kelvin else PRIOR_ALLEN, "test_bs_spoiled_small",
              HB if kelvin else CIT_A,
              notes=None if symmetric or kelvin else
              "The error is that of the formula as printed, with the exact J or I function in the logarithmic "
              "term. A program that puts an approximate J or I there adds that function's own error times the "
              "logarithm, which is not part of this entry.")

    # ------------------------------------------------------------------ family (B): ranges that run to infinity
    X = Q.BS_X_LEMMA
    TAYLOR = ("at points from Arb's Bessel functions (the working precision raised until the ball is tight); on a "
              "box by Taylor's theorem to order 16 about the midpoint with the Lagrange remainder (bs_taylor), the "
              "remainder coefficient enclosed through complete monotonicity (bs_cm_hull)")
    large = [
        ("9.4.3f", "9.4.3", "bessel-as-9-4-3-f0",
         "Modulus function f0 of J0 and Y0 for x >= 3 (Abramowitz and Stegun 9.4.3; Allen 1954)",
         "For large arguments the handbook computes J0 = f0 cos(theta0)/sqrt(x) and Y0 = f0 sin(theta0)/sqrt(x) "
         "from two polynomials in 3/x; this entry is the amplitude polynomial f0.",
         "f0(x)", "f0(x) = sqrt(x (J0(x)^2 + Y0(x)^2)), the modulus of the Hankel function H0^(1) times sqrt(x) "
         "(J0 = x^(-1/2) f0 cos theta0, Y0 = x^(-1/2) f0 sin theta0): ", 1.6e-8, 369, "(3/x)",
         "DLMF 10.18(iii): the remainder of the expansion 10.18.17 of x (J0^2 + Y0^2) after n terms has the sign "
         "of the next term and does not exceed it; with two terms and the Taylor remainder of the square root, "
         "f0 = sqrt(2/pi)(1 - 1/(16 x^2)) + delta with an explicit delta; the printed polynomial is compared with "
         "this coefficient by coefficient on 0 < 3/x <= 0.003 (bs_tail_f)"),
        ("9.4.3t", "9.4.3", "bessel-as-9-4-3-theta0",
         "Phase function theta0 of J0 and Y0 for x >= 3 (Abramowitz and Stegun 9.4.3; Allen 1954)",
         "The phase polynomial of the large-argument formula for J0 and Y0: theta0 is x minus a polynomial in 3/x.",
         "theta0(x)", "theta0(x), the phase of the Hankel function H0^(1)(x) = J0 + i Y0 on the continuous branch "
         "with theta0 - x -> -pi/4 (DLMF 10.18.1, 10.18.18); the branch is pinned by the proven window "
         "-1/(7x) <= theta0 - (x - pi/4) <= 0 (bs_theta_point), the derivative is 2/(pi x (J0^2 + Y0^2)): ",
         7e-8, 370, "(3/x)",
         "theta0' = 2/(pi x M0^2) (DLMF 10.18.8) with the two-sided bound of x M0^2 from DLMF 10.18(iii), integrated "
         "from x to infinity: theta0 = x - pi/4 - 1/(8x) + delta, |delta| <= (27/128 + small)/(3 x^3); the printed "
         "polynomial is compared with this coefficient by coefficient on 0 < 3/x <= 0.003 (bs_tail_theta)"),
        ("9.4.6f", "9.4.6", "bessel-as-9-4-6-f1",
         "Modulus function f1 of J1 and Y1 for x >= 3 (Abramowitz and Stegun 9.4.6; Allen 1954)",
         "The amplitude polynomial of the large-argument formula J1 = f1 cos(theta1)/sqrt(x), "
         "Y1 = f1 sin(theta1)/sqrt(x).",
         "f1(x)", "f1(x) = sqrt(x (J1(x)^2 + Y1(x)^2)): ", 4e-8, 370, "(3/x)",
         "DLMF 10.18(iii) as for f0: f1 = sqrt(2/pi)(1 + 3/(16 x^2)) + delta with an explicit delta; the printed "
         "polynomial is compared with this coefficient by coefficient on 0 < 3/x <= 0.003 (bs_tail_f)"),
        ("9.4.6t", "9.4.6", "bessel-as-9-4-6-theta1",
         "Phase function theta1 of J1 and Y1 for x >= 3 (Abramowitz and Stegun 9.4.6; Allen 1954)",
         "The phase polynomial of the large-argument formula for J1 and Y1.",
         "theta1(x)", "theta1(x), the phase of the Hankel function H1^(1)(x) = J1 + i Y1 on the continuous branch "
         "with theta1 - x -> -3 pi/4; the branch is pinned by the proven window 0 <= theta1 - (x - 3 pi/4) <= "
         "3/(8x) (bs_theta_point), the derivative is 2/(pi x (J1^2 + Y1^2)): ", 9e-8, 370, "(3/x)",
         "as for theta0: theta1 = x - 3 pi/4 + 3/(8x) + delta, |delta| <= (45/128 + small)/(3 x^3); the printed "
         "polynomial is compared with this coefficient by coefficient on 0 < 3/x <= 0.003 (bs_tail_theta)"),
        ("9.8.2", "9.8.2", "bessel-as-9-8-2-i0",
         "Modified Bessel function I0 for x >= 3.75 (Abramowitz and Stegun 9.8.2; Allen 1956)",
         "The large-argument half of the widely copied routine for I0: sqrt(x) e^-x I0(x) as a polynomial in "
         "3.75/x.",
         "x^(1/2) e^(-x) I0(x)", "x^(1/2) e^(-x) I0(x): ", 1.9e-7, 378, "(3.75/x)",
         "DLMF 10.40(iii) with 10.34.3: sqrt(x) e^-x I0(x) = (2 pi)^(-1/2) (sum_{k<4} (-1)^k a_k(0) x^-k + rho), "
         "|rho| <= 2 chi(4) |a_4(0)| x^-4 exp(pi/(8x)); the printed polynomial is compared with the four-term sum "
         "coefficient by coefficient on 0 < 3.75/x <= 0.00375 (bs_tail_i)"),
        ("9.8.4", "9.8.4", "bessel-as-9-8-4-i1",
         "Modified Bessel function I1 for x >= 3.75 (Abramowitz and Stegun 9.8.4; Allen 1956)",
         "The large-argument half of the widely copied routine for I1: sqrt(x) e^-x I1(x) as a polynomial in "
         "3.75/x.",
         "x^(1/2) e^(-x) I1(x)", "x^(1/2) e^(-x) I1(x): ", 2.2e-7, 378, "(3.75/x)",
         "DLMF 10.40(iii) with 10.34.3: sqrt(x) e^-x I1(x) = (2 pi)^(-1/2) (sum_{k<4} (-1)^k a_k(1) x^-k + rho), "
         "|rho| <= 2 chi(4) |a_4(1)| x^-4 exp(3 pi/(8x)); the printed polynomial is compared with the four-term sum "
         "coefficient by coefficient on 0 < 3.75/x <= 0.00375 (bs_tail_i)"),
        ("9.8.6", "9.8.6", "bessel-as-9-8-6-k0",
         "Modified Bessel function K0 for x >= 2 (Abramowitz and Stegun 9.8.6; Allen 1956)",
         "The large-argument half of the widely copied routine for K0: sqrt(x) e^x K0(x) as a polynomial in 2/x.",
         "x^(1/2) e^x K0(x)", "x^(1/2) e^x K0(x): ", 1.9e-7, 379, "(2/x)",
         "DLMF 10.40(ii): sqrt(x) e^x K0(x) = sqrt(pi/2) (sum_{k<4} a_k(0) x^-k + R), |R| <= |a_4(0)| x^-4 (the "
         "remainder does not exceed the next term); the printed polynomial is compared with the four-term sum "
         "coefficient by coefficient on 0 < 2/x <= 0.002 (bs_tail_k)"),
        ("9.8.8", "9.8.8", "bessel-as-9-8-8-k1",
         "Modified Bessel function K1 for x >= 2 (Abramowitz and Stegun 9.8.8; Allen 1956)",
         "The large-argument half of the widely copied routine for K1: sqrt(x) e^x K1(x) as a polynomial in 2/x.",
         "x^(1/2) e^x K1(x)", "x^(1/2) e^x K1(x) (K1 from K0 and the Wronskian I0 K1 + I1 K0 = 1/x): ", 2.2e-7, 379,
         "(2/x)",
         "DLMF 10.40(ii): sqrt(x) e^x K1(x) = sqrt(pi/2) (sum_{k<4} a_k(1) x^-k + R), |R| <= |a_4(1)| x^-4; the "
         "printed polynomial is compared with the four-term sum coefficient by coefficient on 0 < 2/x <= 0.002 "
         "(bs_tail_k)"),
    ]
    log("family (B): ranges that run to infinity")
    for number, shown, eid, title, plain, lhs, exact, claim, page, var, lemma_text in large:
        coefs, scale, kind, start = Q.BS_LARGE[number]
        r = run(f"A&S {shown} {kind}", None, None, {"x": (start, X)}, logs=["x"], error=Q.bs_large_error(number),
                prec=PREC)
        old = ctx.prec
        ctx.prec = PREC
        try:
            lem = Q.bs_tail(number, X)
        finally:
            ctx.prec = old
        log(f"  lemma x >= {X}: |epsilon| <= {lem['bound']:.4g}")
        lem["statement"] = lemma_text
        p = poly_text(coefs, var)
        formula = (f"{lhs} = " + ("x " + (p if p.startswith("-") else "+ " + p).replace("-", "- ", 1)
                                  if kind.startswith("theta") else p) + " + epsilon"
                   + (" (the handbook writes t^-1 for 3.75/x)" if scale == "3.75" else ""))
        rng = f"{start:g} <= x < infinity"
        pr = (f"{start:g} <= x <= {X} by the box prover (swept on a log scale); x >= {X} by the lemma "
              f"({lem['bound']:.3g}, below the box bound)")
        notes = None
        if kind[0] in "ft":
            notes = ("The handbook bounds f and theta separately; each is proven separately here. The resulting "
                     "error of J and Y themselves is not a printed claim and is not an entry.")
        entry(shown + (" (f" + kind[-1] + ")" if kind[0] == "f" else " (theta" + kind[-1] + ")" if kind[0] == "t"
                       else ""), eid, title, plain, formula, exact + TAYLOR, claim, page, rng, pr, r, [lem],
              PRIOR_ALLEN, "test_bs_spoiled_large", CIT_A, notes=notes)

    skipped += [
        {"formula": "A&S 9.11.9 to 9.11.14: Kelvin functions for x >= 8 (ker x + i kei x = f(x)(1 + eps1) and the "
                    "three companions, with complex polynomials theta(x), phi(x) in 8/x)",
         "why": "not covered here: the printed errors are complex relative errors of complex-valued combinations, "
                "which need a two-component treatment and a lemma for x to infinity with Bessel functions of "
                "complex argument; left for a later batch"},
        {"formula": "Allen's own error statements (Math. Tables Aids Comp. 1954, 1956)",
         "why": "not covered here: the papers sit behind the AMS site's access control and were not consulted; "
                "the handbook states that its printed bounds are new ones, and those are what is tested"},
        {"formula": "the errors of J0, Y0, J1, Y1 themselves for x >= 3 computed from f and theta (9.4.3, 9.4.6)",
         "why": "not a printed claim: the handbook bounds f and theta separately, and each of those is an entry"},
        {"formula": "Airy, Struve and spherical Bessel approximations",
         "why": "not covered here: outside the six handbook pages read for this section (369, 370, 378, 379, 384, "
                "385)"},
    ]
    return formulas, skipped


# ====================================================================================================================
# Section `special`: Gamma function, Lambert W, error function and normal distribution: closed forms in general use
# ====================================================================================================================

def section_special():
    formulas, skipped = [], []
    ctx.prec = 128
    WIKI_ST = "https://en.wikipedia.org/wiki/Stirling%27s_approximation"
    WIKI_ERF = "https://en.wikipedia.org/wiki/Error_function"
    WIKI_Q = "https://en.wikipedia.org/wiki/Q-function"
    TOTH = "https://rskey.org/gamma.htm"
    SETHNA = "https://sethna.lassp.cornell.edu/Cracks/Stirling.html"
    BOWLING = "https://jiem.org/index.php/jiem/article/download/60/27"
    GAMMA_EXACT = ("Gamma(x+1) = x! for real x (the gamma function). ln Gamma = Stirling's leading terms + Binet's "
                   "function mu(x); mu is enclosed from Arb's ln Gamma for x <= 8 or 16 (monotone, so by its end "
                   "values) and, beyond, by Stirling's series in t = 1/x with the first neglected term as a proven "
                   "remainder bound (the series is enveloping for real x > 0), which also covers the limit x -> oo")
    STIRLING_LEMMA = ("mu(x) = ln Gamma(x) - (x - 1/2) ln x + x - (1/2) ln(2 pi) equals Stirling's series to 15 terms "
                      "plus a remainder no larger than the 16th term, and the same for the derivative (DLMF 5.11(ii); "
                      "Alzer 1997, Theorem 8: complete monotonicity of the remainders). The error is then proven "
                      "over t = 1/x by the box prover, t = 0 (x -> oo) included (Q.sf_mu_t)")
    ROBBINS = ("Proven two-sided bounds are classical: Robbins 1955 (Amer. Math. Monthly 62, 26-29), "
               "sqrt(2 pi n) (n/e)^n e^(1/(12n+1)) < n! < sqrt(2 pi n) (n/e)^n e^(1/(12n)) for positive integers n "
               "(quoted in Wikipedia 'Stirling's approximation' and MathWorld); the enveloping Stirling series (DLMF "
               "5.11(ii)) gives the same for real x. Ours is a proof of a known figure, extended to every real x in "
               "the range")

    def ball_at(h, name, value):
        """A proven enclosure [lo, hi] of |h| at one point (ball arithmetic at the point)."""
        v = abs(Q.sf_real(h({name: acb(arb(str(value)))})))
        return float(v.lower()), float(v.upper())

    def lem(rng, bound, statement):
        return {"range": rng, "bound": bound, "statement": statement}

    # =================================================================== 1. gamma function and factorial
    log("Gamma function: Stirling, Gosper, Ramanujan, Nemes, Windschitl, Lanczos")
    T8 = {"t": (0, 0.125)}                       # x >= 8
    T16 = {"t": (0, 0.0625)}                     # x >= 16

    # ---- Stirling, x >= 1 (and x >= 2 for the second reading)
    h = Q.sf_gamma_rel(Q.sf_corr_stirling)
    r = run("Stirling, x in [1, 8]", None, None, {"x": (1, 8)}, error=h)
    c = cover("Stirling, x >= 8 (t = 1/x in [0, 1/8])", None, None, r["bound"], T8, error=h)
    rb = run("Stirling, x in [2, 8]", None, None, {"x": (2, 8)}, error=h)
    cb = cover("Stirling, x >= 8 at the x >= 2 bound", None, None, rb["bound"], T8, error=h)
    ts = two_sided(r, extra=[c])
    formulas.append({
        "id": "special-stirling-from-1", "area": "special",
        "title": "Stirling's formula for the factorial, from n = 1 (Stirling 1730)",
        "plain": "The standard shortcut for factorials and the gamma function, used throughout statistics, "
                 "statistical physics and combinatorics.",
        "formula": "x! = Gamma(x+1) ~ sqrt(2 pi x) (x/e)^x; the same error function describes "
                   "Gamma(z) ~ sqrt(2 pi/z) (z/e)^z at z = x",
        "exact": GAMMA_EXACT,
        "citation": "J. Stirling, Methodus Differentialis (1730); A. de Moivre, Miscellanea Analytica (1730)",
        "claims": [
            {"wording": "This formula is about 8% wrong for 1!, and 0.8% wrong for 10!",
             "source": "J. P. Sethna (Cornell), web page 'Stirling's Formula for N!' (read)", "url": SETHNA,
             "claimed_error": 0.08, "kind": "relative"},
            {"wording": "It is a good approximation, leading to accurate results even for small values of n.",
             "source": "Wikipedia, 'Stirling's approximation' (read)", "url": WIKI_ST}],
        "original_wording": "FOUND (secondary sources read directly; Stirling's and de Moivre's originals state no "
                            "percentage). Sethna's page displays the form N! ~ sqrt(2 pi/(N+1)) e^-(N+1) (N+1)^(N+1) "
                            "and mentions the traditional N! ~ (N/e)^N sqrt(2 pi N) as 'not quite as accurate'; his "
                            "figures 8% and 0.8% are the traditional form's, so both readings are proven",
        "prior_error_analysis": ROBBINS,
        "stated_range": "n = 1 (and, read as a ceiling, every n >= 1)",
        "proven_range": "every real x >= 1: x in [1, 8] by the box prover with Arb's ln Gamma, x >= 8 by the box "
                        "prover over t = 1/x in [0, 1/8] with the Stirling-series enclosure. Second reading "
                        "(Gamma(z) form at z = N + 1 >= 2): x in [2, 8] and x >= 8 the same way",
        **ts,
        "lemmas": [lem("x >= 8", c["bound"], STIRLING_LEMMA)],
        "runs": [r, c, rb, cb],
        "second_reading": {"range": "z >= 2", "proven_upper_bound": rb["bound"],
                           "witness_lower_bound": rb["error_at_least"], "witness_point": rb["witness"]},
        "verdicts": [
            {"claim": "about 8% wrong for 1! (traditional form sqrt(2 pi N) (N/e)^N)", "verdict": "claim holds",
             "why": f"proven between {pct(r['error_at_least'])} and {pct(ts['proven_upper_bound'])} at x = 1, the "
                    "largest error anywhere on x >= 1; 'about 8%' is this figure rounded"},
            {"claim": "about 8% wrong for 1! (the form displayed on the page, Gamma(z) at z = N + 1 = 2)",
             "verdict": "claim holds (the error is half the figure)",
             "why": f"proven between {pct(rb['error_at_least'])} and {pct(rb['bound'])} at z = 2, the largest "
                    "error on z >= 2"}],
        "verdict": f"largest error on x >= 1 is {pct(r['error_at_least'])} (at x = 1); 'about 8%' holds",
        "claim_text": "'about 8% wrong for 1!' (Sethna, Cornell)", "range_text": "x >= 1",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled",
        "notes": "The error is 1 - exp(-mu(x)) and mu decreases, so the largest error is at the left end of any "
                 "range; the proof here does not use that monotonicity."})

    # ---- Stirling, x >= 10 (and z >= 11)
    r = run("Stirling, x in [10, 16]", None, None, {"x": (10, 16)}, error=h)
    c = cover("Stirling, x >= 16", None, None, r["bound"], T16, error=h)
    rb = run("Stirling, x in [11, 16]", None, None, {"x": (11, 16)}, error=h)
    cb = cover("Stirling, x >= 16 at the x >= 11 bound", None, None, rb["bound"], T16, error=h)
    ts = two_sided(r, extra=[c])
    formulas.append({
        "id": "special-stirling-from-10", "area": "special",
        "title": "Stirling's formula for the factorial, from n = 10",
        "plain": "The same formula on the range where it is usually trusted: ten and above.",
        "formula": "x! = Gamma(x+1) ~ sqrt(2 pi x) (x/e)^x",
        "exact": GAMMA_EXACT,
        "citation": "J. Stirling, Methodus Differentialis (1730)",
        "claims": [
            {"wording": "This formula is about 8% wrong for 1!, and 0.8% wrong for 10!",
             "source": "J. P. Sethna (Cornell), web page 'Stirling's Formula for N!' (read)", "url": SETHNA,
             "claimed_error": 0.008, "kind": "relative"},
            {"wording": "the fractional error becomes really close to 1/(12 N)",
             "source": "Sethna, same page (read)", "url": SETHNA}],
        "original_wording": "FOUND (secondary source read directly); two readings of which form is meant, as in "
                            "special-stirling-from-1, both proven",
        "prior_error_analysis": ROBBINS,
        "stated_range": "n = 10 (and, read as a ceiling, every n >= 10)",
        "proven_range": "every real x >= 10: x in [10, 16] by the box prover with Arb's ln Gamma, x >= 16 over "
                        "t = 1/x in [0, 1/16] with the Stirling-series enclosure; second reading z >= 11 the same way",
        **ts,
        "lemmas": [lem("x >= 16", c["bound"], STIRLING_LEMMA)],
        "runs": [r, c, rb, cb],
        "second_reading": {"range": "z >= 11", "proven_upper_bound": rb["bound"],
                           "witness_lower_bound": rb["error_at_least"], "witness_point": rb["witness"]},
        "verdicts": [
            {"claim": "0.8% wrong for 10! (traditional form)", "verdict": "claim holds",
             "why": f"proven between {pct(r['error_at_least'])} and {pct(ts['proven_upper_bound'])} at x = 10, the "
                    "largest error on x >= 10; it rounds to 0.8%"},
            {"claim": "0.8% wrong for 10! (the displayed Gamma(z) form at z = 11)", "verdict": "claim holds",
             "why": f"proven between {pct(rb['error_at_least'])} and {pct(rb['bound'])} at z = 11; it rounds to 0.8%"},
            {"claim": "fractional error close to 1/(12 N)", "verdict": "claim holds",
             "why": f"at N = 10, 1/(12 N) = 0.8333% and the proven error is {pct(r['error_at_least'])}"}],
        "verdict": f"largest error on x >= 10 is {pct(r['error_at_least'])} (at x = 10); '0.8%' holds",
        "claim_text": "'0.8% wrong for 10!' (Sethna, Cornell)", "range_text": "x >= 10",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled"})

    # ---- Stirling with the 1/(12 n) correction, Gosper, Ramanujan: x >= 1
    def from_one(label, corr):
        hh = Q.sf_gamma_rel(corr)
        rr = run(f"{label}, x in [1, 8]", None, None, {"x": (1, 8)}, error=hh)
        cc = cover(f"{label}, x >= 8", None, None, rr["bound"], T8, error=hh)
        return hh, rr, cc

    h, r, c = from_one("Stirling with 1/(12x)", Q.sf_corr_stirling2())
    ts = two_sided(r, extra=[c])
    lo10, hi10 = ball_at(h, "x", 10)
    formulas.append({
        "id": "special-stirling-corrected", "area": "special",
        "title": "Stirling's formula with the first correction term, 1 + 1/(12 n)",
        "plain": "Stirling's formula multiplied by its first correction; the usual choice on pocket calculators "
                 "and in quick estimates.",
        "formula": "x! ~ sqrt(2 pi x) (x/e)^x (1 + 1/(12 x))",
        "exact": GAMMA_EXACT,
        "citation": "Stirling's series, first term (Stirling 1730; de Moivre 1730)",
        "claims": [
            {"wording": "accurate to three or four significant digits for most arguments",
             "source": "V. T. Toth, 'The Gamma function' (programmable calculators site; read)", "url": TOTH},
            {"wording": "if you multiply Stirling's formula by 1+1/(12 N) you get a formula which gets better and "
                        "better even faster (with errors going as 1/N2)",
             "source": "J. P. Sethna, 'Stirling's Formula for N!' (read)", "url": SETHNA}],
        "original_wording": "FOUND (two secondary sources read directly); neither gives a numerical bound",
        "prior_error_analysis": "The enveloping Stirling series (DLMF 5.11(ii)) gives exp(1/(12x) - 1/(360x^3)) < "
                                "x!/(sqrt(2 pi x)(x/e)^x) < exp(1/(12x)), from which the error of this form follows; "
                                "ours is a proof of a known figure",
        "stated_range": "'most arguments' (no range given); tested on x >= 1",
        "proven_range": "every real x >= 1: [1, 8] by the box prover with Arb's ln Gamma, x >= 8 over t = 1/x",
        **ts,
        "lemmas": [lem("x >= 8", c["bound"], STIRLING_LEMMA)],
        "runs": [r, c],
        "point_values": {"x = 10": {"proven_error_between": [lo10, hi10]}},
        "verdicts": [{"claim": "three or four significant digits for most arguments",
                      "verdict": "proven error supplied",
                      "why": f"proven between {pct(r['error_at_least'])} and {pct(ts['proven_upper_bound'])} at x = 1 "
                             f"(three digits), the largest error on x >= 1; at x = 10 the proven error is "
                             f"{lo10:.4g} (between four and five digits)"}],
        "verdict": f"largest error on x >= 1 is {pct(r['error_at_least'])}, at x = 1",
        "claim_text": "'three or four significant digits for most arguments' (Toth)", "range_text": "x >= 1",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled"})

    h, r, c = from_one("Gosper", Q.sf_corr_gosper())
    ts = two_sided(r, extra=[c])
    g0 = (arb.pi() / 3).sqrt() - 1
    formulas.append({
        "id": "special-gosper", "area": "special",
        "title": "Gosper's factorial approximation (Gosper 1978)",
        "plain": "A one-symbol change to Stirling's formula that makes it several times more accurate; quoted in "
                 "MathWorld and used in quick factorial estimates.",
        "formula": "x! ~ sqrt((2x + 1/3) pi) (x/e)^x",
        "exact": GAMMA_EXACT,
        "citation": "R. W. Gosper, 'Decision procedure for indefinite hypergeometric summation', Proc. Natl. Acad. "
                    "Sci. USA 75 (1978) 40-42; as given in MathWorld, 'Stirling's Approximation'",
        "claims": [{"wording": "Gosper has noted that a better approximation to n! ... is given by ...; yielding "
                               "sqrt(pi/3) approx 1.02333 instead of 0 obtained with the conventional Stirling "
                               "approximation [for 0!]",
                    "source": "MathWorld, 'Stirling's Approximation' (read)",
                    "url": "https://mathworld.wolfram.com/StirlingsApproximation.html"}],
        "original_wording": "NOT FOUND: Gosper 1978 was not read; tested as quoted by MathWorld, which gives no error "
                            "figure; no original author is said to be wrong",
        "prior_error_analysis": "none found in the sources read (sharper Gosper-type inequalities are published, "
                                "for example by C. Mortici, 2011; not read here)",
        "stated_range": "no range given; tested on x >= 1",
        "proven_range": "every real x >= 1: [1, 8] by the box prover with Arb's ln Gamma, x >= 8 over t = 1/x. "
                        "Not covered here: 0 < x < 1 (at x = 0 the formula gives sqrt(pi/3))",
        **ts,
        "lemmas": [lem("x >= 8", c["bound"], STIRLING_LEMMA)],
        "runs": [r, c],
        "point_values": {"x = 0": {"value_minus_1_between": [float(g0.lower()), float(g0.upper())],
                                   "note": "sqrt(pi/3) - 1, exact arithmetic; MathWorld's 1.02333 is correct"}},
        "not_covered": "0 < x < 1",
        "verdicts": [{"claim": "a better approximation than Stirling's (no figure)",
                      "verdict": "proven error supplied",
                      "why": f"proven between {pct(r['error_at_least'])} and {pct(ts['proven_upper_bound'])} at x = 1, "
                             "the largest error on x >= 1 (Stirling's own is 7.79% there)"}],
        "verdict": f"largest error on x >= 1 is {pct(r['error_at_least'])}, at x = 1",
        "claim_text": "'a better approximation' (MathWorld; no figure)", "range_text": "x >= 1",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled"})

    h, r, c = from_one("Ramanujan", Q.sf_corr_ramanujan())
    ts = two_sided(r, extra=[c])
    pv = {}
    for xx in (10, 100, 1000):
        lo, hi = ball_at(h, "x", xx)
        pv[f"x = {xx}"] = {"proven_error_between": [lo, hi], "error_times_x_cubed": hi * xx ** 3,
                           "one_over_1400": 1 / 1400}
    formulas.append({
        "id": "special-ramanujan-factorial", "area": "special",
        "title": "Ramanujan's factorial approximation (lost notebook)",
        "plain": "A compact formula for factorials that is far more accurate than Stirling's at the same cost.",
        "formula": "x! ~ sqrt(pi) (x/e)^x (8x^3 + 4x^2 + x + 1/30)^(1/6)",
        "exact": GAMMA_EXACT,
        "citation": "S. Ramanujan, The Lost Notebook and Other Unpublished Papers (1988), p. 339; as given in "
                    "Wikipedia, 'Stirling's approximation'",
        "claims": [{"wording": "The equivalent approximation for ln n! has an asymptotic error of 1/(1400 n^3)",
                    "source": "Wikipedia, 'Stirling's approximation' (read)", "url": WIKI_ST, "kind": "relative"}],
        "original_wording": "NOT FOUND: Ramanujan's notebook was not read; tested as quoted by Wikipedia; no "
                            "original author is said to be wrong",
        "prior_error_analysis": "Proven two-sided bounds exist: sqrt(pi)(x/e)^x (8x^3+4x^2+x+1/100)^(1/6) < "
                                "Gamma(1+x) < sqrt(pi)(x/e)^x (8x^3+4x^2+x+1/30)^(1/6) for x >= 0 (Karatsuba 2001, "
                                "J. Comput. Appl. Math. 135, 225-240; Mortici 2011; Hirschhorn and Villarino 2014; "
                                "quoted in Wikipedia). They imply an error below 7/(14400 x^3) = 1/(2057 x^3). "
                                "Ours is a proof of a known figure, with the exact size at x = 1",
        "stated_range": "no range given (asymptotic statement); tested on x >= 1",
        "proven_range": "every real x >= 1: [1, 8] by the box prover with Arb's ln Gamma, x >= 8 over t = 1/x",
        **ts,
        "lemmas": [lem("x >= 8", c["bound"], STIRLING_LEMMA)],
        "runs": [r, c],
        "point_values": pv,
        "verdicts": [
            {"claim": "error about 1/(1400 n^3), read as a ceiling", "verdict": "claim holds",
             "why": f"on x >= 1 the proven error is at most {ts['proven_upper_bound']:.4g} (reached at x = 1), below "
                    "1/1400 = 7.14e-4 there; for larger x the published two-sided bounds give 1/(2057 x^3)"},
            {"claim": "1/(1400 n^3) read as the asymptotic size of the error",
             "verdict": "proven error supplied",
             "why": "proven at single points: the error times x^3 is "
                    + ", ".join(f"{v['error_times_x_cubed']:.3g} at {k}" for k, v in pv.items())
                    + " (1/1400 = 7.14e-4): it keeps falling, as an error of order x^-4 does. 1/(1440 x^3) is the "
                      "leading error of the same formula without the 1/30 (a deduction from the series, not a "
                      "proof here)"}],
        "verdict": f"largest error on x >= 1 is {pct(r['error_at_least'])} (at x = 1); the quoted 1/(1400 n^3) "
                   "holds as a ceiling and is not the asymptotic size",
        "claim_text": "'asymptotic error of 1/(1400 n^3)' (Wikipedia)", "range_text": "x >= 1",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled"})

    # ---- Nemes and Windschitl, x >= 8
    hn = Q.sf_gamma_rel(Q.sf_corr_nemes())
    hw = Q.sf_gamma_rel(Q.sf_corr_windschitl())
    hs = Q.sf_gamma_rel(Q.sf_corr_windschitl(None))
    T95 = {"t": (0, 0.10546875)}                 # t <= 27/256, which contains every x >= 9.5
    rn = run("Nemes, x >= 8 (t in [0, 1/8])", None, None, T8, error=hn, prec=192)
    cn = cover("Nemes, x >= 9.5 at 1e-8", None, None, 1e-8, T95, error=hn, prec=192)
    rn24 = run("Nemes, x >= 24 (t in [0, 0.0416667])", None, None, {"t": (0, 0.0416667)}, error=hn, prec=192)
    rw = run("Windschitl, x >= 8", None, None, T8, error=hw, prec=192)
    rs = run("Windschitl without the 1/(810 x^6) term, x >= 8", None, None, T8, error=hs, prec=192)
    cs = cover("Windschitl without the term, x >= 9.5 at 1e-8", None, None, 1e-8, T95, error=hs, prec=192)
    for rr in (rn, rw, rs):
        rr["witness_x"] = 1 / rr["witness"]["t"]
    WIND_CLAIM = {"wording": "This approximation is good to more than 8 decimal digits for z with a real part "
                             "greater than 8.",
                  "source": "Wikipedia, 'Stirling's approximation', section 'Versions suitable for calculators' "
                            "(read)", "url": WIKI_ST, "claimed_error": 1e-8, "kind": "relative"}
    DIGITS = ("'8 decimal digits' is read as significant digits, that is a relative error of 1e-8 (as an absolute "
              "error the statement could not hold: Gamma(8) = 5040). Proven on the real axis only")
    ts = two_sided(rw)
    ts["witness_point"] = {"t": rw["witness"]["t"], "x": rw["witness_x"]}
    formulas.append({
        "id": "special-windschitl", "area": "special",
        "title": "Windschitl's gamma approximation for calculators (Windschitl 2002)",
        "plain": "A one-line gamma function for programmable calculators with little memory.",
        "formula": "Gamma(x) ~ sqrt(2 pi/x) ((x/e) sqrt(x sinh(1/x) + 1/(810 x^6)))^x",
        "exact": GAMMA_EXACT.replace("Gamma(x+1) = x! for real x", "Gamma(x) for real x"),
        "citation": "R. H. Windschitl (2002), reported by V. T. Toth, 'The Gamma function'; Wikipedia, 'Stirling's "
                    "approximation'",
        "claims": [WIND_CLAIM],
        "original_wording": "NOT FOUND: Windschitl's own text was not read; tested as quoted by Wikipedia (and by "
                            "Toth's page, see special-windschitl-short); no original author is said to be wrong",
        "prior_error_analysis": "none found (Toth reports spot checks)",
        "stated_range": "Re z > 8",
        "proven_range": "every real x >= 8 (the real axis only), over t = 1/x in [0, 1/8] with the Stirling-series "
                        "enclosure of ln Gamma",
        **ts,
        "lemmas": [lem("x >= 8", rw["bound"], STIRLING_LEMMA)],
        "runs": [rw],
        "verdicts": [{"claim": "good to more than 8 decimal digits for z > 8", "verdict": "claim holds",
                      "why": f"relative error proven between {rw['error_at_least']:.4g} and {rw['bound']:.4g} at "
                             "x = 8, the largest on x >= 8: more than nine significant digits. " + DIGITS}],
        "verdict": f"largest relative error on x >= 8 is {rw['error_at_least']:.4g} (at x = 8): the claim holds",
        "claim_text": "'more than 8 decimal digits for z > 8' (Wikipedia)", "range_text": "real x >= 8",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled"})

    ts = two_sided(rs)
    ts["witness_point"] = {"t": rs["witness"]["t"], "x": rs["witness_x"]}
    formulas.append({
        "id": "special-windschitl-short", "area": "special",
        "title": "Windschitl's gamma approximation without the 1/(810 x^6) term",
        "plain": "The shorter form of Windschitl's calculator formula.",
        "formula": "Gamma(x) ~ sqrt(2 pi/x) ((x/e) sqrt(x sinh(1/x)))^x",
        "exact": GAMMA_EXACT.replace("Gamma(x+1) = x! for real x", "Gamma(x) for real x"),
        "citation": "R. H. Windschitl (2002), as reported by V. T. Toth, 'The Gamma function'",
        "claims": [{"wording": "For values greater than 8, this approximation formula yields 8+ digits of precision "
                               "[even without the 1/(810 x^6) correction]",
                    "source": "V. T. Toth, 'The Gamma function' (read; the bracketed part is the page's sense, the "
                              "quoted part its words)", "url": TOTH, "claimed_error": 1e-8, "kind": "relative"}],
        "original_wording": "NOT FOUND: Windschitl's own text was not read; tested as quoted by Toth's page; no "
                            "original author is said to be wrong",
        "prior_error_analysis": "none found",
        "stated_range": "values greater than 8",
        "proven_range": "every real x >= 8, over t = 1/x in [0, 1/8]; and separately x >= 9.5 at the bound 1e-8",
        **ts,
        "lemmas": [lem("x >= 8", rs["bound"], STIRLING_LEMMA)],
        "runs": [rs, cs],
        "verdicts": [{"claim": "8+ digits of precision for values greater than 8",
                      "verdict": "holds only to rounding",
                      "why": f"relative error proven between {rs['error_at_least']:.4g} and {rs['bound']:.4g} at "
                             "x = 8 (7.7 significant digits, which rounds to 8); a relative error below 1e-8 is "
                             "proven for every x >= 9.5. " + DIGITS}],
        "verdict": f"largest relative error on x >= 8 is {rs['error_at_least']:.4g} (at x = 8): 7.7 digits, "
                   "8 digits from x = 9.5",
        "claim_text": "'8+ digits of precision' above 8 (Toth)", "range_text": "real x >= 8",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled"})

    ts = two_sided(rn)
    ts["witness_point"] = {"t": rn["witness"]["t"], "x": rn["witness_x"]}
    formulas.append({
        "id": "special-nemes", "area": "special",
        "title": "Nemes's gamma approximation (Nemes 2007)",
        "plain": "A very short closed form for the gamma function, popular in calculator programs and code "
                 "snippets.",
        "formula": "Gamma(x) ~ sqrt(2 pi/x) ((x + 1/(12x - 1/(10x)))/e)^x",
        "exact": GAMMA_EXACT.replace("Gamma(x+1) = x! for real x", "Gamma(x) for real x"),
        "citation": "G. Nemes (2007); G. Nemes, 'New asymptotic expansion for the Gamma function', Arch. Math. 95 "
                    "(2010) 161-169; as given in Wikipedia, 'Stirling's approximation'",
        "claims": [
            {"wording": "Gergo Nemes proposed in 2007 an approximation which gives the same number of exact digits "
                        "as the Windschitl approximation but is much simpler",
             "source": "Wikipedia, 'Stirling's approximation' (read)", "url": WIKI_ST},
            dict(WIND_CLAIM, wording=WIND_CLAIM["wording"] + " [said of Windschitl's formula; carried over to "
                                                             "Nemes's by the sentence above]")],
        "original_wording": "NOT FOUND: Nemes's papers were not read (they state the order of the error, not a "
                            "digit count); tested as quoted by Wikipedia; no original author is said to be wrong",
        "prior_error_analysis": "none found with a proven maximum (Nemes 2010 gives the asymptotic order; Toth "
                                "reports spot checks of related Nemes formulas)",
        "stated_range": "Re z > 8 (carried over from the Windschitl sentence)",
        "proven_range": "every real x >= 8, over t = 1/x in [0, 1/8] with the Stirling-series enclosure; and "
                        "separately x >= 9.5 at the bound 1e-8",
        **ts,
        "lemmas": [lem("x >= 8", rn["bound"], STIRLING_LEMMA)],
        "runs": [rn, cn, rw, rs, rn24],
        "verdicts": [
            {"claim": "same number of exact digits as the Windschitl approximation (the formula with the "
                      "1/(810 z^6) term, as Wikipedia prints it)", "verdict": "claim too optimistic",
             "why": f"at x = 8 Nemes's relative error is proven at least {rn['error_at_least']:.4g} and "
                    f"Windschitl's at most {rw['bound']:.4g}: a factor of about 88, nearly two digits fewer"},
            {"claim": "same number of exact digits as the Windschitl approximation (the shorter form without the "
                      "1/(810 z^6) term)", "verdict": "claim holds",
             "why": f"at x = 8: Nemes between {rn['error_at_least']:.4g} and {rn['bound']:.4g}, shorter Windschitl "
                    f"between {rs['error_at_least']:.4g} and {rs['bound']:.4g}"},
            {"claim": "more than 8 decimal digits for z > 8", "verdict": "holds only to rounding",
             "why": f"relative error proven between {rn['error_at_least']:.4g} and {rn['bound']:.4g} at x = 8 (7.7 "
                    "significant digits); below 1e-8 for every x >= 9.5. " + DIGITS}],
        "verdict": f"largest relative error on x >= 8 is {rn['error_at_least']:.4g} (at x = 8): 7.7 digits, about "
                   "two fewer than Windschitl's full formula",
        "claim_text": "'same number of exact digits as Windschitl' (more than 8 for z > 8) (Wikipedia)",
        "range_text": "real x >= 8",
        "spoiled_test": "test_sf_gamma_bounds_two_sided_and_spoiled",
        "from_24": {"what": "every real x >= 24 (t = 1/x in [0, 0.0416667])",
                    "witness_lower_bound": rn24["error_at_least"], "proven_upper_bound": rn24["bound"],
                    "witness_point": rn24["witness"], "status": "proven"}})

    # ---- Lanczos, Numerical Recipes gammln
    he, hr = Q.sf_lanczos_eps(), Q.sf_lanczos_rel()
    TB = {"t": (1e-12, 1e-4)}
    breaks = [i / 20 for i in range(101)]
    while breaks[-1] < 1.0e4:
        breaks.append(breaks[-1] * 1.08)
    r = run("Lanczos eps, z in [1e4, 1e12] (t = 1/z)", None, None, TB, error=he, prec=192)
    c0 = cover("Lanczos eps, z >= 1e12 (t in [0, 1e-12])", None, None, r["bound"], {"t": (0, 1e-12)}, error=he,
               prec=192)
    le = Q.sf_taylor_sup(Q.sf_lanczos_series("eps"), breaks, order=12)
    log(f"  Lanczos eps, Taylor lemma: {le}")
    le10 = Q.sf_taylor_sup(Q.sf_lanczos_series("eps"), [i / 20 for i in range(201)], order=12)
    log(f"  Lanczos eps, Taylor lemma on [0, 10]: {le10}")
    r2 = run("Lanczos relative, z in [1e4, 1e12]", None, None, TB, error=hr, prec=192)
    c2 = cover("Lanczos relative, z >= 1e12", None, None, r2["bound"], {"t": (0, 1e-12)}, error=hr, prec=192)
    lr = Q.sf_taylor_sup(Q.sf_lanczos_series("rel"), breaks, order=12)
    log(f"  Lanczos relative, Taylor lemma: {lr}")
    r["witness_z"], r2["witness_z"] = 1 / r["witness"]["t"], 1 / r2["witness"]["t"]
    ts = two_sided(r, le["bound"], extra=[c0], kind="absolute")
    ts["witness_point"] = {"t": r["witness"]["t"], "z": r["witness_z"]}
    lim = abs(1 - arb(Q.SF_NR_LANCZOS[0]))
    formulas.append({
        "id": "special-lanczos-nr", "area": "special",
        "title": "Lanczos gamma approximation as printed in Numerical Recipes (gammln; g = 5, six terms)",
        "plain": "The gamma-function routine copied from Numerical Recipes into a great deal of scientific code.",
        "formula": "Gamma(z+1) = (z + 5.5)^(z+1/2) e^-(z+5.5) sqrt(2 pi) [c0 + c1/(z+1) + ... + c6/(z+6) + eps], "
                   "c = " + ", ".join(Q.SF_NR_LANCZOS),
        "exact": "Gamma(z+1) for real z >= 0. eps(z) = F(z) - A(z), F = Gamma(z+1) e^(z+5.5)/(sqrt(2 pi) "
                 "(z+5.5)^(z+1/2)), A the bracket; ln Gamma from Arb for z <= 1e4 (power series with monotone "
                 "polygamma enclosures) and from Stirling's series with proven remainder beyond",
        "citation": "C. Lanczos, SIAM J. Numer. Anal. B 1 (1964) 86-96; W. H. Press et al., Numerical Recipes "
                    "(2nd ed. 1992), section 6.1, Eq. (6.1.5) and routine gammln",
        "claims": [{"wording": "[computes the gamma function] with an error that's smaller than |eps| < 2 x 10^-10 "
                               "[for complex z with Re z > 0]",
                    "source": "V. T. Toth, 'The Gamma function', quoting Numerical Recipes (read); Numerical Recipes "
                              "2nd ed. section 6.1 says the bound applies 'everywhere in the half complex plane "
                              "Re z > 0' (wording as widely quoted, book not re-read here)",
                    "url": TOTH, "claimed_error": 2e-10, "kind": "absolute"}],
        "original_wording": "NOT FOUND: the Numerical Recipes page was not re-read; the claim and the seven "
                            "coefficients are taken from Toth's page, which prints them identically to gammln; no "
                            "original author is said to be wrong",
        "prior_error_analysis": "Numerical Recipes states the bound without derivation; G. R. Pugh's thesis 'An "
                                "analysis of the Lanczos gamma approximation' (UBC, 2004; not read here) analyses "
                                "such bounds. No proven maximum for this coefficient set was found",
        "stated_range": "Re z > 0 (complex half plane)",
        "proven_range": "the REAL axis only, every z >= 0: z in [0, 1.0e4] by Taylor's theorem with Lagrange "
                        "remainder on 199 pieces (order 12; Q.sf_taylor_sup), z in [1e4, 1e12] by the box prover "
                        "over t = 1/z with the Stirling-series enclosure, z >= 1e12 (t in [0, 1e-12], the limit "
                        "included) by one more box. Not covered here: complex z",
        **ts,
        "lemmas": [lem("0 <= z <= 1.0e4", le["bound"],
                       "Taylor's theorem with the Lagrange remainder on each piece, coefficients from Arb power "
                       "series with ln Gamma's coefficients enclosed by monotone polygamma functions "
                       "(Q.sf_taylor_sup, Q.sf_lanczos_lnF_series)"),
                   lem("z >= 1e12", c0["bound"], STIRLING_LEMMA + ". As z -> oo, F -> 1 and A -> c0, so eps -> "
                       "1 - c0 = -1.90015e-10: the supremum is this limit and is not attained")],
        "runs": [r, c0, r2, c2],
        "limit_at_infinity": {"abs_1_minus_c0_between": [float(lim.lower()), float(lim.upper())]},
        "small_z": {"range": "0 <= z <= 10", "proven_upper_bound": le10["bound"], "lemma": le10},
        "relative_reading": {"quantity": "relative error of the Gamma value returned by gammln (A/F - 1)",
                             "proven_upper_bound": max(r2["bound"], lr["bound"], c2["bound"]),
                             "witness_lower_bound": r2["error_at_least"], "witness_z": r2["witness_z"],
                             "taylor_lemma": lr},
        "not_covered": "complex z (the claim is for the half plane Re z > 0; proven here on the real axis)",
        "verdicts": [
            {"claim": "|eps| < 2e-10 (the error term of Eq. 6.1.5), real z > 0", "verdict": "claim holds",
             "why": f"|eps| is proven at most {ts['proven_upper_bound']:.4g} for every real z >= 0 and at least "
                    f"{r['error_at_least']:.6g} at z = {r['witness_z']:.3g}; it climbs towards |1 - c0| = "
                    f"1.90015e-10 as z grows (for 0 <= z <= 10 it is proven below {le10['bound']:.3g})"},
            {"claim": "the same figure read as the relative error of Gamma", "verdict": "claim holds",
             "why": f"proven at most {max(r2['bound'], lr['bound']):.4g}, at least {r2['error_at_least']:.6g} at "
                    f"z = {r2['witness_z']:.3g}"}],
        "verdict": "on the real axis the error term never exceeds 1.902e-10 and approaches 1.90015e-10 = |1 - c0| "
                   "at large z: the claim of 2e-10 holds there",
        "claim_text": "|eps| < 2e-10 for Re z > 0 (Numerical Recipes, via Toth)", "range_text": "real z >= 0",
        "spoiled_test": "test_sf_lanczos_two_sided_and_spoiled",
        "notes": "The witness sits at a very large z because the error grows monotonically towards its limit; in "
                 "double precision the routine's rounding error (about 1e-15 relative) is far below it."})

    # =================================================================== 2. Lambert W
    log("Lambert W: Barry et al.")
    BARRY_CIT = ("D. A. Barry, J.-Y. Parlange, L. Li, H. Prommer, C. J. Cunningham, F. Stagnitti, 'Analytical "
                 "approximations for real values of the Lambert W-function', Math. Comput. Simul. 53 (2000) 95-103, "
                 "doi:10.1016/S0378-4754(00)00172-5")
    BARRY_URL = "https://infoscience.epfl.ch/record/63499"
    BARRY_ORIG = ("NOT FOUND: the paper's body was not read. The abstract (read at EPFL Infoscience) says 'the "
                  "present approximations are very accurate with relative errors down to around 0.02% or smaller'; "
                  "the figure tested is quoted as a web-search summary of the paper reports it. The formula is "
                  "written in its widely reproduced form and reproduces the quoted maximum to its last digit; no "
                  "original author is said to be wrong")
    f, fs = Q.sf_barry_w0(), Q.sf_barry_w0_rel_small()
    r = run("Barry W0, x in [1, 1e100]", Q.sf_w0_exact, f, {"x": (1, 1e100)}, ["x"])
    c = cover("Barry W0, x in [0, 1] (regularised form)", None, None, r["bound"], {"x": (0, 1)}, error=fs)
    rsm = run("Barry W0, x in [0, 1]: its own maximum", None, None, {"x": (0, 1)}, error=fs)
    ll = Q.sf_barry_w0_large_lemma("1e100")
    ts = two_sided(r, ll["bound"], extra=[c])
    formulas.append({
        "id": "special-barry-lambert-w0", "area": "special",
        "title": "Barry et al. closed form for the Lambert W function, principal branch, x >= 0 (2000)",
        "plain": "An explicit formula for W(x), the solution of W e^W = x, used in hydrology, solar-cell and diode "
                 "models to avoid iteration.",
        "formula": "W0(x) ~ (1 + e) ln((6/5) x / ln((12/5) x / ln(1 + (12/5) x))) - e ln(2x / ln(1 + 2x)), "
                   "e = 0.4586887",
        "exact": "W0(x), the principal real branch (Arb's Lambert W). For 0 <= x <= 1 both sides are divided by x "
                 "analytically (W0/x = exp(-W0); the formula through the functions I_j), so the point x = 0 is "
                 "inside the proof",
        "citation": BARRY_CIT,
        "claims": [{"wording": "an improved approximation with a maximum relative error of 0.196%",
                    "source": "Barry et al. 2000, as reported in a search summary of the paper (secondary)",
                    "url": BARRY_URL, "claimed_error": 0.00196, "kind": "relative"}],
        "original_wording": BARRY_ORIG,
        "prior_error_analysis": "the authors' own numerical maximum (0.196%); no proof found. Proven bounds of W0 "
                                "itself exist (Hoorfar and Hassani 2008; Iacono and Boyd 2017) and one is used in "
                                "the large-x lemma",
        "stated_range": "x >= 0 (the part of the principal branch with W0 >= 0)",
        "proven_range": "every x >= 0: [0, 1] by the box prover in the regularised form, [1, 1e100] by the box "
                        "prover on a log scale, x >= 1e100 by the lemma",
        **ts,
        "lemmas": [lem(ll["range"], ll["bound"],
                       "approx - W0 is enclosed for L = ln x >= ln(1e100) using a = ln(1 + 2.4x) in (L + ln 2.4, "
                       "L + ln 2.4 + 1) and Hoorfar-Hassani's 0 <= W0 - L + ln L <= (e/(e-1)) ln L/L; divided by "
                       "W0 >= L - ln L (Q.sf_barry_w0_large_lemma). The relative error falls like 0.052/ln x")],
        "runs": [r, c, rsm],
        "verdicts": [{"claim": "maximum relative error of 0.196%", "verdict": "claim holds",
                      "why": f"proven between {pct(r['error_at_least'])} and {pct(ts['proven_upper_bound'])}, at "
                             f"x = {r['witness']['x']:.4g}; on [0, 1] the largest error is "
                             f"{pct(rsm['error_at_least'])}"}],
        "verdict": f"largest relative error on x >= 0 is {pct(r['error_at_least'])} (near x = 505): 0.196% holds",
        "claim_text": "maximum relative error 0.196% (Barry et al. 2000)", "range_text": "x >= 0",
        "spoiled_test": "test_sf_barry_two_sided_and_spoiled"})

    hm = Q.sf_barry_wm1_rel()
    r = run("Barry W-1, p in [1, 1e7]", None, None, {"p": (1, 1e7)}, ["p"], error=hm)
    c = cover("Barry W-1, p in [0, 1]", None, None, r["bound"], {"p": (0, 1)}, error=hm)
    rmod = run("Barry W-1, p in [0, 230] (x <= about -1e-98)", None, None, {"p": (0, 230)}, error=hm)
    ll = Q.sf_barry_wm1_large_lemma("1e7")
    ts = two_sided(r, ll["bound"], extra=[c])
    pw = r["witness"]["p"]
    sig = pw - float(arb(repr(1 + pw)).log().mid())
    ts["witness_point"] = {"p": pw, "W": -(1 + pw), "s = -1 - ln(-x)": sig,
                           "x": "-exp(-1 - s), about -1e-213"}
    formulas.append({
        "id": "special-barry-lambert-wm1", "area": "special",
        "title": "Barry et al. closed form for the Lambert W function, branch W-1 (1993, quoted 2000)",
        "plain": "An explicit formula for the lower real branch of W on -1/e <= x < 0, used the same way as the "
                 "principal-branch formula.",
        "formula": "W-1(x) ~ -1 - s - (2/M1) [1 - 1/(1 + (M1 sqrt(s/2))/(1 + M2 s exp(M3 sqrt(s))))], "
                   "s = -1 - ln(-x), M1 = 0.3361, M2 = -0.0042, M3 = -0.0201",
        "exact": "W-1(x), parametrised by p = -W-1 - 1 >= 0, so that x = -(1+p) e^-(1+p) and s = p - ln(1+p): the "
                 "exact value is -(1+p) with nothing to solve",
        "citation": BARRY_CIT + " (the W-1 formula is credited there to earlier work of the same group)",
        "claims": [{"wording": "For W-1, there is an existing approximation with a maximum relative error of 0.025%",
                    "source": "Barry et al. 2000, as reported in a search summary of the paper (secondary)",
                    "url": BARRY_URL, "claimed_error": 0.00025, "kind": "relative"}],
        "original_wording": BARRY_ORIG + ". The constants M1, M2, M3 could not be checked against a readable copy",
        "prior_error_analysis": "the authors' own numerical maximum (0.025%); no proof found",
        "stated_range": "-1/e <= x < 0 (the whole branch)",
        "proven_range": "the whole branch: p in [0, 1] and [1, 1e7] by the box prover (p = 0 is x = -1/e), "
                        "p >= 1e7 by the lemma",
        **ts,
        "lemmas": [lem(ll["range"], ll["bound"],
                       "for s beyond (2/M3)^2 the factor s exp(M3 sqrt s) decreases, so D = 1 + M2 s exp(M3 sqrt s) "
                       "stays in (0, 1] and approx - W lies in (-2/M1, ln(1 + p)); divided by 1 + p "
                       "(Q.sf_barry_wm1_large_lemma)")],
        "runs": [r, c, rmod],
        "moderate_x": {"range": "p in [0, 230], that is -1/e <= x <= -231 e^-231 (about -1e-98)",
                       "proven_upper_bound": rmod["bound"], "witness_lower_bound": rmod["error_at_least"],
                       "witness_point": rmod["witness"]},
        "verdicts": [{"claim": "maximum relative error of 0.025%", "verdict": "holds only to rounding",
                      "why": f"proven between {pct(r['error_at_least'], 5)} and {pct(ts['proven_upper_bound'])}, at "
                             f"W = {-(1 + pw):.4g} (s = {sig:.4g}, x about -1e-213): above 0.025% as a strict "
                             "bound, equal to it at the precision quoted. On -1/e <= x <= -1e-98 (p <= 230) the "
                             f"largest error is proven between {pct(rmod['error_at_least'], 5)} and "
                             f"{pct(rmod['bound'], 5)}"}],
        "verdict": f"largest relative error on the branch is {pct(r['error_at_least'], 5)}, reached only at "
                   "extremely small |x|: 0.025% holds to rounding",
        "claim_text": "maximum relative error 0.025% (Barry et al.)", "range_text": "-1/e <= x < 0",
        "spoiled_test": "test_sf_barry_two_sided_and_spoiled",
        "notes": "The formula is evaluated as -1 - s - sqrt(2s)/(D + M1 sqrt(s/2)), identical to the printed form "
                 "wherever D = 1 + M2 s exp(M3 sqrt s) is not 0 and equal to its continuous value where D = 0 "
                 "(near s = 346)."})
    # =================================================================== 3. error function, normal distribution
    log("Error function and normal distribution")
    erf, phi = Q.sf_erf_exact, Q.sf_phi_exact
    ERF_EXACT = "erf(x) = (2/sqrt pi) integral_0^x exp(-t^2) dt (Arb's erf, with its derivative for the jets)"
    PHI_EXACT = ("Phi(x) = (1 + erf(x/sqrt 2))/2, the standard normal distribution function (Arb's erf); by "
                 "symmetry x >= 0 covers all x")
    WIN_CIT = ("S. Winitzki, 'A handy approximation for the error function and its inverse' (2008, author's note); "
               "S. Winitzki, 'Uniform approximations for transcendental functions', Lect. Notes Comput. Sci. 2667 "
               "(2003) 780-789")
    TAIL = ("both functions increase to 1 on x >= X, so both lie in [f(X), 1] there (Q.sf_to_one_tail_lemma)")

    def win_small_text(d):
        return ("y - y^2/2 <= 1 - exp(-y) <= y and (2/sqrt pi)(x - x^3/3) <= erf x <= (2/sqrt pi) x enclose the "
                f"ratio on 0 < x <= {d} (Q.sf_winitzki_small_lemma)")

    # ---- Winitzki, closed-form a: relative
    f = Q.sf_winitzki_erf(None)
    r = run("Winitzki erf, a = 8(pi-3)/(3 pi (4-pi)), relative, x in [1e-4, 6]", erf, f, {"x": (1e-4, 6)}, ["x"],
            digits=6)
    ra = run("Winitzki erf, same a, absolute", None, None, {"x": (1e-4, 6)}, ["x"], error=Q.sf_abs_error(f, erf))
    ls, lt = Q.sf_winitzki_small_lemma("1e-4", None), Q.sf_to_one_tail_lemma(f, erf, "6")
    ts = two_sided(r, ls["bound"], lt["relative_bound"])
    hc = Q.sf_winitzki_erfc_rel(None)
    on_c = {}
    for xx in (3, 6, 20):
        v = Q.sf_real(hc({"x": acb(xx)}))
        on_c[f"x = {xx}"] = [float(v.lower()), float(v.upper())]
    formulas.append({
        "id": "special-winitzki-erf", "area": "special",
        "title": "Winitzki's approximation of the error function (closed-form constant)",
        "plain": "A formula for erf that a calculator or spreadsheet can evaluate and that can be inverted by "
                 "hand; quoted in Wikipedia and used widely in engineering code.",
        "formula": "erf x ~ sqrt(1 - exp(-x^2 (4/pi + a x^2)/(1 + a x^2))), a = 8(pi - 3)/(3 pi (4 - pi)) = "
                   "0.140012..., x >= 0 (odd extension for x < 0)",
        "exact": ERF_EXACT,
        "citation": WIN_CIT,
        "claims": [{"wording": "the relative error is less than 0.00035 for all real x",
                    "source": "Wikipedia, 'Error function' (read)", "url": WIKI_ERF, "claimed_error": 0.00035,
                    "kind": "relative"}],
        "original_wording": "NOT FOUND: Winitzki's note was not read (only a summary of a scanned copy); tested as "
                            "quoted by Wikipedia; no original author is said to be wrong",
        "prior_error_analysis": "none found for this value of a (for a = 0.147 see special-winitzki-erf-0147)",
        "stated_range": "all real x (relative error on erf)",
        "proven_range": "every x > 0 (x < 0 by oddness): (0, 1e-4] by the small-x lemma, [1e-4, 6] by the box "
                        "prover on a log scale, x >= 6 by the tail lemma",
        **ts,
        "lemmas": [lem(ls["range"], ls["bound"], win_small_text("1e-4")),
                   lem(lt["range"], lt["relative_bound"], TAIL + "; x^2 (4/pi + a x^2)/(1 + a x^2) increases")],
        "runs": [r, ra],
        "absolute_reading": {"proven_upper_bound": max(ra["bound"], ls["absolute_bound"], lt["bound"]),
                             "witness_lower_bound": ra["error_at_least"], "witness_point": ra["witness"]},
        "on_erfc": {"note": "the relative error on erfc = 1 - erf is NOT bounded: (1 - approx)/erfc - 1 grows "
                            "without limit as x grows",
                    "proven_at_points": on_c},
        "verdicts": [{"claim": "relative error less than 0.00035 for all real x (on erf)", "verdict": "claim holds",
                      "why": f"proven between {r['error_at_least']:.6g} and {ts['proven_upper_bound']:.6g}, at "
                             f"x = {r['witness']['x']:.4g}: below 0.00035 by 0.07% of the figure. The statement is "
                             "about erf; read on the complement erfc = 1 - erf the relative error is unbounded: it is "
                             f"proven to be {on_c['x = 3'][0]:.3g} at x = 3, {on_c['x = 6'][0]:.3g} at x = 6 and "
                             f"{on_c['x = 20'][0]:.3g} at x = 20"}],
        "verdict": f"largest relative error on erf is {r['error_at_least']:.6g} (at x = 1.316): 0.00035 holds, "
                   "barely",
        "claim_text": "relative error < 0.00035 for all real x (Wikipedia)", "range_text": "all real x",
        "spoiled_test": "test_sf_erf_family_two_sided_and_spoiled"})

    # ---- Winitzki, a = 0.147: relative and absolute
    f = Q.sf_winitzki_erf("0.147")
    r = run("Winitzki erf, a = 0.147, relative", erf, f, {"x": (1e-4, 6)}, ["x"])
    ra = run("Winitzki erf, a = 0.147, absolute", None, None, {"x": (1e-4, 6)}, ["x"],
             error=Q.sf_abs_error(f, erf))
    ls, lt = Q.sf_winitzki_small_lemma("1e-4", "0.147"), Q.sf_to_one_tail_lemma(f, erf, "6")
    SOR12 = ("A. Soranzo and E. Epure, 'Simply explicitly invertible approximations to 4 decimals of error function "
             "and normal cumulative distribution function', arXiv:1201.1320 (2012)")
    for kind, rr, lems, cl, why_extra in (
            ("relative", r, (ls["bound"], lt["relative_bound"]),
             [{"wording": "Using the alternate value a ~ 0.147 reduces the maximum relative error to about 0.00013.",
               "source": "Wikipedia, 'Error function' (read)", "url": WIKI_ERF, "claimed_error": 0.00013,
               "kind": "relative"},
              {"wording": "|eps_r(x)| < 1.28 x 10^-4 for all x >= 0",
               "source": SOR12 + ", lemma on the modified Winitzki formula (read in the ar5iv copy)",
               "url": "https://arxiv.org/abs/1201.1320", "claimed_error": 1.28e-4, "kind": "relative"}], ""),
            ("absolute", ra, (ls["absolute_bound"], lt["bound"]),
             [{"wording": "which has error |eps(x)| < 1.25 x 10^-4 for all x >= 0",
               "source": SOR12 + ", abstract (read)", "url": "https://arxiv.org/abs/1201.1320",
               "claimed_error": 1.25e-4, "kind": "absolute"}], "")):
        ts = two_sided(rr, *lems, kind=kind)
        formulas.append({
            "id": f"special-winitzki-erf-0147-{kind}", "area": "special",
            "title": f"Winitzki's approximation of the error function with a = 0.147 ({kind} error)",
            "plain": "The same invertible erf formula with the constant tuned for a smaller worst error.",
            "formula": "erf x ~ sqrt(1 - exp(-x^2 (4/pi + 0.147 x^2)/(1 + 0.147 x^2))), x >= 0",
            "exact": ERF_EXACT,
            "citation": WIN_CIT,
            "claims": cl,
            "original_wording": "NOT FOUND for Winitzki's own note; FOUND for Soranzo and Epure (their figures are "
                                "stated as a lemma checked by plotting); tested as quoted; no original author is "
                                "said to be wrong",
            "prior_error_analysis": "Soranzo and Epure 2012 state |eps| < 1.25e-4 and |eps_r| < 1.28e-4 for x >= 0 "
                                    "(checked graphically on a finite range plus an analytic tail); no "
                                    "interval-arithmetic proof found",
            "stated_range": "all x >= 0",
            "proven_range": "every x > 0: (0, 1e-4] by the small-x lemma, [1e-4, 6] by the box prover on a log "
                            "scale, x >= 6 by the tail lemma",
            **ts,
            "lemmas": [lem(ls["range"], lems[0], win_small_text("1e-4")), lem(lt["range"], lems[1], TAIL)],
            "runs": [rr],
            "verdicts": [{"claim": c_["wording"], "verdict": "claim holds",
                          "why": f"{kind} error proven between {rr['error_at_least']:.6g} and "
                                 f"{ts['proven_upper_bound']:.6g}, at x = {rr['witness']['x']:.4g}"} for c_ in cl],
            "verdict": f"largest {kind} error is {rr['error_at_least']:.6g}: the quoted figures hold",
            "claim_text": ("'about 0.00013' (Wikipedia); < 1.28e-4 (Soranzo-Epure)" if kind == "relative"
                           else "|error| < 1.25e-4 (Soranzo-Epure)"),
            "range_text": "all x >= 0",
            "spoiled_test": "test_sf_erf_family_two_sided_and_spoiled"})

    # ---- helpers for absolute-error claims on Phi and erf
    def abs_entry(label, f, exact, X, start=None, delta=None, **kw):
        err = Q.sf_abs_error(f, exact)
        if delta is None:
            rr = run(f"{label}, absolute, x in [0, {X}]", None, None, {"x": (0, float(X))}, error=err, **kw)
            small = None
        else:
            rr = run(f"{label}, absolute, x in [{delta}, {X}]", None, None, {"x": (float(delta), float(X))}, ["x"],
                     error=err, **kw)
            small = Q.sf_from_start_lemma(f, exact, delta, start)
        return rr, small, Q.sf_to_one_tail_lemma(f, exact, X)

    # ---- Polya
    f = Q.sf_polya()
    r, small, lt = abs_entry("Polya", f, phi, "8", start="0.5", delta="1e-6")
    ts = two_sided(r, small["bound"], lt["bound"], kind="absolute")
    # Polya's own statement is relative, on 2 Phi(x) - 1 = erf(x/sqrt 2): with y = x/sqrt 2 the formula is
    # sqrt(1 - exp(-4 y^2/pi)), Winitzki's form with a = 0, so the same exact reference and lemmas apply
    f0 = Q.sf_winitzki_erf("0")
    r0 = run("Polya, relative error on 2 Phi - 1 (as erf y, y = x/sqrt 2), y in [1e-4, 6]", erf, f0,
             {"x": (1e-4, 6)}, ["x"])
    ls0, lt0 = Q.sf_winitzki_small_lemma("1e-4", "0"), Q.sf_to_one_tail_lemma(f0, erf, "6")
    polya_rel = {"what": "relative error on 2 Phi(x) - 1 = erf(x/sqrt 2), every x > 0: box prover on y = x/sqrt 2 in "
                         "[1e-4, 6]; 0 < y <= 1e-4 and y >= 6 by the two lemmas of the Winitzki entries with a = 0",
                 "witness_lower_bound": r0["error_at_least"],
                 "proven_upper_bound": max(r0["bound"], ls0["bound"], lt0["relative_bound"]),
                 "witness_point": {"y": r0["witness"]["x"], "x": r0["witness"]["x"] * 2 ** 0.5},
                 "lemma_bounds": [ls0["bound"], lt0["relative_bound"]], "status": "proven"}
    formulas.append({
        "id": "special-polya-normal", "area": "special",
        "title": "Polya's approximation of the normal distribution function (Polya 1945)",
        "plain": "The oldest pocket formula for normal probabilities, still quoted in statistics texts and "
                 "papers.",
        "formula": "Phi(x) ~ (1/2)(1 + sqrt(1 - exp(-2 x^2/pi))), x >= 0",
        "exact": PHI_EXACT,
        "citation": "G. Polya, 'Remarks on computing the probability integral in one and two dimensions', Proc. "
                    "Berkeley Symp. Math. Statist. Probab. (1945, publ. 1949) 63-78",
        "claims": [{"wording": "Max approximation error: 0.003 when z = 1.6",
                    "source": "Bowling et al. 2009, Table 1 (read; a secondary source)", "url": BOWLING,
                    "claimed_error": 0.003, "kind": "absolute"}],
        "original_wording": "NOT FOUND: Polya's paper was not read; tested as quoted by Bowling et al. 2009; no "
                            "original author is said to be wrong",
        "prior_error_analysis": "the figure 0.003 is repeated in later comparison tables (for example Bowling et "
                                "al. 2009, Table 1); no proof found",
        "stated_range": "all x (maximum error)",
        "proven_range": "every x >= 0: [0, 1e-6] by the starting lemma, [1e-6, 8] by the box prover on a log "
                        "scale, x >= 8 by the tail lemma",
        **ts,
        "lemmas": [lem(small["range"], small["bound"], "both functions increase from 1/2 "
                                                       "(Q.sf_from_start_lemma)"),
                   lem(lt["range"], lt["bound"], TAIL)],
        "runs": [r],
        "verdicts": [{"claim": "maximum error 0.003 at z = 1.6", "verdict": "holds only to rounding",
                      "why": f"absolute error proven between {r['error_at_least']:.5g} and "
                             f"{ts['proven_upper_bound']:.5g}, at x = {r['witness']['x']:.4g}: 5% above 0.003, equal "
                             "to it at the one digit quoted"}],
        "verdict": f"largest absolute error is {r['error_at_least']:.5g} (at x = 1.654): '0.003' holds to rounding",
        "claim_text": "max error 0.003 at z = 1.6 (Bowling et al., Table 1)", "range_text": "all x",
        "spoiled_test": "test_sf_normal_family_two_sided_and_spoiled"})

    formulas[-1]["relative_reading"] = polya_rel
    formulas[-1]["runs"] = formulas[-1]["runs"] + [r0]
    # ---- logistic, D = 1.702 and D = 1.7
    IRT = "https://en.wikipedia.org/wiki/Item_response_theory"
    for D, idd in (("1.702", "special-logistic-normal-1702"), ("1.7", "special-logistic-normal-17")):
        f = Q.sf_logistic(D)
        r, small, lt = abs_entry(f"logistic D = {D}", f, phi, "8")
        ts = two_sided(r, lt["bound"], kind="absolute")
        claims = [{"wording": "Typically, the 2PL logistic and normal-ogive IRFs differ in probability by no more "
                              "than 0.01 across the range of the function.",
                   "source": "Wikipedia, 'Item response theory' (read), citing Camilli 1994", "url": IRT,
                   "claimed_error": 0.01, "kind": "absolute"}]
        if D == "1.702":
            claims.insert(0, {"wording": "the maximum deviation of 0.0095 occurs at z = +-0.57 for gamma = 1.702",
                              "source": "Bowling et al. 2009, section 3.2 (read; their own minimax search)",
                              "url": BOWLING, "claimed_error": 0.0095, "kind": "absolute"})
        formulas.append({
            "id": idd, "area": "special",
            "title": f"Logistic approximation of the normal distribution function, scaling constant {D}",
            "plain": "The rule that lets a logistic curve stand in for the normal curve; the constant 1.7 of item "
                     "response theory (educational testing) and of probit-logit conversions.",
            "formula": f"Phi(x) ~ 1/(1 + exp(-{D} x))",
            "exact": PHI_EXACT.replace("by symmetry x >= 0 covers all x",
                                       "the difference is odd in x, so x >= 0 covers all x"),
            "citation": "D. C. Haley, Stanford Applied Mathematics and Statistics Laboratory Tech. Rep. 15 (1952); "
                        "G. Camilli, 'Origin of the scaling constant d = 1.7 in item response theory', J. Educ. "
                        "Behav. Statist. 19 (1994) 293-295",
            "claims": claims,
            "original_wording": "NOT FOUND: Haley 1952 and Camilli 1994 were not read; tested as quoted by "
                                "Wikipedia and by Bowling et al. 2009; no original author is said to be wrong",
            "prior_error_analysis": "Bowling et al. 2009 report 0.0095 at z = 0.57 for 1.702 from a numerical "
                                    "minimax search; Camilli 1994 discusses the minimax constant; no proof found",
            "stated_range": "all x",
            "proven_range": "every x >= 0: [0, 8] by the box prover, x >= 8 by the tail lemma",
            **ts,
            "lemmas": [lem(lt["range"], lt["bound"], TAIL)],
            "runs": [r],
            "verdicts": [{"claim": c_["wording"], "verdict": "claim holds",
                          "why": f"absolute difference proven between {r['error_at_least']:.6g} and "
                                 f"{ts['proven_upper_bound']:.6g}, at x = {r['witness']['x']:.4g}"
                                 + ("; it rounds to 0.0095" if c_["claimed_error"] == 0.0095 else "")}
                         for c_ in claims],
            "verdict": f"largest difference is {r['error_at_least']:.6g}: 'no more than 0.01' holds",
            "claim_text": "differ by no more than 0.01 (Wikipedia, item response theory)"
                          + ("; 0.0095 (Bowling et al.)" if D == "1.702" else ""),
            "range_text": "all x",
            "spoiled_test": "test_sf_normal_family_two_sided_and_spoiled"})

    # ---- Bowling et al.
    f = Q.sf_bowling()
    r, small, lt = abs_entry("Bowling", f, phi, "8")
    ts = two_sided(r, lt["bound"], kind="absolute")
    formulas.append({
        "id": "special-bowling-normal", "area": "special",
        "title": "Bowling et al. logistic approximation of the normal distribution function (2009)",
        "plain": "A two-constant logistic formula for normal probabilities, popular in engineering and quality "
                 "control because it fits on one line.",
        "formula": "Phi(x) ~ 1/(1 + exp(-(0.07056 x^3 + 1.5976 x)))",
        "exact": PHI_EXACT.replace("by symmetry x >= 0 covers all x",
                                   "the difference is odd in x, so x >= 0 covers all x"),
        "citation": "S. R. Bowling, M. T. Khasawneh, S. Kaewkuekool, B. R. Cho, 'A logistic approximation to the "
                    "cumulative normal distribution', J. Ind. Eng. Manag. 2 (2009) 114-127, "
                    "doi:10.3926/jiem.2009.v2n1.p114-127",
        "claims": [{"wording": "with the maximum error of less than 0.00014 for the entire range",
                    "source": "Bowling et al. 2009, abstract (original, read)", "url": BOWLING,
                    "claimed_error": 0.00014, "kind": "absolute"},
                   {"wording": "the minimum of the maximum deviation with 0.00014 occurs at z = +-3.16",
                    "source": "Bowling et al. 2009, section 3.4 (original, read)", "url": BOWLING,
                    "claimed_error": 0.00014, "kind": "absolute"},
                   {"wording": "The maximum error is less than 1.4x10^-4.",
                    "source": "Bowling et al. 2009, section 4 (original, read)", "url": BOWLING,
                    "claimed_error": 0.00014, "kind": "absolute"}],
        "original_wording": "FOUND: the original paper (open access) was read",
        "prior_error_analysis": "the authors' own numerical search; no proof found",
        "stated_range": "the entire range (all x)",
        "proven_range": "every x >= 0: [0, 8] by the box prover, x >= 8 by the tail lemma (the cubic makes the "
                        "formula increasing)",
        **ts,
        "lemmas": [lem(lt["range"], lt["bound"], TAIL)],
        "runs": [r],
        "verdicts": [{"claim": "maximum error less than 0.00014 (1.4e-4) for the entire range",
                      "verdict": "holds only to rounding",
                      "why": f"absolute error proven between {r['error_at_least']:.6g} and "
                             f"{ts['proven_upper_bound']:.6g}, at x = {r['witness']['x']:.4g}: 1% above 0.00014 as "
                             "a strict bound, equal to it at the two digits quoted. The largest error is near "
                             "x = 1.48, not at 3.16"}],
        "verdict": f"largest absolute error is {r['error_at_least']:.6g} (at x = 1.476): 'less than 0.00014' "
                   "holds to rounding",
        "claim_text": "max error < 0.00014 for the entire range (Bowling et al. 2009)", "range_text": "all x",
        "spoiled_test": "test_sf_normal_family_two_sided_and_spoiled"})

    # ---- Soranzo and Epure 2014: absolute and relative
    f = Q.sf_soranzo()
    SOR14 = ("A. Soranzo and E. Epure, 'Very simply explicitly invertible approximations of normal cumulative and "
             "normal quantile function', Appl. Math. Sci. 8 (2014) 4323-4341, doi:10.12988/ams.2014.45338")
    SOR_URL = "http://dx.doi.org/10.12988/ams.2014.45338"
    ra, small, lt = abs_entry("Soranzo-Epure", f, phi, "8")
    rr = run("Soranzo-Epure, relative, x in [0, 8]", phi, f, {"x": (0, 8)}, digits=6)
    for kind, r, lb, cl in (
            ("absolute", ra, lt["bound"],
             [{"wording": "|eps(x)| < 1.28 x 10^-4 for all x >= 0", "source": "Soranzo and Epure 2014, formula (A) "
               "(original, read)", "url": SOR_URL, "claimed_error": 1.28e-4, "kind": "absolute"},
              {"wording": "It has 3 decimals of precision having absolute error less than 0.00013.",
               "source": "Soranzo and Epure 2014, abstract (original, read)", "url": SOR_URL,
               "claimed_error": 1.3e-4, "kind": "absolute"}]),
            ("relative", rr, lt["relative_bound"],
             [{"wording": "|eps_r(x)| < 1.66 x 10^-4 for all x >= 0", "source": "Soranzo and Epure 2014, formula (A) "
               "(original, read)", "url": SOR_URL, "claimed_error": 1.66e-4, "kind": "relative"}])):
        ts = two_sided(r, lb, kind=kind)
        formulas.append({
            "id": f"special-soranzo-epure-normal-{kind}", "area": "special",
            "title": f"Soranzo and Epure's integer-only approximation of the normal distribution function "
                     f"({kind} error, 2014)",
            "plain": "A formula for normal probabilities that uses only the integers 2, 22, 41 and 10 and can be "
                     "inverted in one step.",
            "formula": "Phi(x) ~ 2^(-22^(1 - 41^(x/10))), x >= 0",
            "exact": PHI_EXACT,
            "citation": SOR14,
            "claims": cl,
            "original_wording": "FOUND: the original paper (open access) was read",
            "prior_error_analysis": "the authors verify the bounds by plotting on 0 <= x <= 5 and by an analytic "
                                    "estimate for x > 5; no interval-arithmetic proof found",
            "stated_range": "all x >= 0",
            "proven_range": "every x >= 0: [0, 8] by the box prover, x >= 8 by the tail lemma",
            **ts,
            "lemmas": [lem(lt["range"], lb, TAIL)],
            "runs": [r],
            "verdicts": [{"claim": c_["wording"], "verdict": "claim holds",
                          "why": f"{kind} error proven between {r['error_at_least']:.6g} and "
                                 f"{ts['proven_upper_bound']:.6g}, at x = {r['witness']['x']:.4g}"} for c_ in cl],
            "verdict": f"largest {kind} error is {r['error_at_least']:.6g}: the authors' bound holds",
            "claim_text": ("|error| < 1.28e-4 for x >= 0 (Soranzo and Epure 2014)" if kind == "absolute"
                           else "relative error < 1.66e-4 for x >= 0 (Soranzo and Epure 2014)"),
            "range_text": "x >= 0",
            "spoiled_test": "test_sf_normal_family_two_sided_and_spoiled"})

    # ---- tanh form for erf
    f = Q.sf_tanh_erf()
    r, small, lt = abs_entry("tanh form of erf", f, erf, "6", margins=(1.00002, 1.0005, 1.002, 1.01, 1.05),
                             digits=7)
    ts = two_sided(r, lt["bound"], kind="absolute")
    formulas.append({
        "id": "special-tanh-erf", "area": "special",
        "title": "Hyperbolic-tangent approximation of the error function, tanh((2/sqrt pi)(x + (11/123) x^3))",
        "plain": "A one-line erf built from tanh, used where a smooth, cheap sigmoid stand-in for erf is wanted.",
        "formula": "erf x ~ tanh((2/sqrt pi)(x + (11/123) x^3))",
        "exact": ERF_EXACT + "; the difference is odd in x, so x >= 0 covers all x",
        "citation": "as given in Wikipedia, 'Error function', section on approximation with elementary functions "
                    "(the tanh form goes back to J. D. Vedder, Am. J. Phys. 55 (1987) 762-763; not read)",
        "claims": [{"wording": "|erf(x) - z(x)| < 0.000358, for all x",
                    "source": "Wikipedia, 'Error function' (read)", "url": WIKI_ERF, "claimed_error": 0.000358,
                    "kind": "absolute"}],
        "original_wording": "NOT FOUND: no original source for the constant 11/123 was identified; tested as "
                            "quoted by Wikipedia; no original author is said to be wrong",
        "prior_error_analysis": "none found",
        "stated_range": "all x",
        "proven_range": "every x >= 0: [0, 6] by the box prover, x >= 6 by the tail lemma",
        **ts,
        "lemmas": [lem(lt["range"], lt["bound"], TAIL)],
        "runs": [r],
        "verdicts": [{"claim": "|erf(x) - z(x)| < 0.000358 for all x", "verdict": "claim holds",
                      "why": f"absolute error proven between {r['error_at_least']:.7g} and "
                             f"{ts['proven_upper_bound']:.7g}, at x = {r['witness']['x']:.4g}: below 0.000358 by "
                             "six parts in 100,000 of the figure"}],
        "verdict": f"largest absolute error is {r['error_at_least']:.7g}: '< 0.000358' holds with almost no room",
        "claim_text": "|erf - z| < 0.000358 for all x (Wikipedia)", "range_text": "all x",
        "spoiled_test": "test_sf_erf_family_two_sided_and_spoiled"})

    # ---- Borjesson and Sundberg
    BS_CIT = ("P. O. Borjesson and C.-E. W. Sundberg, 'Simple approximations of the error function Q(x) for "
              "communications applications', IEEE Trans. Commun. 27 (1979) 639-643, doi:10.1109/TCOM.1979.1094433")
    for a, b, idd, role, claimed, word in (
            ("0.339", "5.510", "special-borjesson-sundberg-q", "best approximation", 0.0027,
             "the best approximation is given by a = 0.339 and b = 5.510 with maximum absolute relative error of "
             "0.27%"),
            ("0.344", "5.334", "special-borjesson-sundberg-q-upper", "best upper bound", 0.0044,
             "the 'best' upper bound is given by a = 0.344 and b = 5.334 with maximum absolute relative error of "
             "0.44%"),
            ("1/pi", "2pi", "special-borjesson-sundberg-q-lower", "best lower bound", 0.0117,
             "the best lower bound is given by a = 1/pi and b = 2 pi with maximum absolute relative error of "
             "1.17%")):
        hq = Q.sf_bs_rel(a, b)
        r = run(f"Borjesson-Sundberg a = {a}, b = {b}, x in [0, 100]", None, None, {"x": (0, 100)}, error=hq,
                margins=(1.0001, 1.0005, 1.002, 1.01, 1.05), digits=6)
        lt = Q.sf_bs_tail_lemma("100", a, b)
        ts = two_sided(r, lt["bound"])
        W, B = r["error_at_least"], ts["proven_upper_bound"]
        if B < claimed:
            vd, tail = "claim holds", "below the figure"
        else:
            vd, tail = "holds only to rounding", ("above the figure as a strict bound, equal to it at the digits "
                                                  "quoted")
        formulas.append({
            "id": idd, "area": "special",
            "title": f"Borjesson-Sundberg approximation of the Gaussian Q function ({role}; 1979)",
            "plain": "The standard pocket formula for the tail probability Q(x) of a normal variable in "
                     "communications engineering (bit-error-rate calculations).",
            "formula": f"Q(x) ~ exp(-x^2/2)/(sqrt(2 pi) ((1 - a) x + a sqrt(x^2 + b))), a = {a}, b = {b}, x >= 0",
            "exact": "Q(x) = 1 - Phi(x) = erfc(x/sqrt 2)/2, through Mills' ratio m(x) = Q(x)/phi(x) (decreasing and "
                     "convex, so enclosed with its derivative by end values; Arb's erfc at points)",
            "citation": BS_CIT,
            "claims": [{"wording": word, "source": "Wikipedia, 'Q-function', quoting Borjesson and Sundberg 1979 "
                        "(read)", "url": WIKI_Q, "claimed_error": claimed, "kind": "relative"}],
            "original_wording": "NOT FOUND: the IEEE paper was not read; tested as quoted by Wikipedia; no original "
                                "author is said to be wrong",
            "prior_error_analysis": "the authors' own numerical maxima as quoted; no proof found",
            "stated_range": "x >= 0 (relative error on Q)",
            "proven_range": "every x >= 0: [0, 100] by the box prover, x >= 100 by the tail lemma",
            **ts,
            "lemmas": [lem(lt["range"], lt["bound"],
                           "x/(x^2+1) < m(x) < 1/x (Gordon 1941) and x <= (1-a) x + a sqrt(x^2+b) <= x + a b/(2x) "
                           "give |approx/Q - 1| <= max(1, a b/2)/x^2 (Q.sf_bs_tail_lemma)")],
            "runs": [r],
            "verdicts": [{"claim": f"maximum absolute relative error of {100 * claimed:.2f}%", "verdict": vd,
                          "why": f"relative error on Q proven between {pct(W, 5)} and {pct(B, 5)}, at "
                                 f"x = {r['witness']['x']:.4g}: {tail}"}],
            "verdict": f"largest relative error on Q is {pct(W, 5)}: {vd}",
            "claim_text": f"max relative error {100 * claimed:.2f}% (Borjesson-Sundberg, via Wikipedia)",
            "range_text": "x >= 0",
            "spoiled_test": "test_sf_q_function_two_sided_and_spoiled"})

    # ---- Numerical Recipes erfcc
    hn = Q.sf_nr_erfc_rel()
    r = run("NR erfcc, x >= 8 (t = 1/(1 + x/2) in [0, 0.2])", None, None, {"t": (0, 0.2)}, error=hn)
    c = cover("NR erfcc, x in [0, 8]", None, None, r["bound"], {"x": (0, 8)}, error=hn, max_boxes=3000000)
    rlow = run("NR erfcc, x in [0, 8]: its own maximum", None, None, {"x": (0, 8)}, error=hn, max_boxes=3000000)
    ts = two_sided(r, extra=[c])
    tw = r["witness"]["t"]
    ts["witness_point"] = {"t": tw, "x": 2 * (1 - tw) / tw}
    lim = Q.sf_real(hn({"t": acb(0)}))
    formulas.append({
        "id": "special-nr-erfcc", "area": "special",
        "title": "Numerical Recipes complementary error function erfcc (Chebyshev-fitted exponential form)",
        "plain": "The short erfc routine from Numerical Recipes, copied into countless programs and quoted in "
                 "Wikipedia.",
        "formula": "erfc(x) ~ t exp(-x^2 + P(t)), t = 1/(1 + x/2), x >= 0, P(t) = sum_k c_k t^k, c = "
                   + ", ".join(Q.SF_NR_ERFC),
        "exact": "erfc(x), through exp(x^2) erfc(x) = sqrt(2/pi) m(x sqrt 2) (Mills' ratio, monotone) for "
                 "x <= 8 and, for x >= 8, through x sqrt(pi) exp(x^2) erfc(x) = M(1/x^2) with the asymptotic "
                 "series of M to 40 terms and the next term as a proven remainder bound (the series is "
                 "enveloping), which also covers the limit x -> oo",
        "citation": "W. H. Press, S. A. Teukolsky, W. T. Vetterling, B. P. Flannery, Numerical Recipes (2nd ed. "
                    "1992), section 6.2, routine erfcc",
        "claims": [{"wording": "Returns the complementary error function erfc(x) with fractional error everywhere "
                               "less than 1.2 x 10^-7.",
                    "source": "Numerical Recipes, comment of routine erfcc, as ports of the routine reproduce it "
                              "(for example the Yorick library; reported by a web search summary, not read "
                              "directly)", "url": "https://yorick.sourceforge.net/html_i/gamma_i.php",
                    "claimed_error": 1.2e-7, "kind": "relative"},
                   {"wording": "An approximation with a maximal error of 1.2 x 10^-7 for any real argument is: ...",
                    "source": "Wikipedia, 'Error function' (read; coefficients taken from there)", "url": WIKI_ERF,
                    "claimed_error": 1.2e-7, "kind": "absolute"}],
        "original_wording": "NOT FOUND: the book page was not re-read; the comment line is quoted as ports of the "
                            "routine reproduce it and the ten coefficients are taken from Wikipedia, 'Error "
                            "function'; no original author is said to be wrong",
        "prior_error_analysis": "none found beyond the book's own statement",
        "stated_range": "everywhere (all real x; for x < 0 the routine returns 2 - erfcc(-x))",
        "proven_range": "every x >= 0, relative error on erfc: [0, 8] by the box prover, x >= 8 by the box prover "
                        "over t in [0, 0.2] with the asymptotic enclosure (t = 0, x -> oo, included). For x < 0 "
                        "erfc is between 1 and 2 and the absolute error is the same as at -x, so the relative "
                        "error is smaller",
        **ts,
        "lemmas": [lem("x >= 8", r["bound"],
                       "M(w) = integral_0^oo e^-s (1 + s w)^(-1/2) ds; the Taylor remainders of (1 + y)^(-1/2) and "
                       "of its derivative are bounded by the first neglected term for y >= 0, so the asymptotic "
                       "series of M and of M' are enveloping (Q.sf_erfc_asym_ball)")],
        "runs": [r, c, rlow],
        "limit_at_infinity": {"relative_error_between": [float(abs(lim).lower()), float(abs(lim).upper())],
                              "note": "the limit is 2 sqrt(pi) exp(c_0) - 1, about -1.065e-7"},
        "low_x": {"range": "0 <= x <= 8", "proven_upper_bound": rlow["bound"],
                  "witness_lower_bound": rlow["error_at_least"], "witness_point": rlow["witness"]},
        "verdicts": [
            {"claim": "fractional error everywhere less than 1.2e-7 (relative error on erfc)",
             "verdict": "claim holds",
             "why": f"proven between {r['error_at_least']:.5g} and {ts['proven_upper_bound']:.5g}; the largest "
                    f"relative error is at x = {2 * (1 - tw) / tw:.4g}, far in the tail (on 0 <= x <= 8 it is "
                    f"{rlow['error_at_least']:.5g})"},
            {"claim": "maximal error of 1.2e-7 for any real argument (read as an absolute error on erf or erfc)",
             "verdict": "claim holds",
             "why": "the absolute error is the relative error times erfc(x) <= 1 for x >= 0, so it is below the "
                    "same proven bound"}],
        "verdict": f"largest relative error on erfc is {r['error_at_least']:.5g} (at x = 22.4): 1.2e-7 holds",
        "claim_text": "fractional error everywhere < 1.2e-7 (Numerical Recipes)", "range_text": "all real x",
        "spoiled_test": "test_sf_nr_erfcc_two_sided_and_spoiled"})

    # =================================================================== skipped
    skipped += [
        {"formula": "Winitzki's inverse error function (closed-form inverse of his erf formula)",
         "why": "the accuracy statement in Winitzki's note could not be read (only a search summary of a scanned "
                "copy: 'about 2e-3' for a = 0.147, 'below 0.0035'); MEASURED here, not proven: largest relative "
                "error 3.49e-3 (closed-form a, near erf argument x = 2.54) and 2.26e-3 (a = 0.147, near x = 8.9)"},
        {"formula": "Winitzki 2003 uniform approximation of Lambert W0 (constants 2.344, 0.8842, 0.9294, 0.5106, "
                    "-1.213)",
         "why": "the paper's accuracy wording could not be read; the formula does not vanish at x = 0 (it gives "
                "about 3e-4 there), so a relative-error claim needs the exact wording and range"},
        {"formula": "Burnside's formula n! ~ sqrt(2 pi) ((n + 1/2)/e)^(n + 1/2)",
         "why": "no quoted accuracy figure was found in a readable source (MEASURED: 2.75% at n = 1)"},
        {"formula": "Mortici's refinements of Stirling's and Ramanujan's formulas",
         "why": "published with proven inequalities by the author; no separately quoted figure to test"},
        {"formula": "Lanczos approximation g = 7, n = 9 (Wikipedia's Python sample)",
         "why": "the page says it 'typically gives 13 correct decimal places', which is not a bound that can be "
                "proven or refuted, and the claim is for complex arguments"},
        {"formula": "Hoorfar-Hassani and Iacono-Boyd bounds of W0; Chatzigeorgiou bounds of W-1",
         "why": "these are published as PROVEN inequalities (no accuracy figure to test); the Hoorfar-Hassani bound "
                "is used as an ingredient of the Barry large-x lemma"},
        {"formula": "Corless et al. asymptotic truncation W0 ~ ln x - ln ln x (+ ln ln x/ln x)",
         "why": "no quoted error figure found (the Hoorfar-Hassani inequalities already give its proven error)"},
        {"formula": "Chiani-Dardari-Simon exponential approximation Q(x) ~ (1/12) e^(-x^2/2) + (1/4) e^(-2x^2/3)",
         "why": "no accuracy figure is quoted for the approximation (Wikipedia gives none); its relative error on "
                "Q is unbounded as x grows (MEASURED: -33% at 0, +26% at x = 2, +70% at x = 8)"},
        {"formula": "Karagiannidis-Lioumpas Q-function approximation (A = 1.98, B = 1.135)",
         "why": "Wikipedia only says it 'gave a good approximation' (flagged there); no figure to test (MEASURED: "
                "relative error on erfc from +1.5% to -11.8%)"},
        {"formula": "Tocher 1963, Bryc 2002, Shore, Hart, Lin, Hamaker normal approximations",
         "why": "not reached; Bowling et al.'s Table 1 lists figures for several of them but its rows are "
                "misaligned in the PDF, so the claims could not be attributed reliably"},
        {"formula": "Soranzo-Epure normal quantile formula (inverse of the 2^(-22^(1-41^(x/10))) form)",
         "why": "not reached (claims: absolute error < 5e-3 on [0.5, 0.9925], relative < 1% on [0.5, 0.99908])"},
        {"formula": "Wikipedia's 'global Pade' erf with six fitted decimals ('maximum error of about 2e-9')",
         "why": "not reached; errors at the 1e-9 level need the series machinery of the Windschitl entry applied "
                "to erf"},
    ]
    return formulas, skipped


# ====================================================================================================================
# Section `statphys`: Fermi-Dirac integrals, inverse Langevin function, Debye heat capacity
# ====================================================================================================================

def section_statphys():
    formulas, skipped = [], []
    ctx.prec = 128
    AREA = "statphys"
    TIGHT = dict(margins=(1.00002, 1.0005, 1.002, 1.01, 1.05), digits=6)

    def judge(W, B, claim, step=None):
        """The verdict word by the one rule of the batch. step: the precision the figure is quoted to."""
        return judge_rule(claim, W, B, step)

    def verdicts_for(claims, steps, W, B, where, fmt=pct):
        out = []
        for c, st in zip(claims, steps):
            if "claimed_error" not in c:
                continue
            v = judge(W, B, c["claimed_error"], st)
            out.append({"claim": f"{c['wording']} ({c['source']})", "verdict": v,
                        "why": f"proven between {fmt(W)} and {fmt(B)}; worst point {where}"})
        return out

    f4 = lambda v: f"{v:.4g}"
    p6 = lambda v: pct(v, 6)

    # =================================================================== 1. Fermi-Dirac integrals
    KL = ("R. Kim, X. Wang and M. Lundstrom, 'Notes on Fermi-Dirac Integrals', 4th ed. (arXiv:0811.0116), Sec. 5 "
          "and the script FD_int_approx.m printed in its appendix")
    KL_URL = "https://arxiv.org/abs/0811.0116"
    RDK = ("B. D. Rummel, S. Dhar and R. J. Kaplar, 'The completed High-Low method for interface state analysis "
           "in MOS capacitors' (arXiv:2603.01271), Appendix B")
    RDK_URL = "https://arxiv.org/abs/2603.01271"
    FD_EXACT = ("F_j(eta) = (1/Gamma(j+1)) integral_0^oo x^j/(exp(x - eta) + 1) dx = -Li_(j+1)(-e^eta), by Arb's "
                "polylogarithm; on a wide ball by its two end values (F_j increases with eta), derivative "
                "F_(j-1) the same way")
    FD_PRIOR = ("Blakemore's review (Solid-State Electronics 25, 1067, 1982) tabulates the errors of these fits "
                "(not read here); Kim, Wang and Lundstrom (arXiv:0811.0116, Figs. 1-2) plot the relative error "
                "of their script against numerical integration for -10 <= eta <= 10 (MEASURED). Ours is a proof "
                "of a known figure, and over the whole real line.")
    L_FD, X_FD = 10.0, 300.0

    def fd_fit(label, order2, approx, xi_max, right):
        """Box [-L, X] by the prover plus the two end lemmas; returns (run, [lemma dicts])."""
        r = run(label, Q.sp_fd_exact(order2), approx, {"x": (-L_FD, X_FD)})
        left = Q.sp_fd_left_ratio(order2, L_FD, xi_max)
        left["statement"] = ("alternating series e^eta (1 - e^eta/2^(j+1)) <= F_j <= e^eta and 0 <= xi <= xi_max "
                             "(Q.sp_fd_left_ratio)")
        right["statement"] = ("proven two-sided Sommerfeld leading term 1 <= F_j Gamma(j+2)/eta^(j+1) <= 1 + eps "
                              "(Q.sp_fd_sommerfeld_eps) with explicit bounds of the fit against the same term")
        log(f"    lemmas: {left['range']}: {left['bound']:.3g}; {right['range']}: {right['bound']:.3g}")
        return r, [left, right]

    fd_range = (f"box prover on -{L_FD:g} <= eta <= {X_FD:g}; lemma for eta <= -{L_FD:g} (alternating series); "
                f"lemma for eta >= {X_FD:g} (two-sided Sommerfeld leading term)")

    # ---- Bednarczyk and Bednarczyk 1978
    log("Fermi-Dirac: Bednarczyk")
    r, lem = fd_fit("bednarczyk F_1/2", 1, Q.sp_bednarczyk(), Q.sp_bednarczyk_xi_max(L_FD),
                    Q.sp_bednarczyk_right_lemma(X_FD))
    ts = two_sided(r, *[l["bound"] for l in lem])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    claims = [{"wording": "Bednarczyk et al. [12] proposed a single analytic approximation that evaluates the "
               "Fermi-Dirac integral of order j = 1/2 with errors less than 0.4 % [3].",
               "source": "Kim, Wang and Lundstrom, Notes on Fermi-Dirac Integrals (secondary; [3] is Blakemore 1982)",
               "url": KL_URL, "claimed_error": 0.004, "kind": "relative"}]
    formulas.append({
        "id": "fermi-dirac-half-bednarczyk", "area": AREA,
        "title": "Fermi-Dirac integral of order 1/2, single closed form (Bednarczyk and Bednarczyk, 1978)",
        "plain": "Gives the electron density of a semiconductor from the position of the Fermi level without a "
                 "numerical integral; used in device simulators and textbooks.",
        "formula": "F_1/2(eta) ~ 1/(e^-eta + xi), xi = 3 sqrt(pi)/(4 mu^(3/8)), "
                   "mu = eta^4 + 50 + 33.6 eta (1 - 0.68 exp(-0.17 (eta + 1)^2))",
        "exact": FD_EXACT + " (j = 1/2)",
        "citation": "D. Bednarczyk and J. Bednarczyk, Phys. Lett. A 64, 409 (1978); formula as printed in " + KL,
        "claims": claims,
        "original_wording": "NOT FOUND: the 1978 letter and Blakemore's review were not read; tested as quoted "
                            "and printed by Kim, Wang and Lundstrom; no original author is said to be wrong",
        "prior_error_analysis": FD_PRIOR,
        "stated_range": "all eta (a single formula for the whole range)",
        "proven_range": fd_range, **ts, "lemmas": lem, "runs": [r],
        "verdicts": verdicts_for(claims, [None], W, B, f"eta = {r['witness']['x']:.4g}"),
        "verdict": f"claim holds: the error is proven to be between {pct(W)} and {pct(B)} for every real eta",
        "claim_text": "errors less than 0.4% (Kim-Lundstrom notes, after Blakemore)",
        "range_text": "all eta", "spoiled_test": "test_sp_bednarczyk_two_sided_and_spoiled"})

    # ---- Aymerich-Humet et al., orders 1/2 and 3/2 (fixed-parameter forms)
    rdk_claim = {"wording": "analytical approximations can provide estimations with a maximum error of ~±0.5%",
                 "source": "Rummel, Dhar and Kaplar, arXiv:2603.01271, Appendix B (secondary; cites Blakemore "
                           "1982), stated for the two forms (B3) and (B4)",
                 "url": RDK_URL, "claimed_error": 0.005, "kind": "relative"}
    PIERRET = ("R. F. Pierret, Advanced Semiconductor Fundamentals (Modular Series on Solid State Devices, vol. "
               "VI), Table 4.2B, p. 118, as scanned in a university course handout")
    PIERRET_URL = "https://www.eecis.udel.edu/~kolodzey/courses/ELEG667F06/667F06HW/Pierret_6_FermiDirac.pdf"
    pierret_claim = {"wording": "with a maximum error of ~±0.5%", "source": PIERRET + " (textbook; printed under "
                     "the order-1/2 formula)", "url": PIERRET_URL, "claimed_error": 0.005, "kind": "relative"}
    for key, order2, coefs, name, src, test in (
            ("half", 1, Q.SP_AH_HALF, "1/2",
             "form of Blakemore 1982 eq. (25) as printed by S. B. Trickey, technical note 'Relationships Among "
             "Various Forms of Fermi-Dirac Integrals of Low Order' (2013), eq. (10), by " + PIERRET + ", and by "
             + RDK + " eq. (B4)",
             "test_sp_aymerich_fixed_forms_two_sided_and_spoiled"),
            ("three-halves", 3, Q.SP_AH_3HALF, "3/2",
             "eq. (5) of the 1981 paper as printed in " + KL + ", and by " + RDK + " eq. (B3)",
             "test_sp_aymerich_fixed_forms_two_sided_and_spoiled")):
        log(f"Fermi-Dirac: Aymerich-Humet fixed form, order {name}")
        A, b, c = (Q.sp_n(s) for s in coefs)
        r, lem = fd_fit(f"aymerich-humet F_{name}", order2, Q.sp_aymerich(order2, A, b, c),
                        Q.sp_aymerich_xi_max(order2, b), Q.sp_aymerich_right_lemma(order2, A, b, c, X_FD))
        ts = two_sided(r, *[l["bound"] for l in lem])
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        cl = [pierret_claim, rdk_claim] if order2 == 1 else [rdk_claim]
        vs = verdicts_for(cl, [0.001] * len(cl), W, B, f"eta = {r['witness']['x']:.4g}")
        pre = "3 sqrt(pi/2)" if order2 == 1 else "15 sqrt(pi/2)"
        formulas.append({
            "id": f"fermi-dirac-{key}-aymerich-humet", "area": AREA,
            "title": f"Fermi-Dirac integral of order {name}, closed form of Aymerich-Humet, Serra-Mestres and "
                     "Millan (1981)",
            "plain": "A one-line formula for the Fermi-Dirac integral used for carrier densities and "
                     "capacitances of degenerate semiconductors (MOS analysis, solar cells).",
            "formula": f"F_{name}(eta) ~ 1/(e^-eta + {pre} [(eta + {coefs[1]}) + (|eta - {coefs[1]}|^{coefs[2]} + "
                       f"{coefs[0]})^(1/{coefs[2]})]^(-{(order2 + 2) // 2 if order2 % 2 == 0 else str(order2 + 2) + '/2'}))",
            "exact": FD_EXACT + f" (j = {name})",
            "citation": "X. Aymerich-Humet, F. Serra-Mestres and J. Millan, Solid-State Electronics 24, 981 "
                        "(1981); " + src,
            "claims": cl,
            "original_wording": "NOT FOUND: the 1981 paper and Blakemore's review were not read; tested as "
                                "printed and quoted by the secondary sources named; no original author is said "
                                "to be wrong",
            "prior_error_analysis": FD_PRIOR,
            "stated_range": "all eta",
            "proven_range": fd_range, **ts, "lemmas": lem, "runs": [r], "verdicts": vs,
            "verdict": f"{vs[0]['verdict']}: proven between {pct(W)} and {pct(B)} for every real eta, against "
                       "the quoted 'about 0.5%'",
            "claim_text": "maximum error about ±0.5% (" + ("Pierret's textbook; " if order2 == 1 else "")
                          + "arXiv:2603.01271, after Blakemore)",
            "range_text": "all eta", "spoiled_test": test,
            "notes": "The quoted figure is approximate ('~'). Pierret prints it under the order-1/2 formula; "
                     "the arXiv paper gives it once, before its order-3/2 and order-1/2 forms."})

    # ---- Aymerich-Humet et al. 1983, general order
    ah83_claims = [
        {"wording": "Aymerich-Humet et al. [13, 14] introduced an analytic approximation for a general j, and it "
         "gives an error of 1.2 % for -1/2 < j < 1/2 and 0.7 % for 1/2 < j < 5/2, and the error increases with "
         "larger j.", "source": "Kim, Wang and Lundstrom, Notes on Fermi-Dirac Integrals (secondary)",
         "url": KL_URL, "kind": "relative"}]
    ah83_formula = ("F_j(eta) ~ 1/( (j+1) 2^(j+1) Gamma(j+1)/[b + eta + (|eta - b|^c + a^c)^(1/c)]^(j+1) + e^-eta ), "
                    "a = (1 + 15/4 (j+1) + (j+1)^2/40)^(1/2), b = 1.8 + 0.61 j, c = 2 + (2 - sqrt 2) 2^(-j)")
    ah83_cite = ("X. Aymerich-Humet, F. Serra-Mestres and J. Millan, J. Appl. Phys. 54, 2850 (1983); eqs. (6)-(7) "
                 "as printed in " + KL)
    ah83_orig = ("NOT FOUND: the 1983 paper was not read (its abstract page was not readable here); tested "
                 "as printed and quoted by Kim, Wang and Lundstrom; no original author is said to be wrong")

    def ah83(order2):
        A, b, c = Q.sp_ah_abc(order2)
        nm = f"{order2 // 2}" if order2 % 2 == 0 else f"{order2}/2"
        log(f"Fermi-Dirac: Aymerich-Humet 1983, order {nm}")
        r, lem = fd_fit(f"aymerich-humet 1983 j = {nm}", order2, Q.sp_aymerich(order2, A, b, c),
                        Q.sp_aymerich_xi_max(order2, b), Q.sp_aymerich_right_lemma(order2, A, b, c, X_FD))
        for l in lem:
            l["range"] = f"j = {nm}: " + l["range"]
        return r, lem

    r, lem = ah83(0)
    ts = two_sided(r, *[l["bound"] for l in lem])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    c0 = dict(ah83_claims[0], claimed_error=0.012)
    formulas.append({
        "id": "fermi-dirac-order-0-aymerich-humet-1983", "area": AREA,
        "title": "Fermi-Dirac integral of general order (Aymerich-Humet, Serra-Mestres and Millan, 1983), "
                 "tested at order 0",
        "plain": "One formula meant to serve every order of the Fermi-Dirac integral; order 0 describes a "
                 "two-dimensional electron gas, where the exact answer is ln(1 + e^eta).",
        "formula": ah83_formula + "; here j = 0",
        "exact": "F_0(eta) = ln(1 + e^eta) = -Li_1(-e^eta), enclosed as the other orders (Arb polylogarithm, "
                 "end values on a wide ball)",
        "citation": ah83_cite, "claims": [c0], "original_wording": ah83_orig,
        "prior_error_analysis": FD_PRIOR,
        "stated_range": "all eta; the 1.2% figure is quoted for orders -1/2 < j < 1/2",
        "proven_range": fd_range + "; at order j = 0 only", **ts, "lemmas": lem, "runs": [r],
        "verdicts": [{"claim": "error of 1.2% for -1/2 < j < 1/2 (Kim, Wang and Lundstrom)",
                      "verdict": judge(W, B, 0.012) + " at order 0",
                      "why": f"proven between {pct(W)} and {pct(B)}; worst point eta = {r['witness']['x']:.4g}"}],
        "verdict": f"claim holds at order 0: proven between {pct(W)} and {pct(B)} for every real eta",
        "claim_text": "error 1.2% for -1/2 < j < 1/2 (Kim-Lundstrom notes)",
        "range_text": "all eta, order j = 0", "spoiled_test": "test_sp_aymerich_1983_two_sided_and_spoiled",
        "not_covered": "Other orders between -1/2 and 1/2 are not covered here: the proof is for one order at a "
                       "time. MEASURED (floating-point grid, not a proof): 1.10% at j = -1/2."})

    runs83, lems83 = {}, []
    for order2 in (1, 2, 3, 4, 5):
        runs83[order2], l2 = ah83(order2)
        lems83 += l2
    main = max(runs83.values(), key=lambda q: q["error_at_least"])
    others = [q for q in runs83.values() if q is not main]
    ts = two_sided(main, *[l["bound"] for l in lems83], extra=others)
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    per = "; ".join(f"j = {k}/2: between {pct(q['error_at_least'])} and {pct(q['bound'])} (eta = "
                    f"{q['witness']['x']:.3g})" for k, q in runs83.items())
    formulas.append({
        "id": "fermi-dirac-orders-half-to-five-halves-aymerich-humet-1983", "area": AREA,
        "title": "Fermi-Dirac integral of general order (Aymerich-Humet, Serra-Mestres and Millan, 1983), "
                 "tested at orders 1/2, 1, 3/2, 2 and 5/2",
        "plain": "One formula meant to serve every order of the Fermi-Dirac integral (carrier density, current "
                 "and energy integrals of a semiconductor).",
        "formula": ah83_formula + "; here j = 1/2, 1, 3/2, 2, 5/2",
        "exact": FD_EXACT, "citation": ah83_cite,
        "claims": [dict(ah83_claims[0], claimed_error=0.007)], "original_wording": ah83_orig,
        "prior_error_analysis": FD_PRIOR,
        "stated_range": "all eta; the 0.7% figure is quoted for orders 1/2 < j < 5/2",
        "proven_range": fd_range + "; at each of the orders j = 1/2, 1, 3/2, 2, 5/2 (the entry's interval is "
                        "the largest of the five)", **ts, "lemmas": lems83, "runs": [main, *others],
        "verdicts": [{"claim": "error of 0.7% for 1/2 < j < 5/2 (Kim, Wang and Lundstrom)",
                      "verdict": judge(W, B, 0.007) + " at the orders tested",
                      "why": "proven for every real eta: " + per}],
        "verdict": f"claim holds at orders 1, 3/2 and 2 (and at the end orders 1/2 and 5/2): largest proven "
                   f"error between {pct(W)} and {pct(B)}",
        "claim_text": "error 0.7% for 1/2 < j < 5/2 (Kim-Lundstrom notes)",
        "range_text": "all eta, orders 1/2, 1, 3/2, 2, 5/2",
        "spoiled_test": "test_sp_aymerich_1983_two_sided_and_spoiled",
        "not_covered": "Orders between the five tested are not covered here: the proof is for one order at a "
                       "time.", "notes": "Per order: " + per})

    # ---- Joyce-Dixon (inverse)
    log("Fermi-Dirac inverse: Joyce-Dixon")
    ident = lambda env: env["x"]
    L_JD = 20.0
    r = run("joyce-dixon, 4 terms", None, None, {"x": (-L_JD, 5.5)},
            error=Q.sp_abs_error(Q.sp_joyce_dixon(), ident))
    lem = Q.sp_joyce_dixon_left_lemma(L_JD)
    lem["statement"] = ("e^eta (1 - e^eta/2^(3/2)) <= F_1/2 <= e^eta (alternating series) and |sum A_m u^m| <= "
                        "sum |A_m| e^(m eta) (Q.sp_joyce_dixon_left_lemma)")
    ts = two_sided(r, lem["bound"], kind="absolute")
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    claims = [{"wording": "Joyce and Dixon [17] examined a series approach that gives |Δη_F| ≤ 0.01 for "
               "η_Fmax ≈ 5.5 [3]", "source": "Kim, Wang and Lundstrom, Notes on Fermi-Dirac Integrals "
               "(secondary; [3] is Blakemore 1982)", "url": KL_URL, "claimed_error": 0.01, "kind": "absolute"}]
    formulas.append({
        "id": "fermi-level-joyce-dixon", "area": AREA,
        "title": "Fermi level from carrier density, four-term series (Joyce and Dixon, 1977)",
        "plain": "Gives the Fermi level of a semiconductor directly from the carrier density; the standard "
                 "formula in laser-diode and device modelling.",
        "formula": "eta ~ ln u + A1 u + A2 u^2 + A3 u^3 + A4 u^4, u = n/Nc = F_1/2(eta), A1 = 3.53553e-1, "
                   "A2 = -4.95009e-3, A3 = 1.48386e-4, A4 = -4.42563e-6",
        "exact": "eta itself: the density is computed from eta by the exact F_1/2 (Arb polylogarithm), so the "
                 "error is formula(F_1/2(eta)) - eta with no root-finding",
        "citation": "W. B. Joyce and R. W. Dixon, Appl. Phys. Lett. 31, 354 (1977). Coefficients: the reversed "
                    "series of F_1/2 in e^eta (A1 = 2^(-3/2), A2 = 3/16 - sqrt(3)/9, ...) to six figures, "
                    "re-derived in test_sp_joyce_dixon_coefficients_are_the_reversed_series",
        "claims": claims,
        "original_wording": "NOT FOUND: the 1977 letter and Blakemore's review were not read; tested as quoted "
                            "by Kim, Wang and Lundstrom; no original author is said to be wrong",
        "prior_error_analysis": "Blakemore's review (1982) gives the figure quoted (not read here). Ours is a "
                                "proof of a known figure.",
        "stated_range": "eta up to about 5.5 (no lower end)",
        "proven_range": f"box prover on -{L_JD:g} <= eta <= 5.5; lemma for eta <= -{L_JD:g}", **ts,
        "lemmas": [lem], "runs": [r],
        "verdicts": verdicts_for(claims, [None], W, B, f"eta = {r['witness']['x']:.4g} (the end of the range)",
                                 fmt=f4),
        "verdict": f"claim holds: |error in eta| is proven to be between {W:.4g} and {B:.4g} for every eta <= 5.5",
        "claim_text": "|error in eta| <= 0.01 up to eta about 5.5 (Kim-Lundstrom notes, after Blakemore)",
        "range_text": "eta <= 5.5", "spoiled_test": "test_sp_joyce_dixon_two_sided_and_spoiled",
        "notes": "The error is largest at the upper end and grows quickly beyond it. MEASURED (floating-point "
                 "grid, not a proof): 0.017 at eta = 6 and 0.050 at eta = 7."})

    # ---- Nilsson 1973 (inverse): two readings of the quoted accuracy, two entries
    log("Fermi-Dirac inverse: Nilsson")
    nil_word = ("Nilsson proposed two different full-range (-10 ≤ η_F ≤ 20) expressions [19] with |Δη_F| ≤ 0.01 "
                "and |Δη_F| ≤ 0.005 [3].")
    nil_src = "Kim, Wang and Lundstrom, Notes on Fermi-Dirac Integrals (secondary; the expressions are not printed there)"
    nil_formula = ("eta ~ ln(u)/(1 - u^2) + nu/(1 + (0.24 + 1.08 nu)^-2), nu = (3 sqrt(pi) u/4)^(2/3), "
                   "u = n/Nc = F_1/2(eta)")
    nil_cite = ("N. G. Nilsson, phys. stat. sol. (a) 19, K75 (1973); formula as printed in " + PIERRET
                + " and in S. Mishra et al., arXiv:2606.20349, eq. (14)")
    nil_orig = ("NOT FOUND: Nilsson's note and Blakemore's review were not read; the formula is tested as printed "
                "in Pierret's Table 4.2B, whose accuracy line does not say which error is meant nor over which "
                "range; the range and the figures in eta are those quoted by Kim, Wang and Lundstrom, who do not "
                "say which of their two figures belongs to which expression; no original author is said to be "
                "wrong")
    nil_prior = ("Blakemore's review (1982) gives the figures quoted (not read here). Ours is a proof for the "
                 "expression as printed in the sources named.")
    nil_plain = ("Gives the Fermi level from the carrier density over the whole range from non-degenerate to "
                 "strongly degenerate; used for transparent conducting oxides and heavily doped semiconductors.")
    nil_exact = ("the density is computed from eta by the exact F_1/2 (Arb polylogarithm) and fed to the "
                 "formula; near u = 1 the term ln(u)/(1 - u^2) is evaluated by the identity "
                 "-2 [atanh(t)/t]/(u + 1)^2, t = (u-1)/(u+1), with a series and proven tail")
    pierret_nil = {"wording": "with a maximum error of ~±0.5%", "source": PIERRET + " (textbook; printed under "
                   "the formula for eta, without saying which error is meant)", "url": PIERRET_URL,
                   "claimed_error": 0.005}

    r = run("nilsson 1973, error in eta", None, None, {"x": (-10, 20)},
            error=Q.sp_abs_error(Q.sp_nilsson(), ident))
    ts = two_sided(r, kind="absolute")
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    at0 = C.error_at(None, None, {"x": 0.0}, error=Q.sp_abs_error(Q.sp_nilsson(), ident))
    wh = f"proven between {W:.4g} and {B:.4g}; worst point eta = {r['witness']['x']:.4g}"
    formulas.append({
        "id": "fermi-level-nilsson-1973", "area": AREA,
        "title": "Fermi level from carrier density, full-range closed form (Nilsson, 1973): error in the "
                 "reduced Fermi energy",
        "plain": nil_plain, "formula": nil_formula,
        "exact": "eta itself: error = formula(F_1/2(eta)) - eta; " + nil_exact,
        "citation": nil_cite,
        "claims": [{"wording": nil_word, "source": nil_src, "url": KL_URL, "claimed_error": 0.01,
                    "kind": "absolute"},
                   {"wording": nil_word, "source": nil_src, "url": KL_URL, "claimed_error": 0.005,
                    "kind": "absolute"},
                   dict(pierret_nil, kind="absolute")],
        "original_wording": nil_orig, "prior_error_analysis": nil_prior,
        "stated_range": "-10 <= eta <= 20 (Kim, Wang and Lundstrom); Pierret states no range",
        "proven_range": "box prover on -10 <= eta <= 20 (the whole stated range; no lemma needed)", **ts,
        "lemmas": [], "runs": [r],
        "verdicts": [{"claim": "|error in eta| <= 0.01 (Kim-Lundstrom, if this is their expression with the 0.01 "
                      "figure)", "verdict": judge(W, B, 0.01), "why": wh},
                     {"claim": "|error in eta| <= 0.005 (Kim-Lundstrom, if this is their expression with the "
                      "0.005 figure)", "verdict": judge(W, B, 0.005) + " if this figure is the one meant for "
                      "this expression", "why": wh},
                     {"claim": "maximum error of about ±0.5% (Pierret), read as an absolute error of 0.005 in eta",
                      "verdict": judge(W, B, 0.005, 0.001) + " under this reading (the other reading, the error "
                      "of the density, is the entry fermi-level-nilsson-1973-density)", "why": wh}],
        "verdict": f"proven error supplied: |error in eta| is between {W:.4g} and {B:.4g} on -10 <= eta <= 20; "
                   "inside the 0.01 figure, above 0.005 (the sources do not settle which figure and which kind "
                   "of error belong to this expression)",
        "claim_text": "|error in eta| <= 0.01 or <= 0.005 (Kim-Lundstrom notes, after Blakemore); about ±0.5% "
                      "(Pierret)",
        "range_text": "-10 <= eta <= 20", "spoiled_test": "test_sp_nilsson_two_sided_and_spoiled",
        "notes": "Read as a relative error of eta itself, a figure of 0.5% cannot hold near eta = 0: there the "
                 f"formula returns a value proven to differ from 0 by at least {at0:.4g}."})

    nil_density = lambda env: Q.sp_fd(1)(Q.sp_nilsson()(env))
    r = run("nilsson 1973, error of the density", Q.sp_fd_exact(1), nil_density, {"x": (-10, 20)})
    ts = two_sided(r)
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    cl = [dict(pierret_nil, kind="relative")]
    formulas.append({
        "id": "fermi-level-nilsson-1973-density", "area": AREA,
        "title": "Fermi level from carrier density, full-range closed form (Nilsson, 1973): error of the "
                 "density it corresponds to",
        "plain": nil_plain + " Here the error is measured in the density: the Fermi level the formula returns "
                 "is put back into the exact relation.",
        "formula": nil_formula + "; tested quantity: F_1/2(eta_formula(u))/u - 1",
        "exact": "u = F_1/2(eta): " + nil_exact + "; the returned eta is put back through the exact F_1/2",
        "citation": nil_cite, "claims": cl, "original_wording": nil_orig, "prior_error_analysis": nil_prior,
        "stated_range": "Pierret states no range; proven on the full range -10 <= eta <= 20 quoted for "
                        "Nilsson's expressions by Kim, Wang and Lundstrom",
        "proven_range": "box prover on -10 <= eta <= 20", **ts, "lemmas": [], "runs": [r],
        "verdicts": [{"claim": "maximum error of about ±0.5% (Pierret), read as the relative error of the "
                      "density that the returned eta corresponds to",
                      "verdict": judge(W, B, 0.005, 0.001) + " under this reading",
                      "why": f"proven between {pct(W)} and {pct(B)}; worst point eta = {r['witness']['x']:.4g}"}],
        "verdict": f"claim holds under the density reading: the relative error of the density is proven to be "
                   f"between {pct(W)} and {pct(B)} on -10 <= eta <= 20",
        "claim_text": "maximum error about ±0.5% (Pierret's textbook)",
        "range_text": "-10 <= eta <= 20", "spoiled_test": "test_sp_nilsson_two_sided_and_spoiled",
        "not_covered": "eta below -10 and above 20 are not covered here (Pierret gives no range; the range is "
                       "the one quoted for the formula by Kim, Wang and Lundstrom)."})

    # ---- Boltzmann (non-degenerate) form
    log("Fermi-Dirac: Boltzmann form")
    L_B = 30.0
    r = run("boltzmann, eta <= -3", Q.sp_fd_exact(1), Q.sp_boltzmann, {"x": (-L_B, -3.0)})
    lem = Q.sp_fd_left_ratio(1, L_B, arb(0))
    lem["statement"] = "alternating series e^eta (1 - e^eta/2^(3/2)) <= F_1/2 <= e^eta (Q.sp_fd_left_ratio)"
    ts = two_sided(r, lem["bound"])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    formulas.append({
        "id": "fermi-dirac-half-boltzmann-form", "area": AREA,
        "title": "Boltzmann (non-degenerate) form of the Fermi-Dirac integral of order 1/2, for eta <= -3",
        "plain": "The everyday formula n = Nc exp((E_F - E_c)/kT) for the carrier density of a non-degenerate "
                 "semiconductor, with the usual rule that the Fermi level stays at least 3kT from the band edge.",
        "formula": "F_1/2(eta) ~ e^eta", "exact": FD_EXACT + " (j = 1/2)",
        "citation": PIERRET.replace("Table 4.2B, p. 118", "eqs. (4.54), Fig. 4.15, pp. 118-119"),
        "claims": [{"wording": "As is evident from Fig. 4.15, F_1/2(η) is closely approximated by exp(η) when "
                    "η ≤ -3.", "source": PIERRET.replace("Table 4.2B, p. 118", "p. 118") + " (textbook)",
                    "url": PIERRET_URL, "kind": "relative"}],
        "original_wording": "FOUND (scan of the textbook page): 'As is evident from Fig. 4.15, F_1/2(η) is "
                            "closely approximated by exp(η) when η ≤ -3.' No figure is given; the table in "
                            "Fig. 4.15 lists F_1/2(-3) = 4.893e-2 against e^-3 = 4.979e-2",
        "prior_error_analysis": "The table in Pierret's Fig. 4.15 lists both functions at integer eta (about "
                                "1.8% apart at eta = -3 from its four-figure values). Ours is a proof of a known "
                                "figure.",
        "stated_range": "eta <= -3",
        "proven_range": f"box prover on -{L_B:g} <= eta <= -3; lemma for eta <= -{L_B:g}", **ts,
        "lemmas": [lem], "runs": [r],
        "verdicts": [{"claim": "closely approximated by exp(eta) when eta <= -3 (Pierret; no figure)",
                      "verdict": "proven error supplied",
                      "why": f"proven between {pct(W)} and {pct(B)}; worst point eta = {r['witness']['x']:.4g} "
                             "(the end of the range)"}],
        "verdict": f"proven error supplied: e^eta overstates F_1/2 by between {pct(W)} and {pct(B)} at most for "
                   "eta <= -3 (largest at eta = -3)",
        "claim_text": "closely approximated when eta <= -3 (Pierret's textbook; no figure)",
        "range_text": "eta <= -3", "spoiled_test": "test_sp_boltzmann_two_sided_and_spoiled"})

    # =================================================================== 2. inverse Langevin function
    WIKI = "Wikipedia, 'Brillouin and Langevin functions', section 'Inverse Langevin function' (secondary)"
    WIKI_URL = "https://en.wikipedia.org/wiki/Brillouin_and_Langevin_functions"
    BM = ("J. M. Benitez and F. J. Montans, 'A simple and efficient numerical procedure to compute the inverse "
          "Langevin function with high accuracy' (arXiv:1806.08068), Table 1 (secondary; MEASURED figures)")
    BM_URL = "https://arxiv.org/abs/1806.08068"
    PET = "R. Petrosyan, 'Improved approximations for some polymer extension models' (arXiv:1606.02519)"
    PET_URL = "https://arxiv.org/abs/1606.02519"
    IL_EXACT = ("the inverse of L(x) = coth x - 1/x: at y = L(x) the exact value is x, so the relative error is "
                "A(L(x))/x - 1, swept over x; L on a wide ball by its end values (L increases), L' likewise "
                "(L' decreases)")
    IL_PRIOR = ("Maximum relative errors of these approximants are tabulated from numerical sampling (MEASURED) "
                "by Benitez and Montans (arXiv:1806.08068, Table 1), and by Kroger (J. Non-Newtonian Fluid Mech. "
                "223, 77, 2015) and Jedynak (J. Non-Newtonian Fluid Mech. 249, 8, 2017), not read here. Ours is "
                "a proof of a known figure.")

    def bm(val_pct, text):
        return {"wording": f"Table 1, maximum relative error of the main approximants: {text}", "source": BM,
                "url": BM_URL, "claimed_error": val_pct / 100, "kind": "relative"}

    def wk(wording, val_pct):
        return {"wording": wording, "source": WIKI, "url": WIKI_URL, "claimed_error": val_pct / 100,
                "kind": "relative"}

    def pt(wording, val_pct, own=False):
        return {"wording": wording, "source": PET + (" (the author's own statement)" if own else " (secondary)"),
                "url": PET_URL, "claimed_error": val_pct / 100, "kind": "relative"}

    def il_entry(key, title, parts, formula, citation, claims, steps, original, test, x0=1e-4, X=1e5,
                 notes=None, claim_text="", plain=None):
        log(f"inverse Langevin: {key}")
        r = run(key, Q.sp_il_exact, Q.sp_il_of_x(parts), {"x": (x0, X)}, logs=["x"], **TIGHT)
        small, large = Q.sp_il_small_lemma(parts, x0), Q.sp_il_large_lemma(parts, X)
        small["statement"] = ("1/3 - x^2/45 <= L(x)/x <= 1/3 (partial fractions of coth) and A(y)/y enclosed on "
                              "[0, x0/3] (Q.sp_il_small_lemma)")
        large["statement"] = ("1 - 1/x < L(x) < 1 and x (1 - L(x)) in [1 - 2X/(e^(2X) - 1), 1), with (1 - y) A(y) "
                              "enclosed on [1 - 1/X, 1] (Q.sp_il_large_lemma)")
        log(f"    lemmas: small x: {small['bound']:.3g}; large x: {large['bound']:.3g}")
        ts = two_sided(r, small["bound"], large["bound"])
        ts["proven_upper_bound_pct"], ts["witness_lower_bound_pct"] = p6(ts["proven_upper_bound"]), p6(
            ts["witness_lower_bound"])
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        xw = r["witness"]["x"]
        yw = float(Q.sp_langevin_point(acb(arb(repr(xw)))).real.mid())
        vs = verdicts_for(claims, steps, W, B, f"y = {yw:.4f} (x = {xw:.4g})", fmt=p6)
        worst = ("claim too optimistic", "slightly too optimistic", "holds only to rounding", "claim holds")
        head = min((v["verdict"] for v in vs), key=worst.index)
        e = {
            "id": f"inverse-langevin-{key}", "area": AREA, "title": title,
            "plain": plain or "A closed form for the inverse Langevin function, which gives the force in a "
                     "freely jointed polymer chain at a given stretch (rubber elasticity, single-molecule "
                     "pulling, magnetisation of paramagnets).",
            "formula": formula, "exact": IL_EXACT, "citation": citation, "claims": claims,
            "original_wording": original, "prior_error_analysis": IL_PRIOR,
            "stated_range": "0 <= y < 1 (the whole domain)",
            "proven_range": f"box prover on {x0:g} <= x <= {X:g} (y = L(x) from {x0 / 3:.3g} to {1 - 1 / X:.9g}); "
                            f"lemma for 0 < x <= {x0:g}; lemma for x >= {X:g} (y -> 1)",
            **ts, "lemmas": [small, large], "runs": [r], "verdicts": vs,
            "verdict": f"{head}: the maximum relative error over 0 < y < 1 is proven to be between {p6(W)} and "
                       f"{p6(B)} (worst near y = {yw:.3f})",
            "claim_text": claim_text, "range_text": "0 < y < 1", "spoiled_test": test,
            "notes": f"Witness point x = {xw:.6g}, i.e. y = L(x) = {yw:.6f}." + (" " + notes if notes else "")}
        formulas.append(e)

    T_IL = "test_sp_il_two_sided_and_spoiled"
    il_entry("cohen", "Inverse Langevin function, rounded Pade approximant (Cohen, 1991)", Q.sp_il_cohen(),
             "L^-1(y) ~ y (3 - y^2)/(1 - y^2)", "A. Cohen, Rheologica Acta 30, 270 (1991)",
             [wk("This has a maximum relative error of 4.9% at the vicinity of x = ±0.8.", 4.9),
              bm(4.94, "Cohen (1991): 4.94 %")], [0.001, None],
             "NOT FOUND: Cohen's paper was not read; tested as quoted by the secondary sources named; no "
             "original author is said to be wrong", T_IL,
             claim_text="max relative error 4.9% (Wikipedia); 4.94% (Benitez-Montans)")
    il_entry("puso", "Inverse Langevin function, Puso's approximant (2003)", Q.sp_il_puso(),
             "L^-1(y) ~ 3y/(1 - y^3)", "M. Puso, PhD thesis, University of California, Davis (2003); formula as "
             "printed in " + PET,
             [pt("This expression gives less than 4.62 % of the relative error", 4.62)], [None],
             "NOT FOUND: Puso's thesis was not read; tested as printed and quoted by Petrosyan; no original "
             "author is said to be wrong", T_IL, claim_text="less than 4.62% relative error (Petrosyan)")
    il_entry("jedynak-2015", "Inverse Langevin function, Jedynak's approximant (2015)",
             Q.sp_il_rational(Q.SP_IL_JEDYNAK15), "L^-1(y) ~ y (3.0 - 2.6 y + 0.7 y^2)/((1 - y)(1 + 0.1 y))",
             "R. Jedynak, Rheologica Acta 54, 29 (2015)",
             [wk("The maximal relative error for this approximation is 1.5% at the vicinity of x = 0.85.", 1.5),
              pt("This expression gives less than 1.52 % of the relative error", 1.52)], [0.001, None],
             "NOT FOUND: Jedynak's paper was not read; tested as quoted by the secondary sources named; no "
             "original author is said to be wrong", T_IL,
             claim_text="max relative error 1.5% (Wikipedia); less than 1.52% (Petrosyan)")
    il_entry("kroger", "Inverse Langevin function, Kroger's approximant (2015)", Q.sp_il_kroger(),
             "L^-1(y) ~ [3y - y (6 y^2 + y^4 - 2 y^6)/5]/(1 - y^2)",
             "M. Kroger, J. Non-Newtonian Fluid Mech. 223, 77 (2015)",
             [wk("The maximal relative error for this approximation is less than 0.28%.", 0.28),
              bm(0.275, "Kröger (2015): 2.75 · 10^-1 %")], [None, 0.00001],
             "NOT FOUND: Kroger's paper was not read; tested as quoted by the secondary sources named; no "
             "original author is said to be wrong", T_IL,
             claim_text="less than 0.28% (Wikipedia, Petrosyan); 0.275% (Benitez-Montans)")
    il_entry("petrosyan", "Inverse Langevin function, Petrosyan's approximant (2017)", Q.sp_il_petrosyan(),
             "L^-1(y) ~ 3y + (y^2/5) sin(7y/2) + y^3/(1 - y)",
             "R. Petrosyan, Rheologica Acta 56, 21 (2017); arXiv:1606.02519, eq. (1)",
             [pt("Eq. (1) shows less than 0.18 % relative error.", 0.18, own=True),
              bm(0.179, "Petrosyan (2017): 1.79 · 10^-1 %")], [None, 0.00001],
             "FOUND (arXiv version of the paper): 'Here, we propose a simple equation for the force-extension "
             "dependence Eq. (1) for the FJC model that has less than 0.18 % relative error'", T_IL,
             claim_text="less than 0.18% relative error (Petrosyan); 0.179% (Benitez-Montans)")
    il_entry("nguessong", "Inverse Langevin function, error-corrected Cohen approximant (Nguessong, Beda and "
             "Peyraut, 2014)", Q.sp_il_nguessong(),
             "L^-1(y) ~ y (3 - y^2)/(1 - y^2) - 0.488 y^3.243 + 3.311 y^4.789 (y - 0.76)(y - 1)",
             "A. N. Nguessong, T. Beda and F. Peyraut, Rheologica Acta 53, 585 (2014); formula as printed in the "
             "reference code of Benitez and Montans (arXiv:1806.08068)",
             [bm(0.0465, "Nguesson et al. (2014): 4.65 · 10^-2 %")], [0.000001],
             "NOT FOUND: the 2014 paper was not read; formula and figure as given by Benitez and Montans; no "
             "original author is said to be wrong", T_IL, claim_text="0.0465% (Benitez-Montans)")
    il_entry("jedynak-2017", "Inverse Langevin function, Jedynak's [9/2] approximant (2017)",
             Q.sp_il_rational(Q.SP_IL_JEDYNAK17),
             "L^-1(y) ~ y (3 - 1.00651 y^2 - 0.962251 y^4 + 1.47353 y^6 - 0.48953 y^8)/((1 - y)(1 + 1.01524 y))",
             "R. Jedynak, J. Non-Newtonian Fluid Mech. 249, 8 (2017)",
             [wk("Its maximum relative error is less than 0.076%.", 0.076),
              bm(0.0769, "Jedynak (2017): 7.69 · 10^-2 %")], [None, 0.000001],
             "NOT FOUND: Jedynak's paper was not read; tested as printed and quoted by the secondary sources "
             "named (Wikipedia and the Benitez-Montans code print the same coefficients); no original author is "
             "said to be wrong", T_IL,
             claim_text="less than 0.076% (Wikipedia); 0.0769% (Benitez-Montans)",
             notes="The coefficients are six-figure roundings; the figure 0.076% may belong to unrounded "
                   "coefficients.")
    il_entry("marchi-arruda", "Inverse Langevin function, error-minimised approximant (Marchi and Arruda, 2015)",
             Q.sp_il_marchi(),
             "L^-1(y) ~ y (3 - 0.631531 y - 0.578498 y^2)/((1 - y)(1 + 0.789957 y)) - 0.44692 y^4.294733 "
             "- 11.08867 y^11.60749 (y - 1.004823)(y - 1.022831)",
             "B. C. Marchi and E. M. Arruda, Rheologica Acta 54, 887 (2015); formula as printed in the reference "
             "code of Benitez and Montans (arXiv:1806.08068)",
             [bm(0.00437, "Marchi and Arruda (2015): 4.37 · 10^-3 %")], [0.0000001],
             "NOT FOUND: the 2015 paper was not read; formula and figure as given by Benitez and Montans; no "
             "original author is said to be wrong", T_IL, x0=1e-6, X=1e7, claim_text="0.00437% (Benitez-Montans)",
             notes="The coefficients are those of the secondary source's code listing (seven figures).")
    JED18 = ("R. Jedynak, Mathematics and Mechanics of Solids 24, 1 (2018); formula as printed in the table of "
             + WIKI)
    JED18_ORIG = ("NOT FOUND: Jedynak's 2018 paper was not read; coefficients and figure as printed in the "
                  "Wikipedia table (which may round both); no original author is said to be wrong")
    for key, coefs, formula, val, step in (
            ("jedynak-2018-r21", Q.SP_IL_R21, "R_2,1(y) = (-2 y^2 + 3 y)/(1 - y)", 13, 0.01),
            ("jedynak-2018-r31", Q.SP_IL_R31, "R_3,1(y) = (0.88 y^3 - 2.88 y^2 + 3 y)/(1 - y)", 0.95, 0.0001),
            ("jedynak-2018-r32", Q.SP_IL_R32,
             "R_3,2(y) = (1.1571 y^3 - 3.3533 y^2 + 3 y)/((1 - y)(1 - 0.1962 y))", 0.56, 0.0001),
            ("jedynak-2018-r51", Q.SP_IL_R51,
             "R_5,1(y) = (0.756 y^5 - 1.383 y^4 + 1.5733 y^3 - 2.9463 y^2 + 3 y)/(1 - y)", 0.16, 0.0001),
            ("jedynak-2018-r34", Q.SP_IL_R34,
             "R_3,4(y) = (2.14234 y^3 - 4.22785 y^2 + 3 y)/((1 - y)(0.71716 y^3 - 0.41103 y^2 - 0.39165 y + 1))",
             0.082, 0.00001)):
        il_entry(key, f"Inverse Langevin function, optimal rational approximant {formula.split('(')[0]} "
                 "(Jedynak, 2018)", Q.sp_il_rational(coefs), "L^-1(y) ~ " + formula, JED18,
                 [wk(f"Table 'Comparison of relative errors for the different optimal rational approximations': "
                     f"{formula.split('(')[0]}, maximum relative error {val} %", val)], [step], JED18_ORIG, T_IL,
                 claim_text=f"maximum relative error {val}% (Wikipedia table, after Jedynak 2018)")

    # R_3,1 with the coefficient before it was rounded to two decimals in the table read (a correction case)
    parts31 = Q.sp_il_rational((("3", "-2.8815", "0.8815"), ("1",)))
    r31 = run("jedynak-2018-r31 with the coefficient 0.8815 in place of the printed 0.88", Q.sp_il_exact,
              Q.sp_il_of_x(parts31), {"x": (1e-4, 1e5)}, logs=["x"], **TIGHT)
    s31, l31 = Q.sp_il_small_lemma(parts31, 1e-4), Q.sp_il_large_lemma(parts31, 1e5)
    for e in formulas:
        if e["id"] == "inverse-langevin-jedynak-2018-r31":
            e["corrected_variant"] = {
                "what": "R_3,1 with the coefficient 0.8815 (and so -2.8815) in place of the 0.88 (and -2.88) printed "
                        "in the table read; 0.8815 is the value at which this form's largest error is least, found "
                        "by the independent checker",
                "witness_lower_bound": r31["error_at_least"],
                "proven_upper_bound": max(r31["bound"], s31["bound"], l31["bound"]),
                "witness_point": r31["witness"], "status": "proven"}
            e["runs"] = e["runs"] + [r31]

    # =================================================================== 3. Debye heat-capacity function
    log("Debye function: Goetsch Pade fit")
    GO = ("R. J. Goetsch, V. K. Anand, A. Pandey and D. C. Johnston, 'Structural, thermal, magnetic and "
          "electronic transport properties of the LaNi2(Ge1-xPx)2 system', Phys. Rev. B 85, 054517 (2012); "
          "arXiv:1112.1864v2, eq. (13) and Table II")
    GO_URL = "https://arxiv.org/abs/1112.1864"
    go_formula = ("C_V/R ~ (N0 + N1 x + ... + N5 x^5)/(D0 + D1 x + ... + D8 x^8), x = Theta_D/T; N = ("
                  + ", ".join(Q.SP_GOETSCH_N) + "); D = (" + ", ".join(Q.SP_GOETSCH_D) + ")")
    go_exact = ("C_V/R = 9 x^-3 integral_0^x t^4 e^t/(e^t - 1)^2 dt = 3 [4 D_3(x) - 3x/(e^x - 1)], with the Debye "
                "integral in closed form by polylogarithms (Arb); on a wide ball by its end values (the function "
                "decreases with x)")
    go_prior = ("The authors plot the residual and the percent error of the fit (their Fig. 2(b), (c)) "
                "(MEASURED). Ours is a proof of a known figure.")
    go_orig = ("FOUND (arXiv version): 'The Padé approximant does not deviate from the normalized Debye function "
               "in Eq. (12) by more than 2 × 10^-4 at any T as seen in Fig. 2(b). By construction, the deviation "
               "goes to zero at both low and high T. The percent error in Fig. 2(c) has its maximum magnitude of "
               "0.3% at low T'")
    go_plain = ("A ratio of two polynomials that replaces the Debye integral when fitting measured heat "
                "capacities of solids over a wide temperature range.")
    X0_D = 0.01
    hi_t = Q.sp_goetsch_high_t_lemma(X0_D)
    st_hi = "1 - x^2/20 <= f_D(x) <= 1 and the fit minus 3 enclosed on [0, x0] (Q.sp_goetsch_high_t_lemma)"
    st_lo = ("3 f_D = (12 pi^4/5) x^-3 (1 - delta), 0 < delta <= delta(X), and the fit times x^3 enclosed in "
             "1/x on [0, 1/X] (Q.sp_goetsch_low_t_lemma)")

    XA = 300.0
    r = run("goetsch pade, absolute", None, None, {"x": (X0_D, XA)}, logs=["x"],
            error=Q.sp_abs_error(Q.sp_goetsch_pade(), Q.sp_debye_cn_exact))
    lo_t = Q.sp_goetsch_low_t_lemma(XA)
    lem = [{"range": hi_t["range"], "bound": hi_t["bound_abs"], "statement": st_hi},
           {"range": lo_t["range"], "bound": lo_t["bound_abs"], "statement": st_lo}]
    ts = two_sided(r, *[l["bound"] for l in lem], kind="absolute")
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    claims = [{"wording": "The Padé approximant does not deviate from the normalized Debye function in Eq. (12) "
               "by more than 2 × 10^-4 at any T", "source": "Goetsch, Anand, Pandey and Johnston (original, "
               "arXiv version)", "url": GO_URL, "claimed_error": 2e-4, "kind": "absolute"}]
    formulas.append({
        "id": "debye-heat-capacity-goetsch-pade-absolute", "area": AREA,
        "title": "Debye heat capacity, Pade fit (Goetsch, Anand, Pandey and Johnston, 2012): absolute deviation",
        "plain": go_plain, "formula": go_formula, "exact": go_exact, "citation": GO, "claims": claims,
        "original_wording": go_orig, "prior_error_analysis": go_prior,
        "stated_range": "any T (0 < T/Theta_D < infinity)",
        "proven_range": f"box prover on {X0_D:g} <= Theta_D/T <= {XA:g}; lemma for Theta_D/T <= {X0_D:g} (high "
                        f"T); lemma for Theta_D/T >= {XA:g} (low T)", **ts, "lemmas": lem, "runs": [r],
        "verdicts": verdicts_for(claims, [None], W, B, f"Theta_D/T = {r['witness']['x']:.4g} (T = "
                                 f"{1 / r['witness']['x']:.4g} Theta_D)", fmt=f4),
        "verdict": f"claim holds: |fit - C_V/R| is proven to be between {W:.4g} and {B:.4g} at every temperature",
        "claim_text": "deviation at most 2e-4 (in units of R) at any T (the authors)",
        "range_text": "all T", "spoiled_test": "test_sp_goetsch_two_sided_and_spoiled"})

    XR = 1e4
    r = run("goetsch pade, relative", Q.sp_debye_cn_exact, Q.sp_goetsch_pade(), {"x": (X0_D, XR)}, logs=["x"])
    lo_t = Q.sp_goetsch_low_t_lemma(XR)
    lem = [{"range": hi_t["range"], "bound": hi_t["bound_rel"], "statement": st_hi},
           {"range": lo_t["range"], "bound": lo_t["bound_rel"], "statement": st_lo}]
    ts = two_sided(r, *[l["bound"] for l in lem])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    claims = [{"wording": "The percent error in Fig. 2(c) has its maximum magnitude of 0.3% at low T",
               "source": "Goetsch, Anand, Pandey and Johnston (original, arXiv version)", "url": GO_URL,
               "claimed_error": 0.003, "kind": "relative"}]
    formulas.append({
        "id": "debye-heat-capacity-goetsch-pade-relative", "area": AREA,
        "title": "Debye heat capacity, Pade fit (Goetsch, Anand, Pandey and Johnston, 2012): relative error",
        "plain": go_plain, "formula": go_formula, "exact": go_exact, "citation": GO, "claims": claims,
        "original_wording": go_orig, "prior_error_analysis": go_prior,
        "stated_range": "any T (0 < T/Theta_D < infinity)",
        "proven_range": f"box prover on {X0_D:g} <= Theta_D/T <= {XR:g}; lemma for Theta_D/T <= {X0_D:g} (high "
                        f"T); lemma for Theta_D/T >= {XR:g} (low T)", **ts, "lemmas": lem, "runs": [r],
        "verdicts": verdicts_for(claims, [0.001], W, B, f"Theta_D/T = {r['witness']['x']:.4g} (T = "
                                 f"{1 / r['witness']['x']:.4g} Theta_D)"),
        "verdict": f"claim holds: the relative error is proven to be between {pct(W)} and {pct(B)} at every "
                   "temperature",
        "claim_text": "percent error at most 0.3%, at low T (the authors)",
        "range_text": "all T", "spoiled_test": "test_sp_goetsch_two_sided_and_spoiled",
        "notes": "The largest relative error sits near T = 0.013 Theta_D and is a property of the fit itself: "
                 "towards T = 0 it falls off like (N4/N5 - D7/D8) T/Theta_D = 0.478 T/Theta_D (the first-order "
                 "term of the fit's own low-temperature expansion)."})

    # =================================================================== skipped
    skipped += [
        {"formula": "Van Halen and Pulfrey 1985 short series for Fermi-Dirac integrals (and the 1986 erratum)",
         "why": "long coefficient tables; no readable source for them was found (the notes of Kim, Wang and "
                "Lundstrom refer to a script that is not printed)"},
        {"formula": "Simple form F_1/2 ~ 1/(e^-eta + 0.27) (Ehrenberg; Blakemore 1982)",
         "why": "the quoted accuracy wording was not found in a readable source (Blakemore's review is not "
                "open). MEASURED only (floating-point grid): 2.92% at eta = -0.1 for eta <= 1.3"},
        {"formula": "Nilsson 1978 empirical forms; Joyce 1978 simple form; Wong et al. 1994; Marshak / Abidi-Mohammad",
         "why": "no readable source printing the formulas with their coefficients was found"},
        {"formula": "Aymerich-Humet 1983 general formula at order j = -1/2",
         "why": "the enclosure used here needs the derivative F_(j-1) to be monotone, which F_(-3/2) is not; "
                "MEASURED only (floating-point grid): 1.10%"},
        {"formula": "Inverse Langevin: Warner 1972, Treloar 1975 series forms, Darabi and Itskov 2015, Bergstrom "
                    "1999 piecewise form",
         "why": "formula and accuracy figure were not found together in the readable sources used (the papers "
                "of Kroger 2015 and Jedynak 2017 that tabulate them were not read)"},
        {"formula": "Inverse Brillouin function (Takacs 2016; Kroger 2015)",
         "why": "the readable source (Wikipedia) gives no accuracy figure"},
        {"formula": "Debye T^3 law and the high-temperature expansion 1 - (1/20)(Theta/T)^2",
         "why": "no quantitative accuracy claim was found for the Debye function itself (textbook statements "
                "such as Kittel's Theta/50 are about real crystals). MEASURED only (mpmath): the T^3 law is "
                "2.8% high at T = Theta/10 and 0.71% high at Theta/12; 1 - x^2/20 is 0.18% low at T = Theta"},
        {"formula": "Planck-law approximations (Wien, Rayleigh-Jeans), blackbody fraction series, Einstein function",
         "why": "not covered here: the batch was filled by the three main families first"},
    ]
    return formulas, skipped


# ====================================================================================================================
# Section `friction`: Explicit approximations of the Colebrook pipe-friction equation
# ====================================================================================================================

def section_friction():
    """Explicit approximations of the Colebrook pipe friction factor (batch 4, area `friction`).
    PROVEN: every 'bound' (Arb ball arithmetic, nullius.certify.prove_ratio on closed boxes in ln Re and ln r, plus
    the strip 0 <= r <= 1e-6 swept in u = sqrt(r)) and every 'error_at_least' at its witness point.
    MEASURED: every figure quoted from the literature (grid or quasi-random sampling by its authors) and the signed
    extremes in the 'measured' fields here (a floating grid); they are never used as proofs."""
    import math
    import time
    formulas, skipped = [], []
    ctx.prec = 128
    t_start = time.time()
    CUT, U0 = "1e-6", 1e-3                                   # the strip r <= 1e-6 is swept in u = sqrt(r) <= 1e-3

    GENIC_URL = "https://simlab.mas.bg.ac.rs/_media/istrazivanje/fme/vol39/2/04_mjaric.pdf"
    GENIC = ("S. Genic, I. Arandjelovic, P. Kolendic, M. Jaric, N. Budimir and V. Genic, 'A Review of Explicit "
             "Approximations of Colebrook's Equation', FME Transactions 39(2), 67-71 (2011)")
    PB_URL = "https://arxiv.org/abs/2005.07021"
    PB = ("P. Praks and D. Brkic, 'Review of new flow friction equations: Constructing Colebrook's explicit "
          "correlations accurately', Rev. Int. Metodos Numer. Calc. Diseno Ing. 36(3), 41 (2020), arXiv:2005.07021")
    BP_URL = "https://arxiv.org/abs/1810.10273"
    BP = ("D. Brkic and P. Praks, 'Accurate and efficient explicit approximations of the Colebrook flow friction "
          "equation based on the Wright omega-function', Mathematics 7(1), 34 (2019), arXiv:1810.10273")
    WIKI_URL = "https://en.wikipedia.org/wiki/Darcy_friction_factor_formulae"
    EXACT37 = ("Colebrook's equation 1/sqrt(f) = -2 log10(r/3.7 + 2.51/(Re sqrt f)), r = eps/D, solved exactly with "
               "the Wright omega function: 1/sqrt(f) = -(2/ln 10) ln(c omega(a/c - ln c)), a = r/3.7, "
               "c = 2 (2.51)/(Re ln 10); enclosed on a box by its corner values (monotone in Re and in r) with "
               "closed-form derivatives (Q.fr_colebrook_x)")
    EXACT371 = EXACT37.replace("r/3.7 +", "r/3.71 +").replace("a = r/3.7,", "a = r/3.71,") + \
        "; the constant 3.71 is the one in the Colebrook equation as Praks and Brkic state it (their eq. (1))"
    EX37_X, EX371_X = Q.fr_colebrook_x("3.7"), Q.fr_colebrook_x("3.71")
    EX37, EX371 = Q.fr_f(EX37_X), Q.fr_f(EX371_X)

    def boxes(Relo, Rehi, rlo, rhi):
        lre = (Q.fr_log_lo(Relo), Q.fr_log_hi(Rehi))
        out = [("ln-ln box", {"lRe": lre, "lr": (Q.fr_log_lo(CUT if rlo == 0 else rlo), Q.fr_log_hi(rhi))})]
        if rlo == 0:
            out.append(("strip r <= 1e-6", {"lRe": lre, "u": (0.0, U0)}))
        return out

    def inside(w, Relo, Rehi, rlo, rhi):
        """The witness moved (by at most one rounding step) to a float point inside the stated range."""
        p = {"lRe": min(max(w["lRe"], Q.fr_log_hi(Relo)), Q.fr_log_lo(Rehi))}
        if "lr" in w:
            p["lr"] = min(max(w["lr"], Q.fr_log_hi(CUT if rlo == 0 else rlo)), Q.fr_log_lo(rhi))
        else:
            p["u"] = min(max(w["u"], 0.0), U0)
        return p

    def natural(w):
        """The witness in Re and eps/D for reading (rounded to 15 digits; the proven point is the one given by the
        coordinates lRe = ln Re and lr = ln r or u = sqrt(r), which are kept beside it)."""
        r15 = lambda v: float(f"{v:.15g}")
        return {"Re": r15(math.exp(w["lRe"])), "r": r15(math.exp(w["lr"])) if "lr" in w else w["u"] ** 2,
                **{k: v for k, v in w.items()}}

    def pc(c):
        """A fraction as a percentage in plain decimals (0.00000024 -> '0.000024')."""
        return ("%.9f" % (100 * c)).rstrip("0").rstrip(".")

    def audit(label, exact, approx, Relo, Rehi, rlo, rhi, claim=None, decimals=None, error=None, **kw):
        """Two-sided over the whole range: the piece that holds the worst point by certify_ratio (run), the other
        piece by a plain proof at the same bound (cover). To settle the verdict, a quoted figure that lies between
        the witness value and that bound is itself tried as the bound, and so is the largest value that still rounds
        to the quoted figure at its `decimals` (in percent). error: the relative error as one callable (then exact
        and approx are None). Returns (lead run, extra runs, all runs)."""
        bxs = boxes(Relo, Rehi, rlo, rhi)
        ranked = sorted(((C.worst_point(exact, approx, bx, error=error)[1], i) for i, (nm, bx) in enumerate(bxs)),
                        reverse=True)
        lead_nm, lead_bx = bxs[ranked[0][1]]
        rest = [bxs[i] for _, i in ranked[1:]]
        r = run(f"{label} [{lead_nm}]", exact, approx, lead_bx, [], error=error, **kw)
        w = inside(r["witness"], Relo, Rehi, rlo, rhi)
        r["witness"], r["error_at_least"] = w, C.error_at(exact, approx, w, error=error)
        r["witness_natural"] = natural(w)
        every = [r]
        targets = [] if claim is None else [claim]
        if claim is not None and decimals is not None:
            targets.append(claim + 0.4999 * 10.0 ** (-decimals - 2))
            targets.append(claim + 10.0 ** (-decimals - 2))
        for target in targets:
            if r["error_at_least"] <= target < r["bound"]:
                t = time.time()
                rc = C.prove_ratio(exact, approx, target, lead_bx, error=error, seconds=600)
                rc["label"] = f"{label} [{lead_nm}] at the bound {target:.8g} (to settle the verdict)"
                rc["wall_seconds"] = round(time.time() - t, 1)
                log(f"  {rc['label']}: proven={rc['proven']} ({rc['wall_seconds']} s)")
                if rc["proven"]:
                    rc["witness"], rc["error_at_least"], rc["witness_natural"] = w, r["error_at_least"], natural(w)
                    every.append(rc)
                    r = rc
                    break
        extra = [cover(f"{label} [{nm}]", exact, approx, r["bound"], bx, [], error=error,
                       **({"seconds": kw["seconds"]} if "seconds" in kw else {})) for nm, bx in rest]
        return r, extra, every + extra

    def measured(exact_x, approx_x, Relo, Rehi, rlo, rhi, n=48):
        """MEASURED (a floating grid, not a proof): the largest positive and negative f_approx/f_exact - 1."""
        hi, lo = -1.0, 1.0
        rs = [0.0] if rlo == 0 else []
        r0 = 1e-8 if rlo == 0 else float(rlo)
        rs += [math.exp(math.log(r0) + (math.log(float(rhi)) - math.log(r0)) * j / n) for j in range(n + 1)]
        for i in range(n + 1):
            Re = math.exp(math.log(float(Relo)) + (math.log(float(Rehi)) - math.log(float(Relo))) * i / n)
            for rr in rs:
                e = (Q.fr_float(exact_x, Re, rr) / Q.fr_float(approx_x, Re, rr)) ** 2 - 1
                hi, lo = max(hi, e), min(lo, e)
        return {"note": "MEASURED on a floating grid of %d x %d points (not a proof); the sign is that of "
                        "f_approx/f_exact - 1, the opposite of the (f_C - f_pred)/f_C of Genic et al." % (n + 1, len(rs)),
                "largest_positive_error_of_f": hi, "largest_negative_error_of_f": lo}

    def judge(claim, W, B, decimals):
        """The verdict word for a quoted maximal error `claim` (a fraction), by the one rule of the batch. Every
        figure judged in this section is a maximum that its authors measured on a grid or a sample of points."""
        return judge_rule(claim, W, B, 10.0 ** -(decimals + 2), measured=True)

    def where(r):
        p = r["witness_natural"]
        return f"Re = {p['Re']:.6g}, eps/D = {p['r']:.4g}"

    # ------------------------------------------------------------------ A. figures of Genic et al. 2011, Table 3
    log("Colebrook approximations against the figures of Genic et al. 2011 (Re 4000-1e8, eps/D 0-0.05)")
    G_RANGE = (4000, "1e8", 0, "0.05")
    G_RANGE_TXT = "Re 4000 to 1e8, eps/D 0 to 0.05 (the test range of Genic et al. 2011)"

    def genic_entry(fid, title, plain, formula, citation, eq, plus, minus, decimals, approx_x, spoiled,
                    orig_range, extra_claims=(), notes=None, **kw):
        claim = round(max(abs(plus), abs(minus)) / 100, 12)
        approx = Q.fr_f(approx_x)
        r, extra, runs = audit(title, EX37, approx, *G_RANGE, claim=claim, decimals=decimals, **kw)
        ts = two_sided(r, extra=extra)
        ts["witness_point"] = r["witness_natural"]
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        v = judge(claim, W, B, decimals)
        e = {
            "id": fid, "area": "friction", "title": title, "plain": plain, "formula": formula, "exact": EXACT37,
            "citation": citation,
            "claims": [
                {"wording": f"Table 3, equation ({eq}): maxRE+ = {plus} %, maxRE- = {minus} % (maximal positive "
                            "error max (f_C - f_pred)/f_C and maximal negative error of the friction factor against "
                            "Colebrook's equation)",
                 "source": GENIC + ", Table 3 (read; a MEASURED figure: a net of 10^6 nodes on a linear scale)",
                 "url": GENIC_URL, "claimed_error": claim, "kind": "relative"},
                {"wording": "we will use the range of Re = 4000 - 10^8 and eps = 0 - 0.05",
                 "source": GENIC + ", section 3 (read)", "url": GENIC_URL},
                *extra_claims],
            "original_wording": f"NOT FOUND: the original paper ({citation}) was not read; the formula is taken from "
                                f"Table 1 of Genic et al. 2011 (read; its own stated range there: {orig_range}) and "
                                "the error figure from their Table 3; tested as quoted by Genic et al.; no original "
                                "author is said to be wrong.",
            "prior_error_analysis": "Genic et al. 2011, Table 3 (URL above): maximal positive and negative relative "
                                    "errors of f MEASURED on a net of 10^6 nodes; ours is a proof of a known figure. "
                                    "Also Brkic, J. Pet. Sci. Eng. 77, 34-48 (2011) (not read) and Brkic and Praks "
                                    "2019, Table 2 (" + BP_URL + ", read), which tabulate maximal errors of the "
                                    "more accurate formulas against the Colebrook equation with 3.71.",
            "stated_range": G_RANGE_TXT,
            "proven_range": "Re in [4000, 1e8]: eps/D in [1e-6, 0.05] by the box prover in (ln Re, ln eps/D); "
                            "eps/D in [0, 1e-6] (the smooth pipe included) by the box prover in (ln Re, "
                            "sqrt(eps/D)). No lemma is needed: both boxes are closed and bounded.",
            **ts, "lemmas": [], "runs": runs,
            "verdicts": [{"claim": f"maximal relative error of f {max(abs(plus), abs(minus))}% on {G_RANGE_TXT} "
                                   "(Genic et al. 2011, Table 3)", "verdict": v,
                          "why": f"proven between {pct(W, 5)} and {pct(B, 5)}; the witness is at {where(r)}"}],
            "verdict": f"{v}: the measured {max(abs(plus), abs(minus))}% of Genic et al. against a proven "
                       f"{pct(W, 5)} to {pct(B, 5)}",
            "claim_text": f"max error of f {max(abs(plus), abs(minus))}% (Genic et al. 2011, measured)",
            "range_text": "Re 4000-1e8, eps/D 0-0.05",
            "spoiled_test": spoiled,
            "measured": measured(EX37_X, approx_x, *G_RANGE),
            "measured_against_colebrook_with_3.71": measured(EX371_X, approx_x, *G_RANGE),
        }
        if notes:
            e["notes"] = notes
        return e, r

    e, r = genic_entry(
        "colebrook-moody-1947", "Moody's explicit friction factor formula (Moody, 1947)",
        "The first explicit stand-in for the Colebrook friction factor of turbulent pipe flow; still printed in "
        "handbooks for quick hand estimates of pressure loss.",
        "f = 0.0055 [1 + (20000 eps/D + 10^6/Re)^(1/3)]",
        "L. F. Moody, 'An approximate formula for pipe friction factors', Transactions of the ASME 69, 1005-1006 "
        "(1947)", 4, 15.90, -12.532, 2, Q.fr_x(Q.fr_moody_f()), "test_fr_spoiled_coefficients_are_refused",
        "Re 4000 to 5e8, eps/D 0 to 0.01",
        notes="The test range of Genic et al. goes to eps/D = 0.05, beyond the eps/D <= 0.01 that their Table 1 "
              "gives as Moody's own range; the worst point is at the corner Re = 4000, eps/D = 0.05.")
    formulas.append(e)

    e, r = genic_entry(
        "colebrook-jain-1976", "Jain's explicit friction factor formula (Jain, 1976)",
        "A one-logarithm explicit formula for the Colebrook friction factor, used in hydraulics for pipe sizing.",
        "1/sqrt(f) = 1.14 - 2 log10(eps/D + 21.25/Re^0.9)",
        "A. K. Jain, 'Accurate explicit equation for friction factor', Journal of the Hydraulics Division ASCE "
        "102(5), 674-677 (1976)", 8, 0.790, -3.185, 3, Q.fr_jain_x(), "test_fr_spoiled_coefficients_are_refused",
        "Re 5000 to 1e7, eps/D 0.00004 to 0.05",
        notes="The Wikipedia table prints Jain's formula as -2 log10(eps/D/3.715 + (6.943/Re)^0.9), which is the same "
              "to four figures (10^0.57 = 3.7154, 21.25/3.7154 = 5.719, 6.943^0.9 = 5.720); the form of Genic et al. "
              "is the one tested.")
    formulas.append(e)

    e, r = genic_entry(
        "colebrook-chen-1979", "Chen's explicit friction factor formula (Chen, 1979)",
        "A two-logarithm explicit formula for the Colebrook friction factor, common in chemical-engineering "
        "software for pipe pressure drop.",
        "1/sqrt(f) = -2 log10[ eps/D/3.7065 - (5.0452/Re) log10( (eps/D)^1.1098/2.8257 + 5.8506/Re^0.8981 ) ]",
        "N. H. Chen, 'An explicit equation for friction factor in pipe', Industrial and Engineering Chemistry "
        "Fundamentals 18(3), 296-297 (1979)", 10, 0.316, -0.324, 3, Q.fr_chen_x(),
        "test_fr_spoiled_coefficients_are_refused", "Re 4000 to 4e8",
        notes="Brkic and Praks 2019, Table 2 (" + BP_URL + ", read) tabulate 0.36% for Chen's formula, against the "
              "Colebrook equation written with 3.71 (their sampling range is in a paper behind a paywall); MEASURED here "
              "against that equation on this range: 0.356% (not proven here, no verdict given). Against Colebrook's "
              "own 3.7 the proven worst error is the one in this entry.")
    formulas.append(e)

    e, r = genic_entry(
        "colebrook-zigrang-sylvester-1982", "Zigrang and Sylvester's explicit friction factor formula (1982)",
        "A three-logarithm explicit formula for the Colebrook friction factor; the review of Genic et al. names it "
        "the most accurate of those it compares.",
        "1/sqrt(f) = -2 log10[ a - (5.02/Re) log10( a - (5.02/Re) log10( a + 13/Re ) ) ], a = eps/D/3.7",
        "D. J. Zigrang and N. D. Sylvester, 'Explicit approximations to the solution of Colebrook's friction factor "
        "equation', AIChE Journal 28(3), 514-515 (1982)", 12, 0.114, -0.0496, 3, Q.fr_zigrang_x(),
        "test_fr_spoiled_coefficients_are_refused", "Re 4000 to 1e8, eps/D 0.00004 to 0.05",
        notes="Equation (12) as printed in Table 1 of Genic et al. has eps instead of eps/3.7 in the middle "
              "logarithm; so printed its error is MEASURED here at 3.2%, while the standard form (Wikipedia table) "
              "reproduces their 0.114%, so the standard form is the one tested. Their second figure (maxRE- = "
              "-0.0496%) is not reproduced: the largest overshoot MEASURED here is 0.0406% (at Re = 4000, eps/D "
              "about 0.0022). Brkic and Praks 2019, Table 2 (" + BP_URL + ") tabulate 0.14% for this formula (and "
              "the same 0.14% for Serghides, Buzzelli and Romeo et al.), against the Colebrook equation written "
              "with 3.71: MEASURED here against that equation the largest error is 0.125%, at Re = 1e8, eps/D = "
              "0.05, which is the gap between the two forms of the Colebrook equation, not an error of the formula.")
    formulas.append(e)

    e, r = genic_entry(
        "colebrook-manadilli-1997", "Manadilli's explicit friction factor formula (Manadilli, 1997)",
        "A one-logarithm explicit formula for the Colebrook friction factor, used in process-engineering "
        "calculations.",
        "1/sqrt(f) = -2 log10(eps/D/3.70 + 95/Re^0.983 - 96.82/Re)",
        "G. Manadilli, 'Replace implicit equations with signomial functions', Chemical Engineering 104(8), 129-132 "
        "(1997)", 15, 0.00404, -2.729, 3, Q.fr_manadilli_x(), "test_fr_spoiled_coefficients_are_refused",
        "Re 4000 to 1e8, eps/D 0 to 0.05")
    formulas.append(e)

    e, r = genic_entry(
        "colebrook-romeo-royo-monzon-2002", "Romeo, Royo and Monzon's explicit friction factor formula (2002)",
        "A three-logarithm explicit formula for the Colebrook friction factor, one of the accurate forms used in "
        "pipe-network software.",
        "1/sqrt(f) = -2 log10{ r/3.7065 - (5.0272/Re) log10[ r/3.827 - (4.567/Re) log10( (r/7.7918)^0.9924 + "
        "(5.3326/(208.815 + Re))^0.9345 ) ] }, r = eps/D",
        "E. Romeo, C. Royo and A. Monzon, 'Improved explicit equations for estimation of the friction factor in "
        "rough and smooth pipes', Chemical Engineering Journal 86(3), 369-374 (2002)", 16, 0.0815, -0.146, 3,
        Q.fr_romeo_x(), "test_fr_spoiled_coefficients_are_refused", "Re 3000 to 1.5e8, eps/D 0 to 0.05",
        notes="Coefficients as printed in the appendix of Brkic and Praks 2019 (A.7): 4.567, 7.7918, 208.815. Genic "
              "et al. print the last two rounded (7.79, 208.82); the Wikipedia table prints 4.657 in place of 4.567, "
              "with which the worst error MEASURED here is 0.082% instead of 0.146%, so 4.567 is the reading that "
              "reproduces the published figure. Brkic and Praks 2019, Table 2 tabulate 0.14% for this formula; "
              "the worst point here is at the smooth-pipe end (eps/D near 0), where the choice of 3.7 or 3.71 in the "
              "Colebrook equation plays no part.")
    formulas.append(e)

    e, r = genic_entry(
        "colebrook-fang-2011", "Fang, Xu and Zhou's explicit friction factor formula (2011)",
        "A one-logarithm explicit formula for the Colebrook friction factor, proposed for thermal-hydraulic codes.",
        "f = 1.613 [ln(0.234 (eps/D)^1.1007 - 60.525/Re^1.1105 + 56.291/Re^1.0712)]^-2",
        "X. Fang, Y. Xu and Z. Zhou, 'New correlations of single-phase friction factor for turbulent pipe flow and "
        "evaluation of existing single-phase friction factor correlations', Nuclear Engineering and Design 241(3), "
        "897-902 (2011)", 17, 0.441, -0.491, 3, Q.fr_x(Q.fr_fang_f()), "test_fr_spoiled_coefficients_are_refused",
        "Re 3000 to 1e8, eps/D 0 to 0.05",
        notes="Brkic and Praks 2019, Table 2 (" + BP_URL + ", read) tabulate 0.62% for this formula, against the "
              "Colebrook equation written with 3.71; MEASURED here against that equation on this range: 0.600% (not "
              "proven here, no verdict given).")
    formulas.append(e)

    BRKIC_CIT = ("D. Brkic, 'An explicit approximation of Colebrook's equation for fluid flow friction factor', "
                 "Petroleum Science and Technology 29(15), 1596-1602 (2011); also D. Brkic, 'Review of explicit "
                 "approximations to the Colebrook relation for flow friction', Journal of Petroleum Science and "
                 "Engineering 77(1), 34-48 (2011)")
    e, r = genic_entry(
        "colebrook-brkic-2011-a", "Brkic's Lambert-W based friction factor formula, the form with 2.18 beta/Re (2011)",
        "An explicit formula for the Colebrook friction factor built on an approximation of the Lambert W function; "
        "it is the 'Brkic solution' of the Wikipedia article on friction factor formulae.",
        "1/sqrt(f) = -2 log10(2.18 beta/Re + eps/D/3.71), beta = ln{ Re / [1.816 ln(1.1 Re / ln(1 + 1.1 Re))] }",
        BRKIC_CIT, 19, 0.124, -2.856, 3, Q.fr_brkic_a_x(), "test_fr_spoiled_coefficients_are_refused",
        "not specified",
        extra_claims=[{"wording": "The equation was found to match the Colebrook-White equation within 3.15%.",
                       "source": "Wikipedia, 'Darcy friction factor formulae', section 'Brkic solution' (secondary; "
                                 "no range given)", "url": WIKI_URL, "claimed_error": 0.0315, "kind": "relative"}])
    e["verdicts"].append({"claim": "within 3.15% (Wikipedia; no range given)", "verdict": "claim holds",
                          "why": f"on Re 4000 to 1e8, eps/D 0 to 0.05 the error of f is proven at most "
                                 f"{pct(e['proven_upper_bound'], 5)}"})
    formulas.append(e)

    e, r = genic_entry(
        "colebrook-brkic-2011-b", "Brkic's Lambert-W based friction factor formula, the form with 10^(-0.4343 beta) "
        "(2011)",
        "The second of Brkic's two explicit formulas for the Colebrook friction factor built on an approximation of "
        "the Lambert W function.",
        "1/sqrt(f) = -2 log10(10^(-0.4343 beta) + eps/D/3.71), beta = ln{ Re / [1.816 ln(1.1 Re / ln(1 + 1.1 Re))] }",
        BRKIC_CIT, 18, 3.374, -1.655, 3, Q.fr_brkic_b_x(), "test_fr_spoiled_coefficients_are_refused",
        "not specified")
    formulas.append(e)

    # Round 1980: the printed figure of Genic et al. is not a property of the formula; a proven error is supplied.
    approx_x = Q.fr_round_x()
    r, extra, runs = audit("Round 1980", EX37, Q.fr_f(approx_x), *G_RANGE)
    ts = two_sided(r, extra=extra)
    ts["witness_point"] = r["witness_natural"]
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    ROUND_CIT = ("G. F. Round, 'An explicit approximation for the friction factor-Reynolds number relation for rough "
                 "and smooth pipes', Canadian Journal of Chemical Engineering 58(1), 122-123 (1980)")
    formulas.append({
        "id": "colebrook-round-1980", "area": "friction",
        "title": "Round's explicit friction factor formula (Round, 1980)",
        "plain": "A very short one-logarithm formula for the Colebrook friction factor, quoted in handbooks and "
                 "review tables.",
        "formula": "1/sqrt(f) = 1.8 log10[Re/(0.135 Re eps/D + 6.5)] = -1.8 log10(0.135 eps/D + 6.5/Re)",
        "exact": EXACT37, "citation": ROUND_CIT,
        "claims": [{"wording": "Table 3, equation (11): meanRe = 90.21 %, maxRE+ = 94.45 %, maxRE- = 0 %; "
                               "'Equation (11) is the worst one among the cited equations.'",
                    "source": GENIC + ", Table 3 and section 3 (read; a MEASURED figure)", "url": GENIC_URL,
                    "claimed_error": 0.9445, "kind": "relative"},
                   {"wording": "we will use the range of Re = 4000 - 10^8 and eps = 0 - 0.05",
                    "source": GENIC + ", section 3 (read)", "url": GENIC_URL}],
        "original_wording": f"NOT FOUND: the original paper ({ROUND_CIT}) was not read; the formula is taken from "
                            "Table 1 of Genic et al. 2011 (read; f = [-1.8 log10(0.135 eps + 6.5/Re)]^-2, own range "
                            "Re 4000 to 4e8, eps/D 0 to 0.05), which is the same expression as in the Wikipedia "
                            "table; tested as printed there; no original author is said to be wrong.",
        "prior_error_analysis": "Genic et al. 2011, Table 3 (URL above) print a mean error of 90.21% and a maximal "
                                "error of 94.45% for this formula; the formula as printed in their own Table 1 does "
                                "not have errors of that size (proven here), so those two figures are not a "
                                "property of the printed formula. Brkic, J. Pet. Sci. Eng. 77, 34-48 (2011) (not "
                                "read) also tabulates this formula.",
        "stated_range": G_RANGE_TXT,
        "proven_range": "Re in [4000, 1e8]: eps/D in [1e-6, 0.05] by the box prover in (ln Re, ln eps/D); eps/D in "
                        "[0, 1e-6] by the box prover in (ln Re, sqrt(eps/D)).",
        **ts, "lemmas": [], "runs": runs,
        "verdicts": [{"claim": "maximal relative error of f 94.45%, mean 90.21% (Genic et al. 2011, Table 3)",
                      "verdict": "proven error supplied: the printed 94.45% and 90.21% are far above the true error "
                                 "of the formula as printed",
                      "why": f"the error of f is proven at most {pct(B, 5)} everywhere on the range (and at least "
                             f"{pct(W, 5)} at {where(r)}), so neither a maximum of 94.45% nor a mean of 90.21% is "
                             "possible"}],
        "verdict": f"proven error supplied: {pct(W, 5)} to {pct(B, 5)}; the 94.45% printed by Genic et al. is a "
                   "correction case",
        "claim_text": "max error of f 94.45% (Genic et al. 2011, measured)",
        "range_text": "Re 4000-1e8, eps/D 0-0.05",
        "spoiled_test": "test_fr_spoiled_coefficients_are_refused",
        "measured": measured(EX37_X, approx_x, *G_RANGE),
    })

    # ------------------------------------------------------------------ B. Serghides 1984: proven point values only
    log("Serghides 1984: proven values at a point (no whole-range ceiling)")
    sx = Q.fr_serghides_x()
    S_BOX = {"lRe": (Q.fr_log_hi(2500), Q.fr_log_lo("1e8")), "lr": (Q.fr_log_hi("0.00004"), Q.fr_log_lo("0.05"))}
    s_pt, s_f = C.worst_point(EX37, Q.fr_f(sx), S_BOX)
    s_x = C.error_at(EX37_X, sx, s_pt)
    log(f"  Serghides at {natural(s_pt)}: error of f >= {s_f:.6g}, error of 1/sqrt(f) >= {s_x:.6g} (both PROVEN there)")
    skipped.append({
        "formula": "Serghides 1984, three-logarithm form: A = -2 log10(r/3.7 + 12/Re), B = -2 log10(r/3.7 + 2.51 A/Re), "
                   "C = -2 log10(r/3.7 + 2.51 B/Re), 1/sqrt(f) = A - (B - A)^2/(C - 2B + A)",
        "why": "a whole-range ceiling is not covered here: the error is near 2e-5 and the formula has no one-variable "
               "core like the Praks-Brkic formulas, so a ceiling within 1% of the witness needs far more boxes than "
               "one script allows. "
               f"PROVEN at one point inside the quoted test range (Re 2500 to 1e8, eps/D 0.00004 to 0.05): at "
               f"Re = {math.exp(s_pt['lRe']):.6g}, eps/D = {math.exp(s_pt['lr']):.4g} the relative error of f is at "
               f"least {pct(s_f, 5)} and that of 1/sqrt(f) at least {pct(s_x, 5)}. So the 'within 0.0023%' quoted by "
               "Wikipedia for Serghides's 70-point test set is "
               + ("exceeded" if s_f > 0.000023 else "not exceeded") + " on that range if read as an error of f (by "
               f"{100 * (s_f / 0.000023 - 1):.1f}%), and is consistent with this point if read as an error of "
               "1/sqrt(f). The printed quotient is 0/0 on the curve 2.51 A = 12 inside the range; the module "
               "evaluates its continuous extension (Q.fr_serghides_x, tested).",
        "proven_point": {"Re": math.exp(s_pt["lRe"]), "r": math.exp(s_pt["lr"]), **s_pt,
                         "error_of_f_at_least": s_f, "error_of_inv_sqrt_f_at_least": s_x},
        "claim": {"wording": "The equation was found to match the Colebrook-White equation within 0.0023% for a test "
                             "set with a 70-point matrix consisting of ten relative roughness values (in the range "
                             "0.00004 to 0.05) by seven Reynolds numbers (2500 to 10^8).",
                  "source": "Wikipedia, 'Darcy friction factor formulae', section 'Serghides's solution' (secondary; "
                            "the original, Chemical Engineering 91(5), 63-64 (1984), was not read)", "url": WIKI_URL},
    })

    # ------------------------------------------------------------------ C. Praks and Brkic (Wright omega based)
    log("Praks and Brkic 2020 / Brkic and Praks 2019 (Re 4000-1e8, eps/D 0-0.05, Colebrook with 3.71)")
    P_RANGE = (4000, "1e8", 0, "0.05")
    P_RANGE_TXT = "Re 4000 to 1e8, eps/D 0 to 0.05"
    PB_DOMAIN = {"wording": "Reynolds number Re is between 4000 and 10^8, while the roughness of inner pipe surface "
                            "eps is from 0 to 0.05",
                 "source": PB + ", section 3.1.1 (read)", "url": PB_URL}
    PB_DEF = ("FOUND (arXiv:2005.07021, read): the error is defined there as delta% = (f - f_i)/f x 100%, 'the "
              "maximal relative error of the approximated Darcy flow friction factor', against their eq. (1)/(2), "
              "the Colebrook equation written with eps/3.71, and was checked by the authors on 8 million "
              "quasi-random points.")

    def pb_entry(fid, eq, title, formula, kind, coefs, claims, main_claim, decimals, spoiled, also37=False,
                 notes=None, extra_verdicts=()):
        approx_x = Q.fr_pb_x(kind, coefs)
        r, extra, runs = audit(title, None, None, *P_RANGE, claim=main_claim, decimals=decimals,
                               error=Q.fr_pb_err_f(kind, coefs, "3.71"))
        ts = two_sided(r, extra=extra)
        ts["witness_point"] = r["witness_natural"]
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        v = judge(main_claim, W, B, decimals)
        verdicts = [{"claim": f"maximal relative error of f {pc(main_claim)}% (Praks and Brkic 2020, eq. ({eq}); "
                              "against the Colebrook equation with 3.71)", "verdict": v,
                     "why": f"proven between {pct(W, 5)} and {pct(B, 5)}; the witness is at {where(r)}"}]
        for cl, dec, txt in extra_verdicts:
            verdicts.append({"claim": txt, "verdict": judge(cl, W, B, dec),
                             "why": f"proven between {pct(W, 5)} and {pct(B, 5)}; the witness is at {where(r)}"})
        e = {
            "id": fid, "area": "friction", "title": title,
            "plain": "A two-logarithm explicit formula for the Colebrook friction factor, built on an approximation "
                     "of the Wright omega function; proposed for fast pipe-network codes.",
            "formula": formula, "exact": EXACT371, "citation": PB + "; " + BP,
            "claims": [*claims, PB_DOMAIN],
            "original_wording": PB_DEF,
            "prior_error_analysis": "The authors' own MEASURED figure (8 million quasi-random points, arXiv:2005.07021"
                                    "); none found by anyone else; ours is a proof of a known figure.",
            "stated_range": P_RANGE_TXT + " (as the authors state the domain of the Colebrook equation)",
            "proven_range": "Re in [4000, 1e8]: eps/D in [1e-6, 0.05] by the box prover in (ln Re, ln eps/D); eps/D "
                            "in [0, 1e-6] (the smooth pipe included) by the box prover in (ln Re, sqrt(eps/D)). The "
                            "error is given to the prover as one callable (Q.fr_pb_err_f) whose derivative "
                            "enclosures rest on the lemma below.",
            **ts,
            "lemmas": [{"range": "every box of the proof", "bound": B,
                        "statement": "x_a/x_e - 1 = al + (1 + al) N/G with G = omega(X) - P = x_e ln 10/2 and "
                                     "N = db + D0(X') - e/(1 + omega(xi)), D0 = Y - (omega - x); D0 and D0' are "
                                     "enclosed on an interval by a Taylor model of order 10 with the Lagrange "
                                     "remainder (Arb power series of Y; the n-th derivative of omega is "
                                     "omega q_n(omega)/(1 + omega)^(2n-1) with an integer polynomial q_n), and the "
                                     "partial derivatives follow by the chain rule (Q.fr_pb_err_f, "
                                     "Q.fr_d0_model, Q.fr_omega_q, Q.fr_omega_coeff_bound)"}],
            "runs": runs, "verdicts": verdicts,
            "verdict": f"{v}: quoted {pc(main_claim)}%, proven {pct(W, 5)} to {pct(B, 5)} (against the Colebrook "
                       "equation with 3.71, as the authors define it)",
            "claim_text": f"max error of f {pc(main_claim)}% (Praks and Brkic 2020, eq. ({eq}))",
            "range_text": "Re 4000-1e8, eps/D 0-0.05",
            "spoiled_test": spoiled,
            "measured": measured(EX371_X, approx_x, *P_RANGE),
        }
        if also37:
            r37, extra37, runs37 = audit(title + ", against Colebrook with 3.7", None, None, *P_RANGE,
                                         error=Q.fr_pb_err_f(kind, coefs, "3.7"))
            W37, B37 = r37["error_at_least"], max([r37["bound"], *[q["bound"] for q in extra37]])
            e["runs"] = runs + runs37
            e["second_reading"] = {"reference": "Colebrook's equation with 3.7 (as Colebrook printed it and as the "
                                                "Wikipedia article states it)",
                                   "proven_upper_bound": B37, "witness_lower_bound": W37,
                                   "witness_point": r37["witness_natural"]}
            e["verdicts"].append({
                "claim": f"'found to match the Colebrook-White equation within {pc(main_claim)}%' (Wikipedia), "
                         "read against the Colebrook equation as that article states it, with 3.7",
                "verdict": judge(main_claim, W37, B37, decimals),
                "why": f"against the equation with 3.7 the error of f is proven between {pct(W37, 5)} and "
                       f"{pct(B37, 5)} (witness at {where(r37)}); the formula was built for the equation with 3.71"})
            e["verdict"] += (f"; against Colebrook's equation with 3.7 (the Wikipedia form) the error is "
                             f"{pct(W37, 5)} to {pct(B37, 5)}")
        if notes:
            e["notes"] = notes
        return e

    WIKI26 = {"wording": "The equation was found to match the Colebrook-White equation within 0.0497%.",
              "source": "Wikipedia, 'Darcy friction factor formulae', section 'Brkic-Praks solution' (secondary; its "
                        "own Colebrook equation is written with 3.7)", "url": WIKI_URL, "claimed_error": 0.000497,
              "kind": "relative"}
    WIKI29 = {"wording": "The equation was found to match the Colebrook-White equation within 0.0012%.",
              "source": "Wikipedia, 'Darcy friction factor formulae', section 'Praks-Brkic solution' (secondary; its "
                        "own Colebrook equation is written with 3.7)", "url": WIKI_URL, "claimed_error": 0.000012,
              "kind": "relative"}
    ABX = "A = Re eps/D/%s, B = ln Re - %s, x = A + B, C = ln x"

    formulas.append(pb_entry(
        "colebrook-brkic-praks-eq26", 26,
        "Brkic and Praks's Wright-omega friction factor formula (2019; eq. (26) of Praks and Brkic 2020)",
        "1/sqrt(f) = 0.8686 [B - C + 1.038 C/(0.332 + x)], " + ABX % ("8.0884", "0.7794"),
        "26", Q.FR_PB26,
        [{"wording": "They are with the relative error of up to {delta%}max = 0.0497%, 0.0105%, and 0.00337%, "
                     "respectively", "source": PB + ", section 3.2.2, on eqs. (26)-(28) (read)", "url": PB_URL,
          "claimed_error": 0.000497, "kind": "relative"}, WIKI26],
        0.000497, 4, "test_fr_spoiled_coefficients_are_refused", also37=True,
        notes="The same figure 0.0497% is quoted in the paper for eq. (17), the approximation of omega(x) - x with "
              "unrounded constants; eq. (26) uses the rounded constants 0.8686, 0.7794 and 8.0884. The arXiv version "
              "of Brkic and Praks 2019 prints this formula with A = Re eps/8.0878 and B = ln Re - 0.779397488 and "
              "quotes 0.045%; the constants of Praks and Brkic 2020 eq. (26), which are also those of the Wikipedia "
              "article, are the ones tested."))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq27", 27,
        "Praks and Brkic's Wright-omega friction factor formula, eq. (27) (2020)",
        "1/sqrt(f) = 0.8686 [B - C + 1.0119 C/x + (C - 2.3849)/x^2], " + ABX % ("8.0884", "0.7794"),
        "27", Q.FR_PB27,
        [{"wording": "They are with the relative error of up to {delta%}max = 0.0497%, 0.0105%, and 0.00337%, "
                     "respectively", "source": PB + ", section 3.2.2, on eqs. (26)-(28) (read)", "url": PB_URL,
          "claimed_error": 0.000105, "kind": "relative"}],
        0.000105, 4, "test_fr_spoiled_coefficients_are_refused"))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq28", 28,
        "Praks and Brkic's Wright-omega friction factor formula, eq. (28) (2020)",
        "1/sqrt(f) = 0.8686 [B - C + C/(x - 0.5564 C + 1.207)], " + ABX % ("8.0884", "0.7794"),
        "28", Q.FR_PB28,
        [{"wording": "They are with the relative error of up to {delta%}max = 0.0497%, 0.0105%, and 0.00337%, "
                     "respectively", "source": PB + ", section 3.2.2, on eqs. (26)-(28) (read)", "url": PB_URL,
          "claimed_error": 0.0000337, "kind": "relative"}],
        0.0000337, 5, "test_fr_spoiled_coefficients_are_refused",
        notes="The rounded factor 0.8686 (for 2/ln 10 = 0.868589) alone shifts f by 0.0025%, which is why the "
              "formula with the printed constants does not reach the 0.00229% that the paper quotes for the "
              "underlying approximation of omega(x) - x (eq. (19))."))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq29", 29,
        "Praks and Brkic's Wright-omega friction factor formula with optimised constants, eq. (29) (2020)",
        "1/sqrt(f) = 0.8685972 [B - C + C/(x - 0.5588 C + 1.2079)], " + ABX % ("8.0897", "0.779626"),
        "28", Q.FR_PB29,
        [{"wording": "our novel Eq. (29) with the relative error of no more than 0.0012%",
          "source": PB + ", section 3.2.2 (read); the abstract says the maximal relative error 'is limited to "
                    "0.0012%'", "url": PB_URL, "claimed_error": 0.000012, "kind": "relative"}, WIKI29],
        0.000012, 4, "test_fr_spoiled_coefficients_are_refused", also37=True))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq22", 22,
        "Praks and Brkic's Wright-omega friction factor formula, eq. (22) (2020)",
        "1/sqrt(f) = 0.8686 [B - C + C/x + 0.00056], " + ABX % ("8.0878", "0.7794"),
        "22", Q.FR_PB22,
        [{"wording": "Comparing Eq. (22) with the maximal relative error of 0.129% and Eq. (21) with 0.153%",
          "source": PB + ", section 3.2.1 (read)", "url": PB_URL, "claimed_error": 0.00129, "kind": "relative"},
         {"wording": "They are with the relative error of up to {delta%}max = 0.1266%, 0.0691% and 0.00527%, "
                     "respectively", "source": PB + ", section 3.2.1, on eqs. (22)-(24) (read)", "url": PB_URL,
          "claimed_error": 0.001266, "kind": "relative"}],
        0.00129, 3, "test_fr_spoiled_coefficients_are_refused",
        notes="The paper gives two figures for eq. (22), 0.129% and 0.1266%. MEASURED here: the largest overshoot "
              "of f is 0.1290% and the largest undershoot 0.1266% (see 'measured'), so the two figures are read as "
              "the two signs of the error and the verdict is given on the larger one."))

    formulas.append(pb_entry(
        "colebrook-brkic-praks-eq21", 21,
        "Brkic and Praks's first Wright-omega friction factor formula (2019; eq. (21) of Praks and Brkic 2020)",
        "1/sqrt(f) = 0.8686 [B - C + C/x], " + ABX % ("8.0878", "0.7794"),
        "22", Q.FR_PB21,
        [{"wording": "if y = s1, Eq. (8), the relative error is up to 0.153%",
          "source": PB + ", section 3.2.1, on eq. (21) (read); Table 1 pairs eq. (8) with eq. (21) at 0.153%",
          "url": PB_URL, "claimed_error": 0.00153, "kind": "relative"}],
        0.00153, 3, "test_fr_spoiled_coefficients_are_refused",
        notes="Brkic and Praks 2019 (arXiv:1810.10273, eq. (3)) print this formula with B = ln Re - 0.779397488 and "
              "say the Colebrook equation is then 'in balance with the relative error of no more than 0.13%'; the "
              "2020 review gives 0.153% for the form tested here, and the proven worst error agrees with the 2020 "
              "figure."))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq23", 23,
        "Praks and Brkic's Wright-omega friction factor formula, eq. (23) (2020)",
        "1/sqrt(f) = 0.8686 [B - C + C/x + C (C - 2)/(2 x^2) - 0.0014], " + ABX % ("8.0878", "0.7794"),
        "23", Q.FR_PB23,
        [{"wording": "They are with the relative error of up to {delta%}max = 0.1266%, 0.0691% and 0.00527%, "
                     "respectively", "source": PB + ", section 3.2.1, on eqs. (22)-(24) (read); also Table 1",
          "url": PB_URL, "claimed_error": 0.000691, "kind": "relative"}],
        0.000691, 4, "test_fr_spoiled_coefficients_are_refused"))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq24", 24,
        "Praks and Brkic's Wright-omega friction factor formula, eq. (24) (2020)",
        "1/sqrt(f) = 0.8686 [B - C + C/x + C (C - 2)/(2 x^2) + C (2 C^2 - 9 C + 6)/(6 x^3) - 0.000093], "
        + ABX % ("8.0878", "0.7794"),
        "24", Q.FR_PB24,
        [{"wording": "They are with the relative error of up to {delta%}max = 0.1266%, 0.0691% and 0.00527%, "
                     "respectively", "source": PB + ", section 3.2.1, on eqs. (22)-(24) (read); also Table 1",
          "url": PB_URL, "claimed_error": 0.0000527, "kind": "relative"}],
        0.0000527, 5, "test_fr_spoiled_coefficients_are_refused"))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq25", 25,
        "Praks and Brkic's Wright-omega friction factor formula with a corrective function, eq. (25) (2020)",
        "1/sqrt(f) = 0.86858896 [B - C + C/x + xi], xi = [0.3896 C (C - 1) - 0.9873]/[0.8421 x^2 + 0.01274 x C^4 + x "
        "+ 5.882], " + ABX % ("8.0884", "0.779397"),
        "25", Q.FR_PB25,
        [{"wording": "Eq. (25), which is based on Eq. (22), brings the relative error of up to 0.000391%",
          "source": PB + ", section 3.2.1 (read); also Table 1", "url": PB_URL, "claimed_error": 0.00000391,
          "kind": "relative"}],
        0.00000391, 6, "test_fr_spoiled_coefficients_are_refused",
        notes="In eq. (25) the bracket is printed with a different Greek letter than the xi defined on the next "
              "line; it is read as that xi (the text says eq. (25) uses the error function xi of eq. (16))."))

    formulas.append(pb_entry(
        "colebrook-praks-brkic-eq30", 30,
        "Praks and Brkic's most accurate Wright-omega friction factor formula, eq. (30) (2020)",
        "1/sqrt(f) = 0.868589 [B + Y - xi1], Y = -C + C/(x - 0.5564 C + 1.207), xi1 = [x Y^2 + 3.0636 x Y + 18.58]/"
        "[19.5 (Y^2 x^2 + x^3) + 169.9 Y^2 + 1260 x + 18178], " + ABX % ("8.088387", "0.7793975"),
        "30", Q.FR_PB30,
        [{"wording": "the maximal relative error of Eq. 30 is only 0.000024%",
          "source": PB + ", section 3.2.2 (read); the abstract says 'for a little bit more complex variant is limited "
                    "to 0.000024%'; also Table 1", "url": PB_URL, "claimed_error": 0.00000024, "kind": "relative"}],
        0.00000024, 6, "test_fr_spoiled_coefficients_are_refused",
        notes="Tested exactly as printed in arXiv:2005.07021 (eq. (30), and the same xi1 in eq. (20)). As printed, "
              "the corrective function xi1 is about 1.03 to 1.28 times the gap Y - (omega(x) - x) that it is meant "
              "to close (MEASURED at x = 7.51 to 619), so the formula overshoots; with the unrounded constants of "
              "eq. (2) the same Y - xi1 gives a MEASURED worst error of 0.00040%. The printed constants of xi1 may "
              "therefore differ from the ones the authors computed with; the journal version (Rev. Int. Metodos "
              "Numer. Calc. Diseno Ing. 36(3), 41) was not compared."))
    formulas[-1]["verdicts"][0]["why"] += (
        "; this is the formula exactly as printed in the arXiv version, whose printed constants may differ from the "
        "ones the authors computed with (the journal version was not compared)")

    # ---- corrected-constant variants (correction cases): each proven with the same machinery
    by_id = {e["id"]: e for e in formulas}

    def variant(eid, label, kind, coefs, what, seconds=900):
        """The worst error of a one-change variant of a printed formula, proven two-sided if the proof settles
        within the time allowed; otherwise nothing is recorded (the editorial data then marks the checker's
        figure 'computed, not proven')."""
        try:
            rv, extra_v, runs_v = audit(label, None, None, *P_RANGE, error=Q.fr_pb_err_f(kind, coefs, "3.71"),
                                        seconds=seconds)
        except SystemExit as exc:
            log(f"  {label}: not settled ({exc}); recorded as not proven")
            return
        Wv, Bv = rv["error_at_least"], max([rv["bound"], *[q["bound"] for q in extra_v]])
        by_id[eid]["corrected_variant"] = {"what": what, "witness_lower_bound": Wv, "proven_upper_bound": Bv,
                                           "witness_point": rv["witness_natural"], "status": "proven"}
        by_id[eid]["runs"] = by_id[eid]["runs"] + runs_v

    variant("colebrook-praks-brkic-eq27", "eq. (27) with A = Re eps/8.0878", "27",
            ("0.8686", "0.7794", "8.0878", "1.0119", "2.3849"),
            "A = Re eps/8.0878 (the constant of Brkic and Praks 2019, eq. (6), and of eqs. (21)-(24) of the 2020 "
            "review) in place of the 8.0884 printed for eq. (27) in the 2020 review; nothing else changed")
    variant("colebrook-praks-brkic-eq28", "eq. (28) with A = Re eps/8.0878", "28",
            ("0.8686", "0.7794", "8.0878", "0.5564", "1.207"),
            "A = Re eps/8.0878 (the constant of eqs. (21)-(24)) in place of the printed 8.0884; nothing else "
            "changed")
    variant("colebrook-praks-brkic-eq30", "eq. (30) with 169.9 x^2 in place of 169.9 Y^2", "30x", Q.FR_PB30,
            "169.9 x^2 in place of the printed 169.9 Y^2 in the denominator of xi1; nothing else changed",
            seconds=600)

    # ------------------------------------------------------------------ candidates left out
    skipped += [
        {"formula": "Swamee-Jain 1976 and Haaland 1983", "why": "already proven in batch 1; not repeated"},
        {"formula": "Churchill 1973",
         "why": "two secondary sources print different formulas (Wikipedia: (7/Re)^0.9 with 3.71; Genic et al.: "
                "7/Re^0.9 with 3.7), and the figures of Genic et al. for it (maxima 0 and -0.00121% beside a mean of "
                "0.0818%) contradict each other, so there is no checkable claim"},
        {"formula": "Churchill 1977 (all flow regimes)",
         "why": "a full-range formula blending laminar, transitional and turbulent flow: its claim is not about the "
                "Colebrook equation, and no accuracy figure with a range was found"},
        {"formula": "Wood 1966",
         "why": "the only figure found (100% in Genic et al.) arises at eps/D = 0, outside the formula's own range "
                "eps/D >= 1e-5, where it returns f = 0; no figure for its own range was found in a source that could "
                "be read"},
        {"formula": "Eck 1973, Sonnad-Goudar 2006, Avci-Karagoz 2009",
         "why": "not covered here: no accuracy figure with a stated range was found in a source open to reading "
                "(Brkic's 2011 review in J. Pet. Sci. Eng. is behind a paywall)"},
        {"formula": "Barr 1981, Buzzelli 2008, Vatankhah-Kouchakzadeh 2008, Papaevangelou et al. 2010, Vatankhah "
                    "2018, Serghides's two-logarithm form",
         "why": "not covered here: the only figures found are those of Brkic and Praks 2019, Table 2 (0.27%, 0.14%, "
                "0.15%, 0.82%, 0.0028%, 0.35%), 'according to criterions set by Brkic', whose sampling range is in a "
                "paper behind a paywall; MEASURED here on Re 4000-1e8, eps/D 0-0.05 several of them come out "
                "differently (Barr 0.53%, Serghides two-logarithm 0.45% at the smooth-pipe corner Re = 1e8), so the "
                "range those claims refer to has to be read first"},
        {"formula": "Goudar-Sonnad 2008",
         "why": "not covered here: its quoted accuracy is near 1e-10 percent, and a box proof at that level needs "
                "far more boxes than the time allowed for one script"},
        {"formula": "Altshul 1952, Tsal 1989, Zigrang-Sylvester two-logarithm form, Niazkar 2019, Alashkar 2012, "
                    "Tkachenko-Mileikovskyi 2020, Cheng 2008, Bellos et al. 2018",
         "why": "not covered here (Tsal is piecewise; Cheng and Bellos are full-range blends; for the others no "
                "figure with a stated range was read)"},
    ]
    log(f"friction section: {len(formulas)} entries in {time.time() - t_start:.0f} s")
    return formulas, skipped


# ====================================================================================================================
# Section `flow`: Compressible flow, infiltration and open-channel hydraulics
# ====================================================================================================================

def section_flow():
    formulas, skipped = [], []

    def tight(label, exact, approx, bound, box, logs=(), **kw):
        """One more proof at a stated bound (a quoted figure that lies between the witness and the first bound)."""
        r = C.prove_ratio(exact, approx, bound, box, log=logs, seconds=900, **kw)
        r["label"] = label
        log(f"  {label}: proven={r['proven']} bound={bound} boxes={r.get('boxes')} ({r.get('seconds')} s)")
        return r

    def lower(ts, r_tight, *lemmas, kind="relative"):
        """Replace the ceiling by a tighter proven one (the box proof r_tight and the same lemma bounds)."""
        if r_tight.get("proven"):
            B = max([r_tight["bound"], *lemmas])
            if B < ts["proven_upper_bound"]:
                ts["proven_upper_bound"], ts["box_bound"] = B, r_tight["bound"]
                if kind == "relative":
                    ts["proven_upper_bound_pct"] = pct(B)
                else:
                    ts["proven_upper_bound_text"] = f"{B:.4g}"
        return ts

    def at(point, logs=(), **kw):
        """A proven lower bound of the error at one point."""
        return C.error_at(kw.pop("exact", None), kw.pop("approx", None), point, log=logs, **kw)

    def pdn(x, d=4):
        """A percentage rounded DOWN to d significant figures (for 'at least' figures; pct rounds to nearest)."""
        v = 100 * x
        q = 10 ** (d - 1 - int(f"{v:e}".split("e")[1]))
        return f"{int(v * q) / q:.{d}g}%"

    def ga_t(F):
        """The dimensionless time t = F - ln(1 + F) of a witness point (for the text only)."""
        return F - float((1 + arb(repr(F))).log().mid())

    # ======================================================================== 1. low-Mach (incompressible) rules
    log("== incompressible treatment of a perfect gas (gamma = 1.4)")
    GAMMA_TXT = "perfect gas, gamma = 1.4 (air), isentropic flow"
    boxM = {"M": (0, 0.3)}
    r_ex = run("density: rho0/rho - 1, 0 <= M <= 0.3", None, None, boxM, error=Q.fl_density_excess())
    r_dr = run("density: 1 - rho/rho0, 0 <= M <= 0.3", None, None, boxM, error=Q.fl_density_drop())
    ts = two_sided(r_ex)
    assert ts["proven_upper_bound"] < 0.05 and r_dr["bound"] < 0.05
    formulas.append({
        "id": "flow-incompressible-density-mach-03",
        "area": "flow",
        "title": "Treating air as incompressible below Mach 0.3: the density change (textbook rule)",
        "plain": "The rule every fluid-mechanics course teaches: below Mach 0.3 a gas flow may be treated as "
                 "incompressible because its density changes by no more than about 5%. Used to decide when "
                 "Bernoulli's equation and incompressible solvers are allowed.",
        "formula": "rho = rho0 (constant density), for 0 <= M <= 0.3",
        "exact": "rho0/rho = (1 + (gamma-1) M^2/2)^(1/(gamma-1)), " + GAMMA_TXT + "; the error is the explicit "
                 "function rho0/rho - 1 (and, second reading, 1 - rho/rho0), enclosed directly in ball arithmetic",
        "citation": "textbook rule of compressible-flow courses (no single original author; no textbook was read "
                    "here); wording tested as on Wikipedia, 'Compressible flow'",
        "claims": [{"wording": "flows are usually treated as being incompressible when the Mach number (the ratio of "
                               "the speed of the flow to the speed of sound) is smaller than 0.3 (since the density "
                               "change due to velocity is about 5% in that case)",
                    "source": "Wikipedia, 'Compressible flow' (secondary; read 2026-12-14)",
                    "url": "https://en.wikipedia.org/wiki/Compressible_flow", "claimed_error": 0.05,
                    "kind": "relative"}],
        "original_wording": "FOUND as worded on Wikipedia (a secondary source; the rule is textbook lore with no "
                            "single original author, and no gamma is stated there: gamma = 1.4 is assumed here)",
        "prior_error_analysis": "The figure is the tabulated isentropic density ratio at M = 0.3 (rho/rho0 = 0.9564 "
                                "in any compressible-flow table), so this is a proof of a known figure.",
        "stated_range": "Mach number below 0.3",
        "proven_range": "0 <= M <= 0.3 by the box prover (no lemma needed: the error function is regular at M = 0)",
        **ts,
        "lemmas": [],
        "runs": [r_ex, r_dr],
        "results": {"rho0/rho - 1 (relative to the local density)": {"witness_lower_bound": r_ex["error_at_least"],
                                                                      "proven_upper_bound": r_ex["bound"]},
                    "1 - rho/rho0 (relative to the stagnation density)": {
                        "witness_lower_bound": r_dr["error_at_least"], "proven_upper_bound": r_dr["bound"]}},
        "verdicts": [{"claim": "density change about 5% below Mach 0.3 (Wikipedia)", "verdict": "claim holds",
                      "why": f"the density change is largest at M = 0.3: proven between "
                             f"{pdn(r_ex['error_at_least'])} and {pct(r_ex['bound'])} of the local density "
                             f"(between {pdn(r_dr['error_at_least'])} and {pct(r_dr['bound'])} of the stagnation "
                             "density); both readings are below 5%"}],
        "verdict": "claim holds: at most 4.56% (4.36% of the stagnation density) for gamma = 1.4",
        "claim_text": "density change about 5% below Mach 0.3 (Wikipedia; textbook rule)",
        "range_text": "0 <= M <= 0.3, gamma = 1.4",
        "spoiled_test": "test_fl_density_bound_two_sided_and_spoiled_gamma_refused",
        "notes": "One input (M) at fixed gamma = 1.4; for another gamma the figure changes slightly.",
    })

    lem = Q.fl_cp_small_lemma(1e-3)
    boxP = {"M": (1e-3, 0.3)}
    vel = Q.fl_pitot_velocity_error()
    r_v = run("pitot: velocity error sqrt(Cp) - 1, M <= 0.3", None, None, boxP, error=vel)
    r_p = run("pitot: pressure error Cp - 1, M <= 0.3", None, None, boxP, error=Q.fl_pitot_pressure_error())
    c_282 = cover("pitot: velocity error <= 1% for M <= 0.282", None, None, 0.01, {"M": (1e-3, 0.282)}, error=vel)
    w_283 = at({"M": 0.283}, error=vel)
    assert w_283 > 0.01 and lem["velocity"] < 0.01
    ts = two_sided(r_v, lem["velocity"])
    assert 0.01 < ts["witness_lower_bound"] < 0.015
    formulas.append({
        "id": "flow-pitot-incompressible-mach-03",
        "area": "flow",
        "title": "Reading a pitot tube with Bernoulli's incompressible formula up to Mach 0.3",
        "plain": "A pitot tube measures stagnation minus static pressure; the simple formula V = sqrt(2 dp/rho) "
                 "ignores compressibility. Used for low-speed airspeed and wind-tunnel measurements.",
        "formula": "V = sqrt(2 (p0 - p)/rho) (i.e. p0 - p = rho V^2/2), for 0 < M <= 0.3",
        "exact": "(p0 - p)/(rho V^2/2) = Cp(M) = (2/(gamma M^2)) [(1 + (gamma-1) M^2/2)^(gamma/(gamma-1)) - 1], "
                 + GAMMA_TXT + "; velocity error V_formula/V - 1 = sqrt(Cp) - 1, pressure error Cp - 1; explicit "
                 "functions enclosed directly",
        "citation": "textbook rule; worked example 'comp_24' of the Purdue course ME 30800 (C. Wassgren)",
        "claims": [{"wording": "Plotting the error as a function of upstream Mach number (for air, gamma = 1.4) "
                               "shows that, if we consider <1% error acceptable, the incompressibility assumption "
                               "is valid for Ma < ~0.3. [error e = (V_isentropic - V_incompressible)/V_isentropic]",
                    "source": "Purdue University ME 30800 worked example comp_24 (course material; read)",
                    "url": "https://engineering.purdue.edu/~wassgren/teaching/ME30800/Examples/comp_24.pdf",
                    "claimed_error": 0.01, "kind": "relative"}],
        "original_wording": "FOUND (the worked example was read; the threshold is written there with an "
                            "'approximately' sign)",
        "prior_error_analysis": "The same worked example plots the error against Mach number (no table of values); "
                                "this is a proof of a known figure.",
        "stated_range": "Mach number up to about 0.3",
        "proven_range": "0.001 <= M <= 0.3 by the box prover; 0 < M <= 0.001 by fl_cp_small_lemma (Taylor's theorem "
                        "with the Lagrange remainder)",
        **ts,
        "lemmas": [{"range": lem["range"], "bound": lem["velocity"],
                    "statement": "0 < Cp - 1 <= [(b-1) a/2] M0^2 (1 + a M0^2)^(b-2), a = (gamma-1)/2, b = "
                                 "gamma/(gamma-1), from Taylor's theorem with the Lagrange remainder; then 0 < "
                                 "sqrt(Cp) - 1 <= sqrt(1 + d) - 1 (fl_cp_small_lemma)"}],
        "runs": [r_v, r_p, c_282],
        "results": {"velocity error, 0 < M <= 0.3": {"witness_lower_bound": r_v["error_at_least"],
                                                     "proven_upper_bound": ts["proven_upper_bound"]},
                    "pressure error Cp - 1, 0 < M <= 0.3": {"witness_lower_bound": r_p["error_at_least"],
                                                            "proven_upper_bound": max(r_p["bound"],
                                                                                      lem["cp_minus_1"])},
                    "velocity error, 0 < M <= 0.282": {"proven_upper_bound": 0.01},
                    "velocity error at M = 0.283": {"witness_lower_bound": w_283}},
        "verdicts": [{"claim": "velocity error below 1% for Mach up to about 0.3 (Purdue worked example)",
                      "verdict": "holds only to rounding",
                      "why": f"at M = 0.3 the velocity error is proven between {pdn(r_v['error_at_least'])} and "
                             f"{pct(ts['proven_upper_bound'])}, which is 1% at the one figure quoted; the strict 1% "
                             "level is proven to hold for M <= 0.282 and proven to be exceeded at M = 0.283 "
                             f"(at least {pdn(w_283)})"},
                     {"claim": "size of the pressure error of p0 - p = rho V^2/2 up to Mach 0.3 (no figure quoted)",
                      "verdict": "proven error supplied",
                      "why": f"Cp - 1 proven between {pdn(r_p['error_at_least'])} and "
                             f"{pct(max(r_p['bound'], lem['cp_minus_1']))} at M = 0.3"}],
        "verdict": "holds only to rounding: 1.13% at M = 0.3; strictly below 1% only up to M = 0.282",
        "claim_text": "velocity error < 1% for Ma up to about 0.3 (Purdue ME 30800 example)",
        "range_text": "0 < M <= 0.3, gamma = 1.4",
        "spoiled_test": "test_fl_pitot_bound_two_sided_and_spoiled_gamma_refused",
    })

    log("== series of the pitot pressure coefficient (gamma = 7/5)")
    boxS = {"M": (1e-3, 1)}
    series = {}
    for terms in (3, 2, 1):
        coefs = Q.FL_IMPACT_SERIES[:terms]
        ls = Q.fl_cp_small_lemma(1e-3, coefs=coefs)
        rs = run(f"series with {terms} term(s) after the 1, M <= 1", Q.fl_pitot_cp(), Q.fl_cp_series(coefs), boxS,
                 ["M"], prec=192)
        series[terms] = (rs, ls, two_sided(rs, ls["series"]))
    rs, ls, ts = series[3]
    formulas.append({
        "id": "flow-impact-pressure-series",
        "area": "flow",
        "title": "Series for impact pressure in terms of Mach number: q_c = q (1 + M^2/4 + M^4/40 + M^6/1600)",
        "plain": "The compressibility correction to dynamic pressure used in airspeed calibration: how much the "
                 "pressure a pitot tube feels exceeds rho V^2/2.",
        "formula": "q_c/q = 1 + M^2/4 + M^4/40 + M^6/1600 (the four terms printed; also the truncations after "
                   "M^4/40 and after M^2/4)",
        "exact": "q_c/q = (2/(gamma M^2)) [(1 + (gamma-1) M^2/2)^(gamma/(gamma-1)) - 1], gamma = 7/5 (the series is "
                 "the binomial expansion for this gamma), enclosed directly",
        "citation": "standard expansion of the isentropic pitot relation; as printed on Wikipedia, 'Impact pressure'",
        "claims": [{"wording": "q_c = q (1 + M^2/4 + M^4/40 + M^6/1600 + ...)",
                    "source": "Wikipedia, 'Impact pressure' (secondary; read 2026-12-14); no accuracy figure is given",
                    "url": "https://en.wikipedia.org/wiki/Impact_pressure", "kind": "relative"}],
        "original_wording": "FOUND as printed on Wikipedia (gamma = 1.4 stated there); the series is classical and "
                            "carries no accuracy statement",
        "prior_error_analysis": "none found as a stated maximum error; the first omitted term of the series, "
                                "-M^8/80000 (1.25e-5 at M = 1), gives the scale, and the proven figure is below it",
        "stated_range": "subsonic flow (the isentropic pitot relation applies for M <= 1)",
        "proven_range": "0.001 <= M <= 1 by the box prover (192-bit); 0 < M <= 0.001 by fl_cp_small_lemma",
        **ts,
        "lemmas": [{"range": ls["range"], "bound": ls["series"],
                    "statement": "both the exact Cp and the truncated series lie in [1, 1 + d'] with d' = max(d, "
                                 "S(M0) - 1), d the Lagrange-remainder bound of Cp - 1, so |S/Cp - 1| <= d' "
                                 "(fl_cp_small_lemma)"}],
        "runs": [series[3][0], series[2][0], series[1][0]],
        "results": {f"{n + 1} terms": {"witness_lower_bound": series[n][2]["witness_lower_bound"],
                                       "proven_upper_bound": series[n][2]["proven_upper_bound"],
                                       "witness_point": series[n][2]["witness_point"]} for n in (3, 2, 1)},
        "verdicts": [{"claim": "the four printed terms, 0 < M <= 1 (no figure quoted)",
                      "verdict": "proven error supplied",
                      "why": f"relative error proven between {ts['witness_lower_bound']:.4g} and "
                             f"{ts['proven_upper_bound']:.4g}, largest at M = 1"},
                     {"claim": "three terms (through M^4/40), 0 < M <= 1", "verdict": "proven error supplied",
                      "why": f"between {pdn(series[2][2]['witness_lower_bound'])} and "
                             f"{pct(series[2][2]['proven_upper_bound'])}, largest at M = 1"},
                     {"claim": "two terms (1 + M^2/4), 0 < M <= 1", "verdict": "proven error supplied",
                      "why": f"between {pdn(series[1][2]['witness_lower_bound'])} and "
                             f"{pct(series[1][2]['proven_upper_bound'])}, largest at M = 1"}],
        "verdict": "proven error supplied: 9.3e-6 for the four printed terms at M = 1; 0.048% for three; 2.0% for two",
        "claim_text": "series printed without an accuracy figure (Wikipedia, 'Impact pressure')",
        "range_text": "0 < M <= 1, gamma = 7/5",
        "spoiled_test": "test_fl_series_bound_two_sided_and_spoiled_coefficient_refused",
    })

    # ======================================================================== 2. Hall's inverse Prandtl-Meyer
    log("== Hall 1975, inverse Prandtl-Meyer function (gamma = 7/5)")
    boxH = {"b": (1e-3, 1e6)}
    sm, lg = Q.fl_hall_small_lemma(1e-3), Q.fl_hall_large_lemma(1e6)
    hall = Q.fl_hall()
    r_h = run("Hall: M_hall/M - 1, beta in [1e-3, 1e6]", Q.fl_pm_mach, hall, boxH, ["b"])
    c_h1 = cover("Hall: <= 0.05% for beta <= 8.5", Q.fl_pm_mach, hall, 5e-4, {"b": (1e-3, 8.5)}, ["b"])
    c_h2 = cover("Hall: <= 0.05% for beta >= 18", Q.fl_pm_mach, hall, 5e-4, {"b": (18, 1e6)}, ["b"])
    ts = two_sided(r_h, sm["bound"], lg["bound"])
    assert 5e-4 < ts["witness_lower_bound"] < 5.5e-4 and max(sm["bound"], lg["bound"]) < 5e-4
    M_w = (1 + r_h["witness"]["b"] ** 2) ** 0.5
    HALL_FORMULA = ("M = (1 + 1.3604 y + 0.0962 y^2 - 0.5127 y^3)/(1 - 0.6722 y - 0.3278 y^2), y = (nu/nu_max)^(2/3), "
                    "nu_max = (pi/2)(sqrt(6) - 1) (Hall's Eq. 16, gamma = 7/5)")
    HALL_EXACT = ("the Prandtl-Meyer relation nu(M) = sqrt(6) atan(beta/sqrt(6)) - atan(beta), beta = sqrt(M^2 - 1), "
                  "gamma = 7/5: nu increases from 0 to nu_max, so the inverse is tested as hall(nu(M)) against M "
                  "with beta as the input; nu is enclosed by its end values (monotone)")
    HALL_CIT = ("I. M. Hall, 'Inversion of the Prandtl-Meyer relation', The Aeronautical Journal 79(777), 417-418 "
                "(September 1975), doi:10.1017/S0001924000035892")
    HALL_URL = "https://doi.org/10.1017/S0001924000035892"
    HALL_WORDING = ("This expression gives M with an error of less than 0.05% over the whole range which corresponds "
                    "to an uncertainty in nu of less than 0.015 degrees.")
    HALL_LEMMAS = lambda key: [
        {"range": sm["range"], "bound": sm[key],
         "statement": "nu is increasing, so y <= y0; on [0, y0] interval arithmetic gives 1 <= M_hall <= Mh, and the "
                      "exact M lies in [1, sqrt(1 + b0^2)] (fl_hall_small_lemma)"},
        {"range": lg["range"], "bound": lg[key],
         "statement": "with t = nu_max - nu: bounds of M t from x - x^3/3 <= atan x <= x, and of M_hall t from the "
                      "binomial series of (1 - s)^(2/3) and the exact factorisation 1 + D y + E y^2 = (1 - y)(1 - E y) "
                      "(1 + D + E = 0 for the printed coefficients) (fl_hall_large_lemma)"}]
    formulas.append({
        "id": "flow-hall-inverse-prandtl-meyer",
        "area": "flow",
        "title": "Hall's rational formula for the Mach number from the Prandtl-Meyer angle (1975)",
        "plain": "Supersonic nozzle and expansion-fan calculations need the Mach number that corresponds to a given "
                 "turning angle; the exact relation cannot be inverted in closed form, and Hall's formula is the "
                 "standard explicit substitute in method-of-characteristics codes.",
        "formula": HALL_FORMULA,
        "exact": HALL_EXACT,
        "citation": HALL_CIT,
        "claims": [{"wording": HALL_WORDING, "source": "Hall 1975, p. 418 (original; read)", "url": HALL_URL,
                    "claimed_error": 5e-4, "kind": "relative"},
                   {"wording": "A simple rational fraction is derived which gives the Mach number with an error of "
                               "less than 0.05 per cent for a given value of the Prandtl-Meyer function.",
                    "source": "Hall 1975, Summary (original; read)", "url": HALL_URL, "claimed_error": 5e-4,
                    "kind": "relative"}],
        "original_wording": "FOUND (the two-page note was read; coefficients from its Eq. 16; the same digits are in "
                            "a MATLAB File Exchange implementation that cites it)",
        "prior_error_analysis": "none found beyond Hall's own statement",
        "stated_range": "'the whole range of M from 1 to oo', gamma = 7/5",
        "proven_range": "beta = sqrt(M^2 - 1) in [0.001, 1e6] by the box prover; 0 < beta <= 0.001 by "
                        "fl_hall_small_lemma; beta >= 1e6 by fl_hall_large_lemma: every M > 1",
        **ts,
        "witness_mach": M_w,
        "lemmas": HALL_LEMMAS("bound"),
        "runs": [r_h, c_h1, c_h2],
        "results": {"all M > 1": {"witness_lower_bound": ts["witness_lower_bound"],
                                  "proven_upper_bound": ts["proven_upper_bound"]},
                    "M <= 8.558 (beta <= 8.5)": {"proven_upper_bound": max(5e-4, sm["bound"])},
                    "M >= 18.03 (beta >= 18)": {"proven_upper_bound": max(5e-4, lg["bound"])}},
        "verdicts": [{"claim": "error in M less than 0.05% over the whole range (Hall 1975)",
                      "verdict": "slightly too optimistic",
                      "why": f"proven between {pdn(ts['witness_lower_bound'])} and {pct(ts['proven_upper_bound'])} "
                             f"(at M = {M_w:.2f}): about 9% above the stated 'less than 0.05%' (it is 0.05% at the "
                             "one figure quoted). Proven within 0.05% for M <= 8.558 and for M >= 18.03"}],
        "verdict": "slightly too optimistic: 0.054% near M = 12; within 0.05% for M <= 8.56 and M >= 18.0",
        "claim_text": "error in M less than 0.05% over the whole range (Hall 1975, original)",
        "range_text": "every M > 1, gamma = 7/5",
        "spoiled_test": "test_fl_hall_bound_two_sided_and_spoiled_coefficient_refused",
        "measured": {"MEASURED (floating-point root finding, not a proof)":
                     "the error in M crosses 0.05% at M = 8.637 and M = 17.953"},
    })

    ang = Q.fl_hall_angle_error_deg()
    r_a = run("Hall: nu(M_hall) - nu(M) in degrees", None, None, boxH, ["b"], error=ang)
    c_a1 = cover("Hall: angle <= 0.015 deg for beta <= 6.4", None, None, 0.015, {"b": (1e-3, 6.4)}, ["b"], error=ang)
    c_a2 = cover("Hall: angle <= 0.015 deg for beta >= 9.4", None, None, 0.015, {"b": (9.4, 1e6)}, ["b"], error=ang)
    ts = two_sided(r_a, sm["bound_deg"], lg["bound_deg"], kind="absolute")
    assert 0.0155 < ts["witness_lower_bound"] < 0.016 and max(sm["bound_deg"], lg["bound_deg"]) < 0.015
    M_a = (1 + r_a["witness"]["b"] ** 2) ** 0.5
    formulas.append({
        "id": "flow-hall-inverse-prandtl-meyer-angle",
        "area": "flow",
        "title": "Hall's formula (1975): the equivalent error in the Prandtl-Meyer angle",
        "plain": "The same formula, judged by how far the turning angle of the returned Mach number is from the "
                 "angle that was asked for (in degrees).",
        "formula": HALL_FORMULA,
        "exact": HALL_EXACT + "; error = nu(M_hall) - nu(M) in degrees (absolute)",
        "citation": HALL_CIT,
        "claims": [{"wording": HALL_WORDING, "source": "Hall 1975, p. 418 (original; read)", "url": HALL_URL,
                    "claimed_error": 0.015, "kind": "absolute"}],
        "original_wording": "FOUND (as above)",
        "prior_error_analysis": "none found beyond Hall's own statement",
        "stated_range": "'the whole range of M from 1 to oo', gamma = 7/5",
        "proven_range": "beta in [0.001, 1e6] by the box prover; the two ends by fl_hall_small_lemma and "
                        "fl_hall_large_lemma (both angles lie within a proven small distance of 0, respectively of "
                        "nu_max)",
        **ts,
        "witness_mach": M_a,
        "lemmas": HALL_LEMMAS("bound_deg"),
        "runs": [r_a, c_a1, c_a2],
        "results": {"all M > 1 (degrees)": {"witness_lower_bound": ts["witness_lower_bound"],
                                            "proven_upper_bound": ts["proven_upper_bound"]},
                    "M <= 6.478 (beta <= 6.4)": {"proven_upper_bound": 0.015},
                    "M >= 9.453 (beta >= 9.4)": {"proven_upper_bound": 0.015}},
        "verdicts": [{"claim": "uncertainty in nu of less than 0.015 degrees (Hall 1975)",
                      "verdict": "slightly too optimistic",
                      "why": f"proven between {int(ts['witness_lower_bound'] * 1e6) / 1e6:.6f} and "
                             f"{ts['proven_upper_bound']:.5f} "
                             f"degrees (at M = {M_a:.2f}): about 5% above the figure. Proven within 0.015 degrees "
                             "for M <= 6.478 and for M >= 9.453"}],
        "verdict": "slightly too optimistic: 0.0157 degrees near M = 7.7 against 'less than 0.015 degrees'",
        "claim_text": "uncertainty in nu less than 0.015 degrees (Hall 1975, original)",
        "range_text": "every M > 1, gamma = 7/5",
        "spoiled_test": "test_fl_hall_angle_bound_two_sided_and_spoiled_coefficient_refused",
    })

    # ======================================================================== 3. Green-Ampt infiltration
    log("== explicit approximations of Green-Ampt infiltration")
    GA_EXACT = ("dimensionless Green-Ampt infiltration: t = F - ln(1 + F) (F = cumulative infiltration/(suction "
                "head x moisture deficit), t = K time/(same)), whose solution is F = -1 - W_-1(-exp(-1 - t)). The "
                "Green-Ampt model is taken as the definition; F -> t is an increasing bijection of (0, oo), so the "
                "approximation is tested as approx(t(F)) against F with F as the input (t enclosed by its end values)")
    boxF = {"F": (1e-6, 1e8)}
    ls_, ll_ = Q.fl_ga_small_lemma("li", 1e-6), Q.fl_ga_large_lemma("li", 1e8)
    r_li = run("Li et al. 1976: F in [1e-6, 1e8]", Q.fl_ga_exact, Q.fl_ga_li(), boxF, ["F"])
    ts = two_sided(r_li, ls_["bound"], ll_["bound"])
    assert ts["proven_upper_bound"] < 0.08
    F_w = r_li["witness"]["F"]
    formulas.append({
        "id": "flow-green-ampt-li-quadratic",
        "area": "flow",
        "title": "Explicit (quadratic) solution of the Green-Ampt infiltration equation (Li, Stevens and Simons, 1976)",
        "plain": "How much rain soaks into soil over time: the Green-Ampt equation gives it only implicitly, and "
                 "this explicit form is used in runoff and irrigation models.",
        "formula": "F = [t + sqrt(t^2 + 8 t)]/2 (dimensionless; the positive root of F^2 - t F - 2 t = 0, from "
                   "ln(1 + F) ~ 2F/(2 + F))",
        "exact": GA_EXACT,
        "citation": "R.-M. Li, M. A. Stevens and D. B. Simons, 'Solutions to Green-Ampt infiltration equation', "
                    "J. Irrig. Drain. Div. ASCE 102(2), 239-248 (1976)",
        "claims": [{"wording": "The maximum error resulting from applying this simple explicit solution is 8%.",
                    "source": "Li, Stevens and Simons 1976, abstract (original; the abstract was read through the "
                              "OpenAlex index of the ASCE record)",
                    "url": "https://ascelibrary.org/doi/10.1061/JRCEA4.0001092",
                    "claimed_error": 0.08, "kind": "relative"},
                   {"wording": "the maximum error for the quadratic approximation is about 8%",
                    "source": "Stone, Hawkins and Shirley 1994, abstract (secondary, about Li et al.'s form; read "
                              "through the OpenAlex index)",
                    "url": "https://ascelibrary.org/doi/10.1061/(ASCE)0733-9437(1994)120:1(128)",
                    "claimed_error": 0.08, "kind": "relative"}],
        "original_wording": "FOUND for the accuracy sentence (abstract: 'The explicit solution is an approximation "
                            "obtained by employing a power series expansion of the logarithmic term. The maximum "
                            "error resulting from applying this simple explicit solution is 8%.'). NOT FOUND for the "
                            "formula: the body of the 1976 paper was not read; the form tested is the positive root "
                            "of the quadratic that this expansion gives (ln(1 + F) ~ 2F/(2 + F)), the 'quadratic "
                            "approximation' named by Stone et al. 1994. It reproduces the quoted 8%. No original "
                            "author is said to be wrong.",
        "prior_error_analysis": "Stone et al. 1994 quote the same figure (about 8%); S. Ali et al., 'Green-Ampt "
                                "approximations: a comprehensive analysis', J. Hydrol. 535, 340-355 (2016) compare "
                                "nine explicit approximations numerically. A proof of a known figure.",
        "stated_range": "all times (no range is given in the abstract)",
        "proven_range": "F in [1e-6, 1e8] by the box prover; 0 < F <= 1e-6 by fl_ga_small_lemma; F >= 1e8 by "
                        "fl_ga_large_lemma: every t > 0",
        **ts,
        "witness_time": ga_t(F_w),
        "lemmas": [{"range": ls_["range"], "bound": ls_["bound"],
                    "statement": "F^2 (1/2 - F/3) <= t <= F^2/2 (alternating series) and the formula increases "
                                 "with t, so sqrt(1 - 2 F0/3) <= approx/F <= [F0/2 + sqrt(F0^2/4 + 4)]/2 "
                                 "(fl_ga_small_lemma)"},
                   {"range": ll_["range"], "bound": ll_["bound"],
                    "statement": "t <= approx <= t + 2 and t = F - ln(1 + F), so |approx/F - 1| <= max(ln(1 + "
                                 "F1)/F1, 2/F1) (fl_ga_large_lemma)"}],
        "runs": [r_li],
        "verdicts": [{"claim": "maximum error 8% (Li et al. 1976 abstract; Stone et al. 1994)",
                      "verdict": "claim holds",
                      "why": f"proven between {pdn(ts['witness_lower_bound'])} and {pct(ts['proven_upper_bound'])} "
                             f"over every t > 0, at F = {F_w:.3f} (t = {ga_t(F_w):.3f})"}],
        "verdict": "claim holds: 7.97% at t = 3.70 (formula reconstructed from the abstract's description)",
        "claim_text": "maximum error 8% (abstract of Li et al. 1976)",
        "range_text": "every t > 0",
        "spoiled_test": "test_fl_green_ampt_bounds_two_sided_and_spoiled_coefficients_refused",
    })

    ss_, sl_ = Q.fl_ga_small_lemma("stone", 1e-6), Q.fl_ga_large_lemma("stone", 1e8)
    r_st = run("Stone et al. 1994 (c = 0.2987): F in [1e-6, 1e8]", Q.fl_ga_exact, Q.fl_ga_stone(), boxF, ["F"])
    alt = ("0.2978", "0.7913")
    as_, al_ = Q.fl_ga_small_lemma("stone", 1e-6, alt), Q.fl_ga_large_lemma("stone", 1e8, alt)
    r_s2 = run("Stone et al. 1994 (c = 0.2978, as in Nie et al. 2017)", Q.fl_ga_exact, Q.fl_ga_stone(alt), boxF, ["F"])
    ts = two_sided(r_st, ss_["bound"], sl_["bound"])
    ts2 = two_sided(r_s2, as_["bound"], al_["bound"])
    assert ts["proven_upper_bound"] < 0.035 and ts2["proven_upper_bound"] < 0.035
    F_w = r_st["witness"]["F"]
    formulas.append({
        "id": "flow-green-ampt-stone",
        "area": "flow",
        "title": "Approximate form of the Green-Ampt infiltration equation (Stone, Hawkins and Shirley, 1994)",
        "plain": "An explicit infiltration formula in the shape of Philip's equation with a correction term; it is "
                 "the infiltration routine of the USDA WEPP erosion model.",
        "formula": "F = t + sqrt(2 t) - 0.2987 t^0.7913 (dimensionless; coefficient as printed in the WEPP "
                   "documentation; 0.2978 as printed by Nie et al. 2017 is tested too)",
        "exact": GA_EXACT,
        "citation": "J. J. Stone, R. H. Hawkins and E. D. Shirley, 'Approximate form of Green-Ampt infiltration "
                    "equation', J. Irrig. Drain. Eng. 120(1), 128-137 (1994)",
        "claims": [{"wording": "the maximum error for the new approximation is about 3.5%",
                    "source": "Stone, Hawkins and Shirley 1994, abstract (original; the abstract was read through the "
                              "OpenAlex index of the ASCE record)",
                    "url": "https://ascelibrary.org/doi/10.1061/(ASCE)0733-9437(1994)120:1(128)",
                    "claimed_error": 0.035, "kind": "relative"}],
        "original_wording": "FOUND for the accuracy sentence (abstract: 'The maximum error for the new approximation "
                            "is about 3.5%; and the maximum error for the quadratic approximation is about 8%.'). "
                            "NOT FOUND for the formula in the paper itself: it is taken from the USDA WEPP technical "
                            "documentation, chapter 4 (Stone, Lane, Shirley and Hernandez), which prints t* + "
                            "(2 t*)^(1/2) - 0.2987 t*^0.7913 and cites Stone et al. 1994; W. Nie et al., Water 9, "
                            "609 (2017), Eq. 8-9, print 0.2978. Two sources, different digits: both are tested. No "
                            "original author is said to be wrong.",
        "prior_error_analysis": "S. Ali et al., J. Hydrol. 535, 340-355 (2016) compare nine explicit "
                                "approximations numerically (not read). A proof of a known figure.",
        "stated_range": "no range is attached to the 3.5%; the abstract compares the two approximations 'for a range "
                        "of values of the ratio of infiltrated depth to capillary potential of 0.1 to 150' (F from "
                        "0.1 to 150)",
        "proven_range": "F in [1e-6, 1e8] by the box prover; 0 < F <= 1e-6 by fl_ga_small_lemma; F >= 1e8 by "
                        "fl_ga_large_lemma: every t > 0",
        **ts,
        "witness_time": ga_t(F_w),
        "lemmas": [{"range": ss_["range"], "bound": ss_["bound"],
                    "statement": "F^2 (1/2 - F/3) <= t <= F^2/2, so sqrt(1 - 2 F0/3) - c 2^-p F0^(2p-1) <= "
                                 "approx/F <= 1 + F0/2 (fl_ga_small_lemma)"},
                   {"range": sl_["range"], "bound": sl_["bound"],
                    "statement": "0 < t < F, so |approx/F - 1| <= max(ln(1 + F1)/F1 + c F1^(p-1), sqrt(2/F1)) "
                                 "(fl_ga_large_lemma)"}],
        "runs": [r_st, r_s2],
        "results": {"c = 0.2987 (WEPP documentation)": {"witness_lower_bound": ts["witness_lower_bound"],
                                                        "proven_upper_bound": ts["proven_upper_bound"]},
                    "c = 0.2978 (Nie et al. 2017)": {"witness_lower_bound": ts2["witness_lower_bound"],
                                                     "proven_upper_bound": ts2["proven_upper_bound"]}},
        "verdicts": [{"claim": "maximum error about 3.5% (Stone et al. 1994 abstract), c = 0.2987",
                      "verdict": "claim holds",
                      "why": f"proven between {pdn(ts['witness_lower_bound'])} and {pct(ts['proven_upper_bound'])} "
                             f"over every t > 0, at F = {F_w:.4f} (t = {ga_t(F_w):.4f})"},
                     {"claim": "the same with c = 0.2978 (the digits printed by Nie et al. 2017)",
                      "verdict": "claim holds",
                      "why": f"proven between {pdn(ts2['witness_lower_bound'])} and "
                             f"{pct(ts2['proven_upper_bound'])}"}],
        "verdict": "claim holds: 3.45% at t = 0.051 (3.42% with the other printed coefficient)",
        "claim_text": "maximum error about 3.5% (abstract of Stone et al. 1994)",
        "range_text": "every t > 0",
        "spoiled_test": "test_fl_green_ampt_bounds_two_sided_and_spoiled_coefficients_refused",
    })

    # ======================================================================== 4. critical depth, circular section
    log("== explicit critical depth in a circular section")
    CE = ("critical flow in a circular section of diameter D: alpha Q^2/g = A^3/T with A = D^2 (theta - sin "
          "theta)/8, T = D sin(theta/2), theta = 2 arccos(1 - 2 eta), eta = y_c/D; so eps = alpha Q^2/(g D^5) = "
          "(theta - sin theta)^3/(512 sin(theta/2)), an explicit increasing function of eta. The approximation of "
          "eta from eps is tested as approx(eps(eta)) against eta with eta as the input (theta - sin theta enclosed "
          "by its end values)")
    SHANG_URL = "https://www.mdpi.com/2073-4441/11/10/2124"
    BINH_URL = "https://doi.org/10.47869/tcsj.71.7.9"
    SHANG = ("H. Shang, S. Xu, K. Zhang and L. Zhao, 'Explicit solution for critical depth in closed conduits "
             "flowing partly full', Water 11(10), 2124 (2019)")
    BINH = ("Hoang Nam Binh, 'An approximate formula to calculate the critical depth in circular culvert', "
            "Transport and Communications Science Journal 71(7), 840-852 (2020)")
    PRIOR = ("Numerical comparisons: " + SHANG + ", Table 2 (maximum relative errors 1.464% and 0.249% for two "
             "earlier formulas), and " + BINH + ", Figs. 2-3 and Table 3. A proof of a known figure.")
    top = "0.999999"

    def top_lemma(kind, coefs):
        L = Q.fl_circ_top_lemma(kind, coefs, top)
        return L, {"range": L["range"], "bound": L["bound"],
                   "statement": "above the centre eps increases with depth, so eps >= eps(eta1); the formula then "
                                "lies between two explicit numbers next to 1 while eta lies in [eta1, 1) "
                                "(fl_circ_top_lemma)"}

    # --- Swamee 1993, depth error
    sw = Q.fl_circ_swamee()
    L, Ltxt = top_lemma("one", Q.FL_CIRC_SWAMEE)
    boxC = {"eta": (0.02, 0.999999)}
    r_sw = run("Swamee 1993: eta in [0.02, 0.999999]", Q.fl_circ_exact, sw, boxC)
    t_sw = tight("Swamee 1993: at the quoted 1.464%", Q.fl_circ_exact, sw, 0.01464, boxC)
    ts = lower(two_sided(r_sw, L["bound"]), t_sw, L["bound"])
    holds = ts["proven_upper_bound"] <= 0.01464
    w_005 = at({"eta": 0.005}, exact=Q.fl_circ_exact, approx=sw)
    formulas.append({
        "id": "flow-circular-critical-depth-swamee",
        "area": "flow",
        "title": "Critical depth in a circular pipe or culvert: Swamee's explicit formula (1993)",
        "plain": "Culvert and sewer design needs the depth at which flow is critical; for a circular section the "
                 "equation is implicit, and this one-line formula replaces the trial-and-error solution.",
        "formula": "y_c/D = (1 + 0.77 eps^-3)^-0.085, eps = alpha Q^2/(g D^5)",
        "exact": CE,
        "citation": "P. K. Swamee, 'Critical depth equations for irrigation canals', J. Irrig. Drain. Eng. 119(2), "
                    "400-409 (1993)",
        "claims": [{"wording": "eta_c = (1 + 0.77 eps^-3)^-0.085; application range [0.02, 1.0]; maximum relative "
                               "error 1.464% (row of Table 2)",
                    "source": "Shang et al. 2019, Table 2 (secondary; open access, read), who credit the formula to "
                              "Vatankhah and Easa 2011", "url": SHANG_URL, "claimed_error": 0.01464,
                    "kind": "relative"}],
        "original_wording": "NOT FOUND: Swamee 1993 (ASCE) could not be read; the formula is as reprinted by Binh "
                            "2020 (Eq. 8, credited to Swamee 1993) and by Shang et al. 2019 (Table 2, credited to "
                            "Vatankhah and Easa 2011), and the figure tested is the one in Shang et al.'s table. No "
                            "original author is said to be wrong.",
        "prior_error_analysis": PRIOR,
        "stated_range": "0.02 <= y_c/D <= 1.0 (Shang et al., Table 2)",
        "proven_range": "eta in [0.02, 0.999999] by the box prover; 0.999999 <= eta < 1 by fl_circ_top_lemma",
        **ts,
        "lemmas": [Ltxt],
        "runs": [r_sw, t_sw],
        "results": {"at eta = 0.005 (below the stated range)": {"witness_lower_bound": w_005}},
        "verdicts": [{"claim": "maximum relative error 1.464% on 0.02 <= y_c/D <= 1 (Shang et al. 2019, Table 2)",
                      "verdict": "claim holds" if holds else "holds only to rounding",
                      "why": f"proven between {pdn(ts['witness_lower_bound'], 6)} and "
                             f"{pct(ts['proven_upper_bound'], 6)}, largest at the lower end eta = 0.02 (the figure "
                             "is the error at that end, so it depends on where the range starts: at eta = 0.005 the "
                             f"error is proven to be at least {pdn(w_005)})"}],
        "verdict": ("claim holds" if holds else "holds only to rounding") + ": 1.4637% at y_c/D = 0.02",
        "claim_text": "maximum relative error 1.464% (Shang et al. 2019, Table 2; secondary)",
        "range_text": "0.02 <= y_c/D < 1",
        "spoiled_test": "test_fl_circular_swamee_bounds_two_sided_and_spoiled_coefficient_refused",
    })

    # --- Swamee 1993, error of the critical-flow equation (Binh's measure)
    dis = Q.fl_circ_discharge_error(sw)
    r_ds = run("Swamee 1993: eps(eta_approx)/eps - 1, eta in [0.1, 0.9]", None, None, {"eta": (0.1, 0.9)}, error=dis)
    w_95 = at({"eta": 0.95}, error=dis)
    t_ds = tight("Swamee 1993: equation error below 5.064%", None, None, 0.05064, {"eta": (0.1, 0.9)}, error=dis)
    ts = lower(two_sided(r_ds), t_ds)
    assert 0.0506 < ts["witness_lower_bound"] and ts["proven_upper_bound"] <= 0.05065 and w_95 > 0.09
    formulas.append({
        "id": "flow-circular-critical-depth-swamee-discharge",
        "area": "flow",
        "title": "Swamee's circular critical-depth formula (1993): how far the critical-flow equation is missed",
        "plain": "The same formula, judged the way a later paper judged it: put the approximate depth back into "
                 "the critical-flow equation Q^2/g = A^3/T and see by what fraction the two sides differ.",
        "formula": "y_c/D = (1 + 0.77 eps^-3)^-0.085, eps = alpha Q^2/(g D^5)",
        "exact": CE + "; error measured as eps(eta_approx)/eps - 1, i.e. (A^3/T at the approximate depth)/(Q^2/g) "
                      "- 1 (Binh's Eq. 12)",
        "citation": "P. K. Swamee, J. Irrig. Drain. Eng. 119(2), 400-409 (1993); error measure and figure from "
                    + BINH,
        "claims": [{"wording": "The maximum relative error of eq. (8) is 5.06% [for hc/D = 0.1 - 0.90, the relative "
                               "error being (LS - RS)/RS of the critical-flow equation]",
                    "source": "Binh 2020, section 2.3 and Table 3 (secondary; open access, read)", "url": BINH_URL,
                    "claimed_error": 0.0506, "kind": "relative"},
                   {"wording": "in the case of hc/D = 0.95, the maximum relative error of eq. (8) can exceed 9%",
                    "source": "Binh 2020, section 3 (secondary; read)", "url": BINH_URL}],
        "original_wording": "NOT FOUND for Swamee 1993 (not read); the claim tested is Binh's MEASURED figure for "
                            "Swamee's formula, read in the open-access paper. Binh's worked example (Q = 1.55 m3/s, "
                            "D = 0.75 m, 9.05%) is reproduced by this reading of the error measure.",
        "prior_error_analysis": PRIOR,
        "stated_range": "0.1 <= h_c/D <= 0.90",
        "proven_range": "eta in [0.1, 0.9] by the box prover (a closed box; no lemma needed)",
        **ts,
        "lemmas": [],
        "runs": [r_ds, t_ds],
        "results": {"at eta = 0.95": {"witness_lower_bound": w_95}},
        "verdicts": [{"claim": "maximum relative error 5.06% for hc/D from 0.1 to 0.9 (Binh 2020)",
                      "verdict": "holds only to rounding",
                      "why": f"proven between {pdn(ts['witness_lower_bound'], 5)} and "
                             f"{pct(ts['proven_upper_bound'], 5)} at eta = {ts['witness_point']['eta']:.4f}: 5.06% "
                             "at the digits quoted"},
                     {"claim": "can exceed 9% at hc/D = 0.95 (Binh 2020)", "verdict": "claim holds",
                      "why": f"at eta = 0.95 the error is proven to be at least {pdn(w_95)}"}],
        "verdict": "holds only to rounding: 5.064% at y_c/D = 0.188 (error of the equation, not of the depth)",
        "claim_text": "maximum relative error 5.06% in the critical-flow equation (Binh 2020; secondary)",
        "range_text": "0.1 <= y_c/D <= 0.9",
        "spoiled_test": "test_fl_circular_swamee_bounds_two_sided_and_spoiled_coefficient_refused",
        "notes": "A 5% error in Q^2 corresponds to about 1.3% in the depth here: the two error measures differ by "
                 "the local slope d ln eps/d ln eta, which is about 4.",
    })

    # --- Vatankhah and Easa 2011
    ve = Q.fl_circ_vatankhah_easa()
    L, Ltxt = top_lemma("two", Q.FL_CIRC_VE)
    boxV = {"eta": (0.01, 0.999999)}
    r_ve = run("Vatankhah-Easa 2011: eta in [0.01, 0.999999]", Q.fl_circ_exact, ve, boxV)
    w_005 = at({"eta": 0.005}, exact=Q.fl_circ_exact, approx=ve)
    ts = two_sided(r_ve, L["bound"])
    assert ts["proven_upper_bound"] < 0.0027 and w_005 > 0.0027
    formulas.append({
        "id": "flow-circular-critical-depth-vatankhah-easa",
        "area": "flow",
        "title": "Critical depth in a circular section: Vatankhah and Easa's regression formula (2011)",
        "plain": "A more accurate one-line replacement for the implicit critical-depth equation of a circular "
                 "pipe, used in culvert and sewer hydraulics.",
        "formula": "y_c/D = (1 + 13.6 eps^-2.1135 - 13 eps^-2.1)^-0.1156, eps = alpha Q^2/(g D^5)",
        "exact": CE,
        "citation": "A. R. Vatankhah and S. M. Easa, 'Explicit solutions for critical and normal depths in channels "
                    "with different shapes', Flow Measurement and Instrumentation 22(1), 43-49 (2011), "
                    "doi:10.1016/j.flowmeasinst.2010.12.003",
        "claims": [{"wording": "for circular channels the regression-based equation for critical depth has a "
                               "maximum error less than 0.27% (abstract, as summarised by a web search; the "
                               "sentence itself was not seen verbatim)",
                    "source": "Vatankhah and Easa 2011, abstract (through a search summary)",
                    "url": "https://doi.org/10.1016/j.flowmeasinst.2010.12.003", "claimed_error": 0.0027,
                    "kind": "relative"}],
        "original_wording": "NOT FOUND verbatim: the publisher's page does not allow automated reading; the figure "
                            "0.27% is from a search summary of the abstract, and the formula is as reprinted by "
                            "Binh 2020 (Eq. 10). The range of the original claim was not read. No original author "
                            "is said to be wrong.",
        "prior_error_analysis": PRIOR,
        "stated_range": "not read in the original; Binh 2020 gives the application range h_c/D < 1.00",
        "proven_range": "eta in [0.01, 0.999999] by the box prover; 0.999999 <= eta < 1 by fl_circ_top_lemma. "
                        "0 < eta < 0.01 is not covered here: the formula's small-depth exponent differs from the "
                        "exact 1/4, so the error grows without limit as eta -> 0",
        **ts,
        "lemmas": [Ltxt],
        "runs": [r_ve],
        "results": {"at eta = 0.005 (below the proven range)": {"witness_lower_bound": w_005}},
        "not_covered": "0 < eta < 0.01 (the error there exceeds the claim: proven to be at least "
                       f"{pdn(w_005)} at eta = 0.005)",
        "verdicts": [{"claim": "maximum error less than 0.27% (abstract of Vatankhah and Easa 2011, as summarised)",
                      "verdict": "claim holds",
                      "why": f"proven between {pdn(ts['witness_lower_bound'], 5)} and "
                             f"{pct(ts['proven_upper_bound'], 5)} on 0.01 <= eta < 1, at eta = "
                             f"{ts['witness_point']['eta']:.4f}; the claim needs a lower limit of the range, since "
                             f"at eta = 0.005 the error is proven to be at least {pdn(w_005)}"}],
        "verdict": "claim holds on 0.01 <= y_c/D < 1: 0.268% at y_c/D = 0.981",
        "claim_text": "maximum error less than 0.27% (Vatankhah and Easa 2011 abstract, via a search summary)",
        "range_text": "0.01 <= y_c/D < 1",
        "spoiled_test": "test_fl_circular_two_term_bounds_two_sided_and_spoiled_coefficient_refused",
    })

    # --- Shang et al. 2019
    sh = Q.fl_circ_shang()
    L, Ltxt = top_lemma("two", Q.FL_CIRC_SHANG)
    boxG = {"eta": (0.005, 0.999999)}
    r_sh = run("Shang et al. 2019: eta in [0.005, 0.999999]", Q.fl_circ_exact, sh, boxG, ["eta"])
    ts = two_sided(r_sh, L["bound"])
    assert 0.00182 < ts["witness_lower_bound"] and ts["proven_upper_bound"] < 0.001825
    formulas.append({
        "id": "flow-circular-critical-depth-shang",
        "area": "flow",
        "title": "Critical depth in a circular conduit: the formula of Shang, Xu, Zhang and Zhao (2019)",
        "plain": "A recent one-line formula for the critical depth in a partly full circular conduit, fitted by "
                 "particle-swarm optimisation; proposed for tunnel and culvert design.",
        "formula": "y_c/D = (1 + 3.83 eps^-2.1454 - 3.2 eps^-2.1)^-0.115, eps = alpha Q^2/(g D^5) (their Eq. 31)",
        "exact": CE,
        "citation": SHANG + ", doi:10.3390/w11102124",
        "claims": [{"wording": "The maximum relative errors of the formula for critical depths are less than 0.182% "
                               "[circular section; Table 1: range of eta_c 0.005-1]",
                    "source": "Shang et al. 2019, abstract and Table 1 (original; open access, read)",
                    "url": SHANG_URL, "claimed_error": 0.00182, "kind": "relative"},
                   {"wording": "The maximum relative error of the formula within the scope commonly used in "
                               "engineering is only 0.179%.",
                    "source": "Shang et al. 2019, section 4.1.1 (original; read)", "url": SHANG_URL,
                    "claimed_error": 0.00179, "kind": "relative"}],
        "original_wording": "FOUND (open-access paper read; the same coefficients are reprinted by Binh 2020, "
                            "Eq. 11). The paper gives 0.182% in the abstract, Table 1 and conclusions, and 0.179% "
                            "in section 4.1.1.",
        "prior_error_analysis": "The authors' own error curve; Binh 2020, Fig. 3 (a later numerical comparison). "
                                "A proof of a known figure.",
        "stated_range": "0.005 <= y_c/D <= 1 (Table 1)",
        "proven_range": "eta in [0.005, 0.999999] by the box prover; 0.999999 <= eta < 1 by fl_circ_top_lemma",
        **ts,
        "lemmas": [Ltxt],
        "runs": [r_sh],
        "verdicts": [{"claim": "maximum relative error less than 0.182% on 0.005 <= y_c/D <= 1 (abstract, Table 1)",
                      "verdict": "holds only to rounding",
                      "why": f"proven between {pdn(ts['witness_lower_bound'], 5)} and "
                             f"{pct(ts['proven_upper_bound'], 5)} at eta = {ts['witness_point']['eta']:.4f}: above "
                             "0.182% as a strict inequality, 0.182% at the digits quoted"},
                     ],
        "notes": "The 0.179% of section 4.1.1 is quoted without a range ('the scope commonly used in "
                 "engineering'), so it is recorded and not judged.",
        "verdict": "holds only to rounding: 0.1822% at y_c/D = 0.023 against 'less than 0.182%'",
        "claim_text": "maximum relative error less than 0.182% (Shang et al. 2019, original)",
        "range_text": "0.005 <= y_c/D < 1",
        "spoiled_test": "test_fl_circular_two_term_bounds_two_sided_and_spoiled_coefficient_refused",
    })

    # --- the Vatankhah form
    va = Q.fl_circ_vatankhah()
    Ls = Q.fl_circ_shallow_lemma("1e-7")
    boxA = {"eta": (1e-7, 0.92)}
    r_va = run("Vatankhah form: eta in [1e-7, 0.92]", Q.fl_circ_exact, va, boxA, ["eta"])
    t_va = tight("Vatankhah form: at the quoted 0.249%", Q.fl_circ_exact, va, 0.00249, boxA, ["eta"])
    ts = lower(two_sided(r_va, Ls["bound"]), t_va, Ls["bound"])
    holds = ts["proven_upper_bound"] <= 0.00249
    w_95 = at({"eta": 0.95}, exact=Q.fl_circ_exact, approx=va)
    formulas.append({
        "id": "flow-circular-critical-depth-vatankhah",
        "area": "flow",
        "title": "Critical depth in a circular section: Vatankhah's power-law formula (as reprinted 2019/2020)",
        "plain": "An explicit critical-depth formula for circular pipes that keeps the exact shallow-flow "
                 "behaviour (depth proportional to the fourth root of the discharge parameter).",
        "formula": "y_c/D = 0.9584 eps^0.25 (1 + 0.0106 eps^0.26 - 0.0132 eps^1.863)^10.022, eps = alpha Q^2/(g D^5) "
                   "(as printed by Binh 2020, Eq. 9)",
        "exact": CE,
        "citation": "credited to A. R. Vatankhah: 'proposed by Vatankhah in 2010' (Binh 2020; cf. A. R. Vatankhah "
                    "and M. Bijankhan, 'Choke-free flow in circular and ovoidal channels', Proc. ICE Water "
                    "Management 163, 207-215 (2010)); Shang et al. 2019 credit A. R. Vatankhah, Flow Meas. Instrum. "
                    "28, 16-21 (2012)",
        "claims": [{"wording": "application range [0, 0.92]; maximum relative error 0.249% (row of Table 2)",
                    "source": "Shang et al. 2019, Table 2 (secondary; open access, read)", "url": SHANG_URL,
                    "claimed_error": 0.00249, "kind": "relative"}],
        "original_wording": "NOT FOUND: the original paper was not read (the two secondary sources credit different "
                            "papers); the formula is as printed by Binh 2020 (Eq. 9) and the figure and range are "
                            "those of Shang et al. 2019, Table 2. No original author is said to be wrong.",
        "prior_error_analysis": PRIOR,
        "stated_range": "0 <= y_c/D <= 0.92 (Shang et al., Table 2; Binh 2020: h_c/D <= 0.92)",
        "proven_range": "eta in [1e-7, 0.92] by the box prover; 0 < eta <= 1e-7 by fl_circ_shallow_lemma",
        **ts,
        "lemmas": [{"range": Ls["range"], "bound": Ls["bound"],
                    "statement": "alternating-series bounds of theta - sin theta, sin(theta/2) and sin(theta/4) give "
                                 "(32/27)(1 - theta0^2/20)^3 <= eps/eta^4 <= (32/27)/[(1 - theta0^2/24)(1 - "
                                 "theta0^2/96)^8]; the formula's leading term 0.9584 eps^(1/4) then stays within "
                                 "1.6e-5 of eta (0.9584 against the exact (27/32)^(1/4) = 0.958414...) "
                                 "(fl_circ_shallow_lemma)"}],
        "runs": [r_va, t_va],
        "results": {"at eta = 0.95 (above the stated range)": {"witness_lower_bound": w_95}},
        "verdicts": [{"claim": "maximum relative error 0.249% on 0 <= y_c/D <= 0.92 (Shang et al. 2019, Table 2)",
                      "verdict": "claim holds" if holds else "holds only to rounding",
                      "why": f"proven between {pdn(ts['witness_lower_bound'], 6)} and "
                             f"{pct(ts['proven_upper_bound'], 6)}, largest at the upper end eta = 0.92 (the figure "
                             "is the error at that end; at eta = 0.95 the error is proven to be at least "
                             f"{pdn(w_95)})"}],
        "verdict": ("claim holds" if holds else "holds only to rounding") + ": 0.2490% at y_c/D = 0.92",
        "claim_text": "maximum relative error 0.249% (Shang et al. 2019, Table 2; secondary)",
        "range_text": "0 < y_c/D <= 0.92",
        "spoiled_test": "test_fl_circular_vatankhah_bound_two_sided_and_spoiled_coefficient_refused",
    })

    # ======================================================================== looked at and left out
    skipped += [
        {"formula": "Straub 1978, critical depth in a circular section: y_c = (1.01/D^0.26)(Q^2/g)^0.25",
         "why": "dimensionally inconsistent (the result depends on the unit of length and on D separately), so "
                "there is no single dimensionless error curve; Binh 2020 measures up to 19.96%"},
        {"formula": "Vatankhah and Easa 2011: trapezoidal critical depth (claimed < 0.06%), trapezoidal normal depth "
                    "(< 0.7%), circular normal depth (< 0.35%), horseshoe sections (< 0.63%)",
         "why": "the formulas could not be read in any open source (the paper and the publisher's page do not "
                "allow automated reading); only the circular critical-depth formula is reprinted elsewhere"},
        {"formula": "Swamee 1993 / Wang 1998 / Vatankhah 2013: explicit critical depth in trapezoidal channels",
         "why": "coefficients and the quoted maximum errors could not be read in the originals or in a reprint "
                "with matching figures"},
        {"formula": "Explicit normal depth under Manning's formula (Swamee 1994, Swamee and Rathie 2004, Vatankhah "
                    "and Easa 2011)",
         "why": "formulas with their quoted maximum errors were not available from a readable source"},
        {"formula": "Barry et al. 2005 (claimed 5e-5 %), Parlange et al. 2002 (0.048%), Swamee et al. 2012, "
                    "Vatankhah 2015: explicit Green-Ampt approximations",
         "why": "the formulas could not be read (the equations did not survive text extraction of the open "
                "manuscripts; the journals do not allow automated reading); only the accuracy figures were found"},
        {"formula": "Nie et al. 2017 and Ali et al. 2013 explicit Green-Ampt forms (Water 9, 609)",
         "why": "no maximum-error claim against the Green-Ampt model is stated for the first (it is compared with "
                "measurements); the piecewise coefficients of the second are not printed there"},
        {"formula": "Hall 1975, three-term composite expansion ('better than 0.2% over the whole range') and "
                    "general-gamma coefficients",
         "why": "the general-gamma coefficient formulas did not survive text extraction of the scanned note; only "
                "the gamma = 7/5 rational fraction (Eq. 16) is printed with digits"},
        {"formula": "Oseen drag correction, Schiller-Naumann drag, Blasius 1/7-power law, ISO 5167 orifice "
                    "expansibility",
         "why": "the reference is empirical or is not an exact closed-form solution (excluded by the brief)"},
        {"formula": "Venturi expansibility factor (simple approximations of the isentropic formula)",
         "why": "no quoted simple approximation with an accuracy claim was found"},
        {"formula": "Explicit oblique-shock angle approximations; hydraulic-jump sequent-depth approximations for "
                    "trapezoidal and circular sections",
         "why": "no formula with a quoted maximum error was found in a readable source in the time available"},
        {"formula": "'Mach 0.3' rule stated as a 10% density change (Kundu-Cohen / White reading, from d rho/rho = "
                    "-M^2 dV/V)",
         "why": "only seen in a discussion forum, with no quotable textbook wording"},
    ]
    return formulas, skipped


# ====================================================================================================================
# Section `heat`: Heat transfer: one-term series, lumped capacitance, fins, Stefan problem
# ====================================================================================================================

def section_heat():
    formulas, skipped = [], []

    def judge(W, B, claim, decimals=0):
        """The verdict word by the one rule of the batch (decimals: of the claim written in percent)."""
        return judge_rule(claim, W, B, 10.0 ** -(decimals + 2))

    SLIDES = "https://www.scribd.com/doc/214023992/Heat-4e-Chap04-Lecture"
    AHTT = "https://ahtt.mit.edu/"
    CENGEL = ("Y. A. Cengel and A. J. Ghajar, Heat and Mass Transfer: Fundamentals and Applications, 4th ed. (2011), "
              "chapter 4 'Transient heat conduction'")
    BI = (0.01, 100.0)

    # ------------------------------------------------------------------ 1. one-term rule, cylinder and sphere
    names = {"cyl": ("cylinder", "long cylinder", "J0(zeta1 r/r0)", "zeta J1(zeta) = Bi J0(zeta), C_n = 2 J1(zeta_n)/"
                     "(zeta_n (J0(zeta_n)^2 + J1(zeta_n)^2))"),
             "sph": ("sphere", "sphere", "sin(zeta1 r/r0)/(zeta1 r/r0)", "1 - zeta cot zeta = Bi, C_n = 4 (sin zeta_n - "
                     "zeta_n cos zeta_n)/(2 zeta_n - sin 2 zeta_n)")}
    for geom in ("sph", "cyl"):
        word, long_word, phi, eig = names[geom]
        for x, place in ((0, "centre"), (1, "surface")):
            log(f"One-term rule, {word}, {place}")
            box = {"Bi": BI, "Fo": (0.2, 10.0)}
            rel = run(f"{word} {place}, relative, Bi 0.01-100, Fo 0.2-10", None, None, box, ["Bi"],
                      error=Q.ht_one_term_error(geom, x))
            ab = run(f"{word} {place}, absolute, Bi 0.01-100, Fo 0.2-10", None, None, box, ["Bi"],
                     error=Q.ht_one_term_abs_error(geom, x))
            lem = Q.ht_one_term_tail_lemma(geom, 10.0, x, *BI)
            ts = two_sided(rel, lem["bound"])
            W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
            Wa, Ba = ab["error_at_least"], max(ab["bound"], lem["abs_bound"])
            claims = [
                {"wording": "for tau > 0.2, keeping the first term and neglecting all the remaining terms in the "
                            "series results in an error under 2 percent.",
                 "source": "Cengel and Ghajar, Heat and Mass Transfer, ch. 4 (said of the plane wall, the cylinder "
                           "and the sphere alike); read in search-engine extracts of lecture slides that follow the "
                           "4th edition, not in the book itself (secondary)", "url": SLIDES, "claimed_error": 0.02,
                 "kind": "ambiguous: relative or absolute"},
                {"wording": "It can be shown (Problem 5.34) that for values of Fo > 0.2, the infinite series solution "
                            "... can be approximated by the first term of the series.",
                 "source": "Incropera, DeWitt, Bergman and Lavine, Fundamentals of Heat and Mass Transfer, 6th ed. "
                           "(2006), sections 5.5.2 and 5.6.2 (as recorded in batch 1; no percentage is stated)"}]
            verdicts = [
                {"claim": f"under 2 percent for Fo > 0.2 (Cengel), {word}, at the {place}, as a share of the "
                          "temperature ratio theta (relative error)", "verdict": judge(W, B, 0.02),
                 "why": f"proven between {pct(W)} and {pct(B)} over Bi 0.01-100 and all Fo >= 0.2; largest at "
                        f"Bi = {rel['witness']['Bi']:.4g}, Fo = {rel['witness']['Fo']:.4g}"},
                {"claim": f"the same, read as a share of the starting temperature difference (absolute error of "
                          "theta)", "verdict": judge(Wa, Ba, 0.02),
                 "why": f"|theta_1 - theta| proven between {Wa:.4g} and {Ba:.4g}; largest at "
                        f"Bi = {ab['witness']['Bi']:.4g}, Fo = {ab['witness']['Fo']:.4g}"},
                {"claim": "Fo > 0.2 with no percentage (Incropera)", "verdict": "proven error supplied",
                 "why": f"relative {pct(W)} to {pct(B)}; absolute {Wa:.4g} to {Ba:.4g}"}]
            runs = [rel, ab]
            extra = {}
            if geom == "sph":
                lbox = {"Bi": BI, "Fo": (0.28, 10.0)}
                lr = run(f"Lienhard check, sphere {place}, relative, Fo 0.28-10", None, None, lbox, ["Bi"],
                         error=Q.ht_one_term_error(geom, x))
                la = run(f"Lienhard check, sphere {place}, absolute, Fo 0.28-10", None, None, lbox, ["Bi"],
                         error=Q.ht_one_term_abs_error(geom, x))
                runs += [lr, la]
                Bl, Bla = max(lr["bound"], lem["bound"]), max(la["bound"], lem["abs_bound"])
                claims.append({"wording": "The one-term solution's error in Theta is less than 0.1% for a sphere with "
                                          "Fo >= 0.28 and for a slab with Fo >= 0.43.",
                               "source": "J. H. Lienhard IV and J. H. Lienhard V, A Heat Transfer Textbook, v6.00 "
                                         "(2024), section 5.5, p. 216 (as read for batch 1)", "url": AHTT,
                               "claimed_error": 0.001, "kind": "ambiguous: relative or absolute"})
                verdicts += [
                    {"claim": f"less than 0.1% for a sphere with Fo >= 0.28 (Lienhard), at the {place}, relative",
                     "verdict": judge(lr["error_at_least"], Bl, 0.001, 1),
                     "why": f"proven between {pct(lr['error_at_least'])} and {pct(Bl)} on Fo >= 0.28; largest at "
                            f"Bi = {lr['witness']['Bi']:.4g}, Fo = {lr['witness']['Fo']:.4g}"},
                    {"claim": f"the same, at the {place}, as an absolute error of Theta",
                     "verdict": judge(la["error_at_least"], Bla, 0.001, 1),
                     "why": f"proven between {la['error_at_least']:.4g} and {Bla:.4g} on Fo >= 0.28; largest at "
                            f"Bi = {la['witness']['Bi']:.4g}, Fo = {la['witness']['Fo']:.4g}"}]
                extra["lienhard_check"] = {
                    "relative": {"proven_upper_bound": Bl, "witness_lower_bound": lr["error_at_least"],
                                 "witness_point": lr["witness"]},
                    "absolute": {"proven_upper_bound": Bla, "witness_lower_bound": la["error_at_least"],
                                 "witness_point": la["witness"]}}
            formulas.append({
                "id": f"heisler-one-term-{word}-{place}", "area": "heat",
                "title": f"One-term (Heisler) series for a {long_word}, at the {place}, Fo >= 0.2",
                "plain": f"Textbooks replace the infinite series for the temperature of a {long_word} cooled or "
                         "heated by convection with its first term once the Fourier number passes 0.2; the Heisler "
                         "charts and the one-term tables that every heat-transfer course uses rest on it.",
                "formula": f"theta ~ C1 exp(-zeta1^2 Fo) {phi}, the first term of the series, at "
                           + ("r = 0" if x == 0 else "r = r0"),
                "exact": f"theta = sum_n C_n exp(-zeta_n^2 Fo) phi(zeta_n r/r0), {eig}; Bi = h r0/k, Fo = alpha t/r0^2. "
                         f"{Q.HT_TERMS} eigenvalues each enclosed by interval Newton in its branch, the rest of the "
                         "series bounded by a lemma",
                "citation": CENGEL + "; Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed. (2006), "
                            "section 5.6; M. P. Heisler, Trans. ASME 69 (1947) 227-236",
                "claims": claims,
                "original_wording": "NOT FOUND in the book itself: Cengel's 'under 2 percent' sentence is tested as "
                                    "quoted in lecture slides that follow Cengel and Ghajar, 4th ed. (the same wording "
                                    "batch 1 used for the plane wall); Heisler 1947 was not read; no original author "
                                    "is said to be wrong",
                "prior_error_analysis": "none found for the cylinder or the sphere as a worst-case figure over Bi; "
                                        "Lienhard's textbook states Fo thresholds for 0.1% (sphere 0.28, slab 0.43). "
                                        "Batch 1 proved the plane-wall case (heisler-one-term-plane-wall)",
                "stated_range": "Fo > 0.2; Bi 0.01 to 100 (the range of the one-term tables; Bi = infinity is not "
                                "covered here)",
                "proven_range": "Bi in [0.01, 100], Fo in [0.2, 10] by the box prover; Fo >= 10 by the tail lemma",
                **ts,
                "absolute_reading": {"proven_upper_bound": Ba, "witness_lower_bound": Wa,
                                     "witness_point": ab["witness"]},
                "lemmas": [{"range": lem["range"], "bound": lem["bound"],
                            "statement": "|R/theta_1| <= T = c [exp(-(zeta_2(Bi_min)^2 - zeta_1(Bi_max)^2) Fo) + "
                                         "s/(1 - s)]/min(C_1 phi_1), s = exp(-3 pi^2 Fo); relative error <= T/(1 - T), "
                                         "absolute error <= T/(1 - T) (Q.ht_one_term_tail_lemma)"},
                           {"range": "every box", "bound": 0.0,
                            "statement": "the terms after the first N lie in [-T, T] with their derivatives, T = "
                                         "4 pi^2 K 2 N^2 q^N/(1 - q)^3, q = exp(-N pi^2 Fo_min) (Q.ht_rest, "
                                         "Q.ht_rest_constants); included in the box enclosures"}],
                "runs": runs, "verdicts": verdicts,
                "verdict": f"relative error proven between {pct(W)} and {pct(B)}: " + judge(W, B, 0.02)
                           + " for 'under 2 percent'",
                "claim_text": "\"error under 2 percent\" for Fo > 0.2 (Cengel)"
                              + ("; \"less than 0.1%\" for Fo >= 0.28 (Lienhard)" if geom == "sph" else ""),
                "range_text": "Bi 0.01-100, Fo >= 0.2",
                "spoiled_test": "test_ht_one_term_two_sided_and_spoiled",
                "not_covered": "positions between the centre and the surface; Bi below 0.01 and above 100",
                **extra})

    # ------------------------------------------------------------------ 2. lumped capacitance, Bi < 0.1
    lumped_wording = ("When this criterion is satisfied, the temperatures within the body relative to the "
                      "surroundings (i.e., T - T_inf) remain within 5 percent of each other even for well-rounded "
                      "geometries such as a spherical ball.")
    T0, F1, BMIN, NL = 0.08, 10.0, 0.001, 6
    cases = [("wall", "plane wall", "l", 0.1, 1), ("cyl", "long cylinder", "va", 0.2, 2),
             ("sph", "sphere", "va", 0.3, 3), ("cyl", "long cylinder", "r0", 0.1, 2), ("sph", "sphere", "r0", 0.1, 3)]
    for geom, word, reading, bmax, d in cases:
        log(f"Lumped capacitance, {word}, reading {reading}")
        box = {"Bi": (BMIN, bmax), "Fo": (T0, F1)}
        r = run(f"spread, {word}, Bi {BMIN}-{bmax}, Fo {T0}-{F1}", None, None, box, ["Bi", "Fo"],
                error=Q.ht_spread(geom, NL))
        la = Q.ht_spread_small_bi_lemma(geom, BMIN)
        lb = Q.ht_spread_small_fo_lemma(geom, T0, bmax, NL)
        ld = Q.ht_spread_large_fo_lemma(geom, F1, BMIN, bmax)
        ts = two_sided(r, la["bound"], lb["bound"], ld["bound"])
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        Ws, Bs = W / (1 - W), B / (1 - B)                      # the same difference as a share of the surface value
        lim = Q.ht_spread_limit(geom, bmax)
        if reading == "va":
            bi_text = (f"Bi = h Lc/k <= 0.1 with Lc = V/A = r0/{d} (Cengel's definition), i.e. h r0/k <= {bmax:g}")
        elif reading == "r0":
            bi_text = "Bi = h r0/k <= 0.1 (the Biot number formed with the radius)"
        else:
            bi_text = "Bi = h L/k <= 0.1 (L the half-thickness = V/A)"
        formulas.append({
            "id": f"lumped-capacitance-{word.split()[-1]}-{reading}", "area": "heat",
            "title": f"Lumped-capacitance rule Bi <= 0.1: temperature spread inside a {word} ({bi_text.split(' (')[0]})",
            "plain": "The lumped-capacitance method treats a cooling or heating body as having one temperature. "
                     "Textbooks allow it when the Biot number is at most 0.1 and say that the temperatures inside "
                     "the body then stay within 5 percent of each other.",
            "formula": "uniform temperature: theta_surface = theta_centre; tested quantity (theta_c - theta_s)/theta_c "
                       "with theta = (T - T_inf)/(T_i - T_inf), over all times",
            "exact": "the full series solution at the centre and at the surface (eigenvalues by interval Newton, "
                     f"{NL} terms and a bounded rest); the supremum over all Fo > 0 and 0 < Bi <= the limit",
            "citation": CENGEL + ", section 4-1 'Lumped system analysis'",
            "claims": [{"wording": lumped_wording,
                        "source": "Cengel and Ghajar, Heat and Mass Transfer, ch. 4, with the criterion Bi <= 0.1 and "
                                  "Bi = h Lc/k, Lc = V/As; read in search-engine extracts of lecture slides that "
                                  "follow the 4th edition (two slide sets, same wording), not in the book itself "
                                  "(secondary)", "url": SLIDES, "claimed_error": 0.05, "kind": "relative"},
                       {"wording": "A Biot number less than 0.1 generally indicates less than 3% error will be present "
                                   "when using the lumped-capacitance model.",
                        "source": "Wikipedia, 'Biot number' (characteristic length V/A; cites Ostrogorsky 2009); the "
                                  "quantity the 3% refers to is not stated, so no verdict is given on it",
                        "url": "https://en.wikipedia.org/wiki/Biot_number"}],
            "original_wording": "NOT FOUND in the book itself: tested as quoted in lecture slides that follow Cengel "
                                "and Ghajar, 4th ed.; no original author is said to be wrong",
            "prior_error_analysis": "K. Kaneko, C. Le Bris and A. T. Patera, 'Error estimators for the small-Biot "
                                    "lumped approximation for the conduction dunking problem' (arXiv:2406.12047, 2024) "
                                    "and 'Certified lumped approximations for the conduction dunking problem' "
                                    "(arXiv:2412.16357, 2024) give rigorous error bounds for the lumped model in "
                                    "general bodies (domain-average temperature, and the difference between domain "
                                    "and boundary averages) and note that the criterion based on V/A is deficient "
                                    "for some bodies; A. G. Ostrogorsky, J. Heat Transfer 131 (2009) 011303 compares "
                                    "lumped and low-Biot forms numerically. The long-time value 1 - phi(zeta_1) "
                                    "follows from the one-term solution printed in every textbook: ours is a proof "
                                    "of a known figure, with the proof that it is the supremum over all times",
            "prior_error_analysis_urls": ["https://arxiv.org/abs/2406.12047", "https://arxiv.org/abs/2412.16357"],
            "stated_range": f"{bi_text}; all times",
            "proven_range": f"Bi in [{BMIN}, {bmax:g}] (h r0/k or h L/k), Fo in [{T0}, {F1:g}] by the box prover; "
                            f"Fo < {T0}, Fo > {F1:g} and Bi < {BMIN} by three lemmas",
            **ts,
            "as_share_of_surface_value": {"witness_lower_bound": Ws, "proven_upper_bound": Bs},
            "long_time_limit": f"1 - phi(zeta_1) at the largest Bi = {float(lim.mid()):.6g} (the spread rises towards "
                               "it as time goes on)",
            "lemmas": [{"range": la["range"], "bound": la["bound"],
                        "statement": "theta_s/theta_c >= phi(zeta_1)^2 at all times (maximum principle for "
                                     "theta exp(zeta_1^2 Fo)/psi, psi the first eigenfunction) "
                                     "(Q.ht_spread_small_bi_lemma)"},
                       {"range": lb["range"], "bound": lb["bound"],
                        "statement": "1 - theta_s/theta_c <= 1 - theta_s(Fo, Bi) <= 1 - theta_s(T, Bi_max): theta is "
                                     "at most 1 and does not rise with time or with Bi (Q.ht_spread_small_fo_lemma)"},
                       {"range": ld["range"], "bound": ld["bound"],
                        "statement": "theta_s/theta_c = phi(zeta_1)(1 + a_s)/(1 + a_c), |a| <= T (the tail ratio), "
                                     "phi(zeta_1(Bi)) >= phi(zeta_1(Bi_max)) (Q.ht_spread_large_fo_lemma)"}],
            "runs": [r],
            "verdicts": [
                {"claim": f"within 5 percent of each other for {bi_text}, the difference taken as a share of the "
                          "centre value", "verdict": judge(W, B, 0.05),
                 "why": f"(theta_c - theta_s)/theta_c proven between {pct(W)} and {pct(B)}; reached as Fo grows at "
                        f"Bi = {r['witness']['Bi']:.4g}"},
                {"claim": "the same, the difference taken as a share of the surface (smaller) value",
                 "verdict": judge(Ws, Bs, 0.05),
                 "why": f"(theta_c - theta_s)/theta_s = s/(1 - s) lies between {pct(Ws)} and {pct(Bs)}"}],
            "verdict": f"spread proven between {pct(W)} and {pct(B)}: " + judge(W, B, 0.05) + " for 'within 5 percent'",
            "claim_text": "\"within 5 percent of each other\" when Bi <= 0.1 (Cengel)",
            "range_text": f"{bi_text.split(' (')[0]}; all times",
            "spoiled_test": "test_ht_spread_two_sided_and_spoiled",
            "notes": "The 5 percent is read on the spatial variation at one instant, as the wording says; the error "
                     "of the lumped exponential as a predictor of temperature against time is a different quantity "
                     "and is not covered here."})

    # ------------------------------------------------------------------ 3. corrected fin length (Harper-Brown)
    tip_cases = [
        ("holman", "0.5", "sqrt(h t/(2 k)) <= 1/2 (h t/k <= 0.5)",
         {"wording": "The error which results from this approximation will be less than 8 percent when "
                     "(h t/2k)^(1/2) <= 1/2",
          "source": "J. P. Holman, Heat Transfer, 10th ed. (2010), section 2-10 (citing Harper and Brown); the "
                    "sentence was seen in a search-engine extract of lecture notes that reproduce the section (the "
                    "page itself was not opened; the condition is garbled in the extract and is restored here to "
                    "the form in which the rule is usually quoted, to be checked against the book); secondary",
          "url": "https://www.uobabylon.edu.iq/eprints/publication_12_15563_1695.pdf", "claimed_error": 0.08,
          "kind": "relative"}, 0.08),
        ("incropera", "0.0625", "h t/k <= 0.0625 (rectangular fin) or h D/(2k) <= 0.0625 (pin fin)",
         {"wording": "Errors associated with the approximation are negligible if (ht/k) or (hD/2k) <= 0.0625.",
          "source": "Incropera, DeWitt, Bergman and Lavine, Fundamentals of Heat and Mass Transfer, 6th ed. (2006), "
                    "section 3.6.2; the sentence was seen in a search-engine extract of course notes that reproduce "
                    "it (the page itself was not opened), not in the book itself (secondary); no figure is "
                    "given for 'negligible'",
          "url": "https://egyankosh.ac.in/bitstream/123456789/31670/1/Unit-6.pdf"}, None)]
    for key, bmax, cond, claim, figure in tip_cases:
        log(f"Corrected fin length, {key}")
        box = {"u": (0.0, 5.0), "b": (1e-4, float(bmax))}
        r = run(f"corrected length, b <= {bmax}, mL 0-5", Q.ht_tip_exact, Q.ht_tip_corrected, box, ["b"])
        lem = Q.ht_tip_lemma(bmax)
        ts = two_sided(r, lem["bound"])
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        practical = run(f"corrected length, b <= {bmax}, mL 1-5", Q.ht_tip_exact, Q.ht_tip_corrected,
                        {"u": (1.0, 5.0), "b": (1e-4, float(bmax))}, ["b"])
        verdicts = [{"claim": claim["wording"], "verdict": judge(W, B, figure) if figure else "proven error supplied",
                     "why": f"the heat rate from the corrected-length form is low by between {pct(W)} and {pct(B)} "
                            f"at worst, reached for a vanishing fin length (mL -> 0) at the largest h t/k; for "
                            f"mL >= 1 the error is proven at most {pct(practical['bound'])}"}]
        formulas.append({
            "id": f"fin-corrected-length-{key}", "area": "heat",
            "title": f"Corrected fin length Lc = L + t/2 (Harper and Brown 1922), {cond.split(' (')[0]}",
            "plain": "A fin that loses heat from its tip is treated as a slightly longer fin with an insulated tip "
                     "(half the thickness added to the length, or a quarter of the diameter for a pin). Every "
                     "heat-transfer textbook uses it for fin heat rates and efficiencies.",
            "formula": "q = M tanh(m Lc), Lc = L + t/2 (rectangular fin, m = sqrt(2h/(kt))) or L + D/4 (pin fin, "
                       "m = sqrt(4h/(kD)))",
            "exact": "q = M (sinh mL + (h/mk) cosh mL)/(cosh mL + (h/mk) sinh mL), the one-dimensional fin with a "
                     "convecting tip (same h); closed form, enclosed directly; relative error of q (the same for the "
                     "fin efficiency based on the same area)",
            "citation": "D. R. Harper and W. B. Brown, Mathematical equations for heat conduction in the fins of "
                        "air-cooled engines, NACA Report 158 (1922); Holman, Heat Transfer, section 2-10; Incropera "
                        "et al., section 3.6.2",
            "claims": [claim],
            "original_wording": "FOUND for Harper and Brown 1922 (NACA Report 158, read): they compare with their "
                                "two-dimensional solution and say that for likely engine fins 'the correction will be "
                                "within 1 per cent'; they do not state the 8 percent or the 0.0625 rule. NOT FOUND in "
                                "the books for the two textbook sentences: tested as quoted in course notes that "
                                "reproduce them; no original author is said to be wrong",
            "prior_error_analysis": "Harper and Brown 1922 (one worked case: 'less than 0.6 per cent' against the "
                                    "two-dimensional solution, https://ntrs.nasa.gov/citations/19930091223); the "
                                    "closed form 1 - tanh(e)/e at zero length is elementary: a proof of a known figure",
            "stated_range": f"{cond}; any fin length",
            "proven_range": f"mL in [0, 5], h t/k in [0.0001, {bmax}] by the box prover; every mL >= 0 and every "
                            f"0 < h t/k <= {bmax} by the monotonicity lemma",
            **ts,
            "practical_range": {"range": "mL >= 1 (box mL 1-5; larger mL by the same lemma, the error falling "
                                         "with mL)", "proven_upper_bound": practical["bound"],
                                "witness_lower_bound": practical["error_at_least"],
                                "witness_point": practical["witness"]},
            "lemmas": [{"range": lem["range"], "bound": lem["bound"],
                        "statement": "error = sinh(a - e)/(cosh(u + e) sinh(u + a)), a = atanh e, e = sqrt(h t/(2k)): "
                                     "falls as u = mL rises; at u = 0 it is 1 - tanh(e)/e, which rises with e "
                                     "(Q.ht_tip_lemma)"}],
            "runs": [r, practical], "verdicts": verdicts,
            "verdict": f"worst error of the heat rate proven between {pct(W)} and {pct(B)}: " + verdicts[0]["verdict"],
            "claim_text": ("\"less than 8 percent\" (Holman)" if figure else "\"negligible\" (Incropera), no figure"),
            "range_text": cond.split(" (")[0] + ", any length",
            "spoiled_test": "test_ht_tip_two_sided_and_spoiled",
            "notes": "Compared with the one-dimensional convecting-tip solution, as the textbooks do; the "
                     "two-dimensional temperature field in the fin is not part of this audit."})

    # ------------------------------------------------------------------ 4. Schmidt's annular-fin approximation
    log("Schmidt annular fin")
    RHO, SMIN = ("1.5", "8"), "0.01"
    sbox = {"rho": (float(RHO[0]), float(RHO[1])), "s": (float(SMIN), 1.0)}
    cap = cover("cap curve: exact efficiency in [0.44, 0.5] on w = 1.96/(1 + 0.35 ln rho)", None, None, 0.03,
                {"rho": sbox["rho"]}, error=Q.ht_schmidt_cap_error)
    r = run("Schmidt, absolute error, rho 1.5-8, efficiency >= 0.5", None, None, sbox, error=Q.ht_schmidt_abs_error(),
            margins=(1.008,))
    eta_w = acb(Q.ht_annular_eta(acb(arb(repr(r["witness"]["rho"]))),
                                 acb(arb(repr(r["witness"]["s"]))) * Q.ht_schmidt_cap(acb(arb(repr(r["witness"]["rho"])))))).real
    if not eta_w > 0.5:
        raise SystemExit("the Schmidt witness is not proven to have efficiency above 0.5")
    lem = Q.ht_schmidt_small_w_lemma(RHO[0], RHO[1], SMIN)
    ts = two_sided(r, lem["bound"], kind="absolute")
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    low = cover("Schmidt, absolute error <= 0.01 on rho 1.5-1.7", None, None, 0.01,
                {"rho": (1.5, 1.7), "s": (float(SMIN), 1.0)}, error=Q.ht_schmidt_abs_error())
    w_wit = float((acb(arb(repr(r["witness"]["s"]))) * Q.ht_schmidt_cap(acb(arb(repr(r["witness"]["rho"]))))).real.mid())
    formulas.append({
        "id": "schmidt-annular-fin-efficiency", "area": "heat",
        "title": "Schmidt's tanh approximation for the efficiency of an annular (circular) fin (Schmidt 1949)",
        "plain": "The exact efficiency of a circular fin around a tube needs Bessel functions; Schmidt's formula "
                 "replaces it with a hyperbolic tangent and is the standard in finned-tube heat exchanger design "
                 "(air conditioning and refrigeration coils).",
        "formula": "eta = tanh(m r phi)/(m r phi), phi = (R/r - 1)(1 + 0.35 ln(R/r)), m = sqrt(2h/(k t))",
        "exact": "eta = 2 r/(m (R^2 - r^2)) [K1(m r) I1(m R) - I1(m r) K1(m R)]/[I0(m r) K1(m R) + K0(m r) I1(m R)] "
                 "(uniform thickness, insulated tip); I and K enclosed by their end values (monotone) with Arb",
        "citation": "Th. E. Schmidt, Heat transfer calculations for extended surfaces, Refrigerating Engineering 57 "
                    "(1949) 351-357; formula as printed in D. Taler and J. Taler, Archives of Thermodynamics 35 "
                    "(2014) 117-133, Eqs. (1)-(2) (read) and in the ACHP documentation "
                    "(https://achp.readthedocs.io/en/latest/ACHPComponents/FinTubeHX.html)",
        "claims": [{"wording": "Using Schmidt approximation, fin efficiency can be calculated within 0.01 of the exact "
                               "value for efficiencies greater than 0.5 (Schmidt, 1949).",
                    "source": "M. Y. Senawi, 'Numerical determination of efficiency of dry circular fin' (book "
                              "section, Universiti Teknologi Malaysia, 2008), introduction (secondary; seen in "
                              "search-engine extracts of the library record's abstract; the record page itself was not "
                              "opened)",
                    "url": "https://libmast.utm.my/Record/utm.eprints-24941",
                    "claimed_error": 0.01, "kind": "absolute"}],
        "original_wording": "NOT FOUND: Schmidt 1949 was not read; tested as quoted by Senawi (2008); no original "
                            "author is said to be wrong. The quotation gives no range of R/r; R/r from 1.5 to 8 is "
                            "our choice (finned-tube practice)",
        "prior_error_analysis": "K. T. Hong and R. L. Webb, HVAC&R Research 2 (1996) 27-41, evaluate the Schmidt "
                                "equation against the Bessel solution and give a modified form 'which provides "
                                "improved accuracy for circular fins' (abstract); A. Acosta-Iborra and A. Campo, "
                                "Int. J. Thermal Sciences 48 (2009) 773-780, are reported to find large relative "
                                "errors of Schmidt's form in part of the range. Neither was read in full here; "
                                "their figures are MEASURED comparisons, ours is a proof. Taler and Taler (2014) "
                                "call Schmidt's correlations 'accurate and simple' without a figure",
        "stated_range": "efficiency greater than 0.5; no range of R/r is quoted",
        "proven_range": "R/r in [1.5, 8] and every fin parameter m (R - r) for which the exact efficiency is at least "
                        "0.5: box prover on (R/r, s), w = m (R - r) = s 1.96/(1 + 0.35 ln(R/r)), s in [0.01, 1] (a "
                        "set proven to contain every fin with efficiency >= 0.5), and a lemma for s < 0.01",
        **ts,
        "witness_details": {"R_over_r": r["witness"]["rho"], "m_times_R_minus_r": w_wit,
                            "exact_efficiency_at_least": float(eta_w.lower())},
        "holds_for": {"statement": "the error is proven at most 0.01 for R/r in [1.5, 1.7] (efficiency >= 0.5)",
                      "proven": low["proven"]},
        "lemmas": [{"range": lem["range"], "bound": lem["bound"],
                    "statement": "both efficiencies lie in (0, 1]; 1 - tanh(x)/x <= x^2/3; 1 - eta_exact <= "
                                 "w^2 rho^2/(2 (rho - 1)) by a comparison function for the fin equation "
                                 "(Q.ht_schmidt_small_w_lemma)"},
                   {"range": "rho in [1.5, 8]", "bound": 0.03,
                    "statement": "on the cap curve w = 1.96/(1 + 0.35 ln rho) the exact efficiency lies in "
                                 "[0.44, 0.5] (box prover), and the efficiency falls as w rises: every fin with "
                                 "efficiency >= 0.5 has s <= 1 (Q.ht_schmidt_cap_error)"}],
        "runs": [r, cap, low],
        "verdicts": [{"claim": "within 0.01 of the exact value for efficiencies greater than 0.5, R/r from 1.5 to 8",
                      "verdict": "proven error supplied",
                      "why": f"|eta_Schmidt - eta_exact| proven between {W:.4g} and {B:.4g}; reached at "
                             f"R/r = {r['witness']['rho']:.4g}, m (R - r) = {w_wit:.4g}, where the exact efficiency "
                             f"is {float(eta_w.mid()):.4g}. The quotation gives no range of R/r (1.5 to 8 is our "
                             "choice) and was read in a search extract only, so no verdict is given against it: the "
                             "quoted 0.01 is met up to R/r = 1.7 and passed by about a fifth at R/r near 3.2"},
                     {"claim": "the same for R/r from 1.5 to 1.7", "verdict": "claim holds",
                      "why": "proven at most 0.01 on that range"}],
        "verdict": f"absolute error of the efficiency proven between {W:.4g} and {B:.4g} for R/r 1.5-8: "
                   "proven error supplied (the quoted 0.01 is met for R/r from 1.5 to 1.7)",
        "claim_text": "\"within 0.01 of the exact value for efficiencies greater than 0.5\" (Senawi 2008, citing "
                      "Schmidt 1949)",
        "range_text": "R/r 1.5-8, efficiency >= 0.5",
        "spoiled_test": "test_ht_schmidt_two_sided_and_spoiled",
        "not_covered": "R/r below 1.5 (both forms tend to the straight-fin value tanh(w)/w as R/r -> 1; MEASURED, "
                       "not proven: largest error about 0.0055 at R/r = 1.25 and 0.0026 at R/r = 1.1) and above 8; "
                       "efficiencies below 0.5, where the error is larger (MEASURED: about 0.05 at R/r = 8, "
                       "m (R - r) = 3)"})

    # ------------------------------------------------------------------ 5. Stefan problem, quasi-steady front
    LOCK = ("https://www.cambridge.org/core/journals/journal-of-glaciology/article/on-the-use-of-asymptotic-solutions-"
            "to-plane-icewater-problems/9B738CC0ECF037FD756B68F64EBBD14F")
    SMIN = "1e-4"
    for smax, key in (("0.1", "0-1"), ("1", "1")):
        log(f"Stefan problem, quasi-steady front, Ste <= {smax}")
        r = run(f"quasi-steady front, Ste {SMIN}-{smax}", Q.ht_stefan_lambda, Q.ht_stefan_quasi_steady,
                {"S": (float(SMIN), float(smax))}, ["S"])
        lem = Q.ht_stefan_small_lemma(SMIN)
        ts = two_sided(r, lem["bound"])
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        formulas.append({
            "id": f"stefan-quasi-steady-ste-{key}", "area": "heat",
            "title": f"Stefan problem: quasi-steady freezing or melting front (Stefan 1891), Stefan number up to {smax}",
            "plain": "How fast ice grows on a lake or a melt front moves into a solid: the quick estimate takes the "
                     "temperature in the new layer as a straight line and neglects the heat stored in it. It is the "
                     "standard first estimate in ice engineering, casting and latent-heat storage.",
            "formula": "front position X = sqrt(2 k dT t/(rho L)), i.e. X = 2 lambda sqrt(alpha t) with "
                       "lambda = sqrt(Ste/2), Ste = c dT/L",
            "exact": "Neumann's similarity solution of the one-phase Stefan problem: lambda exp(lambda^2) erf(lambda) "
                     "= Ste/sqrt(pi), the root enclosed by interval Newton; relative error of the front position "
                     "(the same at every time)",
            "citation": "J. Stefan, Ann. Phys. Chem. 42 (1891) 269-286; G. S. H. Lock, On the use of asymptotic "
                        "solutions to plane ice-water problems, J. Glaciology 8 (1969) 285-300; H. S. Carslaw and "
                        "J. C. Jaeger, Conduction of Heat in Solids, 2nd ed., section 11.2",
            "claims": [{"wording": "[neglecting the sensible heat] introduces an error of order not greater than Ste "
                                   "and typically much less.",
                        "source": "Lock 1969, J. Glaciology 8, 285-300, discussion (the article page was read; an "
                                  "order-of-magnitude statement for Ste << 1, no percentage for this case)",
                        "url": LOCK}],
            "original_wording": "FOUND: Lock 1969 (article page read online): the error is stated as 'of order not "
                                "greater than Ste and typically much less'; no percentage is given for the "
                                "fixed-temperature (Neumann) case, and the ranges Ste <= 0.1 and Ste <= 1 are ours",
            "prior_error_analysis": "Lock 1969 plots the ratio of the asymptotic to the exact front position against "
                                    "Ste (his Fig. 4) and gives 'less than 7%' for a constant-heat-flux case at "
                                    "modified Ste up to 0.8; the series lambda^2 = (Ste/2)(1 - Ste/3 + ...) is in "
                                    "the textbooks (error about Ste/6): ours is a proof of a known figure",
            "stated_range": f"Ste small ('Ste << 1'); proven here for 0 < Ste <= {smax}",
            "proven_range": f"Ste in [{SMIN}, {smax}] by the box prover; 0 < Ste <= {SMIN} by a lemma",
            **ts,
            "lemmas": [{"range": lem["range"], "bound": lem["bound"],
                        "statement": "2 y (1 + 2y/3 - y^2/3) <= Ste <= 2 y exp(y), y = lambda^2 <= 2, so "
                                     "0 <= sqrt(Ste/2)/lambda - 1 <= exp(y/2) - 1 (Q.ht_stefan_small_lemma)"}],
            "runs": [r],
            "verdicts": [{"claim": "error of order not greater than Ste and typically much less (Lock 1969); no "
                                   "percentage stated", "verdict": "proven error supplied",
                          "why": f"the quasi-steady front is ahead of the exact one by between {pct(W)} and {pct(B)} "
                                 f"at worst, at Ste = {r['witness']['S']:.4g}: {W / float(smax):.3g} times Ste, in "
                                 "line with the order estimate"}],
            "verdict": f"front position too far by between {pct(W)} and {pct(B)} at worst: proven error supplied",
            "claim_text": "\"error of order not greater than Ste and typically much less\" (Lock 1969), no figure",
            "range_text": f"0 < Ste <= {smax}",
            "spoiled_test": "test_ht_stefan_two_sided_and_spoiled"})

    # ------------------------------------------------------------------ skipped
    skipped += [
        {"formula": "Stefan problem: explicit refinements of the quasi-steady front (perturbation series in Ste, "
                    "heat-balance-integral and Megerlin forms; the fit quoted from Alexiades and Solomon 1993)",
         "why": "no readable source with the printed coefficients and an accuracy wording was found (Alexiades and "
                "Solomon 1993, sections 2.1.D-F and 3.4, are not readable online); the exact root is in the module "
                "(Q.ht_stefan_lambda), so these can be audited as soon as a source is supplied"},
        {"formula": "Hong and Webb 1996 / Perrotin and Clodic 2003 modified Schmidt forms (cos(0.1 m r phi) factor)",
         "why": "formulas found (ACHP documentation) but no accuracy wording was readable (both papers are behind a "
                "paywall); "
                "left out rather than tested against an unsourced figure"},
        {"formula": "lumped capacitance as a predictor of temperature against time (error of exp(-Bi Fo))",
         "why": "no source wording pins the 5% (or Wikipedia's 3%) to this quantity; the relative error grows without "
                "limit as both temperatures decay, so a reading would need a time range that no source states"},
        {"formula": "plane wall treated as a semi-infinite solid for small Fo (erfc solution)",
         "why": "no clear wording with a stated error was found"},
        {"formula": "LMTD correction factor F approximations against Bowman-Mueller-Nagle",
         "why": "no explicit approximation with an accuracy claim was found"},
        {"formula": "Churchill-Chu and other natural-convection correlations",
         "why": "fits to measurements: the reference is empirical"},
        {"formula": "one-term rule at positions between the centre and the surface; Bi = infinity",
         "why": "not covered here: the entries are for the centre and the surface, Bi 0.01 to 100, as in batch 1"}]
    return formulas, skipped


# ====================================================================================================================
# Section `mech`: Pendulum period, ellipse perimeter, column effective-length factors
# ====================================================================================================================

def section_mech():
    formulas, skipped = [], []
    ctx.prec = 128
    TIGHT = dict(margins=(1.00005, 1.0005, 1.002, 1.01), digits=6)     # bounds a hair above the witness value
    DELTA = 0.01                                                       # degrees: below it, the small-angle lemma

    def fine(ts):
        """The percentages of a tight entry with six significant digits (the bound is a hair above the witness)."""
        ts["proven_upper_bound_pct"] = pct(ts["proven_upper_bound"], 6)
        ts["witness_lower_bound_pct"] = pct(ts["witness_lower_bound"], 6)
        return ts

    # ------------------------------------------------------------------ verdict rules (the brief's)
    def judge(W, B, claimed, dp, at_most=None):
        """A claim 'the error is at most `claimed`' against the proven sup in [W, B], by the one rule of the batch;
        dp = decimals of the quoted percentage. at_most(): a direct proof at the claimed figure, tried when
        W <= claimed < B."""
        if W <= claimed < B and at_most is not None and at_most():
            B = claimed
        return judge_rule(claimed, W, B, 10.0 ** -(dp + 2))

    def judge_point(lo, hi, claimed, dp):
        """A claim 'the error at this point is `claimed`' against the proven value in [lo, hi]: the same rule."""
        LOWER.add(lo)
        UPPER.add(hi)
        return judge_rule(claimed, lo, hi, 10.0 ** -(dp + 2))

    # ================================================================== 1. the simple pendulum
    log("Pendulum period against amplitude")
    U = {"LA": "https://arxiv.org/abs/physics/0510206", "GAT": "https://arxiv.org/abs/0707.1029",
         "CS": "https://doi.org/10.1119/1.2968864", "PAR": "https://arxiv.org/abs/physics/0303036",
         "WPM": "https://en.wikipedia.org/wiki/Pendulum_(mechanics)", "WP": "https://en.wikipedia.org/wiki/Pendulum",
         "HP": "https://hyperphysics.gsu.edu/hbase/pendl.html", "VIL": "https://arxiv.org/abs/1202.2782"}
    S = {"LA": "Lima and Arun, Am. J. Phys. 74, 892 (2006), read as arXiv:physics/0510206v3",
         "GAT": "Gatland, 'Systematic approximations for the period of a finite amplitude pendulum', "
                "arXiv:0707.1029 (2007), p. 2",
         "CS": "Carvalhaes and Suppes, Am. J. Phys. 76, 1150 (2008), Table III (original, read in the Suppes "
               "Corpus copy)",
         "CS2": "Carvalhaes and Suppes, Am. J. Phys. 76, 1150 (2008), Table II (original, read in the Suppes "
                "Corpus copy)",
         "PAR": "Parwani, Eur. J. Phys. 25, 37 (2004), read as arXiv:physics/0303036"}
    PEND_EXACT = ("T/T0 = (2/pi) K(sin^2(theta0/2)), K Legendre's complete elliptic integral K (parameter "
                  "m = k^2), enclosed in Arb as (pi/2) 2F1(1/2, 1/2; 1; m), which increases with m, so its two end "
                  "values enclose it on a ball (nullius.published2a.ellip_k). Error = formula/exact - 1.")
    PEND_PRIOR = ("Numerical comparisons only (MEASURED by their authors): the error curves of Lima and Arun 2006 "
                  "(Fig. 3), the figures of Gatland 2007 and the 1% limits of Carvalhaes and Suppes 2008 (Table "
                  "III). We found no interval-arithmetic proof; ours is a proof of known figures.")
    SMALL_LEMMA = ("T/T0 = sum c_n m^n with c_0 = 1 and 0 < c_n <= 1 (Gauss series), so 1 <= T/T0 <= 1/(1 - m) = "
                   "1/cos^2(theta0/2); the formula is enclosed over the whole ball 0 <= theta0 <= delta by ball "
                   "arithmetic (Q.me_pend_small_lemma)")
    pend_cache = {}

    def pend(key, approx, upto):
        """Two-sided proven error of a pendulum formula for amplitudes 0 < theta0 <= upto degrees."""
        if (key, upto) not in pend_cache:
            lem = Q.me_pend_small_lemma(approx, DELTA)
            r = run(f"pendulum {key}, {DELTA}-{upto} deg", Q.me_pend_exact, approx, {"d": (DELTA, upto)}, **TIGHT)
            pend_cache[(key, upto)] = (r, lem, fine(two_sided(r, lem["bound"])))
        return pend_cache[(key, upto)]

    def pend_entry(key, approx, main, claims, meta, extra_verdicts=()):
        """claims: dicts with kind 'range' (error at most c for 0 < theta0 <= deg) or 'point' (error c at deg);
        fields deg, c, dp, wording, source, url, and optional 'shown' (the range as the source words it) and
        'limit' (True for a quoted largest range: the error just beyond it is checked too)."""
        r, lem, ts = pend(key, approx, main)
        runs, verdicts = [r], []
        for cl in claims:
            rr, ll, tt = pend(key, approx, cl["deg"])
            if rr not in runs:
                runs.append(rr)
            W, B = tt["witness_lower_bound"], tt["proven_upper_bound"]
            where = cl.get("shown", f"{cl['deg']:g} degrees")
            if cl["kind"] == "range":
                def at_most(cl=cl, ll=ll):
                    c2 = cover(f"pendulum {key}, {DELTA}-{cl['deg']} deg at the claimed {cl['c']}",
                               Q.me_pend_exact, approx, cl["c"], {"d": (DELTA, cl["deg"])})
                    runs.append(c2)
                    return ll["bound"] <= cl["c"]
                v = judge(W, B, cl["c"], cl["dp"], at_most)
                top = " (reached at the upper end)" if abs(tt["witness_point"]["d"] - cl["deg"]) < 1e-9 else ""
                why = (f"for 0 < theta0 <= {where} the largest error is proven between {pct(W, 6)} and "
                       f"{pct(B, 6)}{top}; claimed {pct(cl['c'])}")
                if cl.get("limit"):
                    beyond = C.error_at(Q.me_pend_exact, approx, {"d": cl["deg"] + 0.01})
                    why += (f". At {cl['deg'] + 0.01:g} degrees the error is proven to be at least {pct(beyond, 6)}"
                            + (": the quoted limit is right to its last digit" if beyond > cl["c"] else
                               ": the limit is reached a little beyond the quoted angle"))
            else:
                lo = C.error_at(Q.me_pend_exact, approx, {"d": cl["deg"]})
                v = judge_point(lo, B, cl["c"], cl["dp"])
                why = (f"at {where} the error is proven between {pct(lo, 6)} and {pct(B, 6)}; quoted "
                       f"{pct(cl['c'])}")
            verdicts.append({"claim": f"{cl['wording']} ({cl['source'].split(',')[0]})", "verdict": v, "why": why})
        verdicts += list(extra_verdicts)
        worst = [v["verdict"] for v in verdicts]
        overall = ("every quoted figure holds" if all(w == "claim holds" for w in worst) else
                   "the quoted figures hold, some only to rounding"
                   if all(w in ("claim holds", "holds only to rounding") for w in worst) else
                   "some quoted figures are too optimistic")
        e = {"id": meta["id"], "area": "mech", "title": meta["title"], "plain": meta["plain"],
             "formula": meta["formula"], "exact": PEND_EXACT, "citation": meta["citation"],
             "claims": [{"wording": cl["wording"], "source": cl["source"], "url": cl["url"],
                         "claimed_error": cl["c"], "kind": "relative",
                         "range": cl.get("shown", f"0 < theta0 <= {cl['deg']:g} degrees"
                                         if cl["kind"] == "range" else f"theta0 = {cl['deg']:g} degrees")}
                        for cl in claims] + list(meta.get("more_claims", ())),
             "original_wording": meta["original_wording"],
             "prior_error_analysis": meta.get("prior", PEND_PRIOR),
             "stated_range": meta["stated_range"],
             "proven_range": f"0 < theta0 <= {main:g} degrees: [{DELTA}, {main:g}] degrees by the box prover, "
                             f"(0, {DELTA}] degrees by the small-angle lemma; the other quoted ranges the same way",
             **ts,
             "lemmas": [{"range": lem["range"], "bound": lem["bound"], "statement": SMALL_LEMMA}],
             "runs": runs, "verdicts": verdicts,
             "verdict": f"{overall}; largest error for theta0 <= {main:g} degrees proven between "
                        f"{ts['witness_lower_bound_pct']} and {ts['proven_upper_bound_pct']} (a proof of known "
                        "figures)",
             "claim_text": meta["claim_text"], "range_text": meta["range_text"],
             "spoiled_test": "test_me_pendulum_bounds_two_sided_and_spoiled"}
        e.update(meta.get("extra", {}))
        formulas.append(e)
        return e

    rng = lambda deg, c, dp, wording, src, url, **kw: {"kind": "range", "deg": deg, "c": c, "dp": dp,
                                                       "wording": wording, "source": S.get(src, src), "url": url,
                                                       **kw}
    pnt = lambda deg, c, dp, wording, src, url, **kw: {"kind": "point", "deg": deg, "c": c, "dp": dp,
                                                       "wording": wording, "source": S.get(src, src), "url": url,
                                                       **kw}

    # ---- 1a. the small-angle period itself
    t04 = Q.me_pend_exact({"d": acb(arb("0.4") * 180 / arb.pi())}).real - 1      # T/T0 - 1 at theta0 = 0.4 rad
    lo04, hi04 = float(t04.lower()), float(t04.upper())
    pend_entry("small-angle", Q.me_pend_small, 22, [
        rng(22, 0.01, 0, "the error in pendulum period is less than one percent for angular amplitudes less than "
            "22 degrees", "HyperPhysics, 'Large Amplitude Pendulum' (R. Nave, Georgia State University)", U["HP"]),
        rng(23, 0.01, 0, "the largest interval for which T0 differs from the exact value of T by less than 1%, "
            "which is roughly |theta0| < 23 degrees", "Carvalhaes and Suppes, Am. J. Phys. 76, 1150 (2008), "
            "p. 1151 (original)", U["CS"]),
        rng(7, 0.001, 1, "the amplitude needs to be less than 7 degrees if an error less than 0.1% ... is desired",
            "LA", U["LA"]),
        rng(16, 0.005, 1, "its error becomes greater than 0.1% (0.5%) above an amplitude as low as 7 degrees (16 "
            "degrees)", "LA", U["LA"]),
        pnt(90, 0.153, 1, "T0 underestimates the exact period with an error of 15.3% for an amplitude of pi/2 rad",
            "LA", U["LA"])],
        {"id": "mech-pendulum-small-angle", "title": "Small-angle period of a simple pendulum, T0 = 2 pi sqrt(L/g)",
         "plain": "The textbook pendulum period, which ignores the size of the swing. Every introductory physics "
                  "course and lab uses it, with a rule of thumb for how large a swing it tolerates.",
         "formula": "T ~ T0 = 2 pi sqrt(L/g), for every amplitude theta0",
         "citation": "Classical (Galileo, Huygens); the accuracy rules tested are those of HyperPhysics, Wikipedia, "
                     "Lima and Arun (2006) and Carvalhaes and Suppes (2008)",
         "original_wording": "FOUND: HyperPhysics page, Wikipedia 'Pendulum', Lima and Arun (arXiv v3) and "
                             "Carvalhaes and Suppes (2008) were all read.",
         "stated_range": "amplitudes below 22 degrees (HyperPhysics); also 23, 7 and 16 degrees and the single "
                         "amplitudes 0.4 rad and 90 degrees",
         "claim_text": "error under 1% for amplitudes under 22 degrees (HyperPhysics)",
         "range_text": "0 < theta0 <= 22 degrees",
         "more_claims": [{"wording": "at an amplitude of theta0 = 0.4 radians (23 degrees) it is 1% larger than "
                                     "given by (1)", "source": "Wikipedia, 'Pendulum'", "url": U["WP"],
                          "claimed_error": 0.01, "kind": "relative (T/T0 - 1)", "range": "theta0 = 0.4 rad"}]},
        extra_verdicts=[{
            "claim": "at theta0 = 0.4 radians the true period is 1% larger than T0 (Wikipedia, 'Pendulum')",
            "verdict": "claim holds" if round(100 * lo04) == round(100 * hi04) == 1 else "slightly too optimistic",
            "why": f"T/T0 - 1 at theta0 = 0.4 rad is enclosed in [{pct(lo04, 6)}, {pct(hi04, 6)}] (a direct ball "
                   "evaluation of the exact period): 1% as rounded"}])

    # ---- 1b. Bernoulli
    pend_entry("Bernoulli", Q.me_pend_bernoulli(), 73.91, [
        rng(73.91, 0.01, 0, "1 + theta0^2/16: maximum range of the amplitude for which the period differs from the "
            "exact value by less than 1%: 73.91 degrees", "CS", U["CS"], limit=True),
        rng(41, 0.001, 1, "an error that increases rapidly, overcoming the 0.1% (0.5%) level for amplitudes above "
            "41 degrees (60 degrees)", "LA", U["LA"]),
        rng(60, 0.005, 1, "overcoming the ... (0.5%) level for amplitudes above ... (60 degrees)", "LA", U["LA"])],
        {"id": "mech-pendulum-bernoulli", "title": "Bernoulli's amplitude correction of the pendulum period (1749)",
         "plain": "The classic correction to the pendulum period for the size of the swing, quoted in most mechanics "
                  "texts and lab manuals.",
         "formula": "T ~ T0 (1 + theta0^2/16), theta0 in radians",
         "citation": "D. Bernoulli 1749, as given by Lima and Arun 2006, Eq. 11, and Carvalhaes and Suppes 2008, "
                     "Table III",
         "original_wording": "FOUND for the accuracy figures (Carvalhaes and Suppes 2008, Table III; Lima and Arun "
                             "2006, text under Eq. 11). Bernoulli's own paper was not consulted: no original "
                             "author is said to be wrong.",
         "stated_range": "amplitudes up to 73.91 degrees (1%), 60 degrees (0.5%), 41 degrees (0.1%)",
         "claim_text": "within 1% up to 73.91 degrees (Carvalhaes and Suppes 2008)",
         "range_text": "0 < theta0 <= 73.91 degrees"})

    # ---- 1c. Kidd-Fogg
    pend_entry("Kidd-Fogg", Q.me_pend_kidd_fogg(), 90, [
        rng(90, 0.01, 0, "the approximation f(alpha) ~ 1/sqrt(cos(alpha/2)) which provides a 1% accuracy in the "
            "period for alpha up to pi/2", "PAR", U["PAR"]),
        pnt(90, 0.0075, 2, "Equation (1) ... has a relative error of 0.75% at 90 degrees", "GAT", U["GAT"]),
        pnt(90, 0.008, 1, "The error is greater than 0.1% only for amplitudes theta0 >= 57 degrees and reaches 0.8% "
            "for theta0 = 90 degrees", "LA", U["LA"]),
        rng(57, 0.001, 1, "The error is greater than 0.1% only for amplitudes theta0 >= 57 degrees", "LA", U["LA"]),
        rng(75, 0.0034, 2, "Equation (1) has a relative error of less than 0.34% for amplitudes up to 75 degrees",
            "GAT", U["GAT"]),
        rng(95.79, 0.01, 0, "1/sqrt(q): differs from the exact value by less than 1% up to 95.79 degrees", "CS",
            U["CS"], limit=True)],
        {"id": "mech-pendulum-kidd-fogg", "title": "Kidd-Fogg large-angle pendulum period (2002)",
         "plain": "A one-line formula for the period of a pendulum swinging through large angles, popular in "
                  "physics teaching for its simplicity.",
         "formula": "T ~ T0 / sqrt(cos(theta0/2))",
         "citation": "R. B. Kidd and S. L. Fogg, 'A simple formula for the large-angle pendulum period', Phys. "
                     "Teach. 40, 81-83 (2002)",
         "original_wording": "NOT FOUND: Kidd and Fogg 2002 (The Physics Teacher) could not be read; tested as "
                             "quoted by Parwani 2004, Lima and Arun 2006, Gatland 2007 and Carvalhaes and Suppes "
                             "2008 (all read); no original author is said to be wrong.",
         "stated_range": "amplitudes up to 90 degrees (pi/2); also up to 57, 75 and 95.79 degrees",
         "claim_text": "1% accuracy up to 90 degrees (Parwani 2004); 0.75% at 90 degrees (Gatland 2007)",
         "range_text": "0 < theta0 <= 90 degrees"})

    # ---- 1d. Molina
    pend_entry("Molina", Q.me_pend_molina(), 90, [
        pnt(90, 0.0035, 2, "Equation (2) ... has a relative error of 0.35% at 90 degrees", "GAT", U["GAT"]),
        pnt(90, 0.004, 1, "the error reaches ~0.4% for theta0 = 90 degrees", "LA", U["LA"]),
        rng(69, 0.001, 1, "which has an error greater than 0.1% only for theta0 >= 69 degrees", "LA", U["LA"]),
        rng(75, 0.0016, 2, "Equation (2) has a relative error of less than 0.16% for amplitudes up to 75 degrees",
            "GAT", U["GAT"]),
        rng(108.87, 0.01, 0, "has an accuracy of 1% for amplitudes up to alpha ~ 1.9 radians", "PAR", U["PAR"],
            shown="1.9 rad (proved on the slightly larger range up to 108.87 degrees)"),
        rng(111.87, 0.01, 0, "(theta0/sin theta0)^(3/8): differs from the exact value by less than 1% up to 111.87 "
            "degrees", "CS", U["CS"], limit=True)],
        {"id": "mech-pendulum-molina", "title": "Molina's large-angle pendulum period (1997)",
         "plain": "A simple closed formula for the period of a pendulum at large swing angles, from a "
                  "linearisation of the equation of motion; used in physics teaching.",
         "formula": "T ~ T0 (sin(theta0)/theta0)^(-3/8)",
         "citation": "M. I. Molina, 'Simple linearization of the simple pendulum for any amplitude', Phys. Teach. "
                     "35, 489-490 (1997); the same expression in Parwani 2004, Eq. 10",
         "original_wording": "NOT FOUND: Molina 1997 (The Physics Teacher) could not be read; tested as quoted by "
                             "Parwani 2004, Lima and Arun 2006, Gatland 2007 and Carvalhaes and Suppes 2008 (all "
                             "read); no original author is said to be wrong.",
         "stated_range": "amplitudes up to 90 degrees; also up to 69, 75 and 111.87 degrees and 1.9 rad",
         "claim_text": "0.35% at 90 degrees (Gatland 2007); about 0.4% (Lima and Arun 2006)",
         "range_text": "0 < theta0 <= 90 degrees"})

    # ---- 1e. Lima-Arun
    pend_entry("Lima-Arun", Q.me_pend_lima_arun(), 90, [
        rng(90, 0.0025, 2, "furnishes an error of less than 0.25% with respect to the exact period", "Lima and "
            "Arun, abstract of arXiv:physics/0510206v1 (the comparison in the paper is for amplitudes up to pi/2)",
            "https://arxiv.org/abs/physics/0510206v1"),
        pnt(90, 0.0025, 2, "Equation (3) ... has a relative error of 0.25% at 90 degrees", "GAT", U["GAT"]),
        rng(74, 0.001, 1, "is greater than 0.1% only for amplitudes greater than 74 degrees", "LA", U["LA"]),
        pnt(86, 0.002, 1, "it increases slowly, reaching only 0.2% for theta0 = 86 degrees", "LA", U["LA"]),
        rng(75, 0.0011, 2, "Equation (3) has a relative error of less than 0.11% for amplitudes up to 75 degrees",
            "GAT", U["GAT"]),
        rng(120.54, 0.01, 0, "log q/(q - 1): differs from the exact value by less than 1% up to 120.54 degrees",
            "CS", U["CS"], limit=True)],
        {"id": "mech-pendulum-lima-arun", "title": "Lima-Arun logarithmic formula for the pendulum period (2006)",
         "plain": "A pocket-calculator formula for the period of a pendulum beyond small swings, widely cited in "
                  "physics education (it is the 'Lima 2006' formula on Wikipedia).",
         "formula": "T ~ -T0 ln(a)/(1 - a), a = cos(theta0/2)",
         "citation": "F. M. S. Lima and P. Arun, 'An accurate formula for the period of a simple pendulum "
                     "oscillating beyond the small angle regime', Am. J. Phys. 74, 892-895 (2006)",
         "original_wording": "FOUND: arXiv:physics/0510206 (abstract of v1; text of v3, Eq. 9 and Sec. III).",
         "stated_range": "amplitudes up to 90 degrees (pi/2); also up to 74, 75, 86 and 120.54 degrees",
         "claim_text": "error under 0.25% up to 90 degrees (Lima and Arun 2006, abstract of the preprint)",
         "range_text": "0 < theta0 <= 90 degrees"})

    # ---- 1f. Ganley
    pend_entry("Ganley", Q.me_pend_ganley(), 90, [
        pnt(90, 0.0008, 2, "Equation (4) ... has a relative error of 0.08% at 90 degrees", "GAT", U["GAT"]),
        rng(75, 0.0003, 2, "Equation (4) has a relative error of less than 0.03% for amplitudes up to 75 degrees",
            "GAT", U["GAT"]),
        rng(128.92, 0.01, 0, "gives an accuracy of 1% for amplitudes as large as alpha ~ 2.25 radians", "PAR",
            U["PAR"], shown="2.25 rad (proved on the slightly larger range up to 128.92 degrees)"),
        rng(135.07, 0.01, 0, "[(sqrt(3) theta0/2)/sin(sqrt(3) theta0/2)]^(1/2): differs from the exact value by "
            "less than 1% up to 135.07 degrees", "CS", U["CS"], limit=True)],
        {"id": "mech-pendulum-ganley", "title": "Ganley's pendulum period formula (1985; Parwani 2004)",
         "plain": "A compact formula for the pendulum period at large swing angles; Gatland calls it the most "
                  "accurate of the simple special-purpose formulas.",
         "formula": "T ~ T0 [alpha/sin(alpha)]^(1/2), alpha = sqrt(3/4) theta0 = (sqrt(3)/2) theta0",
         "citation": "W. P. Ganley, 'Simple pendulum approximation', Am. J. Phys. 53, 73-76 (1985); the same "
                     "expression in Parwani 2004, Eq. 6",
         "original_wording": "NOT FOUND: Ganley 1985 could not be read; the formula is taken from Gatland 2007, "
                             "Eq. 4, Parwani 2004, Eq. 6, and Carvalhaes and Suppes 2008, Table III (which agree), "
                             "and tested as they quote it; no original author is said to be wrong.",
         "stated_range": "amplitudes up to 90 degrees; also up to 75 and 135.07 degrees and 2.25 rad",
         "claim_text": "0.08% at 90 degrees; under 0.03% up to 75 degrees (Gatland 2007)",
         "range_text": "0 < theta0 <= 90 degrees"})

    # ---- 1g-i. arithmetic-geometric-mean iterates
    AGM_PRIOR = ("A. E. Ingham's rigorous upper bounds for the relative error of the AGM iterates, published by "
                 "Villarino, 'The AGM Simple Pendulum', arXiv:1202.2782 (2012), Theorems 5.4-5.7 (for T2: error "
                 "below (sin(a/4) tan(a/4))^4/(64 cos(a/2))); the 1% limits themselves are machine calculations "
                 "of Carvalhaes and Suppes (MEASURED). Ours is a proof of a known figure, with the matching lower "
                 "bound.")
    for n, lim, form in ((1, 96.11, "T1 = 2 T0/(1 + q)"), (2, 163.10, "T2 = 4 T0/(1 + q + 2 q^(1/2))"),
                         (3, 179.37, "T3 = 8 T0/(1 + q + 2 q^(1/2) + 2^(3/2) q^(1/4) (1 + q)^(1/2))")):
        cl = [rng(lim, 0.01, 0, f"Maximum range of the amplitude for which the period obtained with n = {n} "
                  f"iterations of the arithmetic-geometric mean differs from the exact value by less than 1%: "
                  f"{lim:.2f} degrees", "CS2", U["CS"], limit=True)]
        more = []
        if n < 3:
            more = [{"wording": ("This approximation has the relative error of less than 1% for angles up to 96.11 "
                                 "degrees." if n == 1 else "This second approximation has a relative error of "
                                 "less than 1% for angles up to 163.10 degrees."),
                     "source": "Wikipedia, 'Pendulum (mechanics)' (repeats Carvalhaes and Suppes)", "url": U["WPM"],
                     "claimed_error": 0.01, "kind": "relative", "range": f"0 < theta0 <= {lim:.2f} degrees"}]
        pend_entry(f"AGM-{n}", Q.me_pend_agm(n), lim, cl,
                   {"id": f"mech-pendulum-agm-{n}",
                    "title": f"Arithmetic-geometric-mean pendulum period, iterate {n} (Carvalhaes and Suppes 2008)",
                    "plain": "Closed formulas for the pendulum period obtained by stopping the arithmetic-geometric "
                             "mean after a few steps; iterates 1 and 2 are printed on Wikipedia.",
                    "formula": f"{form}, q = cos(theta0/2)",
                    "citation": "C. G. Carvalhaes and P. Suppes, 'Approximations for the period of the simple "
                                "pendulum based on the arithmetic-geometric mean', Am. J. Phys. 76, 1150-1154 "
                                "(2008), Eqs. 18a-18c",
                    "original_wording": "FOUND: Carvalhaes and Suppes 2008, Table II (column A2).",
                    "prior": AGM_PRIOR,
                    "stated_range": f"amplitudes up to {lim:.2f} degrees",
                    "claim_text": f"within 1% up to {lim:.2f} degrees (Carvalhaes and Suppes 2008)",
                    "range_text": f"0 < theta0 <= {lim:.2f} degrees", "more_claims": more})

    # ---- 1j. Lima 2008, every amplitude
    log("Lima 2008, all amplitudes")
    f08, A_MAX, A_BOX = Q.me_pend_lima2008(), 1e-6, 0.1
    lem_s = Q.me_pend_small_lemma(f08, DELTA)
    lem_i = Q.me_pend_inverted_lemma(A_MAX)
    r08 = run(f"pendulum Lima 2008, {DELTA}-170 deg", Q.me_pend_exact, f08, {"d": (DELTA, 170)}, **TIGHT)
    c08 = cover(f"pendulum Lima 2008, a = cos(theta0/2) in [{A_MAX:g}, {A_BOX}] (168.5 to 179.9999 deg)",
                Q.me_pend_exact_a, Q.me_pend_lima2008_a(), r08["bound"], {"a": (A_MAX, A_BOX)}, ["a"])
    ts = fine(two_sided(r08, lem_s["bound"], lem_i["bound"], extra=[c08]))
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    formulas.append({
        "id": "mech-pendulum-lima-2008", "area": "mech",
        "title": "Lima's weighted log formula for the pendulum period, valid for any amplitude (2008)",
        "plain": "A single closed formula for the period of a pendulum at every swing angle up to the inverted "
                 "position; it is the 'valid for all amplitudes' formula on Wikipedia.",
        "formula": "T ~ (r a^2 T_Lima + k^2 T_Cromer)/(r a^2 + k^2), T_Lima = -T0 ln(a)/(1 - a), T_Cromer = "
                   "(2/pi) T0 ln(4/a), a = cos(theta0/2), k = sin(theta0/2), r = 7.17",
        "exact": PEND_EXACT,
        "citation": "F. M. S. Lima, 'Simple log formulae for pendulum motion valid for any amplitude', Eur. J. "
                    "Phys. 29, 1091-1098 (2008)",
        "claims": [{"wording": "where r = 7.17, which presents a maximum error of only 0.6% (at theta0 = 95 "
                               "degrees)", "source": "Wikipedia, 'Pendulum (mechanics)' (secondary)",
                    "url": U["WPM"], "claimed_error": 0.006, "kind": "relative",
                    "range": "all amplitudes, 0 < theta0 < 180 degrees"}],
        "original_wording": "NOT FOUND: Lima 2008 (Eur. J. Phys.) could not be read; formula and figure tested as "
                            "printed in Wikipedia 'Pendulum (mechanics)'; no original author is said to be wrong.",
        "prior_error_analysis": "The 0.6% figure is the author's numerical maximum as relayed by Wikipedia "
                                "(MEASURED). We found no interval proof; ours is a proof of a known figure.",
        "stated_range": "all amplitudes, 0 < theta0 < 180 degrees",
        "proven_range": f"0 < theta0 < 180 degrees: [{DELTA}, 170] degrees by the box prover (in theta0); "
                        f"cos(theta0/2) in [{A_MAX:g}, {A_BOX}] (168.5 to 179.9999 degrees) by the box prover in "
                        "a = cos(theta0/2) on a log scale; the two ends by lemmas",
        **ts,
        "lemmas": [{"range": lem_s["range"], "bound": lem_s["bound"], "statement": SMALL_LEMMA},
                   {"range": lem_i["range"], "bound": lem_i["bound"],
                    "statement": "DLMF 19.12.1 gives 0 <= K - ln(4/a) <= (1/4) ln(4/a) a^2/(1 - a^2), a = "
                                 "cos(theta0/2); the formula differs from Cromer's (2/pi) ln(4/a) by a weight at "
                                 "most r a^2/(1 - a^2) times a bounded factor (Q.me_pend_inverted_lemma)"}],
        "runs": [r08, c08],
        "verdicts": [{"claim": "maximum error of only 0.6%, at theta0 = 95 degrees (Wikipedia, for Lima 2008)",
                      "verdict": judge(W, B, 0.006, 1),
                      "why": f"over every amplitude the largest error is proven between {pct(W, 5)} and "
                             f"{pct(B, 5)}, reached at theta0 = {ts['witness_point']['d']:.2f} degrees"}],
        "verdict": f"holds: the largest error over all amplitudes is proven between {pct(W, 5)} and {pct(B, 5)}, "
                   f"near {ts['witness_point']['d']:.1f} degrees (a proof of a known figure)",
        "claim_text": "maximum error 0.6% at 95 degrees (Wikipedia, for Lima 2008)",
        "range_text": "every amplitude below 180 degrees",
        "spoiled_test": "test_me_lima2008_all_amplitudes_and_spoiled"})

    # ================================================================== 2. the perimeter of an ellipse
    log("Perimeter of an ellipse")
    XD = 1e-9
    NUM = "https://www.numericana.com/answer/ellipse.htm"
    NUMS = "G. P. Michon, Numericana, 'Perimeter of an Ellipse' (read)"
    ELL_EXACT = ("P = 4 a E(e^2), E the complete elliptic integral of the second kind, e^2 = 1 - (b/a)^2, enclosed "
                 "in Arb as (pi/2) 2F1(-1/2, 1/2; 1; m), monotone in m (nullius.published2a.ellip_e). Error = "
                 "formula/exact - 1; input x = b/a.")
    ELL_LEMMA = ("1 <= E(1 - x^2) <= 1 + (pi/2) x (from cos t <= sqrt(cos^2 t + x^2 sin^2 t) <= cos t + x), so the "
                 "exact P/a lies in [4, 4 + 2 pi delta]; the formula is enclosed over the ball 0 <= x <= delta by "
                 "ball arithmetic (Q.me_ell_flat_lemma)")

    def ell(key, approx):
        lem = Q.me_ell_flat_lemma(approx, XD)
        r = run(f"ellipse {key}, b/a {XD:g}-1", Q.me_ell_exact, approx, {"x": (XD, 1)}, ["x"], **TIGHT)
        return r, lem, fine(two_sided(r, lem["bound"]))

    def ell_entry(key, approx, meta, claims):
        """claims: (wording, source, claimed, dp, kind) with kind 'most' (error at most c) or 'value' (the worst
        error is c)."""
        r, lem, ts = ell(key, approx)
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        runs, verdicts = [r], []
        x = ts["witness_point"]["x"]
        ecc = (1 - x * x) ** 0.5
        ts["witness_point"] = {"x": x, "b/a": x, "eccentricity": ecc}
        where = ("the flat end b/a -> 0" if x <= 2 * XD else f"b/a = {x:.5f} (eccentricity {ecc:.6f})")
        for wording, source, c, dp, kind in claims:
            if kind == "most":
                def at_most(c=c):
                    c2 = cover(f"ellipse {key} at the claimed {c}", Q.me_ell_exact, approx, c, {"x": (XD, 1)},
                               ["x"])
                    runs.append(c2)
                    return lem["bound"] <= c
                v = judge(W, B, c, dp, at_most)
            else:
                v = judge_point(W, B, c, dp)
            verdicts.append({"claim": f"{wording} ({source.split(',')[0]})", "verdict": v,
                             "why": f"over all ellipses the largest error is proven between {pct(W, 6)} and "
                                    f"{pct(B, 6)}, at {where}; quoted {pct(c, 6)}"})
        formulas.append({
            "id": meta["id"], "area": "mech", "title": meta["title"], "plain": meta["plain"],
            "formula": meta["formula"], "exact": ELL_EXACT, "citation": meta["citation"],
            "claims": [{"wording": w, "source": s, "url": NUM, "claimed_error": c,
                        "kind": "relative"} for w, s, c, dp, kind in claims],
            "original_wording": meta["original_wording"], "prior_error_analysis": meta["prior"],
            "stated_range": "all ellipses, 0 <= b/a <= 1 (eccentricity 0 to 1)",
            "proven_range": f"0 <= b/a <= 1: [{XD:g}, 1] by the box prover (log scale), [0, {XD:g}] by the "
                            "flat-end lemma; the circle b/a = 1 is inside the box",
            **ts, "lemmas": [{"range": lem["range"], "bound": lem["bound"], "statement": ELL_LEMMA}],
            "runs": runs, "verdicts": verdicts,
            "verdict": f"{verdicts[0]['verdict']}: largest error over all ellipses proven between {pct(W, 6)} and "
                       f"{pct(B, 6)}, at {where}" + meta.get("verdict_tail", ""),
            "claim_text": meta["claim_text"], "range_text": "all ellipses (b/a from 0 to 1)",
            "spoiled_test": "test_me_ellipse_bounds_two_sided_and_spoiled"})

    ell_entry("Ramanujan I", Q.me_ell_ramanujan1(), {
        "id": "mech-ellipse-ramanujan-1", "title": "Ramanujan's formula I for the perimeter of an ellipse (1914)",
        "plain": "The best-known quick formula for the perimeter of an ellipse, printed in handbooks and used in "
                 "engineering and graphics code.",
        "formula": "P ~ pi [3(a + b) - sqrt((3a + b)(a + 3b))]",
        "citation": "S. Ramanujan, 'Modular equations and approximations to pi', Quart. J. Math. 45, 350-372 (1914)",
        "original_wording": "NOT FOUND: Ramanujan 1914 gives no worst-case figure that we read; tested as quoted by "
                            "Numericana; no original author is said to be wrong.",
        "prior": "Numericana gives the flat-ellipse figure and the series of the relative error (about -e^12/2^21 "
                 "for small eccentricity e); inequalities between the classical approximations and the exact "
                 "length were proved by Barnard, Pearce and Richards (SIAM J. Math. Anal., 2000). The worst-case "
                 "figure is a known value; ours is a proof of a known figure.",
        "claim_text": "relative error about -0.4155% for a flat ellipse, the worst case (Numericana)"},
        [("Ramanujan I estimates the perimeter of a flat ellipse at pi (3 - sqrt(3)) a ... for a relative error "
          "of about -0.4155 %", NUMS, 0.004155, 4, "value")])

    ell_entry("Ramanujan II", Q.me_ell_ramanujan2(), {
        "id": "mech-ellipse-ramanujan-2", "title": "Ramanujan's formula II for the perimeter of an ellipse (1914)",
        "plain": "Ramanujan's more accurate perimeter formula, the usual choice when the perimeter of an ellipse is "
                 "needed to a few parts in ten thousand or better.",
        "formula": "P ~ pi (a + b) [1 + 3h/(10 + sqrt(4 - 3h))], h = ((a - b)/(a + b))^2",
        "citation": "S. Ramanujan, 'Modular equations and approximations to pi', Quart. J. Math. 45, 350-372 (1914)",
        "original_wording": "NOT FOUND for a worst-case figure in Ramanujan 1914 (he gives the asymptotic error "
                            "3 a k^20/68719476736, as quoted by Villarino); the worst-case figures are those of "
                            "Numericana and of Villarino's theorem (both read).",
        "prior": "PROVEN before: M. B. Villarino, 'Ramanujan's Perimeter of an Ellipse', arXiv:math/0506384 (2005), "
                 "Theorem 1: the formula underestimates the perimeter by pi (a + b) theta(lambda) lambda^10, "
                 "lambda = (a - b)/(a + b), with theta increasing and 3/2^17 < theta <= (14/11)(22/7 - pi), both "
                 "bounds sharp; so the worst relative error is 1 - 7 pi/22 at the flat ellipse. Ours is an "
                 "independent interval proof of that known, already proven figure.",
        "claim_text": "worst error 7 pi/22 - 1 = -0.0402% at the flat ellipse (Cantrell via Numericana; Villarino)",
        "verdict_tail": " (a proof of a known, already proven figure: Villarino 2005)"},
        [("Its O(h^5) relative error reaches a maximum of (7 pi/22 - 1) for a flat ellipse (h = 1)",
          "D. W. Cantrell 2004, as quoted by Numericana (read)", float(1 - 7 * arb.pi() / 22), 4, "value"),
         ("an error of about -0.04%", NUMS, 0.0004, 2, "value")])

    ell_entry("YNOT", Q.me_ell_ynot(), {
        "id": "mech-ellipse-ynot", "title": "The YNOT formula for the perimeter of an ellipse (Maertens 2000)",
        "plain": "A one-line perimeter formula with a single exponent, exact for the circle and for the flat "
                 "ellipse; popular in programming forums.",
        "formula": "P ~ 4 (a^y + b^y)^(1/y), y = ln 2/ln(pi/2) = 1.5349285...",
        "citation": "R. Maertens 2000 (and N. Tasdelen 1959), as presented by G. P. Michon, Numericana",
        "original_wording": "NOT FOUND: no primary publication; tested as stated on the Numericana page (read).",
        "prior": "Numericana gives the maximum and the eccentricity where it occurs (0.979811), a numerical result "
                 "(MEASURED). We found no proof; ours is a proof of a known figure.",
        "claim_text": "relative error always less than 0.3619% (Numericana)"},
        [("The relative error of the YNOT formula is always less than 0.3619%", NUMS, 0.003619, 4, "most")])

    ell_entry("Zafary", Q.me_ell_zafary(), {
        "id": "mech-ellipse-zafary", "title": "Zafary's formula for the perimeter of an ellipse (2009)",
        "plain": "A compact perimeter formula built on a power of pi/4, exact for the circle and for the flat "
                 "ellipse.",
        "formula": "P ~ 4 (a + b) (pi/4)^(4ab/(a + b)^2)",
        "citation": "S. Zafary 2009, as presented by G. P. Michon, Numericana",
        "original_wording": "NOT FOUND: the formula was posted in an online note (2009-04-21); tested as stated on "
                            "the Numericana page (read).",
        "prior": "Numericana gives the extreme value -0.0012763550197171 at eccentricity 0.96205913313, a "
                 "numerical result (MEASURED). We found no proof; ours is a proof of a known figure.",
        "claim_text": "accuracy better than 1277 ppm, or 0.13% (Numericana)"},
        [("The accuracy of Zafary's approximation is thus better than 1277 ppm or 0.13%.", NUMS, 0.001277, 4,
          "most")])

    ell_entry("Cantrell 2001", Q.me_ell_cantrell(), {
        "id": "mech-ellipse-cantrell-2001", "title": "Cantrell's Hoelder-mean formula for the perimeter of an "
                                                     "ellipse (2001)",
        "plain": "A perimeter formula that corrects the simple 4(a + b) by a power mean of the two radii; with "
                 "the tuned exponent it is good to under a hundred parts per million for every ellipse.",
        "formula": "P ~ 4(a + b) - 2(4 - pi) ab/H_p, H_p = [(a^p + b^p)/2]^(1/p), p = 0.825056176207",
        "citation": "D. W. Cantrell 2001, as presented by G. P. Michon, Numericana",
        "original_wording": "NOT FOUND: no primary publication (a newsgroup post); formula, exponent and figure "
                            "taken from the Numericana page (read), which prints p as 'about 0.825056176207...'; "
                            "tested with exactly those twelve decimals.",
        "prior": "Numericana gives the figure, a numerical result (MEASURED). We found no proof; ours is a proof "
                 "of a known figure.",
        "claim_text": "worst relative error less than 83 ppm (Numericana)"},
        [("an exponent p of about 0.825056176207... yields a worst relative error of less than 83 ppm", NUMS,
          83e-6, 4, "most")])

    # ================================================================== 3. effective-length factor K
    log("Effective length factor K (French rules against the alignment-chart equations)")
    DUM = "https://ej.aisc.org/index.php/engj/article/view/592"
    DUMS = "P. Dumonteil, 'Simple equations for effective length factors', AISC Engineering Journal 29(3), 111-115 "\
           "(1992), p. 112 (original, read)"
    WORDING = ("The French Rules indicate that Eq. 3 has an accuracy of -0.5 percent to +1.5 percent, while Eq. 8 "
               "is accurate within two percent.")
    G = lambda a: (a / (1 - a) if a < 1 else float("inf"))
    K_PRIOR = ("Dumonteil's Tables 1 and 2 compare the rule with the exact equation at sixteen sample points "
               "(G from 0.1 to 9.5): errors 0.1% to 1.3% for braced frames and -0.2% to 1.8% for sway frames "
               "(Table 2 as corrected in Engineering Journal 30(1), 38, 1993) (MEASURED at sample points). The "
               "source of the French figures (CM66 rules) was not traced by Dumonteil. We found no proof over the "
               "whole chart.")
    BOXK = {"a": (0, 1), "b": (0, 1)}

    # ---- braced
    rb = run("K braced, a, b in [0, 1]", None, None, BOXK, error=Q.me_kb_rel_error())
    tb = two_sided(rb)
    SH = "0.01"
    rn = run("K braced, error minus 1% (the most negative error)", None, None, BOXK,
             error=Q.me_kb_rel_error(shift=SH))
    # |h| <= rb.bound < 1% everywhere, so |h - 1%| > 1% can only happen at a negative h: the witness of the
    # shifted run is at the most negative error, whose size lies in [neg_w, neg_b].
    neg_w, neg_b = rn["error_at_least"] - float(SH), rn["bound"] - float(SH)
    if not (rn["error_at_least"] > float(SH) > rb["bound"] - float(SH)):
        raise SystemExit("the shifted run does not isolate the negative side")
    A1 = 0.02
    rc = cover(f"K braced, a, b >= {A1}: |error - 1%| <= 1.5%", None, None, 0.015, {"a": (A1, 1), "b": (A1, 1)},
               error=Q.me_kb_rel_error(shift=SH))
    wa, wb = tb["witness_point"]["a"], tb["witness_point"]["b"]
    na, nb = rn["witness"]["a"], rn["witness"]["b"]
    at_w = Q.me_kb_rel_error()({"a": acb(arb(repr(wa))), "b": acb(arb(repr(wb)))}).real
    if not at_w > 0:                                          # the sign of the error at the witness, proven
        raise SystemExit("the largest braced error is not on the positive side")
    tb["witness_point"] = {"a": wa, "b": wb, "G_A": G(wa), "G_B": G(wb)}
    formulas.append({
        "id": "mech-k-factor-braced-french", "area": "mech",
        "title": "French rule for the effective length factor K of a column in a braced frame",
        "plain": "A closed formula that replaces the 'sidesway inhibited' alignment chart of the steel design "
                 "manuals; structural engineers use it in spreadsheets to size columns.",
        "formula": "K = [3 G_A G_B + 1.4 (G_A + G_B) + 0.64]/[3 G_A G_B + 2.0 (G_A + G_B) + 1.28]",
        "exact": "K = pi/u, u the root in [pi, 2 pi] of the alignment-chart equation (G_A G_B/4) u^2 + ((G_A + "
                 "G_B)/2)(1 - u/tan u) + 2 tan(u/2)/u = 1 (Dumonteil's Eq. 2), enclosed by interval Newton "
                 "(existence and uniqueness proven on every box), with a = G_A/(1 + G_A), b = G_B/(1 + G_B) as "
                 "inputs so that G from 0 (fixed) to infinity (hinged) is the closed square [0, 1]^2. The chart "
                 "equation is itself a model (the classical alignment-chart assumptions); the error proven is "
                 "that of the formula against this equation.",
        "citation": "Regles CM66 (French design rules for steel structures, 1966) and European Recommendations "
                    "for Steel Construction (1978), as presented by Dumonteil 1992, Eq. 3",
        "claims": [{"wording": WORDING, "source": DUMS, "url": DUM, "claimed_error": 0.015, "kind": "relative",
                    "range": "no range stated: the whole chart, G_A and G_B from 0 to infinity"}],
        "original_wording": "FOUND: Dumonteil 1992, p. 112 (the French rules themselves, which he relays, were not "
                            "read).",
        "prior_error_analysis": K_PRIOR,
        "stated_range": "no range stated: the whole chart, 0 <= G_A, G_B <= infinity (Dumonteil gives the special "
                        "cases G = 0 and G infinite as Eqs. 4 and 5)",
        "proven_range": "0 <= G_A, G_B <= infinity, as the closed square 0 <= a, b <= 1, by the box prover (two "
                        "inputs); no lemma needed",
        **tb, "lemmas": [], "runs": [rb, rn, rc],
        "signed_error": {"largest_positive": [rb["error_at_least"], rb["bound"]],
                         "most_negative": [-neg_b, -neg_w],
                         "most_negative_at": {"a": na, "b": nb, "G_A": G(na), "G_B": G(nb)},
                         "note": "PROVEN: the second run bounds |error - 1%|, whose largest value is at the most "
                                 "negative error"},
        "verdicts": [
            {"claim": "accuracy up to +1.5 percent (Dumonteil 1992, for the French rules)", "verdict":
             judge(tb["witness_lower_bound"], tb["proven_upper_bound"], 0.015, 1),
             "why": f"the error is proven at most {pct(tb['proven_upper_bound'])} in size over the whole chart, and "
                    f"at least +{pct(tb['witness_lower_bound'])} at G_A = G_B = {G(wa):.4f}"},
            {"claim": "accuracy down to -0.5 percent, over the whole chart (fully fixed ends, G = 0, included)",
             "verdict": judge(neg_w, neg_b, 0.005, 1),
             "why": f"the most negative error is proven between -{pct(neg_b)} and -{pct(neg_w)}, at G_A = "
                    f"{G(min(na, nb)):.3g} (a fully fixed end) and G_B = {G(max(na, nb)):.3f}"},
            {"claim": f"accuracy down to -0.5 percent, when both G are at least {G(A1):.4f} (a, b >= {A1})",
             "verdict": "claim holds",
             "why": f"for a, b >= {A1} the error is proven never to go below -0.5% (|error - 1%| <= 1.5% is proven "
                    "on that region); errors beyond -0.5% occur only next to a fully fixed end"}],
        "verdict": f"+1.5% holds (largest error proven between +{pct(tb['witness_lower_bound'])} and "
                   f"+{pct(tb['proven_upper_bound'])}); -0.5% is too optimistic next to a fully fixed end (down to "
                   f"-{pct(neg_w)}), and holds once both G exceed {G(A1):.3f}",
        "claim_text": "accuracy -0.5% to +1.5% (French rules, as relayed by Dumonteil 1992)",
        "range_text": "whole chart, G from 0 to infinity",
        "spoiled_test": "test_me_k_braced_two_sided_and_spoiled",
        "notes": "MEASURED (float grid): with both G >= 0.1, the range of Dumonteil's Table 1, the error stays "
                 "between 0 and +1.376%."})

    # ---- sway
    A0, P0 = 0.9, 0.12
    rs = run(f"K sway, chart a <= {A0}, b in [0, 1]", None, None, {"a": (0, A0), "b": (0, 1)},
             error=Q.me_ks_rel_error())
    cs = cover(f"K sway, chart p = 1/G_A, r = 1/G_B in [0, {P0}] (both G >= {1 / P0:.2f}, up to infinity)", None,
               None, rs["bound"], {"p": (0, P0), "r": (0, P0)}, error=Q.me_ks2_rel_error())
    tsw = two_sided(rs, extra=[cs])
    wa, wb = tsw["witness_point"]["a"], tsw["witness_point"]["b"]
    tsw["witness_point"] = {"a": wa, "b": wb, "G_A": G(wa), "G_B": G(wb)}
    hinge = Q.me_ks2_rel_error()({"p": acb(0), "r": acb(0)}).real
    formulas.append({
        "id": "mech-k-factor-sway-french", "area": "mech",
        "title": "French rule for the effective length factor K of a column in a sway frame",
        "plain": "A closed formula that replaces the 'sidesway uninhibited' alignment chart of the steel design "
                 "manuals; structural engineers use it in spreadsheets to size columns of unbraced frames.",
        "formula": "K = sqrt([1.6 G_A G_B + 4.0 (G_A + G_B) + 7.5]/[G_A + G_B + 7.5])",
        "exact": "K = pi/u, u the root in (0, pi] of the alignment-chart equation (G_A G_B u^2 - 36)/(6 (G_A + "
                 "G_B)) = u/tan u (Dumonteil's Eq. 7; the root is unique), enclosed by interval Newton. Inputs "
                 "a = G/(1 + G) for each end; near both ends hinged (K -> infinity) a second chart in p = 1/G_A, "
                 "r = 1/G_B solves for v = u^2/(p + r), which stays finite. The chart equation is itself a model "
                 "(the classical alignment-chart assumptions); the error proven is that of the formula against "
                 "this equation.",
        "citation": "Regles CM66 (French design rules for steel structures, 1966) and European Recommendations "
                    "for Steel Construction (1978), as presented by Dumonteil 1992, Eq. 8",
        "claims": [{"wording": WORDING, "source": DUMS, "url": DUM, "claimed_error": 0.02, "kind": "relative",
                    "range": "no range stated: the whole chart, G_A and G_B from 0 to infinity"}],
        "original_wording": "FOUND: Dumonteil 1992, p. 112 (the French rules themselves, which he relays, were not "
                            "read).",
        "prior_error_analysis": K_PRIOR,
        "stated_range": "no range stated: the whole chart, 0 <= G_A, G_B <= infinity (K unbounded as both ends "
                        "become hinged)",
        "proven_range": f"0 <= G_A, G_B <= infinity: the rectangle a <= {A0} (G_A <= {G(A0):.0f}), 0 <= b <= 1, "
                        "by the box prover, its mirror image by the symmetry of both the equation and the formula "
                        f"in the two ends, and the remaining corner (both G >= {1 / P0:.2f}, overlapping) by the "
                        "box prover in the chart p = 1/G_A, r = 1/G_B, the limit point p = r = 0 included; no lemma "
                        "needed",
        **tsw, "lemmas": [], "runs": [rs, cs],
        "verdicts": [{"claim": "Eq. 8 is accurate within two percent (Dumonteil 1992, for the French rules)",
                      "verdict": judge(tsw["witness_lower_bound"], tsw["proven_upper_bound"], 0.02, 0),
                      "why": f"the error is proven at most {pct(tsw['proven_upper_bound'])} in size over the whole "
                             f"chart, and at least {pct(tsw['witness_lower_bound'])} at G_A = G_B = {G(wa):.4f}; "
                             f"as both ends become hinged the error tends to sqrt(9.6)/pi - 1 = "
                             f"{100 * float(hinge.mid()):.4f}%"}],
        "verdict": f"holds: largest error over the whole chart proven between {pct(tsw['witness_lower_bound'])} "
                   f"and {pct(tsw['proven_upper_bound'])}, at G_A = G_B = {G(wa):.3f}",
        "claim_text": "accurate within two percent (French rules, as relayed by Dumonteil 1992)",
        "range_text": "whole chart, G from 0 to infinity",
        "spoiled_test": "test_me_k_sway_two_sided_and_spoiled",
        "notes": "MEASURED (float grid): the most negative error is about -1.44%, at one end fully fixed and "
                 "G = 8.5 at the other."})

    # ================================================================== candidates left out
    skipped += [
        {"formula": "Kepler's equation starters (Mikkola 1987 cubic, Markley 1995, Nijenhuis 1991, Odell-Gooding "
                    "S9, E ~ M + e sin M)",
         "why": "No sharply quoted maximum error could be read: Mikkola's abstract says only 'correct to about "
                "three figures', and the other papers were not readable. The corner M -> 0, e -> 1, where these "
                "starters are singular, would also need a two-parameter lemma. Not covered here."},
        {"formula": "Kepler's third law with the planet's mass neglected",
         "why": "No clear quoted error figure was found (the error is the plain algebra 1/sqrt(1 + m/M) - 1)."},
        {"formula": "Euler-Bernoulli against Timoshenko beam deflection (span-to-depth rules)",
         "why": "No clear quoted figure with a stated section, shear coefficient and Poisson ratio was found; "
                "both sides are models and the ratio is plain algebra."},
        {"formula": "Heywood's stress-concentration formula for a hole in a finite-width plate against Howland's "
                    "series solution",
         "why": "Howland's 1930 solution is an infinite system of coefficients; a proven truncation bound for it "
                "is a project of its own. Not covered here."},
        {"formula": "Other pendulum formulas in Carvalhaes and Suppes' Table III (Hite; Cadwell and Boyko; the "
                    "Bessel-function form) and Gatland's own formulas (his Eqs. 24 and 25)",
         "why": "The printed forms of the three in Table III could not be checked against their original papers; "
                "Gatland's figures (0.035% to 75 degrees, 1.2e-4 to 90 degrees) can be proved by the same module "
                "and are left for a later batch to keep this section to its size."},
        {"formula": "Other ellipse-perimeter formulas on the Numericana page (Euler, Kepler, Lindner, Hudson, "
                    "Jacobsen-Waadeland, Peano, Rivera, Cantrell 2004, Sykora)",
         "why": "Lower priority: the same module proves them the same way (Euler +11.07%, Lindner -0.598% at the "
                "flat end are MEASURED here to agree with the page); Cantrell 2004 and Sykora were garbled in the "
                "page text we could read, so their coefficients could not be taken reliably."}]
    return formulas, skipped


# ====================================================================================================================
# Section `rf`: Coils, elliptic-integral ratio, stripline, skin effect, loop inductance
# ====================================================================================================================

def section_rf():
    formulas, skipped = [], []
    ppm = lambda x: f"{1e6 * x:.4g} ppm"
    KNIGHT = ("D. W. Knight, 'Solenoid inductance calculation', version 0.19 (2013), g3ynh.info "
              "(read in a mirrored copy of the PDF)")
    KNIGHT_URL = "http://g3ynh.info/zdocs/magnetics/Solenoids.pdf"
    WEAVER_URL = "https://electronbunker.ca/eb/CalcMethods3b.html"
    COIL_EXACT = ("Nagaoka's coefficient k_N of a cylindrical current sheet (Lorenz 1879): L = mu0 pi r^2 N^2 k_N/l, "
                  "k_N in closed form through the complete elliptic integrals K and E (Gauss 2F1 in Arb, each "
                  "enclosed by its end values; nullius.published2a.nagaoka and nagaoka_short)")

    def lem(d, statement):
        return {"range": d["range"], "bound": d["bound"], "statement": statement}

    def coil(label, f_long, f_short, short_lemma, delta, other_bound=None):
        """Both halves of the shape range and the short-coil lemma: long coils x = d/l in [0, 1] (x = 0, the
        infinitely long coil, included), short coils y = l/d in [delta, 1] on a log scale, and 0 < y <= delta by
        the lemma. The half that holds the worst point (found by a search, a measurement) gets the tight two-sided
        run; the other half is covered at that bound (or at other_bound), with a proven witness value of its own
        from worst_point. Returns (main run, other run, lemma, long run, short run)."""
        box_l, box_s = {"x": (0, 1)}, {"y": (float(delta), 1)}
        pl, wl = C.worst_point(Q.rf_coil_long, f_long, box_l)
        ps, ws = C.worst_point(Q.rf_coil_short, f_short, box_s, log=["y"])
        if wl >= ws:
            rl = run(f"{label}: d/l in [0, 1]", Q.rf_coil_long, f_long, box_l, margins=(1.0001, 1.0005, 1.002, 1.01, 1.05), digits=6)
            rs = cover(f"{label}: l/d in [{delta}, 1]", Q.rf_coil_short, f_short, other_bound or rl["bound"], box_s,
                       logs=["y"])
            rs["witness"], rs["error_at_least"] = ps, ws
        else:
            rs = run(f"{label}: l/d in [{delta}, 1]", Q.rf_coil_short, f_short, box_s, logs=["y"], margins=(1.0001, 1.0005, 1.002, 1.01, 1.05), digits=6)
            rl = cover(f"{label}: d/l in [0, 1]", Q.rf_coil_long, f_long, other_bound or rs["bound"], box_l)
            rl["witness"], rl["error_at_least"] = pl, wl
        L = short_lemma(delta)
        log(f"  {label}: short-coil lemma {L}")
        main, other = (rl, rs) if wl >= ws else (rs, rl)
        return main, other, L, rl, rs

    SHORT_STMT = ("for 0 < l/d <= delta: (pi/(2y)) k_N = L A(y) + C(y) + rem, L = ln(4/y), 0 <= rem <= p1 L, from the "
                  "logarithmic expansions of K and E near k = 1 (DLMF 19.12.1) with geometric tail bounds "
                  "(rf_ke_tails, rf_coil_short_parts); the formula has the same form L a(y) + c(y); the quotient is "
                  "bounded as a Moebius function of L (rf_log_bound)")
    COIL_RANGE = ("d/l in [0, 1] (the infinitely long coil d/l = 0 included: k_N and the formula are analytic "
                  "there) and l/d in [delta, 1] by the box prover; 0 < l/d <= delta by the short-coil lemma")

    # ------------------------------------------------------------------ 1. Lundin's handbook formula
    log("Lundin 1985")
    main, other, L, rl, rs = coil("Lundin", Q.rf_lundin_long, Q.rf_lundin_short, Q.rf_lundin_short_lemma, "5e-4",
                                  other_bound=1.5e-6)
    ts = two_sided(main, L["bound"], extra=[other])
    short_B = max(rs["bound"], L["bound"])
    formulas.append({
        "id": "rf-lundin-coil", "area": "rf",
        "title": "Lundin's handbook formula for the inductance of a single-layer coil (Lundin, 1985)",
        "plain": "A two-branch formula that replaces the elliptic integrals in the inductance of a single-layer coil "
                 "(a cylindrical current sheet); used in coil design programs and inductance calculators.",
        "formula": "2a <= b: L = (mu0 n^2 pi a^2/b) {f1(4a^2/b^2) - (4/(3 pi))(2a/b)}; 2a > b: L = mu0 n^2 a "
                   "{[ln(8a/b) - 1/2] f1(b^2/(4a^2)) + f2(b^2/(4a^2))}; f1(x) = (1 + 0.383901 x + 0.017108 x^2)/"
                   "(1 + 0.258952 x), f2(x) = 0.093842 x + 0.002029 x^2 - 0.000801 x^3 (a radius, b length)",
        "exact": COIL_EXACT,
        "citation": "R. Lundin, 'A handbook formula for the inductance of a single-layer circular coil', Proc. IEEE "
                    "73(9), 1428-1429 (1985)",
        "claims": [
            {"wording": "The following 'handbook formula' is asymptotically correct and yields the inductance with a "
                        "maximum relative error less than 0.3 x 10^-5.", "source": "Lundin 1985 (original, read)",
             "url": "https://lup.lub.lu.se/search/files/4790394/625001.pdf", "claimed_error": 3e-6,
             "kind": "relative"},
            {"wording": "Lundin's formula for short coils (D >= l). Max. error: < 2ppM (0.0002%). ... for long coils "
                        "(l > D). Max. error: < 3ppM (0.0003%).", "source": KNIGHT + ", section 8a (secondary)",
             "url": KNIGHT_URL, "claimed_error": 3e-6, "kind": "relative"},
            {"wording": "is accurate to 3 ppM", "source": "R. Weaver, 'Numerical methods for inductance calculation', "
             "part 3b (secondary)", "url": WEAVER_URL, "claimed_error": 3e-6, "kind": "relative"}],
        "original_wording": "FOUND: Lundin 1985, section 'Approximation' (scan of the letter in the Lund University "
                            "research portal); coefficients read from its eq. (11) and (12) and checked against "
                            "Knight's transcription",
        "prior_error_analysis": "Knight 2013, section 8a, plots the error against an arithmetic-geometric-mean "
                                "calculation and states < 2 ppM (short coils) and < 3 ppM (long coils); this result "
                                "is a proof of a known figure",
        "stated_range": "all coil shapes (0 < 2a/b < infinity)",
        "proven_range": COIL_RANGE.replace("delta", "5e-4"),
        **ts,
        "lemmas": [lem(L, SHORT_STMT + " (rf_lundin_short_lemma)")],
        "runs": [rl, rs],
        "branch_bounds": {"long coils, 2a <= b": {"proven_upper_bound": rl["bound"],
                                                   "witness_lower_bound": rl["error_at_least"],
                                                   "witness_point": rl["witness"]},
                          "short coils, 2a >= b": {"proven_upper_bound": short_B,
                                                    "witness_lower_bound": rs["error_at_least"],
                                                    "witness_point": rs["witness"]}},
        "verdicts": [
            {"claim": "maximum relative error less than 0.3e-5 (Lundin; Weaver's 3 ppM; Knight's < 3 ppM for long "
                      "coils)", "verdict": "claim holds",
             "why": f"proven between {ppm(ts['witness_lower_bound'])} and {ppm(ts['proven_upper_bound'])} over all "
                    f"shapes, the largest error on the long-coil branch at d/l = {rl['witness']['x']:.4g}"},
            {"claim": "short coils (D >= l): < 2 ppM (Knight)", "verdict": "claim holds",
             "why": f"on the short-coil branch the error is proven to stay below {ppm(short_B)} and to reach "
                    f"{ppm(rs['error_at_least'])} (at l/d = {rs['witness']['y']:.4g})"}],
        "verdict": f"holds: the error never exceeds {ppm(ts['proven_upper_bound'])} for any coil shape",
        "claim_text": "maximum relative error less than 0.3e-5 (Lundin 1985)",
        "range_text": "all coil shapes",
        "spoiled_test": "test_rf_lundin_spoiled",
    })

    # ------------------------------------------------------------------ 2-6. Wheeler 1982 eq. (7) and its re-fits
    W82_FORM = ("k_N ~ z [ln(1 + 1/z) + 1/(k0 + k1 (l/d) + k2 (l/d)^2)], z = (2/pi)(l/d); L = mu0 pi r^2 N^2 k_N/l")
    W82_CIT = ("H. A. Wheeler, 'Inductance formulas for circular and square coils', Proc. IEEE 70(12), 1449-1450 "
               "(1982), eq. (7)")
    w82 = [
        dict(id="rf-wheeler-1982-coil", coefs=Q.RF_W82_WHEELER, delta="1e-2",
             title="Wheeler's continuous formula for the inductance of a single-layer coil (Wheeler, 1982)",
             consts="k0 = 2.3004, k1 = 3.2, k2 = 1.7636 (the four-decimal constants as reported by Knight and "
                    "Weaver; analytically k0 = 1/(ln(8/pi) - 1/2), k2 = 24/(3 pi^2 - 16))",
             citation=W82_CIT,
             claims=[{"wording": "Maximum error is no more than 0.1% for this formula",
                      "source": "R. Weaver, 'Numerical methods for inductance calculation', part 3b (secondary), "
                                "reporting Wheeler", "url": WEAVER_URL, "claimed_error": 1e-3, "kind": "relative"},
                     {"wording": "Wheeler gave it the value 3.2, which gives a maximum overall error of 0.09%. "
                                 "[table: error / ppM +879, -0]", "source": KNIGHT + ", section 8d (secondary)",
                      "url": KNIGHT_URL, "claimed_error": 9e-4, "kind": "relative"}],
             original="NOT FOUND: Wheeler's 1982 letter is paywalled; tested as quoted by Weaver and Knight; no "
                      "original author is said to be wrong",
             prior="Knight 2013, section 8d: +879 ppM, -0 against an arithmetic-geometric-mean calculation (with "
                   "the analytic k0 and k2); this result is a proof of a known figure",
             claim_text="no more than 0.1% (Wheeler, as reported by Weaver); 0.09% (Knight)",
             verdicts=lambda W, B: [
                 {"claim": "maximum error no more than 0.1%", "verdict": "claim holds",
                  "why": f"proven between {pct(W)} and {pct(B)} over all coil shapes"},
                 {"claim": "maximum overall error 0.09% (+879 ppM; Knight)", "verdict": "claim holds",
                  "why": f"proven between {ppm(W)} and {ppm(B)} with the four-decimal constants (Knight's +879 ppM "
                         "is for the analytic constants)"}],
             verdict=lambda W, B: f"holds: at most {pct(B)} for any coil shape"),
        dict(id="rf-wheeler-1982-knight-3244", coefs=Q.RF_W82_KNIGHT_3244, delta="1e-2",
             title="Wheeler's 1982 coil formula with k1 = 3.244 (Knight, 2007)",
             consts="k0 = 1/(ln(8/pi) - 1/2), k1 = 3.244, k2 = 24/(3 pi^2 - 16)",
             citation=KNIGHT + ", section 8d, formula W82-7.1",
             claims=[{"wording": "A simple adjustment to k1 = 3.244 distributes the maximum error equally above and "
                                 "below zero and gives an accuracy of +/-470ppM (0.05%). [table: +/-469]",
                      "source": KNIGHT + " (original for this variant, read)", "url": KNIGHT_URL,
                      "claimed_error": 469e-6, "kind": "relative"}],
             original="FOUND: Knight 2013, section 8d (text and table)",
             prior="Knight's own figure (machine comparison with an arithmetic-geometric-mean calculation); this "
                   "result is a proof of a known figure",
             claim_text="+/-469 ppM (table), +/-470 ppM (text) (Knight 2013)",
             verdicts=lambda W, B: [
                 {"claim": "+/-469 ppM (table)", "verdict": "holds only to rounding" if W > 469e-6 else "claim holds",
                  "why": f"proven between {ppm(W)} and {ppm(B)}"},
                 {"claim": "+/-470 ppM (0.05%) (text)", "verdict": "claim holds" if B <= 470e-6 else
                  "holds only to rounding", "why": f"proven between {ppm(W)} and {ppm(B)}"}],
             verdict=lambda W, B: f"the quoted figure is right to the digits given: {ppm(W)} to {ppm(B)}"),
        dict(id="rf-wheeler-1982-knight-asymptotic", coefs=Q.RF_W82_KNIGHT_ASYM, delta="3e-3",
             title="Wheeler's 1982 coil formula re-fitted, doubly asymptotic (Knight, 2013)",
             consts="k0 = 1/(ln(8/pi) - 1/2), k1 = 3.2219, k2 = 1.7793",
             citation=KNIGHT + ", section 8d, formula W82-7.2",
             claims=[{"wording": "the maximum error promptly fell to 265ppM (+/- < 0.03%) [table: +/-265]",
                      "source": KNIGHT + " (original for this variant, read)", "url": KNIGHT_URL,
                      "claimed_error": 265e-6, "kind": "relative"}],
             original="FOUND: Knight 2013, section 8d (text, table and macro W827opt)",
             prior="Knight's own figure (machine comparison with an arithmetic-geometric-mean calculation); this "
                   "result is a proof of a known figure",
             claim_text="+/-265 ppM (Knight 2013)",
             verdicts=lambda W, B: [
                 {"claim": "+/-265 ppM", "verdict": "holds only to rounding" if W > 265e-6 else "claim holds",
                  "why": f"proven between {ppm(W)} and {ppm(B)}"},
                 {"claim": "+/- < 0.03%", "verdict": "claim holds", "why": f"proven at most {pct(B)}"}],
             verdict=lambda W, B: f"the quoted figure is right to the digits given: {ppm(W)} to {ppm(B)}"),
        dict(id="rf-wheeler-1982-knight-min-runout", coefs=Q.RF_W82_KNIGHT_RUNOUT, delta="1e-3",
             title="Wheeler's 1982 coil formula re-fitted for the smallest maximum error (Knight, 2013)",
             consts="k0 = 2.3056, k1 = 3.2009, k2 = 1.7904",
             citation=KNIGHT + ", section 8d, formula W82-7.3",
             claims=[{"wording": "A subsequent machine optimisation then reduced the error to 163ppM (W82-7.3) "
                                 "[table: +/-163]", "source": KNIGHT + " (original for this variant, read)",
                      "url": KNIGHT_URL, "claimed_error": 163e-6, "kind": "relative"}],
             original="FOUND: Knight 2013, section 8d (text, table and macro W827opt)",
             prior="Knight's own figure (machine comparison with an arithmetic-geometric-mean calculation); this "
                   "result is a proof of a known figure",
             claim_text="+/-163 ppM (Knight 2013)",
             verdicts=lambda W, B: [
                 {"claim": "+/-163 ppM", "verdict": "holds only to rounding" if W > 163e-6 else "claim holds",
                  "why": f"proven between {ppm(W)} and {ppm(B)}; for very short coils the error tends to 0 only "
                         "logarithmically (k0 is not the analytic constant), covered by the lemma"}],
             verdict=lambda W, B: f"the quoted figure is right to the digits given: {ppm(W)} to {ppm(B)}"),
        dict(id="rf-weaver-coil", coefs=Q.RF_W82_WEAVER, delta="1e-3",
             title="Weaver's continuous formula for the inductance of a single-layer coil (Weaver, 2010)",
             consts="k0 = 1/(ln(8/pi) - 1/2), k1 = 3.437, k2 = 24/(3 pi^2 - 16), and the extra term "
                    "-0.47/(0.755 + d/l)^1.44 added to the denominator k0 + k1 (l/d) + k2 (l/d)^2",
             citation="R. Weaver, 'Numerical methods for inductance calculation', part 3b (electronbunker.ca, 2010); "
                      "printed with a verified macro in " + KNIGHT + ", section 8e, formula W82-7W",
             claims=[{"wording": "the following values are found to reduce the maximum error to +/-20.5 ppM ... "
                                 "+/-21 ppM is still, for all practical purposes, exact",
                      "source": KNIGHT + ", section 8e (secondary, read)", "url": KNIGHT_URL,
                      "claimed_error": 20.5e-6, "kind": "relative"},
                     {"wording": "giving a maximum error of 20.5 ppM", "source": "R. Weaver, part 3b (original; the "
                      "text was read, the formula there is an image)", "url": WEAVER_URL, "claimed_error": 20.5e-6,
                      "kind": "relative"}],
             original="FOUND: the accuracy statement on Weaver's page; the formula and coefficients were taken from "
                      "Knight 2013 section 8e (text and macro W82W), which uses the analytic k0 and k2",
             prior="Knight 2013, section 8e, error curve against an arithmetic-geometric-mean calculation; this "
                   "result is a proof of a known figure",
             claim_text="+/-20.5 ppM (Weaver; Knight)",
             verdicts=lambda W, B: [
                 {"claim": "maximum error +/-20.5 ppM", "verdict": "holds only to rounding" if W > 20.5e-6 else
                  "claim holds", "why": f"proven between {ppm(W)} and {ppm(B)}"},
                 {"claim": "+/-21 ppM (Knight)", "verdict": "claim holds", "why": f"proven at most {ppm(B)}"}],
             verdict=lambda W, B: f"the quoted figure is right to the digits given: {ppm(W)} to {ppm(B)}"),
        dict(id="rf-weaver-coil-5dp", coefs=Q.RF_W82_WEAVER_5DP, delta="1e-3",
             title="Weaver's continuous coil formula with the five-decimal constants of his page (Weaver, 2010)",
             consts="k0 = 2.30038, k1 = 3.437, k2 = 1.76356, and the extra term -0.47/(0.755 + d/l)^1.44 added to "
                    "the denominator (spreadsheet form kL = (Ln(1 + pi u/2) + 1/(k1 + k2/u + k3/u^2 + "
                    "k4/(u + s4)^e4))/(u pi/2), u = d/l, with k1 = 2.30038, k2 = 3.437, k3 = 1.76356, k4 = -0.47, "
                    "s4 = 0.755, e4 = 1.44)",
             citation="R. Weaver, 'Numerical methods for inductance calculation', part 3b (electronbunker.ca, 2010), "
                      "eq. (34)",
             claims=[{"wording": "giving a maximum error of 20.5 ppM", "source": "R. Weaver, part 3b (original; the "
                      "text was read: spreadsheet form and coefficient list; the typeset formula there is an image)",
                      "url": WEAVER_URL, "claimed_error": 20.5e-6, "kind": "relative"},
                     {"wording": "The accuracy is maintained, incidentally, if the 5 decimal-place values for k0 and "
                                 "k2 are used in lieu of evaluating them from natural constants.",
                      "source": KNIGHT + ", section 8e (secondary, read)", "url": KNIGHT_URL,
                      "claimed_error": 20.5e-6, "kind": "relative"}],
             original="FOUND: the accuracy statement, the spreadsheet form and the coefficient list in the text of "
                      "Weaver's page",
             prior="Knight 2013, section 8e (error curve for the analytic-constant version); none found for the "
                   "five-decimal version",
             claim_text="20.5 ppM (Weaver), five-decimal constants",
             verdicts=lambda W, B: [
                 {"claim": "maximum error of 20.5 ppM, with k0 = 2.30038 and k2 = 1.76356",
                  "verdict": ("claim holds" if B <= 20.5e-6 else "holds only to rounding" if W < 20.55e-6 else
                              "slightly too optimistic"),
                  "why": f"proven between {ppm(W)} and {ppm(B)}: rounding k0 to five decimals moves the largest "
                         "error up by about 0.06 ppm; with the analytic constants it is 20.51 ppm "
                         "(rf-weaver-coil)"}],
             verdict=lambda W, B: f"{ppm(W)} to {ppm(B)}: a hair above the quoted 20.5 ppM"),
    ]
    for e in w82:
        log(e["id"])
        c = e["coefs"]
        main, other, L, rl, rs = coil(e["id"], Q.rf_w82_long(c), Q.rf_w82_short(c),
                                      lambda d, c=c: Q.rf_w82_short_lemma(d, c), e["delta"])
        ts = two_sided(main, L["bound"], extra=[other])
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        formulas.append({
            "id": e["id"], "area": "rf", "title": e["title"],
            "plain": "A single formula for the inductance of a single-layer coil of any length-to-diameter ratio, "
                     "used in place of the elliptic-integral (Nagaoka) calculation in coil design.",
            "formula": W82_FORM + "; " + e["consts"],
            "exact": COIL_EXACT, "citation": e["citation"], "claims": e["claims"],
            "original_wording": e["original"], "prior_error_analysis": e["prior"],
            "stated_range": "all coil shapes (no restriction on l/d)",
            "proven_range": COIL_RANGE.replace("delta", e["delta"]),
            **ts,
            "lemmas": [lem(L, SHORT_STMT + " (rf_w82_short_lemma)")],
            "runs": [rl, rs],
            "verdicts": e["verdicts"](W, B), "verdict": e["verdict"](W, B),
            "claim_text": e["claim_text"], "range_text": "all coil shapes",
            "spoiled_test": "test_rf_w82_spoiled",
        })

    # ------------------------------------------------------------------ 7. Wheeler's long-coil formula, asymptotic form
    log("Wheeler 25a")
    for cid, cval, claim, word in (
            ("rf-wheeler-asymptotic-coil", "0.45", 0.0033,
             "Ls = mu N^2 (pi r^2/l) [1/(1 + 0.45 D/l)] [Henrys] with an accuracy of +/- 0.33 % for l >= 0.4D."),
            ("rf-wheeler-asymptotic-coil-4502", "0.4502", 0.0032,
             "a small adjustment of the empirical coefficient from 0.45 to 0.4502 reduces the maximum error for the "
             "range l/D >= 0.4 from 0.33 to 0.32%.")):
        r = run(f"1/(1 + {cval} d/l), d/l in [0, 2.5]", Q.rf_coil_long, lambda env, c=cval: Q.rf_w25a(env, c),
                {"x": (0, 2.5)})
        ts = two_sided(r)
        W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
        verdict = "claim holds" if B <= claim else ("holds only to rounding" if round(100 * W, 2) == round(
            100 * claim, 2) else "claim too optimistic")
        formulas.append({
            "id": cid, "area": "rf",
            "title": f"Long-coil inductance formula k = 1/(1 + {cval} d/l) (Wheeler's 1925 formula in asymptotic "
                     "form; Ramo, Whinnery and Van Duzer 1965; Knight 2013)",
            "plain": "The textbook one-line formula for the inductance of a single-layer coil, in SI form: the "
                     "long-solenoid value divided by 1 + 0.45 d/l.",
            "formula": f"L = mu pi r^2 N^2/(l (1 + {cval} D/l)), that is k_N ~ 1/(1 + {cval} D/l)",
            "exact": COIL_EXACT,
            "citation": KNIGHT + ", section 8c, formula W25a (the 0.45 form is in Ramo, Whinnery and Van Duzer, "
                        "'Fields and Waves in Communication Electronics', 1965, attributed to Wheeler 1928)",
            "claims": [{"wording": word, "source": KNIGHT + " (read)", "url": KNIGHT_URL, "claimed_error": claim,
                        "kind": "relative"}],
            "original_wording": "FOUND: Knight 2013, section 8c",
            "prior_error_analysis": "Knight's own figure (error curve against an arithmetic-geometric-mean "
                                    "calculation); this result is a proof of a known figure. Wheeler's inch formula "
                                    "itself was audited in batch 2 (wheeler-single-layer-coil)",
            "stated_range": "l >= 0.4 D (d/l <= 2.5)",
            "proven_range": "d/l in [0, 2.5] by the box prover, the infinitely long coil d/l = 0 included (k_N is "
                            "analytic there)",
            **ts, "lemmas": [], "runs": [r],
            "verdicts": [{"claim": f"+/- {pct(claim, 2)} for l >= 0.4 D", "verdict": verdict,
                          "why": f"proven between {pct(W)} and {pct(B)}, the largest error at d/l = "
                                 f"{r['witness']['x']:.4g}"}],
            "verdict": f"{verdict}: {pct(W)} to {pct(B)}",
            "claim_text": f"+/- {pct(claim, 2)} for l >= 0.4 D (Knight 2013)", "range_text": "l/d >= 0.4",
            "spoiled_test": "test_rf_w25a_spoiled",
        })

    # ------------------------------------------------------------------ 8. Hilberg's K/K'
    log("Hilberg K/K'")
    ru = run("upper branch, k in [0.70710679, 0.8]", Q.rf_kratio, Q.rf_hilberg_upper, {"k": (0.70710679, 0.8)})
    rlow = run("lower branch, k in [0.6, 0.70710678]", Q.rf_kratio, Q.rf_hilberg_lower, {"k": (0.6, 0.70710678)})
    Lh = Q.rf_hilberg_lemma("0.7071067811865475")          # just below 1/sqrt(2): covers the whole of both branches
    Lh8 = Q.rf_hilberg_lemma("0.8")
    sup = Q.rf_hilberg_limit()
    log(f"  theta-function lemma: {Lh}; beyond the boxes: {Lh8}; exact supremum {sup}")
    ts = two_sided(ru, Lh["bound"], extra=[rlow])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    formulas.append({
        "id": "rf-hilberg-elliptic-ratio", "area": "rf",
        "title": "Hilberg's logarithmic approximation of the elliptic-integral ratio K(k)/K'(k) (Hilberg, 1969)",
        "plain": "The standard shortcut for the ratio of complete elliptic integrals that gives the exact "
                 "impedance of coplanar waveguide, coplanar strips, stripline and coupled lines; it is built into "
                 "most transmission-line calculators.",
        "formula": "K/K' ~ (1/pi) ln(2 (1 + sqrt k)/(1 - sqrt k)) for 1/sqrt(2) <= k < 1; K/K' ~ pi/ln(2 (1 + "
                   "sqrt k')/(1 - sqrt k')) for 0 < k <= 1/sqrt(2), k' = sqrt(1 - k^2)",
        "exact": "K(k)/K(sqrt(1 - k^2)), each K through Gauss's 2F1 in Arb (enclosed by its end values); and, "
                 "independently, the exact error ln T(q)/ln(1/q) from Jacobi's theta functions",
        "citation": "W. Hilberg, 'From approximations to exact relations for characteristic impedances', IEEE "
                    "Trans. Microwave Theory Tech. 17(5), 259-265 (1969)",
        "claims": [
            {"wording": "the first, second, and third approximations having a greatest relative error of the order "
                        "of 10^-3, 10^-6, and 10^-12, respectively", "source": "Hilberg 1969, abstract (original; "
             "the abstract was read through an index page, the paper itself is paywalled)",
             "url": "https://doi.org/10.1109/TMTT.1969.1126946", "kind": "relative"},
            {"wording": "While [Collin] states that the accuracy of the above formulae is close to 10^-5, [Gupta, "
                        "Garg, Bahl] claims it to be 3*10^-6.", "source": "Qucs technical papers, 'Coplanar "
             "waveguides' (secondary, read)", "url": "https://qucs.sourceforge.net/tech/node86.html",
             "claimed_error": 3e-6, "kind": "relative"}],
        "original_wording": "NOT FOUND in full: only the abstract of Hilberg 1969 was read; the two-branch formula "
                            "is tested as printed in the Qucs technical papers (eq. 12.4, 12.5), which quote Collin "
                            "and Gupta et al. for the accuracy; no original author is said to be wrong",
        "prior_error_analysis": "the figures above (Hilberg: order 10^-6; Gupta et al.: 3e-6; Collin: close to "
                                "1e-5); no derivation of the exact maximum was found. The exact value follows from "
                                "the theta-function identity in the lemma: sup = ln T(e^-pi)/pi = 2.2201e-6 at "
                                "k = 1/sqrt(2)",
        "stated_range": "0 < k < 1 (both branches)",
        "proven_range": "the whole range 0 < k < 1 by the theta-function lemma (an exact error expression); "
                        "independently from the elliptic integrals themselves on k in [0.6, 0.70710678] (lower "
                        "branch) and [0.70710679, 0.8] (upper branch) by the box prover",
        **ts,
        "exact_supremum": {"value": float(sup.mid()), "enclosure": str(sup),
                           "where": "k = 1/sqrt(2), approached from the upper branch"},
        "lemmas": [lem(Lh, "relative error = ln T(q')/ln(1/q') (upper branch) or -ln T/(ln(1/q) + ln T) (lower "
                           "branch), T(q) = (1 + 2q^4 + 2q^16 + ...)/(1 + q^8 + q^24 + ...), from sqrt(k) = "
                           "theta4(q')/theta3(q'); at most 2q^4/((1 - q^12) ln(1/q)), increasing in q, and the "
                           "nome falls away from k = 1/sqrt(2) (rf_hilberg_lemma)"),
                   lem(Lh8, "the same bound on the part outside the boxes (k >= 0.8 and, by symmetry, k <= 0.6)")],
        "runs": [ru, rlow],
        "verdicts": [
            {"claim": "3e-6 (Gupta, Garg and Bahl, as quoted by the Qucs papers)", "verdict": "claim holds",
             "why": f"proven between {W:.5g} and {B:.5g}; the exact supremum is {float(sup.mid()):.6g} at "
                    "k = 1/sqrt(2)"},
            {"claim": "close to 1e-5 (Collin, as quoted by the Qucs papers)", "verdict": "claim holds",
             "why": f"the proven error is at most {B:.4g}, 4.5 times smaller"},
            {"claim": "greatest relative error of the order of 10^-6 (Hilberg, second approximation)",
             "verdict": "claim holds", "why": f"proven {W:.4g} to {B:.4g}"}],
        "verdict": f"holds: the error is at most {B:.4g} (exactly 2.2201e-6 at k = 1/sqrt(2))",
        "claim_text": "3e-6 (Gupta et al.); order of 10^-6 (Hilberg 1969)", "range_text": "0 < k < 1",
        "spoiled_test": "test_rf_hilberg_spoiled",
        "notes": "Hilberg's first and third approximations were not tested: their exact printed forms were not "
                 "accessible.",
    })

    # ------------------------------------------------------------------ 9. Stripline
    log("stripline")
    ap = Q.rf_strip_approx()
    rn = run("w/b in [0.05, 0.35]", Q.rf_strip_exact, ap, {"w": (0.05, 0.35)})
    rw = run("w/b in [0.35, 6]", Q.rf_strip_exact, Q.rf_strip_approx(narrow=False), {"w": (0.35, 6)})
    Ls = Q.rf_strip_wide_lemma("6")
    r1 = C.prove_ratio(Q.rf_strip_exact, Q.rf_strip_approx(narrow=False), 0.01, {"w": (0.38, 6)})
    log(f"  within 1% on w/b in [0.38, 6]: {r1['proven']}; wide lemma {Ls}")
    if not r1["proven"]:
        raise SystemExit("stripline: the 1% bound on [0.38, 6] is not proven")
    ts = two_sided(rn, Ls["bound"], extra=[rw])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    formulas.append({
        "id": "rf-stripline-zero-thickness", "area": "rf",
        "title": "Closed-form characteristic impedance of stripline, zero strip thickness (the w_e/b + 0.441 formula)",
        "plain": "The formula printed in microwave textbooks and circuit-board impedance calculators for a strip "
                 "centred between two ground planes.",
        "formula": "Z0 = (30 pi/sqrt(eps_r)) / (w_e/b + 0.441); w_e/b = w/b for w/b >= 0.35, w_e/b = w/b - "
                   "(0.35 - w/b)^2 for w/b < 0.35 (strip thickness t = 0)",
        "exact": "Cohn's conformal-mapping result for a zero-thickness strip: Z0 = (30 pi/sqrt(eps_r)) K(k)/K(k'), "
                 "k = sech(pi w/(2b)), k' = tanh(pi w/(2b)); K through Gauss's 2F1 in Arb",
        "citation": "S. B. Cohn, 'Characteristic impedance of the shielded-strip transmission line', IRE Trans. MTT "
                    "2(2), 52-57 (1954) (exact); the closed form as in M. Steer, 'Microwave and RF Design II: "
                    "Transmission Lines', section 3.7, and Wikipedia 'Stripline' (thin-strip formulas with t = 0)",
        "claims": [
            {"wording": "The accuracy of these formulas is better than 1% for W/(b - t) > 0.05 and t/b < 0.025.",
             "source": "M. Steer, 'Microwave and RF Design II', section 3.7 Stripline (LibreTexts; secondary, read)",
             "url": "https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electronics/"
                    "Microwave_and_RF_Design_II_-_Transmission_Lines_(Steer)/03%3A_Planar_Transmission_Lines/"
                    "3.07%3A_Stripline", "claimed_error": 0.01, "kind": "relative"},
            {"wording": "The accuracy of the formula is claimed to be at least 1% for W/(H-T) > .05 and T < 0.025.",
             "source": "Wikipedia, 'Stripline' (secondary, read)", "url": "https://en.wikipedia.org/wiki/Stripline",
             "claimed_error": 0.01, "kind": "relative"}],
        "original_wording": "NOT FOUND: the origin of the 1% statement (it accompanies the thin-strip formulas, which "
                            "reduce to the tested form at t = 0) was not traced to a primary paper; tested as quoted "
                            "by Steer and by Wikipedia; no original author is said to be wrong",
        "prior_error_analysis": "none found for the zero-thickness form against Cohn's exact result",
        "stated_range": "w/b > 0.05 (with t/b < 0.025; tested at t = 0, where an exact reference exists)",
        "proven_range": "w/b in [0.05, 0.35] and [0.35, 6] by the box prover; w/b >= 6 by the wide-strip lemma",
        **ts,
        "lemmas": [lem(Ls, "for w/b >= X: 1/exact = K'/K lies in [w/b + 2 ln 2/pi + lam - 8q/pi, w/b + 2 ln 2/pi + "
                           "lam], lam = (2/pi) ln(1 + exp(-pi w/b)), from k = 4 sqrt(q) prod((1 + q^2n)/(1 + "
                           "q^(2n-1)))^4 (rf_strip_wide_lemma); the formula's 0.441 stands for 2 ln 2/pi = 0.44127")],
        "runs": [rn, rw, {**r1, "label": "within 1% on w/b in [0.38, 6]"}],
        "verdicts": [
            {"claim": "better than 1% for w/b > 0.05 (at zero thickness)", "verdict": "claim too optimistic",
             "why": f"proven between {pct(W)} and {pct(B)} at w/b = {rn['witness']['w']:.4g}; the formula is within "
                    "1% for w/b >= 0.38 (proven on [0.38, 6] and by the lemma beyond)"}],
        "verdict": f"too optimistic at zero thickness: the error reaches {pct(W)} (ceiling {pct(B)}) in the narrow-"
                   "strip correction region w/b < 0.35",
        "claim_text": "better than 1% for w/(b - t) > 0.05, t/b < 0.025 (Steer; Wikipedia)",
        "range_text": "w/b >= 0.05, t = 0",
        "spoiled_test": "test_rf_strip_spoiled",
        "not_covered": "finite strip thickness (0 < t/b < 0.025): no closed-form exact reference; not covered here",
    })

    # ------------------------------------------------------------------ 10. IEC 60287 skin-effect factor
    log("IEC 60287 skin effect")
    ri = run("x_s in [0.2, 2.8]", Q.rf_skin_rac, Q.rf_iec_skin, {"x": (0.2, 2.8)}, logs=["x"])
    Li = Q.rf_iec_small_lemma("0.2")
    log(f"  small-argument lemma {Li}")
    ts = two_sided(ri, Li["bound"])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    formulas.append({
        "id": "rf-iec60287-skin-effect", "area": "rf",
        "title": "IEC 60287 skin-effect factor of a round conductor, y_s = x_s^4/(192 + 0.8 x_s^4)",
        "plain": "The formula cable engineers use for the rise of a conductor's resistance with frequency when "
                 "rating power cables (IEC 60287-1-1).",
        "formula": "R_ac/R_dc = 1 + y_s, y_s = x_s^4/(192 + 0.8 x_s^4), x_s^2 = 8 pi f 1e-7 k_s/R' (k_s = 1: solid "
                   "round conductor, for which x_s = sqrt(2) a/delta)",
        "exact": "R_ac/R_dc = Re[(w/2) I0(w)/I1(w)], w = (1 + i) a/delta = x_s e^(i pi/4) (the Kelvin-function "
                 "solution for an isolated solid round wire); Bessel functions of complex argument in Arb, wide "
                 "balls through the Riccati equation of the ratio",
        "citation": "IEC 60287-1-1, 'Electric cables - Calculation of the current rating', clause 2.1.2 (skin "
                    "effect factor); formula as printed in secondary sources",
        "claims": [{"wording": "For 0 < x_s <= 2.8: y_s = x_s^4/(192 + 0.8 x_s^4)", "source": "ELEK, 'Skin and "
                    "proximity effects on AC resistance calculations', quoting IEC 60287-1-1 (secondary, read)",
                    "url": "https://elek.com/articles/skin-and-proximity-effects-on-ac-resistance-calculations/",
                    "kind": "relative"}],
        "original_wording": "NOT FOUND: the IEC standard is paywalled; the formula and its range x_s <= 2.8 are "
                            "tested as printed by the secondary source; no accuracy figure is given there",
        "prior_error_analysis": "none found with a stated maximum for this branch",
        "stated_range": "0 < x_s <= 2.8, solid round conductor (k_s = 1)",
        "proven_range": "x_s in [0.2, 2.8] by the box prover; 0 < x_s <= 0.2 by the small-argument lemma",
        **ts,
        "lemmas": [lem(Li, "for x <= 0.2 the exact ratio is enclosed by the alternating Kelvin series (ber, bei "
                           "and their derivatives, six terms and a Leibniz remainder) and the formula by ball "
                           "arithmetic on x^4 in [0, 0.2^4] (rf_kelvin_small, rf_iec_small_lemma)")],
        "runs": [ri],
        "verdicts": [{"claim": "no accuracy figure is quoted", "verdict": "proven error supplied",
                      "why": f"the resistance ratio 1 + y_s is within {pct(B)} of the exact value (at least "
                             f"{pct(W)} at x_s = {ri['witness']['x']:.4g}); the formula reads low"}],
        "verdict": f"proven error supplied: {pct(W)} to {pct(B)} on the resistance ratio for x_s <= 2.8",
        "claim_text": "no figure (IEC 60287-1-1 formula, valid for x_s <= 2.8)", "range_text": "0 < x_s <= 2.8",
        "spoiled_test": "test_rf_iec_spoiled",
        "notes": "The error is that of the resistance ratio R_ac/R_dc = 1 + y_s for an isolated solid round wire; "
                 "the branches for x_s > 2.8 are listed under skipped.",
    })

    # ------------------------------------------------------------------ 11-12. Knight's internal-inductance formula
    log("Knight ACA3.74ML internal inductance")
    aca = {}
    for sign in (1, -1):
        f = Q.rf_aca_theta(sign=sign)
        r = run(f"sign {sign:+d}: x in [0.05, 100]", Q.rf_skin_theta, f, {"x": (0.05, 100)}, logs=["x"])
        lo, hi = Q.rf_aca_small_lemma("0.05", sign=sign), Q.rf_aca_large_lemma("100", sign=sign)
        log(f"  lemmas: {lo} {hi}")
        aca[sign] = (r, lo, hi, two_sided(r, lo["bound"], hi["bound"]))
    ACA_FORM = ("L_i = (mu/(2 pi)) (delta/d) [1 - exp(-(d/(4 delta))^3.74)]^(1/3.74) / (1 {s} y), y = 0.02369/"
                "(1 + 0.2824 (z^1.4754 - z^-2.793)^2)^0.8955, z = (0.27445/sqrt 2)(d/delta)")
    ACA_EXACT = ("L_i/L_i(dc) = (8/x^2) Im[(w/2) I0(w)/I1(w)], w = (1 + i) a/delta, x = sqrt(2) a/delta (internal "
                 "impedance of an isolated solid round wire; L_i(dc) = mu/(8 pi)); Bessel functions of complex "
                 "argument in Arb, wide balls through the Riccati equation of the ratio")
    ACA_CLAIM = {"wording": "A suitable formula for solenoid modelling is the ACA3.74ML approximation, which is "
                            "accurate to within +/-0.034%.", "source": KNIGHT + ", section 6, eq. (6.1) and (6.4) "
                 "(read)", "url": KNIGHT_URL, "claimed_error": 0.00034, "kind": "relative"}
    ACA_LEMMAS = lambda lo, hi: [
        lem(lo, "for x <= 0.05 the exact ratio is enclosed by the alternating Kelvin series and the formula by "
                "(1 - t/2)^(1/n) <= ((1 - e^-t)/t)^(1/n) <= 1 and 0 < y <= y(z0) (rf_aca_small_lemma)"),
        lem(hi, "for x >= 100: I0/I1 by the Hankel expansion with the error bounds of DLMF 10.40(iii) "
                "(rf_skin_large), giving Theta = (2 sqrt 2/x)(1 + 2 sqrt 2 Im D/x); the formula's factors are "
                "monotone there (rf_aca_large_lemma)")]
    ACA_RANGE = ("x = sqrt(2) a/delta in [0.05, 100] by the box prover (log scale); 0 < x <= 0.05 by the "
                 "small-argument lemma; x >= 100 by the large-argument lemma: all frequencies")
    r, lo, hi, ts = aca[1]
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    rp, lop, hip, tsp = aca[-1]
    Wp, Bp = tsp["witness_lower_bound"], tsp["proven_upper_bound"]
    v = "claim holds" if B <= 0.00034 else ("holds only to rounding" if round(1e5 * W) == 34 else
                                             "claim too optimistic")
    formulas.append({
        "id": "rf-knight-internal-inductance", "area": "rf",
        "title": "Knight's formula for the internal inductance of a round wire at any frequency (ACA3.74ML, "
                 "Knight 2010), with the correction as 1/(1 + y)",
        "plain": "A closed formula for how the inductance stored inside a wire falls as the skin effect sets in; "
                 "used in coil and transmission-line models in place of Bessel functions.",
        "formula": ACA_FORM.format(s="+"),
        "exact": ACA_EXACT,
        "citation": "D. W. Knight, 'Practical continuous functions for the internal impedance of solid cylindrical "
                    "conductors' (2010), as summarised in " + KNIGHT + ", section 6",
        "claims": [ACA_CLAIM],
        "original_wording": "FOUND in the author's summary (Knight 2013, section 6); the 2010 article itself was "
                            "not accessible. The summary prints the correction as a division by (1 - y); with that "
                            "sign the formula is 4.9% off (see 'as_printed_reading' in this entry), with "
                            "(1 + y) it reproduces the quoted accuracy, so (1 + y) is taken as the intended form",
        "prior_error_analysis": "the author's own figure +/-0.034% (spreadsheet comparison with the Bessel-function "
                                "solution); this result is a proof of a known figure",
        "stated_range": "all frequencies (all d/delta)",
        "proven_range": ACA_RANGE,
        **ts, "lemmas": ACA_LEMMAS(lo, hi), "runs": [r],
        "verdicts": [{"claim": "accurate to within +/-0.034%", "verdict": v,
                      "why": f"proven between {pct(W, 5)} and {pct(B, 5)} at x = {r['witness']['x']:.4g} "
                             f"(a/delta = {r['witness']['x'] / 2 ** 0.5:.4g}), for the form with 1/(1 + y)"}],
        "verdict": f"{v} for the form with 1/(1 + y): {pct(W, 5)} to {pct(B, 5)}",
        "claim_text": "within +/-0.034% (Knight)", "range_text": "all frequencies",
        "spoiled_test": "test_rf_aca_spoiled",
    })
    formulas[-1]["as_printed_reading"] = ({
        "id": "rf-knight-internal-inductance-as-printed", "area": "rf",
        "title": "Knight's internal-inductance formula exactly as printed in 'Solenoid inductance calculation' "
                 "(eq. 6.1, division by 1 - y)",
        "plain": "The same formula, read literally from the 2013 solenoid document: the sign in front of the small "
                 "correction y matters.",
        "formula": ACA_FORM.format(s="-"),
        "exact": ACA_EXACT,
        "citation": KNIGHT + ", section 6, eq. (6.1) and (6.4)",
        "claims": [ACA_CLAIM],
        "original_wording": "FOUND: Knight 2013, eq. (6.1), read from the rendered page: the fraction's denominator "
                            "is 'd (1 - y)'",
        "prior_error_analysis": "none found for the printed form",
        "stated_range": "all frequencies (all d/delta)",
        "proven_range": ACA_RANGE,
        **tsp, "lemmas": ACA_LEMMAS(lop, hip), "runs": [rp],
        "verdicts": [{"claim": "accurate to within +/-0.034%, for the formula as printed",
                      "verdict": "claim too optimistic",
                      "why": f"as printed the error reaches {pct(Wp)} (ceiling {pct(Bp)}) at x = "
                             f"{rp['witness']['x']:.4g}; with 1/(1 + y) in place of 1/(1 - y) the same formula is "
                             f"within {pct(B, 5)}, so the printed sign looks like a slip in the summary, not an "
                             "error in the fit"}],
        "verdict": f"as printed the formula is {pct(Wp)} off; the quoted 0.034% belongs to the form with 1/(1 + y)",
        "claim_text": "within +/-0.034% (Knight), formula as printed with 1/(1 - y)",
        "range_text": "all frequencies",
        "spoiled_test": "test_rf_aca_spoiled",
        "notes": "A reading of the printed formula in one mirrored copy of the document, not a statement that the "
                 "author's fit is wrong: the author's primary 2010 article was not accessible for comparison, and "
                 "the sign should be checked against the author's own copy before it is relied on. Kept as a note "
                 "inside the main entry, not counted as an entry.",
    })

    # ------------------------------------------------------------------ 13. Loop of round wire
    log("loop inductance")
    r5 = run("r/r_w in [5, 1000]", Q.rf_loop_exact, Q.rf_loop_approx, {"R": (5, 1000)}, logs=["R"])
    r10 = run("r/r_w in [10, 1000]", Q.rf_loop_exact, Q.rf_loop_approx, {"R": (10, 1000)}, logs=["R"])
    Ll = Q.rf_loop_lemma("1000")
    log(f"  large-loop lemma {Ll}")
    ts = two_sided(r5, Ll["bound"])
    W, B = ts["witness_lower_bound"], ts["proven_upper_bound"]
    B10 = max(r10["bound"], Ll["bound"])
    formulas.append({
        "id": "rf-loop-inductance", "area": "rf",
        "title": "External inductance of a circular loop of round wire, L = mu r (ln(8 r/r_w) - 2)",
        "plain": "The standard formula for the inductance of a single circular turn of wire (loop antennas, "
                 "one-turn coils), against Maxwell's exact elliptic-integral value.",
        "formula": "L = mu r [ln(8 r/r_w) - 2] (r loop radius, r_w wire radius; internal inductance not included)",
        "exact": "Maxwell's mutual inductance of two equal coaxial circular filaments of radius r a distance r_w "
                 "apart (the geometric-mean-distance definition M(r, r, r_w) used by Knight): M = mu r [(2/k - k) K "
                 "- (2/k) E], k^2 = 4 r^2/(4 r^2 + r_w^2); K and E through Gauss's 2F1 in Arb",
        "citation": "J. C. Maxwell, 'A Treatise on Electricity and Magnetism', vol. 2, art. 701 and 704; the "
                    "formula and the comparison in " + KNIGHT + ", section 10 (eq. 10.3)",
        "claims": [{"wording": "it is remarkably good, being asymptotically correct as r/rw -> infinity, and "
                               "exhibiting only -0.32% deviation from the r1 = r2 elliptic integral calculation at "
                               "r/rw = 10 and -1.5% at r/rw = 5", "source": KNIGHT + " (read)", "url": KNIGHT_URL,
                    "claimed_error": 0.015, "kind": "relative"},
                   {"wording": "It is alleged to be accurate for r > 5 rw.", "source": KNIGHT + " (read)",
                    "url": KNIGHT_URL}],
        "original_wording": "FOUND: Knight 2013, section 10 (the figures are Knight's; the formula is Maxwell's)",
        "prior_error_analysis": "Knight's two point values (spreadsheet comparison with the elliptic-integral "
                                "calculation); this result is a proof of known figures, extended to the whole range",
        "stated_range": "r >= 5 r_w",
        "proven_range": "r/r_w in [5, 1000] by the box prover (log scale); r/r_w >= 1000 by the large-loop lemma",
        **ts,
        "from_10": {"range": "r/r_w >= 10", "proven_upper_bound": B10, "witness_lower_bound": r10["error_at_least"],
                    "witness_point": r10["witness"]},
        "lemmas": [lem(Ll, "for r/r_w >= 1000: exact = s L + [s ln s - 2s + rho^2/(2s)] + rem, L = ln(8 r/r_w), "
                           "rho = r_w/(2r), s = sqrt(1 + rho^2), |rem| <= (rho^2/2) L, from the logarithmic "
                           "expansions of K and E (DLMF 19.12.1) with geometric tail bounds (rf_loop_lemma)")],
        "runs": [r5, r10],
        "verdicts": [
            {"claim": "-1.5% at r/r_w = 5", "verdict": "claim holds",
             "why": f"proven between {pct(W)} and {pct(B)} for all r/r_w >= 5, the largest error at r/r_w = "
                    f"{r5['witness']['R']:.4g} (the formula reads low)"},
            {"claim": "-0.32% at r/r_w = 10", "verdict": "claim holds",
             "why": f"proven between {pct(r10['error_at_least'])} and {pct(B10)} for all r/r_w >= 10, the largest "
                    f"error at r/r_w = {r10['witness']['R']:.4g}"},
            {"claim": "accurate for r > 5 r_w (no figure)", "verdict": "proven error supplied",
             "why": f"at most {pct(B)} for r >= 5 r_w and at most {pct(B10)} for r >= 10 r_w"}],
        "verdict": f"the quoted point values are right and are the worst cases: at most {pct(B)} for r >= 5 r_w, "
                   f"{pct(B10)} for r >= 10 r_w",
        "claim_text": "-1.5% at r/r_w = 5, -0.32% at r/r_w = 10 (Knight 2013)", "range_text": "r/r_w >= 5",
        "spoiled_test": "test_rf_loop_spoiled",
    })

    skipped += [
        {"formula": "IEC 60287 skin-effect factor for x_s > 2.8 (quadratic branch to 3.8, linear branch beyond)",
         "why": "the coefficients were seen in one secondary source only, with the sign of the last constant "
                "unclear in the copy read; left out until a second readable source confirms them"},
        {"formula": "Skin-effect resistance approximations (R_ac/R_dc ~ a/(2 delta) + 1/4; the skin-depth annulus "
                    "rule; Knight's truncated-exponential formulas for R_ac)",
         "why": "the document that quotes their maximum errors (Knight, 'Practical continuous functions for the "
                "internal impedance of solid cylindrical conductors') was not accessible (the site's certificate "
                "did not match), and no other source with a quoted figure was found; the exact reference and both "
                "end lemmas are in nullius/published4.py"},
        {"formula": "Wheeler 1982 eq. (5) and (6), Knight's W82-6x, Rosenbaum's coefficients, the Rayleigh-Niven, "
                    "Coffin and Webster-Havelock series for Nagaoka's coefficient",
         "why": "quoted figures exist (Knight 2013, section 8) and the exact reference is the same; left out to "
                "keep the section to distinct formulas"},
        {"formula": "Hilberg's first and third approximations of K/K' (errors of order 1e-3 and 1e-12)",
         "why": "their exact printed forms were not accessible (the 1969 paper is paywalled)"},
        {"formula": "Two-wire line Z0 = 120 ln(2D/d) against 120 acosh(D/d); wire over a ground plane 60 ln(4h/d) "
                    "against 60 acosh(2h/d)",
         "why": "no source with a quoted accuracy figure was found (the sources only say 'for D much greater than "
                "d')"},
        {"formula": "Microstrip impedance (Wheeler, Hammerstad-Jensen)",
         "why": "no closed-form exact reference exists for general w/h; the quoted accuracies are against numerical "
                "field solutions"},
        {"formula": "Stripline with finite strip thickness (Wheeler 1978; the C_f formulas)",
         "why": "no closed-form exact reference; the exact value needs a numerical conformal map"},
        {"formula": "Parallel-plate capacitor fringing (Kirchhoff, Palmer) against Love's integral equation",
         "why": "the exact value needs a validated integral-equation solve; not covered here"},
        {"formula": "Far-field dipole approximation of the mutual inductance of coaxial loops",
         "why": "no source with a quoted accuracy figure was found"},
        {"formula": "Esnault-Pelterie, Welsby and Rosa short-coil formulas",
         "why": "no readable source giving both the formula and a quoted accuracy was found"},
        {"formula": "Steinhart-Hart thermistor equation", "why": "empirical: no exact mathematical reference"},
    ]
    return formulas, skipped


AREAS = ['hastings', 'bessel', 'special', 'statphys', 'friction', 'flow', 'heat', 'mech', 'rf']
AREA_NAMES = {'hastings': 'Handbook approximations (Abramowitz and Stegun): error function, normal distribution, exponential integral, elliptic integrals, gamma, elementary functions', 'bessel': 'Handbook approximations (Abramowitz and Stegun): Bessel and Kelvin functions', 'special': 'Gamma function, Lambert W, error function and normal distribution: closed forms in general use', 'statphys': 'Fermi-Dirac integrals, inverse Langevin function, Debye heat capacity', 'friction': 'Explicit approximations of the Colebrook pipe-friction equation', 'flow': 'Compressible flow, infiltration and open-channel hydraulics', 'heat': 'Heat transfer: one-term series, lumped capacitance, fins, Stefan problem', 'mech': 'Pendulum period, ellipse perimeter, column effective-length factors', 'rf': 'Coils, elliptic-integral ratio, stripline, skin effect, loop inductance'}

# ----------------------------------------------------------------------------- editorial data (stage 2)
# SOURCE_CHECK: the class the independent checker gave each entry it opened the sources of (verify/verification.json,
# 14 December 2026); an entry that is not listed was not independently checked.
SOURCE_CHECK = { "colebrook-brkic-praks-eq26": "CONFIRMED-WITH-CHANGE", "colebrook-praks-brkic-eq28": "CONFIRMED-WITH-CHANGE", "colebrook-praks-brkic-eq30": "CONFIRMED-WITH-CHANGE", "as-26-2-16-normal-cdf": "CONFIRMED-WITH-CHANGE", "as-4-1-42-log10": "CONFIRMED", "as-4-3-100-tan": "CONFIRMED-WITH-CHANGE", "as-4-3-101-tan": "CONFIRMED-WITH-CHANGE", "as-4-3-98-cos": "CONFIRMED", "as-4-3-99-cos": "CONFIRMED", "as-4-4-45-arcsin": "CONFIRMED", "as-4-4-47-arctan": "CONFIRMED", "as-5-1-53-exponential-integral": "CONFIRMED", "lumped-capacitance-cylinder-va": "CONFIRMED-WITH-CHANGE", "lumped-capacitance-sphere-va": "CONFIRMED-WITH-CHANGE", "rf-stripline-zero-thickness": "CONFIRMED-WITH-CHANGE", "fermi-dirac-three-halves-aymerich-humet": "CONFIRMED-WITH-CHANGE", "colebrook-praks-brkic-eq29": "CONFIRMED-WITH-CHANGE", "heisler-one-term-sphere-centre": "CONFIRMED-WITH-CHANGE", "mech-k-factor-braced-french": "CONFIRMED-WITH-CHANGE", "special-nemes": "CONFIRMED-WITH-CHANGE", "fermi-level-nilsson-1973": "CONFIRMED-WITH-CHANGE", "flow-hall-inverse-prandtl-meyer": "CONFIRMED-WITH-CHANGE", "flow-hall-inverse-prandtl-meyer-angle": "CONFIRMED-WITH-CHANGE", "colebrook-chen-1979": "CONFIRMED-WITH-CHANGE", "colebrook-praks-brkic-eq23": "CONFIRMED-WITH-CHANGE", "colebrook-praks-brkic-eq27": "CONFIRMED-WITH-CHANGE", "as-4-1-44-ln": "CONFIRMED", "as-4-2-46-pow10": "CONFIRMED", "as-4-4-46-arcsin": "CONFIRMED", "rf-weaver-coil-5dp": "CONFIRMED-WITH-CHANGE", "inverse-langevin-jedynak-2018-r31": "CONFIRMED-WITH-CHANGE", "inverse-langevin-marchi-arruda": "CONFIRMED-WITH-CHANGE", "inverse-langevin-jedynak-2017": "CONFIRMED-WITH-CHANGE", "flow-circular-critical-depth-shang": "CONFIRMED", "flow-circular-critical-depth-swamee-discharge": "CONFIRMED-WITH-CHANGE", "flow-pitot-incompressible-mach-03": "CONFIRMED", "colebrook-brkic-2011-a": "CONFIRMED", "colebrook-brkic-2011-b": "CONFIRMED", "colebrook-fang-2011": "CONFIRMED", "colebrook-praks-brkic-eq22": "CONFIRMED", "colebrook-praks-brkic-eq25": "CONFIRMED", "colebrook-romeo-royo-monzon-2002": "CONFIRMED", "as-4-1-41-log10": "CONFIRMED", "heisler-one-term-sphere-surface": "CONFIRMED-WITH-CHANGE", "lumped-capacitance-cylinder-r0": "CONFIRMED-WITH-CHANGE", "lumped-capacitance-sphere-r0": "CONFIRMED-WITH-CHANGE", "lumped-capacitance-wall-l": "CONFIRMED-WITH-CHANGE", "mech-pendulum-ganley": "CONFIRMED", "mech-pendulum-kidd-fogg": "CONFIRMED", "mech-pendulum-lima-arun": "CONFIRMED", "mech-pendulum-molina": "CONFIRMED-WITH-CHANGE", "mech-pendulum-small-angle": "CONFIRMED", "rf-knight-internal-inductance": "CONFIRMED-WITH-CHANGE", "rf-weaver-coil": "CONFIRMED-WITH-CHANGE", "rf-wheeler-1982-knight-3244": "CONFIRMED-WITH-CHANGE", "rf-wheeler-1982-knight-asymptotic": "CONFIRMED-WITH-CHANGE", "rf-wheeler-1982-knight-min-runout": "CONFIRMED-WITH-CHANGE", "rf-wheeler-asymptotic-coil": "CONFIRMED-WITH-CHANGE", "special-barry-lambert-wm1": "CONFIRMED-WITH-CHANGE", "special-borjesson-sundberg-q": "CONFIRMED", "special-borjesson-sundberg-q-lower": "CONFIRMED", "special-bowling-normal": "CONFIRMED", "special-polya-normal": "CONFIRMED-WITH-CHANGE", "special-windschitl-short": "CONFIRMED", "fermi-dirac-half-aymerich-humet": "CONFIRMED-WITH-CHANGE", "inverse-langevin-cohen": "CONFIRMED", "inverse-langevin-jedynak-2015": "CONFIRMED", "inverse-langevin-jedynak-2018-r21": "CONFIRMED-WITH-CHANGE", "inverse-langevin-jedynak-2018-r34": "CONFIRMED-WITH-CHANGE", "inverse-langevin-jedynak-2018-r51": "CONFIRMED-WITH-CHANGE", "inverse-langevin-kroger": "CONFIRMED", "inverse-langevin-nguessong": "CONFIRMED", "flow-impact-pressure-series": "CONFIRMED", "colebrook-round-1980": "CONFIRMED", "fin-corrected-length-incropera": "CONFIRMED-WITH-CHANGE", "schmidt-annular-fin-efficiency": "COULD-NOT-VERIFY", "stefan-quasi-steady-ste-0-1": "CONFIRMED-WITH-CHANGE", "stefan-quasi-steady-ste-1": "CONFIRMED-WITH-CHANGE", "rf-iec60287-skin-effect": "CONFIRMED-WITH-CHANGE", "special-gosper": "CONFIRMED-WITH-CHANGE", "special-stirling-corrected": "CONFIRMED", "fermi-dirac-half-boltzmann-form": "CONFIRMED", "bessel-as-9-11-8-kei-prime": "CONFIRMED", "bessel-as-9-4-1-j0": "CONFIRMED", "bessel-as-9-4-4-j1": "CONFIRMED", "bessel-as-9-8-6-k0": "CONFIRMED", "flow-circular-critical-depth-vatankhah": "CONFIRMED", "flow-green-ampt-stone": "CONFIRMED", "as-17-3-36-elliptic-e": "CONFIRMED", "as-26-2-17-normal-cdf": "CONFIRMED-WITH-CHANGE", "as-26-2-20-normal-density": "CONFIRMED-WITH-CHANGE", "as-26-2-21-normal-density": "CONFIRMED-WITH-CHANGE", "as-26-2-22-inverse-normal": "CONFIRMED-WITH-CHANGE", "as-26-2-23-inverse-normal": "CONFIRMED-WITH-CHANGE", "as-4-1-43-ln": "CONFIRMED", "as-4-2-44-exp": "CONFIRMED", "as-4-2-45-exp": "CONFIRMED", "as-4-2-47-pow10": "CONFIRMED", "as-4-4-49-arctan": "CONFIRMED", "as-5-1-55-exponential-integral": "CONFIRMED", "as-7-1-28-erf": "CONFIRMED", "mech-ellipse-ynot": "CONFIRMED", "mech-pendulum-agm-2": "CONFIRMED", "rf-loop-inductance": "CONFIRMED-WITH-CHANGE", "rf-wheeler-1982-coil": "CONFIRMED-WITH-CHANGE", "special-nr-erfcc": "CONFIRMED-WITH-CHANGE", "special-stirling-from-1": "CONFIRMED", "special-tanh-erf": "CONFIRMED-WITH-CHANGE", "fermi-level-joyce-dixon": "CONFIRMED-WITH-CHANGE", "inverse-langevin-petrosyan": "CONFIRMED" }

# LABELS_BEFORE: the label of each entry in the first full run (before the one rule), for the before/after table.
LABELS_BEFORE = { "as-7-1-25-erf": "holds", "as-7-1-26-erf": "holds", "as-7-1-27-erf": "holds", "as-7-1-28-erf": "holds", "as-26-2-16-normal-cdf": "too optimistic", "as-26-2-17-normal-cdf": "holds", "as-26-2-18-normal-cdf": "holds", "as-26-2-19-normal-cdf": "holds", "as-26-2-20-normal-density": "holds", "as-26-2-21-normal-density": "holds", "as-26-2-22-inverse-normal": "holds", "as-26-2-23-inverse-normal": "holds", "as-5-1-53-exponential-integral": "too optimistic", "as-5-1-54-exponential-integral": "holds", "as-5-1-55-exponential-integral": "holds", "as-5-1-56-exponential-integral": "holds", "as-17-3-33-elliptic-k": "holds", "as-17-3-34-elliptic-k": "holds", "as-17-3-35-elliptic-e": "holds", "as-17-3-36-elliptic-e": "holds", "as-6-1-35-gamma": "holds", "as-6-1-36-gamma": "holds", "as-4-1-41-log10": "holds only to rounding", "as-4-1-42-log10": "too optimistic", "as-4-1-43-ln": "holds", "as-4-1-44-ln": "slightly too optimistic", "as-4-2-43-exp": "holds", "as-4-2-44-exp": "holds", "as-4-2-45-exp": "holds", "as-4-2-46-pow10": "slightly too optimistic", "as-4-2-47-pow10": "holds", "as-4-3-96-sin": "holds", "as-4-3-97-sin": "holds", "as-4-3-98-cos": "too optimistic", "as-4-3-99-cos": "too optimistic", "as-4-3-100-tan": "too optimistic", "as-4-3-101-tan": "too optimistic", "as-4-3-102-cot": "holds", "as-4-3-103-cot": "holds", "as-4-4-45-arcsin": "too optimistic", "as-4-4-46-arcsin": "slightly too optimistic", "as-4-4-47-arctan": "too optimistic", "as-4-4-48-arctan": "holds", "as-4-4-49-arctan": "holds", "bessel-as-9-4-1-j0": "holds", "bessel-as-9-4-2-y0": "holds", "bessel-as-9-4-4-j1": "holds", "bessel-as-9-4-5-y1": "holds", "bessel-as-9-8-1-i0": "holds", "bessel-as-9-8-3-i1": "holds", "bessel-as-9-8-5-k0": "holds", "bessel-as-9-8-7-k1": "holds", "bessel-as-9-11-1-ber": "holds", "bessel-as-9-11-2-bei": "holds", "bessel-as-9-11-3-ker": "holds", "bessel-as-9-11-4-kei": "holds", "bessel-as-9-11-5-ber-prime": "holds", "bessel-as-9-11-6-bei-prime": "holds", "bessel-as-9-11-7-ker-prime": "holds", "bessel-as-9-11-8-kei-prime": "holds", "bessel-as-9-4-3-f0": "holds", "bessel-as-9-4-3-theta0": "holds", "bessel-as-9-4-6-f1": "holds", "bessel-as-9-4-6-theta1": "holds", "bessel-as-9-8-2-i0": "holds", "bessel-as-9-8-4-i1": "holds", "bessel-as-9-8-6-k0": "holds", "bessel-as-9-8-8-k1": "holds", "special-stirling-from-1": "holds", "special-stirling-from-10": "holds", "special-stirling-corrected": "proven error supplied", "special-gosper": "proven error supplied", "special-ramanujan-factorial": "holds", "special-windschitl": "holds", "special-windschitl-short": "holds only to rounding", "special-nemes": "too optimistic (one claim or reading; another holds)", "special-lanczos-nr": "holds", "special-barry-lambert-w0": "holds", "special-barry-lambert-wm1": "holds only to rounding", "special-winitzki-erf": "holds", "special-winitzki-erf-0147-relative": "holds", "special-winitzki-erf-0147-absolute": "holds", "special-polya-normal": "holds only to rounding", "special-logistic-normal-1702": "holds", "special-logistic-normal-17": "holds", "special-bowling-normal": "holds only to rounding", "special-soranzo-epure-normal-absolute": "holds", "special-soranzo-epure-normal-relative": "holds", "special-tanh-erf": "holds", "special-borjesson-sundberg-q": "holds only to rounding", "special-borjesson-sundberg-q-upper": "holds", "special-borjesson-sundberg-q-lower": "holds only to rounding", "special-nr-erfcc": "holds", "fermi-dirac-half-bednarczyk": "holds", "fermi-dirac-half-aymerich-humet": "holds only to rounding", "fermi-dirac-three-halves-aymerich-humet": "too optimistic", "fermi-dirac-order-0-aymerich-humet-1983": "holds", "fermi-dirac-orders-half-to-five-halves-aymerich-humet-1983": "holds", "fermi-level-joyce-dixon": "holds", "fermi-level-nilsson-1973": "too optimistic (one claim or reading; another holds)", "fermi-level-nilsson-1973-density": "holds", "fermi-dirac-half-boltzmann-form": "proven error supplied", "inverse-langevin-cohen": "holds only to rounding", "inverse-langevin-puso": "holds", "inverse-langevin-jedynak-2015": "holds only to rounding", "inverse-langevin-kroger": "holds only to rounding", "inverse-langevin-petrosyan": "holds", "inverse-langevin-nguessong": "holds only to rounding", "inverse-langevin-jedynak-2017": "slightly too optimistic (one claim or reading; another holds)", "inverse-langevin-marchi-arruda": "slightly too optimistic", "inverse-langevin-jedynak-2018-r21": "holds only to rounding", "inverse-langevin-jedynak-2018-r31": "slightly too optimistic", "inverse-langevin-jedynak-2018-r32": "holds", "inverse-langevin-jedynak-2018-r51": "holds only to rounding", "inverse-langevin-jedynak-2018-r34": "holds only to rounding", "debye-heat-capacity-goetsch-pade-absolute": "holds", "debye-heat-capacity-goetsch-pade-relative": "holds", "colebrook-moody-1947": "holds", "colebrook-jain-1976": "holds", "colebrook-chen-1979": "slightly too optimistic", "colebrook-zigrang-sylvester-1982": "holds", "colebrook-manadilli-1997": "holds", "colebrook-romeo-royo-monzon-2002": "holds only to rounding", "colebrook-fang-2011": "holds only to rounding", "colebrook-brkic-2011-a": "holds only to rounding", "colebrook-brkic-2011-b": "holds only to rounding", "colebrook-round-1980": "proven error supplied", "colebrook-brkic-praks-eq26": "too optimistic", "colebrook-praks-brkic-eq27": "slightly too optimistic", "colebrook-praks-brkic-eq28": "too optimistic", "colebrook-praks-brkic-eq29": "too optimistic (one claim or reading; another holds)", "colebrook-praks-brkic-eq22": "holds only to rounding", "colebrook-brkic-praks-eq21": "holds", "colebrook-praks-brkic-eq23": "slightly too optimistic", "colebrook-praks-brkic-eq24": "holds", "colebrook-praks-brkic-eq25": "holds only to rounding", "colebrook-praks-brkic-eq30": "too optimistic", "flow-incompressible-density-mach-03": "holds", "flow-pitot-incompressible-mach-03": "holds only to rounding", "flow-impact-pressure-series": "proven error supplied", "flow-hall-inverse-prandtl-meyer": "slightly too optimistic", "flow-hall-inverse-prandtl-meyer-angle": "slightly too optimistic", "flow-green-ampt-li-quadratic": "holds", "flow-green-ampt-stone": "holds", "flow-circular-critical-depth-swamee": "holds", "flow-circular-critical-depth-swamee-discharge": "holds only to rounding", "flow-circular-critical-depth-vatankhah-easa": "holds", "flow-circular-critical-depth-shang": "holds only to rounding", "flow-circular-critical-depth-vatankhah": "holds", "heisler-one-term-sphere-centre": "too optimistic (one claim or reading; another holds)", "heisler-one-term-sphere-surface": "holds only to rounding", "heisler-one-term-cylinder-centre": "holds", "heisler-one-term-cylinder-surface": "holds", "lumped-capacitance-wall-l": "holds only to rounding", "lumped-capacitance-cylinder-va": "too optimistic", "lumped-capacitance-sphere-va": "too optimistic", "lumped-capacitance-cylinder-r0": "holds only to rounding", "lumped-capacitance-sphere-r0": "holds only to rounding", "fin-corrected-length-holman": "holds", "fin-corrected-length-incropera": "proven error supplied", "schmidt-annular-fin-efficiency": "proven error supplied", "stefan-quasi-steady-ste-0-1": "proven error supplied", "stefan-quasi-steady-ste-1": "proven error supplied", "mech-pendulum-small-angle": "holds only to rounding", "mech-pendulum-bernoulli": "holds", "mech-pendulum-kidd-fogg": "holds only to rounding", "mech-pendulum-molina": "holds only to rounding", "mech-pendulum-lima-arun": "holds only to rounding", "mech-pendulum-ganley": "holds only to rounding", "mech-pendulum-agm-1": "holds", "mech-pendulum-agm-2": "holds", "mech-pendulum-agm-3": "holds", "mech-pendulum-lima-2008": "holds", "mech-ellipse-ramanujan-1": "holds", "mech-ellipse-ramanujan-2": "holds", "mech-ellipse-ynot": "holds", "mech-ellipse-zafary": "holds", "mech-ellipse-cantrell-2001": "holds", "mech-k-factor-braced-french": "too optimistic (one claim or reading; another holds)", "mech-k-factor-sway-french": "holds", "rf-lundin-coil": "holds", "rf-wheeler-1982-coil": "holds", "rf-wheeler-1982-knight-3244": "holds only to rounding", "rf-wheeler-1982-knight-asymptotic": "holds only to rounding", "rf-wheeler-1982-knight-min-runout": "holds only to rounding", "rf-weaver-coil": "holds only to rounding", "rf-weaver-coil-5dp": "slightly too optimistic", "rf-wheeler-asymptotic-coil": "holds only to rounding", "rf-wheeler-asymptotic-coil-4502": "holds", "rf-hilberg-elliptic-ratio": "holds", "rf-stripline-zero-thickness": "too optimistic", "rf-iec60287-skin-effect": "proven error supplied", "rf-knight-internal-inductance": "holds only to rounding", "rf-loop-inductance": "holds" }



def J(claim, quoted=None, **kw):
    """One judged claim: its wording, the figure as quoted ('0.05%', '2.5e-5', '21 ppm'; None: no figure), and
    origin ('original' / 'later source'), W and B ('entry', {'key': ...} or a number proven in stage 1), measured,
    sets_label, reading_of, status, detail, correction, digits, exact_expression, not_judged."""
    return {"claim": claim, "quoted": quoted, **kw}


CENGEL_212 = ("Y. A. Cengel, Heat Transfer: A Practical Approach, 2nd ed. (2003), sec. 4-1, p. 212 (read in the book "
              "text by the independent checker; the same sentence is in the 1st, 3rd and 5th editions; the 4th "
              "edition was not opened)")
CENGEL_218 = ("Y. A. Cengel, Heat Transfer: A Practical Approach, 2nd ed. (2003), sec. 4-2, p. 218 (read in the book "
              "text by the independent checker; the same sentence is in Cengel and Ghajar, 5th ed., 2015)")
LUMPED_SAFE = ("With the Biot number formed on Lc = V/As, as the book defines it, Bi = 0.1 gives a centre-to-surface "
               "difference of 4.8% (plane wall), 9.3% (long cylinder) and 13.5% (sphere) of the centre's excess "
               "temperature. The 5 percent figure is right for the plane wall, and for all three shapes when Bi is "
               "formed on the half-thickness or radius. The Bi <= 0.1 rule of thumb itself is not in question. "
               "Incropera (6th ed., sec. 5.2) makes the same point from the other side: V/As is customary, but to "
               "apply the criterion conservatively the length should be the half-thickness or the radius.")
JED18_CIT = ("R. Jedynak, 'A comprehensive study of the mathematical methods used to approximate the inverse Langevin "
             "function', Mathematics and Mechanics of Solids 24(7), 1992-2016 (2019; online 14 November 2018)")
JED18_OLD = "R. Jedynak, Mathematics and Mechanics of Solids 24, 1 (2018)"
PB_LATER = ("the authors' own later paper (P. Praks and D. Brkic, Reports in Mechanical Engineering 1(1), 174-179, "
            "2020, Table 1)")
PB_SRC = ("Praks and Brkic 2020, section 3.2.2 and Table 1; the same sentence in arXiv:2005.07021 v1 and in the journal "
          "version, which print the same formulas and constants (compared by the independent checker); against "
          "Colebrook's equation with 3.71 as the authors write it, over Re 4000 to 1e8 and eps/D 0 to 0.05; a maximum "
          "the authors measured on 8 million quasi-random points")

EDITS = {
    # ------------------------------------------------------------------ friction
    "colebrook-brkic-praks-eq26": {
        "judged": [J("maximal relative error of f 0.0497% (" + PB_SRC + ")", "0.0497%", origin="original",
                     measured=True,
                     detail="The worst point is the smooth-pipe corner Re = 4000, eps/D = 0. The quoted 0.0497% is "
                            "reproduced (0.049718%, computed, not proven) for the paper's eq. (17) with the unrounded "
                            "constants of its eq. (2); the rounded factor 0.8686 of eq. (26) raises it to the proven "
                            "figure. Sampling does not explain the gap: an 8-million-point sample of the printed "
                            "formula gives 0.05218% (computed by the independent checker)")],
        "replace": [("prior_error_analysis", "none found by anyone else",
                     PB_LATER + " tabulates 5.22E-02 % for this approximation with rounded constants, which agrees "
                     "with the proven figure")],
        "append": {"notes": "A reader who uses the 3.7 form of Colebrook's equation (the form stated in the Wikipedia "
                            "article 'Darcy friction factor formulae', which repeats the 0.0497%) should expect up "
                            "to {B:second_reading} from this formula (proven between {W:second_reading} and "
                            "{B:second_reading}); the formula was built for the 3.71 form, so this is a note and not "
                            "a verdict on that article. The 2019 paper (Brkic and Praks, Mathematics 7(1), 34) quotes "
                            "0.045% for its printing (A with 8.0878); that printing has the same worst error "
                            "(0.052184%, computed by the independent checker), since at the worst point the constant "
                            "in A plays no part."},
        "change_reason": "the larger figure came from reading a Wikipedia sentence against the 3.7 form of "
                         "Colebrook's equation; that is now a note, and the authors' own figure sets the label",
    },
    "colebrook-praks-brkic-eq27": {
        "judged": [J("maximal relative error of f 0.0105% (" + PB_SRC + ")", "0.0105%", origin="original",
                     measured=True,
                     correction={"key": "corrected_variant", "computed": 8.4544e-5,
                                 "what": "A = Re eps/8.0878, as the formula was first printed by Brkic and Praks "
                                         "(2019, eq. (6)), in place of the 8.0884 printed in the 2020 review"},
                     detail="The quoted 0.0105% is reproduced (0.010479% at Re = 4000, eps/D = 0; computed, not "
                            "proven) for the paper's eq. (18) with the unrounded constants of its eq. (2). Sampling "
                            "does not explain the gap (an 8-million-point sample of the printed formula gives "
                            "0.01075%, computed by the independent checker)")],
        "replace": [("prior_error_analysis", "none found by anyone else",
                     PB_LATER + " tabulates 8.45E-03 % for this formula with the constants 8.0878 and 0.7794, which "
                     "agrees with the corrected variant here")],
        "change_reason": "the excess exists only with the constant 8.0884 printed in the 2020 review; with 8.0878, "
                         "as first printed in 2019, the quoted figure is met",
    },
    "colebrook-praks-brkic-eq28": {
        "judged": [J("maximal relative error of f 0.00337% (" + PB_SRC + ")", "0.00337%", origin="original",
                     measured=True,
                     correction={"key": "corrected_variant", "computed": 3.3727e-5,
                                 "what": "A = Re eps/8.0878, the constant the authors use for eqs. (21)-(24), in "
                                         "place of the printed 8.0884"},
                     detail="The 8.0878 reading is our inference from the numbers, not something the authors state. "
                            "Eq. (19) with unrounded constants gives 0.0022935% (computed; the paper quotes "
                            "0.00229%). Sampling does not explain the gap (an 8-million-point sample of the printed "
                            "formula gives 0.00477% to 0.00478%, computed by the independent checker)")],
        "replace": [("prior_error_analysis", "none found by anyone else",
                     PB_LATER + " uses the constant 8.0878 for this family")],
        "change_reason": "the quoted figure is reproduced with A = Re eps/8.0878 in place of the printed 8.0884: "
                         "consistent with the constant printed for A, not with the method",
    },
    "colebrook-praks-brkic-eq30": {
        "judged": [J("the maximal relative error of Eq. 30 is only 0.000024% (" + PB_SRC + "; also both abstracts)",
                     "0.000024%", origin="original", measured=True,
                     correction={"key": "corrected_variant", "computed": 2.0138e-7,
                                 "what": "169.9 x^2 in place of the printed 169.9 Y^2 in the denominator of xi1, "
                                         "everything else as printed"},
                     detail="The x^2 reading is our inference from the numbers and has not been confirmed by the "
                            "authors. With the unrounded constants of eq. (2) the same reading gives 0.000023979% "
                            "(computed), the quoted figure. Other one-symbol variants tried by the independent "
                            "checker (169.9 Y^2 x, 169.9 Y^2 x^2, 1260 x^2, the sign of xi1) give 0.00024% to 0.005% "
                            "(computed), none near the quoted figure")],
        "set": {"notes": "Tested exactly as printed: arXiv:2005.07021 v1 and the journal version (Rev. Int. Metodos "
                         "Numer. Calc. Diseno Ing. 36(3), 41) print the same formula and the same constants (compared "
                         "by the independent checker). As printed, the corrective function xi1 is about 1.03 to 1.28 "
                         "times the gap it is meant to close (MEASURED), so the formula overshoots. The other figures "
                         "the paper quotes for unrounded constants are reproduced (0.0497%, 0.0105%, 0.00229%; "
                         "computed), which supports reading the printed 169.9 Y^2 as a misprint for 169.9 x^2."},
        "change_reason": "not an over-claim: with 169.9 x^2 in place of the printed 169.9 Y^2 the quoted figure is "
                         "met; a probable misprint in the formula as printed in both versions",
    },
    "colebrook-praks-brkic-eq29": {
        "judged": [J("relative error of no more than 0.0012% (" + PB_SRC + "; also the conclusions)", "0.0012%",
                     origin="original", measured=True)],
        "append": {"notes": "Against the 3.7 form of Colebrook's equation (the form stated in the Wikipedia article "
                            "that repeats the 0.0012%) the error is proven between {W:second_reading} and "
                            "{B:second_reading}; the formula was built for the 3.71 form, so this is a note and not "
                            "a verdict on that article.",
                   "prior_error_analysis": "D. Brkic and Z. Stajic (Facta Universitatis, Mechanical Engineering "
                                           "19(2), 253-269, 2021, Table 1) tabulate 0.001204 % for this formula, "
                                           "which agrees with the proven figure."},
        "change_reason": "the 'too optimistic' reading set a Wikipedia sentence against the 3.7 form of Colebrook's "
                         "equation; that is now a note",
    },
    "colebrook-praks-brkic-eq23": {
        "remark": "The maximum sits at the corner Re = 4000, eps/D = 0 of the domain, which a sample of quasi-random "
                  "points approaches without reaching; the quoted figure is that value cut after three figures",
    },
    "colebrook-chen-1979": {
        "remark": "The 0.324% is a figure that Genic et al. measured on a linear net of 10^6 nodes, not a claim by "
                  "Chen; on those nodes it is reproduced (0.3244%, computed by the independent checker). The worst "
                  "point, Re = 76,637, eps/D = 0.000668, falls between their nodes",
    },
    # ------------------------------------------------------------------ handbook
    "as-26-2-16-normal-cdf": {
        "append": {"notes": "Context (the independent checker's observation, not something the handbook says): "
                            "26.2.16 is the handbook's own 7.1.25 (error function, printed bound 2.5e-5) rescaled "
                            "(p = 0.47047/sqrt 2 = 0.33267, coefficients times sqrt(2 pi)/2); half of that printed "
                            "bound is 1.25e-5, which the formula does satisfy. The sister formulas 26.2.17 to "
                            "26.2.19 carry exactly half the bounds of 7.1.26 to 7.1.28; only 26.2.16 prints less "
                            "than half. The printed figure is passed on four stretches of x (0.08-0.14, 0.44-0.62, "
                            "1.15-1.28, 2.10-2.51; computed)."},
    },
    "as-4-3-100-tan": {
        "judged": [J("|eps| <= 1e-3, eps as the handbook prints it: the error of tan x / x (handbook 4.3.100)", "1e-3",
                     origin="original", reading_of="the printed bound",
                     detail="The printed figure is passed for 0.662 < x < 0.735 (computed)"),
                   J("the same printed bound read on tan x itself: x times the printed polynomial against tan x",
                     "1e-3", origin="original", reading_of="the printed bound", W={"key": "second_reading"},
                     B={"key": "second_reading"},
                     detail="Carlson and Goldstein's report, the source the handbook names, was not found online, so "
                            "which error they bounded is not known")],
        "change_reason": "the error of tan x itself, a kinder reading of the printed bound, is inside it; both "
                         "readings are stated",
    },
    "as-4-3-101-tan": {
        "judged": [J("|eps| <= 2e-8, eps as the handbook prints it: the error of tan x / x (handbook 4.3.101)", "2e-8",
                     origin="original", reading_of="the printed bound",
                     detail="The printed figure is passed on five stretches of x between 0.32 and 0.78 (computed)"),
                   J("the same printed bound read on tan x itself: x times the printed polynomial against tan x",
                     "2e-8", origin="original", reading_of="the printed bound", W={"key": "second_reading"},
                     B={"key": "second_reading"},
                     detail="Carlson and Goldstein's report, the source the handbook names, was not found online, so "
                            "which error they bounded is not known")],
        "change_reason": "the error of tan x itself, a kinder reading of the printed bound, is inside it; both "
                         "readings are stated",
    },
    # ------------------------------------------------------------------ heat
    "lumped-capacitance-wall-l": {
        "claims_patch": {0: {"source": CENGEL_212, "url": None}},
        "set": {"original_wording": "FOUND: the sentence was read in the book text (" + CENGEL_212 + ")"},
        "judged": [J("temperatures within the body 'within 5 percent of each other' when Bi = h L/k <= 0.1, L the "
                     "half-thickness (= V/As for the plane wall): the centre-to-surface difference as a share of "
                     "the centre's excess temperature (Cengel)", "5%", origin="original",
                     detail="As a share of the surface (smaller) value the same difference is between "
                            "{W:as_share_of_surface_value} and {B:as_share_of_surface_value}: a remark only")],
        "change_reason": "4.80% is under 5%; the surface-based 5.04% is a remark, not the reading of the sentence",
    },
    "lumped-capacitance-cylinder-r0": {
        "claims_patch": {0: {"source": CENGEL_212 + "; tested here with the radius-based Biot number, which is not "
                                       "the V/As-based number of the quoted sentence", "url": None}},
        "set": {"original_wording": "FOUND: the sentence was read in the book text (" + CENGEL_212 + "). This entry "
                                    "applies it with the Biot number formed on the radius (the conservative choice "
                                    "named by Incropera, 6th ed., sec. 5.2), not with the V/As-based number the "
                                    "book defines; for that see lumped-capacitance-cylinder-va"},
        "judged": [J("'within 5 percent of each other' when the Biot number formed on the radius, h r0/k, is at most "
                     "0.1 (the conservative choice named by Incropera, sec. 5.2; not the V/As-based number of "
                     "Cengel's sentence): the centre-to-surface difference as a share of the centre's excess "
                     "temperature", "5%", origin="original",
                     detail="As a share of the surface (smaller) value the same difference is between "
                            "{W:as_share_of_surface_value} and {B:as_share_of_surface_value}: a remark only")],
        "change_reason": "4.82% is under 5%; the surface-based figure is a remark",
    },
    "lumped-capacitance-sphere-r0": {
        "claims_patch": {0: {"source": CENGEL_212 + "; tested here with the radius-based Biot number, which is not "
                                       "the V/As-based number of the quoted sentence", "url": None}},
        "set": {"original_wording": "FOUND: the sentence was read in the book text (" + CENGEL_212 + "). This entry "
                                    "applies it with the Biot number formed on the radius (the conservative choice "
                                    "named by Incropera, 6th ed., sec. 5.2), not with the V/As-based number the "
                                    "book defines; for that see lumped-capacitance-sphere-va"},
        "judged": [J("'within 5 percent of each other' when the Biot number formed on the radius, h r0/k, is at most "
                     "0.1 (the conservative choice named by Incropera, sec. 5.2; not the V/As-based number of "
                     "Cengel's sentence): the centre-to-surface difference as a share of the centre's excess "
                     "temperature", "5%", origin="original",
                     detail="As a share of the surface (smaller) value the same difference is between "
                            "{W:as_share_of_surface_value} and {B:as_share_of_surface_value}: a remark only")],
        "change_reason": "4.83% is under 5%; the surface-based figure is a remark",
    },
    "lumped-capacitance-cylinder-va": {
        "claims_patch": {0: {"source": CENGEL_212, "url": None}},
        "set": {"original_wording": "FOUND: the sentence and the definition Bi = h Lc/k with Lc = V/As were read in "
                                    "the book text (" + CENGEL_212 + ")",
                "notes": LUMPED_SAFE + " For the long cylinder 5% is reached at Bi(V/As) = 0.052 (computed by the "
                         "independent checker)."},
        "judged": [J("'within 5 percent of each other' when Bi = h Lc/k <= 0.1 with Lc = V/As = r0/2, as the book "
                     "defines it: read as the centre-to-surface difference as a share of the centre's excess "
                     "temperature (Cengel)", "5%", origin="original", reading_of="within 5 percent of each other",
                     detail="Reached as time grows at Bi = 0.1 (h r0/k = 0.2)"),
                   J("the same sentence read as each temperature compared with the volume-mean temperature", "5%",
                     origin="original", reading_of="within 5 percent of each other", status="computed, not proven",
                     W=0.0484, B=0.0491,
                     detail="The centre is 4.91% above the mean and the surface 4.84% below it (long-time values at "
                            "Bi = 0.1, a 50-digit scan by the independent checker): on this reading the sentence "
                            "holds")],
        "change_reason": "the plain reading stands (9.3% against 5%); a kinder reading, against the volume-mean "
                         "temperature, is within 5% on computed figures and is now stated",
    },
    "lumped-capacitance-sphere-va": {
        "claims_patch": {0: {"source": CENGEL_212, "url": None}},
        "set": {"original_wording": "FOUND: the sentence and the definition Bi = h Lc/k with Lc = V/As were read in "
                                    "the book text (" + CENGEL_212 + ")",
                "notes": LUMPED_SAFE + " For the sphere 5% is reached at Bi(V/As) = 0.0346 (computed by the "
                         "independent checker). The 5 percent figure is the plane-wall value carried over to round "
                         "bodies."},
        "judged": [J("'within 5 percent of each other ... even for well-rounded geometries such as a spherical ball' "
                     "when Bi = h Lc/k <= 0.1 with Lc = V/As = r0/3, as the book defines it: read as the "
                     "centre-to-surface difference as a share of the centre's excess temperature (Cengel)", "5%",
                     origin="original", reading_of="within 5 percent of each other",
                     detail="Reached as time grows at Bi = 0.1 (h r0/k = 0.3)"),
                   J("the same sentence read as each temperature compared with the volume-mean temperature", "5%",
                     origin="original", reading_of="within 5 percent of each other", status="computed, not proven",
                     W=0.058, B=0.090,
                     detail="The centre is 9.0% above the mean and the surface 5.8% below it (a 50-digit scan by "
                            "the independent checker): this reading is passed as well")],
    },
    "heisler-one-term-sphere-centre": {
        "claims_patch": {0: {"source": CENGEL_218, "url": None},
                         2: {"wording": "The one-term solution's error in Theta is less than 0.1% for a sphere with "
                                        "Fo >= 0.28 and for a slab with Fo >= 0.43. These errors are largest for "
                                        "Biot numbers near one.",
                             "kind": "absolute (the measure that reproduces the book's own thresholds)"}},
        "set": {"original_wording": "FOUND: Cengel's sentence was read in the book text (" + CENGEL_218 + "); "
                                    "Lienhard's in A Heat Transfer Textbook v6.00, p. 216; Incropera's in the 6th "
                                    "edition, sec. 5.5.2 (the quoted sentence) and sec. 5.6.2 (the sphere)"},
        "judged": [J("error under 2 percent for Fo > 0.2 (Cengel), sphere, at the centre, as a share of the "
                     "temperature ratio theta (relative error)", "2%", origin="original"),
                   J("the same, read as a share of the starting temperature difference (absolute error of theta)",
                     "0.02", origin="original", kind="absolute", W={"key": "absolute_reading"},
                     B={"key": "absolute_reading"}),
                   J("Fo > 0.2 with no percentage (Incropera)", None, origin="original"),
                   J("error in Theta less than 0.1% for a sphere with Fo >= 0.28 (Lienhard): the absolute error of "
                     "Theta, the measure that reproduces the book's own thresholds", "0.001", origin="original",
                     kind="absolute", W={"key": "lienhard_check/absolute"}, B={"key": "lienhard_check/absolute"},
                     detail="Largest at the centre near Bi = 1.56, as the book's next sentence says ('largest for "
                            "Biot numbers near one'). As extra information only: as a share of the local Theta the "
                            "error on Fo >= 0.28 is between {W:lienhard_check/relative} and "
                            "{B:lienhard_check/relative}; the book does not use that measure")],
        "change_reason": "Lienhard's 'less than 0.1%' is an absolute error of Theta (that measure reproduces the "
                         "book's own thresholds) and it holds; the relative figure is extra information",
    },
    "heisler-one-term-sphere-surface": {
        "claims_patch": {0: {"source": CENGEL_218, "url": None},
                         2: {"wording": "The one-term solution's error in Theta is less than 0.1% for a sphere with "
                                        "Fo >= 0.28 and for a slab with Fo >= 0.43. These errors are largest for "
                                        "Biot numbers near one.",
                             "kind": "absolute (the measure that reproduces the book's own thresholds)"}},
        "set": {"original_wording": "FOUND: Cengel's sentence was read in the book text (" + CENGEL_218 + "); "
                                    "Lienhard's in A Heat Transfer Textbook v6.00, p. 216; Incropera's in the 6th "
                                    "edition, sec. 5.5.2 (the quoted sentence) and sec. 5.6.2 (the sphere)"},
        "judged": [J("error under 2 percent for Fo > 0.2 (Cengel), sphere, at the surface, as a share of the "
                     "temperature ratio theta (relative error)", "2%", origin="original"),
                   J("the same, read as a share of the starting temperature difference (absolute error of theta)",
                     "0.02", origin="original", kind="absolute", W={"key": "absolute_reading"},
                     B={"key": "absolute_reading"}),
                   J("Fo > 0.2 with no percentage (Incropera)", None, origin="original"),
                   J("error in Theta less than 0.1% for a sphere with Fo >= 0.28 (Lienhard): the absolute error of "
                     "Theta, the measure that reproduces the book's own thresholds", "0.001", origin="original",
                     kind="absolute", W={"key": "lienhard_check/absolute"}, B={"key": "lienhard_check/absolute"},
                     detail="As extra information only: as a share of the local Theta the error at the surface on "
                            "Fo >= 0.28 is between {W:lienhard_check/relative} and {B:lienhard_check/relative}; the "
                            "book does not use that measure")],
        "change_reason": "Lienhard's 'less than 0.1%' is an absolute error of Theta and it holds outright",
    },
    "fin-corrected-length-incropera": {
        "replace": [("citation", "section 3.6.2", "section 3.6.3 (Fin Performance), Eqs 3.88-3.89")],
        "set": {"original_wording": "FOUND: Incropera's sentence was read in the book text (6th ed., section 3.6.3, "
                                    "Fin Performance, Eqs 3.88-3.89) by the independent checker. Harper and Brown "
                                    "1922 (NACA Report 158, read) compare with their two-dimensional solution and say "
                                    "that for likely engine fins 'the correction will be within 1 per cent'; they do "
                                    "not state the 0.0625 rule. Holman's sentence was found only as full-text-search "
                                    "snippets of the book scans"},
        "claims_patch": {0: {"source": "Incropera, DeWitt, Bergman and Lavine, Fundamentals of Heat and Mass "
                                       "Transfer, 6th ed., section 3.6.3 (Fin Performance), Eqs 3.88-3.89 (read in "
                                       "the book text by the independent checker)", "url": None}},
    },
    "schmidt-annular-fin-efficiency": {
        "withhold": "withheld from publication: the claim sentence ('within 0.01 of the exact value for efficiencies "
                    "greater than 0.5', M. Y. Senawi 2008, citing Schmidt 1949) could not be opened in any source by "
                    "us or by the independent checker (the university servers timed out), and Schmidt 1949 itself "
                    "was not read; the volume number of the citation is also unconfirmed. The formula (read in two "
                    "later sources) and the number are verified: absolute error of the efficiency between 0.01197 "
                    "and 0.01208 for R/r 1.5 to 8 and efficiency >= 0.5. To publish: open Senawi or Schmidt, or "
                    "replace the claim by the ASHRAE Handbook wording ('approximate, but reasonably accurate', no "
                    "figure) and drop the 0.01 comparison",
    },
    "stefan-quasi-steady-ste-0-1": {
        "replace": [("prior_error_analysis", "against Ste (his Fig. 4)",
                     "(minus one) against the initial-temperature ratio for several values of Ste (his Fig. 4)")],
    },
    "stefan-quasi-steady-ste-1": {
        "replace": [("prior_error_analysis", "against Ste (his Fig. 4)",
                     "(minus one) against the initial-temperature ratio for several values of Ste (his Fig. 4)")],
    },
    # ------------------------------------------------------------------ flow
    "flow-pitot-incompressible-mach-03": {
        "judged": [J("velocity error '<1%' for Mach up to about 0.3 (Purdue University ME 30800 worked example)",
                     "1%", origin="original", W={"key": "results/velocity error, 0 < M <= 0.3"},
                     B={"key": "results/velocity error, 0 < M <= 0.3"},
                     detail="Reached at M = 0.3; the strict 1% level is proven to hold for M <= 0.282 and proven "
                            "to be passed at M = 0.283"),
                   J("size of the pressure error of p0 - p = rho V^2/2 up to Mach 0.3 (no figure quoted)", None,
                     detail="Cp - 1 proven between {W:results/pressure error Cp - 1, 0 < M <= 0.3} and "
                            "{B:results/pressure error Cp - 1, 0 < M <= 0.3} at M = 0.3")],
    },
    "flow-hall-inverse-prandtl-meyer": {
        "judged": [J("gives M with an error of less than 0.05% over the whole range (Hall 1975, p. 418; the Summary "
                     "says 'an error of less than 0.05 per cent')", "0.05%", origin="original",
                     detail="Largest near M = 12. Strictly above 0.05% only for 8.6 < M < 18.0 (proven within 0.05% "
                            "for M <= 8.558 and for M >= 18.03). Not an effect of the rounded coefficients: with "
                            "Hall's full-precision coefficients (his Appendix and Table I) the largest error is "
                            "0.0533% at M = 12.1 (computed by the independent checker, not proven)")],
        "change_reason": "the lead checker kept 'slightly too optimistic', the section checker proposed 'holds only "
                         "to rounding'; by the one rule 0.054% agrees with the quoted 0.05% at the one digit quoted",
    },
    "flow-hall-inverse-prandtl-meyer-angle": {
        "remark": "This is for the coefficients as printed to four decimals; with the full-precision coefficients of "
                  "Hall's Appendix the largest angle error is 0.0153 degrees at M = 7.82 (computed by the "
                  "independent checker, not proven), which is 0.015 at the digits quoted",
    },
    "flow-green-ampt-stone": {
        "judged": [J("the maximum error for the new approximation is about 3.5% (Stone et al. 1994, abstract), with "
                     "c = 0.2987 (the constant of the WEPP documentation)", "3.5%", origin="original"),
                   J("the same figure with c = 0.2978 (the digits printed by Nie et al. 2017)", "3.5%",
                     origin="original", reading_of="the printed constant",
                     W={"key": "results/c = 0.2978 (Nie et al. 2017)"},
                     B={"key": "results/c = 0.2978 (Nie et al. 2017)"})],
    },
    "flow-circular-critical-depth-swamee-discharge": {
        "judged": [J("the maximum relative error of eq. (8) is 5.06% for hc/D from 0.1 to 0.9 (Binh 2020, section "
                     "2.3 and Table 3: a figure Binh measured for Swamee's formula, on the critical-flow equation)",
                     "5.06%", origin="later source", measured=True,
                     detail="At y_c/D = 0.188. The error measure is (A^3/T at the approximate depth - Q^2/g)/(Q^2/g): "
                            "the normalisation that reproduces Binh's printed 5.06% and his 9.05% example; his Eq. 12 "
                            "as printed divides by the other side and would give 4.82% and 8.30% (computed by the "
                            "independent checker), also not passed. The independent checker would label this "
                            "'holds' (a measured value reproduced); by the one rule a ceiling above the quoted "
                            "figure that agrees with it at the digits quoted is 'holds only to rounding'")],
        "unrecorded": "further_checks",
        "replace": [("citation", "P. K. Swamee, J. Irrig. Drain. Eng. 119(2), 400-409 (1993)",
                     "P. K. Swamee, 'Critical depth equations for irrigation canals', J. Irrig. Drain. Eng. 119(2), "
                     "400-409 (1993) (not read: the formula was read in Binh 2020, Eq. 8, and in Shang et al. 2019, "
                     "Table 2)")],
    },
    # ------------------------------------------------------------------ mechanics
    "mech-pendulum-small-angle": {"unrecorded": "further_checks"},
    "mech-pendulum-molina": {
        "replace": [("citation", "'Simple linearization of the simple pendulum for any amplitude'",
                     "'Simple linearizations of the simple pendulum for any amplitude'")],
    },
    "mech-ellipse-ramanujan-2": {
        "judged": [J("its relative error reaches a maximum of 7 pi/22 - 1 for a flat ellipse (D. W. Cantrell 2004, as "
                     "quoted by Numericana)", None, q=0.00040233749415669685, unit=1e-9, exact_expression=True,
                     origin="later source",
                     detail="The exact value 7 pi/22 - 1 = 0.0402337...% is the limit at the flat end b/a -> 0, "
                            "proven by Villarino (2005); the proven interval contains it"),
                   J("an error of about -0.04% (G. P. Michon, Numericana)", "0.04%", origin="later source")],
        "change_reason": "the exact expression holds; Numericana's rounded '-0.04%' agrees at the digits quoted "
                         "(the proven ceiling is 0.0402358%)",
    },
    "mech-k-factor-braced-french": {
        "unrecorded": "further_checks",
        "set": {"original_wording": "FOUND: Dumonteil 1992, p. 112, who relays the figure ('The French Rules "
                                    "indicate ...'); the French rules themselves were not read, so the conditions "
                                    "under which they state it are not known. All of Dumonteil's own tabulated "
                                    "points satisfy it. This entry is not a finding against Dumonteil.",
                "notes": "Sign convention: (formula - exact)/exact, as fixed by Dumonteil's Table 1. The +1.5% side "
                         "holds over the whole chart (largest +1.376%). The -0.5% side is missed only next to a "
                         "fully fixed end: with one G = 0 the error reaches -0.675% (at the other G = 1.26), a miss "
                         "of at most 0.18 of a percentage point; the -0.5% level is first met at one G of about 0.011 "
                         "(computed by the independent checker), it is proven to hold once both G are at least "
                         "0.0204, and no error is negative at all once both G exceed 0.053 (computed). Design "
                         "practice rarely uses G = 0 (manuals recommend G = 1 for a fixed base). The independent "
                         "checker would prefer 'slightly too optimistic' for so small and so local a miss; by the "
                         "one rule a proven excess above a tenth of the quoted figure (0.675 against 0.5) is 'too "
                         "optimistic', here on one side of the claim only. MEASURED (float grid): with both G >= "
                         "0.1, the range of Dumonteil's Table 1, the error stays between 0 and +1.376%."},
    },
    # ------------------------------------------------------------------ rf
    "rf-weaver-coil-5dp": {
        "claims": [{"wording": "[the constants] can be rounded to 5 decimal places with virtually no loss of accuracy",
                    "source": "R. Weaver, 'Numerical methods for inductance calculation', part 3b, coefficient list "
                              "preceding eq. (34) (original, read). Weaver states that his 20.5 ppM was computed "
                              "with the analytic constants at full precision; he gives no figure for the "
                              "five-decimal constants", "url": "https://electronbunker.ca/eb/CalcMethods3b.html"},
                   {"wording": "+/-21 ppM is still, for all practical purposes ... The accuracy is maintained, "
                               "incidentally, if the 5 decimal-place values for k0 and k2 are used in lieu of "
                               "evaluating them from natural constants.",
                    "source": "D. W. Knight, 'Solenoid inductance calculation', version 0.19 (2013), section 8e "
                              "(later source, read)",
                    "url": "http://g3ynh.info/zdocs/magnetics/Solenoids.pdf", "claimed_error": 2.1e-05,
                    "kind": "relative"}],
        "set": {"citation": "R. Weaver, 'Numerical methods for inductance calculation', part 3b (electronbunker.ca, "
                            "2010), coefficient list preceding eq. (34); eq. (34) and (36) as typeset print four "
                            "decimals (2.3004, 1.7636), for which the worst error is 21.57 ppm (computed by the "
                            "independent checker, not proven)",
                "claim_text": "five-decimal constants: 'virtually no loss of accuracy' (Weaver); +/-21 ppM (Knight)"},
        "judged": [J("the constants 'can be rounded to 5 decimal places with virtually no loss of accuracy' (Weaver; "
                     "no figure for these constants)", None, origin="original",
                     detail="With the five-decimal constants the error is between {W} and {B}, against 20.50 to "
                            "20.52 ppm with the analytic constants (entry rf-weaver-coil): a rise of about 0.06 ppm"),
                   J("+/-21 ppM, accuracy 'maintained' with the five-decimal k0 and k2 (Knight 2013, section 8e)",
                     "21 ppm", origin="later source")],
        "change_reason": "Weaver gives his 20.5 ppM for the analytic constants only; for the five-decimal values "
                         "he claims 'virtually no loss of accuracy' and Knight says +/-21 ppM, which holds",
    },
    "rf-knight-internal-inductance": {
        "set": {"title": "Knight's formula for the internal inductance of a round wire at any frequency (ACA3.74ML, "
                         "Knight 2010, as corrected in the 2016 printing)",
                "citation": "D. W. Knight, 'Practical continuous functions for the internal impedance of solid "
                            "cylindrical conductors', v2.08.1, 27 April 2016, DOI 10.13140/RG.2.1.3865.1284, sect. "
                            "21, formula Li-ACA3.74ML, where the formula is typeset with (1 + y); also summarised in "
                            "D. W. Knight, 'Solenoid inductance calculation', version 0.19 (2013), section 6",
                "original_wording": "FOUND: the figure is in the article itself (both versions) and in the author's "
                                    "Solenoids v0.19 summary. The 2010 printing (v2.04) and the summary in "
                                    "Solenoids v0.19 (2013) typeset the correction as a division by (1 - y); the "
                                    "author's macro in the same documents, and the typeset formula of the 2016 "
                                    "version, use (1 + y). With (1 - y) the formula would be 4.88% off (see "
                                    "'as_printed_reading' in this entry); (1 + y) reproduces the quoted accuracy "
                                    "and is the form tested"},
    },
    "rf-wheeler-1982-coil": {
        "claims_patch": {0: {"source": "R. Weaver, 'Numerical methods for inductance calculation', part 3b (later "
                                       "source): as stated by Weaver (and by Knight: 'the first 0.1% empirical "
                                       "formula'); neither quotes Wheeler's letter"}},
        "append": {"notes": "Knight's '+879, -0' is for the analytic constants (878.78 ppm, computed by the "
                            "independent checker); with the four-decimal constants tested here the error is not "
                            "strictly one-sided: it dips to -0.35 ppm for extremely short coils (D/l near 9e4; "
                            "computed)."},
        "judged": [J("maximum error no more than 0.1% (as stated by Weaver, and by Knight: 'the first 0.1% empirical "
                     "formula')", "0.1%", origin="later source"),
                   J("maximum overall error 0.09% (Knight 2013, section 8d; his table: +879 ppM for the analytic "
                     "constants)", "0.09%", origin="later source")],
    },
    "rf-wheeler-asymptotic-coil": {
        "replace": [("citation", "section 8c, formula W25a (the 0.45 form",
                     "section 8c, the 0.45 form (k_W25); Knight's label (W25a) belongs to the optimised 0.4502 form "
                     "(the 0.45 form")],
    },
    "rf-iec60287-skin-effect": {
        "replace": [("citation", "clause 2.1.2 (skin effect factor)",
                     "IEC 60287-1-1:2023, 5.1.3 (skin effect factor y_s); clause 2.1 in the 2006 edition (the "
                     "standard itself was not opened)")],
        "append": {"notes": "The error of the factor y_s itself (the quantity the formula defines) is larger: y_s is "
                            "0.523% low at x_s = 2.8 (computed by the independent checker, not proven)."},
    },
    "rf-stripline-zero-thickness": {
        "set": {"original_wording": "NOT FOUND in a primary paper: the 1% statement is Steer's (it accompanies the "
                                    "thin-strip formulas, which reduce to the tested form at t = 0); Wikipedia's "
                                    "formula and its 1% sentence are cited to Steer, so this is one source chain, "
                                    "not two. Steer cites Bahl and Garg, 'A designer's guide to stripline circuits', "
                                    "Microwaves, 1978, pp. 90-96, and Cohn 1955 for the formulas; those were not "
                                    "opened. No original author is said to be wrong"},
        "judged": [J("the accuracy of these formulas is better than 1% for W/(b - t) > 0.05 and t/b < 0.025 (Steer, "
                     "Microwave and RF Design II, section 3.7; tested at zero thickness, which is inside that "
                     "range and where an exact reference exists)", "1%", origin="later source",
                     detail="At zero thickness the formula reads low by up to this much at w/b = 0.2986 (below -1% "
                            "for 0.2349 < w/b < 0.3658; proven within 1% for w/b >= 0.38) and reads high by up to "
                            "1.362% at w/b = 0.0930 (above +1% for 0.0699 < w/b < 0.1256; computed by the "
                            "independent checker, inside the proven ceiling). This is with 0.441 as rounded by "
                            "Steer; the unrounded 2 ln 2/pi = 0.441271 gives 1.408% (computed). The independent "
                            "checker classed this 'too optimistic' (1.37% is not a rounding matter in size); by "
                            "the one rule a ceiling that agrees with the one quoted digit is 'holds only to "
                            "rounding', and the size of the excess is stated here")],
        "change_reason": "by the one rule: 1.37% agrees with 'better than 1%' at the one digit quoted (the checker "
                         "confirmed the numbers and classed it 'too optimistic')",
    },
    # ------------------------------------------------------------------ special
    "special-nemes": {
        "prepend_claims": [{"wording": "[a closed-form approximation whose] maximum relative error is smaller than "
                                       "10^-10 for real arguments greater than or equal to 24 (abstract, in "
                                       "paraphrase)",
                            "source": "G. Nemes, 'New asymptotic expansion for the Gamma function', Arch. Math. 95 "
                                      "(2010) 161-169, abstract (original, read by the independent checker; the body "
                                      "was not read: that the abstract's closed form is this formula rests on "
                                      "Wikipedia citing the paper for it and on the threshold matching, the error "
                                      "crossing 1e-10 at x = 23.06)",
                            "url": "https://doi.org/10.1007/s00013-010-0146-9", "claimed_error": 1e-10,
                            "kind": "relative"}],
        "set": {"original_wording": "FOUND for the author's own figure: abstract of Nemes 2010 (body not read). The "
                                    "comparison with Windschitl's formula and the '8 decimal digits' are Wikipedia's "
                                    "and are not attributed to Nemes",
                "prior_error_analysis": "the abstract of Nemes 2010 states the figure tested (relative error below "
                                        "1e-10 for real arguments from 24); none found with a proven maximum",
                "claim_text": "relative error below 1e-10 for real x >= 24 (Nemes 2010, abstract)",
                "range_text": "real x >= 24 (headline figures: real x >= 8)"},
        "judged": [J("maximum relative error smaller than 1e-10 for real arguments >= 24 (Nemes 2010, abstract)",
                     "1e-10", origin="original", W={"key": "from_24"}, B={"key": "from_24"},
                     detail="Largest at x = 24. (The entry's headline interval is for x >= 8.)"),
                   J("'more than 8 decimal digits for z > 8': Wikipedia's sentence about Windschitl's formula, "
                     "carried over to Nemes's by us through the sentence 'the same number of exact digits'",
                     None, digits=8, origin="later source", sets_label=False,
                     detail="7.7 digits at x = 8; below 1e-8 for every x >= 9.5 (proven). Not a statement by Nemes"),
                   J("'gives the same number of exact digits as the Windschitl approximation' (Wikipedia)", None,
                     origin="later source", sets_label=False,
                     detail="True for the Windschitl form without the 1/(810 z^6) term, the form compared on "
                            "Luschny's page (13.2 digits each at n = 100, computed): at x = 8 the two errors are "
                            "1.96e-8 and 1.86e-8 (proven). Wikipedia prints the 810-term variant above the sentence, "
                            "and against that variant Nemes's formula has about 1.9 fewer digits (a factor of 88 at "
                            "x = 8, proven). A remark on Wikipedia's layout, not an exceeded claim")],
        "change_reason": "the label rested on a Wikipedia comparison and a digit count nobody stated for this "
                         "formula; the author's own claim (2010 abstract) is now judged, with its own proof on "
                         "x >= 24, and holds",
    },
    "special-polya-normal": {
        "prepend_claims": [{"wording": "[the error is] less than 0.71 per cent [of the quantity approximated, "
                                       "2 Phi(x) - 1]",
                            "source": "G. Polya, 'Remarks on computing the probability integral in one and two "
                                      "dimensions', eq. (1.5) and section 3 (original, read by the independent "
                                      "checker)", "claimed_error": 0.0071,
                            "kind": "relative (on 2 Phi(x) - 1)"}],
        "claims_patch": {},
        "set": {"original_wording": "FOUND: Polya's paper was read by the independent checker (eq. 1.5 and section "
                                    "3). His own statement is a relative one: the error is less than 0.71 per cent "
                                    "of 2 Phi(x) - 1. The figure 0.003 is from Bowling et al. 2009, Table 1, not "
                                    "from Polya",
                "claim_text": "error under 0.71 per cent of 2 Phi(x) - 1 (Polya); 0.003 at z = 1.6 (Bowling et al., "
                              "Table 1)"},
        "judged": [J("the error is less than 0.71 per cent of 2 Phi(x) - 1 (Polya, eq. 1.5 and section 3): a "
                     "relative error on erf(x/sqrt 2)", "0.71%", origin="original", kind="relative",
                     W={"key": "relative_reading"}, B={"key": "relative_reading"},
                     detail="Largest near x = 1.54"),
                   J("max approximation error 0.003 when z = 1.6 (Bowling et al. 2009, Table 1): an absolute error "
                     "on Phi", "0.003", origin="later source", kind="absolute",
                     detail="Largest at x = 1.654; the figure is Bowling et al.'s, not Polya's")],
        "change_reason": "Polya's own statement (a relative error under 0.71 per cent, now proven) holds; the 0.003 "
                         "is a later table's figure and no longer sets the label",
    },
    "special-barry-lambert-wm1": {
        "claims_patch": {0: {"wording": "A simple approximation for W-1 with a maximum relative error of only 0.025% "
                                        "is already available [6]",
                             "source": "Barry et al. 2000, section 3.1 (original, read by the independent checker)"}},
        "set": {"original_wording": "FOUND: section 3.1, eqs (5)-(6) of the 2000 paper read in full text by the "
                                    "independent checker; constants confirmed; the formula is credited there to "
                                    "Barry, Parlange, Sander and Sivapalan, J. Hydrol. 142 (1993) 29-46 (not read). "
                                    "A 2002 erratum, reported to concern the W0 formula, was not opened"},
        "replace": [("witness_point", "about -1e-213", "about -1.7e-211")],
        "append": {"prior_error_analysis": "R. M. Howard (AppliedMath 5, 66, 2025) reports a relative error bound of "
                                           "2.53e-4 for this approximation, in agreement with the proven figure.",
                   "notes": "The stated 0.025% is kept strictly for every x <= -1.2e-182 (largest error there "
                            "0.022278%, computed); it is passed only for x between -1e-182 and -1e-244, far below "
                            "anything in ordinary use but inside double-precision range."},
    },
    "special-gosper": {
        "set": {"title": "Gosper's factorial approximation (as given in MathWorld)",
                "citation": "Attributed to R. W. Gosper in MathWorld, 'Stirling's Approximation', eq. (26) (no "
                            "reference given there). The PNAS paper often cited for it (R. W. Gosper, 'Decision "
                            "procedure for indefinite hypergeometric summation', Proc. Natl. Acad. Sci. USA 75 "
                            "(1978) 40-42) was read by the independent checker and does not contain it",
                "original_wording": "NOT FOUND in a primary source: Gosper 1978 (PNAS) was read and does not contain "
                                    "the formula; no primary source was located. Tested as given in MathWorld, which "
                                    "gives no error figure; no original author is said to be wrong"},
    },
    "special-nr-erfcc": {
        "claims_patch": {0: {"source": "Numerical Recipes in Fortran 77, 2nd ed. (1992), section 6.2, p. 214, "
                                       "comment of routine erfcc (original, read in the publisher's legacy PDF by "
                                       "the independent checker)",
                             "url": "http://s3.amazonaws.com/nrbook.com/book_F210_pdf/chap106.pdf"}},
        "set": {"original_wording": "FOUND: the book page was read by the independent checker; the comment line and "
                                    "all ten coefficients are confirmed"},
        "judged": [J("fractional error everywhere less than 1.2e-7 (Numerical Recipes, comment of routine erfcc): "
                     "the relative error on erfc", "1.2e-7", origin="original",
                     detail="The largest relative error is at x = 22.42, far in the tail (on 0 <= x <= 8 it is "
                            "proven between {W:low_x} and {B:low_x})"),
                   J("maximal error of 1.2e-7 for any real argument (Wikipedia), read as an absolute error on erf "
                     "or erfc", "1.2e-7", origin="later source", kind="absolute",
                     detail="The absolute error is the relative error times erfc(x) <= 1 for x >= 0, so it is below "
                            "the same proven ceiling")],
    },
    "special-tanh-erf": {
        "replace": [("citation", "(the tanh form goes back to J. D. Vedder, Am. J. Phys. 55 (1987) 762-763; not read)",
                     "(a related tanh approximation is attributed to J. D. Vedder, Am. J. Phys. 55 (1987) 762-763, "
                     "which was not read and may not contain this formula)")],
    },
    # ------------------------------------------------------------------ statistical physics
    "fermi-dirac-three-halves-aymerich-humet": {
        "prepend_claims": [{"wording": "error below 0.63% (j = 3/2) [abstract, in paraphrase; 0.53% for j = 1/2]",
                            "source": "X. Aymerich-Humet, F. Serra-Mestres and J. Millan, Solid-State Electronics "
                                      "24, 981 (1981), abstract (original, read via ADS by the independent checker; "
                                      "the paper body and Blakemore's review were not read)",
                            "url": "https://ui.adsabs.harvard.edu/abs/1981SSEle..24..981A", "claimed_error": 0.0063,
                            "kind": "relative"}],
        "set": {"original_wording": "FOUND: the abstract of the 1981 paper was read via ADS; the paper body and "
                                    "Blakemore's review were not read",
                "notes": "A later paper (Rummel, Dhar and Kaplar, arXiv:2603.01271, Appendix B) prefaces this form "
                         "and the order-1/2 form with a general remark that analytical approximations reach about "
                         "+/-0.5% (citing Blakemore's review of F_1/2); for the order-3/2 form the authors' own "
                         "figure is 0.63%. That remark is not a figure for this formula and is not judged.",
                "claim_text": "error below 0.63% for order 3/2 (authors' abstract, 1981)"},
        "judged": [J("error below 0.63% for order 3/2 (abstract of the 1981 paper)", "0.63%", origin="original",
                     detail="For every real eta; worst point eta = 2.639")],
        "change_reason": "the authors' own abstract states 'below 0.63%' for this order, which holds; the '~0.5%' "
                         "was a general remark in a later paper, not a figure for this formula",
    },
    "fermi-dirac-half-aymerich-humet": {
        "prepend_claims": [{"wording": "error below 0.53% (j = 1/2) [abstract, in paraphrase]",
                            "source": "X. Aymerich-Humet, F. Serra-Mestres and J. Millan, Solid-State Electronics "
                                      "24, 981 (1981), abstract (original, read via ADS by the independent checker)",
                            "url": "https://ui.adsabs.harvard.edu/abs/1981SSEle..24..981A", "claimed_error": 0.0053,
                            "kind": "relative"}],
        "set": {"original_wording": "FOUND: the abstract of the 1981 paper was read via ADS; the paper body and "
                                    "Blakemore's review were not read"},
        "replace": [("citation", "form of Blakemore 1982 eq. (25) as printed by S. B. Trickey, technical note "
                                 "'Relationships Among Various Forms of Fermi-Dirac Integrals of Low Order' (2013), "
                                 "eq. (10), by", "form as printed (Blakemore 1982 eq. (25) and a 2013 technical "
                                 "note by S. B. Trickey, eq. (10), were not re-checked) by")],
        "judged": [J("error below 0.53% for order 1/2 (abstract of the 1981 paper)", "0.53%", origin="original",
                     detail="Worst point eta = 2.062"),
                   J("maximum error of ~+/-0.5% (Pierret's textbook, Table 4.2B, printed under this formula)", "0.5%",
                     origin="later source"),
                   J("'analytical approximations can provide estimations with a maximum error of ~+/-0.5%' "
                     "(arXiv:2603.01271, Appendix B: a general remark)", "0.5%", origin="later source",
                     sets_label=False)],
    },
    "fermi-level-nilsson-1973": {
        "replace": [("citation", " and in S. Mishra et al., arXiv:2606.20349, eq. (14)",
                     "; the same expression is printed in D. Benredjem and J.-C. Pain, arXiv:2404.04968, eq. (6)")],
        "judged": [J("|error in eta| <= 0.01 (Kim, Wang and Lundstrom notes, sec. 5, citing Blakemore: one of 'two "
                     "different full-range expressions'; the notes do not print them or say which figure belongs to "
                     "which)", "0.01", origin="later source", sets_label=False,
                     detail="If this is the expression with the 0.01 figure, it is inside it. Worst point eta = 4.984"),
                   J("|error in eta| <= 0.005 (the other figure of the same sentence)", "0.005", origin="later source",
                     not_judged=True,
                     detail="Above 0.005; not judged, since the sources do not say this figure belongs to this "
                            "expression"),
                   J("maximum error of ~+/-0.5% (Pierret's textbook, Table 4.2B)", None, origin="later source",
                     detail="Not judged as an error in eta: the table does not say which error is meant. As an "
                            "error of the recovered density it is the entry fermi-level-nilsson-1973-density")],
        "change_reason": "no opened source ties the 0.005 figure, or an absolute-error meaning of '~0.5%', to this "
                         "expression, so nothing is judged and the proven error is supplied",
    },
    "fermi-level-joyce-dixon": {
        "append": {"notes": "The notes that quote the figure neither print the series nor say how many terms are "
                            "meant; the four-term series reaches 0.01 at eta = 5.54 (computed), consistent with the "
                            "quoted eta_max of about 5.5. The coefficients were re-derived and checked against one "
                            "later printing; the 1977 letter (Appl. Phys. Lett. 31, 354-356) and Blakemore's review "
                            "were not read."},
    },
    "inverse-langevin-jedynak-2018-r21": {"replace": [("citation", JED18_OLD, JED18_CIT)], "measured": True},
    "inverse-langevin-jedynak-2018-r32": {"replace": [("citation", JED18_OLD, JED18_CIT)], "measured": True},
    "inverse-langevin-jedynak-2018-r51": {"replace": [("citation", JED18_OLD, JED18_CIT)], "measured": True},
    "inverse-langevin-jedynak-2018-r34": {"replace": [("citation", JED18_OLD, JED18_CIT)], "measured": True},
    "inverse-langevin-jedynak-2018-r31": {
        "replace": [("citation", JED18_OLD, JED18_CIT)],
        "judged": [J("R_3,1: maximum relative error 0.95% (Wikipedia table 'Comparison of relative errors for the "
                     "different optimal rational approximations', after Jedynak's Appendix 8, Table 1; the article "
                     "itself was not opened)", "0.95%", origin="later source", measured=True,
                     correction={"key": "corrected_variant", "computed": 0.009536,
                                 "what": "the coefficient 0.8815 in place of the 0.88 printed in the Wikipedia table"},
                     detail="The table's 0.95% is the least possible largest error of this form, reached at the "
                            "coefficient 0.8815 (found by the independent checker); the table prints the coefficient "
                            "to two decimals")],
        "change_reason": "the excess exists only for the two-decimal coefficient printed in the Wikipedia table; "
                         "with 0.8815 the table's figure is met",
    },
    "inverse-langevin-marchi-arruda": {
        "measured": True,
        "remark": "The 0.00437% is a three-figure value that Benitez and Montans measured at 10^6 random points for "
                  "the seven-figure coefficients of their listing, not a bound claimed by Marchi and Arruda; the "
                  "original paper's own coefficients and figure were not read",
        "change_reason": "a measured three-figure table value from a later source; the proven value differs by one "
                         "unit in its last digit",
    },
    "inverse-langevin-jedynak-2017": {
        "prepend_claims": [{"wording": "[the] maximum relative error is equal to 0.076 %",
                            "source": "R. Jedynak, abstract of the 2017 article as reproduced by the Wolfram Library "
                                      "Archive (original author's statement; read by the independent checker)",
                            "url": "https://library.wolfram.com/infocenter/Articles/9577", "claimed_error": 0.00076,
                            "kind": "relative"}],
        "judged": [J("maximum relative error equal to 0.076% (the author's abstract)", "0.076%", origin="original",
                     measured=True,
                     detail="For the six-figure coefficients as printed by Wikipedia and by Benitez and Montans. The "
                            "best member of this family reaches about 0.0764% (computed by the independent "
                            "checker), so the difference is due to the rounding of the printed coefficients"),
                   J("'its maximum relative error is less than 0.076%' (Wikipedia: 'less than' is Wikipedia's "
                     "paraphrase of the abstract's 'equal to')", "0.076%", origin="later source", sets_label=False),
                   J("Jedynak (2017): 7.69e-2 % (Benitez and Montans, Table 1, measured at 10^6 random points)",
                     "0.0769%", origin="later source", measured=True, sets_label=False)],
        "change_reason": "the author's abstract says 'equal to 0.076 %'; 'less than' is Wikipedia's wording, and "
                         "the proven 0.0769% differs from the abstract's figure by one unit in its last digit",
    },
}

# Entries whose section wrote its verdict lines by hand: the same claims as structured records, so that the one rule
# labels them. Nothing here changes a claim or a number.
EDITS.update({
    "special-stirling-from-1": {
        "judged": [J("about 8% wrong for 1! (Sethna's page), for the traditional form sqrt(2 pi N)(N/e)^N", "8%",
                     origin="original", reading_of="about 8% wrong for 1!",
                     detail="At x = 1, the largest error anywhere on x >= 1"),
                   J("the same sentence for the form displayed on the page, Gamma(z) at z = N + 1 = 2", "8%",
                     origin="original", reading_of="about 8% wrong for 1!", W={"key": "second_reading"},
                     B={"key": "second_reading"}, detail="At z = 2, the largest error on z >= 2")],
    },
    "special-stirling-from-10": {
        "judged": [J("0.8% wrong for 10! (Sethna's page), for the traditional form", "0.8%", origin="original",
                     reading_of="0.8% wrong for 10!", detail="At x = 10, the largest error on x >= 10"),
                   J("the same sentence for the displayed Gamma(z) form at z = 11", "0.8%", origin="original",
                     reading_of="0.8% wrong for 10!", W={"key": "second_reading"}, B={"key": "second_reading"}),
                   J("the fractional error becomes really close to 1/(12 N) (same page; no figure)", None,
                     origin="original", detail="At N = 10, 1/(12 N) = 0.8333%")],
    },
    "special-ramanujan-factorial": {
        "judged": [J("asymptotic error of 1/(1400 n^3) (Wikipedia), read as a ceiling at n = 1", None,
                     q=1 / 1400, unit=1e-6, origin="later source",
                     detail="Reached at x = 1; 1/1400 = 7.14e-4 there. For larger x the published two-sided bounds "
                            "give 1/(2057 x^3)"),
                   J("1/(1400 n^3) read as the asymptotic size of the error (no figure to judge)", None,
                     origin="later source",
                     detail="Proven at single points: the error times x^3 keeps falling (see point_values), as an "
                            "error of order x^-4 does")],
    },
    "special-lanczos-nr": {
        "judged": [J("|eps| < 2e-10, the error term of Eq. 6.1.5 (Numerical Recipes, as quoted by Toth), on the "
                     "real axis z >= 0", "2e-10", origin="later source", reading_of="|eps| < 2e-10",
                     detail="The error climbs towards |1 - c0| = 1.90014e-10 as z grows and is not attained"),
                   J("the same figure read as the relative error of Gamma", "2e-10", origin="later source",
                     kind="relative", reading_of="|eps| < 2e-10", W={"key": "relative_reading"},
                     B={"key": "relative_reading"})],
    },
    "special-winitzki-erf-0147-relative": {
        "judged": [J("the alternate value a ~ 0.147 reduces the maximum relative error to about 0.00013 (Wikipedia)",
                     "0.00013", origin="later source"),
                   J("|eps_r(x)| < 1.28e-4 for all x >= 0 (Soranzo and Epure 2012)", "1.28e-4",
                     origin="later source")],
    },
    "special-logistic-normal-1702": {
        "judged": [J("the maximum deviation of 0.0095 occurs at z = +-0.57 for gamma = 1.702 (Bowling et al. 2009, "
                     "their own minimax search)", "0.0095", origin="later source"),
                   J("differ in probability by no more than 0.01 across the range (Wikipedia, 'Item response "
                     "theory', citing Camilli 1994)", "0.01", origin="later source")],
    },
    "special-soranzo-epure-normal-absolute": {
        "judged": [J("|eps(x)| < 1.28e-4 for all x >= 0 (Soranzo and Epure 2014, formula (A))", "1.28e-4",
                     origin="original"),
                   J("absolute error less than 0.00013 (same paper, abstract)", "0.00013", origin="original")],
    },
    "special-windschitl": {
        "judged": [J("good to more than 8 decimal digits for z with a real part greater than 8 (Wikipedia), on the "
                     "real axis x >= 8", None, digits=8, origin="later source",
                     detail="'8 decimal digits' is read as significant digits, a relative error of 1e-8")],
    },
    "special-windschitl-short": {
        "judged": [J("for values greater than 8 the formula yields 8+ digits of precision, even without the "
                     "1/(810 x^6) term (Toth)", None, digits=8, origin="later source",
                     detail="7.7 digits at x = 8; below 1e-8 (8 digits) for every x >= 9.5 (proven)")],
    },
    "rf-lundin-coil": {
        "judged": [J("maximum relative error less than 0.3e-5 (Lundin 1985, original; also Weaver's '3 ppM' and "
                     "Knight's '< 3 ppM' for long coils)", "0.3e-5", origin="original",
                     detail="Over all coil shapes; the largest error is on the long-coil branch at d/l = 0.6704"),
                   J("short coils (D >= l): < 2 ppM (Knight 2013)", "2 ppm", origin="later source",
                     W={"key": "branch_bounds/short coils, 2a >= b"}, B={"key": "branch_bounds/short coils, 2a >= b"})],
    },
    "rf-wheeler-1982-knight-3244": {
        "judged": [J("+/-469 ppM (Knight 2013, table)", "469 ppm", origin="original"),
                   J("+/-470 ppM (0.05%) (Knight 2013, text; version 0.20 of 2016 gives 469 here too)", "470 ppm",
                     origin="original")],
    },
    "rf-wheeler-1982-knight-asymptotic": {
        "judged": [J("the maximum error promptly fell to 265 ppM (Knight 2013; table: +/-265)", "265 ppm",
                     origin="original"),
                   J("+/- < 0.03% (same sentence)", "0.03%", origin="original")],
    },
    "rf-weaver-coil": {
        "judged": [J("a maximum error of 20.5 ppM (Weaver, for the analytic constants at full precision; also "
                     "Knight's +/-20.5 ppM)", "20.5 ppm", origin="original"),
                   J("+/-21 ppM (Knight 2013, section 8e)", "21 ppm", origin="later source")],
    },
    "rf-hilberg-elliptic-ratio": {
        "judged": [J("greatest relative error of the order of 10^-6 for the second approximation (Hilberg 1969, "
                     "abstract; an order of magnitude, no figure to judge)", None, origin="original",
                     detail="The exact supremum is 2.2201e-6 at k = 1/sqrt(2) (see exact_supremum)"),
                   J("3e-6 (Gupta, Garg and Bahl, as quoted by the Qucs technical papers)", "3e-6",
                     origin="later source"),
                   J("close to 1e-5 (Collin, as quoted by the Qucs technical papers)", "1e-5",
                     origin="later source")],
    },
    "rf-loop-inductance": {
        "judged": [J("-1.5% at r/r_w = 5 (Knight 2013: the figures are Knight's, the formula Maxwell's)", "1.5%",
                     origin="original", detail="For all r/r_w >= 5; largest at r/r_w = 5 (the formula reads low)"),
                   J("only -0.32% deviation at r/r_w = 10 (Knight 2013)", "0.32%", origin="original",
                     W={"key": "from_10"}, B={"key": "from_10"},
                     detail="For all r/r_w >= 10; largest at r/r_w = 10"),
                   J("'alleged to be accurate for r > 5 r_w' (Knight 2013; no figure)", None, origin="original")],
    },
})

EDITS["colebrook-brkic-2011-a"] = {
    "unrecorded": "drop",
    "judged_extra": [J("'found to match the Colebrook-White equation within 3.15%' (Wikipedia, 'Darcy friction factor "
                       "formulae'; no range given)", "3.15%", origin="later source",
                       detail="On Re 4000 to 1e8, eps/D 0 to 0.05")],
}

CENGEL_OLD = ("Y. A. Cengel and A. J. Ghajar, Heat and Mass Transfer: Fundamentals and Applications, 4th ed. (2011), "
              "chapter 4 'Transient heat conduction'")
CENGEL_NEW = ("Y. A. Cengel, Heat Transfer: A Practical Approach, 2nd ed. (2003), chapter 4 'Transient heat "
              "conduction' (the sentences quoted were read there by the independent checker; the later editions "
              "by Cengel and Ghajar carry them too)")
for _id in ("lumped-capacitance-wall-l", "lumped-capacitance-cylinder-va", "lumped-capacitance-sphere-va",
            "lumped-capacitance-cylinder-r0", "lumped-capacitance-sphere-r0", "heisler-one-term-sphere-centre",
            "heisler-one-term-sphere-surface"):
    EDITS[_id].setdefault("replace", []).append(("citation", CENGEL_OLD, CENGEL_NEW))

EDITS["mech-k-factor-braced-french"]["verdict_text"] = (
    "the +1.5% side holds over the whole chart (largest error between {W} and {B}); the -0.5% side is missed only "
    "next to a fully fixed end (one G below about 0.011), by at most 0.18 of a percentage point (-0.675%). The figure "
    "is the French rules' own, relayed by Dumonteil, whose tabulated points all satisfy it")
EDITS["fermi-dirac-half-aymerich-humet"].setdefault("set", {})["claim_text"] = (
    "error below 0.53% (authors' abstract, 1981); about +/-0.5% (Pierret's textbook)")
EDITS["inverse-langevin-jedynak-2017"].setdefault("set", {})["claim_text"] = (
    "equal to 0.076% (author's abstract); 'less than 0.076%' (Wikipedia); 0.0769% (Benitez-Montans, measured)")
for _id in ("lumped-capacitance-cylinder-r0", "lumped-capacitance-sphere-r0"):
    EDITS[_id]["set"]["claim_text"] = ("\"within 5 percent of each other\" (Cengel), applied with the radius-based "
                                       "Biot number h r0/k <= 0.1")
EDITS["colebrook-praks-brkic-eq30"]["set"]["claim_text"] = (
    "max error of f 0.000024% (Praks and Brkic 2020, eq. (30)); met with 169.9 x^2 in place of the printed 169.9 Y^2")


# ----------------------------------------------------------------------------- stage 2: editorial pass and labels
# Stage 1 (the sections above) proves the numbers. Stage 2 applies the editorial data (EDITS: wording, citations,
# which claims are judged and how they are read, as settled by the independent check of 14 December 2026), derives
# every label from the one rule (RULE, label_for, combine), and writes results.json. Nothing in stage 2 changes a
# proven number; a figure given by hand in EDITS must match a number proven in stage 1 or be marked computed.
import copy

WAYBACK = {
    "http://g3ynh.info/zdocs/magnetics/Solenoids.pdf":
        "https://web.archive.org/web/20131026093552/http://www.g3ynh.info/zdocs/magnetics/Solenoids.pdf",
    "http://www.g3ynh.info/zdocs/magnetics/Solenoids.pdf":
        "https://web.archive.org/web/20131026093552/http://www.g3ynh.info/zdocs/magnetics/Solenoids.pdf",
    "http://g3ynh.info/zdocs/comps/Zint.pdf":
        "https://web.archive.org/web/20160623081715/http://www.g3ynh.info/zdocs/comps/Zint.pdf",
}


def _map_strings(o, f):
    if isinstance(o, str):
        return f(o)
    if isinstance(o, list):
        return [_map_strings(x, f) for x in o]
    if isinstance(o, dict):
        return {k: _map_strings(v, f) for k, v in o.items()}
    return o


def _fix_links(s: str) -> str:
    for old, new in WAYBACK.items():
        s = s.replace(old, new)
    s = s.replace("for interface state analysis in MOS capacitors", "for interface state density analysis in MOS "
                  "capacitors")
    return s.replace(" (read in a mirrored copy of the PDF)", "").replace("read in a mirrored copy of the PDF, ", "")


parse_quoted = R.parse_quoted


def _proven_numbers(e):
    """Every lower bound and every ceiling stored in an entry by stage 1."""
    lo, hi = set(), set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, float) and v > 0:
                    if k in ("witness_lower_bound", "error_at_least", "W"):
                        lo.add(v)
                    elif k in ("proven_upper_bound", "box_bound", "bound", "B"):
                        hi.add(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(e)
    return lo, hi


def _resolve(e, ref, which, status):
    """A proven bound named in the editorial data: 'entry', {'key': 'a.b'} (a stored two-sided result), or a number
    typed by hand, which must be a rounded print (down for W, up for B) of a number proven in stage 1."""
    name = "witness_lower_bound" if which == "W" else "proven_upper_bound"
    if ref in (None, "entry"):
        return e[name]
    if isinstance(ref, dict):
        return R.lookup(e, ref["key"])[name]
    x = float(ref)
    if status != "proven":
        return x
    lo, hi = _proven_numbers(e)
    if which == "W" and not any(x <= v and v - x <= 2e-3 * v for v in lo):
        raise SystemExit(f"{e['id']}: the lower bound {x} typed in the editorial data is not a number proven in stage 1")
    if which == "B" and not any(x >= v and x - v <= 2e-3 * v for v in hi):
        raise SystemExit(f"{e['id']}: the ceiling {x} typed in the editorial data is not a number proven in stage 1")
    return x


_num, _explain, _fill = R.num, R.explain, R.fill           # one wording for every batch and for the website


def derived_unsafe(text: str, q, W, B) -> list:
    """Percentages in a sentence that are a figure derived from a claim's proven interval, rounded the wrong way:
    the excess over the quoted figure (W/q - 1 at least, B/q - 1 at most) or the share of it (W/q, B/q). A printed
    percentage within one unit of its last place of such a figure must not be above a lower one nor below an upper
    one."""
    if not (q and W and B):
        return []
    dq, dW, dB = (Decimal(repr(float(x))) for x in (q, W, B))        # decimal arithmetic: no float artefact
    lower = [100 * dW / dq - 100, 100 * dW / dq]
    upper = [100 * dB / dq - 100, 100 * dB / dq]
    bad = []
    for m in re.finditer(r"(?<![\w.])(\d+\.\d+|\d+)\s?%", str(text or "")):
        v = Decimal(m.group(1))
        u = Decimal(1).scaleb(v.as_tuple().exponent)
        lo = [x for x in lower if abs(v - x) < u]
        hi = [x for x in upper if abs(v - x) < u]
        if (lo or hi) and not (any(v <= x for x in lo) or any(v >= x for x in hi)):
            bad.append(m.group(0))
    return bad


def _items(e, ov, problems):
    """The judged claims of an entry: from the editorial data where given, otherwise from the section's own verdict
    lines (their numbers were recorded by judge_rule in stage 1)."""
    kind = e["error_kind"]
    out = []
    if "judged" in ov:
        for spec in ov["judged"]:
            it = {k: v for k, v in spec.items() if k not in ("W", "B", "correction")}
            it.setdefault("origin", "later source")
            it.setdefault("status", "proven")
            it.setdefault("kind", kind)
            for k in ("claim", "detail"):
                if k in it:
                    it[k] = settle(_fill(e, it[k]))
            if "digits" in spec:
                it["q"], it["unit"] = 10.0 ** -spec["digits"], 10.0 ** -spec["digits"]
            elif spec.get("quoted") is not None and "q" not in spec:
                it["q"], it["unit"] = parse_quoted(spec["quoted"])
            elif "q" in spec:
                it.setdefault("unit", unit_of(spec["q"]))
            if it.get("q") is not None:
                it["W"] = _resolve(e, spec.get("W"), "W", it["status"])
                it["B"] = _resolve(e, spec.get("B"), "B", it["status"])
            if "correction" in spec:
                c = dict(spec["correction"])
                st = c.get("status") or (e.get(c["key"], {}).get("status") if "key" in c else None)
                if "key" in c and e.get(c["key"], {}).get("status") == "proven":
                    c["W"], c["B"] = e[c["key"]]["witness_lower_bound"], e[c["key"]]["proven_upper_bound"]
                    c["what"] = e[c["key"]]["what"]
                    st = "proven"
                elif "computed" in c:
                    c["W"], c["B"] = c["computed"], c["computed"]
                    st = "computed, not proven"
                else:
                    raise SystemExit(f"{e['id']}: the corrected variant has neither a proof nor a computed figure")
                c["status"] = st
                it["correction"] = c
            out.append(it)
        return out
    for v in e["verdicts"]:
        ri = v.get("rule_input")
        if ri:
            out.append({"claim": v["claim"], "q": ri["q"], "unit": ri["unit"], "W": ri["W"], "B": ri["B"],
                        "measured": ri.get("measured", False) or bool(ov.get("measured")),
                        "detail": settle(v.get("why", "")), "kind": kind,
                        "status": "proven", "origin": "as named in the claim"})
        elif v["verdict"].startswith("proven error supplied"):
            out.append({"claim": v["claim"], "q": None, "detail": settle(v.get("why", "")), "kind": kind,
                        "status": "proven"})
        else:
            fig = [c for c in e["claims"] if isinstance(c.get("claimed_error"), (int, float))
                   and (c.get("kind") in (None, kind) or str(c.get("kind", "")).startswith(kind))]
            if len(e["verdicts"]) == 1 and fig:
                c = fig[0]
                out.append({"claim": v["claim"], "q": float(c["claimed_error"]), "unit": unit_of(c["claimed_error"]),
                            "W": e["witness_lower_bound"], "B": e["proven_upper_bound"], "measured": False,
                            "detail": settle(v.get("why", "")), "kind": kind, "status": "proven",
                            "origin": "as named in the claim"})
            elif ov.get("unrecorded") == "drop":
                continue
            elif ov.get("unrecorded") == "further_checks":
                e.setdefault("further_checks", []).append(settle(f"{v['claim']}: {v.get('why', '')}"))
            else:
                problems.append(f"{e['id']}: a verdict line without recorded numbers needs editorial data: "
                                f"{v['claim'][:90]!r}")
    for spec in ov.get("judged_extra", []):
        out += _items(e, {"judged": [spec]}, problems)
    if ov.get("remark") and out:
        out[0]["detail"] = (out[0].get("detail", "").rstrip(". ") + ". " + settle(_fill(e, ov["remark"]))).lstrip(". ")
    return out


def _label_item(it, e, problems):
    """The label of one judged claim by the shared rule (audit_rule.label_item); an undecided comparison is reported."""
    try:
        if "correction" in it and it.get("q") is not None and not it.get("not_judged"):
            c = it["correction"]
            it["as_printed_label"] = R.label_item({k: v for k, v in it.items() if k != "correction"})
            it["corrected_label"] = label_for(it["q"], c["W"], c["B"], it["unit"], it.get("measured", False))
        it["label"] = R.label_item(it)
    except Undecided as exc:
        problems.append(f"{e['id']}: {exc} ({it['claim'][:70]!r})")
        it["label"] = "undecided"


def _handbook(e, checked):
    """Handbook entries: the bound is the handbook's, as printed; its stated source is named as the handbook names it."""
    e["title"] = re.sub(r"\(Abramowitz and Stegun ([\d.]+); [^)]*\)", r"(Abramowitz and Stegun \1)", e["title"])
    printing = ("as printed in the handbook (the first printing, June 1964, and the tenth, December 1972, agree)"
                if checked else "as printed in the tenth printing of the handbook (December 1972)")
    c = e["citation"]
    if ", as printed in " in c:
        src, rest = c.split(", as printed in ", 1)
        based = ("the handbook gives it as 'based on' " if e["id"].startswith("as-26-") else
                 "the handbook names as the source of the approximation ")
        e["citation"] = f"{rest}, {printing}; {based}{src}. The bound tested is the handbook's own printed bound."
    elif "; 9.4.x and 9.8.x from " in c:
        hb, src = c.split("; 9.4.x and 9.8.x from ", 1)
        e["citation"] = (f"{hb}, {printing}; the handbook names as the source of the approximations 9.4.x and 9.8.x "
                         f"{src}. The bound tested is the handbook's own printed bound.")
    else:
        e["citation"] = c + f" ({printing}; the bound tested is the handbook's own printed bound)"


def editorial(raw, skipped):
    problems, out, changes = [], [], []
    skipped = [dict(s) for s in skipped if not s.get("withheld_entry")]
    for e0 in raw:
        _record_entry(e0)
    for e0 in raw:
        e = copy.deepcopy(e0)
        ov = EDITS.get(e["id"], {})
        chk = SOURCE_CHECK.get(e["id"])
        for k, v in ov.get("set", {}).items():
            e[k] = settle(_fill(e, v)) if isinstance(v, str) else v
        for field, old, new in ov.get("replace", []):
            if old not in json.dumps(e[field], ensure_ascii=False) and old not in str(e[field]):
                raise SystemExit(f"{e['id']}: editorial replace: {old[:50]!r} is not in {field}")
            e[field] = _map_strings(e[field], lambda s: s.replace(old, new))
        for k in ov.get("drop", []):
            e.pop(k, None)
        for k, v in ov.get("append", {}).items():
            e[k] = ((e.get(k) or "").rstrip() + " " + settle(_fill(e, v))).strip()
        if "claims" in ov:
            e["claims"] = ov["claims"]
        for i, patch in ov.get("claims_patch", {}).items():
            e["claims"][i] = {k: v for k, v in {**e["claims"][i], **patch}.items() if v is not None}
        e["claims"] = list(ov.get("prepend_claims", [])) + e["claims"]
        if e["area"] in ("hastings", "bessel"):
            _handbook(e, chk is not None)
        e = _map_strings(e, _fix_links)
        e["source_check"] = "independently checked" if chk else "not independently checked"
        if chk:
            e["source_check_class"] = chk
        before = LABELS_BEFORE.get(e["id"])
        if ov.get("withhold"):
            skipped.append({"area": e["area"], "formula": e["title"], "why": ov["withhold"], "withheld_entry": e["id"],
                            "proven_figures": {"witness_lower_bound": e["witness_lower_bound"],
                                               "proven_upper_bound": e["proven_upper_bound"],
                                               "error_kind": e["error_kind"], "range": e["range_text"]}})
            changes.append({"id": e["id"], "before": before, "after": "withheld (left out)", "why": ov["withhold"]})
            continue
        items = _items(e, ov, problems)
        for it in items:
            _label_item(it, e, problems)
        if any(it["label"] == "undecided" for it in items) or not items:
            if not items:
                problems.append(f"{e['id']}: no judged claim")
            continue
        e["judged"] = items
        for it in items:                                     # a remark is stored as the sentence carries it
            if it.get("detail", "").strip():
                d = it["detail"].strip()
                it["detail"] = d[:1].upper() + d[1:]
            elif it.get("q") is None:                        # the sentence of a claim without a figure is its remark
                it["detail"] = "No figure is quoted; the proven error is supplied"
            else:
                it.pop("detail", None)
        e["verdicts"] = [{"claim": it["claim"] + (f" [{it['origin']}]" if it.get("origin") in ("original",
                                                                                                "later source") else ""),
                          "verdict": it["label"], "why": _explain(it, it.get("kind", e["error_kind"]))}
                         for it in items]
        e["category"] = combine(items)
        base = e["category"].split(" (one")[0]
        lead = next((it for it in items if it.get("sets_label", True) and it.get("status", "proven") == "proven"
                     and SHORT.get(it["label"]) == base), items[0])
        e["verdict"] = f"{e['category']}: " + (settle(_fill(e, ov["verdict_text"])) if "verdict_text" in ov else
                                               _explain(lead, lead.get("kind", e["error_kind"])))
        e["label_before"] = before
        if before != e["category"]:
            why = ov.get("change_reason")
            if not why:
                b, a = before or "", e["category"]
                if a == "holds only to rounding" and "optimistic" in b:
                    why = ("by the one rule: the proven ceiling is above the quoted figure but agrees with it at the "
                           "digits quoted (the independent checker confirmed the numbers; its own section rules, "
                           "which differed from section to section, gave the earlier label)")
                elif a == "holds only to rounding" and b == "holds":
                    why = ("by the one rule: the proven ceiling is above the quoted figure, though equal to it at "
                           "the digits quoted; the section had counted that as 'holds'")
                else:
                    why = "re-derived from the one rule"
            changes.append({"id": e["id"], "before": before, "after": e["category"], "why": why})
        W, B = e["witness_lower_bound"], e["proven_upper_bound"]
        for k in [k for k in e if k.endswith(("_pct", "_text")) and k.startswith(("witness_", "proven_"))]:
            del e[k]
        if e["error_kind"] == "relative":
            e["witness_lower_bound_pct"], e["proven_upper_bound_pct"] = pct_down(W, 5), pct_up(B, 5)
        else:
            e["witness_lower_bound_text"] = _sig(W, 5, ROUND_FLOOR)
            e["proven_upper_bound_text"] = _sig(B, 5, ROUND_CEILING)
        check_entry(e)
        left = R.unfilled(e)
        if left:
            problems.append(f"{e['id']}: unfilled placeholders {sorted(set(left))}")
        lo_e, hi_e = R.proven_numbers(e)
        for it, v in zip(items, e["verdicts"]):
            for what, txt in (("detail", it.get("detail", "")), ("sentence", v["why"])):
                wrong = R.unsafe_numbers(txt, lo_e, hi_e) + (derived_unsafe(txt, it.get("q"), it.get("W"), it.get("B"))
                                                             if what == "detail" else [])
                if wrong:
                    problems.append(f"{e['id']}: {what} prints a bound on the wrong side of its stored number: {wrong}")
        wrong = R.unsafe_numbers(e["verdict"], lo_e, hi_e)
        if wrong:
            problems.append(f"{e['id']}: the verdict prints a bound on the wrong side of its stored number: {wrong}")
        out.append(e)
    return out, skipped, changes, problems


if __name__ == "__main__":
    args = sys.argv[1:]
    relabel = "--relabel" in args
    if relabel and not (HERE / "results_raw.json").exists():
        raise SystemExit("--relabel needs results_raw.json (stage 1) beside this script; run the proofs first")
    only = [a for a in args if a in AREAS]
    checked_only = "--checked-only" in args
    bad = [a for a in args if a not in AREAS and a not in ("--relabel", "--checked-only")]
    if bad:
        raise SystemExit(f"unknown argument {bad}; sections: {AREAS}; --relabel: stage 2 only; --checked-only: "
                         "write only the independently checked entries")
    raw_path, path = HERE / "results_raw.json", HERE / "results.json"
    old = json.loads(raw_path.read_text()) if raw_path.exists() else {}
    t_all = time.time()
    formulas, skipped, walls = [], [], dict(old.get("section_wall_seconds", {}))
    for a in AREAS:
        if relabel or (only and a not in only):
            formulas += [f for f in old.get("formulas", []) if f.get("area") == a]
            skipped += [s for s in old.get("skipped", []) if s.get("area") == a]
            if not relabel:
                log(f"(kept from the last run: section {a})")
            continue
        log(f"=== section {a}: {AREA_NAMES[a]}")
        t = time.time()
        ctx.prec = 128
        f, s = globals()[f"section_{a}"]()
        for e in f:
            _record_entry(e)
            for v in e["verdicts"]:
                if isinstance(v["verdict"], Label):
                    if v["verdict"].data:
                        v["rule_input"] = dict(v["verdict"].data)
                    v["verdict"] = str(v["verdict"])
        f = json.loads(json.dumps(f, default=str))
        formulas += f
        skipped += [{"area": a, **x} for x in s]
        walls[a] = round(time.time() - t, 1)
        log(f"=== section {a}: {len(f)} entries proven, {len(s)} candidates left out ({walls[a]} s)")
    ids = [e["id"] for e in formulas]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"duplicate ids: {dup}")
    if not relabel:
        raw_path.write_text(json.dumps({"_about": "Stage 1 of prove_published4.py: the sections' proven numbers "
                                        "and their own verdict lines, before the editorial pass and the labels.",
                                        "section_wall_seconds": walls, "formulas": formulas, "skipped": skipped},
                                       indent=1, default=str))
        log(f"wrote {raw_path}: {len(formulas)} entries ({time.time() - t_all:.0f} s)")
    final, skipped, changes, problems = editorial(formulas, skipped)
    for p in problems:
        log("NOT LABELLED: " + p)
    if checked_only:
        final = [e for e in final if e["source_check"] == "independently checked"]
    cats, cats_checked = {}, {}
    for e in final:
        cats[e["category"]] = cats.get(e["category"], 0) + 1
        if e["source_check"] == "independently checked":
            cats_checked[e["category"]] = cats_checked.get(e["category"], 0) + 1
    out = {"_about": "Proven two-sided error bounds of published approximations against exact definitions (batch 4), "
           "14 December 2026. 'proven_upper_bound': the error is at most this everywhere in the stated range (a "
           "theorem: Arb ball arithmetic with the mean-value form and bisection, nullius.certify.prove_ratio, plus "
           "the named lemmas for the parts of a range that run to an end). 'witness_lower_bound': at "
           "'witness_point' the error is proven to be at least this. Printed lower bounds are rounded down and "
           "printed ceilings up. 'error_kind' says whether the error is relative (approx/exact - 1) or absolute "
           "(approx - exact), following the claim. Figures labelled MEASURED or 'computed, not proven' (from the "
           "literature, from floating-point sampling, or from the independent checker's 50-digit scans) are never "
           "used as proofs. Every label is derived by code from 'label_rule'. 'source_check' says whether an "
           "independent checker opened the sources of the entry itself (verify/verification.json); publication "
           "can be limited to those entries.",
           "label_rule": RULE,
           "method": {"prover": "nullius.certify.prove_ratio / certify_ratio (python-flint 0.9.0, Arb), 128-bit balls "
                                "or more", "exact_references": "nullius.published4",
                      "script": "prove_published4.py (stage 1 re-runs every proof; stage 2 applies the editorial "
                                "data and the labelling rule; --relabel runs stage 2 alone on results_raw.json)",
                      "tests": "tests/test_published4.py"},
           "sections": [{"area": a, "name": AREA_NAMES[a], "entries": sum(1 for e in final if e["area"] == a)}
                        for a in AREAS],
           "counts": {"entries": len(final), "by_category": cats,
                      "independently_checked": sum(cats_checked.values()),
                      "by_category_independently_checked": cats_checked, "left_out": len(skipped),
                      "not_labelled": len(problems)},
           "label_changes": changes,
           "section_wall_seconds": walls,
           "formulas": final, "skipped": skipped}
    path.write_text(json.dumps(out, indent=1, default=str))
    log(f"wrote {path}: {len(final)} entries, {len(skipped)} left out, {len(problems)} not labelled "
        f"({time.time() - t_all:.0f} s)")
    log(f"by category: {cats}")
    log(f"by category, independently checked: {cats_checked}")
    log(f"labels changed against the first run: {len(changes)}")
    log(f"printed figures corrected to the rounding rule (lower bounds down, upper bounds up): {len(FIXES)}")
    (HERE / "rounding_fixes.log").write_text("".join(f"{a} -> {b} ({c})\n" for a, b, c in FIXES))
    if problems:
        raise SystemExit(f"{len(problems)} claims could not be labelled: see the lines 'NOT LABELLED' above")
