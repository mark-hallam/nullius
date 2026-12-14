# Proven two-sided error bounds for a second batch of published approximations (batch 2b), on the ranges they are
# quoted for. Run with the Nullius environment:  ~/code/nullius/.venv/bin/python prove_published2b.py
# (writes results.json beside this file; about 3 minutes).
# Every "bound" is PROVEN (Arb ball arithmetic, nullius.certify.prove_ratio, plus the written lemmas for the parts of
# a range that run to 0 or infinity); every "error_at_least" is PROVEN at its witness point. The search that finds
# the witness is a measurement, but the value at the witness is not.
import json
import math
import time
from pathlib import Path

from flint import acb, ctx

from nullius import certify as C
from nullius import published2b as Q

HERE = Path(__file__).resolve().parent
ctx.prec = 128
log = lambda *a: print(*a, flush=True)


def run(label, exact, approx, box, logs=(), error=None):
    t = time.time()
    r = C.certify_ratio(exact, approx, box, log=logs, error=error, seconds=1800)
    r["label"], r["wall_seconds"] = label, round(time.time() - t, 1)
    log(f"  {label}: proven={r['proven']} bound={r.get('bound')} at_least={r['error_at_least']:.6g} "
        f"witness={r['witness']} ({r['wall_seconds']} s)")
    if not r["proven"]:
        raise SystemExit(f"not proven: {label}: {r.get('reason')}")
    return r


def pct(x, d=4):
    return f"{100 * x:.{d}g}%"


def pct_down(x, d=4):
    """A proven LOWER bound as a percentage, rounded DOWN to d significant figures: the printed figure is never
    above what was proven."""
    from decimal import Decimal, ROUND_FLOOR
    v = Decimal(repr(float(x))) * 100
    if v == 0:
        return "0%"
    q = Decimal(1).scaleb(v.adjusted() - d + 1)
    return format(v.quantize(q, rounding=ROUND_FLOOR).normalize(), "f") + "%"


def two_sided(r, *lemmas):
    """The whole-range ceiling (box bound and lemma bounds) and the witness."""
    B = max([r["bound"], *lemmas])
    return {"proven_upper_bound": B, "proven_upper_bound_pct": pct(B), "witness_lower_bound": r["error_at_least"],
            "witness_lower_bound_pct": pct_down(r["error_at_least"]), "witness_point": r["witness"],
            "box_bound": r["bound"], "lemma_bounds": list(lemmas)}


out = {"_about": "Proven two-sided error bounds of published approximations against exact definitions (batch 2b), "
       "10 December 2026. 'proven_upper_bound': |approx/exact - 1| is at most this everywhere in the stated range "
       "(a theorem: Arb ball arithmetic with the mean-value form and bisection, nullius.certify.prove_ratio, plus "
       "the named lemmas for the parts of a range that run to 0 or infinity). 'witness_lower_bound': at "
       "'witness_point' the error is proven to be at least this. Relative error means approx/exact - 1. MEASURED "
       "figures quoted from the literature are labelled as measured and are never used as proofs.",
       "method": {"prover": "nullius.certify.prove_ratio / certify_ratio (python-flint 0.9.0, Arb), 128-bit balls",
                  "exact_references": "nullius.published2b",
                  "script": "docs/findings/published-claims/batch-2b/prove_published2b.py"},
       "formulas": []}

# ====================================================================== 1. water-wave dispersion
log("Water waves: Fenton-McKee, Hunt, Guo")
DELTA, YMAX = 1e-10, 30.0
BOX = {"y": (DELTA, YMAX)}
disp = {}
for key, f, kind, extra in (("fm", Q.fenton_mckee, "fm", None), ("hunt6", Q.hunt(), "hunt", Q.HUNT6),
                            ("hunt5", Q.hunt(Q.HUNT5), "hunt", Q.HUNT5), ("guo8", Q.guo("2.4908"), "guo", "2.4908"),
                            ("guo1", Q.guo("2.4901"), "guo", "2.4901")):
    lem = Q.dispersion_end_lemmas(kind, extra, DELTA, YMAX)
    rL = run(f"{key} on L, k0h {DELTA:g}-{YMAX:g}", Q.inverse(Q.kh_exact), Q.inverse(f), BOX, ["y"])
    rk = run(f"{key} on k, k0h {DELTA:g}-{YMAX:g}", Q.kh_exact, f, BOX, ["y"])
    disp[key] = {"lemmas": lem, "L": two_sided(rL, lem["small"]["on_L"], lem["large"]["on_L"]),
                 "k": two_sided(rk, lem["small"]["on_k"], lem["large"]["on_k"]), "runs": [rL, rk]}
    for side in ("L", "k"):
        y = disp[key][side]["witness_point"]["y"]
        disp[key][side]["witness_point"] = {"k0h": y, "h/L0": y / (2 * math.pi)}

LEMMA_TEXT = [
    {"range": f"0 < k0h <= {DELTA:g}",
     "statement": "Exact: kh^2 = k0h (kh coth kh) and 1 <= x coth x <= 1 + x^2/3, so kh/sqrt(k0h) is in "
                  "[1, (1 - k0h/3)^(-1/2)]. Fenton-McKee: kh/sqrt(k0h) = (t coth t)^(2/3), t = k0h^(3/4), in "
                  "[1, (1 + t^2/3)^(2/3)]. Hunt: (kh)^2/k0h = k0h + 1/D, D = 1 + sum d_n k0h^n increasing (d_n >= 0). "
                  "Guo: kh/sqrt(k0h) = (s/(1 - e^-s))^(1/m), s = k0h^(m/2), with 1 <= s/(1 - e^-s) <= 1 + s. The "
                  "ratio of the two enclosures bounds the error (nullius.published2b.dispersion_end_lemmas)."},
    {"range": f"k0h >= {YMAX:g}",
     "statement": "Exact: kh = k0h coth(kh) with kh > k0h, so kh/k0h is in [1, coth Y]. Each formula divided by k0h "
                  "decreases to 1: Fenton-McKee coth(k0h^(3/4))^(2/3), Hunt sqrt(1 + 1/(k0h D)), Guo "
                  "(1 - exp(-k0h^(m/2)))^(-1/m); so it lies in [1, its value at Y]."}]


def disp_entry(key):
    d = disp[key]
    return {"on_wavelength_L": d["L"], "on_wavenumber_k": d["k"],
            "lemma_bounds": {"small": d["lemmas"]["small"], "large": d["lemmas"]["large"]}}


fm, h6, h5, g8, g1 = (disp[k] for k in ("fm", "hunt6", "hunt5", "guo8", "guo1"))
out["formulas"].append({
    "id": "water-waves-fenton-mckee",
    "formula": "L = L0 [tanh((2 pi h/L0)^(3/4))]^(2/3), i.e. kh = k0h [coth((k0h)^(3/4))]^(2/3), k0h = omega^2 h/g",
    "exact": "kh, the unique positive root of kh tanh(kh) = k0h (linear dispersion omega^2 = g k tanh(k h)), enclosed "
             "by interval Newton (which also proves the root unique)",
    "citation": "J. D. Fenton and W. D. McKee, 'On calculating the lengths of water waves', Coastal Engineering 14, "
                "499-513 (1990), doi:10.1016/0378-3839(90)90032-R",
    "claims": [
        {"wording": "which is exact in the limits of short and long waves, and in the intermediate range has an "
                    "accuracy always better than 1.7%.",
         "source": "Fenton and McKee 1990, abstract (original, read in the author's PDF at johndfenton.com)",
         "claimed_error": 0.017, "quantity": "wavelength L"},
        {"wording": "In either form, this approximation has a maximum error of only 1.7%",
         "source": "Fenton and McKee 1990, p. 507 (original)", "claimed_error": 0.017},
        {"wording": "MEASURED by others: error from -1.39% (h/L0 = 0.321) to +1.66% (h/L0 = 0.054), on a grid "
                    "h/L0 = 1e-4 to 1 in steps of 1e-4",
         "source": "Yamaguchi and Nonaka, 'Comparative study of explicit solutions to wave dispersion equation', "
                   "Memoirs of the Faculty of Engineering, Ehime University 6 (2007), Eq. 18 (original)"}],
    "original_wording": "FOUND (abstract and body); the error is on the wavelength L, over all depths.",
    "stated_range": "all depths: 0 < k0h < infinity",
    "proven_range": f"k0h in (0, infinity): [{DELTA:g}, {YMAX:g}] by the box prover, the two ends by lemmas",
    **{k: v for k, v in fm["L"].items()}, "on_wavenumber_k": fm["k"], "lemmas": LEMMA_TEXT,
    "lemma_bounds": fm["lemmas"], "runs": fm["runs"],
    "verdicts": [
        {"claim": "accuracy always better than 1.7% (Fenton and McKee 1990), on L", "verdict": "claim holds",
         "why": f"proven at most {pct(fm['L']['proven_upper_bound'])} on L over all depths; at least "
                f"{pct(fm['L']['witness_lower_bound'])} at h/L0 = {fm['L']['witness_point']['h/L0']:.4f}"},
        {"claim": "the same 1.7%, read as an error in k (or kh)", "verdict": "claim holds",
         "why": f"on k: between {pct(fm['k']['witness_lower_bound'])} and {pct(fm['k']['proven_upper_bound'])}"}],
    "verdict": "holds (original wording found)",
})

out["formulas"].append({
    "id": "water-waves-hunt",
    "formula": "(kh)^2 = y^2 + y/(1 + sum_(n=1..6) d_n y^n), y = k0h, d = 0.6666666667, 0.3555555556, 0.1608465608, "
               "0.0632098765, 0.0217540484, 0.0065407983; and the fitted '5th order' form (kh)^2 = y (y + "
               "1/(1 + 0.6522 y + 0.4622 y^2 + 0.0864 y^4 + 0.0675 y^5))",
    "exact": "kh tanh(kh) = k0h, as above",
    "citation": "J. N. Hunt, 'Direct solution of wave dispersion equation', J. Waterway Port Coastal Ocean Div. ASCE "
                "105(WW4), 457-459 (1979)",
    "claims": [
        {"wording": "This expression is a remarkably accurate approximation to Eq. 14 over all wave lengths.",
         "source": "Fenton and McKee 1990, p. 508, about the six-coefficient form they reprint as Eq. 23 (original); "
                   "no figure"},
        {"wording": "The maximum errors in the Hunt1 and Hunt2 formulae are around 0.1 % and 0.01% respectively.",
         "source": "Yamaguchi and Nonaka 2007 (a MEASURED statement, about the fitted 5th-order form 'Hunt1' and a "
                   "9th-order form 'Hunt2'); measured -0.070% to +0.078% for Hunt1", "claimed_error": 0.001}],
    "original_wording": "NOT FOUND: Hunt 1979 (ASCE) could not be read; coefficients taken from the two reprints named. "
                        "The 9th-order form is not tested: its reprinted 5-decimal coefficients (0.35550 for 16/45 = "
                        "0.35556) look mistyped.",
    "stated_range": "all depths",
    "proven_range": "as for Fenton-McKee",
    "results": {"six coefficients (Fenton-McKee reprint)": disp_entry("hunt6"),
                "fitted 5th order (Yamaguchi-Nonaka reprint)": disp_entry("hunt5")},
    **{k: v for k, v in h6["L"].items()}, "lemmas": LEMMA_TEXT, "runs": h6["runs"] + h5["runs"],
    "verdicts": [
        {"claim": "remarkably accurate over all wave lengths (Fenton and McKee), six coefficients",
         "verdict": "no error claimed: proven errors supplied",
         "why": f"on L between {pct(h6['L']['witness_lower_bound'])} and {pct(h6['L']['proven_upper_bound'])} "
                f"(at k0h = {h6['L']['witness_point']['k0h']:.3f}); on k between "
                f"{pct(h6['k']['witness_lower_bound'])} and {pct(h6['k']['proven_upper_bound'])}"},
        {"claim": "around 0.1% (Yamaguchi and Nonaka), fitted 5th-order form", "verdict": "claim holds",
         "why": f"on L between {pct(h5['L']['witness_lower_bound'])} and {pct(h5['L']['proven_upper_bound'])}"}],
    "verdict": "original wording not found",
})

out["formulas"].append({
    "id": "water-waves-guo",
    "formula": "kh = k0h [1 - exp(-(k0h)^(m/2))]^(-1/m), m = 2.4908 (also printed: 2.4901)",
    "exact": "kh tanh(kh) = k0h, as above",
    "citation": "J. Guo, 'Simple and explicit solution of wave dispersion equation', Coastal Engineering 45(2), 71-74 "
                "(2002), doi:10.1016/S0378-3839(02)00039-X",
    "claims": [
        {"wording": "maximum relative error of 0.75% for any water depth",
         "source": "a summary of Guo 2002 (Scribd); also attributed in a search snippet to You's 2003 discussion. "
                   "UNVERIFIED in the original", "claimed_error": 0.0075},
        {"wording": "MEASURED by others: -0.75% (h/L0 = 0.284) to +0.75% (h/L0 = 0.043) with m = 2.4901",
         "source": "Yamaguchi and Nonaka 2007, Eq. 24, who note 'Guo gives both m = 2.4908 and m = 2.4901'"}],
    "original_wording": "NOT FOUND: the 2002 paper is paywalled; the form and both values of m are from the "
                        "Yamaguchi-Nonaka reprint (the sign of the outer exponent is fixed by the deep-water limit).",
    "stated_range": "all depths",
    "proven_range": "as for Fenton-McKee",
    "results": {"m = 2.4908": disp_entry("guo8"), "m = 2.4901": disp_entry("guo1")},
    **{k: v for k, v in g8["L"].items()}, "lemmas": LEMMA_TEXT, "runs": g8["runs"] + g1["runs"],
    "verdicts": [
        {"claim": "0.75% (m = 2.4908), on L", "verdict": "claim too optimistic (slightly)",
         "why": f"proven between {pct(g8['L']['witness_lower_bound'])} and {pct(g8['L']['proven_upper_bound'])}: "
                "above 0.75% at the two significant figures it is stated to"},
        {"claim": "0.75% (m = 2.4901), on L", "verdict": "claim holds only to rounding",
         "why": f"proven between {pct(g1['L']['witness_lower_bound'])} and {pct(g1['L']['proven_upper_bound'])}"},
        {"claim": "0.75% (m = 2.4908), read as an error in k", "verdict": "claim holds only to rounding",
         "why": f"proven between {pct(g8['k']['witness_lower_bound'])} and {pct(g8['k']['proven_upper_bound'])}"},
        {"claim": "0.75% (m = 2.4901), read as an error in k", "verdict": "claim too optimistic (slightly)",
         "why": f"proven between {pct(g1['k']['witness_lower_bound'])} and {pct(g1['k']['proven_upper_bound'])}"}],
    "verdict": "original wording not found",
})

# ====================================================================== 2. Sersic b_n
log("Sersic b_n")
NBIG = 1000.0
lem4 = Q.sersic_large_n_lemma(NBIG, 4)
lem2 = Q.sersic_large_n_lemma(NBIG, 2)
log(f"  lemma n >= {NBIG:g}: printed series {lem4['bound']:.3g}, three-term {lem2['bound']:.3g}")
cb4_036 = run("Ciotti-Bertin printed to n^-4, n 0.36-1000", Q.sersic_b, Q.ciotti_bertin(4), {"n": (0.36, NBIG)}, ["n"])
cb2_036 = run("Ciotti-Bertin to n^-2, n 0.36-1000", Q.sersic_b, Q.ciotti_bertin(2), {"n": (0.36, NBIG)}, ["n"])
cb2_1 = run("Ciotti-Bertin to n^-2, n 1-1000", Q.sersic_b, Q.ciotti_bertin(2), {"n": (1.0, NBIG)}, ["n"])
cb4_1 = run("Ciotti-Bertin printed to n^-4, n 1-1000", Q.sersic_b, Q.ciotti_bertin(4), {"n": (1.0, NBIG)}, ["n"])
cap = run("Capaccioli, n 0.5-10", Q.sersic_b, Q.capaccioli, {"n": (0.5, 10.0)}, ["n"])
mac = run("MacArthur, n 0.1-0.36, relative", Q.sersic_b, Q.macarthur, {"n": (0.1, 0.36)}, ["n"])
mac_abs = run("MacArthur, n 0.1-0.36, absolute (b_approx - b)", None, None, {"n": (0.1, 0.36)}, ["n"],
              lambda e: Q.macarthur(e) - Q.sersic_b(e))
# two-sided point values at the integers of Ciotti and Bertin's Table 1
table = []
for m in range(1, 11):
    b = Q.sersic_b({"n": acb(m)})
    e2 = (Q.ciotti_bertin(2)({"n": acb(m)}) / b - 1).real
    e4 = (Q.ciotti_bertin(4)({"n": acb(m)}) / b - 1).real
    table.append({"m": m, "b": b.real.str(10), "error_to_n^-2": [float(e2.lower()), float(e2.upper())],
                  "error_printed_to_n^-4": [float(e4.lower()), float(e4.upper())]})
# the n^-3 coefficient: a proven value of n^3 (b - [2n - 1/3 + 4/(405 n) + 46/(25515 n^2)]) at n = 1000
r3 = (Q.sersic_b({"n": acb(1000)}) - Q.ciotti_bertin(2)({"n": acb(1000)})) * acb(1000) ** 3
coef = {"n": 1000, "n3_times_remainder": [float(r3.real.lower()), float(r3.real.upper())],
        "ciotti_bertin_printed_n^-3_coefficient": 131 / 1148175, "choi_n^-3_coefficient": 281 / 3444525,
        "statement": "PROVEN: at n = 1000, n^3 times the remainder after the n^-2 term is the interval given "
                     "(8.1501e-5). The next two terms as printed by Ciotti and Bertin predict 131/1148175 - "
                     "(2194697/30690717750)/1000 = 1.1402e-4 there, 40% too large; Choi's coefficients predict "
                     "8.1579e-5 - 0.0077e-5 = 8.1501e-5, matching to five digits. That the printed n^-3 coefficient "
                     "is wrong is a deduction from this (an asymptotic coefficient is a limit, not a proven point "
                     "value), consistent with Choi 1994 and Lyon (arXiv:2011.04060)."}
choi_1 = run("series with Choi's n^-3, n^-4 coefficients, n 1-1000", Q.sersic_b, Q.ciotti_bertin(4, Q.CHOI),
             {"n": (1.0, NBIG)}, ["n"])
lemc = Q.sersic_large_n_lemma(NBIG, 4, Q.CHOI)
log(f"  coefficient check at n = 1000: {coef['n3_times_remainder']}")

SERSIC_LEMMA = {"range": f"n >= {NBIG:g}", "bound_printed_series": lem4["bound"], "bound_three_term": lem2["bound"],
                "statement": "g(a) = m(a) - a + 1/3 (m the median of Gamma(a)) is convex (m is convex: Berg and "
                             "Pedersen, Ark. Mat. 46 (2008) 1-6) and tends to 0 (Choi, Proc. AMS 121 (1994) 245-251), "
                             "so it is non-increasing and non-negative: 0 <= b(n) - (2n - 1/3) <= g at n = 1000, "
                             "proven by interval Newton there. The series' own correction lies between its negative "
                             "and positive terms at n = 1000 (nullius.published2b.sersic_large_n_lemma)."}
BOX_NOTE = ("b(n) and b'(n) both increase with n (the median of Gamma(a) is positive, convex and 0 at 0: Berg and "
            "Pedersen 2008), so on each box they are enclosed by their values at its two ends, each a point root "
            "proven by interval Newton; dP/da by its series with a proven tail (nullius.published2b.sersic_b)")
out["formulas"].append({
    "id": "sersic-ciotti-bertin",
    "formula": "b ~ 2n - 1/3 + 4/(405 n) + 46/(25515 n^2) [+ 131/(1148175 n^3) - 2194697/(30690717750 n^4)]",
    "exact": "b_n, the root of P(2n, b) = 1/2 (P the regularized lower incomplete gamma; equivalently "
             "Gamma(2n) = 2 gamma(2n, b_n)); b_n is the median of the Gamma(2n) distribution",
    "citation": "L. Ciotti and G. Bertin, 'Analytical properties of the R^(1/m) law', A&A 352, 447-451 (1999), "
                "arXiv:astro-ph/9911078",
    "claims": [
        {"wording": "using the first four terms of the expansion the true value of b(m) is recovered with a relative "
                    "error of 6 x 10^-7 for m = 1, and 4 x 10^-9 for m = 10",
         "source": "Ciotti and Bertin 1999, section 3 (original; 'first four terms' = 2m, -1/3 and the 1/m and "
                   "1/m^2 terms, which reproduces their Table 1 at every integer m)"},
        {"wording": "performs much better than the formulae given by C89, C91 and PS97, even for m values as low as "
                    "unity, with relative errors smaller than ~ 10^-6.",
         "source": "Ciotti and Bertin 1999, conclusions, about b = 2m - 1/3 + 4/(405m) + 46/(25515m^2) (original)",
         "claimed_error": 1e-6, "range": "m >= 1"},
        {"wording": "Ciotti & Bertin (1999) also provided an asymptotic expansion which, for values of n > 0.36, is "
                    "accurate to better than 10^-4 and the approximation of choice.",
         "source": "Graham and Driver, PASA 22, 118 (2005), arXiv:astro-ph/0503176 (original); which truncation is "
                   "not said", "claimed_error": 1e-4, "range": "n > 0.36"},
        {"wording": "For all n > 0.36 we use the asymptotic expansion of Ciotti & Bertin (1999) up to O(n^-5) ... "
                    "which is good to better than one part in ~ 10^4 in that range.",
         "source": "MacArthur, Courteau and Holtzman, ApJ 582, 689 (2003), appendix A, arXiv:astro-ph/0208404 "
                   "(original); the series through the n^-4 term as printed", "claimed_error": 1e-4,
         "range": "n > 0.36"}],
    "original_wording": "FOUND (all three sources read in the original).",
    "stated_range": "m >= 1 (Ciotti and Bertin); n > 0.36 (Graham and Driver; MacArthur et al.)",
    "proven_range": f"n in [0.36 or 1, {NBIG:g}] by the box prover; n >= {NBIG:g} by a lemma",
    "results": {
        "printed series to n^-4, n > 0.36": two_sided(cb4_036, lem4["bound"]),
        "to n^-2, n > 0.36": two_sided(cb2_036, lem2["bound"]),
        "to n^-2, n >= 1": two_sided(cb2_1, lem2["bound"]),
        "printed series to n^-4, n >= 1": two_sided(cb4_1, lem4["bound"]),
        "with Choi's n^-3, n^-4 coefficients, n >= 1 (comparison only)": two_sided(choi_1, lemc["bound"])},
    **two_sided(cb2_1, lem2["bound"]),
    "table_1_check": table, "coefficient_check": coef,
    "lemmas": [SERSIC_LEMMA, {"range": "all boxes", "statement": BOX_NOTE}],
    "runs": [cb4_036, cb2_036, cb2_1, cb4_1, choi_1],
    "verdicts": [
        {"claim": "6e-7 at m = 1 and 4e-9 at m = 10 (Ciotti and Bertin)", "verdict": "claim holds",
         "why": f"proven point values {table[0]['error_to_n^-2'][0]:.3g} at m = 1 and "
                f"{table[9]['error_to_n^-2'][0]:.3g} at m = 10 (relative, series to n^-2); every integer entry of "
                "their Table 1 is reproduced to about its one significant figure"},
        {"claim": "relative errors smaller than ~1e-6 for m as low as unity (Ciotti and Bertin)",
         "verdict": "claim too optimistic",
         "why": f"proven between {pct(cb2_1['error_at_least'], 3)} and {pct(cb2_1['bound'], 3)} over m >= 1, worst "
                f"at m = {cb2_1['witness']['n']:.3f}: 3.9 times the claim, between the integers 1 and 2 that the "
                "table samples"},
        {"claim": "better than 1e-4 for n > 0.36 (Graham and Driver), printed series to n^-4",
         "verdict": "claim too optimistic",
         "why": f"proven at least {pct(cb4_036['error_at_least'], 3)} at n = {cb4_036['witness']['n']:.4f} "
                f"(at most {pct(cb4_036['bound'], 3)})"},
        {"claim": "better than 1e-4 for n > 0.36 (Graham and Driver), series to n^-2", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(cb2_036['error_at_least'], 3)} at n = 0.36"},
        {"claim": "better than one part in ~1e4 for n > 0.36 (MacArthur et al.), series to n^-4",
         "verdict": "claim too optimistic",
         "why": f"proven between {pct(cb4_036['error_at_least'], 3)} and {pct(cb4_036['bound'], 3)}"},
        {"claim": "the printed n^-3 and n^-4 coefficients (Eq. 17-18)", "verdict": "printed coefficients inconsistent "
         "with the proven values", "why": coef["statement"] + f" With the printed terms the error at m = 1 is "
         f"{table[0]['error_printed_to_n^-4'][0]:.3g}, 45 times that of the shorter series."}],
    "verdict": "original wording found; the 'm as low as unity' and 'n > 0.36' accuracy statements are too optimistic",
})
out["formulas"].append({
    "id": "sersic-capaccioli",
    "formula": "b ~ 1.9992 n - 0.3271",
    "exact": "b_n as above",
    "citation": "M. Capaccioli, in 'The World of Galaxies', ed. Corwin and Bottinelli (Springer, 1989), p. 208",
    "claims": [
        {"wording": "bn = 1.9992n - 0.3271, for 0.5 < n < 10", "source": "Graham and Driver 2005 (original); no figure"},
        {"wording": "These expressions provide an accurate fit in the range 0.5 <= m <= 10",
         "source": "Ciotti and Bertin 1999, section 2 (original), about C89, C91 and PS97; their Table 1 MEASURES "
                   "4e-3 at m = 1"}],
    "original_wording": "NOT FOUND: the 1989 conference volume could not be read.",
    "stated_range": "0.5 < n < 10", "proven_range": "[0.5, 10] by the box prover",
    **two_sided(cap), "lemmas": [{"range": "all boxes", "statement": BOX_NOTE}], "runs": [cap],
    "verdicts": [{"claim": "an accurate fit for 0.5 < n < 10 (no figure)", "verdict": "no error claimed: proven errors "
                  "supplied", "why": f"between {pct(cap['error_at_least'])} and {pct(cap['bound'])}, worst at n = 0.5 "
                  "(where b = ln 2 exactly); about 0.4% at n = 1"}],
    "verdict": "no figure claimed",
})
out["formulas"].append({
    "id": "sersic-macarthur",
    "formula": "b ~ 0.01945 - 0.8902 n + 10.95 n^2 - 19.67 n^3 + 13.43 n^4 (n <= 0.36)",
    "exact": "b_n as above",
    "citation": "L. A. MacArthur, S. Courteau and J. A. Holtzman, 'Structure of disk-dominated galaxies I', ApJ 582, "
                "689-722 (2003), appendix A, Eq. A2",
    "claims": [
        {"wording": "This fit is accurate to better than two parts in 10^3.", "source": "MacArthur et al. 2003, "
         "appendix A (original); they use it for 'Sersic n's as small as 0.1'", "claimed_error": 2e-3},
        {"wording": "a polynomial expression (4th order) accurate to one part in 10^3", "source": "MacArthur et al. "
         "2003, section 3 (original)", "claimed_error": 1e-3},
        {"wording": "a fourth order polynomial which is accurate to better than two parts in 10^3",
         "source": "Graham and Driver 2005 (original)", "claimed_error": 2e-3}],
    "original_wording": "FOUND; range n <= 0.36, used down to n = 0.1. 'Parts in 10^3' can mean a relative error or an "
                        "absolute error in b; both are proven.",
    "stated_range": "0.1 <= n <= 0.36", "proven_range": "[0.1, 0.36] by the box prover",
    **two_sided(mac),
    "absolute_reading": {"proven_upper_bound": mac_abs["bound"], "witness_lower_bound": mac_abs["error_at_least"],
                         "witness_point": mac_abs["witness"]},
    "lemmas": [{"range": "all boxes", "statement": BOX_NOTE}], "runs": [mac, mac_abs],
    "verdicts": [
        {"claim": "better than two parts in 10^3, as a relative error", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(mac['error_at_least'])} at n = 0.1 (at most {pct(mac['bound'])})"},
        {"claim": "better than two parts in 10^3, as an absolute error in b", "verdict": "claim holds",
         "why": f"|b_approx - b| proven at most {mac_abs['bound']:.4g}, at least {mac_abs['error_at_least']:.4g} at "
                f"n = {mac_abs['witness']['n']:.3f}"},
        {"claim": "one part in 10^3 (main text), as an absolute error", "verdict": "claim too optimistic",
         "why": f"|b_approx - b| proven at least {mac_abs['error_at_least']:.4g}"}],
    "verdict": "holds as an absolute error of 2e-3; too optimistic as a relative error",
})

# ====================================================================== 3. Henry's function
log("Henry's function: Ohshima")
HD, HR = 1e-8, 1e4
oh = run(f"Ohshima, ka {HD:g}-{HR:g}", Q.henry_exact, Q.ohshima, {"x": (HD, HR)}, ["x"])
oh_small, oh_large = Q.henry_small_lemma(HD), Q.henry_large_lemma(HR)
log(f"  lemmas: ka <= {HD:g}: {oh_small:.3g}; ka >= {HR:g}: {oh_large:.3g}")
out["formulas"].append({
    "id": "henry-ohshima",
    "formula": "f(ka) ~ 1 + 1/(2 [1 + 2.5/(ka (1 + 2 exp(-ka)))]^3)  (from 1 at ka = 0 to 3/2 at ka = infinity)",
    "exact": "Henry's function for a sphere, f(ka) = (3/2) F, F = 1 - e^ka [5 E7(ka) - 2 E5(ka)], E_n the "
             "exponential integrals (Henry 1931; as written by Vinogradova and Silkina, arXiv:2307.10921, Eq. 13)",
    "citation": "H. Ohshima, 'A simple expression for Henry's function for the retardation effect in electrophoresis "
                "of spherical colloidal particles', J. Colloid Interface Sci. 168, 269-271 (1994), "
                "doi:10.1006/jcis.1994.1419",
    "claims": [
        {"wording": "simple approximate formula for Henry's function f(ka) with relative errors of less than 1%",
         "source": "Taylor and Francis encyclopedia chapter 'Henry's formula' (search snippet only; UNVERIFIED)",
         "claimed_error": 0.01},
        {"wording": "MEASURED in our earlier survey: about 0.96%", "source": "Nullius breakthrough-path survey "
         "(a sampled measurement, not a proof)"}],
    "original_wording": "NOT FOUND: the 1994 paper and its abstract could not be read.",
    "stated_range": "all ka from 0 to infinity",
    "proven_range": f"ka in (0, infinity): [{HD:g}, {HR:g}] by the box prover, the ends by lemmas",
    **two_sided(oh, oh_small, oh_large),
    "lemmas": [{"range": f"0 < ka <= {HD:g}", "bound": oh_small,
                "statement": "E_n' = -E_(n-1) and 0 <= E_(n-1) <= 1/(n-2) give E_n in [1/(n-1) - x/(n-2), 1/(n-1)], "
                             "so F is in [1 - e^d (1/3 + 2d/3), 2/3 + d]; Ohshima's value is between its limits at 0 "
                             "and d (nullius.published2b.henry_small_lemma)"},
               {"range": f"ka >= {HR:g}", "bound": oh_large,
                "statement": "1/(x + n) < e^x E_n(x) <= 1/(x + n - 1) (DLMF 8.19.21) bounds F; both sides evaluated "
                             "in ball arithmetic over s = 1/x in [0, 1/R] in 2000 pieces, with exp(-x) in [0, e^-R] "
                             "(nullius.published2b.henry_large_lemma)"},
               {"range": "all boxes", "statement": "G_n(x) = e^x E_n(x) is decreasing, enclosed by its end values on a "
                "wide ball; G_n' = G_n - G_(n-1)"}],
    "runs": [oh],
    "verdicts": [{"claim": "relative errors of less than 1% (as quoted)", "verdict": "claim holds",
                  "why": f"proven between {pct(oh['error_at_least'])} and {pct(oh['bound'])}, worst at ka = "
                         f"{oh['witness']['x']:.4f}"}],
    "verdict": "the quoted 1% holds (original wording not found)",
})

# ====================================================================== 4. LMTD
log("LMTD: Paterson, Underwood, Chen")
TAU = 1e-6
lmtd_lem = Q.lmtd_small_lemma(TAU)
L = {}
for name, f in (("paterson", Q.paterson), ("underwood", Q.underwood), ("chen", Q.chen),
                ("underwood_chen", Q.power_mean("0.3275"))):
    for R in (10, 27, 100):
        r = run(f"{name}, ratio 1-{R}", Q.lmtd_exact, f, {"t": (TAU, Q.t_of_r(R))}, ["t"])
        e = two_sided(r, lmtd_lem[name])
        e["witness_point"] = {"ratio dT1/dT2": math.exp(2 * r["witness"]["t"])}
        L[(name, R)] = (e, r)


def lrow(name):
    return {f"ratio up to {R}": L[(name, R)][0] for R in (10, 27, 100)}


LMTD_LEMMAS = [
    {"range": f"1 <= ratio <= exp(2e-6) (t <= {TAU:g})", "bound": lmtd_lem,
     "statement": "with t = ln(ratio)/2 and everything divided by the geometric mean: exact sinh(t)/t, Paterson "
                  "2/3 + cosh(t)/3, Underwood cosh(t/3)^3, Chen cosh(t)^(1/3); each is increasing in t and 1 at t = 0, "
                  "so the ratio lies in [1/E(tau), A(tau)] (nullius.published2b.lmtd_small_lemma). The ratio 1/r gives "
                  "the same t up to sign, and every expression is even in t."},
    {"range": "all ratios (worst over all)",
     "statement": "Paterson/exact >= (t cosh t/3)/sinh t >= t/3 and Underwood/exact >= (e^t/8)/(e^t/(2t)) = t/4: both "
                  "errors grow without bound. Chen/exact = t cosh(t)^(1/3)/sinh t tends to 0, and is positive: its "
                  "error is above -100% everywhere and approaches -100%, so its worst error over all ratios is 100% "
                  "(a supremum, never reached)."}]
out["formulas"].append({
    "id": "lmtd-approximations",
    "formula": "Paterson 1984: (2/3) sqrt(dT1 dT2) + (1/3)(dT1 + dT2)/2; Underwood 1970: [(dT1^(1/3) + dT2^(1/3))/2]^3; "
               "Chen 1987: [dT1 dT2 (dT1 + dT2)/2]^(1/3); Chen's 'Underwood-Chen': [(dT1^0.3275 + dT2^0.3275)/2]^(1/0.3275)",
    "exact": "LMTD = (dT1 - dT2)/ln(dT1/dT2)",
    "citation": "A. J. V. Underwood, Chemical Engineering, 15 June 1970, p. 192; W. M. Paterson, Chem. Eng. Sci. 39, "
                "1635-1636 (1984); J. J. J. Chen, Chem. Eng. Sci. 42, 2488-2489 (1987)",
    "claims": [
        {"wording": "Underwood (1970) pointed out that this approximation is accurate to about 1% even when the ratio "
                    "dT1/dT2 is as large as 27.", "source": "Fraser et al., 'A systematic comparison of stagewise/interval-based "
         "superstructure approaches ...', Chem. Eng. Trans. 52 (2016), doi:10.3303/CET1652133 (the review read in the "
         "original; Underwood not read)",
         "claimed_error": 0.01, "ratio_max": 27},
        {"wording": "Paterson indicated that the accuracy of this approximation was within 1% for a ratio of dT1/dT2 "
                    "equal to 10", "source": "Fraser et al. 2016 (Paterson not read)", "claimed_error": 0.01,
         "ratio_max": 10},
        {"wording": "Chen did not calculate accuracies for these two methods", "source": "Fraser et al. 2016"}],
    "original_wording": "NOT FOUND: none of the three originals could be read; all claims as reported by Fraser et "
                        "al. 2016.",
    "stated_range": "ratio dT1/dT2 from 1 to 10 (Paterson) or to 27 (Underwood); 1.5 to 10 compared by Chen",
    "proven_range": "ratios 1 to 10, 27 and 100 (and their inverses)",
    "results": {"Paterson": lrow("paterson"), "Underwood": lrow("underwood"), "Chen": lrow("chen"),
                "Underwood-Chen (p = 0.3275)": lrow("underwood_chen")},
    "worst_over_all_ratios": {"Paterson": "unbounded", "Underwood": "unbounded",
                              "Chen": "100% (supremum, approached as the ratio grows, never reached)",
                              "Underwood-Chen": "unbounded (Underwood/exact grows like t; the same holds for any "
                                                "power mean with p > 0)"},
    "lemmas": LMTD_LEMMAS,
    "runs": [L[k][1] for k in L],
    "verdicts": [
        {"claim": "Underwood: accurate to about 1% for ratios up to 27", "verdict": "claim holds only to rounding",
         "why": f"proven between {L[('underwood', 27)][0]['witness_lower_bound_pct']} and "
                f"{L[('underwood', 27)][0]['proven_upper_bound_pct']}, worst at the ratio 27: 'about 1%' at one "
                "significant figure"},
        {"claim": "Paterson: within 1% for ratios up to 10", "verdict": "claim holds",
         "why": f"proven between {L[('paterson', 10)][0]['witness_lower_bound_pct']} and "
                f"{L[('paterson', 10)][0]['proven_upper_bound_pct']}, worst at the ratio 10"},
        {"claim": "Chen: no accuracy claimed", "verdict": "no error claimed: proven errors supplied",
         "why": f"ratio up to 10: {L[('chen', 10)][0]['witness_lower_bound_pct']} to "
                f"{L[('chen', 10)][0]['proven_upper_bound_pct']}; to 27: {L[('chen', 27)][0]['proven_upper_bound_pct']}; "
                f"to 100: {L[('chen', 100)][0]['proven_upper_bound_pct']}"}],
    "verdict": "Paterson's 1% holds; Underwood's 'about 1%' holds only to rounding (claims as reported second-hand)",
})

# Last stage: the one labelling rule. Every entry gets its structured fields, its label and its verdict sentences from
# its own stored numbers (earlier_audits.finish, which uses audit_rule.py); the verdict words typed above are the
# first run's and are replaced here, so a re-run writes the same labels as the published file.
import sys  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import earlier_audits  # noqa: E402
earlier_audits.finish(out, HERE / "results.json")
log("wrote", HERE / "results.json")
