# Proven two-sided error bounds for four published approximations, on their authors' (or textbooks') stated ranges.
# Run, after pip install of nullius: python prove_published.py   (writes results.json beside this file)
# Every "bound" is PROVEN (Arb ball arithmetic, nullius.certify.prove_ratio); every "error_at_least" is PROVEN at its
# witness point. The search that finds the witness is a measurement, but the value at the witness is not.
import json
import sys
import time
from pathlib import Path

from flint import ctx

from nullius import certify as C
from nullius import published as P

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


def pct(x):
    return f"{100 * x:.4g}%"


def pct_down(x, d=4):
    """A proven LOWER bound as a percentage, rounded DOWN to d significant figures: the printed figure is never
    above what was proven."""
    from decimal import Decimal, ROUND_FLOOR
    v = Decimal(repr(float(x))) * 100
    if v == 0:
        return "0%"
    q = Decimal(1).scaleb(v.adjusted() - d + 1)
    return format(v.quantize(q, rounding=ROUND_FLOOR).normalize(), "f") + "%"


out = {"_about": "Proven two-sided error bounds of published approximations against exact definitions, "
       "10 December 2026. 'proven_upper_bound': |approx/exact - 1| is at most this everywhere in the stated range "
       "(a theorem: Arb ball arithmetic with the mean-value form and bisection, nullius.certify.prove_ratio, plus "
       "the named lemmas for the parts of a range that run to 0 or infinity). 'witness_lower_bound': at 'witness_point' "
       "the error is proven to be at least this. Relative error means approx/exact - 1.",
       "method": {"prover": "nullius.certify.prove_ratio / certify_ratio (python-flint 0.9.0, Arb), 128-bit balls",
                  "exact_references": "nullius.published", "script": "docs/findings/published-claims/prove_published.py (re-runs every proof, about 5 minutes)"},
       "formulas": []}

# ------------------------------------------------------------------ 1. Olivero-Longbothum Voigt width
log("Voigt / Olivero-Longbothum")
v_small = run("q in [0, 0.05]", P.voigt_width, P.olivero_longbothum, {"q": (0, 0.05)})
v_main = run("q in [0.05, 1e4]", P.voigt_width, P.olivero_longbothum, {"q": (0.05, 1e4)}, ["q"])
v_tail = P.voigt_lorentz_tail(1e4)
log(f"  q >= 1e4 (lemma): error <= {v_tail:.4g}")
vb = max(v_small["bound"], v_main["bound"], v_tail)
w = max((v_small, v_main), key=lambda r: r["error_at_least"])
out["formulas"].append({
    "id": "voigt-olivero-longbothum",
    "formula": "f_V ~ 0.5346 f_L + sqrt(0.2166 f_L^2 + f_G^2)",
    "exact": "Full width at half maximum of the Voigt profile: 2 u*, u* the root of Re w(u + i a) = Re w(i a)/2, "
             "w the Faddeeva function, a = sqrt(ln 2) f_L/f_G (in units where the Gaussian width is 2 sqrt(ln 2))",
    "citation": "J. J. Olivero and R. L. Longbothum, 'Empirical fits to the Voigt line width: A brief review', JQSRT 17(2), "
                "233-236 (1977), doi:10.1016/0022-4073(77)90161-3",
    "claims": [
        {"wording": "A better approximation with an accuracy of 0.02% is given by Olivero and Longbothum (originally found by Kielkopf)",
         "source": "Wikipedia, 'Voigt profile' (secondary, attributing the claim to the 1977 paper)", "claimed_error": 2e-4},
        {"wording": "its estimation error is less than 0.01%",
         "source": "Wang, Zhou, Zhao, Wang, Liu and Dai, 'Super-Accuracy Calculation for the Half Width of a Voigt Profile', "
                   "Mathematics 10(2), 210 (2022), doi:10.3390/math10020210 (their own Table measures 2.37e-4)",
         "claimed_error": 1e-4},
        {"wording": "It has an accuracy of about 0.01 per cent.",
         "source": "Pereira, Loureiro and Lino da Silva, shock-tube paper, arXiv:2308.05164 (2023)", "claimed_error": 1e-4}],
    "original_wording": "NOT FOUND: the 1977 paper is paywalled and no abstract is indexed. An unverified lead (a code "
                        "comment, not a publication) says the paper calls this formula 'accurate to about 0.02 %'.",
    "stated_range": "all ratios f_L/f_G from 0 (pure Gaussian) to infinity (pure Lorentzian); no narrower range is stated",
    "proven_range": "f_L/f_G in [0, infinity): [0, 0.05] and [0.05, 1e4] by the box prover, [1e4, infinity) by a lemma",
    "proven_upper_bound": vb, "proven_upper_bound_pct": pct(vb),
    "witness_lower_bound": w["error_at_least"], "witness_lower_bound_pct": pct_down(w["error_at_least"]),
    "witness_point": {"f_L/f_G": w["witness"]["q"]},
    "lemmas": [{"range": "f_L/f_G >= 1e4", "bound": v_tail,
                "statement": "From |w(z) - i/(sqrt(pi) z)| <= 1/(2 sqrt(pi) |z|^2 Im z), the half width lies within "
                             "a factor 1 +- 2/a^2 of the Lorentz half width; the formula's bracket lies between "
                             "0.5346 + sqrt(0.2166) and its value at 1e4 (nullius.published.voigt_lorentz_tail)."}],
    "runs": [v_small, v_main],
    "verdicts": [
        {"claim": "0.02% (Wikipedia, attributed to the paper)", "verdict": "claim holds only to rounding",
         "why": f"the largest error is proven to lie between {pct(w['error_at_least'])} and {pct(vb)}: above 0.02%, "
                "but it rounds to 0.02% at one significant figure"},
        {"claim": "less than 0.01% (Wang et al. 2022)", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(w['error_at_least'])} at f_L/f_G = {w['witness']['q']:.4f}, 2.4 times the claim"},
        {"claim": "about 0.01 per cent (Pereira et al. 2023)", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(w['error_at_least'])}"}],
    "verdict": "original wording not found",
})

# ------------------------------------------------------------------ 2. Cooper-Jacob
log("Cooper-Jacob")
DELTA = 1e-30
cj_tail = P.cooper_jacob_tail(DELTA)
rows = []
for U in (0.01, 0.02, 0.05, 0.1):
    r = run(f"u in ({DELTA:g}, {U}] (printed 0.5772)", P.theis_w, P.cooper_jacob, {"u": (DELTA, U)}, ["u"])
    g = run(f"u in ({DELTA:g}, {U}] (Euler's constant exactly)", P.theis_w, P.cooper_jacob_exact_gamma,
            {"u": (DELTA, U)}, ["u"])
    rows.append({"u_max": U, "proven_upper_bound": max(r["bound"], cj_tail), "proven_upper_bound_pct": pct(r["bound"]),
                 "witness_lower_bound": r["error_at_least"], "witness_lower_bound_pct": pct_down(r["error_at_least"]),
                 "witness_point": {"u": r["witness"]["u"]},
                 "with_exact_euler_constant": {"bound": g["bound"], "error_at_least": g["error_at_least"],
                                               "witness": g["witness"]},
                 "runs": [r, g]})
row = {x["u_max"]: x for x in rows}
out["formulas"].append({
    "id": "cooper-jacob",
    "formula": "W(u) ~ -0.5772 - ln u (the drawdown s = Q W(u)/(4 pi T) with this W)",
    "exact": "Theis well function W(u) = E1(u) = integral_u^oo exp(-t)/t dt",
    "citation": "H. H. Cooper and C. E. Jacob, 'A generalized graphical method for evaluating formation constants and "
                "summarizing well-field history', Trans. AGU 27(4), 526-534 (1946), doi:10.1029/TR027i004p00526",
    "claims": [
        {"wording": "So for small values of u (u < 0.01), the drawdown can be approximated by...",
         "source": "Kruseman and de Ridder, Analysis and Evaluation of Pumping Test Data, 2nd ed., ILRI Publication 47 "
                   "(1994), section 3.2.2, p. 67", "u_max": 0.01},
        {"wording": "For a five or even ten times higher value (u < 0.05 and u < 0.10), the error introduced in the "
                    "result is less than 2 and 5%, respectively.",
         "source": "Kruseman and de Ridder (1994), section 3.2.2, p. 67", "u_max": [0.05, 0.1], "claimed_error": [0.02, 0.05]},
        {"wording": "only the first two terms need be used for values of u less than about .01",
         "source": "Lohman, USGS Ground Water Note 33 (1957), attributing to Jacob and to Cooper and Jacob", "u_max": 0.01},
        {"wording": "When t becomes sufficiently large that u is equal to or less than 0.02, the value of W(u) can be "
                    "approximated by the first and second terms", "source": "Lang, USGS Water-Supply Paper 1545-B",
         "u_max": 0.02},
        {"wording": "u must be small (u < 0.05) for the approximation to be accurate.",
         "source": "USGS Water-Resources Investigations Report 95-4012", "u_max": 0.05}],
    "original_wording": "NOT FOUND: the 1946 paper's threshold and any error figure could not be read (paywalled; the "
                        "USGS record has the abstract only, which states no threshold).",
    "stated_range": "0 < u <= 0.01, 0.02, 0.05 or 0.1 depending on the source",
    "error_meaning": "relative error of W(u), which is also the relative error of the computed drawdown. Kruseman and "
                     "de Ridder's 'error introduced in the result' is read this way; if they meant the error in a "
                     "fitted transmissivity, this table does not test that.",
    "table": [{k: v for k, v in x.items() if k != "runs"} for x in rows],
    "lemmas": [{"range": f"0 < u <= {DELTA:g}", "bound": cj_tail,
                "statement": "error = -Ein(u)/E1(u), 0 <= Ein(u) <= u, E1 decreasing: at most delta/E1(delta) "
                             "(nullius.published.cooper_jacob_tail); the box prover covers the rest"}],
    "monotone_note": "Every proven bound sits just above the value at the range's upper end, and every witness is "
                     "that end: the error grows with u.",
    "verdicts": [
        {"claim": "u < 0.05: error less than 2% (Kruseman and de Ridder)", "verdict": "claim holds only to rounding",
         "why": f"the error approaches {pct(row[0.05]['witness_lower_bound'])} as u nears 0.05 (proven between "
                f"{pct(row[0.05]['witness_lower_bound'])} and {pct(row[0.05]['proven_upper_bound'])}): above 2% by "
                "a few thousandths of a percentage point"},
        {"claim": "u < 0.10: error less than 5% (Kruseman and de Ridder)", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(row[0.1]['witness_lower_bound'])} at u = 0.1 (the error exceeds 5% from about "
                "u = 0.095; measured, not proven)"},
        {"claim": "thresholds u < 0.01 / 0.02 / 0.05 with no error stated (Lohman, Lang, USGS 95-4012, Kruseman and "
                  "de Ridder)", "verdict": "no error claimed: proven errors supplied",
         "why": ", ".join(f"u <= {x['u_max']}: {x['witness_lower_bound_pct']} to {x['proven_upper_bound_pct']}"
                          for x in rows)}],
    "verdict": "original wording not found",
})

# ------------------------------------------------------------------ 3. one-term rule, plane wall
log("Plane wall one-term rule")
BOX = {"Bi": (0.01, 100), "Fo": (0.2, 10)}
centre = run("centre, Bi 0.01-100, Fo 0.2-10", None, None, BOX, ["Bi"], P.wall_one_term_error(0))
surface = run("surface, Bi 0.01-100, Fo 0.2-10", None, None, BOX, ["Bi"], P.wall_one_term_error(1))
t_c, t_s = P.wall_tail_bound(10, 0), P.wall_tail_bound(10, 1)

# the smallest Fo (to 3 decimals) from which the surface error is proven within 2%
def surface_at(Fo):
    return C.worst_point(None, None, {"Bi": (0.01, 100), "Fo": (Fo, Fo)}, log=["Bi"], error=P.wall_one_term_error(1))
lo_f, hi_f = 0.2, 0.3
for _ in range(14):
    mid = (lo_f + hi_f) / 2
    lo_f, hi_f = (mid, hi_f) if surface_at(mid)[1] > 0.02 else (lo_f, mid)
F2 = round(hi_f + 0.0005, 3)
thr = C.prove_ratio(None, None, 0.02, {"Bi": (0.01, 100), "Fo": (F2, 10)}, log=["Bi"], error=P.wall_one_term_error(1))
below_pt, below = surface_at(round(F2 - 0.001, 3))
log(f"  surface within 2% for Fo >= {F2}: proven={thr['proven']}; at Fo = {F2 - 0.001:.3f}: >= {below:.6g} at {below_pt}")
# Lienhard's sharper statement for the slab: error < 0.1% for Fo >= 0.43
lien = {x: run(f"Lienhard check, {'centre' if x == 0 else 'surface'}, Fo 0.43-10", None, None,
               {"Bi": (0.01, 100), "Fo": (0.43, 10)}, ["Bi"], P.wall_one_term_error(x)) for x in (0, 1)}
# the other reading of "error": theta_1 - theta, a difference of dimensionless temperatures (a fraction of the
# initial temperature difference) rather than a relative error
absr = {x: run(f"absolute reading, {'centre' if x == 0 else 'surface'}, Fo 0.2-10", None, None, BOX, ["Bi"],
               P.wall_one_term_abs_error(x)) for x in (0, 1)}
lien_abs = {x: run(f"Lienhard check, absolute reading, {'centre' if x == 0 else 'surface'}, Fo 0.43-10", None, None,
                   {"Bi": (0.01, 100), "Fo": (0.43, 10)}, ["Bi"], P.wall_one_term_abs_error(x)) for x in (0, 1)}
out["formulas"].append({
    "id": "heisler-one-term-plane-wall",
    "formula": "theta ~ C1 exp(-zeta1^2 Fo) cos(zeta1 x/L), the first term of the series (Heisler charts)",
    "exact": "theta = sum_n C_n exp(-zeta_n^2 Fo) cos(zeta_n x/L), zeta_n tan zeta_n = Bi, C_n = 4 sin zeta_n/(2 zeta_n "
             "+ sin 2 zeta_n): plane wall of half-thickness L, convection at both faces",
    "citation": "Y. A. Cengel (and A. J. Ghajar), Heat and Mass Transfer, chapter 4 'Transient heat conduction'; "
                "F. P. Incropera et al., Fundamentals of Heat and Mass Transfer, 6th ed. (2006), section 5.5.2; "
                "J. H. Lienhard IV and V, A Heat Transfer Textbook, v6.00, section 5.5",
    "claims": [
        {"wording": "for tau > 0.2, keeping the first term and neglecting all the remaining terms in the series results "
                    "in an error under 2 percent.",
         "source": "Cengel, Heat and Mass Transfer, ch. 4: seen only in course slides and scans based on the book, not "
                   "in the book itself", "claimed_error": 0.02},
        {"wording": "It can be shown (Problem 5.34) that for values of Fo > 0.2, the infinite series solution, Equation "
                    "5.39a, can be approximated by the first term of the series.",
         "source": "Incropera et al., 6th ed., section 5.5.2 (seen); no percentage is stated, and the text applies it "
                   "at any location"},
        {"wording": "The one-term solution's error in Theta is less than 0.1% for a sphere with Fo >= 0.28 and for a "
                    "slab with Fo >= 0.43.",
         "source": "Lienhard, A Heat Transfer Textbook v6.00, section 5.5, p. 216 (seen)", "claimed_error": 0.001}],
    "original_wording": "Cengel's '2 percent' wording seen only second-hand; Heisler 1947 (Trans. ASME 69, 227-236) not "
                        "found to state a 0.2 cut-off or a 2% figure.",
    "stated_range": "Fo > 0.2; Bi 0.01 to 100 (the range of Incropera's Table 5.1 and Lienhard's Table 5.2; both also "
                    "list Bi = infinity, which is not covered here)",
    "proven_range": "Bi in [0.01, 100], Fo in [0.2, 10] by the box prover; Fo >= 10 by a lemma (error below 1e-29)",
    "positions": {
        "centre (x = 0)": {"proven_upper_bound": centre["bound"], "proven_upper_bound_pct": pct(centre["bound"]),
                           "witness_lower_bound": centre["error_at_least"],
                           "witness_lower_bound_pct": pct_down(centre["error_at_least"]), "witness_point": centre["witness"]},
        "surface (x = L)": {"proven_upper_bound": surface["bound"], "proven_upper_bound_pct": pct(surface["bound"]),
                            "witness_lower_bound": surface["error_at_least"],
                            "witness_lower_bound_pct": pct_down(surface["error_at_least"]),
                            "witness_point": surface["witness"]}},
    "lemmas": [{"range": "Fo >= 10", "bound": {"centre": t_c, "surface": t_s},
                "statement": "|R/theta_1| <= s/(1 - s)/(C_1 cos zeta_1 x), s = exp(-3 pi^2 Fo/4), C_1 >= 1 "
                             "(nullius.published.wall_tail_bound)"},
               {"range": "all boxes", "statement": "eight eigenvalues each enclosed by interval Newton in its branch; "
                "the rest of the series and its derivatives bounded by K 2 N^2 q^N/(1 - q)^3 "
                "(nullius.published._rest)"}],
    "surface_threshold": {"statement": f"at the surface the one-term error is proven within 2% for every Fo >= {F2} "
                                       f"(Bi 0.01 to 100), and proven above 2% at Fo = {F2 - 0.001:.3f}",
                          "Fo_from": F2, "proven": thr["proven"], "below": {"Fo": round(F2 - 0.001, 3),
                          "error_at_least": below, "witness": below_pt}},
    "error_meaning": "relative error theta_1/theta - 1 (the usual meaning of 'percent error'); also proven for the "
                     "other possible reading, the difference theta_1 - theta as a fraction of the initial temperature "
                     "difference ('absolute reading')",
    "absolute_reading": {x: {"proven_upper_bound": absr[k]["bound"], "witness_lower_bound": absr[k]["error_at_least"],
                             "witness_point": absr[k]["witness"]} for k, x in ((0, "centre"), (1, "surface"))},
    "lienhard_check": {x: {"proven_upper_bound": lien[k]["bound"], "witness_lower_bound": lien[k]["error_at_least"],
                           "witness_point": lien[k]["witness"],
                           "absolute_reading": {"proven_upper_bound": lien_abs[k]["bound"],
                                                "witness_lower_bound": lien_abs[k]["error_at_least"],
                                                "witness_point": lien_abs[k]["witness"]}}
                       for k, x in ((0, "centre"), (1, "surface"))},
    "runs": [centre, surface, thr, lien[0], lien[1], absr[0], absr[1], lien_abs[0], lien_abs[1]],
    "verdicts": [
        {"claim": "under 2 percent for Fo > 0.2 (Cengel), at the centre", "verdict": "claim holds",
         "why": f"proven at most {pct(centre['bound'])} over Bi 0.01-100 and all Fo >= 0.2 (largest "
                f"{pct(centre['error_at_least'])} at Bi = {centre['witness']['Bi']:.3f}, Fo = 0.2)"},
        {"claim": "under 2 percent for Fo > 0.2 (Cengel), at the surface, as a relative error",
         "verdict": "claim too optimistic",
         "why": f"proven at least {pct(surface['error_at_least'])} at Bi = {surface['witness']['Bi']:.3f}, Fo = 0.2; "
                f"within 2% only from Fo = {F2}"},
        {"claim": "under 2 percent for Fo > 0.2 (Cengel), read as an absolute error of the dimensionless temperature",
         "verdict": "claim holds",
         "why": f"centre at most {pct(absr[0]['bound'])}, surface at most {pct(absr[1]['bound'])}"},
        {"claim": "less than 0.1% for a slab with Fo >= 0.43 (Lienhard), as a relative error",
         "verdict": "claim holds" if max(lien[0]["bound"], lien[1]["bound"]) <= 0.001 else "claim too optimistic",
         "why": f"centre between {pct(lien[0]['error_at_least'])} and {pct(lien[0]['bound'])}, surface between "
                f"{pct(lien[1]['error_at_least'])} and {pct(lien[1]['bound'])} (Bi 0.01-100)"},
        {"claim": "less than 0.1% for a slab with Fo >= 0.43 (Lienhard), as an absolute error of Theta",
         "verdict": "claim holds" if max(lien_abs[0]["bound"], lien_abs[1]["bound"]) <= 0.001 else "claim too optimistic",
         "why": f"centre at most {pct(lien_abs[0]['bound'])} (worst near Bi = 1, as Lienhard notes), surface at most "
                f"{pct(lien_abs[1]['bound'])}"}],
    "verdict": "original wording not found (Cengel seen second-hand). Read as a relative error (the usual reading): "
               "holds at the centre, too optimistic at the surface. Read as an absolute error of the dimensionless "
               "temperature: holds everywhere.",
})

# ------------------------------------------------------------------ 4. Swamee-Jain and Haaland
log("Colebrook: Swamee-Jain and Haaland")
SJ_A = {"Re": (5e3, 1e8), "r": (1e-6, 1e-2)}
SJ_B = {"Re": (5e3, 1e8), "r": (1e-6, 5e-2)}
HA = {"Re": (4e3, 1e8), "r": (1e-6, 5e-2)}
sjA = run("Swamee-Jain, Re 5e3-1e8, r 1e-6-1e-2", P.colebrook, P.swamee_jain, SJ_A, ["Re", "r"])
sjB = run("Swamee-Jain, Re 5e3-1e8, r 1e-6-0.05", P.colebrook, P.swamee_jain, SJ_B, ["Re", "r"])
sjA_ln = run("Swamee-Jain 1.325/ln^2 form, r 1e-6-1e-2", P.colebrook, P.swamee_jain_ln, SJ_A, ["Re", "r"])
sjB_ln = run("Swamee-Jain 1.325/ln^2 form, r 1e-6-0.05", P.colebrook, P.swamee_jain_ln, SJ_B, ["Re", "r"])
ha = run("Haaland, Re 4e3-1e8, r 1e-6-0.05", P.colebrook, P.haaland, HA, ["Re", "r"])


def entry(r):
    return {"proven_upper_bound": r["bound"], "proven_upper_bound_pct": pct(r["bound"]),
            "witness_lower_bound": r["error_at_least"], "witness_lower_bound_pct": pct_down(r["error_at_least"]),
            "witness_point": r["witness"]}


out["formulas"].append({
    "id": "colebrook-swamee-jain",
    "formula": "f = 0.25/[log10(r/3.7 + 5.74/Re^0.9)]^2 (equivalently 1.325/[ln(...)]^2 with 1.325 rounded), r = e/D",
    "exact": "Colebrook-White: 1/sqrt(f) = -2 log10(r/3.7 + 2.51/(Re sqrt f)), solved exactly with the Wright omega "
             "function: 1/sqrt(f) = -(2/ln 10) ln(c omega(a/c - ln c)), a = r/3.7, c = 2 (2.51/Re)/ln 10",
    "citation": "P. K. Swamee and A. K. Jain, 'Explicit equations for pipe-flow problems', J. Hydraulics Division ASCE "
                "102(HY5), 657-664 (1976), doi:10.1061/JYCEAJ.0004542",
    "claims": [
        {"wording": "within 1% (commonly quoted; no checkable source found)", "source": "unverified", "claimed_error": 0.01},
        {"wording": "accurate to 2% compared to iterative solutions using the Colebrook equation",
         "source": "Cimbala, Penn State lecture notes (secondary)", "claimed_error": 0.02},
        {"wording": "range 5000 <= Re <= 10^8, 0.000001 <= e/D <= 0.05",
         "source": "Wikipedia 'Darcy friction factor formulae'; Genic et al., FME Transactions 39(2), 67-71 (2011), "
                   "Table 1 (secondary)"}],
    "original_wording": "NOT FOUND: the 1976 paper (ASCE) could not be read; neither its printed form (1.325 with ln, "
                        "or 0.25 with log10), its range, nor its accuracy statement was seen. Both printed forms and "
                        "both quoted roughness ranges are proven here.",
    "stated_range": "Re 5e3 to 1e8; e/D 1e-6 to 1e-2 (as in the breakthrough plan) or to 0.05 (Wikipedia, Genic 2011)",
    "results": {"0.25/log10^2, e/D <= 1e-2": entry(sjA), "0.25/log10^2, e/D <= 0.05": entry(sjB),
                "1.325/ln^2, e/D <= 1e-2": entry(sjA_ln), "1.325/ln^2, e/D <= 0.05": entry(sjB_ln)},
    "proven_upper_bound": sjA["bound"], "witness_lower_bound": sjA["error_at_least"], "witness_point": sjA["witness"],
    "runs": [sjA, sjB, sjA_ln, sjB_ln],
    "verdicts": [
        {"claim": "within 1% (unverified attribution)", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(sjA['error_at_least'])} at Re = 5000, e/D = 0.01 on the narrower range"},
        {"claim": "accurate to 2% (Cimbala)", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(sjA['error_at_least'])} (e/D <= 1e-2) and {pct(sjB['error_at_least'])} (e/D <= 0.05)"}],
    "verdict": "original wording not found",
})
out["formulas"].append({
    "id": "colebrook-haaland",
    "formula": "1/sqrt(f) = -1.8 log10[(r/3.7)^1.11 + 6.9/Re]",
    "exact": "Colebrook-White, as above (Wright omega closed form)",
    "citation": "S. E. Haaland, 'Simple and explicit formulas for the friction factor in turbulent pipe flow', "
                "J. Fluids Eng. 105(1), 89-90 (1983), doi:10.1115/1.3240948",
    "claims": [
        {"wording": "Explicit, but accurate formulas for the friction factor are given as a substitute for the more "
                    "inconvenient implicit formulas...", "source": "Haaland 1983, abstract (seen; no number in it)"},
        {"wording": "introduces relative error up to 1.5% (Haaland 1983, Wood and Haaland 1983)",
         "source": "Praks and Brkic, arXiv:1807.04655 (secondary)", "claimed_error": 0.015},
        {"wording": "range Re 4000 to 10^8, e/D 0.000001 to 0.05", "source": "Genic et al. 2011, Table 1 (secondary)"}],
    "original_wording": "NOT FOUND in the body of the paper (the abstract, seen, gives no figure).",
    "stated_range": "Re 4e3 to 1e8, e/D 1e-6 to 0.05 (as attributed by Genic et al. 2011)",
    "proven_upper_bound": ha["bound"], "proven_upper_bound_pct": pct(ha["bound"]),
    "witness_lower_bound": ha["error_at_least"], "witness_lower_bound_pct": pct_down(ha["error_at_least"]),
    "witness_point": ha["witness"], "runs": [ha],
    "verdicts": [{"claim": "up to 1.5% (Praks and Brkic, citing Haaland and Wood-Haaland 1983)", "verdict": "claim holds",
                  "why": f"proven at most {pct(ha['bound'])}, and at least {pct(ha['error_at_least'])} at "
                         f"Re = {ha['witness']['Re']:.0f}, e/D = {ha['witness']['r']:.3g}"}],
    "verdict": "original wording not found; the attributed 1.5% holds",
})

# Last stage: the one labelling rule. Every entry gets its structured fields, its label and its verdict sentences from
# its own stored numbers (earlier_audits.finish, which uses audit_rule.py); the verdict words typed above are the
# first run's and are replaced here, so a re-run writes the same labels as the published file.
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
import earlier_audits  # noqa: E402
earlier_audits.finish(out, HERE / "results.json")
log("wrote", HERE / "results.json")
