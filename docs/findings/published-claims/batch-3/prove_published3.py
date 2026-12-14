# Proven two-sided error bounds and certified constants for a third batch of published formulas (batch 3).
# Run with the Nullius environment:  ~/code/nullius/.venv/bin/python prove_published3.py  (writes results.json
# beside this file; prints a log).
# Every "bound" is PROVEN (Arb ball arithmetic: nullius.certify.prove_ratio, plus the written lemmas in
# nullius.published3 for the parts of a range that run to an end); every "error_at_least" is PROVEN at its witness
# point. The search that finds the witness is a measurement, but the value at the witness is not. Figures labelled
# MEASURED (from the literature or from a plain floating-point grid) are never used as proofs.
import json
import sys
import time
from pathlib import Path

from flint import acb, arb, ctx

from nullius import certify as C
from nullius import published3 as Q

HERE = Path(__file__).resolve().parent
ctx.prec = 128
log = lambda *a: print(*a, flush=True)
ONLY = set(sys.argv[1:])            # e.g. "peters wlc": run only these sections (others are kept from results.json)


def run(label, exact, approx, box, logs=(), seconds=1800, **kw):
    t = time.time()
    r = C.certify_ratio(exact, approx, box, log=logs, seconds=seconds, **kw)
    r["label"], r["wall_seconds"] = label, round(time.time() - t, 1)
    log(f"  {label}: proven={r['proven']} bound={r.get('bound')} at_least={r['error_at_least']:.6g} "
        f"witness={r['witness']} ({r['wall_seconds']} s)")
    if not r["proven"]:
        raise SystemExit(f"not proven: {label}: {r.get('reason')}")
    return r


def cover(label, exact, approx, bound, box, logs=(), seconds=3600, **kw):
    """A plain proof that |error| <= bound on a box (no witness search): used where the error is far below the
    whole-range bound, so a coarse proof is enough."""
    t = time.time()
    r = C.prove_ratio(exact, approx, bound, box, log=logs, seconds=seconds, **kw)
    r["label"], r["wall_seconds"] = label, round(time.time() - t, 1)
    log(f"  {label}: proven={r['proven']} bound={bound} boxes={r.get('boxes')} ({r['wall_seconds']} s)")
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


def two_sided(r, *lemmas, extra=()):
    B = max([r["bound"], *lemmas, *[e["bound"] for e in extra]])
    return {"proven_upper_bound": B, "proven_upper_bound_pct": pct(B), "witness_lower_bound": r["error_at_least"],
            "witness_lower_bound_pct": pct_down(r["error_at_least"]), "witness_point": r["witness"],
            "box_bound": r["bound"], "lemma_bounds": list(lemmas)}


old = json.loads((HERE / "results.json").read_text()) if (HERE / "results.json").exists() else {}
old_by_id = {f["id"]: f for f in old.get("formulas", [])}
want = lambda sec: not ONLY or sec in ONLY

out = {"_about": "Proven two-sided error bounds of published approximations against exact definitions, and certified "
       "digits of published constants (batch 3), 11 December 2026. 'proven_upper_bound': |approx/exact - 1| is at "
       "most this everywhere in the stated range (a theorem: Arb ball arithmetic with the mean-value form and "
       "bisection, nullius.certify.prove_ratio, plus the named lemmas for the parts of a range that run to an end). "
       "'witness_lower_bound': at 'witness_point' the error is proven to be at least this. Relative error means "
       "approx/exact - 1. For constants, 'enclosure' is a proven interval. MEASURED figures quoted from the "
       "literature are labelled as measured and are never used as proofs.",
       "method": {"prover": "nullius.certify.prove_ratio / certify_ratio (python-flint 0.9.0, Arb), 128-bit balls",
                  "exact_references": "nullius.published3",
                  "script": "docs/findings/published-claims/batch-3/prove_published3.py"},
       "formulas": []}


def keep(fid):
    if fid in old_by_id:
        out["formulas"].append(old_by_id[fid])
        log(f"  (kept from the last run: {fid})")


def e0_of(w):
    return {"e0": 1 - w["y"], "1-e0": w["y"]}


# ====================================================================== 1. Peters inspiral time
PETERS_IDS = ["peters-mandel", "peters-mandel-sevn-reprint", "peters-high-e", "peters-low-e", "peters-bare-rule",
              "peters-lu", "peters-zwick"]
if want("peters"):
    log("Peters 1964 inspiral time")
    EX = Q.peters_ratio
    DELTA, YTOP = 0.01, 0.99
    EXACT = ("T(e0)/T_circ = (48/19) g(e0)^-4 integral_0^e0 e^(29/19) (1 + 121 e^2/304)^(1181/2299) (1 - e^2)^(-3/2) de, "
             "g(e) = e^(12/19) (1 + 121 e^2/304)^(870/2299)/(1 - e^2) (Peters 1964), rewritten without cancellation as "
             "48 J(e0)/H(e0), J = integral_0^1 u^47 h(e0 u^19) du, and enclosed by Arb's rigorous quadrature")
    PETERS_CIT = "P. C. Peters, 'Gravitational radiation and the motion of two point masses', Phys. Rev. 136, B1224 (1964)"
    MANDEL_CIT = ("I. Mandel, 'An accurate analytical fit to the gravitational-wave inspiral duration for eccentric binaries', Research Notes of the AAS "
                  "5, 223 (2021), arXiv:2110.09254")
    SMALL_TEXT = ("0 <= e0 <= 0.01: with e = e0 s, R(e0) = (48/19) integral_0^1 s^(29/19) h(e0 s) ds/H(e0); h increases "
                  "from h(0) = 1 and h/H = (1 + 121 e0^2/304)^(-1)(1 - e0^2)^(5/2) <= 1, so 1/H(0.01) <= R <= 1; the "
                  "approximation is enclosed on [0, 0.01] in 256 pieces (nullius.published3.peters_small_e_lemma).")
    HIGH_TEXT = ("1 - 1e-12 <= e0 < 1: with v = u^38 and K = 19 e0^2 sqrt(1 - e0^2) J, K <= A(1) (drop v^(5/19) <= 1, "
                 "A <= A(1)) and K >= (1 - w)^(5/19) A(e0 sqrt(1 - w)) (1 - (1 + e0^2 w/eps)^(-1/2)) (keep only "
                 "v in [1 - w, 1], w = eps^(1/3)); then approx/R = c 38 e0^2 P/(96 K), all factors enclosed "
                 "(nullius.published3.peters_high_e_lemma).")

    def peters(fid, label, approx, ylo, yhi, small=True, high=None, **meta):
        lem = []
        texts = []
        lb = {}
        if small:
            s = Q.peters_small_e_lemma(approx, DELTA)
            lem.append(s["bound"]); lb["small_e"] = s; texts.append(SMALL_TEXT)
        if high is not None:
            h = Q.peters_high_e_lemma(high, 1e-12)
            lem.append(h["bound"]); lb["e_to_1"] = h; texts.append(HIGH_TEXT)
        r = run(label, EX, approx, {"y": (ylo, yhi)}, ["y"])
        ts = two_sided(r, *lem)
        ts["witness_point"] = e0_of(r["witness"])
        return {"id": fid, **meta, "exact": EXACT, **ts, "lemmas": texts, "lemma_details": lb, "runs": [r]}

    m = peters("peters-mandel", "Mandel 2021, e0 0.01-0.99999", Q.mandel(), 1e-5, YTOP,
               formula="T/T_circ = (1 + 0.27 e0^10 + 0.33 e0^20 + 0.2 e0^1000)(1 - e0^2)^(7/2) (Mandel 2021, Eq. 5)",
               citation=MANDEL_CIT,
               claims=[{"wording": "The fit is accurate to within 3% over the entire range of initial eccentricities "
                                   "from 0 to 0.99999.", "source": "Mandel 2021, abstract (original, arXiv v3)",
                        "claimed_error": 0.03},
                       {"wording": "gives the eccentric merger time with 3% errors",
                        "source": "LEGWORK documentation, legwork.evol.t_merge_mandel_fit (original)",
                        "claimed_error": 0.03},
                       {"wording": "MEASURED by our own pilot: 2.69% at e0 = 0.97 on a grid of step 0.01 (a sampled "
                                   "figure, below the true worst case proven here)", "source": "pilot3b.py"}],
               original_wording="FOUND (abstract, body and Fig. 1 caption): relative error in T, e0 from 0 to 0.99999.",
               stated_range="0 <= e0 <= 0.99999", proven_range="e0 in [0, 0.01] by a lemma; [0.01, 0.99999] by the box "
               "prover (input 1 - e0 on a log scale)")
    m["verdicts"] = [{"claim": "accurate to within 3% for e0 from 0 to 0.99999", "verdict": "claim holds",
                      "why": f"proven at most {m['proven_upper_bound_pct']}; at least {m['witness_lower_bound_pct']} at "
                             f"e0 = {m['witness_point']['e0']:.6f}"}]
    m["verdict"] = "holds (original wording found)"
    out["formulas"].append(m)

    s = peters("peters-mandel-sevn-reprint", "Mandel as reprinted with e^100, e0 0.01-0.99999", Q.mandel(100), 1e-5,
               YTOP, formula="T/T_circ = (1 + 0.27 e^10 + 0.33 e^20 + 0.2 e^100)(1 - e^2)^(7/2) (the exponent 1000 "
               "printed as 100)", citation="G. Iorio et al., 'Compact object mergers: exploring uncertainties from "
               "stellar and binary evolution with SEVN', arXiv:2211.11774, Appendix D, Eq. D4",
               claims=[{"wording": "that is accurate to within 3% over the entire range of initial eccentricities "
                                   "(Fig. D1)", "source": "Iorio et al. 2022, Appendix D (original arXiv text), "
                                                          "about the formula as they print it", "claimed_error": 0.03}],
               original_wording="FOUND in the reprint (text extracted from the arXiv PDF). Mandel's own exponent is 1000.",
               stated_range="0 <= e0 <= 0.99999 (Mandel's range)", proven_range="as for Mandel")
    s["verdicts"] = [{"claim": "within 3% over the entire range, for the formula as reprinted with e^100",
                      "verdict": "claim too optimistic for the reprinted formula",
                      "why": f"proven at least {s['witness_lower_bound_pct']} at e0 = {s['witness_point']['e0']:.5f} "
                             f"(at most {s['proven_upper_bound_pct']}); a misprint of the exponent, not a flaw of "
                             "Mandel's fit. Whether their code uses 100 or 1000 was not checked."}]
    s["verdict"] = "the reprint's exponent changes the error; the 3% does not hold for the formula as printed there"
    out["formulas"].append(s)

    h = peters("peters-high-e", "Peters (768/425) form, e0 0.9999-1", Q.peters_high_e, 1e-12, 1e-4, small=False,
               high=Q.peters_high_e_prefactor,
               formula="T/T_circ = (768/425)(1 - e0^2)^(7/2) (Peters 1964, after Eq. 5.14; Mandel Eq. 4)",
               citation=PETERS_CIT,
               claims=[{"wording": "high-eccentricity cutoff 0.9999 'to keep relative error below approximately 2%'",
                        "source": "LEGWORK documentation, legwork.evol.get_t_merge_ecc (original)",
                        "claimed_error": 0.02}],
               original_wording="Peters 1964 could not be read (paywalled); the formula is as Mandel 2021 prints it.",
               stated_range="0.9999 <= e0 < 1", proven_range="e0 in [0.9999, 1 - 1e-12] by the box prover, "
               "[1 - 1e-12, 1) by a lemma")
    h["verdicts"] = [{"claim": "relative error below approximately 2% for e0 >= 0.9999",
                      "verdict": "holds only to rounding",
                      "why": f"proven between {h['witness_lower_bound_pct']} and {h['proven_upper_bound_pct']} "
                             f"(largest at e0 = 0.9999)"}]
    h["verdict"] = "holds only to rounding ('approximately 2%')"
    out["formulas"].append(h)

    lo = peters("peters-low-e", "Peters low-e form, e0 0-0.15", Q.peters_low_e, 0.85, YTOP,
                formula="T/T_circ = [(1 - e0^2)/(1 + 121 e0^2/304)^(870/2299)]^4 (Peters 1964, after Eq. 5.14; "
                        "Mandel Eq. 3)", citation=PETERS_CIT,
                claims=[{"wording": "low-eccentricity cutoff 0.15 'to keep relative error below approximately 2%'",
                         "source": "LEGWORK documentation, legwork.evol.get_t_merge_ecc (original)",
                         "claimed_error": 0.02}],
                original_wording="As above.", stated_range="0 <= e0 <= 0.15",
                proven_range="e0 in [0, 0.01] by a lemma, [0.01, 0.15] by the box prover")
    lo_v = "claim holds" if lo["proven_upper_bound"] <= 0.02 else "holds only to rounding"
    lo["verdicts"] = [{"claim": "relative error below approximately 2% for e0 <= 0.15", "verdict": lo_v,
                       "why": f"proven at most {lo['proven_upper_bound_pct']}; at least {lo['witness_lower_bound_pct']}"
                              f" at e0 = {lo['witness_point']['e0']:.4f}. The formula is never above the exact time "
                              "(a lemma: 1/H <= R)."}]
    lo["verdict"] = "holds" if lo_v == "claim holds" else "holds only to rounding ('approximately 2%')"
    out["formulas"].append(lo)

    b = peters("peters-bare-rule", "bare (1-e^2)^(7/2) rule, e0 0-0.8", Q.bare_rule, 0.2, YTOP,
               formula="T/T_circ = (1 - e0^2)^(7/2)",
               citation="Iorio et al. 2022 (SEVN), Appendix D, Eq. D2",
               claims=[{"wording": "this simple modification is enough to have a good approximation of the merger "
                                   "time (within a few %) up to e ≈ 0.8.",
                        "source": "Iorio et al. 2022, Appendix D (original arXiv text); their benchmark is a Runge-Kutta "
                                  "integration, not the exact integral"}],
               original_wording="FOUND (reprint text).", stated_range="0 <= e0 <= 0.8",
               proven_range="e0 in [0, 0.01] by a lemma, [0.01, 0.8] by the box prover")
    b["verdicts"] = [{"claim": "within a few % up to e = 0.8", "verdict": "claim holds",
                      "why": f"proven between {b['witness_lower_bound_pct']} and {b['proven_upper_bound_pct']} "
                             f"(largest at e0 = {b['witness_point']['e0']:.3f})"}]
    b["verdict"] = "holds ('a few %': the proven figure is supplied)"
    out["formulas"].append(b)

    lu = peters("peters-lu", "Lu fit, all e0", Q.lu_fit(), 1e-12, YTOP, high=Q.lu_prefactor(),
                formula="T/T0 = 768/425 - p (1 - e0^2)^0.5 + (p - 343/425)(1 - e0^2)^0.8, p = 2.66, "
                        "T0 = T_circ (1 - e0^2)^(7/2)",
                citation="W. Lu, note 'Tgw_fit' (wenbinlu.github.io/files/Tgw_fit.pdf)",
                claims=[{"wording": "fractional error < 1% for all eccentricities",
                         "source": "Lu, note (original)", "claimed_error": 0.01}],
                original_wording="FOUND (author's note, not a refereed paper).", stated_range="0 <= e0 < 1",
                proven_range="e0 in [0, 0.01] and [1 - 1e-12, 1) by lemmas, the rest by the box prover")
    ok = lu["proven_upper_bound"] < 0.01
    lu["verdicts"] = [{"claim": "fractional error < 1% for all eccentricities",
                       "verdict": "claim holds" if ok else "claim too optimistic",
                       "why": f"proven between {lu['witness_lower_bound_pct']} and {lu['proven_upper_bound_pct']} "
                              f"(largest at e0 = {lu['witness_point']['e0']:.4f})"}]
    lu["verdict"] = "holds" if ok else "too optimistic"
    out["formulas"].append(lu)

    z = peters("peters-zwick", "Zwick et al. 2020, e0 0-0.9999", Q.zwick, 1e-4, YTOP,
               formula="T = t_peters 8^(1 - sqrt(1 - e0)), t_peters = T_circ (1 - e0^2)^(7/2)/(1 + 73/24 e0^2 + "
                       "37/96 e0^4)",
               citation="L. Zwick et al., MNRAS 495, 2321 (2020), arXiv:1911.06024, Sec. 3.3",
               claims=[{"wording": "the relative error falls below a few per cent [for eccentric orbits]; for more "
                                   "circular orbits, we incur into some errors of fractional order (≲10 per cent)",
                        "source": "Zwick et al. 2020, Sec. 3.3 (original arXiv text via ar5iv; their benchmark is "
                                  "numerical integration of Peters' equations)", "claimed_error": 0.10}],
               original_wording="PARTLY FOUND (arXiv HTML); fitted to numerical integrations for e0 from 0 to 0.9999.",
               stated_range="0 <= e0 <= 0.9999", proven_range="e0 in [0, 0.01] by a lemma, the rest by the box prover")
    z["verdicts"] = [{"claim": "about 10% at worst (more circular orbits), a few % for eccentric ones",
                      "verdict": "claim holds" if z["proven_upper_bound"] <= 0.105 else "slightly too optimistic",
                      "why": f"proven between {z['witness_lower_bound_pct']} and {z['proven_upper_bound_pct']} at "
                             f"e0 = {z['witness_point']['e0']:.4f}"}]
    z["verdict"] = z["verdicts"][0]["verdict"]
    out["formulas"].append(z)
else:
    for fid in PETERS_IDS:
        keep(fid)


# ====================================================================== 2. Randles-Sevcik
if want("rs"):
    log("Randles-Sevcik peak")
    t = time.time()
    rs = Q.randles_sevcik_peak()
    F, R = Q.si_F_R()
    mv = rs["x_star"] * R * arb("298.15") / F * 1000
    k25 = Q.randles_sevcik_constant(rs["peak"])
    log(f"  peak {rs['peak_str']} at x* = {rs['x_star_str']}; {mv.str(8)} mV; k(25 C) = {k25.str(10)} "
        f"({time.time() - t:.1f} s)")

    def rounds_to(enc: arb, printed: str) -> bool:
        """True if every value in enc rounds to the printed decimal (half an ulp either side)."""
        from decimal import Decimal
        d = Decimal(printed)
        half = Decimal(1).scaleb(d.as_tuple().exponent) / 2
        lo, hi = arb(str(d - half)), arb(str(d + half))
        return bool(enc.lower() > lo and enc.upper() < hi)

    printed = [("0.4463", "Nicholson and Shain 1964, Table I; Wikipedia 'Randles-Sevcik equation' (citing Zanello)",
                rs["peak"]),
               ("0.446", "IUPAC Gold Book, k = 0.446 (as quoted; secondary)", rs["peak"]),
               ("2.69e5", "Bard and Faulkner 2001, as cited by Wikipedia (constant at 25 C)", k25),
               ("2.68648e5", "Pine Research knowledge base (secondary; computed from the rounded 0.4463)", k25),
               ("2.687e5", "US patent 8062491 (secondary)", k25),
               ("28.5", "Nicholson and Shain 1964: peak 28.5/n mV from the half-wave potential at 25 C", mv)]
    checks = []
    for p, src, enc in printed:
        from decimal import Decimal
        val = arb(str(Decimal(p)))
        ok = rounds_to(enc, p) if "e" not in p else rounds_to(enc, p)
        checks.append({"printed": p, "source": src, "correct_to_the_digits_printed": ok})
    out["formulas"].append({
        "id": "randles-sevcik-peak",
        "kind": "certified constant",
        "formula": "i_p = 0.4463 n F A C (n F v D/(R T))^(1/2): 0.4463 is the peak of the current function pi^(1/2) chi",
        "exact": "pi^(1/2) chi(x) = D^(1/2) L(x), the half-derivative of the logistic function L = 1/(1 + e^-x); "
                 "= -Li_(-1/2)(-e^x), the complete Fermi-Dirac integral F_(-3/2)(x). Its maximum is at the unique "
                 "zero x* of F_(-5/2)(x) = -Li_(-3/2)(-e^x), proven by interval Newton; F increases before x* and "
                 "decreases after it on [-1, 8] (signs proven on 16 pieces), and is smaller than the peak outside "
                 "[-1, 8] (lemmas).",
        "citation": "R. S. Nicholson and I. Shain, Anal. Chem. 36, 706 (1964), Table I",
        "enclosure": {"peak": rs["peak_str"], "x_star": rs["x_star_str"],
                      "peak_potential_mV_at_298.15K": mv.str(10, radius=True),
                      "constant_at_298.15K_C_per_mol_per_sqrtV": k25.str(12, radius=True)},
        "tails": rs["tails"],
        "lemmas": ["F(x) = (1/sqrt pi) integral_0^oo s^(-1/2) L'(x - s) ds with 0 < L'(u) <= min(e^u, 1/4), integral L' = 1",
                   "x <= -1: F <= e^x <= 1/e = 0.3679", "x >= 8: F <= (sqrt(2x) e^(-x/2) + sqrt(2/x))/sqrt(pi) <= 0.3235"],
        "si_constants": "exact 2019 SI: F = N_A e, R = N_A k",
        "printed_values": checks,
        "identity_note": "The series sum (-1)^(j+1) sqrt(j) e^(jx) for the reversible current is classical, and "
                         "polylogarithms were used for it by Mocak and Bond (2004); a 2026 ChemTexts tutorial calls "
                         "0.4463 the maximum of the semi-derivative of the sigmoid. Naming it the Fermi-Dirac integral "
                         "F_(-3/2) is a relabelling, likely known; no novelty is claimed for the identity.",
        "verdict": "0.4463 correct to the digits printed; the proven digits are new only as a proof",
        "wall_seconds": round(time.time() - t, 1)})
else:
    keep("randles-sevcik-peak")


# ====================================================================== 3. Blasius and Thomas-Fermi
def decide(printed: str, lo: arb, hi: arb) -> str:
    """Is the printed decimal consistent (to its own last digit) with a value proven to lie in [lo, hi]?"""
    from decimal import Decimal
    d = Decimal(printed)
    half = Decimal(1).scaleb(d.as_tuple().exponent) / 2
    a, b = arb(str(d - half)), arb(str(d + half))
    if lo > a and hi < b:
        return "correct to the digits printed"
    if hi < a or lo > b:
        return "wrong in the digits printed"
    return "not decided at this precision"


if want("blasius"):
    log("Blasius f''(0)")
    t = time.time()
    bl = Q.blasius_constant(T=12, h=0.05, order=40, prec=320)
    v = bl["fpp0"]
    lo, hi = arb(v.lower()), arb(v.upper())
    log(f"  f''(0) in {v.str(30, radius=True)} ({time.time() - t:.1f} s)")
    pv = [("0.33205733621519630", "Boyd 1999 (Experimental Mathematics 8, 381), as quoted (secondary)"),
          ("0.332057336215196", "Wikipedia 'Blasius boundary layer' (small-eta series)"),
          ("0.332057336215", "Fazio, free-boundary method (secondary)"),
          ("0.332057336", "Asaithambi (secondary)"),
          ("0.332043934904293", "Wikipedia 'Blasius boundary layer', a second value on the same page, uncited")]
    ct_lo, ct_hi = (arb("0.469600") - arb("0.000022")) / arb(2).sqrt(), (arb("0.469600") + arb("0.000022")) / arb(2).sqrt()
    out["formulas"].append({
        "id": "blasius-fpp0", "kind": "certified constant",
        "formula": "f''(0) of f''' + f f''/2 = 0, f(0) = f'(0) = 0, f'(oo) = 1",
        "exact": "Toepfer's scaling: f''(0) = F'(oo)^(-3/2) for F''' + F F''/2 = 0, F(0) = F'(0) = 0, F''(0) = 1; F "
                 "integrated from 0 to 12 by validated Taylor steps (order 40, step 0.05, a Picard a-priori box on "
                 "each step, 320-bit balls); tail lemma F'(12) <= F'(oo) <= F'(12) + 2 F''(12)/F(12).",
        "enclosure": v.str(30, radius=True), "enclosure_width": bl["width"], "tail_width": bl["tail_width"],
        "steps": bl["steps"],
        "printed_values": [{"printed": p, "source": s, "check": decide(p, lo, hi)} for p, s in pv],
        "earlier_rigorous_enclosure": {"wording": "f''(0) = 0.469600 ± 0.000022 (normalisation f''' + f f'' = 0)",
                                       "source": "Costin and Tanveer, arXiv:1303.1416 (abstract)",
                                       "in_this_normalisation": [float(ct_lo), float(ct_hi)],
                                       "contains_ours": bool(ct_lo < lo and hi < ct_hi)},
        "verdict": "printed many-digit values confirmed; the second value on the Wikipedia page is wrong from the 5th "
                   "significant digit",
        "wall_seconds": round(time.time() - t, 1)})
else:
    keep("blasius-fpp0")

if want("tf"):
    log("Thomas-Fermi y'(0)")
    t = time.time()
    LO, HI = "-1.5880710226113753128", "-1.5880710226113753126"
    tf = Q.thomas_fermi_slope(LO, HI, x_max=5000, prec=320)
    log(f"  {tf} ({time.time() - t:.1f} s)")
    if not tf["proven"]:
        raise SystemExit("Thomas-Fermi bracket not proven")
    pv = [("-1.588071", "Kobayashi et al. 1955 (as tabulated by Amore, Boyd and Fernandez 2014)"),
          ("-1.5880710226", "MacLeod 1992 (as listed by Parand et al. 2016)"),
          ("-1.5880710226113753127186845", "Boyd 2013 (as tabulated by Amore, Boyd and Fernandez 2014)"),
          ("-1.588071022611375312718684", "Amore, Boyd and Fernandez 2014, arXiv:1205.1704, Table 1 (original)"),
          ("-1.588071022611374", "Tavassoli Kajan 2013 (as listed by Parand et al. 2016)"),
          ("-1.588071034", "Oulne 2011 (as listed by Parand et al. 2016)"),
          ("-1.5880659888022421", "Marinca and Herisanu 2011, as quoted by Parand et al. 2016, arXiv:1606.07615"),
          ("-1.58794357", "Zhu et al. 2012 (as listed by Parand et al. 2016)"),
          ("-1.586494973", "Khan and Xu 2007 (as listed by Parand et al. 2016)"),
          ("-1.5881", "Epele et al. 1999 (as listed by Parand et al. 2016)")]
    lo, hi = arb(LO), arb(HI)
    checks = []
    for p, s in pv:
        c = decide(p, lo, hi)
        if c == "not decided at this precision":      # more digits than the bracket: say if the bracket contains it
            c = "consistent with the proven bracket (more digits printed than proven here)" \
                if (arb(p) > lo and arb(p) < hi) else "outside the proven bracket"
        checks.append({"printed": p, "source": s, "check": c})
    out["formulas"].append({
        "id": "thomas-fermi-slope", "kind": "certified constant",
        "formula": "y'(0) of y'' = y^(3/2)/sqrt(x), y(0) = 1, y(oo) = 0",
        "exact": "Two-sided validated shooting: from slope lo the solution is proven to reach 0 (y > 0, y' < 0 and "
                 "y'^2 > 2 y^(5/2)/sqrt(x) at some x: it then crosses zero), from slope hi it is proven to turn up "
                 "(y > 0, y' > 0). Comparison: solutions are ordered by their slope while positive, and the "
                 "Thomas-Fermi solution is positive and decreasing to 0, so lo < y'(0) < hi. Start: y and y' at "
                 "x0 = 1e-14 enclosed from the integral equation y = 1 + B x + integral (x - s) s^(-1/2) y^(3/2) ds; "
                 "then validated Taylor steps (order 36, 320-bit balls) for the system (x, y, y').",
        "enclosure": f"({LO}, {HI})", "shooting": tf,
        "printed_values": checks,
        "verdict": "the value -1.5880659888 is proven wrong from the 6th significant digit; the many-digit values of "
                   "Boyd and of Amore, Boyd and Fernandez agree with the proven 19 digits",
        "wall_seconds": round(time.time() - t, 1)})
else:
    keep("thomas-fermi-slope")


# ====================================================================== 4. worm-like chain
WLC_IDS = ["wlc-marko-siggia", "wlc-bouchiat", "wlc-petrosyan"]
if want("wlc"):
    log("Worm-like chain force-extension")
    F_LO, F_MID, F_HI = 1e-3, 20.0, 100.0
    WLC_EXACT = ("x(f) = -E0'(f), E0 the ground state of L^2/2 - f cos(theta) (f in kT/Lp); E0 by interval Newton on "
                 "the Schur-complement (continued-fraction) equation of the Legendre-basis Jacobi operator, its infinite "
                 "tail enclosed by Gershgorin and resolvent bounds (nothing truncated); x = Phi_f/Phi_lambda. The error "
                 "is the formula's force at the exact extension, divided by the exact force, minus 1.")
    LOW_TEXT = ("0 < f <= 1e-3: -E0 is within f^2/3 (1 - 0.37 f^2, 1 + 0.1 f^2) (two levels of the continued fraction "
                "with Gershgorin tails); E0 is concave, so x(f) lies between the one-sided difference quotients with "
                "step f^2, giving 2/3 - 0.16 f <= x/f <= 2/3; the formula's F(x)/x is enclosed for x <= 2e-3/3 "
                "(nullius.published3.wlc_low_force_lemma).")

    def wlc(fid, label, F, over_x, **meta):
        lem = Q.wlc_low_force_lemma(over_x, F_LO)
        r = run(f"{label}, f {F_LO:g}-{F_MID:g}", Q.force_exact, Q.force_of(F), {"f": (F_LO, F_MID)}, ["f"])
        B = max(r["bound"], lem["bound"])
        c = cover(f"{label}, f {F_MID:g}-{F_HI:g} at {B:.4g}", Q.force_exact, Q.force_of(F), B, {"f": (F_MID, F_HI)},
                  ["f"])
        ts = two_sided(r, lem["bound"])
        w = r["witness"]["f"]
        ts["witness_point"] = {"f_kT_per_Lp": w,
                               "x": float(acb(Q.wlc_extension({"f": acb(arb(repr(w)))})).real.mid())}
        return {"id": fid, **meta, "exact": WLC_EXACT, **ts, "lemmas": [LOW_TEXT], "lemma_details": lem,
                "runs": [r, c], "proven_range": f"0 < f <= {F_HI:g} kT/Lp (x up to 0.9500): (0, {F_LO:g}] by a "
                f"lemma, [{F_LO:g}, {F_MID:g}] by certify_ratio, [{F_MID:g}, {F_HI:g}] by prove_ratio at the bound",
                "not_covered": "f > 100 kT/Lp (x > 0.950): the enclosure of E0 used here loosens at high force (the continued "
                               "fraction is evaluated on wide balls), so the proof stops at f = 100. Every formula "
                               "here has the exact leading high-force term; MEASURED errors at f = 100-1000 are below "
                               "0.0012% for Bouchiat, 0.051% for Petrosyan and 0.67% for Marko-Siggia (a 21-point grid)."}

    ms = wlc("wlc-marko-siggia", "Marko-Siggia", Q.marko_siggia_force, Q.ms_over_x,
             formula="f Lp/kT = 1/(4 (1 - x)^2) - 1/4 + x", citation="J. F. Marko and E. D. Siggia, Macromolecules 28, "
             "8759 (1995)",
             claims=[{"wording": "The result is accurate to 17% when at its worst", "source": "H. Flyvbjerg, "
                      "arXiv:cond-mat/0103417 (a MEASURED figure: max F_MS/F_exact = 1.17 at x = 0.56)",
                      "claimed_error": 0.17},
                     {"wording": "gives less than 17 % of the relative error", "source": "Petrosyan 2017, "
                      "arXiv:1606.02519 (measured against Bouchiat's table, f 0.1-200)", "claimed_error": 0.17},
                     {"wording": "about 15% relative error", "source": "Wikipedia, 'Worm-like chain' (secondary)",
                      "claimed_error": 0.15}],
             original_wording="NOT FOUND: Marko and Siggia 1995 could not be read; tested as later sources quote it.",
             stated_range="all extensions 0 < x < 1")
    ms["verdicts"] = [
        {"claim": "accurate to 17% at worst (Flyvbjerg; Petrosyan: less than 17%)", "verdict": "claim holds",
         "why": f"proven between {ms['witness_lower_bound_pct']} and {ms['proven_upper_bound_pct']} at x = "
                f"{ms['witness_point']['x']:.4f} (f = {ms['witness_point']['f_kT_per_Lp']:.4f}), for f up to 100"},
        {"claim": "about 15% (Wikipedia)", "verdict": "claim too optimistic",
         "why": f"at least {ms['witness_lower_bound_pct']} at x = {ms['witness_point']['x']:.4f}"}]
    ms["verdict"] = "17% holds; 15% too optimistic"
    out["formulas"].append(ms)

    bo = wlc("wlc-bouchiat", "Bouchiat", Q.bouchiat_force(), Q.bouchiat_over_x(),
             formula="Marko-Siggia + sum_(i=2..7) a_i x^i, a = -0.5164228, -2.737418, 16.07497, -38.87607, 39.49944, "
                     "-14.17718", citation="C. Bouchiat et al., Biophys. J. 76, 409 (1999), Eq. 11",
             claims=[{"wording": "accurate to 0.01% 'over the useful extension range'", "source": "Bouchiat et al. "
                      "1999 as quoted by Flyvbjerg, arXiv:cond-mat/0103417 (secondary)", "claimed_error": 0.0001},
                     {"wording": "about 0.01% relative error", "source": "Wikipedia, 'Worm-like chain' (secondary; "
                      "no range)", "claimed_error": 0.0001},
                     {"wording": "This causes a 1% error near r = 0.05.", "source": "Flyvbjerg 2001, footnote 20 "
                      "(a MEASURED figure)"}],
             original_wording="NOT FOUND: the original could not be read (PMC blocked); the coefficients are as two "
                              "secondary sources agree; 'useful extension range' is not defined numerically in any "
                              "source we could read.",
             stated_range="'the useful extension range' (undefined); tested on all x up to 0.9842")
    # above f = 10 the error is near 1e-4 and the high-force enclosure is loose, so the 0.01% itself is proven
    # (prove_ratio at 1e-4) and the witness is the range's left end, where the error is largest (measured profile)
    c10 = cover("Bouchiat, f 10-100 at 0.0001", Q.force_exact, Q.force_of(Q.bouchiat_force()), 1e-4,
                {"f": (10.0, 100.0)}, ["f"], seconds=7200)
    w10 = C.error_at(Q.force_exact, Q.force_of(Q.bouchiat_force()), {"f": 10.0})
    r10 = {"bound": 1e-4, "error_at_least": w10, "witness": {"f": 10.0}}
    bo["upper_range_f_10_to_100"] = {"proven_upper_bound": 1e-4, "witness_lower_bound": w10,
                                      "witness_point": {"f": 10.0}, "run": c10}
    holds10 = True
    bo["verdicts"] = [
        {"claim": "0.01% (no range, as Wikipedia quotes it)", "verdict": "claim too optimistic",
         "why": f"proven between {bo['witness_lower_bound_pct']} and {bo['proven_upper_bound_pct']} at x = "
                f"{bo['witness_point']['x']:.4f}: {bo['witness_lower_bound'] / 1e-4:.0f} times the claim"},
        {"claim": "0.01% over the useful extension range (read as f 10-100 kT/Lp, x 0.842-0.950)",
         "verdict": "claim holds" if holds10 else "claim too optimistic",
         "why": f"on f 10-100 proven between {pct(r10['error_at_least'])} and {pct(r10['bound'])}"},
        {"claim": "a 1% error near x = 0.05 (Flyvbjerg, measured)", "verdict": "a known weakness, confirmed in place",
         "why": f"the worst error is indeed near x = 0.05, proven {bo['proven_upper_bound_pct']} at most in force at "
                "fixed extension; his 1% (from a garbled footnote) may refer to another measure of error"}]
    bo["verdict"] = (f"0.01% too optimistic at low force ({bo['witness_lower_bound'] / 1e-4:.0f} times); "
                    + ("holds on f 10-100" if holds10 else "also above it on f 10-100"))
    out["formulas"].append(bo)

    pe = wlc("wlc-petrosyan", "Petrosyan", Q.petrosyan_force(), Q.petrosyan_over_x,
             formula="f Lp/kT = 1/(4 (1 - x)^2) - 1/4 + x - 0.8 x^2.15",
             citation="R. Petrosyan, Rheol. Acta 56, 21 (2017), arXiv:1606.02519, Eq. 2",
             claims=[{"wording": "has less than 0.9 % relative error (Figure 2)", "source": "Petrosyan 2017 "
                      "(original preprint); measured against Bouchiat's table, f 0.1-200", "claimed_error": 0.009}],
             original_wording="FOUND (arXiv preprint).", stated_range="f 0.1-200 kT/Lp (the table it was checked on)")
    okp = pe["proven_upper_bound"] < 0.009
    pe["verdicts"] = [{"claim": "less than 0.9% relative error", "verdict": "claim holds" if okp else "claim too optimistic",
                       "why": f"proven between {pe['witness_lower_bound_pct']} and {pe['proven_upper_bound_pct']} at "
                              f"x = {pe['witness_point']['x']:.4f}, over all f up to 100 (most of the claimed range 0.1-200; MEASURED "
                              "below 0.051% on 100-1000)"}]
    pe["verdict"] = "holds" if okp else "too optimistic"
    out["formulas"].append(pe)
else:
    for fid in WLC_IDS:
        keep(fid)


# ====================================================================== 5. SIR peak time
SIR_IDS = ["sir-mt"]
if want("sir"):
    log("SIR peak time: the MT approximant")
    REG_A = {"k": (0.05, 0.66), "eta": (1e-9, 0.3)}
    ra = run("MT, k 0.05-0.66, eta 1e-9-0.3", Q.sir_peak_time, Q.sir_mt, REG_A, ["eta"], seconds=7200)
    best, B = ra, ra["bound"]
    w = best["witness"]
    out["formulas"].append({
        "id": "sir-mt",
        "formula": "tau_peak = [ln A - B (arcoth C + artanh D)/E]/(2 - 3k) (MT approximant; A..E as in Kroger, "
                   "Turkyilmazoglu and Schlickeiser 2021, Eqs. 14-15; Turkyilmazoglu 2021, Eq. 7b)",
        "exact": "tau_peak = integral_k^(1-eta) dS/(S I(S)) = integral_0^ln((1-eta)/k) dv/(1 - e^-v - k v + eta e^-v) "
                 "(reduced time tau = beta t, N = 1, k = 1/R0, eta the starting infected share), enclosed by Arb's "
                 "rigorous quadrature",
        "citation": "M. Turkyilmazoglu, Physica D 422, 132902 (2021); M. Kroger, M. Turkyilmazoglu and R. Schlickeiser, "
                    "Physica D 425, 132981 (2021) (PMC8225312)",
        "claims": [{"wording": "the performance of the MT approximant is more accurate than 4.3% over the shown "
                               "k-eta-domain", "source": "Kroger, Turkyilmazoglu and Schlickeiser 2021, Fig. 1 "
                    "discussion (original); the plotted domain's limits are not stated in the text",
                    "claimed_error": 0.043},
                   {"wording": "mean relative deviation 2.38% for the MT approximant over k in [0, 1] and eta in "
                               "[1e-9, 1]", "source": "same paper, Sec. 3 (a MEASURED average, not a worst case)"}],
        "original_wording": "FOUND (open-access full text).",
        "stated_range": "the plotted k-eta domain (limits not stated; the summary uses k in [0, 1], eta in [1e-9, 1])",
        "proven_range": "k in [0.05, 0.66] (R0 1.52-20) with eta in [1e-9, 0.3]",
        "not_covered": "R0 below 1.52 (k > 0.66): near R0 = 1.5 the printed formula is 0/0 (2 - 3k = 0, a "
                       "removable point that ball arithmetic cannot cross in this form), and for R0 1.05-1.49 the box "
                       "proof was too slow for this batch (thousands of boxes per small strip). Also the edges "
                       "k < 0.05 and eta outside [1e-9, 0.3]. A floating-point grid (MEASURED) over k 0.02-0.99 and "
                       "eta 1e-9-0.25 found no error above 3.6%, and below 2.3% for R0 under 1.5.",
        "proven_upper_bound": B, "proven_upper_bound_pct": pct(B),
        "witness_lower_bound": best["error_at_least"], "witness_lower_bound_pct": pct_down(best["error_at_least"]),
        "witness_point": {"k": w["k"], "R0": 1 / w["k"], "eta": w["eta"]},
        "runs": [ra],
        "verdicts": [{"claim": "more accurate than 4.3% over the shown domain",
                      "verdict": "claim holds on the proven region (R0 1.52-20)" if B < 0.043 else "claim too optimistic",
                      "why": f"proven between {pct(best['error_at_least'])} and {pct(B)} (MT below the exact time) "
                             f"at R0 = {1 / w['k']:.3f}, eta = {w['eta']:.3g}"}],
        "verdict": f"4.3% holds on the proven region (proven worst {pct(B)})" if B < 0.043 else "too optimistic"})
else:
    for fid in SIR_IDS:
        keep(fid)

# ====================================================================== write
order = {fid: i for i, fid in enumerate(PETERS_IDS + ["randles-sevcik-peak", "blasius-fpp0", "thomas-fermi-slope"]
                                         + WLC_IDS + SIR_IDS)}
if (HERE / "results.json").exists():          # merge: keep entries another run wrote meanwhile, unless redone here
    done = {f["id"] for f in out["formulas"] if f.get("id") not in old_by_id or f is not old_by_id[f["id"]]}
    now = json.loads((HERE / "results.json").read_text()).get("formulas", [])
    out["formulas"] = [f for f in out["formulas"] if f["id"] in done] + [f for f in now if f["id"] not in done]
out["formulas"].sort(key=lambda f: order.get(f["id"], 99))
# Last stage: the one labelling rule. Every entry gets its structured fields, its label and its verdict sentences from
# its own stored numbers (earlier_audits.finish, which uses audit_rule.py); the verdict words typed above are the
# first run's and are replaced here, so a re-run writes the same labels as the published file.
import sys  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import earlier_audits  # noqa: E402
earlier_audits.finish(out, HERE / "results.json")
log(f"wrote {HERE / 'results.json'}: {len(out['formulas'])} entries")
