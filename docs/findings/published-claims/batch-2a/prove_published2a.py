# Proven two-sided error bounds for a second batch of published approximations, on their stated ranges.
# Run: ~/code/nullius/.venv/bin/python prove_published2a.py   (writes results.json beside this file; about a minute)
# Every "bound" is PROVEN (Arb ball arithmetic, nullius.certify.prove_ratio / certify_ratio, plus the written lemmas
# in nullius.published2a for range ends that run to 0); every "error_at_least" is PROVEN at its witness point. The
# search that finds a witness, and the search for a threshold, are measurements; the values at the points are not.
import json
import time
from pathlib import Path

from flint import ctx

from nullius import certify as C
from nullius import published2a as Q

HERE = Path(__file__).resolve().parent
ctx.prec = 128
log = lambda *a: print(*a, flush=True)


def run(label, exact, approx, box, logs=(), error=None):
    t = time.time()
    r = C.certify_ratio(exact, approx, box, log=logs, error=error, seconds=1800)
    r["label"], r["wall_seconds"] = label, round(time.time() - t, 1)
    log(f"  {label}: proven={r['proven']} bound={r.get('bound')} at_least={r['error_at_least']:.6g} "
        f"witness={r['witness']} boxes={r.get('boxes')} ({r['wall_seconds']} s)")
    if not r["proven"]:
        raise SystemExit(f"not proven: {label}: {r.get('reason')}")
    return r


def prove(label, exact, approx, bound, box, logs=(), error=None):
    r = C.prove_ratio(exact, approx, bound, box, log=logs, error=error, seconds=1800)
    r["label"] = label
    log(f"  {label}: bound {bound} proven={r['proven']}")
    if not r["proven"]:
        raise SystemExit(f"not proven: {label}: {r.get('reason')}")
    return r


def at(exact, approx, point, logs=(), error=None):
    return C.error_at(exact, approx, point, log=logs, error=error)


def threshold(exact, approx, name, lo, hi, level, error=None, steps=30):
    """The point where the error first passes `level` (a measurement: bisection on proven point values)."""
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if at(exact, approx, {name: mid}, error=error) <= level else (lo, mid)
    return lo, hi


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


def entry(r, **extra):
    return {"proven_upper_bound": r["bound"], "proven_upper_bound_pct": pct(r["bound"]),
            "witness_lower_bound": r["error_at_least"], "witness_lower_bound_pct": pct_down(r["error_at_least"]),
            "witness_point": r["witness"], **extra}


out = {"_about": "Proven two-sided error bounds of published approximations against exact definitions (batch 2a), "
       "10 December 2026. 'proven_upper_bound': |approx/exact - 1| (or |approx - exact| where marked absolute) is at "
       "most this everywhere in the stated range (a theorem: Arb ball arithmetic with the mean-value form and "
       "bisection, nullius.certify.prove_ratio, plus the named lemmas). 'witness_lower_bound': at 'witness_point' the "
       "error is proven to be at least this. Relative error means approx/exact - 1. MEASURED marks a search result "
       "that is not a proof.",
       "method": {"prover": "nullius.certify.prove_ratio / certify_ratio (python-flint 0.9.0, Arb), 128-bit balls",
                  "exact_references": "nullius.published2a",
                  "script": "docs/findings/published-claims/batch-2a/prove_published2a.py"},
       "formulas": []}

# ------------------------------------------------------------------ 1. Shah-London rectangular duct
log("Shah-London rectangular duct fRe")
sl = run("a in [0, 1]", Q.duct_fre, Q.shah_london, {"a": (0, 1)})
lo05, hi05 = threshold(Q.duct_fre, Q.shah_london, "a", 0.3, 0.925, 5e-4)
out["formulas"].append({
    "id": "shah-london-rectangular-duct",
    "formula": "fRe ~ 24 (1 - 1.3553 a + 1.9467 a^2 - 1.7012 a^3 + 0.9564 a^4 - 0.2537 a^5), a = short side/long side",
    "exact": "fRe = 24/((1 + a)^2 [1 - (192 a/pi^5) sum_(n odd) tanh(n pi/(2a))/n^5]) (fully developed laminar flow, "
             "Fanning friction factor, hydraulic diameter)",
    "citation": "R. K. Shah and A. L. London, Laminar Flow Forced Convection in Ducts, Academic Press (1978), "
                "rectangular ducts chapter (the polynomial); also in Kakac, Shah and Aung, Handbook of Single-Phase "
                "Convective Heat Transfer (1987)",
    "claims": [
        {"wording": "0.05% (the accuracy usually quoted)", "source": "commonly quoted; no checkable printed source found",
         "claimed_error": 5e-4},
        {"wording": "accurate to ±0.05% and 0.1% (for the Nusselt number and the friction factor respectively)",
         "source": "Davidson and Bullard, Purdue IRACC 2006, 'Semi-empirical 3D rectangular channel air flow heat "
                   "transfer and friction factor correlations' (seen only as a search snippet)",
         "claimed_error": 1e-3},
        {"wording": "fit to the exact solution over the entire range 0 ≤ ε ≤ 1 (printed with 96 for the "
                    "Darcy friction factor; its Figure 2(b) plots the polynomial's relative error)",
         "source": "Miyoshi, Kirk, Hodes and Crowdy, J. Fluid Mech. 991, A2 (2024), doi:10.1017/jfm.2024.505 (seen)"}],
    "original_wording": "NOT FOUND: the 1978 book and the 1971 Stanford report could not be read.",
    "existing_analysis": "Miyoshi et al. (2024) plot the polynomial's relative error against the exact series "
                         "(Figure 2(b)) without stating a maximum; this result is a proof of the size of that error.",
    "stated_range": "aspect ratio a from 0 (parallel plates) to 1 (square)",
    "proven_range": "a in [0, 1], including a = 0, by the box prover (the series enclosure holds on the closed range)",
    **entry(sl),
    "sign": "MEASURED: the polynomial is above the exact value across the range (the bound itself is two-sided)",
    "above_0.05pct": {"from_a": round(hi05, 4), "note": "MEASURED: the error exceeds 0.05% for a above about "
                      f"{hi05:.3f} (up to the end, a = 1); the value at the witness is proven"},
    "lemmas": [{"range": "a in [0, 1] (all of it)",
                "statement": "S(a) = (31/32) zeta(5) - sum_(n odd) 2/(n^5 (exp(n pi/a) + 1)); 41 odd terms one by one, "
                             "the rest at most 2 exp(-43 pi/a)/43^5/(1 - exp(-2 pi/a)). Every term increases with a, so "
                             "S decreases and tends to (31/32) zeta(5) as a -> 0; S' is enclosed the same way (each "
                             "(pi/(2a^2)) sech^2(n pi/(2a)) increases with a on (0, 1]). So the exact value is "
                             "enclosed on any ball in [0, 1], a = 0 included (nullius.published2a.odd_tanh_sum)."}],
    "runs": [sl],
    "verdicts": [
        {"claim": "0.05% (usually quoted)", "verdict": "claim too optimistic",
         "why": f"proven at least {pct(sl['error_at_least'])} at a = {sl['witness']['a']:.4f}, and at most "
                f"{pct(sl['bound'])} everywhere"},
        {"claim": "0.1% for the friction factor (Davidson and Bullard, seen second-hand)", "verdict": "claim holds",
         "why": f"proven at most {pct(sl['bound'])} over 0 <= a <= 1"}],
    "verdict": "original wording not found; 0.05% too optimistic, 0.1% holds",
})

# ------------------------------------------------------------------ 2. torsion constant of a rectangle (Roark)
log("Roark rectangle torsion constant")
tr = run("beta = b/a in [0, 1]", Q.torsion_k1, Q.roark_k1, {"beta": (0, 1)})
out["formulas"].append({
    "id": "roark-rectangle-torsion",
    "formula": "K = a b^3 [16/3 - 3.36 (b/a)(1 - b^4/(12 a^4))], a >= b half-sides (equivalently J = k1 (2a)(2b)^3, "
               "k1 = 1/3 - 0.21 (b/a)(1 - b^4/(12 a^4)))",
    "exact": "Saint-Venant: k1 = (1/3)[1 - (192 beta/pi^5) sum_(n odd) tanh(n pi/(2 beta))/n^5], beta = b/a "
             "(Timoshenko and Goodier, Theory of Elasticity)",
    "citation": "W. C. Young and R. G. Budynas, Roark's Formulas for Stress and Strain, 7th ed. (2002), ch. 10, "
                "table 10.7 (p. 401 as cited by amesweb.info)",
    "claims": [
        {"wording": "the following equation can be used with an error of not greater than 4%",
         "source": "Wikipedia, 'Torsion constant' (seen), citing Roark 7th ed. without a page; whether the 4% is "
                   "printed in Roark itself is not verified", "claimed_error": 0.04}],
    "original_wording": "NOT FOUND: Roark's table could not be read; the amesweb.info page that reproduces the "
                        "formula from it states no accuracy.",
    "stated_range": "a >= b, i.e. beta = b/a from 0 (thin strip) to 1 (square)",
    "proven_range": "beta in [0, 1], beta = 0 included, by the box prover (same series enclosure as above)",
    **entry(tr),
    "sign": "MEASURED: the formula is below the exact value across the range (the bound itself is two-sided)",
    "lemmas": [{"range": "beta in [0, 1]", "statement": "the same tanh/n^5 series enclosure as for Shah-London"}],
    "runs": [tr],
    "verdicts": [{"claim": "error not greater than 4% (Wikipedia, citing Roark)", "verdict": "claim holds",
                  "why": f"proven at most {pct(tr['bound'])}, about eight times smaller than claimed; largest at "
                         f"b/a = {tr['witness']['beta']:.4f} (at least {pct(tr['error_at_least'])})"}],
    "verdict": "the quoted 4% holds with a wide margin (proven worst error about 0.49%)",
})

# ------------------------------------------------------------------ 3. Forbes 2006 Schottky-Nordheim v(f)
log("Forbes v(f)")
D0 = 1e-8
fr = run(f"relative, f in [{D0:g}, 1]", None, None, {"f": (D0, 1)}, ["f"], Q.forbes_rel_error)
fa = run(f"absolute, f in [{D0:g}, 1]", None, None, {"f": (D0, 1)}, ["f"], Q.forbes_abs_error)
small = Q.forbes_small_f(D0)
log(f"  f in (0, {D0:g}] (lemma): {small}")
frb, fab = max(fr["bound"], small["relative"]), max(fa["bound"], small["absolute"])
out["formulas"].append({
    "id": "forbes-schottky-nordheim-v",
    "formula": "v(f) ~ 1 - f + (f/6) ln f (printed as v(y) ~ 1 - y^2 + (1/3) y^2 ln y, f = y^2)",
    "exact": "v(f) = sqrt(1 + y) [E(m) - y K(m)], y = sqrt f, m = (1 - y)/(1 + y), K and E the complete elliptic "
             "integrals of parameter m",
    "citation": "R. G. Forbes, 'Simple good approximations for the special elliptic functions in standard "
                "Fowler-Nordheim tunneling theory for a Schottky-Nordheim barrier', Appl. Phys. Lett. 89, 113122 "
                "(2006), doi:10.1063/1.2354582",
    "claims": [
        {"wording": "predicts exact values of v(y) to within 0.33% in 0 ≤ y ≤ 1",
         "source": "Forbes 2006, abstract (seen)", "claimed_error": 0.0033},
        {"wording": "maximum error magnitude 0.0024 (0.33%) over the range 0 ≤ x ≤ 1",
         "source": "Forbes, arXiv:2107.08801 (2021) (seen)", "claimed_error": [0.0024, 0.0033]},
        {"wording": "precise to better than 0.35% over the whole range 0 ≤ fC ≤ 1",
         "source": "Forbes, arXiv:1111.7298 (seen)", "claimed_error": 0.0035},
        {"wording": "has absolute error |ε| < 0.0025",
         "source": "Deane, Forbes and Shail, arXiv:0708.0996 (2007) (seen)", "claimed_error": 0.0025}],
    "original_wording": "seen (the 2006 abstract): 'to within 0.33% in 0 <= y <= 1'",
    "stated_range": "0 <= f <= 1 (0 <= y <= 1)",
    "proven_range": f"f in [{D0:g}, 1] by the box prover (f = 1 included: the forms used have no 0/0 there); "
                    f"(0, {D0:g}] by a lemma",
    "proven_upper_bound": frb, "proven_upper_bound_pct": pct(frb),
    "witness_lower_bound": fr["error_at_least"], "witness_lower_bound_pct": pct_down(fr["error_at_least"]),
    "witness_point": fr["witness"],
    "absolute_error": {"proven_upper_bound": fab, "witness_lower_bound": fa["error_at_least"],
                       "witness_point": fa["witness"]},
    "note": "the largest relative error (near f = 0.296) and the largest absolute error (near f = 0.176) are at "
            "different places: the pair '0.0024 (0.33%)' names two different maxima",
    "lemmas": [{"range": f"0 < f <= {D0:g}", "bound": small,
                "statement": "dv/dy = -(3/2) y K(m)/sqrt(1 + y) < 0 (from DLMF 19.4.1), so v falls from 1 and lies in "
                             "[v(delta), 1]; the approximation also falls from 1 on (0, 1/e): both lie in [L, 1] "
                             "(nullius.published2a.forbes_small_f)"},
               {"range": "f near 1", "statement": "v = sqrt(1 + y)(1 - y)[K(m) - pi 2F1(1/2, 3/2; 2; m)/(4 (1 + y))] "
                "and 1 - f + (f/6) ln f = (1 - f)(1 - (f/6) 2F1(1, 1; 2; 1 - f)): the common factor 1 - y cancels "
                "exactly, so f = 1 is inside the box"}],
    "runs": [fr, fa],
    "verdicts": [
        {"claim": "to within 0.33% (Forbes 2006)", "verdict": "claim holds only to rounding",
         "why": f"the largest relative error is proven to lie between {pct(fr['error_at_least'])} and {pct(frb)} "
                f"(at f = {fr['witness']['f']:.4f}): above 0.33%, but it rounds to 0.33%"},
        {"claim": "better than 0.35% (Forbes, arXiv:1111.7298)", "verdict": "claim holds",
         "why": f"proven at most {pct(frb)}"},
        {"claim": "maximum error magnitude 0.0024 (absolute)", "verdict": "claim holds",
         "why": f"the largest absolute error is proven between {fa['error_at_least']:.6f} and {fab:.6f} "
                f"(at f = {fa['witness']['f']:.4f}), which is 0.0024 to two figures"},
        {"claim": "absolute error below 0.0025 (Deane, Forbes and Shail)", "verdict": "claim holds",
         "why": f"proven at most {fab:.6f}"}],
    "verdict": "0.33% holds only to rounding; 0.35%, 0.0024 and 0.0025 hold",
})

# ------------------------------------------------------------------ 4. Wheeler single-layer coil
log("Wheeler coil")
wh = {X: run(f"r/l in [0, {X}]", None, None, {"q": (0, X)}, error=Q.wheeler_rel_error) for X in (0.625, 1.25, 1.5)}
w_lo, w_hi = threshold(None, None, "q", 1.25, 1.5, 0.01, error=Q.wheeler_rel_error)
Q1 = round(w_lo - 0.0005, 3)
wq1 = prove(f"within 1% for r/l in [0, {Q1}]", None, None, 0.01, {"q": (0, Q1)}, error=Q.wheeler_rel_error)
Q2 = round(w_hi + 0.0005, 3)
w_over = at(None, None, {"q": Q2}, error=Q.wheeler_rel_error)
log(f"  within 1% up to r/l = {Q1}; at r/l = {Q2} the error is at least {w_over:.6g}")
whm = run("metric form 23r + 25l, r/l in [0, 2.5]", None, None, {"q": (0, 2.5)}, error=Q.wheeler_metric_rel_error)
long_end = at(None, None, {"q": 0.0}, error=Q.wheeler_rel_error)
out["formulas"].append({
    "id": "wheeler-single-layer-coil",
    "formula": "L = r^2 N^2/(9 r + 10 l) microhenries, r and l in inches",
    "exact": "inductance of a single-layer current sheet: L = mu0 pi r^2 N^2 k_N/l with Nagaoka's coefficient "
             "k_N = (4/(3 pi k')) [(k'^2/k^2)(K(m) - E(m)) + E(m) - k], m = k^2 = d^2/(d^2 + l^2), k' = sqrt(1 - m) "
             "(Lorenz's closed form); mu0 = 4 pi 1e-7 H/m",
    "citation": "H. A. Wheeler, 'Simple inductance formulas for radio coils', Proc. IRE 16(10), 1398-1400 (1928), "
                "doi:10.1109/JRPROC.1928.221309",
    "claims": [
        {"wording": "The accuracy is claimed to be within ±1% for b > 0.8a (a = radius, b = length)",
         "source": "D. W. Knight, 'An introduction to the art of solenoid inductance calculation', v0.19 (2013), "
                   "section 8c, reporting Wheeler's own claim (seen)", "claimed_error": 0.01, "r_over_l_max": 1.25},
        {"wording": "This formula is accurate to within 1% for l > 0.8r",
         "source": "Terman, Radio Engineers' Handbook, p. 55, as quoted on sci.electronics.design, 30 Aug 1997 "
                   "(second-hand)", "claimed_error": 0.01, "r_over_l_max": 1.25},
        {"wording": "accuracy ... is also to 1% when the length of the winding is greater than four-fifths times the "
                    "diameter", "source": "Nason, Radio-Craft, May 1932 (rfcafe.com, seen)", "claimed_error": 0.01,
         "r_over_l_max": 0.625},
        {"wording": "accurate within 1% for all values of 2*a/len less than 3",
         "source": "Radiotron Designer's Handbook (1942), as quoted on Usenet, 12 Oct 1997 (second-hand); read here "
                   "with a = radius", "claimed_error": 0.01, "r_over_l_max": 1.5},
        {"wording": "Requires cylinder length ℓ > 0.4 r (metric form L = r^2 N^2/(23 r + 25 ℓ), cm)",
         "source": "Wikipedia, 'Inductor' (seen); no accuracy stated", "r_over_l_max": 2.5}],
    "original_wording": "NOT FOUND: the 1928 paper could not be read; Knight reports its claim as above.",
    "existing_analysis": "Knight (2013, section 8c) tabulates the formula's error against Nagaoka's coefficient "
                         "(about -0.27% in the long-coil limit, -1.4% at l = 0.3 D); this result is a proof of the "
                         "worst error over each stated range.",
    "stated_range": "l > 0.8 r (r/l < 1.25) in most quotations; also l > 0.8 d (r/l < 0.625) and d/l < 3 (r/l < 1.5)",
    "proven_range": "r/l in [0, X], r/l = 0 (the infinitely long coil, the limit) included: k_N is analytic there",
    "error_meaning": "relative error against the current-sheet inductance (no wire-size or spacing corrections, "
                     "which Wheeler's formula also leaves out)",
    "ranges": {f"r/l <= {X}": entry(r) for X, r in wh.items()},
    "metric_form": entry(whm),
    "long_coil_limit": {"r/l": 0, "error_at_least": long_end,
                        "note": "the inch form is low by 0.27% for a very long coil (1/(10 mu0 pi per inch) - 1)"},
    "one_percent_threshold": {"proven_within_1pct_up_to_r_over_l": Q1, "proven_over_1pct_at_r_over_l": Q2,
                              "error_at_least_there": w_over},
    **{k: v for k, v in entry(wh[1.25]).items()},
    "lemmas": [{"range": "all", "statement": "k_N = (4 s/(3 pi)) [pi 2F1(1/2, 3/2; 2; m)/(4 s^2) + E(m) - x/s], "
                "x = d/l, s = sqrt(1 + x^2): analytic at x = 0, so no separate lemma is needed for long coils; each "
                "2F1 is monotone in m (Euler's integral) and enclosed by its end values"}],
    "runs": [*wh.values(), wq1, whm],
    "verdicts": [
        {"claim": "within 1% for l > 0.8 r (Wheeler as reported by Knight; Terman)", "verdict": "claim holds",
         "why": f"proven at most {pct(wh[1.25]['bound'])} for every r/l up to 1.25 (largest at r/l = "
                f"{wh[1.25]['witness']['q']:.3f}, at least {pct(wh[1.25]['error_at_least'])})"},
        {"claim": "within 1% for l > 0.8 d (Nason 1932)", "verdict": "claim holds",
         "why": f"proven at most {pct(wh[0.625]['bound'])} for r/l up to 0.625"},
        {"claim": "within 1% for d/l < 3 (Radiotron Designer's Handbook, second-hand, a read as the radius)",
         "verdict": "claim too optimistic",
         "why": f"proven at least {pct(wh[1.5]['error_at_least'])} at r/l = {wh[1.5]['witness']['q']}; the formula "
                f"stays within 1% only up to r/l = {Q1} (proven), and is proven above 1% at r/l = {Q2}"},
        {"claim": "metric form, l > 0.4 r (Wikipedia, no accuracy stated)", "verdict": "no error claimed: proven errors supplied",
         "why": f"between {pct(whm['error_at_least'], 5)} and {pct(whm['bound'])} (largest at r/l = "
                f"{whm['witness']['q']}); +1.3% even for a very long coil"}],
    "verdict": "original wording not found; the 1% claim for l > 0.8 r holds (proven worst 0.585%)",
})

# ------------------------------------------------------------------ 5. Sato-Ishii cylinder demagnetizing factor
log("Sato-Ishii cylinder")
P0 = 1e-6
si = run(f"p = l/d in [{P0:g}, 100]", Q.demag_cylinder, Q.sato_ishii, {"p": (P0, 100)}, ["p"])
si_small = Q.demag_small_p(P0)
inside = 99.99
si_in = at(Q.demag_cylinder, Q.sato_ishii, {"p": inside})
s_lo, s_hi = threshold(Q.demag_cylinder, Q.sato_ishii, "p", 50, 100, 0.0425)
P1 = round(s_lo - 0.05, 1)
si_ok = prove(f"within 4.25% for p in [{P0:g}, {P1}]", Q.demag_cylinder, Q.sato_ishii, 0.0425, {"p": (P0, P1)}, ["p"])
P2 = round(s_hi + 0.05, 1)
si_over = at(Q.demag_cylinder, Q.sato_ishii, {"p": P2})
limit = float(Q.demag_long_limit().mid())
log(f"  p in (0, {P0:g}] (lemma): {si_small:.3g}; at p = {inside}: {si_in:.6g}; within 4.25% to p = {P1}; "
    f"at p = {P2}: {si_over:.6g}; limit p -> oo: {limit:.6g}")
sib = max(si["bound"], si_small)
out["formulas"].append({
    "id": "sato-ishii-cylinder-demagnetizing-factor",
    "formula": "N ~ 1/[2 (2 n/sqrt(pi)) + 1] = 1/(4 n/sqrt(pi) + 1), n = length/diameter",
    "exact": "magnetometric (volume-averaged) demagnetizing factor of a uniformly magnetized cylinder along its "
             "axis: N_m = 1 - k_N, k_N Nagaoka's coefficient at d/l = 1/n (closed form as for Wheeler; the same "
             "N_m as Chen, Brug and Goldfarb 1991, IEEE Trans. Magn. 27, 3601, and Joseph 1966)",
    "citation": "M. Sato and Y. Ishii, 'Simple and approximate expressions of demagnetizing factors of uniformly "
                "magnetized rectangular rod and cylinder', J. Appl. Phys. 66, 983-985 (1989), doi:10.1063/1.343481",
    "claims": [
        {"wording": "the cylinder is also found to be less than 4.25% for n<100",
         "source": "Sato and Ishii 1989, abstract (seen)", "claimed_error": 0.0425},
        {"wording": "differs from the exact value by less than 4.5%",
         "source": "Roghani et al., arXiv:2501.09353 (seen)", "claimed_error": 0.045}],
    "original_wording": "seen (abstract): 'less than 4.25% for n<100'",
    "formula_note": "the brief for this batch wrote 1/(2 (l/d)/sqrt(pi) + 1); the paper's abstract prints "
                    "1/[2(2n/sqrt(pi)) + 1], which is what is proven here (the other form is off by tens of percent)",
    "stated_range": "0 < n < 100",
    "proven_range": f"n in [{P0:g}, 100] by the box prover (log scale); (0, {P0:g}] by a lemma",
    "proven_upper_bound": sib, "proven_upper_bound_pct": pct(sib),
    "witness_lower_bound": si_in, "witness_lower_bound_pct": pct_down(si_in), "witness_point": {"n": inside},
    "end_value": {"n": 100, "error_at_least": si["error_at_least"],
                  "note": "the error grows with n; n = 100 itself is outside 'n < 100', so the witness is n = 99.99"},
    "over_4.25pct": {"proven_within_up_to_n": P1, "proven_over_at_n": P2, "error_at_least_there": si_over},
    "long_limit": {"value": limit, "note": "exact limit as n -> infinity: 3 pi^(3/2)/16 - 1 (not part of the claim)"},
    "lemmas": [{"range": f"0 < n <= {P0:g}", "bound": si_small,
                "statement": "N_m = 2 integral (J1(s)^2/s) (1 - exp(-2 n s))/(2 n s) ds decreases in n and is at most 1, "
                             "so N_m is in [N_m(delta), 1] and the ratio in [1/(1 + 4 delta/sqrt(pi)), 1/N_m(delta)] "
                             "(nullius.published2a.demag_small_p)"},
               {"range": "all", "statement": "1 - N_m equals Nagaoka's coefficient: the field of uniform M is that "
                "of a current sheet of surface current M, and the field energy (mu0/2) M^2 V (1 - N_m) equals "
                "(1/2) L I^2; cross-checked in the tests against the Bessel-integral definition"}],
    "runs": [si, si_ok],
    "verdicts": [
        {"claim": "less than 4.25% for n < 100 (Sato and Ishii 1989)", "verdict": "claim holds only to rounding",
         "why": f"proven at most {pct(sib)}, but at least {pct(si_in, 5)} at n = {inside}: above 4.25% for n above "
                f"about {P1} to {P2} (proven within 4.25% up to n = {P1}, above it at n = {P2})"},
        {"claim": "less than 4.5% (Roghani et al.)", "verdict": "claim holds", "why": f"proven at most {pct(sib)}"}],
    "verdict": "the paper's 4.25% holds only to rounding (worst 4.2526% as n nears 100)",
})

# ------------------------------------------------------------------ 6. Hertz elliptical contact fits
log("Hertz contact: Brewe-Hamrock 1977 fits and Hamrock-Brewe 1983 forms")
kA = Q.hertz_k_of_alpha(34.869)
kB = Q.hertz_k_of_alpha(2.820)
kC = Q.hertz_k_of_alpha(100.0)


def hrun(label, what, coefs, k_lo, k_hi, alpha_lo, alpha_hi):
    """k_lo, k_hi: (inner, outer) brackets of the exact k at the two ends of the Ry/Rx range (k_lo = (1, 1) at
    Ry/Rx = 1). The box runs over the outer brackets (a slightly larger range: the bound still holds on the stated
    one); the witness is kept inside the inner brackets, so it lies inside the stated range."""
    r = run(label, None, None, {"k": (k_lo[1], k_hi[1])}, error=Q.hertz_error(what, coefs))
    w = r["witness"]["k"]
    if not k_lo[0] <= w <= k_hi[0]:
        w = min(max(w, k_lo[0]), k_hi[0])
        r["error_at_least"] = at(None, None, {"k": w}, error=Q.hertz_error(what, coefs))
        r["witness"] = {"k": w}
    r["witness"]["alpha"] = Q.hertz_alpha_float(w)
    r["alpha_range"] = [alpha_lo, alpha_hi]
    return r


ONE = (1.0, 1.0)
kB = (kB[1], kB[0])                                       # at the lower end the inner bracket is the larger k


H = {}
for what in ("k", "E", "F", "delta"):
    H[("printed", what)] = hrun(f"1977 printed fit, {what}, Ry/Rx in [1, 34.869]", what, Q.BREWE_HAMROCK, ONE, kA, 1, 34.869)
H[("printed", "delta", "no-near-circular")] = hrun("1977 printed fit, delta, Ry/Rx in [2.82, 34.869]", "delta",
                                                   Q.BREWE_HAMROCK, kB, kA, 2.82, 34.869)
H[("2dp", "delta")] = hrun("1977 fit rounded to 2 places, delta, Ry/Rx in [1, 34.869]", "delta", Q.BREWE_HAMROCK_2DP,
                           ONE, kA, 1, 34.869)
H[("2dp", "delta", "no-near-circular")] = hrun("1977 fit rounded to 2 places, delta, Ry/Rx in [2.82, 34.869]", "delta",
                                               Q.BREWE_HAMROCK_2DP, kB, kA, 2.82, 34.869)
H[("1983", "k")] = hrun("1983 k = alpha^(2/pi), Ry/Rx in [1, 100]", "k", "1983", ONE, kC, 1, 100)
H[("1983", "delta")] = hrun("1983 forms, delta, Ry/Rx in [1, 100]", "delta", "1983", ONE, kC, 1, 100)
circ = {"printed": at(None, None, {"k": 1.0}, error=Q.hertz_error("delta", Q.BREWE_HAMROCK)),
        "2dp": at(None, None, {"k": 1.0}, error=Q.hertz_error("delta", Q.BREWE_HAMROCK_2DP))}
K_NEAR = 1.001                                            # a near-circular contact, Ry/Rx just above 1
near = {"Ry/Rx": Q.hertz_alpha_float(K_NEAR), "k": K_NEAR,
        "printed": at(None, None, {"k": K_NEAR}, error=Q.hertz_error("delta", Q.BREWE_HAMROCK)),
        "2dp": at(None, None, {"k": K_NEAR}, error=Q.hertz_error("delta", Q.BREWE_HAMROCK_2DP))}
log(f"  circular contact: {circ}; near-circular (k = {K_NEAR}, Ry/Rx = {near['Ry/Rx']:.5f}): {near}")
hent = lambda r: {**entry(r), "alpha_range": r["alpha_range"]}
pd, pdn = H[("printed", "delta")], H[("printed", "delta", "no-near-circular")]
td, tdn = H[("2dp", "delta")], H[("2dp", "delta", "no-near-circular")]
out["formulas"].append({
    "id": "hertz-contact-brewe-hamrock",
    "formula": "k ~ 1.0339 (Ry/Rx)^0.6360, E ~ 1.0003 + 0.5968 Rx/Ry, F (= K) ~ 1.5277 + 0.6023 ln(Ry/Rx) "
               "(Brewe and Hamrock 1977); k ~ (Ry/Rx)^(2/pi) (Hamrock and Brewe 1983)",
    "exact": "Hertz: the ellipticity k = a/b >= 1 solves Ry/Rx = (k^2 E(m) - K(m))/(K(m) - E(m)), m = 1 - 1/k^2; "
             "the deformation is delta = F [(9/(2 E R)) (W/(pi k E'))^2]^(1/3), so its relative error from the fits "
             "is (F_fit/K)(E/E_fit)^(1/3)(k/k_fit)^(2/3) - 1",
    "citation": "D. E. Brewe and B. J. Hamrock, 'Simplified solution for elliptical-contact deformation between two "
                "elastic solids', J. Lubr. Technol. 99, 485-487 (1977) (NASA TM X-3407, 1976, seen); B. J. Hamrock "
                "and D. E. Brewe, 'Simplified solution for stresses and deformations', J. Lubr. Technol. 105, "
                "171-177 (1983) (NASA TM 82647 preprint, seen)",
    "claims": [
        {"wording": "enable one to calculate easily the point-contact deformation to within 3 percent accuracy",
         "source": "Brewe and Hamrock, NASA TM X-3407 (1976), abstract (seen)", "claimed_error": 0.03,
         "applies_to": "the deformation, not k, E or F"},
        {"wording": "The largest error (-5 percent) in determining delta_p was for the circular contact case. If one "
                    "eliminates the circular contact case, the largest error in determining the contact deformation "
                    "using the curve fit values becomes less than 3 percent.",
         "source": "Brewe and Hamrock, NASA TM X-3407, text after Table I (seen); the table uses the coefficients "
                   "rounded to two decimal places, at ten values of Ry/Rx from 1 to 34.869", "claimed_error": 0.03},
        {"wording": "The agreement between the exact and approximate solutions is indeed quite good",
         "source": "Hamrock and Brewe, NASA TM 82647 (1981 preprint of the 1983 paper), on k = alpha^(2/pi) "
                   "(seen); its Table 1 lists up to 3.81% for k at alpha = 8"}],
    "attribution_note": "the 1.0339 / 0.5968 / 0.6023 fits are from Brewe and Hamrock 1977, not Hamrock and Brewe "
                        "1983 (which uses alpha^(2/pi), 1 + q/alpha, pi/2 + q ln alpha)",
    "stated_range": "Ry/Rx from 1 to 34.869 (k from 1 to about 10), the 1977 fit range; 1 to 100 for the 1983 forms",
    "proven_range": "swept in the exact k (Ry/Rx is an increasing function of k, so a k-interval covers the Ry/Rx "
                    "interval; its ends are proven brackets of the k at Ry/Rx = 2.82, 34.869 and 100)",
    "printed_1977": {w: hent(H[("printed", w)]) for w in ("k", "E", "F", "delta")},
    "printed_1977_delta_from_2.82": hent(pdn),
    "rounded_1977_delta": hent(td), "rounded_1977_delta_from_2.82": hent(tdn),
    "hamrock_brewe_1983": {"k": hent(H[("1983", "k")]), "delta": hent(H[("1983", "delta")])},
    "circular_contact_delta_error": {"printed_coefficients": circ["printed"], "two_decimal_coefficients": circ["2dp"],
                                     "note": "proven lower bounds of the size of the deformation error "
                                             "at Ry/Rx = 1 (circular contact)"},
    "near_circular_delta_error": {**near, "note": "proven lower bounds of the size of the deformation error just "
                                  "above Ry/Rx = 1, where the paper's 'circular case eliminated' reading applies"},
    **entry(pd),
    "lemmas": [{"range": "all", "statement": "Ry/Rx = k^2 2F1(1/2, 1/2; 2; m)/2F1(1/2, 3/2; 2; m) (from E - (1-m)K = "
                "(pi m/4) 2F1(1/2, 1/2; 2; m) and K - E = (pi m/4) 2F1(1/2, 3/2; 2; m)): no 0/0 at k = 1"}],
    "runs": list(H.values()),
    "verdicts": [
        {"claim": "deformation within 3 percent (abstract), printed coefficients, Ry/Rx 1 to 34.869",
         "verdict": "claim too optimistic",
         "why": f"proven at least {pct(pd['error_at_least'])} near circular contact (Ry/Rx = "
                f"{pd['witness']['alpha']:.3f}); the paper itself reports -5% there"},
        {"claim": "less than 3 percent once the circular case is left out, read as every Ry/Rx in (1, 34.869]",
         "verdict": "claim too optimistic",
         "why": "the error is continuous in Ry/Rx, so leaving out the single point Ry/Rx = 1 leaves the near-circular "
                f"cases at about 5%: at Ry/Rx = {near['Ry/Rx']:.4f} the error is at least {pct(near['printed'])} "
                f"(printed coefficients) and {pct(near['2dp'])} (two-decimal coefficients)"},
        {"claim": "less than 3 percent, read as Ry/Rx from 2.82 to 34.869 (the paper's table without the circular row)",
         "verdict": "claim holds",
         "why": f"printed coefficients: between {pct(pdn['error_at_least'])} and {pct(pdn['bound'])}; two-decimal "
                f"coefficients: between {pct(tdn['error_at_least'])} and {pct(tdn['bound'])}"},
        {"claim": "k = alpha^(2/pi) 'quite good' (1983), Ry/Rx 1 to 100", "verdict": "no error claimed: proven errors supplied",
         "why": f"ellipticity between {pct(H[('1983', 'k')]['error_at_least'])} and {pct(H[('1983', 'k')]['bound'])} "
                f"(at Ry/Rx = {H[('1983', 'k')]['witness']['alpha']:.2f}; the paper's own table: 3.81% at 8)"}],
    "verdict": "the 3% deformation claim holds away from near-circular contact (Ry/Rx >= 2.82) and is too "
               "optimistic near it",
})

# Last stage: the one labelling rule. Every entry gets its structured fields, its label and its verdict sentences from
# its own stored numbers (earlier_audits.finish, which uses audit_rule.py); the verdict words typed above are the
# first run's and are replaced here, so a re-run writes the same labels as the published file.
import sys  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import earlier_audits  # noqa: E402
earlier_audits.finish(out, HERE / "results.json")
log("wrote", HERE / "results.json")
