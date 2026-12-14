# Proven errors of five formulas in everyday use

Nullius 0.11.0, 10 December 2026.

**Index: 142 audits in five batches, one labelling rule (14 December 2026).**

| Batch | Folder | Audits | What |
|---|---|---|---|
| 1 | this folder | 5 | spectroscopy, groundwater testing, heat transfer, pipe flow |
| 2a | `batch-2a/` | 6 | duct flow, torsion, field emission, coils, magnets, bearing contact |
| 2b | `batch-2b/` | 8 | water waves, galaxy profiles, colloids, heat exchangers |
| 3 | `batch-3/` | 14 | gravitational waves, DNA stretching, epidemics (11 formulas) and 3 certified constants |
| 4 | `batch-4/` | 109 | handbook formulas, pipe friction, heat transfer, pendulums, coils and more; every entry's sources opened by an independent checker |
| | | **142** | 33 in batches 1 to 3, 109 in batch 4 |

Every label in every batch is derived by code from one rule: `audit_rule.py` in this folder (the website's copy,
`tools/audit_rule.py` in the ledger repository, is byte-identical and is checked against it; the rule in words is
`label_rule` in `batch-4/results.json`). Each of the five proof scripts ends by applying it: the four earlier ones
through `earlier_audits.py`, which holds the structured claim data of the 33 earlier audits, and
`batch-4/prove_published4.py` directly. `build_reports.py` writes the `report.html` beside every `results.json`
from that file alone. `python earlier_audits.py --check` and `python build_reports.py --check` exit non-zero if a
results file or a report page is not exactly what its script gives.

These five approximations are used every day in spectroscopy, groundwater testing, heat transfer and pipe flow.
For each one, on the range its users quote, Nullius proves two things against the exact definition:

- a ceiling the error never exceeds anywhere in that range;
- a named input where the error is shown to reach at least a stated size.

The proofs use interval (ball) arithmetic with Arb, through `nullius.certify.prove_ratio`, plus short written
lemmas for the parts of a range that run to 0 or to infinity. Errors are relative: approximation divided by exact,
minus one.

| Formula | Range | Proven worst error | Claim quoted for it | Verdict on that claim |
|---|---|---|---|---|
| Olivero–Longbothum Voigt line width | all f_L/f_G | 0.023666% to 0.02368% | 0.02%; "less than 0.01%"; "about 0.01 per cent" | too optimistic: the 0.02% figure (Wikipedia's wording, not read in the paper) rounds to it but is 18% above; the two 0.01% claims are too optimistic |
| Cooper–Jacob well-test approximation | u ≤ 0.05 | 2.0003% to 2.002% | "less than 2%" | holds only to rounding |
| Cooper–Jacob well-test approximation | u ≤ 0.1 | 5.3506% to 5.354% | "less than 5%" | holds only to rounding |
| One-term series, plane wall, at the centre | Bi 0.01–100, Fo ≥ 0.2 | 1.8156% to 1.817% | "under 2 percent" | holds |
| One-term series, plane wall, at the surface | Bi 0.01–100, Fo ≥ 0.2 | 3.6522% to 3.655% | "under 2 percent" | too optimistic if read as a share of the temperature; holds if read as a share of the starting difference |
| Swamee–Jain friction factor | Re 5,000–10^8, ε/D ≤ 0.01 | 2.8279% to 2.83% | "1%" | too optimistic (no checkable source for the 1%) |
| Haaland friction factor | Re 4,000–10^8, ε/D ≤ 0.05 | 1.4236% to 1.425% | "up to 1.5%" | holds |

**What is new here:** the proofs. We found no earlier interval-arithmetic proof of the error of any of these
formulas. The sizes of several errors had already been measured by others; for example, Wang et al. (2022) measure
0.0237% for the Voigt formula in the same paper that states "less than 0.01%".

**What is not claimed:** none of the original papers could be read (all are paywalled), so these results test the
claims as later textbooks, reviews and papers quote them, each with its source in `results.json`. Nothing here says
an original author was wrong. Where a claim can be read two ways (the heat-transfer rule), both readings are
proved and reported.

Files:

- `results.json`: every claim with its exact wording and source, the stated range, the proven ceiling, the
  witness point and value, and the verdict.
- `report.html`: the same, in plain English (written from `results.json` by `build_reports.py`).
- `prove_published.py`: re-runs every proof (about 5 minutes), applies the labelling rule and rewrites
  `results.json`.
- The exact definitions are in `nullius/published.py`; the prover is in `nullius/certify.py`; the tests are in
  `tests/test_prove_ratio.py`. Each test also checks that a deliberately spoiled formula is refused.

## Batch 2: fourteen more formulas (Nullius 0.12.0, 10 December 2026)

Same method, same two-sided results. Folders `batch-2a/` (duct flow, torsion, field emission, coils, magnets,
bearing contact) and `batch-2b/` (water waves, galaxy profiles, colloids, heat exchangers) each hold `results.json`,
`report.html` and a script that re-runs every proof. Exact definitions: `nullius/published2a.py`, `nullius/published2b.py`.

| Formula | Range | Proven worst error | Claim quoted for it | Verdict on that claim |
|---|---|---|---|---|
| Shah–London duct fRe | aspect 0–1 | 0.063334% to 0.06337% | 0.05% (usually quoted); 0.1% | 0.05% too optimistic; 0.1% holds |
| Roark rectangle torsion | b/a 0–1 | 0.48784% to 0.4881% | "not greater than 4%" | holds |
| Forbes barrier function v(f) | f 0–1 | 0.33179% to 0.332% | "within 0.33%" | holds only to rounding |
| Wheeler coil | l > 0.8 r | 0.58472% to 0.5851% | "within ±1%" | holds |
| Wheeler coil | r/l < 1.5 | 1.1263% to 1.127% | "within 1%" | too optimistic |
| Sato–Ishii cylinder demagnetizing factor | n < 100 | 4.2525% to 4.255% | "less than 4.25%" | holds only to rounding |
| Brewe–Hamrock contact deformation | Ry/Rx 1–34.9 | 5.4063% to 5.41% (at Ry/Rx = 1) | "within 3 percent" | too optimistic near round contacts; holds from Ry/Rx = 2.82 |
| Fenton–McKee wavelength | all depths | 1.6584% to 1.66% | "always better than 1.7%" | holds |
| Hunt (six coefficients) | all depths | 0.18549% to 0.1856% | no figure | proven error supplied |
| Guo (m = 2.4908) | all depths | 0.75711% to 0.7575% | 0.75% | slightly too optimistic |
| Ciotti–Bertin b_n, series to n^-2 | n ≥ 1 | 3.8511e-6 to 3.854e-6 | "smaller than ≃ 10^-6" | too optimistic |
| Ciotti–Bertin full printed series | n > 0.36 | 0.052972% to 0.053% | "better than 10^-4" | too optimistic |
| Capaccioli b_n | 0.5 < n < 10 | 2.9787% to 2.981% | no figure | proven error supplied |
| MacArthur et al. b_n | 0.1 ≤ n ≤ 0.36 | relative 4.1292% to 4.132%; absolute 0.0015591 to 0.00156 | "better than two parts in 10^3" | too optimistic if relative; holds if absolute |
| Ohshima, Henry's function | all ka | 0.96568% to 0.9662% | "less than 1%" | holds |
| Paterson LMTD | ratio 1–10 | 0.8409% to 0.8414% | within 1% | holds |
| Underwood LMTD | ratio 1–27 | 1.4103% to 1.412% | about 1% | too optimistic: it rounds to 1% but is 41% above |
| Chen LMTD | ratio 1–10 | 2.7042% to 2.706% | no figure | proven error supplied |

A side result, a deduction rather than a proof: the n^-3 and n^-4 coefficients printed by Ciotti and Bertin do not fit
the exact b_n (at n = 1000 the proven remainder matches the coefficients already published by Choi 1994, not the
printed ones). Where an original paper could be read the claim is quoted from it; otherwise it is tested as later
sources quote it, and no original author is said to be wrong. `results.json` in each folder records which.

## Batch 3: gravitational waves, DNA stretching, epidemics and three constants (Nullius 0.15.0, 11 December 2026)

Folder `batch-3/` (results, report and a script that re-runs every proof); exact definitions in `nullius/published3.py`.

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Mandel 2021 merger-time fit | e0 0–0.99999 | 2.8032% to 2.805% | "within 3%" | holds |
| Same fit as reprinted with e^100 (Iorio et al. 2022) | same | 6.2215% to 6.225% | "within 3%" | as printed (correction case): with e^1000 in place of the printed e^100, which is Mandel's own formula, 2.8032% to 2.805%, which meets the 3% |
| Peters near-circular form | e0 0–0.15 | 2.137% to 2.139% | "below approximately 2%" | holds only to rounding |
| Zwick 2020 correction | e0 0–0.9999 | 11.847% to 11.86% | "≲10 per cent" | too optimistic: 18% above, with no agreement at the digits quoted |
| Lu fit | all e0 | 0.91281% to 0.9133% | "< 1%" | holds |
| Marko–Siggia worm-like chain | force 0–100 kT/Lp | 16.659% to 16.67% | "17% at its worst"; "about 15%" | 17% holds; 15% too optimistic |
| Bouchiat 1999 worm-like chain | force 0–100 kT/Lp | 0.3421% to 0.3423% | "0.01%" | too optimistic at low force (34 times); holds on force 10–100 |
| Petrosyan 2017 worm-like chain | force 0–100 kT/Lp | 0.85961% to 0.8601% | "less than 0.9%" | holds |
| Turkyilmazoglu SIR peak time | R0 1.52–20 | 3.6455% to 3.648% | "more accurate than 4.3%" | holds on this region |

Constants, proven: Randles–Sevcik peak 0.446294694844991122686… (0.4463 correct as printed); Blasius f''(0) =
0.33205733621519629893718… (±6e-29); Thomas–Fermi y'(0) between −1.5880710226113753128 and −1.5880710226113753126
(the printed −1.5880659888 is wrong from the 6th digit). Ranges not proven (DNA stretching above force 100, the
epidemic peak below R0 1.52, the Zwick fit above e0 0.9999) are reported as measured in `results.json`.

## One labelling rule, and batch 4 (14 December 2026)

Every verdict in the tables above is now the label that one published rule gives its numbers, applied by code
(q the quoted figure, u one unit in its last quoted digit, [W, B] the proven interval): **holds** if B <= q;
**holds only to rounding** if B agrees with q at the digits quoted and is also within 10% of it; **slightly too
optimistic** if the proven excess is at most a tenth of q; **too optimistic** otherwise; **as printed (correction
case)** where one named change to the formula as printed meets the quoted figure; **proven error supplied** where no
figure is quoted. The rule in full is `label_rule` in `batch-4/results.json`, and the code that applies it to all
142 audits is `audit_rule.py` in this folder; folder `batch-4/` holds the 109 audits of batch 4 (handbook formulas,
pipe friction, heat transfer, pendulums, coils and more), each with its sources opened by an independent checker.

Applied to the batches above, the rule changed these labels (no proven ceiling changed; the stored lower bounds were lowered by one unit in the last binary place, to the value the engine now computes with downward rounding, and no printed figure changed with them): the 0.02% quoted for the
Voigt width (a later source's figure) and Underwood's "about 1%" are too optimistic, not "holds only to rounding":
each rounds to the quoted figure but passes it by more than a tenth; Zwick's "≲10 per cent" is too optimistic, not
slightly so; Cooper–Jacob's "less than 5%" for u < 0.10 holds only to rounding (7% above, at one quoted digit); the
"within a few %" of the bare (1 - e^2)^(7/2) rule quotes no figure, so its proven error is supplied and nothing is
judged; the reprint of Mandel's fit with e^100 is a correction case; the measured 0.75% of Guo's formula with
m = 2.4901, read on the wavenumber, holds only to rounding; Lienhard's "less than 0.1%" for a slab is judged on the
absolute error of Theta, the measure that reproduces the book's own thresholds, where it holds; and Flyvbjerg's
measured "1% error near r = 0.05" for Bouchiat's formula, given as a weakness and perhaps in another measure of
error, is not judged. The "under 2 percent" sentence of the heat-transfer rule was read in Cengel's book by the
independent checker of batch 4, so it is now judged as an original statement.

Each `results.json` now carries, for every entry, `category` (its label), `judged` (the numbers behind each claim's
label) and verdict sentences written from the stored numbers, with lower bounds rounded down and ceilings rounded
up; some lower bounds in the sentences and in the tables above had been printed rounded to the nearest figure.
Where an entry holds several results, `headline_result` names the one its label rests on, and the entry's
`witness_lower_bound` and `proven_upper_bound` are that result's.
