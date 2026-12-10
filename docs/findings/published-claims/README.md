# Proven errors of five formulas in everyday use

Nullius 0.11.0, 10 December 2026.

These five approximations are used every day in spectroscopy, groundwater testing, heat transfer and pipe flow.
For each one, on the range its users quote, Nullius proves two things against the exact definition:

- a ceiling the error never exceeds anywhere in that range;
- a named input where the error is shown to reach at least a stated size.

The proofs use interval (ball) arithmetic with Arb, through `nullius.certify.prove_ratio`, plus short written
lemmas for the parts of a range that run to 0 or to infinity. Errors are relative: approximation divided by exact,
minus one.

| Formula | Range | Proven worst error | Claim quoted for it | Verdict on that claim |
|---|---|---|---|---|
| Olivero–Longbothum Voigt line width | all f_L/f_G | 0.02367% to 0.02368% | 0.02%; "less than 0.01%"; "about 0.01 per cent" | holds only to rounding; the two 0.01% claims are too optimistic |
| Cooper–Jacob well-test approximation | u ≤ 0.05 | 2.0003% to 2.002% | "less than 2%" | holds only to rounding |
| Cooper–Jacob well-test approximation | u ≤ 0.1 | 5.351% to 5.354% | "less than 5%" | too optimistic |
| One-term series, plane wall, at the centre | Bi 0.01–100, Fo ≥ 0.2 | 1.8156% to 1.817% | "under 2 percent" | holds |
| One-term series, plane wall, at the surface | Bi 0.01–100, Fo ≥ 0.2 | 3.652% to 3.655% | "under 2 percent" | too optimistic if read as a share of the temperature; holds if read as a share of the starting difference |
| Swamee–Jain friction factor | Re 5,000–10^8, ε/D ≤ 0.01 | 2.828% to 2.83% | "1%" | too optimistic (no checkable source for the 1%) |
| Haaland friction factor | Re 4,000–10^8, ε/D ≤ 0.05 | 1.4237% to 1.425% | "up to 1.5%" | holds |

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
- `report.html`: the same, in plain English.
- `prove_published.py`: re-runs every proof (about 5 minutes) and rewrites `results.json`.
- The exact definitions are in `nullius/published.py`; the prover is in `nullius/certify.py`; the tests are in
  `tests/test_prove_ratio.py`. Each test also checks that a deliberately spoiled formula is refused.

## Batch 2: fourteen more formulas (Nullius 0.12.0, 10 December 2026)

Same method, same two-sided results. Folders `batch-2a/` (duct flow, torsion, field emission, coils, magnets,
bearing contact) and `batch-2b/` (water waves, galaxy profiles, colloids, heat exchangers) each hold `results.json`,
`report.html` and a script that re-runs every proof. Exact definitions: `nullius/published2a.py`, `nullius/published2b.py`.

| Formula | Range | Proven worst error | Claim quoted for it | Verdict on that claim |
|---|---|---|---|---|
| Shah–London duct fRe | aspect 0–1 | 0.06333% to 0.06337% | 0.05% (usually quoted); 0.1% | 0.05% too optimistic; 0.1% holds |
| Roark rectangle torsion | b/a 0–1 | 0.4878% to 0.4881% | "not greater than 4%" | holds |
| Forbes barrier function v(f) | f 0–1 | 0.3318% to 0.332% | "within 0.33%" | holds only to rounding |
| Wheeler coil | l > 0.8 r | 0.5847% to 0.5851% | "within ±1%" | holds |
| Wheeler coil | r/l < 1.5 | 1.126% to 1.127% | "within 1%" | too optimistic |
| Sato–Ishii cylinder demagnetizing factor | n < 100 | 4.2526% to 4.255% | "less than 4.25%" | holds only to rounding |
| Brewe–Hamrock contact deformation | Ry/Rx 1–34.9 | 5.406% to 5.41% (at Ry/Rx = 1) | "within 3 percent" | too optimistic near round contacts; holds from Ry/Rx = 2.82 |
| Fenton–McKee wavelength | all depths | 1.6585% to 1.66% | "always better than 1.7%" | holds |
| Hunt (six coefficients) | all depths | 0.1855% to 0.1856% | no figure | proven error supplied |
| Guo (m = 2.4908) | all depths | 0.7571% to 0.7575% | 0.75% | slightly too optimistic |
| Ciotti–Bertin b_n, series to n^-2 | n ≥ 1 | 3.851e-6 to 3.854e-6 | "smaller than ≃ 10^-6" | too optimistic |
| Ciotti–Bertin full printed series | n > 0.36 | 0.05297% to 0.053% | "better than 10^-4" | too optimistic |
| Capaccioli b_n | 0.5 < n < 10 | 2.9788% to 2.981% | no figure | proven error supplied |
| MacArthur et al. b_n | 0.1 ≤ n ≤ 0.36 | relative 4.13%; absolute 0.00156 | "better than two parts in 10^3" | too optimistic if relative; holds if absolute |
| Ohshima, Henry's function | all ka | 0.9657% to 0.9662% | "less than 1%" | holds |
| Paterson LMTD | ratio 1–10 | 0.8409% to 0.8414% | within 1% | holds |
| Underwood LMTD | ratio 1–27 | 1.4104% to 1.412% | about 1% | holds only to rounding |
| Chen LMTD | ratio 1–10 | 2.704% to 2.706% | no figure | proven error supplied |

A side result, a deduction rather than a proof: the n^-3 and n^-4 coefficients printed by Ciotti and Bertin do not fit
the exact b_n (at n = 1000 the proven remainder matches the coefficients already published by Choi 1994, not the
printed ones). Where an original paper could be read the claim is quoted from it; otherwise it is tested as later
sources quote it, and no original author is said to be wrong. `results.json` in each folder records which.

## Batch 3: gravitational waves, DNA stretching, epidemics and three constants (Nullius 0.15.0, 11 December 2026)

Folder `batch-3/` (results, report and a script that re-runs every proof); exact definitions in `nullius/published3.py`.

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Mandel 2021 merger-time fit | e0 0–0.99999 | 2.803% to 2.805% | "within 3%" | holds |
| Same fit as reprinted with e^100 (Iorio et al. 2022) | same | 6.222% to 6.225% | "within 3%" | the reprint's exponent breaks the claim |
| Peters near-circular form | e0 0–0.15 | 2.137% to 2.139% | "below approximately 2%" | holds only to rounding |
| Zwick 2020 correction | e0 0–0.9999 | 11.85% to 11.86% | "≲10 per cent" | slightly too optimistic |
| Lu fit | all e0 | 0.9128% to 0.9133% | "< 1%" | holds |
| Marko–Siggia worm-like chain | force 0–100 kT/Lp | 16.66% to 16.67% | "17% at its worst"; "about 15%" | 17% holds; 15% too optimistic |
| Bouchiat 1999 worm-like chain | force 0–100 kT/Lp | 0.3421% to 0.3423% | "0.01%" | too optimistic at low force (34 times); holds on force 10–100 |
| Petrosyan 2017 worm-like chain | force 0–100 kT/Lp | 0.8596% to 0.8601% | "less than 0.9%" | holds |
| Turkyilmazoglu SIR peak time | R0 1.52–20 | 3.646% to 3.648% | "more accurate than 4.3%" | holds on this region |

Constants, proven: Randles–Sevcik peak 0.446294694844991122686… (0.4463 correct as printed); Blasius f''(0) =
0.33205733621519629893718… (±6e-29); Thomas–Fermi y'(0) between −1.5880710226113753128 and −1.5880710226113753126
(the printed −1.5880659888 is wrong from the 6th digit). Ranges not proven (DNA stretching above force 100, the
epidemic peak below R0 1.52, the Zwick fit above e0 0.9999) are reported as measured in `results.json`.
