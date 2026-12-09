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
