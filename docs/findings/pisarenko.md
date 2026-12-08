# The Pisarenko relation in one formula: the Seebeck coefficient from the carrier density

**Mark Hallam, with Nullius. 8 December 2026.**

## The result

How the Seebeck coefficient falls as a semiconductor is doped is the curve every thermoelectrics paper
plots. For a single parabolic band with acoustic-phonon scattering it depends on the carrier density `n`
only through `p = n / N_c`, where `N_c = 2 (2 pi m_d k_B T / h^2)^(3/2)` is the effective density of
states. With `t = (3 sqrt(pi) p / 4)^(2/3)`:

```
S = (k_B/e) * [ C + (M - C) / (1 + (9.04 / p)^7) ]

C = 2 - ln p + p (0.146447 + 0.036502 p) / (1 + 0.336092 p + 0.013859 p^2)     lightly doped branch
M = (pi^2 / (3 t)) * (1 + pi^2 / (12 t^2))                                      heavily doped branch
```

gives the Seebeck coefficient to **within 0.04% for every carrier density**.

Two textbook formulas cover the two ends. The nondegenerate form, `S = (k_B/e)(2 - ln p)`, is within
1% only above about 300 µV/K; the degenerate (Mott) form, `S = (k_B/e) pi^2/(3 t)`, only below about
32 µV/K. Where thermoelectric materials work, in between, the better of the two is wrong by up to 13%
(at 145 µV/K) on this grid. Novitskii and Mori (*Materials Today Physics* 58, 101845, 2025) already
describe that gap, and they find no evidence that Pisarenko published the formula. They trace it to
Bronstein, 1932–33. That paper was not opened. Zhu et al. (*npj Computational Materials* 7, 116, 2021)
print `s = ln(1.075 + e^2/p)`. On this grid that expression is within 0.22% above 56 µV/K and 1.7%
near 28 µV/K, and it does not tend to the degenerate limit.

## What is exact in it

**Lightly doped.** `s = S e/k_B = 2 - ln p + d1 p + d2 p^2 + d3 p^3 + ...` with

```
d1 = (2 - sqrt 2)/4      d2 = (-55 + 18 sqrt 2 + 16 sqrt 3)/144      d3 = (16 - 29 sqrt 2 - 8 sqrt 3 + 16 sqrt 6)/144
```

The textbook nondegenerate formula is the first two terms. The four numbers in `C` are the Pade form of this series
carried to `d4`: derived, not fitted, and with no pole for any positive `p`.

**Heavily doped.** `s = (pi^2/(3 t)) (1 + pi^2/(12 t^2) + 7 pi^4/(360 t^4) + ...)`. The degenerate form is
its first term.

Only the two numbers in the switch, `9.04` and `7`, were chosen to minimise the largest error.

## The other direction

The carrier density from a measured Seebeck coefficient, `n = N_c (2/sqrt(pi)) P(s)`, has a closed form
by the same method, within 0.07%:

```
P(s) = C + (M - C) / (1 + (2 sinh(s/2) / 0.84)^7),   u = exp(2 - s)

C = (sqrt(pi)/2) u (1 + c2 u + c3 u^2 + c4 u^3)
M = (2/3) (pi^2/(3 s))^(3/2) (1 + 9 s^2/(8 pi^2))
c2 = (2 - sqrt 2)/4,  c3 = (13 - 18 sqrt 2 + 8 sqrt 3)/72,  c4 = (-5 - 11 sqrt 2 + 12 sqrt 3)/72
```

This direction is fragile: between 34 and 156 µV/K neither branch is within 0.1% and the switch is
cancelling opposite errors, so changing `0.84` by 1% raises the error to 0.24%. The formula for `S(n)`
above is the robust one (0.08% under the same change), and it is the one recorded in Nullius.

## The proof

1. **Nullius, three gates** (`nullius judge pisarenko candidates/pisarenko.json`, law `P6`).
   - *Lean:* dimensionally homogeneous; certificate [`pisarenko-certificate.lean`](pisarenko-certificate.lean).
     The same gate rejects the law written with `ln n` in place of `ln(n/N_c)`.
   - *Data:* 80 exact points, `n/N_c` from 0.001 to 1000, fitted on 40 and scored on 40.
   - *Simulation:* largest error over 400 exact points, 0.039% (the bar is 0.1%); and at `n/N_c` = 1e-6,
     1e-8, 1e3 and 1e4 the law's deviation from the textbook limit matches the exact deviation to
     better than 0.02%.
   - The same gates kill both textbook formulas and each branch alone.
2. **Independent verification** (`python scripts/verify_pisarenko_law.py`, about two minutes; no
   referee code, 40-digit arithmetic): the series coefficients in exact form, both closed forms on
   3,499 points, and the two textbook formulas. A second, separately written check on 5,000 points
   gives the same 0.039%.

## Scope and prior art

One parabolic band, acoustic-phonon scattering. `n` here is the true carrier density; to start from a
Hall measurement, multiply the Hall density by the [Hall factor](hall-factor.md).

The two limiting formulas and the 13% gap between them are known (Novitskii and Mori, 2025). Zhu et al.
(2021) already give one formula for `S(n)`, and it has the wrong degenerate limit. The reverse
direction, carrier density or effective mass from `S`, is the 2022 formula, at about 2.7% on this grid.
The degenerate series is the standard Sommerfeld expansion. `(2 - sqrt(2))/4` equals Unger's published
coefficient in an approximation to `F_(1/2)`; printing it as the coefficient of `p` in
`s - (2 - ln p)` was not found. The higher radicals and the switches `9.04` and `0.84` were not found
in the sources checked on 8 December 2026. Those coefficients follow from known Fermi-integral series,
so that absence is weak evidence, and it is not a claim of priority. Novitskii and Mori's paper and the 2026
*Energy and Environmental Science* paper "Effective mass model for thermoelectrics" were read in full;
neither contains the series or a formula for the whole range. Their supplements were read as well and contain neither.

## How it was found

By the method of the [Lorenz number](lorenz-seebeck.md): exact branches at each end, one switch, and
Nullius's gates as referee. The derivation was run by an AI investigator working to a written brief,
and the headline numbers were recomputed independently before the gates were run.

## Citation

Mark Hallam, *The Pisarenko relation in one formula*, Nullius, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/pisarenko.md
