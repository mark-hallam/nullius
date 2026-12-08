# The generalised Einstein relation and the Fermi level, in closed form

**Mark Hallam, with Nullius. 8 December 2026.**

## The result

In a lightly doped semiconductor the diffusion coefficient and the mobility of the carriers are tied by
Einstein's relation, `D/mu = k_B T/e`. In a heavily doped one the carriers are a degenerate gas and the
ratio grows with the carrier density. Device simulators need it at every density. With `u = n/N_c`
(`N_c` the effective density of states) and `v = (3 sqrt(pi) u / 4)^(2/3)`:

```
D/mu = (k_B T/e) * [ M + (C - M) / (1 + (u/7)^5.5) ]

C = 1 + (sqrt 2/4) u + (3/8 - 2 sqrt 3/9) u^2 + (3/8 + 5 sqrt 2/16 - sqrt 6/3) u^3      non-degenerate branch
M = 2 v/3 + pi^2/(18 v)                                                              degenerate branch
```

is **within 0.04% at every carrier density**.

The reduced Fermi level itself, `eta = (E_F - E_c)/(k_B T)`, follows the same way:

```
eta = w [ln u + A1 u + A2 u^2 + A3 u^3 + A4 u^4] + (1 - w) [v - pi^2/(12 v)],     w = 1/(1 + (u/10)^7)

A1 = sqrt 2/4      A2 = 3/16 - sqrt 3/9      A3 = 1/8 + 5 sqrt 2/48 - sqrt 6/9
A4 = 1585/6912 + 5 sqrt 2/32 - 5 sqrt 3/24 - sqrt 5/25
```

with an error below `0.00002 * max(1, |eta|)`; its derivative `d eta/d ln u` gives `D/mu` to 0.0045%, so
one function serves both and the two stay thermodynamically consistent.

## How this compares with what is used

The classical series is Joyce and Dixon's (Applied Physics Letters 31, 354, 1977). The radicals
through `A4`, including `1585/6912`, are printed in Laine's Aalto thesis (2014) and cited to that
letter. The degenerate branch is the Sommerfeld expansion. Nilsson's 1973 formula, on the range used
in the verification script, misses the level by up to 0.006 and the Einstein ratio by 0.8% when this
project differentiates it. Chang and Izabelle (Journal of Applied Physics 65, 2162, 1989) state a
fractional error of 0.05% in `F_(-1/2)`. Van Cong and Debiais (1993) state a relative error of
`2.11e-4` in `eta`. Antia (1993) and Fukushima (2015) are tighter still, and they are tables of
coefficients. Those PDFs were not remeasured here. The switches `(u/7)^5.5` and `(u/10)^7`, and the
Einstein ratio written out as the differentiated Joyce–Dixon polynomial, were not found in the
sources checked on 8 December 2026. This is a short formula with those ends. It is not a record
against Nilsson alone.

## What is exact in it

Every number in the two branches. The non-degenerate branch is the Joyce-Dixon series with its
coefficients in exact form, `D/mu = (k_B T/e)(1 + sum_k k A_k u^k)`; the degenerate branch is the
Sommerfeld expansion, `eta = v - pi^2/(12 v) - ...`, an asymptotic series. Only the two numbers in each
switch were chosen to minimise the largest error. The accuracy relies on the two branch errors having
opposite signs where they meet, so the switch numbers must be used as written.

## The proof

1. **Nullius, three gates** (`nullius judge einstein-relation candidates/einstein_relation.json`, law `D6`).
   - *Lean:* dimensionally homogeneous; certificate
     [`einstein-relation-certificate.lean`](einstein-relation-certificate.lean). The same gate rejects
     the law written with `n` in place of `n/N_c`.
   - *Data:* 80 exact points, `n/N_c` from 0.001 to 1000, fitted on 40 and scored on 40.
   - *Simulation:* largest error over 400 exact points, 0.037% (the bar is 0.1%); and far out in each
     limit the law's deviation from `k_B T/e` and from `(k_B T/e)(2 v/3)` matches the exact deviation.
   - The same gates kill the classical relation, the degenerate limit and each branch alone.
2. **Independent verification** (`python scripts/verify_einstein_relation_law.py`, about two minutes; no
   referee code, 30-digit arithmetic): the series coefficients in exact form, both closed forms on
   20,000 points from `eta = -40` to `2000`, and the published formulas. A second, separately written
   40-digit check on 5,000 points gives the same 0.037% and 0.0045%.

## Scope

A parabolic band; no band-gap narrowing or band tails, which matter at the highest dopings.

## How it was found

By the method of the [Lorenz number](lorenz-seebeck.md). The derivation was run by an AI investigator
working to a written brief, and the headline numbers were recomputed independently before the gates
were run.

## Citation

Mark Hallam, *The generalised Einstein relation and the Fermi level, in closed form*, Nullius,
8 December 2026. https://github.com/mark-hallam/nullius/blob/main/docs/findings/einstein-relation.md
