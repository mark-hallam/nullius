# The generalised Einstein relation and the Fermi level: a closed form built from the exact series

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

## How this compares with what exists

**This is not a new capability.** Chang and Izabelle (*Journal of Applied Physics* 65, 2162, 1989) give
full-range closed forms for the Fermi level and for `F_-1/2` in terms of `u`, with stated maximum errors
of 0.033% and 0.05%. The second gives `D/mu` to 0.05% at every carrier density, against 0.037% for the
direct formula above. For the Fermi level the formula here is closer on the relative error used in this
write-up, and its derivative gives `D/mu` to 0.0045%. Only the abstract of that paper could be read.
Van Cong and Debiais (1993) state a relative error of `2.11e-4` in `eta`.

The classical series is Joyce and Dixon's (Applied Physics Letters 31, 354, 1977). The radicals through
`A4`, including `1585/6912`, are printed in Laine's Aalto thesis (2014). For `D/mu` the classical
series is also Kroemer's (*IEEE Transactions on Electron Devices* 25, 850, 1978). Nilsson's full-range
forms (1973, 1978), as transcribed from later reviews and differentiated here, miss `eta` by 0.006 to
0.011. Antia (1993) and Fukushima (2015) are tighter still, and they are tables of coefficients.
AlQurashi and Selvakumar (2020) give a closed-form doping-dependent `D/mu`. The switches `(u/7)^5.5`
and `(u/10)^7` were not found in the sources checked on 8 December 2026.

What this write-up adds is a formula built only from the two exact series and one two-number switch,
with the other numbers exact, whose derivative is consistent with it.

## What is exact in it

Every number in the two branches. The non-degenerate branch is the Joyce-Dixon and Kroemer series with
its coefficients in exact form, `D/mu = (k_B T/e)(1 + sum_k k A_k u^k)`; the degenerate branch is the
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
