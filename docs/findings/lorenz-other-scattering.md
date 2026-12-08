# The Lorenz number from the Seebeck coefficient for other scattering mechanisms

**Mark Hallam, with Nullius. 8 December 2026.**

## The result

The formula in general use for the Lorenz number (Kim et al. 2015) and its
[closed-form replacement](lorenz-seebeck.md) assume that electrons are scattered by acoustic phonons.
When the relaxation time goes as `tau ~ E^(lam - 1/2)` with `lam = 1` (polar-optical-like) or `lam = 2`
(ionised impurities, which dominate in heavily doped semiconductors at low temperature), the Lorenz
number behaves differently: it ends at 3 or at 4 `(k_B/e)^2` instead of 2, and for `lam = 2` it *rises*
with the Seebeck coefficient. The acoustic formula is then wrong by up to 33% and 50%.

With `s = |S| e / k_B` and `L = (k_B/e)^2 [ C + (M - C) / (1 + (sinh(s)/a)^m) ]`:

| | `lam = 1`, `u = exp(3 - s)` | `lam = 2`, `u = exp(4 - s)` |
|---|---|---|
| metallic branch `M` | `pi^2/3 - s^2/5` | `pi^2/3 + s^2/15 + 16 s^4/(225 pi^2)` |
| classical branch `C` | `3 + (13/1728) u^2 / (1 + (11/52) u)` | `4 - u/8 + (347/15552) u^2 / (1 + (701/2776) u)` |
| switch `a`, `m` | 0.864, 5.88 | 3.16, 4.6 |
| largest error, any S | **0.014%** | **0.056%** |

## What is exact in it

**The relation is single-valued.** For both mechanisms the Seebeck coefficient falls steadily as the
band fills, so the Lorenz number is a function of it. (The metallic polynomial below turns back at
`s = pi/sqrt(3)`, but it has stopped being accurate long before.)

**Semiconductors** (exact rational coefficients):

```
lam = 1:   L (e/k_B)^2 = 3 + 0 u + (13/1728) u^2 - (11/6912) u^3 + ...
lam = 2:   L (e/k_B)^2 = 4 - u/8 + (347/15552) u^2 - (701/124416) u^3 + ...
any lam:   L (e/k_B)^2 = (lam + 2) + (lam + 2)(1 - lam) 2^(-(lam + 3)) u + ...,   u = exp(lam + 2 - s)
```

For `lam = 1` the first-order term vanishes identically. The classical branches above are these series
with their tails resummed.

**Metals.** For whole-number `lam` the Fermi-Dirac integrals are polynomials up to exponentially small
terms. For `lam = 1`: `s = 2 pi^2 eta/(3 eta^2 + pi^2)` and
`L (e/k_B)^2 = pi^2 (15 eta^4 + 6 pi^2 eta^2 + 7 pi^4) / (5 (3 eta^2 + pi^2)^2) = pi^2/3 - s^2/5 + ...`.
For `lam = 2`: `L (e/k_B)^2 = pi^2/3 + s^2/15 + 16 s^4/(225 pi^2) - ...`. In general the leading
correction is `(3 lam - 5)/(5 (lam + 1)) s^2`, which changes sign at `lam = 5/3`.

## What exists already

- The classical limits 3 and 4 and the rise of `L` with `S` for ionised impurities: Kim et al. 2015 and
  Wang, Askarpour, Maassen and Lundstrom (arXiv:1710.03711).
- The general first-order classical coefficient and the general leading metallic coefficient above:
  Das Sarma and Lin, arXiv:2610.41101 (30 October 2026), Eqs. 101 and 96, written there in the fugacity
  and in `T/E_F`; they derive the sign change (at their `s = 8/3`, which is `lam = 5/3`). Here the two
  are rewritten in the Seebeck coefficient.

A literature search on 8 December 2026 did not find the second- and third-order classical coefficients,
the metallic branches as polynomials in the Seebeck coefficient, or a Seebeck-based closed form for
either mechanism. That is not a claim of priority.

Only the two numbers in each switch were chosen to minimise the largest error.

## A single formula in the scattering exponent

Interpolating the three laws (`lam = 0, 1, 2`) with quadratic weights, each evaluated at a rescaled
argument `s (k + 2)/(lam + 2)`, gives one formula for any `lam` between 0 and 2 that reduces exactly to
the three laws and is within 0.25% in between. It is an improvement, not at the 0.1% level, and its
approach to the limits is not exact; it is checked in the verification script and not recorded as a law.

## The proof

1. **Nullius, three gates** (packs `lorenz-polar` and `lorenz-impurity`; laws `S17` and `S27`).
   - *Lean:* dimensionally homogeneous; certificates
     [`lorenz-polar-certificate.lean`](lorenz-polar-certificate.lean) and
     [`lorenz-impurity-certificate.lean`](lorenz-impurity-certificate.lean).
   - *Data:* 80 exact points each, fitted on 40 and scored on 40.
   - *Simulation:* largest error over 400 exact points (the bar is 0.1%), and far out in each limit the
     law's deviation from the limiting value must match the exact deviation to 2%.
   - The same gates kill the acoustic formula's shape even with its three numbers refitted, the two
     constant values, and each branch alone.
2. **Independent verification** (`python scripts/verify_lorenz_scattering_laws.py`, about three minutes;
   no referee code): the series in exact rationals, monotonicity of `s(eta)` on 6,000 points, the laws
   and the interpolated formula. A second, separately written 40-digit check on 5,000 points gives
   0.0136% and 0.0562%.

## Scope

One parabolic band; a power-law relaxation time is itself an idealisation of polar-optical scattering.
The limits `lam + 2` and `pi^2/3` are the standard Fermi-integral results. Wang, Askarpour, Maassen
and Lundstrom, arXiv:1710.03711, state the nondegenerate limits 2 and 4 and the degenerate limit
`pi^2/3`. Das Sarma and Lin, arXiv:2610.41101, print the first classical correction in `E_F/T`, and
it vanishes at their transport exponent `s = 2`, which is `lam = 1` in the convention used here.
The same statements rewritten in the reduced Seebeck coefficient, including `pi^2/3 - s^2/5`,
`pi^2/3 + s^2/15 + 16 s^4/(225 pi^2)`, and the two switches, were not found in the sources checked
on 8 December 2026. That is not a claim of priority.

## How it was found

By the method of the [acoustic case](lorenz-seebeck.md). The derivation was run by an AI investigator
working to a written brief, and the headline numbers were recomputed independently before the gates
were run.

## Citation

Mark Hallam, *The Lorenz number from the Seebeck coefficient for other scattering mechanisms*, Nullius,
8 December 2026. https://github.com/mark-hallam/nullius/blob/main/docs/findings/lorenz-other-scattering.md
