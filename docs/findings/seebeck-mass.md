# An improved formula for the Seebeck effective mass

**Mark Hallam, with Nullius. 8 December 2026.**

This is an improvement on the formula in general use, not a closed form at the 0.1% level of the
[Lorenz number](lorenz-seebeck.md) and the [weighted mobility](weighted-mobility.md): it is within 0.4%.

## The result

The Seebeck effective mass says how heavy the charge carriers of a semiconductor are, and it is read
off two measurements: the Seebeck coefficient `S` and the Hall carrier density `n_H`. For a single
parabolic band with acoustic-phonon scattering, Hall factor included, with `s = |S| e / k_B`
(`k_B/e = 86.1733 µV/K`) and `u = exp(2 - s)`:

```
m*_S = (h^2 / (2 k_B T)) * (n_H / (4 pi))^(2/3) * q(s)

q(s) = C(s) + (M(s) - C(s)) / (1 + (s / 1.45)^4.9)

M(s) = (3/2)^(2/3) * (3 s / pi^2) * (1 + 3 s^2 / (8 pi^2))^(-2/3)                  metallic branch
C(s) = (3 sqrt(pi) / 4)^(2/3) * exp(2 (s - 2) / 3) * (1 + 0.810367 u) / (1 + 0.948438 u)   classical branch
```

gives the Seebeck effective mass to **within 0.38% for every value of S**.

The formula in general use (Snyder, Pereyra and Gurunathan, *Advanced Functional Materials* 32,
2112772, 2022),

```
q = (3/2)^(2/3) (3/pi^2) * [ 3 (exp(s - 2) - 0.17)^(2/3) / (1 + exp(-5 (s - 1/s))) + s / (1 + exp(5 (s - 1/s))) ]
```

is within 2.70% of the exact relation above 19.65 µV/K and has no real value below that, where
`exp(s - 2) < 0.17`.

## What is exact in it

**Metals.** `q = (3/2)^(2/3) (3 s/pi^2) (1 - s^2/(4 pi^2) + ...)`. The reduced chemical potential is
`eta = pi^2/(3 s)` up to exponentially small terms, but the half-order Fermi-Dirac integral in `q` has
only an asymptotic series in `1/eta`, so, unlike the Lorenz number, this branch is not exact to all orders.

**Semiconductors.** With `u = exp(2 - s)`,

```
q u^(2/3) / (3 sqrt(pi)/4)^(2/3) = 1 + ((1 - sqrt(2))/3) u + (5/36 - 5 sqrt(2)/18 + 2 sqrt(3)/9) u^2 + ...
```

The two numbers in the classical branch, `0.810367` and `0.948438`, are the Pade form of this series:
they are derived, not fitted. The two numbers in the switch, `1.45` and `4.9`, were chosen to minimise the
largest error.

## Why it stops at 0.4%

Between about 40 and 270 µV/K neither branch is within 0.1%, and one switch cannot bridge a gap that
wide. That is the difference from the Lorenz number and the weighted mobility, whose branches nearly
meet. The switch here also decays as a power of `s`, so far in the classical limit the *value* is right
but the approach to it is set by the switch. Nullius's pack for this problem (`seebeck-mass`) sets the
bar at 0.1% with exact approach to both limits, and its simulation gate rejects this formula for those
two reasons. It is published as what it is: seven times closer than the formula in use, defined for
every S, with derived limits.

## The check

`python scripts/verify_seebeck_mass_law.py` (about two minutes; no referee code, no pack data, 50-digit
arithmetic): the classical series in exact form, the metallic coefficient `1/(4 pi^2)` at two values of
`s`, and 20,000 points, `S` from 0.001 to 4050 µV/K: largest error 0.3766% at 290 µV/K (2022 formula:
2.701% at 85 µV/K). In Nullius the formula is law `E6` of `candidates/seebeck_mass.json`; Lean proves it
dimensionally homogeneous, prefactor included.

## Scope

One parabolic band, acoustic-phonon scattering, the Hall factor of that model: the setting of the 2022
formula. To our knowledge the series above and this formula have not been published; a search of the
literature on 8 December 2026 found the 2022 formula and uses of it.

## Citation

Mark Hallam, *An improved formula for the Seebeck effective mass*, Nullius, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/seebeck-mass.md
