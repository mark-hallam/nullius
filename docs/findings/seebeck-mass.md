# A closed form for the Seebeck effective mass

**Mark Hallam, with Nullius. 8 December 2026.**

Two formulas: a longer one within 0.04% for every Seebeck coefficient, found by Nullius's automated
campaign, and a short one within 0.09%. The formula in general use is within 2.7%.

## The closed form (within 0.04%)

With `s = |S| e / k_B` and `u = exp(2 - s)`, the Seebeck effective mass is
`m*_S = (h^2 / (2 k_B T)) (n_H / (4 pi))^(2/3) q(s)` and

```
q^(3/2) = (1 - w)/2 * M + (1 + w)/2 * C,        w = tanh(4 (s - 1/(2 s)))

M = (3/2) (3 s/pi^2)^(3/2) (1 - 3 s^2/(8 pi^2) - 567 s^4/(384 pi^4))
      * (1 + (9/pi^2 + 3/(2 s) - 3 s/(2 pi^2)) exp(-pi^2/(3 s)))
C = (3 sqrt(pi)/4) (exp(s - 2) - (sqrt 2 - 1)/2 + (11/72 - 1/sqrt 2 + 1/sqrt 3) u / (1 + 0.20794 u + 0.005 u^2))
```

Largest error 0.039%, at 50 µV/K. It passes all three of Nullius's gates on the `seebeck-mass` pack (law
`E7`), including the exact approach to both limits, and a separately written 40-digit check on 5,000
points gives the same figure.

What made the difference from the short form below is the factor in the second line of `M`: the leading
exponentially small correction to the metallic series, `exp(-pi^2/(3 s))`. With it the metallic branch
reaches far enough to meet the classical one, and the join no longer needs tuning: the switch uses the
round numbers 4 and 1/2. Claude, proposing through `scripts/discover.py` with the gates judging, found
this in its first rounds, first with three fitted constants and then with none.

## The short form (within 0.09%)



The Seebeck effective mass says how heavy the charge carriers of a semiconductor are, and it is read
off two measurements: the Seebeck coefficient `S` and the Hall carrier density `n_H`. For a single
parabolic band with acoustic-phonon scattering, Hall factor included, with `s = |S| e / k_B`
(`k_B/e = 86.1733 µV/K`) and `u = exp(2 - s)`:

```
m*_S = (h^2 / (2 k_B T)) * (n_H / (4 pi))^(2/3) * q(s)

q(s) = C(s) + (M(s) - C(s)) / (1 + (s / 0.926)^6.66)

M(s) = (3/2)^(2/3) * (3 s / pi^2) * (1 + 3 s^2 / (8 pi^2))^(-2/3)                  metallic branch
C(s) = (3 sqrt(pi) / 4)^(2/3) * exp(2 (s - 2) / 3) * (1 - 0.0614325 u) / (1 + 0.0766387 u)   classical branch
```

gives the Seebeck effective mass to **within 0.09% for every value of S**.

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
q u^(2/3) / (3 sqrt(pi)/4)^(2/3) = 1 + ((1 - sqrt(2))/3) u + (1/54 - 5 sqrt(2)/18 + 2 sqrt(3)/9) u^2 + ...
```

The two numbers in the classical branch, `0.0614325` and `0.0766387`, are the Pade form of this series:
they are derived, not fitted. The two numbers in the switch, `0.926` and `6.66`, were chosen to minimise the
largest error.

## A correction, and what it changed

Until 8 December 2026 this page gave the second-order coefficient above as `5/36 - 5 sqrt(2)/18 + 2 sqrt(3)/9`
and the short form with the numbers `0.810367`, `0.948438`, `1.45` and `4.9`, within 0.38%. The coefficient
was wrong by exactly 13/108: the check script had truncated a series one order early and then compared
its own output with itself. An audit that recomputed every number on these pages from scratch found it.
With the right coefficient the classical branch holds to 0.1% down to 186 µV/K instead of 375, the two
branches nearly meet, and the same construction reaches 0.09%: the short form now passes the pack's 0.1%
bar as well. The old law stays in the ledger with its verdict, as every law does.

The switch decays as a power of `s`, so the approach to the classical limit is slightly slower than for
the long form, whose switch is exponential.

## The check

`python scripts/verify_seebeck_mass_law.py` (about two minutes; no referee code, no pack data, 50-digit
arithmetic): the classical series in exact form, the metallic coefficient `1/(4 pi^2)` at two values of
`s`, and 20,000 points, `S` from 0.001 to 4050 µV/K: largest error 0.0895% at 107 µV/K (2022 formula:
2.701% at 85 µV/K). In Nullius the formula is law `E6` of `candidates/seebeck_mass.json`; Lean proves it
dimensionally homogeneous, prefactor included.

## Scope and prior art

One parabolic band, acoustic-phonon scattering, the Hall factor of that model: the setting of the 2022
formula.

The classical branch has a published ancestor: Kang and Snyder (arXiv:1710.06896, Eq. 9) give
`[3 n_H/(16 sqrt(pi)) (exp(s - 2) - 0.17)]^(2/3)`, stated within 2% above 75 µV/K. The prefactor is the
one used here. The fitted shift 0.17 is not `(sqrt(2) - 1)/2`, which is 0.207 and is the first
correction of a different series. Zhu et al. (2021) have the same shape for the true carrier density.
Lee, Kim and co-authors (*Advanced Functional Materials*, 2022) published a fitted formula described
as valid at all degeneracy; the abstract, which is all that could be read, does not state its
accuracy. The numbers of the 2022 formula quoted above were confirmed against its abstract. The
journal PDF was not opened, and the 2.70% is this project's measurement.

The series in `s`, the factor `exp(-pi^2/(3 s))` inside the metallic mass, and the switches were not
found in the sources checked on 8 December 2026. That is not a claim of priority.

## Citation

Mark Hallam, *A closed form for the Seebeck effective mass*, Nullius, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/seebeck-mass.md
