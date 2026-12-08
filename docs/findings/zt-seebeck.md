# The thermoelectric figure of merit from the Seebeck coefficient, to 0.05%

**Mark Hallam, with Nullius. 8 December 2026.**

An improvement to a formula published this year. Nothing here is a new idea: the structure is the
authors', and the two pieces put into it are the closed forms on the neighbouring pages.

## The result

How well a material turns heat into electricity is its figure of merit, `zT`. Heo, Snyder and
co-authors (*Energy and Environmental Science* 19, 3195, 2026, "Effective mass model for
thermoelectrics") showed that it can be read off the Seebeck coefficient alone, given one number for
the material, the quality factor `B`. With `s = |S| e/k_B` (`k_B/e = 86.1733 µV/K`):

```
zT = s^2 / ( g(s)/B + L(s) )

g = Cg + (Mg - Cg) / (1 + (2 sinh(s/2)/0.72)^7.5)        Mg = 3 s/pi^2          Cg = exp(s - 2) - exp(2 - s)/72
L = Cl + (Ml - Cl) / (1 + (sinh(s)/0.635)^7)             Ml = pi^2/3 - s^2      Cl = 2 + exp(2 - s)/4
```

is **within 0.055% of the exact value for every Seebeck coefficient and every `B` from 0.05 to 2**.

Their Eq. 7 has the same structure with the 2020 weighted-mobility blend for `g` and Kim's 2015 fit for
`L`. As printed it is up to 3.8% off, and it puts the best achievable `zT` about 1% low and the Seebeck
coefficient at which it is reached about 3 µV/K high:

| `B` | largest error: this formula | largest error: Heo et al., Eq. 7 | peak `zT`: exact | this formula | Heo et al. | `S` at the peak (µV/K): exact | this formula | Heo et al. |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.054% | 2.0% | 0.3396 | 0.3396 | 0.3362 | 199.6 | 199.6 | 202.1 |
| 0.2 | 0.052% | 2.8% | 0.6038 | 0.6038 | 0.5979 | 218.3 | 218.3 | 219.6 |
| 0.4 | 0.051% | 3.3% | 1.0234 | 1.0234 | 1.0130 | 241.0 | 241.0 | 243.8 |
| 0.7 | 0.051% | 3.6% | 1.5095 | 1.5095 | 1.4934 | 263.7 | 263.7 | 266.6 |
| 1.0 | 0.050% | 3.7% | 1.9004 | 1.9004 | 1.8797 | 279.9 | 279.9 | 282.9 |
| 2.0 | 0.050% | 3.8% | 2.8649 | 2.8649 | 2.8335 | 313.6 | 313.6 | 316.7 |

The errors of the published formula are our measurement of it as printed (`k_B/e = 86.3 µV/K`, the
factor 1.34, 116 µV/K). They agree with its authors' own statement in the supplement: below 3% for
`|S| > 100 µV/K` and approaching about 4% at lower thermopower. For the peak itself the supplement gives a
separate fit, `zT_max = B/(0.232 + 0.293 B^(2/3))` (their Eq. S13), stated within 0.5%; we measure 0.06% to
0.23%. The formula above reproduces the peak to better than 0.01% without a separate fit.

## Why it is exact in form

`zT = S^2 sigma T / (kappa_e + kappa_L)`. For one parabolic band with acoustic-phonon scattering the
conductivity is `sigma = sigma_E0 / g`, the electronic heat conduction is `L (k_B/e)^2 sigma T`, and with
`B = (k_B/e)^2 sigma_E0 T / kappa_L` this is `zT = s^2/(g/B + L)` with no approximation. All of the error
of a formula of this form is the error of its `g` and its `L`, and it can be no larger than the larger of
the two: here 0.057% for the [weighted-mobility factor](weighted-mobility.md) and 0.050% for the
[Lorenz number](lorenz-seebeck.md). No number in the formula was fitted to `zT`.

Since the Seebeck coefficient against conductivity is also known exactly
([exact relations](exact-relations.md)), `zT` can be written with no fitted number at all as a function
of the reduced conductivity `G = sigma/sigma_E0`; the form above is the one in the measured variable.

## Scope

The same as the paper's: one band, acoustic-phonon scattering, no bipolar conduction. A real material
departs from that by more than 0.05%. The gain is that the formula no longer shifts the predicted peak
by 1% and its position by 3 µV/K on its own account.

## The proof

1. **Nullius, three gates** (`nullius judge zt-seebeck candidates/zt_seebeck.json`, law `Z7`).
   - *Lean:* dimensionally homogeneous (a pure number on both sides); certificate
     [`zt-seebeck-certificate.lean`](zt-seebeck-certificate.lean). The same gate rejects the formula with
     `S` in place of `S e/k_B`.
   - *Data:* 80 exact points, `S` from 5 to 600 µV/K with `B` cycled from 0.1 to 2, half held out.
   - *Simulation:* largest error over 400 exact points, 0.052%; exact approach to both limits.
   - The same gates kill Heo et al.'s Eq. 7 (law `Z1`), and the two hybrids that replace only one of its
     two factors (`Z5`, `Z6`): both replacements are needed.
2. **Independent verification** (`python scripts/verify_zt_law.py`, under a minute, no referee code): the
   identity, 2,101 points for each of seven values of `B`, and the table above.

## Citation

Mark Hallam, *The thermoelectric figure of merit from the Seebeck coefficient, to 0.05%*, Nullius,
8 December 2026. https://github.com/mark-hallam/nullius/blob/main/docs/findings/zt-seebeck.md
