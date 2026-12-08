# A closed form for the BCS superconducting gap against temperature

**Mark Hallam, with Nullius. 8 December 2026.**

A methods note. Most of the exact ingredients are already in print; what is added is one further exact
coefficient, a re-summation of the known expansion, and the joined formula with its accuracy.

## The result

In the weak-coupling theory of Bardeen, Cooper and Schrieffer the energy gap `Delta(T)` of a
superconductor solves an integral equation with no closed-form solution. Its temperature dependence is
fitted to tunnelling, penetration-depth, specific-heat and muon-spin data, almost always through an
interpolation formula. With `t = T/T_c` and `L = ln(1/t)`:

```
Delta(T) = 1.763877 k_B T_c * [ w H + (1 - w) Lo ]

H  = t sqrt( 3.0159912 L exp(0.6810129 L + 0.1582828 L^2 + 0.0357996 L^3) )     branch near T_c
Lo = 1 - sqrt(3.562145 t) exp(-1.763877/t) (1 - t/14.11102)                      low-temperature branch
w  = exp( -(0.6 (1/t - 1))^5 )
```

is **within 0.010% of the exact gap at every temperature below T_c** (largest error 0.01002%).

| formula | largest error |
|---|---|
| `tanh(1.74 sqrt(1/t - 1))`, in general use (Gross et al., *Z. Phys. B* 64, 175, 1986) | 1.90% |
| `sqrt(cos(pi t^2 / 2))` (Sheahen, *Phys. Rev.* 149, 368, 1966) | 3.1% |
| Levenfish and Yakovlev (*Astron. Rep.* 38, 247, 1994), used for neutron-star matter | 0.71% |
| Langmann and Triola (*Phys. Rev. B* 108, 104503, 2023), the most accurate found; stated 0.3% | 0.29% |
| this formula | 0.010% |

The errors of the published formulas are our measurements; only Langmann and Triola state one.

A shorter form, without the `L^3` term and the `(1 - t/14.11102)` factor and with
`w = exp(-(0.95 (1/t - 1))^4)`, is within 0.067%.

## The numbers in it

All but two are exact. With `gamma` Euler's constant and `zeta` the Riemann zeta function:

```
1.763877  = pi exp(-gamma)                          Delta(0) / (k_B T_c)
3.0159912 = 8 exp(2 gamma) / (7 zeta(3))
0.6810129 = 93 zeta(5) / (98 zeta(3)^2)
0.1582828 = (25947 zeta(5)^2 - 17780 zeta(3) zeta(7)) / (19208 zeta(3)^4)
0.0357996 = 5 (175273 zeta(3)^2 zeta(9) - 661416 zeta(3) zeta(5) zeta(7) + 536238 zeta(5)^3) / (941192 zeta(3)^6)
3.562145  = 2 exp(gamma),      14.11102 = 8 pi exp(-gamma)
```

Only `0.6` and `5` in the switch were chosen, to minimise the largest error. Each branch alone is within
0.1% over a wide range (`H` for `t > 0.26`, `Lo` for `t < 0.41`), so the switch works where both are
already good, and the formula keeps the exact behaviour at both ends: near `T_c` the gap, its slope and
the next three corrections; at low temperature the exponential approach to `Delta(0)` and its first
correction. The specific-heat jump that follows from it is the exact `12/(7 zeta(3)) = 1.426`.

## What exists already

- **The low-temperature branch**, including the factor `(1 - t/(8a))`: Abrikosov, Gor'kov and
  Dzyaloshinskii, *Methods of Quantum Field Theory in Statistical Physics* (1965), Eq. 36.3; also
  Gubankova (arXiv:hep-ph/0507291, Eq. 33).
- **The expansion near T_c** in powers of `1 - t`: the first correction in Vagov, Shanenko, Milosevic,
  Axt and Peeters (*Phys. Rev. B* 85, 014502, 2012, Eq. 39), the second in Wilson and Das
  (arXiv:1404.5787, Eq. 46); the series it comes from is printed to all orders in Gyory and Yamamoto
  (*PTEP* 2024, 043D01, Eq. 14). The first two exponents above are those two coefficients rewritten.
- **Interpolation formulas**: those in the table, and Einzel's (*J. Low Temp. Phys.* 130, 493 and 131, 1,
  2003).

A literature search on 8 December 2026 did not find the third coefficient in closed form, the expansion
written as an exponential in `ln(T_c/T)` (which is what makes one branch accurate down to `t = 0.26`), or
a closed form more accurate than 0.29%. That is not a claim of priority. Einzel's two 2003 papers could
not be read in full. His own two-page summary of them was (Walther-Meissner-Institut Annual Report 2002,
pp. 21-22): the interpolation there is for the response functions of the superconductor (entropy, heat
capacity, spin susceptibility, normal-fluid density), joining their exact low-temperature and near-`T_c`
forms, with deviations described as "in many cases within the (sub-)percent regime". It is not a
formula for the gap, though the full papers may contain one; a gap formula of the tanh type with two
fitted corrections cannot do better than about 0.13% by our fit, which is an estimate, not a reading. The textbooks (Abrikosov, Gor'kov and Dzyaloshinskii;
Tinkham; Leggett) were not opened.

For comparison, the same construction from printed ingredients alone (the two-coefficient expansion, the
low-temperature form and a refitted switch) reaches 0.057%.

## What follows from it at once

Several measured quantities are exact elementary functions of the gap, so the formula gives them
directly. Largest errors over the whole temperature range, against the exact curves:

| quantity | exact in terms of the gap | with this formula | with the tanh formula |
|---|---|---|---|
| dirty-limit superfluid density; Josephson critical current `I_c R_n` (Ambegaokar-Baratoff) | `(Delta/Delta(0)) tanh(Delta/(2 k_B T))` | 0.013% | 2.7% |
| kinetic inductance | the inverse of the above | 0.013% | 2.8% |
| dirty-limit penetration depth | its inverse square root | 0.007% | 1.4% |
| ultrasonic attenuation, `alpha_s/alpha_n` | `2/(exp(Delta/(k_B T)) + 1)` | 0.04% | 6.0% |
| clean-limit superfluid density (and penetration depth, 0.004%) | `1 - 2 sum_k (-1)^(k+1) k z K_1(k z)`, `z = Delta/(k_B T)` | 0.0074% | 2.1% |
| electronic specific heat | a Bessel sum in `Delta` and `dDelta/dT` (Johnston, arXiv:1304.2275, Eq. 20b) | 0.053% | 4.6% |

The errors stay bounded and go to zero at `T_c`, although the superfluid density vanishes and the kinetic
inductance diverges there. The first four are elementary functions of the gap. The last two are short sums over
Bessel functions (a few terms at low temperature; near `T_c` the equivalent sum over Matsubara frequencies is
used): what the formula removes is solving the gap equation at every temperature, not the sum. For comparison,
the two-fluid approximation `1 - (T/T_c)^4` for the clean-limit superfluid density is up to 97% off near
`T_c` (it has twice the right slope), and Ferrell's piecewise specific-heat formula is 0.8% off on the upper
part of the range it covers. Einzel's 2003 interpolations of these response functions (see below) were not
read in full. These two rows were found and first checked by Grok Build, working alongside Claude on this
project, and re-checked independently: `scripts/verify_bcs_superfluid_density.py`,
`scripts/verify_bcs_specific_heat.py`. These are the quantities behind the design of Josephson junctions and
kinetic-inductance detectors. The [critical field](bcs-critical-field.md) is not of this kind (it is an
integral over the gap) and has its own closed form.

## Scope

Weak coupling, one isotropic gap. Real superconductors depart from this by strong-coupling and
anisotropy corrections that are larger than this formula's error; the gain is that the interpolation
no longer adds an error of its own to a fit, and that the limits are exact.

## The proof

1. **Nullius, three gates** (`nullius judge bcs-gap candidates/bcs_gap.json`, law `G7`).
   - *Lean:* dimensionally homogeneous; certificate [`bcs-gap-certificate.lean`](bcs-gap-certificate.lean).
     The same gate rejects the formula with `T_c` left out.
   - *Data:* 80 exact points, `T/T_c` from 0.05 to 0.997, fitted on 40 and scored on 40.
   - *Simulation:* largest error over 400 exact points, 0.0100% (the bar is 0.1%); and far out in each
     limit the law's deviation from `Delta(0)` and from the square-root law matches the exact deviation.
   - The same gates kill the tanh formula, Langmann and Triola's formula, the square-root law and each
     branch alone.
2. **Independent verification** (`python scripts/verify_bcs_gap_law.py`, under a minute on six cores).
   No referee code: the exact gap from three different representations of the gap equation agreeing to 27
   digits, the coefficients re-derived by reverting the series in exact arithmetic, and 2,749 points:
   largest error 0.0100% at `t = 0.5485`.
3. **Two further independent checks**, each with its own solver: direct solution of the gap equation by
   numerical integration at 99 temperatures (0.01002% at `t = 0.55`), and a 4,000-point check by a
   separate investigator (0.01002% at `t = 0.548`).

## How it was found

The derivation was run by an AI investigator working to a written brief, with the method of the
[Lorenz number](lorenz-seebeck.md); the numbers were recomputed independently before the gates were run,
and two further investigators searched the literature for the result.

## Citation

Mark Hallam, *A closed form for the BCS superconducting gap against temperature*, Nullius, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/bcs-gap.md
