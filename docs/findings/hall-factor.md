# A closed form for the Hall factor, and the true carrier density from two measurements

**Mark Hallam, with Nullius. 8 December 2026.**

## The result

A Hall measurement gives the Hall carrier density `n_H = 1/(e |R_H|)`. The true carrier density is
`n = r_H n_H`, where the Hall factor `r_H` depends on how degenerate the carriers are. For a single
parabolic band with acoustic-phonon scattering, with `s = |S| e / k_B` (`k_B/e = 86.1733 µV/K`) and
`u = exp(2 - s)`:

```
r_H = C + (M - C) / (1 + ((3/2) sinh(s/2))^4.8)

M = 1 + 3 s^2 / (4 pi^2)                      metallic branch
C = (3 pi/8) * (1 - (3 sqrt(2)/4 - 1) u)      classical branch
```

gives the Hall factor to **within 0.03% for every value of S**, so the true carrier density follows
from the Hall coefficient and the Seebeck coefficient alone: `n = r_H(s) / (e |R_H|)`.

A longer form, with the classical branch carried one order further,
`C = (3 pi/8)(1 + 0.139528 u)/(1 + 0.200188 u)` and the switch `(2 sinh(s/2)/0.7)^5.8`, is within 0.005%.

In practice the Hall factor is set to 1 (wrong by up to 15% for lightly doped samples) or to
3π/8 = 1.18 (wrong by up to 18% for heavily doped ones). A fitted sigmoid in S was published in 2022
(Lim and co-authors, *ACS Applied Energy Materials* 5, 4036): `r_H = 1.17 - 0.216/(1 + exp((|S| - 101)/67.1))`
with S in µV/K; it is within 0.69% of the exact relation, tends to 1.17 instead of 3π/8, and gives 0.993
instead of 1 for metals. The four numbers are confirmed against the paper's abstract; the unit of S (µV/K)
is our reading, the abstract not giving one, and the 0.69% is our measurement, not the authors' claim.
The idea itself is theirs and earlier: Snyder et al. (2020) note that the Hall factor could be found
from the Seebeck coefficient.

## What is exact in it

**Metals.** `r_H = 1 + 3 s^2/(4 pi^2) - 81 s^4/(80 pi^4) - ...`, an asymptotic series; the branch above
keeps its first term.

**Semiconductors.** With `u = exp(2 - s)`,

```
r_H / (3 pi/8) = 1 + (1 - 3 sqrt(2)/4) u + (5/6 - 9 sqrt(2)/8 + 4 sqrt(3)/9) u^2 + ...
```

The numbers `0.139528` and `0.200188` of the longer form are the Pade form of this series: derived, not
fitted. Only the two numbers in each switch were chosen to minimise the largest error. Each switch falls
off faster than the correction it turns off, so both limits are approached correctly.

The gap the switch has to bridge is narrow here: the metallic branch is within 0.1% below 42 µV/K and
the longer classical branch above 108 µV/K. For the [Seebeck effective mass](seebeck-mass.md) the gap
runs from 40 to 270 µV/K, which is why that formula stops at 0.4%.

## The proof

1. **Nullius, three gates** (`nullius judge hall-factor candidates/hall_factor.json`, laws `R7` and `R8`).
   - *Lean:* dimensionally homogeneous; certificate [`hall-factor-certificate.lean`](hall-factor-certificate.lean).
     The same gate rejects the law written with `S` in place of `S e/k_B`.
   - *Data:* 80 exact points of the relation, fitted on 40 and scored on 40.
   - *Simulation:* largest error over 400 exact points (0.031% and 0.005%; the bar is 0.1%), the metallic
     approach `(r_H - 1)/s^2 -> 3/(4 pi^2)` and the classical approach `(r_H/(3 pi/8) - 1)/u -> 1 - 3 sqrt(2)/4`.
   - The same gates kill `r_H = 1`, `r_H = 3 pi/8`, the 2022 sigmoid and each branch alone.
2. **Independent verification** (`python scripts/verify_hall_factor_law.py`, about a minute). No referee
   code, no pack data, 40-digit arithmetic: the classical series in exact form, the metallic coefficient,
   and 5,000 points, `S` from 0.001 to 4050 µV/K: largest error 0.0313% at 51 µV/K (short form), 0.0054%
   at 67 µV/K (longer form), 0.687% for the 2022 sigmoid.

## Scope

One parabolic band, acoustic-phonon scattering. The Hall factor of a real material also depends on its
band shape and scattering, by more than this formula's error; the gain is a correction with the right
limits that costs nothing to apply. May and Snyder give `r_H` as Fermi integrals of the reduced
chemical potential, with limits 1 and `3 pi/8`. The constant 1.18 is that limit rounded. Lim's 2022
sigmoid does not have either limit: it tends to 1.17 and to about 0.993. The series in `s`, the Padé
decimals, and the switches with powers 4.8 and 5.8 were not found in the sources checked on
8 December 2026. Lim's PDF was not opened. That is not a claim of priority.

## How it was found

By the method of the [Lorenz number](lorenz-seebeck.md) and the [weighted mobility](weighted-mobility.md):
exact branches at each end, one switch, and Nullius's gates as referee. The derivation was run by an
AI investigator working to a written brief, and every number above was then recomputed independently
before the gates were run.

## Citation

Mark Hallam, *A closed form for the Hall factor, and the true carrier density from two measurements*,
Nullius, 8 December 2026. https://github.com/mark-hallam/nullius/blob/main/docs/findings/hall-factor.md
