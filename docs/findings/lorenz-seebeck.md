# A closed form for the Lorenz number from the Seebeck coefficient

**Mark Hallam, with Nullius. 8 December 2026.**

## The result

For a single parabolic band with acoustic-phonon scattering, write `s = |S| e / k_B` for the Seebeck
coefficient in natural units (`k_B/e = 86.1733 µV/K`). Then

```
L = (k_B/e)^2 * [ C(s) + (M(s) - C(s)) / (1 + (sinh(s) / 0.635)^7) ]

M(s) = pi^2/3 - s^2            metallic branch
C(s) = 2 + exp(2 - s) / 4      classical branch
```

gives the Lorenz number to **within 0.05% for every value of S** (largest error 0.0501%). `(k_B/e)^2 = 0.742584 × 10⁻⁸ W Ω K⁻²`.

The formula in general use, `L = 1.5 + exp(-|S| / 116 µV/K)` in 10⁻⁸ W Ω K⁻² (Kim, Gibbs, Tang, Wang and
Snyder, *APL Materials* 3, 041506, 2015), is a fit to the same relation and is within 3.65% of it.
The same authors give a longer fit, `L = 1.49 - 0.49 exp(-|S|/21) + 1.40 exp(-|S|/85)` (Kim's thesis,
Caltech 2016, Eqn 8.12; the paper points to its supplement for it), stated as within 0.5% above about
10 µV/K. We measure 0.33% above 10 µV/K and 1.8% at `S = 0`. That is the most accurate published
formula found, so the fair comparison is 0.05% at every `S` against 0.33% above 10 µV/K.

| S (µV/K) | exact L (10⁻⁸ W Ω K⁻²) | this formula | Kim et al. 2015 |
|---|---|---|---|
| 10 | 2.4330 | 2.4330 (+0.000%) | 2.4174 (−0.64%) |
| 25 | 2.3806 | 2.3811 (+0.019%) | 2.3061 (−3.13%) |
| 50 | 2.2202 | 2.2194 (−0.035%) | 2.1498 (−3.17%) |
| 75 | 2.0511 | 2.0517 (+0.030%) | 2.0238 (−1.33%) |
| 100 | 1.9126 | 1.9135 (+0.044%) | 1.9223 (+0.51%) |
| 150 | 1.7256 | 1.7257 (+0.009%) | 1.7744 (+2.83%) |
| 200 | 1.6198 | 1.6199 (+0.001%) | 1.6783 (+3.61%) |
| 300 | 1.5274 | 1.5274 (+0.000%) | 1.5753 (+3.14%) |
| 500 | 1.4893 | 1.4893 (+0.000%) | 1.5134 (+1.62%) |

## What exists already

- **The two published fits** above (Kim et al. 2015), and closed forms for `S` and `L` in the reduced
  carrier density with the exact limits `2` and `pi^2/3`, at under 2% (Zhu et al., *npj Comput. Mater.*
  7, 116, 2021).
- **The metallic branch**, in an equivalent form. For a transport weight linear in energy the Sommerfeld
  series of the Lorenz ratio stops after one term, `L/L0 = 1 - pi^2 T^2/(3 E_F^2)` up to exponentially
  small terms (Das Sarma and Lin, arXiv:2610.41101, 30 October 2026); with `S = pi^2 k_B T/(3 e E_F)`
  that is `L = L0 - S^2`. The general identity behind it is Price's (*IBM J. Res. Dev.* 1, 147, 1957),
  and `L0 - S^2` is in print as an approximation (Chen and Podloucky, arXiv:1212.0803; Yao, Wilson,
  Zebarjadi and Opeil, arXiv:1704.03029). What is stated here is how good it is for this model: exact up
  to exponentially small terms.
- **The first classical correction.** Das Sarma and Lin's Eq. 101 multiplies the same shape of
  rational coefficient by `E_F/T`. The factor `u/4`, with `u = exp(2 - s)`, is that correction
  rewritten in the Seebeck coefficient. The preprint does not print `u`.

A literature search on 8 December 2026 did not find the vanishing second- and third-order classical
terms, the explicit leading exponential error of the metallic branch written in `s`, or this switch.
That is not a claim of priority. Kim et al.'s paper was read in full: it states 5% for `|S|` above about
10 µV/K, notes that its formula departs from the metal limit below that, and points to its supplement for
the 0.5% formula. The supplement was read: its Eq. S1 is the two-exponential formula above, stated within
0.5% above about 10 µV/K. The standard thermoelectric books were not opened.

## Why it works: two exact statements

The exact relation is parametric: `S` and `L` are both ratios of Fermi-Dirac integrals of the reduced
chemical potential `eta`, and `eta` cannot be eliminated in closed form. But each end of it is simple.

**1. Metals.** `L (e/k_B)^2 = pi^2/3 - s^2`, with an error of order `eta * exp(-eta)`, `eta = pi^2/(3 s)`:
smaller than any power of `s`. The leading error term is `exp(-eta) * (eta + 4 + (18/pi^2 - 1) s)`. In units, `L = L0 - S^2`, where `L0` is Sommerfeld's value. This follows
from the reflection formulas of the polylogarithm, which make the three integrals polynomials in `eta`
up to terms in `exp(-eta)`; it is the known difference between the thermal conductivity at zero current
and at zero field, written as a relation between `L` and `S`. The branch alone is within 0.1% for
`S < 34 µV/K`.

**2. Semiconductors.** With `u = exp(2 - s)`,

```
L (e/k_B)^2 = 2 + u/4 + 0*u^2 + 0*u^3 - (7/81000) u^4 + ...
```

The second- and third-order terms vanish identically (exact rational arithmetic, see below). So
`L = (k_B/e)^2 [2 + exp(2 - s)/4]` is correct to fourth order: within 0.1% for `S > 105 µV/K` and within
0.01% for `S > 154 µV/K`.

The closed form joins the two branches with one switch. The switch has two numbers, `0.635` and the
power `7`, chosen to minimise the largest error; it falls off as `exp(-7 s)`, faster than the classical
correction, so each branch keeps its exact approach to its limit.

## More digits, at the price of length

Nullius's automated campaign (Claude proposing, the same three gates judging, 80 laws) worked from the
same two limits and went further. It found the leading exponentially small term of the metallic branch
quoted above, carried the classical branch to its fourth-order term, and joined the two as the upper
level of an avoided crossing, with no switch at all:

```
L (e/k_B)^2 = (M' + C')/2 + sqrt( (M' - C')^2 / 4 + 0.00072 exp(-pi^2/(3 s) - 4 s) )

M' = pi^2/3 - s^2 + exp(-pi^2/(3 s)) (pi^2/(3 s) + 4 + (18/pi^2 - 1) s)
C' = 2 + exp(2 - s)/4 - (7/81000) exp(8 - 4 s + 0.572 exp(-s) + 0.775 exp(-2 s))
```

This is within 0.004% everywhere (law `L12`). The short form above is the one to type into a spreadsheet;
this one shows how far the two-branch structure carries.

## The proof

Three independent checks, all in this repository.

1. **Nullius, three gates** (`nullius judge lorenz-seebeck candidates/lorenz_seebeck.json`, law `L7`).
   - *Lean:* the law is dimensionally homogeneous. The certificate is
     [`lorenz-seebeck-certificate.lean`](lorenz-seebeck-certificate.lean); `lean` re-checks it in a second.
   - *Data:* 80 exact points of the relation, fitted on 40 and scored on 40.
   - *Simulation:* the two limits and their approach, from the same integrals far outside the data, and
     the largest error over 400 exact points, which must be below 0.1%. It is 0.050%.
   - The same gates kill the 2015 formula (data, even with its three numbers refitted), each branch
     alone, and a first version of this law whose switch decayed as a power: accurate to 0.06%, but
     with the wrong approach to the classical limit.
2. **Independent verification** (`python scripts/verify_lorenz_law.py`, about 10 seconds). It uses none
   of the referee's code and none of the pack's data. With 50-digit arithmetic it
   - derives the classical series in exact rationals and asserts the coefficients `2, 1/4, 0, 0, -7/81000`;
   - confirms the metallic branch to `eta * exp(-eta)` at four values of `s`;
   - evaluates the law and the exact relation at 20,000 points, `S` from 0.001 to 4050 µV/K:
     largest error 0.0501% at 55 µV/K (2015 formula: 3.653% at 217 µV/K).
3. **The ledger.** The verdict is recorded in
   [nullius-ledger](https://github.com/mark-hallam/nullius-ledger) with fingerprint
   `2e84ce23893f0d48…`, where the check re-judges it from scratch on another machine.

## Scope

The law is as general as the relation it reproduces: one parabolic band, acoustic-phonon scattering,
the setting of the 2015 formula. Real materials depart from that model (other scattering, several
bands, non-parabolic bands) by more than either formula's error; the gain here is that the formula no
longer adds an error of its own, and that both limits are exact.

The metal end is the published degenerate approximation: the Lorenz number is a variance (Price, IBM
J. Res. Dev., 1957), and `L = L1 - S^2` with the further approximation `L0 - S^2` is in print (Chen
and Podloucky, arXiv:1212.0803; Yao et al., arXiv:1704.03029). Kim et al., APL Materials 2015, and
Kim's Caltech thesis (2016, eq. 8.12) already give full-range fits in `|S|`. Das Sarma and Lin,
arXiv:2610.41101, print the related metallic and classical corrections as powers of `T/E_F`. The
series `2 + exp(2 - s)/4` with the coefficients of `u^2` and `u^3` equal to zero, the rational
`-7/81000`, and the switch `(sinh(s)/0.635)^7` were not found in the sources checked on 8 December
2026. Kim's supplement was read (its Eq. S1 is the 0.5% fit quoted above); the standard thermoelectric
books were not opened. That is not a claim
of priority.

## How it was found

Nullius is a referee: a proposed law must pass a Lean proof of its dimensions, a test against data and
a test against first-principles calculation where the data do not reach. The pack `lorenz-seebeck` was
written with the exact relation as its data and the two limits as its simulation gate. The two branches
came from asking what the limits were exactly; the first way of joining them was killed by the
simulation gate, and the kill reason pointed at the fix.

## Citation

Mark Hallam, *A closed form for the Lorenz number from the Seebeck coefficient*, Nullius v0.2.2,
8 December 2026. https://github.com/mark-hallam/nullius/blob/main/docs/findings/lorenz-seebeck.md
