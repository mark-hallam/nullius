# A closed form for the weighted mobility, and for the reduced chemical potential

**Mark Hallam, with Nullius. 8 December 2026.**

## The result

The weighted mobility is how thermoelectric materials are compared, and it follows from two measured
numbers: the conductivity `sigma` and the Seebeck coefficient `S`. For a single parabolic band with
acoustic-phonon scattering, with `s = |S| e / k_B` (`k_B/e = 86.1733 µV/K`):

```
mu_w = 3 h^3 sigma / (8 pi e (2 m_e k_B T)^(3/2)) * g(s)

g(s) = C(s) + (M(s) - C(s)) / (1 + (2 sinh(s/2) / 0.72)^(15/2))

M(s) = 3 s / pi^2                        metallic branch
C(s) = exp(s - 2) - exp(2 - s) / 72      classical branch
```

gives the weighted mobility to **within 0.06% for every value of S**.

The formula in general use (G. Jeffrey Snyder, Alemayouh H. Snyder, Maxwell Wood, Ramya Gurunathan,
Berhanu H. Snyder and Changning Niu, *Advanced Materials* 32, 2001537, 2020) joins `exp(s - 2)` and
`3 s / pi^2` with a logistic switch. Its authors state 3% for `|S| > 20 µV/K`. On this grid the same
blend is 3.185% off in that range, and it departs from the exact relation below the range they stated.
The same two branches are in Kang and Snyder (arXiv:1710.06896). With retuned switch numbers the
authors report better: 1.5% for 5.33 and 1.09 (Zhang et al., *Science Advances* 2020). Snyder 2020
mentions 5.34 and 1.14, which this grid measures at 1.25%. Those are the best published figures found.

**Corollary.** The exact relation is `g = 1 / F_0(eta)` with `F_0(eta) = log(1 + exp(eta))`, so the
reduced chemical potential itself follows in closed form from the Seebeck coefficient:

```
eta = log(exp(1 / g(s)) - 1)
```

with an error below `0.0007 * max(1, |eta|)` for every S. Finding `eta` from `S` is the first step of
every single-parabolic-band analysis and is normally done by numerical root-finding.

**Corollary.** The same function gives the transport coefficient and the electronic quality factor.
In this model `sigma = sigma_E0 * F_0(eta)`, so

```
sigma_E0 = sigma * g(s)        B_E = (k_B/e)^2 * sigma * g(s)
```

to the same 0.06%, from one conductivity and one Seebeck measurement.

## Why it works: two exact statements

**1. Metals.** `g = 3 s / pi^2`, with an error of order `eta * exp(-eta)`, `eta = pi^2/(3 s)`:
smaller than any power of `s`. The branch alone is within 0.1% for `S < 35 µV/K`.

**2. Semiconductors.** With `u = exp(2 - s)`,

```
g = (1/u) * (1 + 0*u - u^2/72 + 0*u^3 - (7/86400) u^4 + ...)
```

The first- and third-order corrections vanish identically, so `g = exp(s - 2) - exp(2 - s)/72` is
correct to third order: within 0.1% for `S > 120 µV/K`.

The closed form joins the two branches with one switch whose two numbers, `0.72` and the power `15/2`,
were chosen to minimise the largest error. It falls off as `exp(-3.75 s)`, faster than the classical
correction, so each branch keeps its exact approach to its limit.

## The proof

1. **Nullius, three gates** (`nullius judge weighted-mobility candidates/weighted_mobility.json`, law `W5`).
   - *Lean:* the law is dimensionally homogeneous, prefactor included; certificate
     [`weighted-mobility-certificate.lean`](weighted-mobility-certificate.lean).
   - *Data:* 80 exact points of the relation, fitted on 40 and scored on 40.
   - *Simulation:* the largest error over 400 exact points (0.057%, must be below 0.1%), the metallic
     limit, and the classical limit with its approach `(g u - 1)/u^2 -> -1/72`.
   - The same gates kill the 2020 formula (data) and each branch alone.
2. **Independent verification** (`python scripts/verify_weighted_mobility_law.py`). No referee code, no
   pack data, 50-digit arithmetic: the classical series in exact rationals (`1, 0, -1/72, 0, -7/86400`), the
   metallic branch at four values of `s`, and 20,000 points, `S` from 0.001 to 4050 µV/K: largest
   error 0.0571% at 89 µV/K (2020 formula: 3.185% at 47 µV/K for `S > 20 µV/K`). The corollary for
   `eta` is checked at the same points.
3. **The ledger.** Recorded in [nullius-ledger](https://github.com/mark-hallam/nullius-ledger) with
   fingerprint `a60fc44e960f43c5…`.

## Scope

One parabolic band, acoustic-phonon scattering: the setting of the 2020 formula. Real materials depart
from that model by more than either formula's error; the gain is a formula that adds no error of its
own, is right for metals, and has exact limits.

**Prior art.** The two branches `exp(s - 2)` and `3 s/pi^2` are Kang and Snyder's and are joined by a
logistic switch in Snyder et al. (2020) and Zhang et al. (2020), with a best reported accuracy of 1.5%.
The corollary `B_E = (k_B/e)^2 sigma g` is Zhang et al.'s equation at that accuracy. Zhu et al. (*npj
Computational Materials* 7, 116, 2021) give a fitted all-range relation that avoids `eta`, at about 2%.
The vanishing first-order term, the coefficient `-1/72`, and the switch `0.72` with power `15/2` were
not found in the sources checked on 8 December 2026. Heo, Snyder and co-authors (*Energy and Environmental Science* 19, 2026, "Effective mass model for
thermoelectrics") were read in full: their Eq. 5 is the 2020 blend unchanged and their Eq. 4 is Kim's
2015 formula, so those two were still the formulas in use in May 2026. Novitskii and Mori (2025) were read
in full and contain neither the series nor a joined form. The supplements of both were read as well: Heo and co-authors restate the blend as within about 3% for
`|S| > 20 µV/K`, and neither supplement contains the series or a joined form. That is
not a claim of priority.

This is the second closed form from the same method; the first is
[the Lorenz number](lorenz-seebeck.md).

## Citation

Mark Hallam, *A closed form for the weighted mobility, and for the reduced chemical potential*,
Nullius v0.2.3, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/weighted-mobility.md
