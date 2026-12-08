# A closed form for the Bloch-Gruneisen resistivity

**Mark Hallam, with Nullius. 8 December 2026.**

This applies a known method to a function it had not been applied to. Every exact ingredient is in the
literature; what is added is the joined formula and its accuracy.

## The result

The electrical resistivity of a metal from electron-phonon scattering is
`rho(T) = rho_0 + A (T/Theta)^5 J_5(Theta/T)`, with `J_5(x)` the integral of `t^5/((e^t - 1)(1 - e^-t))`
from 0 to `x`. It is fitted to resistivity-against-temperature data throughout condensed-matter physics
and used in conductor design, and `J_5` has no closed form, so a fit evaluates an integral at every
step. With `x = Theta/T`:

```
J_5(x) = w H + (1 - w) L,        w = 1 / (1 + sinh(x/4.405)^9.55)

H = (x^4/4) (1 - 13 x^2/720) / (1 + 3 x^2/80)                                high-temperature branch
L = 124.4313306 - exp(-x) (x^5 + 5 x^4 + 20 x^3 + 60 x^2 + 120 x + 120)       low-temperature branch
```

is **within 0.0065% at every temperature**. The same construction gives the two other orders in use:

| order | `L` | `H` | switch `a`, `m` | largest error |
|---|---|---|---|---|
| 5 (simple metals) | as above; `124.4313306 = 120 zeta(5)` | as above | 4.405, 9.55 | 0.0065% |
| 3 (s-d scattering) | `6 zeta(3) - exp(-x)(x^3 + 3x^2 + 6x + 6)` | `(x^2/2)(1 - x^2/120)/(1 + x^2/30)` | 4.32, 9.2 | 0.0042% |
| 2 | `pi^2/3 - exp(-x)(x^2 + 2x + 2)` | `x (1 + x^2/450)/(1 + 3x^2/100)` | 4.5, 9 | 0.0048% |

Two practical notes. Code it as `w H + (1 - w) L`; the form `L + w (H - L)` loses digits at small `x`.
And type the two switch numbers as given: each branch alone is several per cent off where they meet,
and the switch works by cancelling the two errors, so a 1% change in `a` raises the error to about 0.2%.

## What exists already

- **The exact series at both ends.** The low-temperature form, the constant `n! zeta(n)` minus `exp(-k x)`
  times polynomials, is Deutsch's series (*J. Phys. A* 20, L811, 1987) and is written out in a 2024
  paper from the Das Sarma group (*Phys. Rev. B* 110, 075151, Eq. 12). The high-temperature power series
  in `x^2` is in the same paper and in Paszkowski (1999); the exact polylogarithm sum is Cvijovic's (2011).
- **The method.** Joining an exact high-temperature form to the exact low-temperature exponential series
  with one switch is what Pässler did for the Debye function (*Recent Progress in Materials* 3(4):042,
  2021), reaching the same accuracy there. A literature search on 8 December 2026 did not find it
  applied to the Bloch-Gruneisen function.
- **The closed form in use.** Goetsch, Anand, Pandey and Johnston (*Phys. Rev. B* 85, 054517, 2012): a ratio
  of polynomials in `1/T` with 12 fitted coefficients. Its authors state an absolute error below 1e-4 for
  `T < 2 Theta` and a relative error of about 3% near `T = 0.1 Theta`; we measure 3.1% at `T = 0.03 Theta`.
  Numerical libraries compute the integral itself (the "transport integrals" of GSL and of ACM
  Algorithm 757).

- **Truncated series.** Deutsch's abstract states that his series representation, cut at 20 terms, is
  within 0.1% for `T <= 10 Theta`, and within 1% with a single term for `T <= Theta/4`; the paper itself was
  not read, so which series that is, is not known to us. The low-temperature series written above does not
  behave that way (20 terms hold 0.1% only below about `2.3 Theta`), and below `Theta` it is far more
  accurate than the closed form here. A many-term series and a short closed form are different tools.

So the fair statement is: a short formula, two tuned numbers and both limits exact, about five hundred
times closer at low temperature than the fitted closed form in use.

## What is exact in it

Everything in `L` and `H`: `L` is the exact constant and the whole first exponential correction, and `H`
is the Pade form in `x^2` of the exact series `x^4/4 - x^6/72 + x^8/1920 - ...`. The switch falls off as
`exp(-2.17 x)`, faster than the correction it turns off, so the `T^5` law and its first exponential
correction are exact; at high temperature the linear law and its first two corrections are exact.
Only `a` and `m` were chosen to minimise the largest error.

## The proof

1. **Nullius, three gates** (`nullius judge bloch-gruneisen candidates/bloch_gruneisen.json`, law `B6`).
   - *Lean:* dimensionally homogeneous; certificate
     [`bloch-gruneisen-certificate.lean`](bloch-gruneisen-certificate.lean). The same gate rejects the law
     written with `T` in place of `T/Theta`.
   - *Data:* 80 exact points, `T/Theta` from 0.02 to 5, fitted on 40 and scored on 40.
   - *Simulation:* largest error over 400 exact points from `T/Theta` = 0.001 to 1000, 0.0065% (the bar is
     0.1%); and far out in each limit the law's deviation from `124.43 A (T/Theta)^5` and from
     `A T/(4 Theta)` matches the exact deviation.
   - The same gates kill the two limiting laws and each branch alone.
2. **Independent verification** (`python scripts/verify_bloch_gruneisen_law.py`, about half a minute; no
   referee code, 40-digit arithmetic, three ways of computing the integral). A second, separately
   written check by direct numerical integration on 600 points gives 0.0065%, 0.0042% and 0.0048%.

## How it was found

The derivation was run by an AI investigator working to a written brief, with the method of the
[Lorenz number](lorenz-seebeck.md); the numbers were recomputed independently before the gates were run,
and a second investigator searched the literature for the result.

## Citation

Mark Hallam, *A closed form for the Bloch-Gruneisen resistivity*, Nullius, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/bloch-gruneisen.md
