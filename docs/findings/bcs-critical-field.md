# A closed form for the BCS critical field against temperature

**Mark Hallam, with Nullius. 8 December 2026.**

A methods note. The two ends of this curve are in print; added here are the exact next terms at both
ends, a re-summation that makes one branch reach the other, and the joined formula with its accuracy.

## The result

The thermodynamic critical field `H_c(T)` of a superconductor, the field that destroys
superconductivity, measures the free-energy difference between the normal and superconducting states.
In weak-coupling BCS theory it is an integral over the gap with no closed form. It is used to
extrapolate measured critical fields to zero temperature and to extract the condensation energy, almost
always through the parabola `H_c(0) (1 - t^2)`. With `t = T/T_c`, `L = ln(1/t)` and `K_0`, `K_1` the
modified Bessel functions of the second kind:

```
H_c(T) = H_c(0) sqrt( w Hi + (1 - w) Lo )

Hi = 3.0159912 t^2 L^2 exp(0.4540086 L + 0.0920241 L^2 + 0.0211161 L^3 + 0.00406162 L^4)       near T_c
Lo = 1 - 2.1148126 t^2 + 8 (t/a) K_1(a/t) + 8 K_0(a/t)^2 - 4 (t/a) K_1(2a/t),   a = 1.7638770    low temperature
w  = exp( -(0.705 (1/t - 1))^10.2 )
```

is **within 0.0005% of the exact curve at every temperature below T_c**.

A shorter form, `Lo` without its last two terms and `w = exp(-(0.56 (1/t - 1))^8.7)`, is within 0.0016%.

| formula | largest error |
|---|---|
| the parabola `1 - t^2`, in general use | 15% (near `T_c`); 3.7% of `H_c(0)` in mid-range |
| Sheahen's rule `h + D_0 sin(pi h) = 1 - t^2` (*Phys. Rev.* 149, 368, 1966), `D_0` from the exact curve | 3.2% |
| two-term series near `T_c` (Vagov et al., 2012) | 5% at `0.35 T_c`, more below |
| the first full-range candidate (below) | 0.013% |
| short form | 0.0016% |
| this formula | 0.0005% |

Errors are relative to the field itself and are our measurements on 2,599 exact points; none of the
published formulas comes with a stated accuracy on this curve that we could read.

## The numbers in it

All but the two in the switch are exact (`gamma` is Euler's constant, `zeta` the Riemann zeta function):

```
3.0159912  = 8 exp(2 gamma) / (7 zeta(3))                 2.1148126 = 2 exp(2 gamma) / 3        a = pi exp(-gamma)
0.4540086  = 31 zeta(5) / (49 zeta(3)^2)
0.0920241  = (961 zeta(5)^2 - 635 zeta(3) zeta(7)) / (1372 zeta(3)^4)
0.0211161  = (525819 zeta(3)^2 zeta(9) - 2066925 zeta(3) zeta(5) zeta(7) + 1727878 zeta(5)^3) / (1411788 zeta(3)^6)
0.00406162 = (483001483 zeta(5)^4 - 828699130 zeta(3) zeta(5)^2 zeta(7) + 138306175 zeta(3)^2 zeta(7)^2
              + 282540076 zeta(3)^2 zeta(5) zeta(9) - 58978164 zeta(3)^3 zeta(11)) / (184473632 zeta(3)^8)
```

**Low temperature.** `(H_c/H_c(0))^2 = 1 - (2 e^{2 gamma}/3) t^2 + 8 (t/a) K_1(a/t) + 8 K_0(a/t)^2 - 4 (t/a) K_1(2a/t)`,
up to terms of order `exp(-3a/t)`. The `t^2` term is the normal-state entropy; the first Bessel term is
the quasiparticle term with the gap frozen at its zero-temperature value; `8 K_0^2` comes from the
temperature dependence of the gap, and the last term is the second exponential order.

**Near T_c.** In powers of `1 - t` the field is `sqrt(B) (1-t) (1 - 0.2729957 (1-t) - 0.0948891 (1-t)^2 -
0.0434090 (1-t)^3 - 0.0212378 (1-t)^4 ...)`; the second coefficient is
`-(9604 zeta(3)^4 + 13335 zeta(3) zeta(7) - 23064 zeta(5)^2)/(57624 zeta(3)^4)`. Written instead as an
exponential in `ln(1/t)`, as above, the same four terms hold to 0.01% down to `t = 0.38`; the power series
does so only above `t = 0.75`. That re-summation is what lets the two branches meet.

Each branch alone is within 0.001% on its own side of `t = 0.39` to `0.47`, so the switch works where
both are already good. The approach to both limits is exact: the relative error goes to zero as
`t -> 1`, where the field itself vanishes.

## What exists already

- **The parabola** (Tuyn's law) and **Sheahen's rule**, one fitted amplitude on the parabola.
- **The low-temperature law** `h^2 = 1 - (2 e^{2 gamma}/3) t^2 + ...`, in lecture notes and reviews (Molinari;
  Arovas; Mirabi, Boyack and Marsiglio, arXiv:2010.02801; Wälte et al., arXiv:cond-mat/0508191, as
  `1 - 2.12 t^2`), with the remainder described as exponentially small. Johnston (*Supercond. Sci. Technol.*
  26, 115011, 2013, Eq. 23) closes the same quasiparticle integral with Bessel functions for the heat
  capacity, not for the field.
- **The slope at T_c and the first correction**: Vagov, Shanenko, Milosevic, Axt and Peeters
  (*Phys. Rev. B* 85, 014502, 2012, Eq. 43), who state that their two-term form is 5% high at `0.35 T_c`.
- **The curve as numbers**: Mühlschlegel's tables (*Z. Phys.* 155, 313, 1959) and Johnston's Table V, which
  the exact curve here reproduces to its five printed digits.

A literature search on 8 December 2026 did not find the Bessel terms written for the critical field,
any coefficient beyond Vagov's, the form in `ln(1/t)`, or a full-range formula with a stated accuracy of
0.1% or better. That is not a claim of priority. Not opened: Sheahen's paper beyond its abstract,
Mühlschlegel's tables, and the standard textbooks. Swenson's report IS-399 (Ames Laboratory, 1962, "An
integration of the BCS expression for the critical field of superconductors") has not been digitised;
its abstract, in the laboratory's annual summary IS-500, describes a numerical integration giving the
reduced gap and critical field against the square of the reduced temperature, which is a table and not a
formula. Einzel's 2003 interpolation covers the entropy and heat capacity to about a per cent, from
which the field would follow by integration; his summary gives no formula for the field.

## How it came about

The first full-range candidate, on the same day, joined the first Bessel term to a four-term power
series in `1 - t` with a switch in `t`, and was within 0.013%. It is law `C5` in the pack and passes all
three gates. Checking it against an exact curve showed that its two highest coefficients, read off
numerically, were slightly off (`-0.043359` for `-0.0434090`) and that its error did not vanish at `T_c`.
Deriving the coefficients exactly, re-summing them, and adding the second exponential order gave the
formula above, 28 times closer.

## Scope

Weak coupling, one isotropic gap. Strong-coupling superconductors such as lead depart from this curve
by more than the parabola does; the deviation of a measured curve from the weak-coupling one is itself
used as a measure of coupling strength, which is the case for having the weak-coupling curve exactly.

## The proof

1. **Nullius, three gates** (`nullius judge bcs-critical-field candidates/bcs_critical_field.json`, laws
   `C8` and `C9`).
   - *Lean:* dimensionally homogeneous; certificate
     [`bcs-critical-field-certificate.lean`](bcs-critical-field-certificate.lean). The same gate rejects
     the parabola written with `T` in place of `T/T_c`.
   - *Data:* 80 exact points, `T/T_c` from 0.05 to 0.997, fitted on 40 and scored on 40.
   - *Simulation:* largest error over 400 exact points, 0.00046% (short form 0.0016%; the bar is 0.1%);
     and far out in each limit the law's deviation from `H_c(0)` and from the linear law matches the exact
     deviation.
   - The same gates kill the parabola, the linear law, the two-term series and each branch alone.
2. **Independent verification** (`python scripts/verify_bcs_critical_field_law.py`, about half a minute).
   No referee code: two exact representations of the field agreeing to 49 digits, an independent entropy
   integral, Johnston's table, every coefficient re-derived by series reversion and checked numerically,
   and 2,599 points from `t = 0.001` to `1 - t = 1e-8`.
3. **A second independent check**, written separately from the textbook gap equation and the entropy
   integral in double precision: `-4.7e-6` at `t = 0.38`, and below `1e-5` at eight other temperatures.

To judge these laws the referee gained two functions, `besselk0` and `besselk1`; Lean's rule for them is
the one it already had for `exp` and `log` (the argument must be dimensionless).

## Citation

Mark Hallam, *A closed form for the BCS critical field against temperature*, Nullius, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/bcs-critical-field.md
