# Exact relations behind the closed forms

**Mark Hallam, with Nullius. 8 December 2026.**

The closed forms on these pages were found one at a time, and several of their series had terms that
vanish exactly with no explanation. Looking for the reason turned up a small set of exact relations
between the quantities themselves. Some rest on known mathematics from another part of physics; the
statements about transport measurements were not found in the sources checked. That is not a claim of
priority.

Setting, throughout: one parabolic band; a transport function `sigma_E(E) = sigma_E0 (E/k_B T)^(lam+1)`
(relaxation time `tau ~ E^(lam - 1/2)`; `lam = 0` is acoustic-phonon scattering). `s = |S| e/k_B` is the
Seebeck coefficient, `L` the Lorenz number in units of `(k_B/e)^2`, `eta` the reduced chemical potential,
`G = sigma/sigma_E0` the reduced conductivity.

## 1. The Seebeck coefficient is the entropy of a two-dimensional gas

For acoustic-phonon scattering, `G = ln(1 + e^eta)` and the Seebeck coefficient is, exactly, the entropy
per particle of an ideal two-dimensional Fermi gas whose density is `G` in units of the thermal
wavelength. The equation of state of that gas is known in closed form, so:

```
s = pi^2/(3 G) + ln(1 - e^-G) - (2/G) Li_2(e^-G)              for every G > 0
```

with `Li_2` the dilogarithm. This is the exact Seebeck coefficient against conductivity, the curve of a
Jonker plot and of the charge-transport model of Kang and Snyder for acoustic scattering, with no
Fermi-Dirac integrals and no root-finding: fitting it to measured `S` against `sigma` gives `sigma_E0`,
hence the weighted mobility, directly. Its slope is also exact:

```
ds/d ln(sigma) = G/(1 - e^-G) - s - ln(e^G - 1)               (-> -1 for a lightly doped sample)
```

The [weighted-mobility formula](weighted-mobility.md) is a 0.06% approximation to the inverse of this
relation, `G` from `s`; the forward direction needs no approximation.

**It is also a Bose quantity.** The same function can be written

```
s = J_2(G)/G + G/(e^G - 1) - ln(1 - e^-G),     J_2(x) = integral from 0 to x of t^2 / ((e^t - 1)(1 - e^-t)) dt
```

where `J_2` is the order-2 [Bloch-Gruneisen integral](bloch-gruneisen.md), a transport integral over
lattice vibrations. Electrons, which obey Fermi statistics, and vibrations, which obey Bose statistics,
give the same function here. Two consequences that had been found separately on these pages follow at
once: `exp(2 - s)` is an odd function of `G`, so the weighted-mobility series has only even powers
(every odd coefficient vanishes, not only the first and third); and the semiconductor-side coefficients
of the Fermi problems are the high-temperature (Bernoulli-number) coefficients of the Bose problem. The
classical series converge for `G < 2 pi`.

*What is known:* the closed-form equation of state of the two-dimensional ideal gases, with the
dilogarithm and the vanishing of the higher even virial coefficients (Viefers, Ravndal and Haugset,
*Am. J. Phys.*, 1995, arXiv:hep-th/9408011), and the equivalence of the two-dimensional Fermi and
Bose gases (May, *Phys. Rev.* 135, A1515, 1964; Lee, *Phys. Rev. E* 55, 1518, 1997). *What was not found:*
the identification of the acoustic-phonon Seebeck coefficient with that entropy, and so the closed form
of `S` against conductivity. Kang and Snyder's supplement (2017) gives the two limits. Novitskii and Mori (arXiv:2502.03837,
Eq. 13) give the lightly doped limit as a straight line, `s = b - ln(sigma)`, and find that it agrees with
the numerical solution down to about 90 µV/K; the formula above is exact at every doping and reduces to
that line (`s = 2 - ln G`) when `G` is small. Heo, Snyder and co-authors (2026) build their `zT` formula
on the fitted 2020 blend.

## 2. A relation between three measured quantities

Along a doping series at fixed temperature, for any exponent `lam`:

```
d(sigma L)/ds = - sigma (s + eta)        equivalently        L + dL/d ln(sigma) = - (s + eta) ds/d ln(sigma)
```

So the conductivity, the Seebeck coefficient and the electronic thermal conductivity of a set of samples
give `eta` without assuming how the carriers scatter, and one more derivative gives the exponent itself:
`lam + 1 = (eps + s') / (eps' - s')`, with `eps = s + eta` and a prime for `d/d ln(sigma)`.

Its limits should be stated as plainly as the relation. It holds within the power-law family, not for
an arbitrary transport function. It needs the electronic part of the thermal conductivity, which is
itself usually obtained from a Lorenz number. The version for the exponent takes second derivatives of
data and will be sensitive to noise. Its natural use is as a consistency test: a doping series that
violates it is not a single parabolic band with power-law scattering.

*Not found* in Price (1957), Kang and Snyder (2017, supplement), Sato and Mori (arXiv:2611.08881) or
Das Sarma and Lin (arXiv:2610.41101); it follows in a few lines from the textbook recursion for
Fermi-Dirac integrals, and the standard books (Askerov; Nolas, Sharp and Goldsmid) were not opened.

## 3. Why terms vanish

The relation above integrates to `L = [(lam + 3) <eps^2> - (lam + 1) eps^2] / (2 (lam + 2))`, where `< >`
is the average over conductivity from zero up to `sigma`. So if `eps^2 = sum c_k G^k`,

```
L = sum over k of  c_k (2 - k (lam + 1)) / (2 (lam + 2)(k + 1))  G^k
```

and the `k`-th term of the Lorenz number vanishes exactly when `k (lam + 1) = 2`: second order for
acoustic scattering, first order for `lam = 1`, never for ionised impurities. That is the pattern found
term by term in the [Lorenz number](lorenz-seebeck.md) and its
[other-scattering](lorenz-other-scattering.md) forms; it depends only on the exponent, not on the
dimension of the band. (The matching sevens in `7/81000` and `7/86400` are not a deeper identity: both
come from the same two Bernoulli numbers.)

## 4. Exact metal-side relations

For whole-number `lam` the Fermi-Dirac integrals are polynomials up to exponentially small terms, and
`eta` can be eliminated exactly. With `X = L + s^2` and `Y = 5 L + s^2`:

```
lam = 0:   X = pi^2/3                                              (L = L0 - S^2)
lam = 1:   75 X^2 - 50 pi^2 X - 16 pi^2 Y + 35 pi^4 = 0,    i.e.   L = 13 pi^2/15 - s^2 - (8 pi/15) sqrt(pi^2 - 3 s^2)
lam = 2:   135 X^3 - 135 pi^2 X Y + 189 pi^4 Y - 245 pi^6 = 0
```

The first is in print as an approximation (see the Lorenz page). For `lam = 1` the polynomials in `eta`
are in Villa Cortes and co-authors (arXiv:2608.14850, a graphene transport function that reduces to
this case); eliminating `eta` is one more line. The `lam = 2` cubic was not found.

## 5. Consistency between the pages

For acoustic scattering the Hall factor `r_H`, the Einstein ratio `D/mu`, the carrier density and the
weighted-mobility factor `g = 1/G` satisfy `r_H (e D)/(mu k_B T) = (3 pi/8) (n/N_c)^2 g^2` identically. It
is elementary, and it gives a free cross-check of four of the closed forms against each other.

## The proof

`python scripts/verify_exact_relations.py` (about half a minute; mpmath and SymPy only): 130 assertions,
in exact rational arithmetic where a statement is algebraic and at 50 digits where it is numerical,
covering every statement above, non-integer exponents included. The relations of sections 1, 2 and 4
were also re-derived numerically with separately written code before this page was written, including
the entropy of the two-dimensional gas computed from its defining integral.

## How it was found

By asking why the coefficients vanish. An AI investigator worked to a written brief; the results were
checked independently, and a second investigator then searched the literature for each statement.

## Citation

Mark Hallam, *Exact relations behind the closed forms*, Nullius, 8 December 2026.
https://github.com/mark-hallam/nullius/blob/main/docs/findings/exact-relations.md
