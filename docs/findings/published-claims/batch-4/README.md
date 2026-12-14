## Batch 4: handbook formulas, pipe friction, heat transfer, pendulums, coils and more (14 December 2026)

Folder `batch-4/` (results, and a script that re-runs every proof); exact definitions in `nullius/published4.py`. Same method and the same two-sided results as the earlier batches. The table lists the 109 entries whose sources an independent checker opened itself (formula compared digit by digit, claim found, worst error recomputed inside the proven interval). Printed lower bounds are rounded down and ceilings up.

**One labelling rule, applied by code** (q the quoted figure, u one unit in its last quoted digit, [W, B] the proven interval):

- **holds**: B <= q: the proven ceiling is at or below the quoted figure.
- **holds only to rounding**: B > q, but B agrees with q at the digits quoted: B <= q + u/2 (B rounded to the quoted digits gives q). For a figure that its source gives as a measured or tabulated value and not as a guarantee, a difference of at most one unit in the last quoted digit counts as agreement (B <= q + u): such a figure may have been cut and not rounded, or sampled between its points. In every case the proven ceiling must also be within 10% of the quoted figure (B <= 1.10 q): a figure quoted to one digit and overshot by more than a tenth is not called rounding, whatever it rounds to.
- **slightly too optimistic**: not 'holds only to rounding', and the proven excess is at most a tenth of the quoted figure (W <= 1.10 q).
- **too optimistic**: not 'holds only to rounding', and the error is proven to pass the quoted figure by more than a tenth of it (W > 1.10 q). This includes a figure quoted to one digit that the proven error rounds to but overshoots by more than a tenth.
- **as printed (correction case)**: the formula as printed does not meet the quoted figure (it would be 'slightly too optimistic' or 'too optimistic'), but a single change that we name (one constant or one symbol, as in another printing or as the numbers indicate) does meet it (it would be 'holds' or 'holds only to rounding'): a probable misprint or a coefficient rounded in the copy read, not an over-claim. Both figures are given, and the corrected one is marked proven or computed.
- **proven error supplied**: no figure is quoted for this formula, quantity and range in a source that was opened: the proven error is supplied and nothing is judged.
- An entry carries the least favourable label among its label-setting claims. Where the original source's own accuracy statement for the formula was read and judged, it alone sets the label; figures that later sources give for the same formula are judged and shown but do not set it. Where no original statement was read, the later sources' figures set the label, and the entry says they come from later sources. A figure quoted for a narrower range or a single point of the entry's formula is judged against the error proven on that range or at that point. If the least favourable label is 'slightly too optimistic' or 'too optimistic' and another label-setting claim, or another reading of the same claim, holds (or holds to rounding), the label says so: '(one claim or reading; another holds)', and both are stated. A computed figure never turns a label into 'holds' or 'holds only to rounding'; where the kinder reading rests on a computed figure the label says '(one reading; another holds on a computed figure, not proven)'. An entry none of whose claims carries a judged figure is 'proven error supplied'.
- Each claim is judged on the kindest reading that is accurate: the quantity, range and error measure its source uses where that can be told. A claim taken from a later source (Wikipedia, a review, a textbook table) is marked 'later source' and is not attributed to the original author.

### Handbook approximations (Abramowitz and Stegun): error function, normal distribution, exponential integral, elliptic integrals, gamma, elementary functions

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Error function, formula with a 16th power of a polynomial (Abramowitz and Stegun 7.1.28) | 0 <= x < oo | 2.602e-7 to 2.604e-7 (absolute) | /eps/ <= 3e-7 (A&S 7.1.28) | holds |
| Normal distribution function, 3-term formula in t = 1/(1 + p x) (Abramowitz and Stegun 26.2.16) | 0 <= x < oo | 1.1525e-5 to 1.154e-5 (absolute) | /eps/ < 1e-5 (A&S 26.2.16) | too optimistic |
| Normal distribution function, 5-term formula in t = 1/(1 + p x) (Abramowitz and Stegun 26.2.17), the Zelen-Severo formula | 0 <= x < oo | 7.4516e-8 to 7.456e-8 (absolute) | /eps/ < 7.5e-8 (A&S 26.2.17) | holds |
| Normal density, reciprocal of an even polynomial of degree 6 (Abramowitz and Stegun 26.2.20) | 0 <= x < oo | 0.0025388 to 0.002541 (absolute) | /eps/ < 2.7e-3 (A&S 26.2.20) | holds |
| Normal density, reciprocal of an even polynomial of degree 10 (Abramowitz and Stegun 26.2.21) | 0 <= x < oo | 2.2198e-4 to 2.221e-4 (absolute) | /eps/ < 2.3e-4 (A&S 26.2.21) | holds |
| Inverse normal distribution (normal quantile), rational formula in t = sqrt(ln(1/p^2)) (Abramowitz and Stegun 26.2.22) | 0 < p <= 0.5 | 0.0028232 to 0.002825 (absolute) | /eps/ < 3e-3 (A&S 26.2.22) | holds |
| Inverse normal distribution (normal quantile), rational formula in t = sqrt(ln(1/p^2)) (Abramowitz and Stegun 26.2.23) | 0 < p <= 0.5 | 4.4472e-4 to 4.45e-4 (absolute) | /eps/ < 4.5e-4 (A&S 26.2.23) | holds |
| Exponential integral E1 for small argument, polynomial for E1(x) + ln x (Abramowitz and Stegun 5.1.53) | 0 <= x <= 1 | 2.2897e-7 to 2.291e-7 (absolute) | /eps/ < 2e-7 (A&S 5.1.53) | too optimistic |
| Exponential integral E1 for x >= 10, ratio of two polynomials of degree 2 for x exp(x) E1(x) (Abramowitz and Stegun 5.1.55) | 10 <= x < oo | 9.5928e-8 to 9.598e-8 (absolute) | /eps/ < 1e-7 (A&S 5.1.55) | holds |
| Complete elliptic integral of the second kind E(m), polynomials of degree 4 in m1 = 1 - m with a logarithm (Abramowitz and Stegun 17.3.36) | 0 <= m < 1 | 1.5709e-8 to 1.572e-8 (absolute) | /eps/ < 2e-8 (A&S 17.3.36) | holds |
| Common logarithm, two-term formula in t = (x - 1)/(x + 1) (Abramowitz and Stegun 4.1.41) | 1/sqrt(10) <= x <= sqrt(10) | 6.0299e-4 to 6.033e-4 (absolute) | /eps/ <= 6e-4 (A&S 4.1.41) | holds only to rounding |
| Common logarithm, five-term formula in t = (x - 1)/(x + 1) (Abramowitz and Stegun 4.1.42) | 1/sqrt(10) <= x <= sqrt(10) | 1.3332e-7 to 1.334e-7 (absolute) | /eps/ <= 1e-7 (A&S 4.1.42) | too optimistic |
| Natural logarithm ln(1 + x), polynomial of degree 5 (Abramowitz and Stegun 4.1.43) | 0 <= x <= 1 | 9.939e-6 to 9.945e-6 (absolute) | /eps/ <= 1e-5 (A&S 4.1.43) | holds |
| Natural logarithm ln(1 + x), polynomial of degree 8 (Abramowitz and Stegun 4.1.44) | 0 <= x <= 1 | 3.2238e-8 to 3.226e-8 (absolute) | /eps/ <= 3e-8 (A&S 4.1.44) | holds only to rounding |
| Exponential exp(-x) on 0 <= x <= ln 2, polynomial of degree 4 (Abramowitz and Stegun 4.2.44) | 0 <= x <= ln 2 | 3.1516e-6 to 3.154e-6 (absolute) | /eps/ <= 3e-5 (A&S 4.2.44) | holds |
| Exponential exp(-x) on 0 <= x <= ln 2, polynomial of degree 7 (Abramowitz and Stegun 4.2.45) | 0 <= x <= ln 2 | 6.6653e-11 to 6.669e-11 (absolute) | /eps/ <= 2e-10 (A&S 4.2.45) | holds |
| Power of ten 10^x on 0 <= x <= 1, square of a polynomial of degree 4 (Abramowitz and Stegun 4.2.46) | 0 <= x <= 1 | 7.201e-4 to 7.205e-4 (absolute) | /eps/ <= 7e-4 (A&S 4.2.46) | holds only to rounding |
| Power of ten 10^x on 0 <= x <= 1, square of a polynomial of degree 7 (Abramowitz and Stegun 4.2.47) | 0 <= x <= 1 | 4.9574e-8 to 4.96e-8 (absolute) | /eps/ < 5e-8 (A&S 4.2.47) | holds |
| Cosine on 0 <= x <= pi/2, even polynomial of degree 4 (Abramowitz and Stegun 4.3.98) | 0 <= x <= pi/2 | 0.0011879 to 0.001189 (absolute) | /eps/ <= 9e-4 (A&S 4.3.98) | too optimistic |
| Cosine on 0 <= x <= pi/2, even polynomial of degree 10 (Abramowitz and Stegun 4.3.99) | 0 <= x <= pi/2 | 2.3081e-9 to 2.31e-9 (absolute) | /eps/ <= 2e-9 (A&S 4.3.99) | too optimistic |
| Tangent, tan(x)/x on 0 <= x <= pi/4, even polynomial of degree 4 (Abramowitz and Stegun 4.3.100) | 0 <= x <= pi/4 | 0.001143 to 0.001144 (absolute) | /eps/ <= 1e-3 (A&S 4.3.100) | too optimistic (one claim or reading; another holds) |
| Tangent, tan(x)/x on 0 <= x <= pi/4, even polynomial of degree 12 (Abramowitz and Stegun 4.3.101) | 0 <= x <= pi/4 | 2.4519e-8 to 2.454e-8 (absolute) | /eps/ <= 2e-8 (A&S 4.3.101) | too optimistic (one claim or reading; another holds) |
| Arcsine on 0 <= x <= 1, pi/2 minus sqrt(1 - x) times a polynomial of degree 3 (Abramowitz and Stegun 4.4.45) | 0 <= x <= 1 | 6.7526e-5 to 6.757e-5 (absolute) | /eps/ <= 5e-5 (A&S 4.4.45) | too optimistic |
| Arcsine on 0 <= x <= 1, pi/2 minus sqrt(1 - x) times a polynomial of degree 7 (Abramowitz and Stegun 4.4.46) | 0 <= x <= 1 | 2.1794e-8 to 2.181e-8 (absolute) | /eps/ <= 2e-8 (A&S 4.4.46) | holds only to rounding |
| Arctangent on -1 <= x <= 1, odd polynomial of degree 9 (Abramowitz and Stegun 4.4.47) | -1 <= x <= 1 | 1.1491e-5 to 1.15e-5 (absolute) | /eps/ <= 1e-5 (A&S 4.4.47) | too optimistic |
| Arctangent, arctan(x)/x on 0 <= x <= 1, even polynomial of degree 16 (Abramowitz and Stegun 4.4.49) | 0 <= x <= 1 | 1.7351e-8 to 1.737e-8 (absolute) | /eps/ <= 2e-8 (A&S 4.4.49) | holds |

### Handbook approximations (Abramowitz and Stegun): Bessel and Kelvin functions

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Bessel function J0 for /x/ <= 3 (Abramowitz and Stegun 9.4.1) | -3 <= x <= 3 | 4.8746e-8 to 4.878e-8 (absolute) | /epsilon/ < 5e-8 (A&S 9.4.1, p. 369) | holds |
| Bessel function J1 for /x/ <= 3 (Abramowitz and Stegun 9.4.4) | -3 <= x <= 3 | 1.2057e-8 to 1.207e-8 (absolute) | /epsilon/ < 1.3e-8 (A&S 9.4.4, p. 370) | holds |
| Derivative kei' x for 0 < x <= 8 (Abramowitz and Stegun 9.11.8) | 0 < x <= 8 | 6.3056e-8 to 6.309e-8 (absolute) | /epsilon/ < 7e-8 (A&S 9.11.8, p. 385) | holds |
| Modified Bessel function K0 for x >= 2 (Abramowitz and Stegun 9.8.6) | 2 <= x < infinity | 1.823e-7 to 1.824e-7 (absolute) | /epsilon/ < 1.9e-7 (A&S 9.8.6, p. 379) | holds |

### Gamma function, Lambert W, error function and normal distribution: closed forms in general use

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Stirling's formula for the factorial, from n = 1 (Stirling 1730) | x >= 1 | 7.7862% to 7.791% | 'about 8% wrong for 1!' (Sethna, Cornell) | holds |
| Stirling's formula with the first correction term, 1 + 1/(12 n) | x >= 1 | 0.10182% to 0.1019% | 'three or four significant digits for most arguments' (Toth) | proven error supplied |
| Gosper's factorial approximation (as given in MathWorld) | x >= 1 | 0.39781% to 0.3981% | 'a better approximation' (MathWorld; no figure) | proven error supplied |
| Windschitl's gamma approximation without the 1/(810 x^6) term | real x >= 8 | 1.8566e-8 to 1.858e-8 | '8+ digits of precision' above 8 (Toth) | holds only to rounding |
| Nemes's gamma approximation (Nemes 2007) | real x >= 24 (headline figures: real x >= 8) | 1.9648e-8 to 1.966e-8 | relative error below 1e-10 for real x >= 24 (Nemes 2010, abstract) | holds |
| Barry et al. closed form for the Lambert W function, branch W-1 (1993, quoted 2000) | -1/e <= x < 0 | 0.025262% to 0.02528% | maximum relative error 0.025% (Barry et al.) | holds only to rounding |
| Polya's approximation of the normal distribution function (Polya 1945) | all x | 0.0031458 to 0.003148 (absolute) | error under 0.71 per cent of 2 Phi(x) - 1 (Polya); 0.003 at z = 1.6 (Bowling et al., Table 1) | holds |
| Bowling et al. logistic approximation of the normal distribution function (2009) | all x | 1.4144e-4 to 1.416e-4 (absolute) | max error < 0.00014 for the entire range (Bowling et al. 2009) | holds only to rounding |
| Hyperbolic-tangent approximation of the error function, tanh((2/sqrt pi)(x + (11/123) x^3)) | all x | 3.5797e-4 to 3.5799e-4 (absolute) | /erf - z/ < 0.000358 for all x (Wikipedia) | holds |
| Borjesson-Sundberg approximation of the Gaussian Q function (best approximation; 1979) | x >= 0 | 0.27492% to 0.27496% | max relative error 0.27% (Borjesson-Sundberg, via Wikipedia) | holds only to rounding |
| Borjesson-Sundberg approximation of the Gaussian Q function (best lower bound; 1979) | x >= 0 | 1.1723% to 1.1726% | max relative error 1.17% (Borjesson-Sundberg, via Wikipedia) | holds only to rounding |
| Numerical Recipes complementary error function erfcc (Chebyshev-fitted exponential form) | all real x | 1.0708e-7 to 1.072e-7 | fractional error everywhere < 1.2e-7 (Numerical Recipes) | holds |

### Fermi-Dirac integrals, inverse Langevin function, Debye heat capacity

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Fermi-Dirac integral of order 1/2, closed form of Aymerich-Humet, Serra-Mestres and Millan (1981) | all eta | 0.53121% to 0.5313% | error below 0.53% (authors' abstract, 1981); about +/-0.5% (Pierret's textbook) | holds only to rounding |
| Fermi-Dirac integral of order 3/2, closed form of Aymerich-Humet, Serra-Mestres and Millan (1981) | all eta | 0.62562% to 0.626% | error below 0.63% for order 3/2 (authors' abstract, 1981) | holds |
| Fermi level from carrier density, four-term series (Joyce and Dixon, 1977) | eta <= 5.5 | 0.0095243 to 0.00953 (absolute) | /error in eta/ <= 0.01 up to eta about 5.5 (Kim-Lundstrom notes, after Blakemore) | holds |
| Fermi level from carrier density, full-range closed form (Nilsson, 1973): error in the reduced Fermi energy | -10 <= eta <= 20 | 0.0058219 to 0.005825 (absolute) | /error in eta/ <= 0.01 or <= 0.005 (Kim-Lundstrom notes, after Blakemore); about ±0.5% (Pierret) | proven error supplied |
| Boltzmann (non-degenerate) form of the Fermi-Dirac integral of order 1/2, for eta <= -3 | eta <= -3 | 1.7439% to 1.745% | closely approximated when eta <= -3 (Pierret's textbook; no figure) | proven error supplied |
| Inverse Langevin function, rounded Pade approximant (Cohen, 1991) | 0 < y < 1 | 4.9372% to 4.9374% | max relative error 4.9% (Wikipedia); 4.94% (Benitez-Montans) | holds only to rounding |
| Inverse Langevin function, Jedynak's approximant (2015) | 0 < y < 1 | 1.5137% to 1.5138% | max relative error 1.5% (Wikipedia); less than 1.52% (Petrosyan) | holds only to rounding |
| Inverse Langevin function, Kroger's approximant (2015) | 0 < y < 1 | 0.2753% to 0.27532% | less than 0.28% (Wikipedia, Petrosyan); 0.275% (Benitez-Montans) | holds only to rounding |
| Inverse Langevin function, Petrosyan's approximant (2017) | 0 < y < 1 | 0.17895% to 0.17896% | less than 0.18% relative error (Petrosyan); 0.179% (Benitez-Montans) | holds |
| Inverse Langevin function, error-corrected Cohen approximant (Nguessong, Beda and Peyraut, 2014) | 0 < y < 1 | 0.046541% to 0.046542% | 0.0465% (Benitez-Montans) | holds only to rounding |
| Inverse Langevin function, Jedynak's [9/2] approximant (2017) | 0 < y < 1 | 0.076942% to 0.076944% | equal to 0.076% (author's abstract); 'less than 0.076%' (Wikipedia); 0.0769% (Benitez-Montans, measured) | holds only to rounding |
| Inverse Langevin function, error-minimised approximant (Marchi and Arruda, 2015) | 0 < y < 1 | 0.0043787% to 0.0043789% | 0.00437% (Benitez-Montans) | holds only to rounding |
| Inverse Langevin function, optimal rational approximant R_2,1 (Jedynak, 2018) | 0 < y < 1 | 13.009% to 13.011% | maximum relative error 13% (Wikipedia table, after Jedynak 2018) | holds only to rounding |
| Inverse Langevin function, optimal rational approximant R_3,1 (Jedynak, 2018) | 0 < y < 1 | 0.96918% to 0.96921% | maximum relative error 0.95% (Wikipedia table, after Jedynak 2018) | as printed (correction case) |
| Inverse Langevin function, optimal rational approximant R_5,1 (Jedynak, 2018) | 0 < y < 1 | 0.16148% to 0.16149% | maximum relative error 0.16% (Wikipedia table, after Jedynak 2018) | holds only to rounding |
| Inverse Langevin function, optimal rational approximant R_3,4 (Jedynak, 2018) | 0 < y < 1 | 0.082185% to 0.082188% | maximum relative error 0.082% (Wikipedia table, after Jedynak 2018) | holds only to rounding |

### Explicit approximations of the Colebrook pipe-friction equation

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Chen's explicit friction factor formula (Chen, 1979) | Re 4000-1e8, eps/D 0-0.05 | 0.32555% to 0.3258% | max error of f 0.324% (Genic et al. 2011, measured) | slightly too optimistic |
| Romeo, Royo and Monzon's explicit friction factor formula (2002) | Re 4000-1e8, eps/D 0-0.05 | 0.14622% to 0.1463% | max error of f 0.146% (Genic et al. 2011, measured) | holds only to rounding |
| Fang, Xu and Zhou's explicit friction factor formula (2011) | Re 4000-1e8, eps/D 0-0.05 | 0.49148% to 0.4915% | max error of f 0.491% (Genic et al. 2011, measured) | holds only to rounding |
| Brkic's Lambert-W based friction factor formula, the form with 2.18 beta/Re (2011) | Re 4000-1e8, eps/D 0-0.05 | 2.8561% to 2.8565% | max error of f 2.856% (Genic et al. 2011, measured) | holds only to rounding |
| Brkic's Lambert-W based friction factor formula, the form with 10^(-0.4343 beta) (2011) | Re 4000-1e8, eps/D 0-0.05 | 3.3742% to 3.3745% | max error of f 3.374% (Genic et al. 2011, measured) | holds only to rounding |
| Round's explicit friction factor formula (Round, 1980) | Re 4000-1e8, eps/D 0-0.05 | 10.179% to 10.19% | max error of f 94.45% (Genic et al. 2011, measured) | proven error supplied |
| Brkic and Praks's Wright-omega friction factor formula (2019; eq. (26) of Praks and Brkic 2020) | Re 4000-1e8, eps/D 0-0.05 | 0.052183% to 0.05221% | max error of f 0.0497% (Praks and Brkic 2020, eq. (26)) | slightly too optimistic |
| Praks and Brkic's Wright-omega friction factor formula, eq. (27) (2020) | Re 4000-1e8, eps/D 0-0.05 | 0.010755% to 0.01077% | max error of f 0.0105% (Praks and Brkic 2020, eq. (27)) | as printed (correction case) |
| Praks and Brkic's Wright-omega friction factor formula, eq. (28) (2020) | Re 4000-1e8, eps/D 0-0.05 | 0.0047821% to 0.004785% | max error of f 0.00337% (Praks and Brkic 2020, eq. (28)) | as printed (correction case) |
| Praks and Brkic's Wright-omega friction factor formula with optimised constants, eq. (29) (2020) | Re 4000-1e8, eps/D 0-0.05 | 0.0012046% to 0.001206% | max error of f 0.0012% (Praks and Brkic 2020, eq. (29)) | holds only to rounding |
| Praks and Brkic's Wright-omega friction factor formula, eq. (22) (2020) | Re 4000-1e8, eps/D 0-0.05 | 0.12904% to 0.1292% | max error of f 0.129% (Praks and Brkic 2020, eq. (22)) | holds only to rounding |
| Praks and Brkic's Wright-omega friction factor formula, eq. (23) (2020) | Re 4000-1e8, eps/D 0-0.05 | 0.069157% to 0.0692% | max error of f 0.0691% (Praks and Brkic 2020, eq. (23)) | holds only to rounding |
| Praks and Brkic's Wright-omega friction factor formula with a corrective function, eq. (25) (2020) | Re 4000-1e8, eps/D 0-0.05 | 3.9139e-6 to 3.915e-6 | max error of f 0.000391% (Praks and Brkic 2020, eq. (25)) | holds only to rounding |
| Praks and Brkic's most accurate Wright-omega friction factor formula, eq. (30) (2020) | Re 4000-1e8, eps/D 0-0.05 | 3.9381e-6 to 3.941e-6 | max error of f 0.000024% (Praks and Brkic 2020, eq. (30)); met with 169.9 x^2 in place of the printed 169.9 Y^2 | as printed (correction case) |

### Compressible flow, infiltration and open-channel hydraulics

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Reading a pitot tube with Bernoulli's incompressible formula up to Mach 0.3 | 0 < M <= 0.3, gamma = 1.4 | 1.1287% to 1.13% | velocity error < 1% for Ma up to about 0.3 (Purdue ME 30800 example) | too optimistic |
| Series for impact pressure in terms of Mach number: q_c = q (1 + M^2/4 + M^4/40 + M^6/1600) | 0 < M <= 1, gamma = 7/5 | 9.3414e-6 to 9.347e-6 | series printed without an accuracy figure (Wikipedia, 'Impact pressure') | proven error supplied |
| Hall's rational formula for the Mach number from the Prandtl-Meyer angle (1975) | every M > 1, gamma = 7/5 | 0.054351% to 0.05438% | error in M less than 0.05% over the whole range (Hall 1975, original) | holds only to rounding |
| Hall's formula (1975): the equivalent error in the Prandtl-Meyer angle | every M > 1, gamma = 7/5 | 0.015716 to 0.01573 (absolute) | uncertainty in nu less than 0.015 degrees (Hall 1975, original) | slightly too optimistic |
| Approximate form of the Green-Ampt infiltration equation (Stone, Hawkins and Shirley, 1994) | every t > 0 | 3.4485% to 3.451% | maximum error about 3.5% (abstract of Stone et al. 1994) | holds |
| Swamee's circular critical-depth formula (1993): how far the critical-flow equation is missed | 0.1 <= y_c/D <= 0.9 | 5.0636% to 5.064% | maximum relative error 5.06% in the critical-flow equation (Binh 2020; secondary) | holds only to rounding |
| Critical depth in a circular conduit: the formula of Shang, Xu, Zhang and Zhao (2019) | 0.005 <= y_c/D < 1 | 0.18223% to 0.1824% | maximum relative error less than 0.182% (Shang et al. 2019, original) | holds only to rounding |
| Critical depth in a circular section: Vatankhah's power-law formula (as reprinted 2019/2020) | 0 < y_c/D <= 0.92 | 0.24899% to 0.249% | maximum relative error 0.249% (Shang et al. 2019, Table 2; secondary) | holds |

### Heat transfer: one-term series, lumped capacitance, fins, Stefan problem

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| One-term (Heisler) series for a sphere, at the centre, Fo >= 0.2 | Bi 0.01-100, Fo >= 0.2 | 1.0328% to 1.034% | "error under 2 percent" for Fo > 0.2 (Cengel); "less than 0.1%" for Fo >= 0.28 (Lienhard) | holds |
| One-term (Heisler) series for a sphere, at the surface, Fo >= 0.2 | Bi 0.01-100, Fo >= 0.2 | 0.66036% to 0.6607% | "error under 2 percent" for Fo > 0.2 (Cengel); "less than 0.1%" for Fo >= 0.28 (Lienhard) | holds |
| Lumped-capacitance rule Bi <= 0.1: temperature spread inside a plane wall (Bi = h L/k <= 0.1) | Bi = h L/k <= 0.1; all times | 4.7988% to 4.802% | "within 5 percent of each other" when Bi <= 0.1 (Cengel) | holds |
| Lumped-capacitance rule Bi <= 0.1: temperature spread inside a long cylinder (Bi = h Lc/k <= 0.1 with Lc = V/A = r0/2) | Bi = h Lc/k <= 0.1 with Lc = V/A = r0/2; all times | 9.2924% to 9.298% | "within 5 percent of each other" when Bi <= 0.1 (Cengel) | too optimistic (one reading; another holds on a computed figure, not proven) |
| Lumped-capacitance rule Bi <= 0.1: temperature spread inside a sphere (Bi = h Lc/k <= 0.1 with Lc = V/A = r0/3) | Bi = h Lc/k <= 0.1 with Lc = V/A = r0/3; all times | 13.543% to 13.56% | "within 5 percent of each other" when Bi <= 0.1 (Cengel) | too optimistic |
| Lumped-capacitance rule Bi <= 0.1: temperature spread inside a long cylinder (Bi = h r0/k <= 0.1) | Bi = h r0/k <= 0.1; all times | 4.8179% to 4.821% | "within 5 percent of each other" (Cengel), applied with the radius-based Biot number h r0/k <= 0.1 | holds |
| Lumped-capacitance rule Bi <= 0.1: temperature spread inside a sphere (Bi = h r0/k <= 0.1) | Bi = h r0/k <= 0.1; all times | 4.8295% to 4.832% | "within 5 percent of each other" (Cengel), applied with the radius-based Biot number h r0/k <= 0.1 | holds |
| Corrected fin length Lc = L + t/2 (Harper and Brown 1922), h t/k <= 0.0625 | h t/k <= 0.0625, any length | 1.0288% to 1.03% | "negligible" (Incropera), no figure | proven error supplied |
| Stefan problem: quasi-steady freezing or melting front (Stefan 1891), Stefan number up to 0.1 | 0 < Ste <= 0.1 | 1.6319% to 1.633% | "error of order not greater than Ste and typically much less" (Lock 1969), no figure | proven error supplied |
| Stefan problem: quasi-steady freezing or melting front (Stefan 1891), Stefan number up to 1 | 0 < Ste <= 1 | 14.037% to 14.05% | "error of order not greater than Ste and typically much less" (Lock 1969), no figure | proven error supplied |

### Pendulum period, ellipse perimeter, column effective-length factors

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Small-angle period of a simple pendulum, T0 = 2 pi sqrt(L/g) | 0 < theta0 <= 22 degrees | 0.92077% to 0.92082% | error under 1% for amplitudes under 22 degrees (HyperPhysics) | holds only to rounding |
| Kidd-Fogg large-angle pendulum period (2002) | 0 < theta0 <= 90 degrees | 0.75118% to 0.75123% | 1% accuracy up to 90 degrees (Parwani 2004); 0.75% at 90 degrees (Gatland 2007) | holds only to rounding |
| Molina's large-angle pendulum period (1997) | 0 < theta0 <= 90 degrees | 0.35467% to 0.3547% | 0.35% at 90 degrees (Gatland 2007); about 0.4% (Lima and Arun 2006) | holds only to rounding |
| Lima-Arun logarithmic formula for the pendulum period (2006) | 0 < theta0 <= 90 degrees | 0.24871% to 0.24873% | error under 0.25% up to 90 degrees (Lima and Arun 2006, abstract of the preprint) | holds only to rounding |
| Ganley's pendulum period formula (1985; Parwani 2004) | 0 < theta0 <= 90 degrees | 0.077723% to 0.077728% | 0.08% at 90 degrees; under 0.03% up to 75 degrees (Gatland 2007) | holds only to rounding |
| Arithmetic-geometric-mean pendulum period, iterate 2 (Carvalhaes and Suppes 2008) | 0 < theta0 <= 163.10 degrees | 0.99969% to 0.99975% | within 1% up to 163.10 degrees (Carvalhaes and Suppes 2008) | holds |
| The YNOT formula for the perimeter of an ellipse (Maertens 2000) | all ellipses (b/a from 0 to 1) | 0.36189% to 0.36192% | relative error always less than 0.3619% (Numericana) | holds |
| French rule for the effective length factor K of a column in a braced frame | whole chart, G from 0 to infinity | 1.376% to 1.377% | accuracy -0.5% to +1.5% (French rules, as relayed by Dumonteil 1992) | too optimistic (one claim or reading; another holds) |

### Coils, elliptic-integral ratio, stripline, skin effect, loop inductance

| Formula | Range | Proven worst error | Claim quoted for it | Verdict |
|---|---|---|---|---|
| Wheeler's continuous formula for the inductance of a single-layer coil (Wheeler, 1982) | all coil shapes | 0.087772% to 0.087781% | no more than 0.1% (Wheeler, as reported by Weaver); 0.09% (Knight) | holds |
| Wheeler's 1982 coil formula with k1 = 3.244 (Knight, 2007) | all coil shapes | 0.046919% to 0.046925% | +/-469 ppM (table), +/-470 ppM (text) (Knight 2013) | holds only to rounding |
| Wheeler's 1982 coil formula re-fitted, doubly asymptotic (Knight, 2013) | all coil shapes | 0.026543% to 0.026547% | +/-265 ppM (Knight 2013) | holds only to rounding |
| Wheeler's 1982 coil formula re-fitted for the smallest maximum error (Knight, 2013) | all coil shapes | 0.016316% to 0.016319% | +/-163 ppM (Knight 2013) | holds only to rounding |
| Weaver's continuous formula for the inductance of a single-layer coil (Weaver, 2010) | all coil shapes | 0.0020506% to 0.0020509% | +/-20.5 ppM (Weaver; Knight) | holds only to rounding |
| Weaver's continuous coil formula with the five-decimal constants of his page (Weaver, 2010) | all coil shapes | 0.0020564% to 0.0020567% | five-decimal constants: 'virtually no loss of accuracy' (Weaver); +/-21 ppM (Knight) | holds |
| Long-coil inductance formula k = 1/(1 + 0.45 d/l) (Wheeler's 1925 formula in asymptotic form; Ramo, Whinnery and Van Duzer 1965; Knight 2013) | l/d >= 0.4 | 0.33166% to 0.3319% | +/- 0.33% for l >= 0.4 D (Knight 2013) | holds only to rounding |
| Closed-form characteristic impedance of stripline, zero strip thickness (the w_e/b + 0.441 formula) | w/b >= 0.05, t = 0 | 1.372% to 1.373% | better than 1% for w/(b - t) > 0.05, t/b < 0.025 (Steer; Wikipedia) | too optimistic |
| IEC 60287 skin-effect factor of a round conductor, y_s = x_s^4/(192 + 0.8 x_s^4) | 0 < x_s <= 2.8 | 0.10664% to 0.1067% | no figure (IEC 60287-1-1 formula, valid for x_s <= 2.8) | proven error supplied |
| Knight's formula for the internal inductance of a round wire at any frequency (ACA3.74ML, Knight 2010, as corrected in the 2016 printing) | all frequencies | 0.034022% to 0.03404% | within +/-0.034% (Knight) | holds only to rounding |
| External inductance of a circular loop of round wire, L = mu r (ln(8 r/r_w) - 2) | r/r_w >= 5 | 1.4646% to 1.466% | -1.5% at r/r_w = 5, -0.32% at r/r_w = 10 (Knight 2013) | holds |

**What is new here:** the proofs. Sizes of several errors had already been measured by others, and each entry names such earlier checks; ours is then a proof of a known figure. **What is not claimed:** that any original author was wrong. A claim taken from a later source is marked as such; each handbook bound is the handbook's own, for the formula as printed; a printed formula that misses its quoted figure while one named change meets it is a correction case, not an over-claim.

Files: `results.json` (every checked entry with its claims, sources, proven interval, witness point, labels and the rule), `report.html` (the same, in plain English, written by `../build_reports.py`), `prove_published4.py` (re-runs every proof of the batch, about 20 minutes, and labels every claim through the shared `../audit_rule.py`; `--checked-only` writes only the independently checked entries; `--relabel` re-applies the labelling rule to an existing `results_raw.json`). Tests: `tests/test_published4.py`.
