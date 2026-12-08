# Nullius verification report

**Result: PASS — 10/10 sections pass** (scale `full`, seed 2026, 2026-12-08 05:55 UTC, 1195 s)

Nullius `16653e2` · Lean (version 4.36.0, arm64-apple-darwin24.6.0, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release) · Python 3.13.12 · numpy 2.5.5 · scipy 1.18.1 · sympy 1.14.0  
Kernel sha256 `f36f67eeabacd5db…` · reproduce with `nullius verify --scale full --seed 2026`

Sections 1–2 are **proofs**: theorems checked by the Lean kernel. Sections 3–10 are **measurements**; where a rate is estimated, the bracket is its exact (Clopper–Pearson) 95% confidence interval.

## 1. Kernel theorems — PASS

13 theorems about the dimension checker (nullius/KernelTheorems.lean), proved from scratch in 20 independent Lean runs: 20/20 proved every one. No `sorry`; the only axioms are Lean's standard three (propext, Classical.choice, Quot.sound).

| theorem | statement | axioms |
|---|---|---|
| `Q.beq_refl` | `(a : Q) : a.beq a = true` | Classical.choice, Quot.sound, propext |
| `Q.beq_comm` | `(a b : Q) : a.beq b = b.beq a` | Classical.choice, Quot.sound, propext |
| `Dim.beq_refl` | `(d : Dim) : d.beq d = true` | Classical.choice, Quot.sound, propext |
| `Dim.beq_comm` | `(a b : Dim) : a.beq b = b.beq a` | Classical.choice, Quot.sound, propext |
| `homogeneous_self` | `(e : Ex) (d : Dim) (h : e.dim = some d) : homogeneous e e = true` | Classical.choice, Quot.sound, propext |
| `homogeneous_comm` | `(a b : Ex) : homogeneous a b = homogeneous b a` | Classical.choice, Quot.sound, propext |
| `add_unlike_is_ill_formed` | `(a b : Ex) (x y : Dim) (ha : a.dim = some x) (hb : b.dim = some y) (hxy : x.beq y = false) : (Ex.add a b).dim = none` | Classical.choice, Quot.sound, propext |
| `fn_of_dimensional_is_ill_formed` | `(s : String) (a : Ex) (d : Dim) (h : a.dim = some d) (hd : d.beq Dim.one = false) : (Ex.fn s a).dim = none` | Classical.choice, Quot.sound, propext |
| `mul_adds_exponents` | `(a b : Ex) (x y : Dim) (ha : a.dim = some x) (hb : b.dim = some y) : (Ex.mul a b).dim = some (x.mul y)` | Classical.choice, Quot.sound, propext |
| `ill_formed_never_homogeneous` | `(a b : Ex) (h : b.dim = none) : homogeneous a b = false` | Classical.choice, Quot.sound, propext |
| `numbers_are_dimensionless` | `: Ex.num.dim = some Dim.one` | Classical.choice, Quot.sound, propext |
| `pow_scales_exponents` | `(a : Ex) (x : Dim) (k : Q) (ha : a.dim = some x) (hk : k.ok = true) : (Ex.pow a k).dim = some (x.pow k)` | Classical.choice, Quot.sound, propext |
| `fitted_power_of_dimensional_is_ill_formed` | `(a b : Ex) (x y : Dim) (ha : a.dim = some x) (hb : b.dim = some y) (hx : x.beq Dim.one = false) : (Ex.powe a b).dim = none` | Classical.choice, Quot.sound, propext |

## 2. Verdict certificates — PASS

Every formal verdict on the 32 reference laws is a Lean theorem: 25 proofs of `homogeneous lhs rhs = true`, 7 proofs of `homogeneous lhs rhs = false`. Each certificate was re-checked in its own fresh Lean process: 32/32 compile. Re-check any of them yourself with `lean <file>`.

| law | theorem proved | re-checked | sha256 |
|---|---|---|---|
| K1 | `homogeneous_law` | yes | `f73fdba463ad` |
| K2 | `homogeneous_law` | yes | `f4a12ad99d9b` |
| K3 | `homogeneous_law` | yes | `8d1a4778c32c` |
| K4 | `homogeneous_law` | yes | `3a43e8efe841` |
| K5 | `not_homogeneous_law` | yes | `106e3b87e0cf` |
| K6 | `homogeneous_law` | yes | `ba98492444fe` |
| K7 | `homogeneous_law` | yes | `b606e21be1e5` |
| K8 | `homogeneous_law` | yes | `205ef1edf7d2` |
| K9 | `not_homogeneous_law` | yes | `b59cda47d525` |
| B1 | `homogeneous_law` | yes | `400f2997a8af` |
| B2 | `homogeneous_law` | yes | `18e8fb72c65a` |
| B3 | `homogeneous_law` | yes | `9d238f7528b3` |
| B4 | `homogeneous_law` | yes | `8e524d75473a` |
| B5 | `not_homogeneous_law` | yes | `1595bedd7a89` |
| B6 | `not_homogeneous_law` | yes | `7c3e178f9913` |
| B7 | `homogeneous_law` | yes | `a31307b173d9` |
| H1 | `homogeneous_law` | yes | `62d1d0912282` |
| H2 | `homogeneous_law` | yes | `11ba490645a0` |
| H3 | `homogeneous_law` | yes | `bbbfbf5c5c43` |
| H4 | `homogeneous_law` | yes | `0df9aa2b00f3` |
| H5 | `not_homogeneous_law` | yes | `a32fd26201ae` |
| H6 | `homogeneous_law` | yes | `c8a54df99262` |
| H7 | `homogeneous_law` | yes | `93bfd8898758` |
| H8 | `homogeneous_law` | yes | `9f7d76aea80e` |
| H9 | `homogeneous_law` | yes | `94bf12fc7ec7` |
| H10 | `homogeneous_law` | yes | `987437990129` |
| W1 | `homogeneous_law` | yes | `84e1e82dc8df` |
| W2 | `homogeneous_law` | yes | `04c78c4298a8` |
| W3 | `homogeneous_law` | yes | `65de526a3287` |
| W4 | `not_homogeneous_law` | yes | `8557d74cdacb` |
| W5 | `not_homogeneous_law` | yes | `fe47338740bd` |
| W6 | `homogeneous_law` | yes | `1a927c989c89` |

## 3. Known answers — PASS

32/32 reference laws end exactly where physics says they should.

| law | expected | got |
|---|---|---|
| K1 Newton two-body law | survives | survives |
| K2 Kepler with central mass only | simulation | simulation |
| K3 Reduced-mass mix-up | simulation | simulation |
| K4 Missing 2 pi | data | data |
| K5 Wrong exponent on a | formal | formal |
| K6 Pure power law | data | data |
| K7 Spurious eccentricity factor | simulation | simulation |
| K8 Fitted prefactor | survives | survives |
| K9 Fitted power on a dimensional quantity | formal | formal |
| B1 Planck 1900 | survives | survives |
| B2 Rayleigh-Jeans | data | data |
| B3 Wien approximation | data | data |
| B4 Fermi-Dirac mix-up | data | data |
| B5 Missing k_B in the exponent | formal | formal |
| B6 Wrong power of frequency | formal | formal |
| B7 Planck with fitted emissivity | survives | survives |
| H1 Bohr with reduced mass | survives | survives |
| H2 Bohr, infinite nuclear mass | data | data |
| H3 No nuclear charge | data | data |
| H4 1/n instead of 1/n^2 | data | data |
| H5 e^2 instead of e^4 | formal | formal |
| H6 h and hbar mixed up | data | data |
| H7 Fitted Rydberg energy, no mass correction | data | data |
| H8 Fitted Rydberg energy with reduced mass | simulation | simulation |
| H9 Quantum defect, fitted | survives | survives |
| H10 First-order reduced mass | simulation | simulation |
| W1 Sommerfeld (quantum free electrons) | data | data |
| W2 Drude classical | data | data |
| W3 Drude 1900 (two compensating errors) | data | data |
| W4 Missing square | formal | formal |
| W5 No temperature | formal | formal |
| W6 Fitted Lorenz number | survives | survives |

## 4. Lean vs an independent Python checker — PASS

10,000 freshly generated random laws (2,877 homogeneous, 7,123 not, according to Lean). Agreement: **10,000/10,000**. Disagreement rate 95% CI: [0%, 0.0369%].

## 5. Unit covariance (an oracle with no dimension algebra) — PASS

2,000 of those laws evaluated numerically in 6 random systems of units each. Every law Lean proved homogeneous gave identical physics in every system (578); every law Lean refuted changed its physics in some system (1,410). Contradictions: **0** (95% CI [0%, 0.185%]). Not testable numerically (no finite values): 12; ambiguous (deviation between 1e-9 and 1e-6): 0.

## 6. Calibration of the data gate — PASS

Synthetic data generated from the accepted law with the noise the gate assumes. A true law should be killed at rate alpha = 0.1%, and a fraction t of its p-values should fall below t for every t. The section passes when the p-values are uniform (Kolmogorov–Smirnov p ≥ 0.001) and kills are not significantly above alpha (exact one-sided binomial p ≥ 0.001); each test alone raises a false alarm 1 time in 1,000.

| pack | true law killed | 95% CI | excess over alpha (binomial p) | p below 1% / 5% | uniform (KS p) | errors caught ≥95% of the time |
|---|---|---|---|---|---|---|
| kepler | 47/50,000 (0.094%) | [0.0691%, 0.125%] | none (0.68) | 0.956% / 5.05% | yes (0.99) | ≥ 3% |
| blackbody | 61/50,000 (0.122%) | [0.0933%, 0.157%] | none (0.072) | 1% / 4.93% | yes (0.92) | ≥ 0.1% |
| hydrogen | 44/50,000 (0.088%) | [0.0639%, 0.118%] | none (0.82) | 0.996% / 5.04% | yes (0.09) | ≥ 0.01% |
| wiedemann-franz | 50/50,000 (0.1%) | [0.0742%, 0.132%] | none (0.52) | 1.01% / 4.99% | yes (0.14) | ≥ 30% |

## 7. Mutation testing — PASS

Accepted laws corrupted in 1,110 distinct ways over seeds [0, 1, 2, 3, 4] (algebraically identical mutants, 40, skipped). Killed: **1,110/1,110** — by Lean 810, by data 280, by simulation 20. Miss rate 95% CI: [0%, 0.332%]. Positive control: the unmutated law, judged in the same batch, survived in 15/15 batches; Lean left 0 mutants undecided (every formal kill carries a refutation certificate).

## 8. Simulators vs closed-form solutions — PASS

| simulator | closed form | cases | worst relative error | tolerance |
|---|---|---|---|---|
| two-body orbit integrator | Newton: T = 2 pi sqrt(a^3 / G(M+m)) | 5 | 7.80e-11 | 1e-08 |
| radial Schrodinger solver | E_n = -Z^2 / 2n^2 (atomic units) | 9 | 1.31e-09 | 1e-07 |
| Boltzmann transport integrals | Sommerfeld: L = (pi^2/3)(k_B/e)^2 | 3 | 1.38e-05 | 1e-04 |
| spectral energy integral | Stefan-Boltzmann: pi^4/15 | 3 | 2.30e-09 | 1e-06 |

## 9. Determinism and golden master — PASS

Every pack judged twice from scratch (no cache): identical output in 4/4 packs. Golden master checked for kepler, blackbody, hydrogen, wiedemann-franz: 0 mismatches.

| pack | sha256 of verdicts (run 1) | run 2 identical |
|---|---|---|
| kepler | `05094a82245d80ca` | yes |
| blackbody | `7003bd29d65f52ac` | yes |
| hydrogen | `bd79a2f3c55ae173` | yes |
| wiedemann-franz | `8b5ba4da96566765` | yes |

## 10. Fuzzing — PASS

5,000 random strings and token soups: 0 crashes, slowest 0.1 ms. 400 of them judged as laws for the CMB: 0 survived.

## What this does not prove

- Surviving all three gates means a law was not refuted by these data and simulations at the resolution in section 6; it does not make the law true.
- By design the data gate kills a true law about once in a thousand trials (alpha = 0.1%).
- Errors smaller than the resolution in section 6 can survive the data gate; the simulation gate catches many of them, but not all (section 7).
- The trusted base is the Lean kernel, the 80-line Lean definitions in NulliusKernel.lean (section 1 proves their key properties), the Python transcription (tested in sections 4–5), the data files (hashes below) and the simulators (section 8).

Data files: bcs_critical_field.csv `84c5c0040186`, bcs_gap.csv `f5454b1d5077`, bloch_gruneisen.csv `c1c5bfc829e4`, einstein_relation.csv `9eac21c31060`, firas_monopole.csv `cc8fb58bf4bd`, hall_factor_spb.csv `375f3a0ac738`, kepler_orbits.csv `6179c5de7e8d`, lorenz_lam1_spb.csv `6717029b7ed9`, lorenz_lam2_spb.csv `6206c538072a`, lorenz_spb.csv `96e45a4416c7`, metals_lattice.csv `4792761113d3`, metals_transport.csv `b8a0226e3d65`, pisarenko_spb.csv `2811f7c8f0f1`, seebeck_mass_spb.csv `d64e85a71ba5`, weighted_mobility_spb.csv `479243a38c7a`, hydrogenic_levels.csv `4a6895d2c10d`
