# Nullius

**Take nobody's word for it — not even an AI's.**

*Nullius in verba* is the Royal Society's motto. Nullius applies it to AI-proposed laws of nature: Claude (or anyone) proposes a law, and three independent gates try to kill it. A law is believed only once it is **proven**, **measured** and **simulated**.

| Gate | Authority | What it catches |
|---|---|---|
| **1. Lean** | The Lean 4 kernel computes the SI dimensions of both sides of the law and proves they match, or proves they don't. Every verdict is a theorem, saved as a certificate anyone can re-check with `lean`. Python only transcribes; it never does the dimension algebra. | Wrong exponents, missing constants, `exp()` of a quantity with units, fitted powers of dimensional quantities |
| **2. Data** | Weighted χ² test against published measurements with their uncertainties. Fitted constants are learned on one part of the data and scored on held-out data. | Laws that are well-formed but wrong where we have measured |
| **3. Simulation** | Trusted first-principles physics run where nobody has measured: N-body integration, the Schrödinger equation, Boltzmann transport, thermodynamic limits. | Laws that fit every measurement and are still wrong |

The first failure kills the law, and the reason goes back to the proposer for the next round. Survivors are ranked by an information criterion that charges for every fitted constant.

![How Nullius judges a proposed law](docs/how-nullius-works.png)

## First results: 32 laws, 4 domains, real data

| Pack | Data | Laws | Killed by Lean | by data | by simulation | Survive |
|---|---|---|---|---|---|---|
| Orbital periods | NASA: 9 planets (fit), 12 moons of Jupiter and Saturn (held out) | 9 | 2 | 2 | 3 | 2 |
| Thermal radiation | COBE/FIRAS cosmic microwave background spectrum, 43 frequencies | 7 | 2 | 3 | 0 | 2 |
| One-electron atoms | NIST: 66 hydrogen levels (fit), 148 He⁺ levels (held out) | 10 | 1 | 5 | 2 | 2 |
| Metals (materials) | 56 metallic elements at 300 K | 6 | 2 | 3 | 0 | 1 |

**Five laws fit every real measurement and still died in simulation:**
- Kepler with the central mass alone (41% wrong for an equal-mass binary star)
- the reduced-mass mix-up (100% wrong for an equal-mass binary)
- a spurious eccentricity factor (49% wrong on an eccentric orbit)
- the empirical Rydberg formula (wrong by a factor of 207 for muonic hydrogen: it quietly bakes in the electron's mass)
- a first-order reduced mass (collapses for positronium)

**What the survivors measured:** 2π = 6.268 ± 0.021 from planetary orbits alone; the CMB temperature as 2.72501 ± 0.00001 K (statistical) with emissivity 1.00003 ± 0.00006; the Rydberg energy to 4 parts in a million from hydrogen levels.

**A result we did not expect:** Sommerfeld's quantum Wiedemann–Franz law is *rejected* by the metals data at the 20% tolerance fixed in advance (p = 0.0008). Rare-earth metals carry up to twice the heat free electrons explain. The surviving empirical Lorenz number, 2.70 ± 0.10 × 10⁻⁸ W Ω K⁻², sits 11% above theory: heat carried by lattice vibrations and magnetic excitations. The textbook law is right about electrons; it is not a 20%-accurate law for every metal.

## Findings: closed forms for thermoelectric and semiconductor transport

Thermoelectrics labs split a measured thermal conductivity into its electronic and lattice parts with a Lorenz number estimated from the Seebeck coefficient. The formula in general use (Kim et al., 2015) is a fit, within 3.65% of the exact single-parabolic-band relation; the same authors' longer fit is within 0.33% above 10 µV/K. These closed forms are shortcuts for integrals and limits that were already in print. A literature check on 8 December 2026 found the predecessor named in each write-up. What that check did not find is the series written in the measured variable, and the fitted switches. Several books and paper PDFs were not opened, so that absence is not a claim of priority. With `s = |S| e/k_B`:

`L = (k_B/e)^2 [ C + (M - C) / (1 + (sinh(s)/0.635)^7) ]`, with `M = pi^2/3 - s^2` and `C = 2 + exp(2 - s)/4`

is within **0.05% for every S**, and both of its branches are exact statements: `L = L0 - S^2` for metals, up to exponentially small terms, and `L = (k_B/e)^2 [2 + exp(2 - s)/4]` for semiconductors, where the second- and third-order corrections vanish identically. Statement, proof and how to re-check it in ten seconds: [docs/findings/lorenz-seebeck.md](docs/findings/lorenz-seebeck.md).

The same method gives the **weighted mobility**, the number thermoelectric materials are compared by. The formula in general use (Snyder, Snyder, Wood, Gurunathan, Snyder and Niu, 2020) is stated within 3% for `|S| > 20 µV/K`; on this grid it is 3.2% off in that range, or 1.25% with the retuned numbers they mention. Zhang et al. (2020) state 1.5% for another retuning. With `g = C + (M - C) / (1 + (2 sinh(s/2)/0.72)^(15/2))`, `M = 3s/pi^2` and `C = exp(s - 2) - exp(2 - s)/72`,

`mu_w = 3 h^3 sigma / (8 pi e (2 m_e k_B T)^(3/2)) * g(s)`

is within **0.06% for every S**, and the reduced chemical potential follows in closed form, `eta = log(exp(1/g) - 1)`, with no root-finding. Again both branches are exact: for semiconductors the first-order correction vanishes identically. [docs/findings/weighted-mobility.md](docs/findings/weighted-mobility.md).

The **Hall factor**, which turns a Hall measurement into a true carrier density and is usually just set to 1 or 1.18 (wrong by up to 15% and 18%): `r_H = C + (M - C)/(1 + ((3/2) sinh(s/2))^4.8)` with `M = 1 + 3s^2/(4 pi^2)` and `C = (3 pi/8)(1 - (3 sqrt(2)/4 - 1) exp(2 - s))` is within **0.03% for every S** (a fitted sigmoid published in 2022: 0.69%). [docs/findings/hall-factor.md](docs/findings/hall-factor.md).

The **Pisarenko relation**, the Seebeck coefficient against carrier density that every thermoelectrics paper plots: one formula within **0.04% for every doping**, where the better of the two textbook formulas is off by up to 13% and the one published single formula (Zhu et al., 2021) by 0.2 to 2% above 25 µV/K and by more below. [docs/findings/pisarenko.md](docs/findings/pisarenko.md).

The **Lorenz number for other scattering mechanisms** (polar-optical-like and ionised-impurity), where the acoustic formula is wrong by up to 33% and 50%: closed forms within **0.014%** and **0.056%**, the exact series behind them, and a first-order result for any scattering exponent. [docs/findings/lorenz-other-scattering.md](docs/findings/lorenz-other-scattering.md).

The **BCS superconducting gap** against temperature, fitted to tunnelling, penetration-depth and specific-heat data through an interpolation formula: a closed form within **0.010% at every temperature** (the tanh formula in general use: 1.9%; the most accurate published form found: 0.29%). The low-temperature form and the first two terms near `T_c` are known results; added are a third exact coefficient, the re-summation in `ln(T_c/T)` and the joined formula. [docs/findings/bcs-gap.md](docs/findings/bcs-gap.md).

The **BCS critical field** against temperature, usually extrapolated with a parabola that is up to 15% off near `T_c`: a closed form within **0.0005% at every temperature**, from the exact expansions at both ends (the first terms of each are in print; the next ones, and the joined form, were not found). [docs/findings/bcs-critical-field.md](docs/findings/bcs-critical-field.md).

The **thermoelectric figure of merit** `zT` from the Seebeck coefficient and the quality factor, a formula published in 2026 (Heo, Snyder and co-authors): the same structure with the closed forms above in place of the two fitted pieces is within **0.055%** where the published one is up to 3.8% off and puts the peak `zT` about 1% low. [docs/findings/zt-seebeck.md](docs/findings/zt-seebeck.md).

**Exact relations behind these formulas.** For acoustic-phonon scattering the Seebeck coefficient is exactly the entropy per particle of a two-dimensional ideal Fermi gas, which gives the Seebeck coefficient against conductivity in closed form with a dilogarithm, and the same function is a Bose (Bloch-Gruneisen) transport integral. A relation between conductivity, Seebeck coefficient and Lorenz number holds along a doping series whatever the scattering exponent, and it explains which series terms vanish. [docs/findings/exact-relations.md](docs/findings/exact-relations.md).

The **Bloch-Gruneisen resistivity** of a metal, fitted to resistivity data throughout condensed-matter physics and needing an integral at every step: a closed form within **0.0065% at every temperature** (the 2012 fit in use: about 3% at low temperature, with twelve fitted numbers). It applies Pässler's (2021) method for the Debye function to this function; the exact series at both ends were already known. [docs/findings/bloch-gruneisen.md](docs/findings/bloch-gruneisen.md).

The **generalised Einstein relation** of device physics and the Fermi level from the carrier density, built only from the two exact series and one switch: within 0.04% and 0.002%. Not a new capability: Chang and Izabelle (1989) reach 0.05% and 0.03%. [docs/findings/einstein-relation.md](docs/findings/einstein-relation.md).

The **Seebeck effective mass** from the Seebeck coefficient and the Hall carrier density: within **0.04% for every S** (the 2022 formula in use: 2.70%, and no real value below 20 µV/K). Nullius's automated campaign found it, by adding the leading exponentially small term on the metallic side; a short form within 0.09% is given too. [docs/findings/seebeck-mass.md](docs/findings/seebeck-mass.md).

## Open questions: where the answer is not in a textbook

Two packs ask something with no accepted closed-form answer: what carries the heat in a metal that electrons do not?

| Pack | Inputs beyond electrical conductivity and temperature | Simulation gate |
|---|---|---|
| `metals-lattice` | atomic mass, volume per atom, sound velocity, melting point, thermal expansion (49 metals) | with the atoms made 10⁸ times heavier the law must reduce to free-electron transport; with the electrons switched off, making every atom 4 times heavier must halve the heat conduction (an exact symmetry of classical lattice dynamics, measured here by molecular dynamics); the lattice term must be positive |
| `metals-magnetic` | the same, plus the de Gennes factor and effective moment of the 4f shell from Hund's rules | the same checks, for metals without a 4f moment |

`scripts/discover.py` runs a campaign on a pack: several proposer sessions (Claude through the `claude` CLI, Grok and others through `cursor-agent`), each with its own research angle, with a spending cap. The proposer sees only the training rows, and learns from the held-out rows only whether the data gate passed. The best survivors are then re-judged on 200 random train/held-out splits and count as robust only if they survive 195.

**First campaign (`metals-lattice`, 262 laws, 220 distinct).** The best law combines a Debye-temperature correction of the electronic term with a lattice term scaling as M^(3/2) v⁴ / (√(k_B T_m) V^(2/3) T (1 + γ²)), where γ = α M v² / k_B is a Grüneisen factor built from the thermal expansion. It brings 43 of 49 metals within 20% (Sommerfeld's law alone: 35) and survives 153 of 200 random splits, short of the 195 a robust law needs. The same six metals break each of the ten best laws: Sm, Ho, Er and Yb conduct 26–28% more heat than any lattice law predicts, and V and Hf less. Lattice properties alone do not account for the rare earths; `metals-magnetic` tests whether 4f magnetism does.

**Second campaign (`metals-magnetic`, 336 laws from Claude, 274 distinct; Grok 4.7 proposing alongside).** This time the proposer learned nothing from the held-out metals except pass or fail. The simplest survivor has no fitted constant at all:

`kappa = (pi^2/3)(k_B/e)^2 sigma T (1 + dG/(3 + dG)) + k_B v_s / (8 pi^2 V_a^(2/3) alpha T)`

Scored only on the 24 metals the proposer never saw:

| Law | χ² on 24 unseen metals | of which the 5 unseen rare earths with a 4f moment (Ce, Nd, Gd, Dy, Er) |
|---|---|---|
| Sommerfeld alone | 157.9 | |
| the law with its magnetic factor removed | 70.6 | 46.0 |
| the law | 37.1 | 12.5 |
| effective moment in place of the de Gennes factor, one constant fitted on the training metals | 37.4 | 12.8 |
| "has a 4f moment" as a single fitted step | 43.6 | 19.0 |

What this shows, and what it does not. Including the 4f moment halves the misfit on metals the proposer never saw: the rare earths from Nd to Er, which have a sizeable moment, carry 40–100% more heat per unit of charge than Sommerfeld's law allows, while La, Ce, Pr, Yb and Lu, with little or no moment, carry 10–35% more. The data cannot say *which* measure of the moment is right: shuffling the de Gennes factors among the five unseen rare earths does as well as the true assignment in 10 of 120 orderings (p = 0.08), and the effective moment fits equally well. χ² = 37 for 24 metals (p = 0.04) is a law the 10% floor does not reject, not a law that fits: chromium is off by a third. Three rare earths in neither campaign's data (Eu, Tm, Lu) fall where the factor puts them to within the size of the lattice term. Telling the measures apart needs more than five rare earths at one temperature: single-crystal and temperature-dependent data are the next pack.

The campaign also showed a gap in the referee's cross-check: a law with no fitted constant was scored the same way on every split, so numbers chosen by the proposer while looking at the training rows were never charged. The referee now scores such a law on the held-out rows only whenever the proposer saw the training rows, and the cross-check re-fits each law on random parts of the training rows while the held-out rows stay untouched.

## Who checks the referee? `nullius verify`

One command re-proves and re-measures the referee itself from scratch and writes a report: [docs/VERIFICATION.md](docs/VERIFICATION.md) is the latest full run. The first two rows are proofs checked by the Lean kernel; the rest are measurements, with exact 95% confidence intervals in the report.

| | Check | Result (`--scale full`, seed 2026) |
|---|---|---|
| Proof | 13 theorems about the dimension checker itself: symmetric, adding unlike quantities is rejected, `exp` of a length is rejected, exponents add and scale correctly … Only Lean's three standard axioms, no `sorry` | 13/13 proved, in 20/20 fresh runs |
| Proof | Every verdict is a theorem, `homogeneous = true` or `= false`, re-checked in its own fresh Lean process | 32/32 certificates (25 consistent, 7 not) |
| Measured | The reference laws end exactly where physics says they should | 32/32 |
| Measured | Random laws: Lean vs an independent Python dimension checker | 10,000/10,000 agree |
| Measured | Unit covariance, an oracle that uses no unit algebra at all: each law evaluated in 6 random systems of units | 0 contradictions in 2,000 laws |
| Measured | True law wrongly killed (designed: 0.1%), 50,000 synthetic data sets per pack | 0.088%–0.122% (every pack consistent with 0.1%); p-values uniform |
| Measured | Corrupted laws killed, with the unmutated law as a positive control in every batch | 1,110/1,110 killed; 15/15 controls survive |
| Measured | Simulators vs closed-form solutions | worst error 1.4×10⁻⁵ (Boltzmann integrals); the others ≤ 1.3×10⁻⁹ |
| Measured | Judge everything twice from scratch | bit-identical; golden master matches |
| Measured | Fuzzing: random text and token soup | 0 crashes in 5,000; 0 garbage laws survive |

`nullius verify` runs from a plain `pip install` as well as from a checkout: the reference laws and their recorded results ship inside the package. The quick campaign (about a minute) runs on every push in CI and uploads its report and certificates; the full one takes about 20 minutes.

Building these checks found real bugs, all fixed:
- **Found by `nullius verify`:** the held-out χ² ignored the uncertainty of the fitted constants, so the true blackbody law was killed twice as often as designed (0.2% instead of 0.1%) and its p-values were visibly non-uniform; Lean stops after 100 errors by default, and every law makes one statement fail on purpose, so any batch of more than 100 laws came back undecided (it failed safe: those laws were killed, never passed); and the kernel-theorem checker could skip a theorem proved without a tactic block.
- **Found earlier:** a parser hang on `1e99999999999` (fuzzer); a χ² bias that would have wrongly killed true laws a third of the time under large error floors (calibration); a loophole that let a wildly wrong law widen its own error bars; fits that silently failed for tiny constants such as 2×10⁻¹⁸ J.

## Quick start

```bash
git clone https://github.com/mark-hallam/nullius && cd nullius
pip install -e ".[all]"
# Lean 4 (no Mathlib needed)
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
  | sh -s -- -y --default-toolchain leanprover/lean4:v4.36.0

nullius packs                                   # eighteen packs; see `nullius packs`
nullius judge kepler candidates/kepler.json     # judge a file of laws
nullius report runs/kepler/<timestamp>          # shareable HTML report
nullius mutate hydrogen --n 100                 # how many corrupted laws slip through?
nullius calibrate kepler --n 400                # how often is a true law wrongly killed?
nullius verify --scale quick                    # prove and measure the referee (about a minute)
python -m pytest -q -n auto tests               # 208 tests
```

### Take part: your AI usage, the shared ledger

Three commands after the quick start. You need the GitHub command-line tool (`gh`) signed in, and Claude Code
signed in for the default proposer.

```bash
gh repo fork mark-hallam/nullius-ledger --clone                          # your own copy of the shared ledger
nullius loop bcs-gap --rounds 3 --ledger nullius-ledger                  # your Claude proposes, the referee judges
nullius submit runs/bcs-gap/<timestamp> --ledger nullius-ledger --contributor <your GitHub name> \
        --proposer "<the model you used>" --open-pr                      # records -> a pull request to the ledger
```

- `--ledger` tells the proposer what others have already had judged, and a proposal that is the same law as one
  already in the ledger, however it is written, is not judged again. Nobody pays twice for a dead law.
- Everything goes in, kills as well as survivors, under the name you give.
- The pull request is re-judged from scratch by the pinned referee. A maintainer approves the first run from a
  new contributor (GitHub's rule for forks) and merges it; the
  [findings page](https://mark-hallam.github.io/nullius-ledger/) rebuilds itself within minutes.
- No key or password leaves your machine: the proposer is your own Claude Code, the Anthropic API with your key,
  or `--proposer file`, which writes each prompt to a file for you to paste into any AI chat.

### The formula library

The most exact formula on record for each problem, with its exact definition (computable to any precision), where
every piece of it comes from, and how it connects to other formulas, for people and AI agents:
https://mark-hallam.github.io/nullius-ledger/formulas/ (machine-readable: `formulas/index.json`, `formulas/graph.json`,
`formulas/llms.txt`). From a terminal:

```
nullius lookup            # every formula, with its most exact form's largest error
nullius lookup bcs-gap    # one formula: exact definition, most exact formula, tuned numbers, lineage, links
nullius lookup bcs-gap --json
```

**Growing the library, in parallel.** Each formula is a spec (`nullius/spec.py`): what it computes, its exact
definition in a small safe language that Nullius evaluates to any precision (integrals, sums, roots of equations,
Fermi-Dirac integrals, special functions; never run as code), the limits and published values that anchor it, the
formulas in use, its lineage and its links. `nullius library --field thermodynamics --count 50 --workers 8` has AI
agents write specs in parallel; each must pass six checks (units; the same value at 30 and 50 digits; every limit;
every published value; anchored to an outside source, never to its own arithmetic; no empty limits), then a review by
an AI from a different maker. Accepted specs go to the shared ledger's `library/specs/`, where every pull request
checks them again, and each spec without a closed form becomes a problem the hunt works on (`nullius hunt --specs`).

**Mathematics and statistics.** A spec may also be an entry of another kind (`nullius/kinds.py`, design note in
`docs/design/math-stats.md`): an **identity** (lhs = rhs on a domain), an **inequality** (with the points where it is
tight), a **closed form** for a sum, product or sequence, a probability **distribution** (its density must total 1, its
cdf must be the summed or integrated density, its mean and variance must match their closed forms, and published
table quantiles must be reproduced) or a **statistic** with the distribution it is stated to follow. Inputs carry
domains (whole numbers, probabilities, ranges to infinity, linear constraints such as `k <= n`), whole numbers and
fractions are computed exactly, and pure numbers need no unit. Each entry reports what was actually done: "proven"
only where Nullius holds a proof of its own (a finite domain checked exhaustively, or a polynomial identity checked
at enough points to force it), otherwise "checked at N points, including every whole number up to M; no
counterexample", and a check that was not performed is listed as not checked, never as passed. `nullius spec FILE`
prints the status; worked examples are in `tests/fixtures/math/`.

**The pure form.** Every formula in the library has one exact master (`nullius/pure.py`): an expression tree
in JSON whose numbers are exact fractions and named constants (pi, euler_gamma, zeta values; a decimal is a tuned
number, kept as written and flagged, never merged into an exact one), whose symbols carry units, meanings and ranges,
and whose functions carry their definitions. Its fingerprint (sha256 of the tree) is the same however the formula is
written. The text, LaTeX, MathML and Python forms are generated from it, never copied; each is checked to read back to
the identical tree and to agree with it to 40 digits at every test point. Exact definitions are computed with guard
digits; infinite sums by three independent methods, two of which must agree; integrands are re-evaluated with extra
digits where they cancel. `nullius pure --ledger <ledger>` writes them to the ledger's `library/pure/`.

**Test values.** Each pure form carries up to 20 test values, so that any copy of the formula, in any program, can be
checked against the original (`nullius/testvalues.py`). An input is a short exact decimal (`"77.4"` is 774/10, never the
float64 number nearest to it), a count is a whole number, and the value is the value at exactly those inputs. Each says
how it is known:

- `"certainty": "proven"`: every step was ball arithmetic (Arb, through python-flint; `nullius/balls.py`), and the true
  value lies between the two decimals `lower` and `upper`, which round to the same `value` at `digits` digits. Integrals
  go through Arb's rigorous integrator, with proven bounds for a singular end, an infinite range and the tail of an
  infinite sum; the root of an equation is proven to exist, and to be the only one, in the interval given.
- `"certainty": "computed"`: two separate computations, at different precision and by different methods, agree on the
  `digits` digits printed, and no more are printed.

The target is 30 digits. Proofs need the optional part `pip install "nullius[proofs]"`; without it values are computed.
`nullius pure --ledger <ledger> --check` judges every stored value again; `--values-only --out <folder>` gives stored
forms new test values and changes nothing else in them. A reviewer's objection to a spec counts
only if it comes with a test Nullius can compute (a value or a law at a stated point) and the computation confirms it.

**Connections.** `nullius connect --specs <folder>` has an AI propose relationships between formulas as identities;
Nullius evaluates both sides at random points to 50 digits; a relationship that holds goes to a literature reviewer.
One that is not found in print is a **new connection (candidate)**, a finding of its own.

Accuracy comes first: a formula may grow longer and use more exact pieces (series terms, special functions, exact
fractions) if that makes it more exact. Being more accurate is never, by itself, a claim to be new: a result is called
new only after it is traced back to the original derivations and the literature.

## Leave it hunting: `nullius hunt`

```bash
nullius hunt --ledger nullius-ledger --submit <your GitHub name>        # every problem, until you stop it
nullius hunt zt-seebeck bcs-gap --ledger nullius-ledger --max-hours 8  # chosen problems, for a night
```

- **It keeps going.** One round at a time, over every problem: the AI is told the bar to beat (the formula in use
  and the best law on record), everything already in the ledger, and every verdict so far. A problem that goes
  five rounds without a better law rests while the others are worked; when all have rested, all wake again.
  A usage limit or a dropped connection is waited out (5 minutes, doubling to an hour), not treated as the end.
  State is saved after every round, so a stopped hunt resumes where it was. It stops at `--max-hours`,
  `--max-rounds`, Ctrl-C, or `touch runs/hunt/STOP`.
- **Tuned numbers are counted and named.** A tuned number is one fitted to the data rather than derived from
  theory: every declared fitted constant, every decimal written into the formula (0.6 counts), and every power
  written as a fraction with a denominator divisible by 5 (`x**(87/10)`, the usual way a switch steepness is written).
  Numbers from theory are written exactly: fractions, `pi`, `sqrt`, `euler_gamma`, `zeta3`, `zeta5`, `zeta7`,
  `zeta9`, `zeta11`; SI-defined constants such as k_B in eV/K are not tuned. So a reader can tell at a glance which
  numbers are theory and which were tuned. No program can catch every disguise (a tuned 5, 3/10 or sqrt(3)/2 looks
  like theory), so before anything is called a new formula, **two AIs from different makers audit it**
  (`nullius/audit.py`; by default OpenAI's Codex and Claude): each judges every number at its place in the formula as
  theory, tuned or unsure, and a number counts as tuned if either says tuned or unsure. The proposer must also list
  its own tuned numbers. A result whose audit did not run is never called a new formula. Each finding lists every tuned number
  with its value, how much it moved across data splits, and its limitation (trusted only over the range it was
  tuned on). Tuning is never a breakthrough on its own. A result is a **new formula** only if it uses no more tuned
  numbers than the formula in use, is at least twice as accurate as it and as every law on record with as few tuned
  numbers, and its tuned numbers stay put across the splits. More tuned numbers can at most make a **better fit**,
  and only if each extra one buys at least 3x accuracy: useful, labelled as a fit, never called a finding.
- **A survivor is not yet a finding.** A law that survives the gates and beats both the formula in use and the
  best on record must also pass the **extra checks**: judged again with the fitting and scoring rows swapped, on
  three more random splits (seeded by the law's fingerprint, so nobody picks them), and re-evaluated in 50-digit
  arithmetic independently of the referee. All 14 literature-checked findings in the ledger pass them.
- **Then prior art.** The law is checked against the shared ledger and the formula in use; the open paper indexes
  OpenAlex and arXiv are searched for a reading list; and a reviewer AI, allowed only to search and read the web,
  is asked whether the formula or its idea is already published, and must answer *found*, *partly known* or
  *not found*, with its sources and what it could not read. Anything found is reported as "not new". The best a
  law can get is "not found in the sources checked": never "first", and a person reads the sources before
  anything is said in public.
- **Then the shared ledger checks it again.** With `--submit`, a finding goes to the ledger as a pull request.
  CI judges it from scratch with the pinned referee and, because it claims to beat the formula in use, runs the
  extra checks again; a claimed finding that fails them is not accepted.
- Each finding is written to `runs/hunt/findings/<problem>-<id>/finding.md`; `--on-finding "<command>"` runs
  your command (for example a phone notification) with the file's path in `NULLIUS_FINDING`.
- `nullius check-finding --ledger nullius-ledger --pack zt-seebeck --id Z7` runs the extra checks and the
  prior-art search for any law already in the ledger.

### Let Claude propose (on your own Claude subscription)

```bash
nullius loop hydrogen --rounds 3                    # default: your Claude Code CLI (`claude -p`), no API key
nullius loop hydrogen --proposer file               # paste each round's prompt into any Claude chat
nullius loop hydrogen --proposer api                # Anthropic API (ANTHROPIC_API_KEY)
```

Or use it from **Claude Desktop** or **Claude Code** as tools (MCP): Claude proposes, Nullius judges, and Claude reads the kill reasons and tries again.

```bash
claude mcp add nullius -- nullius-mcp               # Claude Code (this repo also ships .mcp.json)
```
```json
{ "mcpServers": { "nullius": { "command": "nullius-mcp" } } }
```
(add to `claude_desktop_config.json` for Claude Desktop). Then ask: *"Use Nullius. Read the hydrogen brief, propose laws, judge them, and iterate on the kill reasons."*

### The shared ledger

The latest findings, built from the ledger on every accepted record: **https://mark-hallam.github.io/nullius-ledger/**

Every law judged can go into a public, append-only record, so nobody re-tries a dead law and survivors gather independent replications. Design: [docs/LEDGER.md](docs/LEDGER.md).

```bash
nullius submit runs/kepler/<timestamp> --ledger ../nullius-ledger --contributor <you>   # records -> a branch of your clone
nullius rejudge --ledger ../nullius-ledger --base origin/main                            # what CI runs on a pull request
```

- **One law, one fingerprint.** A law is identified by its values at fixed points, computed to 60 digits, so `a**3/(G*M)` and `a*a*a/(M*G)`, or `tanh(log(x)/2)` and `(x-1)/(x+1)`, are the same law. Of the first 80 orbital laws Claude proposed, 67 were Newton's law rewritten: 10 distinct fingerprints.
- **Nobody's word is taken.** `rejudge` judges every submitted record again from scratch with the pinned referee and accepts it only if it reproduces. A change that edits or removes a record, or adds anything but records, is refused.
- **One law, two verdicts, is the referee's fault.** If two ways of writing a law get different verdicts, both records reproduce and the conflict is flagged. The first case this found, Planck's law written with `cosh(x) - 1`, which is 0 in ordinary arithmetic at small x, led to a fix in the referee: from the final fit onwards every number is checked against multi-precision arithmetic and replaced where ordinary arithmetic is not exact to 1e-9, so a verdict no longer depends on how a law is written.

### A real session: two rounds on one-electron atoms

[`examples/live-session-hydrogen/`](examples/live-session-hydrogen/) is a complete file-mode run with Claude proposing:

| Round | Claude proposed | Verdict |
|---|---|---|
| 1 | Bohr, fixed nucleus | killed by data: NIST levels are 0.054% off, because the nucleus moves |
| 1 | Bohr with reduced mass | **survives** (best) |
| 1 | Empirical Rydberg, `-R Z²/n²` | killed by data: He⁺ off by +0.047% |
| 1 | Screened nuclear charge | survives, screening fitted as 0.000002 ± 0.000006 (none) |
| 2 | Rydberg scaled by `M/(m+M)`, built from round 1's He⁺ kill reason | fits all 214 levels; **killed by simulation**, 207× wrong for muonic hydrogen |
| 2 | Reduced-mass Bohr × (1 + c Z²/n) | survives, c = 0.00002 ± 0.00005 (no correction needed) |
| 2 | First-order reduced mass | fits all data; **killed by simulation** for positronium |
| 2 | Reduced-mass Bohr written with ħ | survives: an equivalent rewrite gets the same verdict |

The kill reason from round 1 pointed Claude at the reduced-mass effect; the simulation then caught the data-driven fix that only works for electrons.

## Candidate format

```json
{"name": "Fitted prefactor", "expression": "C*sqrt(a**3/(G*(M+m)))",
 "params": {"C": {"unit": "1", "guess": 6.0}}, "rationale": "Let the data choose the constant."}
```

Expressions are tokenised against a whitelist (declared quantities, numbers, `+ - * / ** ( )`, `pi`, `exp log sqrt sin cos tan sinh cosh tanh`), parsed unevaluated and checked for size before SymPy evaluates them. Units are SI base-unit expressions (`kg m s A K mol cd`).

## Adding a pack

A pack is one Python file (see `nullius/packs/kepler.py`): the target and input quantities with units, a `load()` returning measurements with uncertainties and a train/held-out split, a `simulate(predict)` returning checks against trusted physics, and a model-error floor **fixed in advance from physics, never tuned to make a law pass**. New packs (new datasets and simulators) are the most valuable contribution: each one is a new verifier.

## Testing

Every test session starts with an empty Lean cache, so each run re-proves every law with the Lean kernel; every randomised test draws fresh seeds (reproduce with `NULLIUS_SEED`).

| Test type | What it checks |
|---|---|
| core | parser safety, units, expected verdicts for all 32 laws, malformed proposals, data integrity |
| differential | Lean kernel vs Python dimension checker on 300 random laws per run |
| metamorphic | unit covariance ⇔ Lean verdict; equivalent rewrites; row and candidate order |
| power and calibration | mutation kill rate; Monte Carlo false-kill rate and power |
| fuzz | random text and token soup never crash or hang; garbage never survives |
| numerics | every derivative is exact (checked against 40-digit differentiation); fits are converged to rounding and do not depend on the starting guess, so results reproduce on Linux and macOS, x86-64 and Arm |
| simulators | two-body convergence, Schrödinger vs closed form, Boltzmann limit, energy integral |
| interfaces | command line, Claude CLI, file and API proposers, MCP in-process and over stdio |
| numerics | exact derivatives against 50-digit arithmetic; fits converged to rounding; identical numbers on Linux x86-64 and Apple silicon |
| ledger | fingerprints of rewritten, renamed and different laws; submit and re-judge; tampered records refused; append-only, data-only |
| golden and Lean | every number reproduces; every verdict's certificate re-checks on its own; kernel theorems; batches beyond Lean's 100-error limit fully decided; cache on/off identical; one Lean process per batch |

**50 consecutive full runs (v0.1.0): 50 of 50 passed, 4,250 of 4,250 tests** (about 25 seconds per run on 2 CPU cores). Across them: about 15,000 random laws checked by both Lean and Python with zero disagreements, about 35,000 fuzzed inputs, and 24,000 synthetic-data calibration trials. The published tree adds only packaging to the code those runs used (NIST data downloaded on first use) and passes the same 85 tests.

## Speed

All formal checks in a batch run in one Lean process, results are cached by a hash of (Lean version, kernel, law), and each simulation runs once per pack instead of once per law. A pack now judges in about 1 second instead of 3–5. The speed-up was verified bit-identical against the previous engine before any statistical change.

## Honest scope

- The data and simulation gates have measured error rates, not zero ones: a true law is killed about 1 time in 1,000 by design, and errors below each pack's resolution can survive the data gate. [docs/VERIFICATION.md](docs/VERIFICATION.md) has the numbers.
- Lean proves **dimensional consistency**: necessary for a law to be true, not sufficient. Deeper proofs (limits, symmetries, conservation laws) need Mathlib or Physlib and are on the roadmap.
- Simulations are trusted only inside their own regime (Newtonian gravity, non-relativistic quantum mechanics, free-electron transport). They cannot judge new fundamental physics on their own.
- Error floors are judgement calls made before fitting and stated in each pack; the CMB temperature uncertainty is statistical only (FIRAS calibration adds about 1 mK).

## Related work

Nullius builds on, and differs from:

- **[Principia](https://github.com/AshishKumar4/Principia)** (2026): AI agents write candidate theories in Lean; the Lean kernel and pinned real evidence judge them (its pilot refutes local realism with the NIST loophole-free Bell test). Far deeper Lean formalisation than Nullius; no independent simulation gate.
- **[Simul](https://github.com/dni/simul)** (2026): a Claude agent derives laws on bench electronics and a Lean-inspired trusted kernel certifies them on fresh measurements.
- **[Albert](https://arxiv.org/abs/2603.28935)** (2026): an RL agent explores particle-physics theories under theoretical constraints, scored against LHC data.
- **[AI-Descartes](https://arxiv.org/pdf/2210.12150)** and **[AI-Hilbert](https://arxiv.org/abs/2308.09474v3)**: symbolic regression or polynomial optimisation, checked against background theory and data.
- **[PhysLean / Physlib](https://github.com/leanprover-community/physlib)**, **[SciExplorer](https://journals.aps.org/prx/pdf/10.1103/xnqc-q6nt)**, **[OpenEvolve](https://github.com/codelion/openevolve)**, and the position papers [*Can AI follow in Einstein's footsteps?*](https://arxiv.org/pdf/2607.27794) and [*The Future of AI-assisted Physics*](https://arxiv.org/abs/2610.14059), which argues that a checked proof does not establish that its definitions capture the intended physics. That gap is exactly what the data and simulation gates are for.

To our knowledge, Nullius is the first open tool that combines an AI proposer, a Lean kernel check, real data and an independent first-principles simulation gate, and that measures its own power and false-kill rate.

## Roadmap

1. **The shared ledger** (v0.2). Built: fingerprints, records, `nullius submit`, `nullius rejudge` and the CI workflow that re-judges every pull request. Next: skipping known laws inside the proposer loop, the scope in which a killed law still holds, independent audits with attestations, and a public leaderboard. Design: [docs/LEDGER.md](docs/LEDGER.md).
2. **Materials**: the two open-question metals packs above are the start. Next, materials design: Claude proposes crystals; charge balance in Lean; stability from machine-learned interatomic potentials and the Materials Project convex hull.
3. **Deeper formal gate** with Physlib and Mathlib: limits, symmetries, conservation laws.

## Licence and citation

Apache License 2.0, © 2026 Mark Hallam. You may use, change and redistribute Nullius, including commercially; copies and derived works must keep the copyright notice and the attribution in [NOTICE](NOTICE). If Nullius helps your work, please cite it (GitHub's "Cite this repository" button uses `CITATION.cff`).

Created by **Mark Hallam**, built with Claude.
