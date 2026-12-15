# Mathematics and statistics in the formula library

Design note for Nullius 0.18. Code: `nullius/kinds.py`, `nullius/domains.py`, `nullius/polyproof.py`, and the
additions to `nullius/exactlang.py`, `nullius/spec.py`, `nullius/pure.py`, `nullius/library_build.py`.
Worked examples: `tests/fixtures/math/`. Tests: `tests/test_math_kinds.py`.

## The problem

A library spec was built for one shape of knowledge: a real-valued formula with units, continuous inputs and
limits. Mathematics and statistics have other shapes. An identity is not "a formula for a quantity". A sum over
n has a whole-number input. A probability distribution is a density with a total of 1, a distribution function,
moments and table values. Forcing these into the formula shape would mean fake units, real-valued "n", and one
status word ("passed") for things that are proven, things that are only checked, and things that are cited.

## First principles

1. **A kind of entry is defined by what it claims, and is checked for exactly that claim.** There are five new
   kinds, each with its own format and checks, all judged through the same call the referee already uses
   (`Spec(data).validate()`), so the builder and the referee cannot drift apart.
2. **Proven and checked are different words and never share a field.** A numerical check of a statement "for
   every n" is evidence. Nullius says "proven" only when it holds a proof it produced itself, and names the
   method. A proof published elsewhere is reported as cited, not as checked.
3. **A check that was not performed is never listed as passed.** It is listed under `not_checked`, with the
   reason.
4. **Exact where exactness exists.** Whole numbers and fractions are computed as fractions, not decimals.
5. **A domain is part of the claim, and cannot be shaped to hide a failure.** Domains are boxes cut by linear
   constraints (no holes), every check says which points it visited, and the statement is also evaluated just
   outside its domain so that a narrowed domain shows.
6. **Nothing that existed changes.** A spec with no `kind` is read and judged by the same code as before.

## Input domains (`nullius/domains.py`)

An input may declare `"domain"`: `real` (the default), `integer`, `natural` (whole numbers from 0) or
`probability` (real, 0 to 1). A range may end in `"oo"`. A spec may add `"constraints"` such as `"k <= n"` or
`"p + q < 1"`.

- Constraints must be **linear** in the inputs. `(n - 7)^2 > 0`, `n != 7` and `mod(n, 7) > 0` are refused: they
  would cut a hole around a counterexample.
- The points a check visits are fixed by the entry itself (a seed made from its statement), so the referee
  computes exactly the points the builder computed. For whole-number inputs: **every** tuple in a window from the
  low end (one input: the first 400 values), or the whole domain when it is finite and small; plus a few far
  larger probes. For real inputs: the ends of the range, simple values, and fractions drawn from the range.
- Every coordinate is an exact fraction.
- A check's budget is counted in terms of sums and in processor time, never in time on the wall, so a busy
  machine does the same work and gives the same result. An entry whose points cannot all be reached within the
  budget **fails** ("write the expressions in a form that evaluates faster"), as a formula too slow to evaluate
  already does; it is never reported on fewer points. Only the far probes may be skipped as too costly, and the
  status counts them as skipped.
- Formulas (the old kind) may use domains too: their grid then lands on whole numbers and inside the constraints,
  and every stated point (of a limit or a published value) must be one the inputs can take (n = 23.5 is refused).
- **Limits for whole-number inputs.** A limit may be written along a sequence: `"as": {"n": "oo"}`. The form
  must come within tolerance at the far end **and** get steadily closer along n = 16, 32, 64 ... A form that is
  merely within tolerance at one far point does not pass. The result says "measured along the sequence, not a
  proof of the limit".

## Exact arithmetic and the new functions (`nullius/exactlang.py`)

New functions: `factorial`, `binomial`, `floor`, `ceil`, `gcd`, `lcm`, `mod`, `bernoulli` (B_1 = -1/2),
`harmonic`, `digamma`, `beta`, `lowergamma`, `uppergamma`, `gammap`, `gammaq` (regularised), `betainc`,
`betareg` (regularised), and `nprod` (a finite product; `nsum` already gave finite sums). `gamma`, `zeta`, `erf`
were already there.

- `exact(expr, point)` computes a value as a fraction whenever the expression and the point allow: + − × ÷,
  whole-number powers, roots of perfect powers, all the whole-number functions above, gamma and beta at whole
  numbers, and finite sums and products. A decimal written in an expression is the fraction of its digits.
  Anything else (pi, exp, an integral) is "not exact" and is computed to 30 and 50 digits as before. In the pure form's
  test values (0.20) such a value says how it is known: `{"digits": "<the value>", "digits_known": 30, "certainty":
  "proven", "lower": ..., "upper": ...}`, or `"computed"` with the digits two computations agree on.
- `floor`, `ceil` and `mod` jump at whole numbers. For exact inputs they are computed exactly. For a computed
  number that cannot be told from a whole number at the working precision, the point is **refused**, not guessed.
- `gcd` and `lcm` take whole numbers only.
- A quantity that a spec declares under the name of a new function (33 library specs have an input called
  `beta`) is still that quantity; the functions that existed before keep their precedence.
- Safety: exact values are capped in size and fall back to digits. An exponent beyond 2^20000 is refused
  everywhere (this closes a hang that `x^x^x^x` could cause before). `limits(terms, seconds)` puts a budget on
  one evaluation (terms of sums and products, values of integrands, the clock), and the new kinds use it for
  every point; inside it, an argument beyond 2^1000000 to a function whose cost grows with its argument is
  refused too. A formula's own checks run outside `limits` and compute as they always did (two library specs
  take `lambertw` of `exp(400000)`).
- Every new function has a text, LaTeX, MathML and Python form that reads back to the same tree
  (`n!`, `\binom{n}{k}`, `\lfloor x \rfloor`, `\prod`).

## The kinds (`nullius/kinds.py`)

| Kind | Claims | Checks |
|---|---|---|
| `identity` | lhs = rhs on a domain | both sides at every visited point, exactly or to 50 digits; a search for a counterexample; a probe outside the domain; a proof search; an outside source |
| `inequality` | lhs ≤ rhs (or <, ≥, >) on a domain, with stated points of equality | the same; one violated point refutes; a strict inequality that 50 digits cannot decide fails; each stated point of equality is checked |
| `closed-form` | a sum, product or sequence (the definition) equals a closed form | as an identity, plus published terms (for example from the OEIS) compared exactly |
| `distribution` | pmf or pdf, support, cdf, mean, variance, parameters | the density sums or integrates to 1; it is never negative; the cdf is the summed or integrated density; mean and variance match their closed forms; published quantiles and table values are reproduced |
| `statistic` | a formula, and the distribution it is stated to follow | the formula evaluates on its domain and reproduces a worked value from an outside source; published critical values are checked against the library's own entry for the distribution, when it is there |

Units: a quantity with no `"unit"` is a pure number. The units check then says so in words; nothing has to be
invented. Quantities with units (the sides of a triangle in Heron's formula) are checked as before.

### Status

Every result of a new kind carries `status`, with a `level`, a one-sentence `summary` (the wording the library
shows), the counts behind it, and `not_checked`.

| Level | Meaning | Example wording |
|---|---|---|
| `proven` | Nullius holds a proof | "Proven by Nullius (polynomial identity): both sides are polynomials in n (of degree at most 4 in n); they agree, in exact arithmetic, at all 5 point(s) of a grid ..." |
| `proven in part` | proven for a window of whole numbers, checked beyond | "for each of the 25 choice(s) of the whole-number input(s) from n = 0 to n = 24, both sides are polynomials in x, y ..." |
| `checked` | evidence only | "Checked, not proven: ... holds at all 403 points checked (403 exactly, in fractions; 0 to 50 digits), including every whole-number choice n from 0 to 399. A numerical check is not a proof." |
| `refuted` | a point where it fails | "Refuted: at n = 7, definition = 784 and closed_form = 1504 (exactly)." |
| `not established` | a check failed or could not be done | the failed checks are named; what the computation did find is kept under `finding` |

### The two proofs Nullius can produce (`nullius/polyproof.py`)

1. **Exhaustion.** The domain is finite and every point was checked in exact arithmetic.
2. **Polynomial identity.** If both sides are polynomials with fraction coefficients of degree at most d in a
   variable, and they agree at d + 1 points, they are the same polynomial (for several variables: on a grid with
   one more value of each variable than its degree). The degree bound is read from the way the expression is
   written. A sum from a fixed start up to n of a polynomial is itself a polynomial in n (Faulhaber), for every
   whole number n from the start minus one, which is why 1³ + 2³ + ... + n³ = (n(n+1)/2)² is proven and not
   merely checked. Anything that is not a polynomial in this sense (a variable in an exponent or a denominator,
   pi, a function of a variable) gets no proof attempt and stays `checked`.

## What each check guarantees, and what it does not

| Check | Guarantees | Does not guarantee |
|---|---|---|
| Statement at every visited point | no visited point is a counterexample; exact points are exact | anything about points not visited, unless the level is `proven` |
| Counterexample search | no failure near the closest points, for real inputs | that no failure exists elsewhere |
| Probe outside the domain | reports where the statement fails just outside | that the stated domain is the one in the source (the reviewer is asked this) |
| Exhaustion, polynomial identity | a proof, given that exact arithmetic and the degree reading are right | — |
| Density totals 1, cdf, moments | hold at the parameter points visited, exactly for finite sums of fractions, else within 1e-20 | hold for every parameter value |
| Published quantile | the cdf passes p within the table's rounding of the value | that the table was copied correctly (the reviewer is asked this) |
| Stated distribution of a statistic | published critical values agree with the library's entry | that the statistic follows that distribution: a theorem, cited, not checked |
| Sequence limit | the form approaches the definition steadily over the terms computed | the limit itself |
| Outside source | a source is named and does not describe itself as computed from the entry | that the source is real and says this (the reviewer is asked this) |

## Builder and referee

- `FIELDS` gains number theory, combinatorics, geometry, linear algebra, calculus, special functions,
  probability, statistics and information theory. For these (and mathematics) the catalogue asks for a kind with
  each item, the author is shown that kind's format, rules and one worked example, and the reviewer is told that
  every identity and every table value must name an outside source, that a narrowed domain is a major issue,
  and what Nullius's status says.
- Reviewer tests for the new kinds are computed like the old ones: a value or law of a named expression
  (`"of"`), a quantile (`"p"`), or a claimed counterexample (`"fails": true`, which must be a point of the
  domain).
- The ledger's referee calls the same `validate()`, so a contributed entry of a new kind passes or fails on
  exactly the builder's checks, and a contributed review's outcomes are recomputed.

## Compatibility

A spec with no `kind`, no input `domain` and no `constraints` goes through the code that existed before; its
result has the same keys and the same checks. This is tested on the live library: every spec is validated with
the old and the new engine and the results compared.
