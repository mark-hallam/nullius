"""Build the formula library in parallel: AI agents write specs, Nullius checks them, another AI reviews them.

For a field (thermodynamics, fluids, chemistry ...):
  1. catalogue  an AI lists well-known formulas of the field that are not in the library yet;
  2. author     for each, in parallel, an AI writes the spec (nullius.spec): the exact definition in the safe
                language, limits, published values with sources, the formulas in use, lineage and links;
  3. check      Nullius runs the spec's six checks (units, 30 vs 50 digits, every limit, every published value,
                anchored); a spec that fails goes back to its author once, with the failures;
  4. review     an AI from a different maker than the author reads the spec and says whether the exact
                definition is the standard one; only "correct" is accepted.
Accepted specs are written to <out>/specs/<field>/<id>.json; the rest to <out>/rejected/ with the reasons; every step
is logged to <out>/build.jsonl. Nothing here runs code an AI wrote.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import spec as S
from .quote import quoted

EXAMPLE = {
    "id": "bloch-gruneisen", "title": "Resistivity of a metal against temperature",
    "computes": "the electron-phonon resistivity of a metal against temperature", "fields": ["materials", "transport"],
    "plain": "How the electrical resistance of a pure metal grows as it warms.",
    "target": {"name": "rho", "unit": "kg*m**3/(s**3*A**2)", "meaning": "resistivity"},
    "inputs": [{"name": "T", "unit": "K", "meaning": "temperature", "range": [2, 500], "scale": "log"},
               {"name": "Theta", "unit": "K", "meaning": "Bloch-Gruneisen temperature", "range": [100, 400]},
               {"name": "A", "unit": "kg*m**3/(s**3*A**2)", "meaning": "material coefficient", "range": [1e-8, 4e-8]}],
    "constants": [],
    "exact": {"form": "explicit", "expression": "A*(T/Theta)^5*integral(t^5*exp(t)/(exp(t)-1)^2, t, 0, Theta/T)"},
    "limits": [{"name": "high temperature", "at": {"T": 5000, "Theta": 100, "A": 1e-8}, "form": "A*T/(4*Theta)",
                "tolerance": 1e-3}],
    "known_values": [{"at": {"T": 1, "Theta": 1e6, "A": 1}, "value": 1.244313306e-28, "tolerance": 1e-6,
                      "source": "J_5(infinity) = 5! zeta(5) = 124.4313306 (Bloch 1930)"}],
    "in_use": [{"name": "Goetsch and co-authors 2012", "expression": "(fitted form with 12 numbers)",
                "source": "Goetsch et al., 2012"}],
    "lineage": [{"stage": "exact derivation", "what": "the Bloch-Gruneisen integral", "source": "Bloch, 1930; Gruneisen, 1933"}],
    "links": [{"to": "bose-einstein-integrals", "type": "built on", "note": "J_5(oo) = 5*Gamma(5)*zeta(5)"}],
    "sources": ["F. Bloch, Z. Phys. 59, 208 (1930)"],
}

# One small, correct example of each kind of entry of mathematics and statistics (nullius.kinds), shown to the author.
KIND_EXAMPLES = {
    "identity": {
        "id": "binomial-theorem", "kind": "identity", "title": "The binomial theorem",
        "computes": "the expansion of (x + y)^n for a whole number n >= 0", "fields": ["combinatorics"],
        "plain": "How to multiply out (x + y) to a whole-number power.",
        "inputs": [{"name": "n", "domain": "integer", "range": [0, "oo"], "meaning": "the power"},
                   {"name": "x", "range": [-3, 3], "meaning": "first term"},
                   {"name": "y", "range": [-3, 3], "meaning": "second term"}],
        "identity": {"lhs": "(x + y)^n", "rhs": "nsum(binomial(n, k)*x^k*y^(n - k), k, 0, n)",
                     "source": "NIST Digital Library of Mathematical Functions, section 1.2(i), equation 1.2.2"},
        "proof": {"source": "by induction on n; Graham, Knuth and Patashnik, Concrete Mathematics (1994), section 5.1"},
        "sources": ["NIST DLMF, https://dlmf.nist.gov/1.2"]},
    "inequality": {
        "id": "am-gm-two-numbers", "kind": "inequality", "title": "Arithmetic and geometric mean of two numbers",
        "computes": "the inequality sqrt(a b) <= (a + b)/2 for non-negative real numbers", "fields": ["calculus"],
        "plain": "The ordinary average of two positive numbers is never smaller than their geometric average.",
        "inputs": [{"name": "a", "range": [0, "oo"], "meaning": "first number"},
                   {"name": "b", "range": [0, "oo"], "meaning": "second number"}],
        "inequality": {"lhs": "sqrt(a*b)", "relation": "<=", "rhs": "(a + b)/2", "equality": [{"at": {"a": 3, "b": 3}}],
                       "source": "Hardy, Littlewood and Polya, Inequalities (1934), section 2.5"},
        "sources": ["Hardy, Littlewood and Polya, Inequalities, Cambridge University Press (1934)"]},
    "closed-form": {
        "id": "sum-of-first-n-squares", "kind": "closed-form", "title": "Sum of the first n squares",
        "computes": "the sum 1^2 + 2^2 + ... + n^2", "fields": ["number theory"],
        "plain": "How many balls are in a square pyramid of n layers.",
        "target": {"name": "S", "meaning": "sum of the squares of 1 to n"},
        "inputs": [{"name": "n", "domain": "integer", "range": [0, "oo"], "meaning": "how many squares are added"}],
        "exact": {"expression": "nsum(k^2, k, 1, n)"},
        "closed_form": {"expression": "n*(n + 1)*(2*n + 1)/6", "source": "OEIS A000330; NIST DLMF 24.4.7"},
        "known_values": [{"at": {"n": 10}, "value": 385, "source": "OEIS A000330: 0, 1, 5, 14, 30, 55, 91, 140, 204, 285, 385"}],
        "sources": ["OEIS Foundation, sequence A000330"]},
    "distribution": {
        "id": "binomial-distribution", "kind": "distribution", "title": "The binomial distribution",
        "computes": "the probability of k successes in n independent trials that each succeed with probability p",
        "fields": ["probability", "statistics"], "plain": "How many heads to expect in n tosses of a biased coin.",
        "variate": {"name": "k", "domain": "integer", "support": ["0", "n"], "meaning": "number of successes"},
        "parameters": [{"name": "n", "domain": "integer", "range": [1, 40], "meaning": "number of trials"},
                       {"name": "p", "domain": "probability", "meaning": "probability of success in one trial"}],
        "constraints": ["p > 0", "p < 1"],
        "pmf": "binomial(n, k)*p^k*(1 - p)^(n - k)", "cdf": "betareg(n - k, k + 1, 1 - p)", "mean": "n*p",
        "variance": "n*p*(1 - p)",
        "quantiles": [{"at": {"n": 20, "p": 0.5}, "p": 0.95, "value": 14,
                       "source": "Lindley and Scott, New Cambridge Statistical Tables (1995), Table 1"}],
        "known_values": [{"of": "cdf", "at": {"n": 20, "p": 0.5, "k": 10}, "value": 0.5881, "tolerance": 1e-4,
                          "source": "Lindley and Scott, New Cambridge Statistical Tables (1995), Table 1"}],
        "sources": ["D. V. Lindley and W. F. Scott, New Cambridge Statistical Tables, 2nd ed. (1995)"]},
    "statistic": {
        "id": "one-sample-t-statistic", "kind": "statistic", "title": "One-sample t statistic",
        "computes": "the t statistic for testing whether the mean of a normal population equals mu0",
        "fields": ["statistics"], "plain": "How many standard errors a sample average lies from the value tested.",
        "target": {"name": "t", "meaning": "test statistic"},
        "inputs": [{"name": "xbar", "range": [-100, 100], "meaning": "sample mean"},
                   {"name": "mu0", "range": [-100, 100], "meaning": "hypothesised mean"},
                   {"name": "s", "range": [0.01, 100], "meaning": "sample standard deviation"},
                   {"name": "n", "domain": "integer", "range": [2, 1000], "meaning": "sample size"}],
        "exact": {"expression": "(xbar - mu0)/(s/sqrt(n))"},
        "distribution": {"name": "Student's t", "ref": "student-t-distribution", "parameters": {"nu": "n - 1"},
                         "under": "independent observations from a normal population whose mean is mu0",
                         "source": "Student, Biometrika 6 (1908), 1-25"},
        "critical_values": [{"at": {"n": 10}, "p": 0.975, "value": 2.262, "tolerance": 3e-4,
                             "source": "NIST/SEMATECH e-Handbook of Statistical Methods, section 1.3.6.7.2"}],
        "known_values": [{"at": {"xbar": 9.26146, "mu0": 5, "s": 0.022789, "n": 195}, "value": 2611.284,
                          "tolerance": 1e-4, "source": "NIST/SEMATECH e-Handbook, section 1.3.5.2 (to trace: digits)"}],
        "sources": ["Student (W. S. Gosset), The probable error of a mean, Biometrika 6, 1 (1908)"]},
}

AUTHOR = ("You write formula specs for the Nullius formula library, a reference of exact physics, chemistry, "
          "mathematics and statistics for people and AI agents. Precision and honesty matter more than coverage: give only sources you "
          "are sure of, and write 'to trace' where you are not. Do not use tools. Reply with one JSON object only.")
REVIEW = ("You review a formula spec for the Nullius formula library. Check that its exact definition is the standard, "
          "correct one (right physics, right factors, right units, right regime), that its limits and published "
          "values are right, and that its sources are real. Every identity, inequality, closed form and stated "
          "distribution, and every table value, must name the outside source it is taken from: one without a real "
          "outside source is a major issue. Be strict. Do not use tools. Reply with one JSON object only.")


def kinds_format() -> str:
    """The format of the mathematics and statistics kinds, as the author is shown it (from nullius.kinds)."""
    from . import domains, kinds
    return (kinds.__doc__.split("judged here")[1].split("What a check here guarantees")[0].split(":", 1)[1].strip()
            + "\n\nDomains of inputs:\n" + domains.__doc__.split("An input of a spec has a domain:")[1]
            .split("A check cannot visit")[0].strip())


KIND_RULES = (
    "Rules for these kinds. (1) Sources: every identity, inequality, closed form and stated distribution carries "
    "\"source\": the book, paper, handbook section or table that states it; every table value (known_values, "
    "quantiles, critical_values) is copied from an outside table, handbook or worked example, with its source, and "
    "never computed from your own expressions. Write 'to trace' beside any detail of a source you are not sure of. "
    "(2) The domain is the whole domain on which the source states the result: do not narrow a range or add a "
    "constraint to make a check pass (Nullius evaluates just outside the domain and reports where the statement "
    "fails there). A whole number is \"domain\": \"integer\" with a range that may end in \"oo\"; a probability is "
    "\"domain\": \"probability\"; constraints are linear (k <= n, p + q < 1, x > 0); exclude with a constraint any "
    "end point where an expression has no value (p > 0 for log(p)). (3) Pure numbers need no \"unit\"; give units "
    "only to quantities that have them. (4) Exact values: give a whole number as a JSON integer and a fraction as "
    "the text \"7381/2520\"; they are compared exactly. A finite sum or product over a whole-number index is "
    "nsum(f, k, a, b) or nprod(f, k, a, b), computed exactly in fractions. (5) Never say a statement is proven: "
    "Nullius reports what it proved or checked. If a proof is published, cite it in \"proof\": {\"source\": "
    "\"...\"}. (6) A distribution's \"cdf\" is P(X <= x) for x in the support below its top end; state \"mean\" "
    "and \"variance\" as expressions in the parameters, or \"undefined\"; give the support's ends as expressions in "
    "the parameters or oo, and keep parameter ranges where every moment you state exists. (7) Every name in an "
    "expression is a declared input (or parameter, or the variate), a listed constant or a bound variable; no name "
    "may be a function or constant name of the language.")


def kind_author_prompt(item: dict, existing: list[str], failures: list[str] | None = None) -> str:
    """The author's prompt for an entry of mathematics or statistics of the kind the catalogue named."""
    kind = item["kind"]
    lines = [
        f"Write the library entry for: {item['title']} ({item.get('why', '')}). Use the id {item['id']!r} and "
        f"\"kind\": \"{kind}\".",
        "", "The kinds of entry and their formats (JSON objects):", kinds_format(),
        "", "Expressions are written in this language, evaluated by Nullius exactly or to any precision:",
        __import__("nullius.exactlang", fromlist=["x"]).__doc__.split("Functions, beyond")[1].strip(),
        "", KIND_RULES,
        f"Every entry also has \"title\", \"computes\" (one line), \"plain\" (one sentence anyone can read), "
        f"\"fields\": one or more of {', '.join(FIELDS)} (these exact words, most specific first), \"sources\", and "
        "optional \"links\" ({\"to\": <library id>, \"type\": ..., \"note\": ...}).",
        f"Ids already in the library (link to them where they relate): {', '.join(existing) or 'none'}",
        "", f"An example of a good entry of kind {kind}:", json.dumps(KIND_EXAMPLES[kind], indent=1),
    ]
    if failures:
        lines += ["", "Your previous entry failed these checks; fix them:",
                  quoted("failed checks", "\n".join(f"- {f}" for f in failures))]
    return "\n".join(lines)


def author_prompt(item: dict, existing: list[str], failures: list[str] | None = None) -> str:
    if item.get("kind") in KIND_EXAMPLES:
        return kind_author_prompt(item, existing, failures)
    lines = [
        f"Write the spec for: {item['title']} ({item.get('why', '')}). Use the id {item['id']!r}.",
        "",
        "The format (a JSON object):", S.__doc__.split("The six checks")[0].split("Formula specs:")[1].strip(),
        "",
        "The exact definition is written in this language, evaluated by Nullius to any precision:",
        __import__("nullius.exactlang", fromlist=["x"]).__doc__.split("Functions, beyond")[1].strip(),
        "",
        f"Constants a spec may use (list their names in 'constants'): {', '.join(sorted(S.CONSTANTS))}.",
        "Units are SI base units written like kg*m**2/(s**2*K). Ranges must stay where the definition is valid "
        "and evaluates quickly. The definition must be THE exact one (for a formula with no closed form: the "
        "integral, sum, equation or parametric relation it comes from), not an approximation. Give 1 to 3 limits "
        "(the 'at' point must be far into the limit, and 'form' is the limiting law there) and 1 to 3 published "
        "values taken from an outside table, handbook or paper (not computed from your own definition), with their source. 'at' gives every independent input (and the parameter, for a parametric spec). "
        "List the formulas in use, in referee syntax (Python/SymPy with the input names), with their sources.",
        "Rules that specs most often break: every name in an expression must be a declared input, a listed "
        "constant, the parameter, or a variable bound by integral/nsum/root (declare material parameters as inputs "
        "with ranges); no name may be a function or constant name of the language (gamma, zeta, E, pi, root, sum, "
        "abs ...): write gam, kappa, E_a instead; an expression is never an equation (no '='); no point of the "
        "ranges, limits or published values may give 0/0, a division by zero or a value outside the definition's "
        "domain (keep inputs that may be equal in non-overlapping ranges); a parameter-free 'at' must still give every "
        "independent input; keep integrals smooth so they evaluate in well under a second. Every 'to' of a link is the id "
        "of a library formula (lower-case letters, digits and hyphens, 3 to 60 characters), never free text.",
        f"'fields': one or more of {', '.join(FIELDS)} (these exact words, most specific first).",
        f"Ids already in the library (link to them where they relate): {', '.join(existing) or 'none'}",
        "",
        "An example of a good spec:", json.dumps(EXAMPLE, indent=1),
    ]
    if failures:
        lines += ["", "Your previous spec failed these checks; fix them:",
                  quoted("failed checks", "\n".join(f"- {f}" for f in failures))]
    return "\n".join(lines)


KIND_REVIEW = (
    "\n\nThis entry is of kind {kind} (mathematics or statistics). Nullius has evaluated it at many points of its "
    "stated domain, exactly in fractions where it could and to 50 digits elsewhere, and reports: {status} That is "
    "evidence, not a proof, unless it says proven. Your job: (a) is the statement the standard, correct one, on "
    "exactly the domain the source states it for (a domain narrowed to hide where it fails is a major issue); "
    "(b) does EVERY identity, inequality, closed form and stated distribution name an outside source that really "
    "states it, and is EVERY table value (published value, quantile, critical value) copied from an outside table "
    "with its source: a missing, invented or self-made source is a major issue; (c) for a distribution: the right "
    "support, parameters, mean and variance; for a statistic: the right distribution under the right assumptions. "
    "Tests for this kind, beside the two below: {{\"at\": {{<every input>}}, \"fails\": true}} names a point of the "
    "domain where the statement is false; \"of\": \"<part>\" beside \"value\" or \"form\" names which expression "
    "the value is of ({parts}); for a distribution {{\"at\": {{<every parameter>}}, \"p\": <probability>, \"value\": "
    "<the quantile from a table>, \"source\": \"...\"}} is a quantile.")


def review_prompt(spec: dict, rebuttal: str | None = None, status: dict | None = None) -> str:
    kind_part = ""
    if spec.get("kind") in KIND_EXAMPLES:
        try:
            parts = ", ".join(S.Spec({k: v for k, v in spec.items() if not k.startswith("_")}).parts)
        except Exception:  # noqa: BLE001 - an unreadable spec is reviewed without the list of its parts
            parts = "its named expressions"
        said = (status or ((spec.get("_checked") or {}).get("checks") or {}).get("status") or {}).get("summary")
        kind_part = KIND_REVIEW.format(kind=spec["kind"], parts=parts,
                                       status=quoted("Nullius's status", said or "no status was computed."))
    return ("The spec:\n" + quoted("spec", json.dumps({k: v for k, v in spec.items() if not k.startswith("_")}, indent=1))
            + kind_part
            + ("\n\nThe author's answer to your earlier review:\n" + quoted("author's answer", rebuttal) if rebuttal else "")
            + "\n\nNullius has already checked numerically that the definition evaluates, has consistent units, and "
            "meets its own stated limits and published values; your job is whether those are the RIGHT ones. Reply as "
            "JSON: {\"verdict\": \"correct\" | \"minor issues\" | \"wrong\" | \"unsure\", \"issues\": "
            "[{\"issue\": \"...\", \"severity\": \"major\" | \"minor\", \"test\": {...}}], "
            "\"standard_reference\": \"...\"}. "
            "Nullius trusts computations, not assertions: EVERY major issue must carry a test that Nullius will compute, "
            "of one of two kinds: {\"at\": {<every independent input, and the parameter if any>}, \"value\": <the "
            "number the correct formula gives there, in SI units>, \"source\": \"<where that number is published, or "
            "how it follows>\"}, or {\"at\": {...}, \"form\": \"<the law the correct formula approaches there, in the "
            "spec's language>\"}. If the spec already gives that value there, your objection is refuted; if not, it "
            "stands. A major issue without a test cannot block the spec. 'wrong' only for a major error in the exact "
            "definition, a limit or a published value. Check your own algebra first (x + 2*log10(y) = 0 is the same as "
            "x = -2*log10(y); 1/m - 1/sqrt(m^2 + y) = y/(m*sqrt(m^2 + y)*(sqrt(m^2 + y) + m))). Also major: a published "
            "value computed from the spec's own definition instead of taken from an outside table or paper, or a limit "
            "that does not test a different law. Wording, labels and tolerances are minor.")


def adjudicate(spec_data: dict, review: dict, in_process: bool = False) -> dict:
    """Nullius computes every test attached to a major objection. Refuted: the spec already gives the reviewer's
    value or law there. Stands: it does not. Untested: no test was given; recorded, never blocking."""
    if not in_process:
        res = _isolated("adjudicate", spec_data, review, ADJUDICATE_SECONDS)
        if res is not None and "error" not in res:
            return res
        return {"objections": [{**i, "outcome": "untested", "note": "the tests could not be computed in time"}
                               for i in review.get("issues") or [] if isinstance(i, dict) and i.get("severity") == "major"],
                "blocking": False}
    out = []
    try:
        sp_ = S.Spec(spec_data)
    except Exception:  # noqa: BLE001
        sp_ = None
    for issue in review.get("issues") or []:
        if not isinstance(issue, dict) or issue.get("severity") != "major":
            continue
        test = issue.get("test")
        if sp_ is not None and sp_.kind != "formula" and isinstance(test, dict) and "at" in test:
            try:                                           # an entry of mathematics or statistics judges its own tests
                outcome, note = sp_.judge_test(test)
                out.append({**issue, "outcome": outcome, "note": note[:200]})
            except Exception as exc:  # noqa: BLE001 - a test Nullius cannot compute decides nothing
                out.append({**issue, "outcome": "untested", "note": f"the test could not be computed: {exc}"[:200]})
            continue
        if not isinstance(test, dict) or "at" not in test or ("value" not in test and "form" not in test) or sp_ is None:
            out.append({**issue, "outcome": "untested"})
            continue
        try:
            if True:
                xs, y = sp_.value(test["at"], 30)
                if "value" in test:
                    want = __import__("mpmath").mpf(test["value"])
                else:
                    from . import exactlang as X
                    want = X.evaluate(X.parse(test["form"], sp_.names), sp_.env({**test["at"], **xs}))
                rel = float(abs(y / want - 1)) if want != 0 else float(abs(y))
            out.append({**issue, "outcome": "refuted" if rel <= 1e-3 else "stands", "spec_gives": str(y),
                        "relative_difference": rel})
        except Exception as exc:  # noqa: BLE001 - a test Nullius cannot compute decides nothing
            out.append({**issue, "outcome": "untested", "note": f"the test could not be computed: {exc}"[:200]})
    standing = [x for x in out if x["outcome"] == "stands"]
    return {"objections": out, "blocking": bool(standing)}


def catalogue_prompt(field: str, n: int, existing: list[str]) -> str:
    if field in MATH_FIELDS:
        return (f"List {n} well-known results of {field} that people look up and compute with, each one of these "
                "kinds: \"formula\" (a quantity computed from inputs, with an exact definition as a closed form, an "
                "integral, a sum or an equation to solve), \"identity\" (lhs = rhs for every input in a domain), "
                "\"inequality\" (a bound lhs <= rhs on a domain), \"closed-form\" (a sequence, finite sum or finite "
                "product over a whole-number index, with its closed form), \"distribution\" (a probability "
                "distribution: pmf or pdf, cdf, mean, variance, with published table quantiles), \"statistic\" (an "
                "estimator or test statistic, with the distribution it follows). Choose results that are stated in a "
                "handbook, textbook or paper you can name, whose every expression can be written with elementary "
                "functions, factorial, binomial, gamma, beta, zeta, erf, incomplete gamma and beta, Bernoulli and "
                "harmonic numbers, floor, ceil, gcd, and finite sums and products. Leave out these, already in the "
                f"library: {', '.join(existing) or 'none'}. Reply as a JSON array of "
                '{"id": "short-kebab-case-id", "title": "...", "why": "what it states or computes, in one line", '
                '"kind": "formula" | "identity" | "inequality" | "closed-form" | "distribution" | "statistic"}.')
    return (f"List {n} well-known formulas of {field} that an engineer or scientist computes with, each with an exact "
            "definition that can be written as a closed form, an integral, a sum, an equation to solve, or a relation "
            "through a parameter. Prefer formulas whose everyday form is an approximation of a more exact one. Leave "
            f"out these, already in the library: {', '.join(existing) or 'none'}. Reply as a JSON array of "
            '{"id": "short-kebab-case-id", "title": "...", "why": "what it computes, in one line"}.')


_MP = threading.Lock()
VALIDATE_SECONDS = 240     # a definition that cannot be checked in this time is rejected as too slow to evaluate
ADJUDICATE_SECONDS = 120


def _worker(kind, data, review, q):
    try:
        if kind == "validate":
            q.put(S.Spec(data).validate())
        else:
            q.put(adjudicate(data, review, in_process=True))
    except Exception as exc:  # noqa: BLE001
        q.put({"error": f"{type(exc).__name__}: {str(exc)[:300]}"})


def _isolated(kind, data, review=None, seconds=VALIDATE_SECONDS):
    """Run a check in its own process, with a time limit: a definition that never finishes cannot hang the build,
    and parallel checks cannot share mpmath's global precision."""
    import multiprocessing as mpc
    ctx = mpc.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(kind, data, review, q), daemon=True)
    p.start()
    p.join(seconds)
    if p.is_alive():
        p.terminate()
        p.join(5)
        return None
    try:
        return q.get(timeout=5)
    except Exception:  # noqa: BLE001
        return None


def validate(data) -> dict:
    out = _isolated("validate", data)
    if out is None:
        return {"passed": False, "checks": [{"check": "evaluates in time", "passed": False,
                "note": f"the six checks did not finish in {VALIDATE_SECONDS} s: write the exact definition in a form "
                        "that evaluates faster (a series, a substitution that removes a slow integral)"}]}
    if "error" in out:
        return {"passed": False, "checks": [{"check": "readable spec", "passed": False, "note": out["error"]}]}
    return out
FIELDS = ("mechanics", "fluids", "thermodynamics", "chemistry", "electrochemistry", "materials", "transport",
          "thermoelectrics", "superconductivity", "electromagnetism", "optics", "quantum", "nuclear", "astrophysics",
          "geophysics", "acoustics", "biophysics", "mathematics",
          # widened 14 December 2026: fields the referee's checks already suit (real inputs, units, limits)
          "circuits", "control", "structures", "chemical engineering", "aerospace", "atmosphere", "oceans",
          "plasma", "relativity", "cosmology", "pharmacokinetics", "physiology",
          # 0.18: mathematics by subarea, and statistics; these may hold the kinds of nullius.kinds (identities,
          # inequalities, closed forms, distributions, statistics) as well as formulas
          "number theory", "combinatorics", "geometry", "linear algebra", "calculus", "special functions",
          "probability", "statistics", "information theory")
MATH_FIELDS = ("mathematics", "number theory", "combinatorics", "geometry", "linear algebra", "calculus",
               "special functions", "probability", "statistics", "information theory")


def _json(text: str, kind: str):
    """The first JSON array or object in a reply (replies sometimes add text or a second object after it)."""
    start = text.find("[" if kind == "array" else "{")
    if start < 0:
        raise ValueError(f"no JSON {kind} in the reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]


class Builder:
    def __init__(self, out: Path, authors: list[tuple[str, object]], existing: list[str] | None = None,
                 workers: int = 6, log=print, existing_dirs: list | None = None):
        self.out, self.authors, self.workers, self.log = Path(out), authors, workers, log
        self.existing_dirs = [Path(d) for d in (existing_dirs or [])]
        self.existing = list(existing or [])
        self._lock = threading.Lock()
        (self.out / "specs").mkdir(parents=True, exist_ok=True)
        (self.out / "rejected").mkdir(parents=True, exist_ok=True)
        self.existing += [p.stem for p in (self.out / "specs").glob("**/*.json")]

    def note(self, event: dict):
        event["time"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock, open(self.out / "build.jsonl", "a") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def catalogue(self, field: str, n: int) -> list[dict]:
        name, backend = self.authors[0]
        items = _json(backend("You list formulas. Reply with JSON only.", catalogue_prompt(field, n, self.existing), 0),
                      "array")
        items = [i for i in items if isinstance(i, dict) and re.match(r"^[a-z0-9-]{3,60}$", str(i.get("id", "")))
                 and i["id"] not in self.existing]
        for i in items:                                    # a kind the engine does not know is written as a formula
            if i.get("kind") not in KIND_EXAMPLES:
                i.pop("kind", None)
        self.note({"event": "catalogue", "field": field, "by": name, "items": [i["id"] for i in items]})
        return items[:n]

    def _fingerprint(self, data) -> str | None:
        """The pure-form fingerprint of a spec's exact definition: the same however it is written."""
        try:
            from .pure import build as pure_build
            sp_ = S.Spec(data)
            if sp_.kind != "formula":                      # the statement's own fingerprint: all its expressions
                from .pure import _tree_of, fingerprint
                names = sp_.names | ({sp_.x} if getattr(sp_, "x", None) else set())
                trees = {k: _tree_of(v, names)[0] for k, v in sp_.texts().items() if k in sp_.parts}
                return fingerprint({"kind": sp_.kind, "parts": trees, "relation": sp_.texts().get("relation")},
                                   {i["name"]: {"unit": S.unit_of(i)} for i in sp_.inputs}, list(sp_.constants))
            ex = data["exact"]
            syms = {i["name"]: {"unit": S.unit_of(i)} for i in data["inputs"]}
            if sp_.param:
                syms[sp_.param] = {"unit": "1"}
            src = {"target": ex["target"], "inputs": ex["inputs"]} if sp_.param else ex["expression"]
            return pure_build(src, {k: v for k, v in syms.items()}, list(sp_.constants), sp_.param)["fingerprint"]
        except Exception:  # noqa: BLE001 - no fingerprint, no duplicate check; the six checks still apply
            return None

    def known_fingerprints(self) -> dict:
        if getattr(self, "_known", None) is None:
            self._known = {}
            for folder in [self.out / "specs"] + list(self.existing_dirs):
                for p in Path(folder).glob("**/*.json"):
                    try:
                        fp = self._fingerprint(json.loads(p.read_text()))
                    except ValueError:
                        fp = None
                    if fp:
                        self._known[fp] = p.stem
        return self._known

    def one(self, item: dict, k: int, field: str) -> dict:
        a_name, author = self.authors[k % len(self.authors)]
        r_name, reviewer = self.authors[(k + 1) % len(self.authors)]
        failures, data, result = None, None, None
        for attempt in (1, 2, 3):
            try:
                data = _json(author(AUTHOR, author_prompt(item, self.existing, failures), 0), "object")
                data["id"] = item["id"]
                if item.get("kind") in KIND_EXAMPLES and data.get("kind") != item["kind"]:
                    raise ValueError(f"the entry must have \"kind\": \"{item['kind']}\", as asked")
                result = validate(data)         # in its own process, with a time limit
            except Exception as exc:  # noqa: BLE001 - an unreadable or unparsable spec is a failed attempt
                result = {"passed": False, "checks": [{"check": "readable spec", "passed": False,
                                                        "note": f"{type(exc).__name__}: {str(exc)[:300]}"}]}
            if result["passed"]:
                break
            failures = [f"{c['check']}: {c['note']}" for c in result["checks"] if not c["passed"]]
        rec = {"id": item["id"], "field": field, "author": a_name, "checks": result}
        accepted = False
        if result["passed"]:
            fp = self._fingerprint(data)
            with self._lock:
                twin = self.known_fingerprints().get(fp) if fp else None
            if twin and twin != item["id"]:
                result = {"passed": False, "checks": result["checks"] + [{
                    "check": "not already in the library", "passed": False,
                    "note": f"the same exact definition (fingerprint {fp[:20]}) as {twin}"}]}
            elif fp:
                with self._lock:
                    self.known_fingerprints()[fp] = item["id"]
        if result["passed"]:
            review = self._review(reviewer, data, status=result.get("status"))
            if review["verdict"] in ("wrong", "unsure") and review.get("issues"):
                # once: the author fixes the error or answers it, Nullius checks again, the same reviewer looks again
                ask = ("A reviewer from another AI maker found these issues in your spec:\n"
                       + quoted("review issues", json.dumps(review.get("issues"), indent=1))
                       + "\nIf an issue is right, fix the spec; if it is "
                       "wrong, keep that part and explain why in a field \"_rebuttal\". Reply with the whole spec as one "
                       "JSON object.\n\nYour spec:\n"
                       + quoted("your spec", json.dumps({k: v for k, v in data.items() if not k.startswith("_c")})))
                try:
                    revised = _json(author(AUTHOR, ask, 0), "object")
                    revised["id"] = item["id"]
                    res2 = validate(revised)
                    if res2["passed"]:
                        data, result = revised, res2
                        review = self._review(reviewer, data, str(revised.get("_rebuttal", "")) or None,
                                              status=result.get("status"))
                        rec["revised"] = True
                except Exception as exc:  # noqa: BLE001
                    rec["revision_error"] = str(exc)[:300]
            rec["review"] = {"by": r_name, **review}
            # the same AI maker reviewing its own maker's spec (in fresh context) is a weaker check: it is recorded,
            # and a review by a different maker stays owed
            same_maker = a_name.split(" ")[0] == r_name.split(" ")[0] and not a_name.startswith("cursor-cli")
            if same_maker:
                rec["review"]["independence"] = "same maker, fresh context; a review by a different maker is owed"
            verdict = adjudicate(data, review)
            rec["adjudication"] = verdict
            # accepted when the reviewer agrees, or when every major objection it made was refuted by computation
            # or carried no test; an objection whose test Nullius confirms blocks the spec
            # a review that did not happen can never pass a spec: it waits for one
            accepted = not verdict["blocking"] and review["verdict"] != "not reviewed"
            if review["verdict"] == "not reviewed":
                rec["status"] = "awaiting review: the reviewer could not be reached"
            else:
                rec["status"] = ("reviewed: correct" if review["verdict"] in ("correct", "minor issues") else
                                 "accepted over the reviewer's objections, each refuted by computation or without a test")
        rec["accepted"] = accepted
        waiting = str(rec.get("status", "")).startswith("awaiting review")
        data = data or {}
        data["_checked"] = {"checks": result, "review": rec.get("review"), "author": a_name,
                            "adjudication": rec.get("adjudication"), "status": rec.get("status")}
        folder = re.sub(r"[^a-z0-9]+", "-", str((data.get("fields") or [field])[0]).lower()).strip("-") or "general"
        # a spec that passed every check but whose reviewer could not be reached is kept apart, to be reviewed later
        where = self.out / ("specs" if accepted else "awaiting-review" if waiting else "rejected") / \
            (folder if accepted else "") / f"{item['id']}.json"
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
        if accepted:
            with self._lock:
                self.existing.append(item["id"])
        self.note({"event": "spec", **{k: rec[k] for k in ("id", "field", "author", "accepted")},
                   "failed": [c["check"] for c in result["checks"] if not c["passed"]],
                   "review": (rec.get("review") or {}).get("verdict")})
        self.log(f"  {'accepted' if accepted else 'rejected'}: {item['id']}"
                 + ("" if accepted else f" ({', '.join(c['check'] for c in result['checks'] if not c['passed']) or 'review: ' + str((rec.get('review') or {}).get('verdict'))})"))
        return rec

    def _review(self, reviewer, data, rebuttal=None, status=None) -> dict:
        try:
            review = _json(reviewer(REVIEW, review_prompt(data, rebuttal, status), 0), "object")
            review["verdict"] = str(review.get("verdict", "")).lower().strip()
        except Exception as exc:  # noqa: BLE001 - a review that did not happen is not a review
            review = {"verdict": "not reviewed", "issues": [], "error": f"{type(exc).__name__}: {exc}"[:300]}
        return review

    def build(self, field: str, n: int) -> dict:
        items = self.catalogue(field, n)
        self.log(f"{field}: {len(items)} formula(s) to write, {self.workers} at a time")
        with ThreadPoolExecutor(self.workers) as pool:
            recs = list(pool.map(lambda kv: self.one(kv[1], kv[0], field), enumerate(items)))
        acc = sum(r["accepted"] for r in recs)
        self.log(f"{field}: {acc} accepted, {len(recs) - acc} rejected -> {self.out}")
        return {"field": field, "accepted": acc, "rejected": len(recs) - acc}
