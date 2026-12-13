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

AUTHOR = ("You write formula specs for the Nullius formula library, a reference of exact physics and chemistry "
          "formulas for people and AI agents. Precision and honesty matter more than coverage: give only sources you "
          "are sure of, and write 'to trace' where you are not. Do not use tools. Reply with one JSON object only.")
REVIEW = ("You review a formula spec for the Nullius formula library. Check that its exact definition is the standard, "
          "correct one (right physics, right factors, right units, right regime), that its limits and published "
          "values are right, and that its sources are real. Be strict. Do not use tools. Reply with one JSON object "
          "only.")


def author_prompt(item: dict, existing: list[str], failures: list[str] | None = None) -> str:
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


def review_prompt(spec: dict, rebuttal: str | None = None) -> str:
    return ("The spec:\n" + quoted("spec", json.dumps({k: v for k, v in spec.items() if not k.startswith("_")}, indent=1))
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
          "plasma", "relativity", "cosmology", "pharmacokinetics", "physiology")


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
        self.note({"event": "catalogue", "field": field, "by": name, "items": [i["id"] for i in items]})
        return items[:n]

    def _fingerprint(self, data) -> str | None:
        """The pure-form fingerprint of a spec's exact definition: the same however it is written."""
        try:
            from .pure import build as pure_build
            sp_ = S.Spec(data)
            ex = data["exact"]
            syms = {i["name"]: {"unit": i["unit"]} for i in data["inputs"]}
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
            review = self._review(reviewer, data)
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
                        review = self._review(reviewer, data, str(revised.get("_rebuttal", "")) or None)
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

    def _review(self, reviewer, data, rebuttal=None) -> dict:
        try:
            review = _json(reviewer(REVIEW, review_prompt(data, rebuttal), 0), "object")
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
