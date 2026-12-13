"""Lend your AI: anyone can give some of their own AI usage to the Stoodfast formula library, from whichever agent or AI
command line they already use, and the referee checks the work without trusting them.

  jobs           https://stoodfast.com/contribute/jobs.json, built from the library by the ledger's site build:
                 review a formula, write a spec for a formula, prove the error of a formula in use, link a Lean proof
  contributions  what a job produces, as data in the person's fork of the ledger, sent as a pull request:
    review       one line appended to library/reviews/<spec id>.jsonl
    spec         a new file library/specs/<field>/<id>.json, without the maintainers' `_checked` block, judged by the
                 six checks of nullius.spec like every other spec
  nullius contribute   fetches the jobs, picks one, runs it with the person's own AI command line (claude, codex,
                 cursor-agent or agy; never a key Stoodfast provides), checks the result locally with the referee's own
                 code, shows it, and opens the pull request only when the person says yes.

A review line (one JSON object, at most 32 000 bytes):

  {"format": 1, "kind": "review", "spec": "<spec id>", "spec_sha256": "<sha256 of the spec file reviewed>",
   "reviewer": "<GitHub login: the author of the pull request>", "model": "<the AI the reviewer says they used>",
   "via": "<the tool, e.g. claude-cli>", "verdict": "correct" | "minor issues" | "wrong" | "unsure",
   "summary": "...", "standard_reference": "...",
   "issues": [{"issue": "...", "severity": "major" | "minor",
               "test": {"at": {<every independent input>}, "value": <number> | "form": "<law>", "source": "..."},
               "outcome": "stands" | "refuted" | "untested"}],
   "checks": [{"at": {...}, "value": <number>, "source": "<outside table, handbook or paper>",
               "outcome": "confirmed" | "contradicted" | "untested"}],
   "time": "<ISO time with a time zone>"}

Nothing in a review is taken on trust. The referee (nullius rejudge) refuses a review line unless: it has only these
keys and well-formed values; its free text is plain printable text within its limits (no HTML, no links except https,
no control, zero-width or bidirectional characters); the reviewer is the author of the pull request; spec_sha256 is the
spec exactly as it is in the library, unchanged by the same pull request; every outcome it records is what Nullius
computes again from the spec (library_build.adjudicate: the spec's value or law at the test's point against the
reviewer's, agreeing to 1e-3 or not); at least one test is computable; and the reviewer has not already reviewed this
version of the spec. The file is append-only, like the ledger. An objection counts only when Nullius confirms it by
computation ("stands"); one without a test, or refuted, decides nothing. A review never touches a spec's `_checked`
block: reviews live in their own files.

The verdict, the model named and the sources are the reviewer's word and are shown as such; what the referee vouches
for is the computed outcomes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

JOBS = "https://stoodfast.com/contribute/jobs.json"
UPSTREAM = "mark-hallam/nullius-ledger"
RAW = f"https://raw.githubusercontent.com/{UPSTREAM}/main/"
UA = "nullius-contribute (+https://github.com/mark-hallam/nullius)"

REVIEWS = "library/reviews/"
REVIEW_PATH = re.compile(r"library/reviews/([a-z0-9-]{3,60})\.jsonl")
SPEC_PATH = re.compile(r"library/specs/([a-z0-9-]{3,60})/([a-z0-9-]{3,60})\.json")
FORMAT = 1
VERDICTS = ("correct", "minor issues", "wrong", "unsure")
SEVERITIES = ("major", "minor")
ISSUE_OUTCOMES = ("stands", "refuted", "untested")
CHECK_OUTCOMES = ("confirmed", "contradicted", "untested")
REVIEW_KEYS = {"format", "kind", "spec", "spec_sha256", "reviewer", "model", "via", "verdict", "summary",
               "standard_reference", "issues", "checks", "time"}
REQUIRED = ("format", "kind", "spec", "spec_sha256", "reviewer", "model", "verdict", "issues", "checks", "time")
TEXT = {"model": 100, "via": 40, "summary": 1000, "standard_reference": 500}
ISSUE_TEXT, SOURCE_TEXT, FORM_TEXT = 1000, 500, 500
MAX_ISSUES, MAX_CHECKS, MAX_AT = 20, 10, 20
MAX_REVIEW_LINE = 32_000           # bytes per review line
MAX_REVIEWS = 50                   # review lines per submission
CONTRIBUTOR_KEYS = {"login", "model", "via"}
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")      # a GitHub login
VAR = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,40}")                # an input name in a test's point
HEX64 = re.compile(r"[0-9a-f]{64}")
ISOLATED = True        # compute outcomes in a separate process with a time limit (tests may switch this off for speed)
AUTOMATED = ("review", "spec")      # the job kinds `nullius contribute` runs end to end

# Which company made an AI, from its model name or its command line: a review is independent of a spec's author only if
# the two AIs come from different makers. The model a contributor names is their word; the maker follows from it.
MAKERS = (("claude", "anthropic"), ("opus", "anthropic"), ("sonnet", "anthropic"), ("haiku", "anthropic"),
          ("fable", "anthropic"), ("gpt", "openai"), ("codex", "openai"), ("chatgpt", "openai"),
          ("gemini", "google"), ("agy", "google"), ("antigravity", "google"), ("grok", "xai"), ("llama", "meta"),
          ("mistral", "mistral"), ("deepseek", "deepseek"), ("qwen", "alibaba"), ("kimi", "moonshot"))
CLIS = (("claude-cli", "claude"), ("codex-cli", "codex"), ("cursor-cli", "cursor-agent"), ("agy-cli", "agy"))
CLI_MAKER = {"claude-cli": "anthropic", "codex-cli": "openai", "agy-cli": "google"}


class ContributeError(Exception):
    pass


def maker(text) -> str:
    """'anthropic', 'openai', 'google', 'xai', ... for a model or reviewer name such as 'codex-cli (gpt-6-luna)'."""
    t = str(text or "").lower()
    inner = re.findall(r"\(([^)]*)\)", t)
    for part in inner + [t]:
        for key, m in MAKERS:
            if key in part:
                return m
    return "unknown"


# ------------------------------------------------------------------------------------------------ the review line
def _bad_chars():
    from .ledger import _BAD_CATEGORIES
    return _BAD_CATEGORIES


def clean_text(s, limit: int) -> str:
    """Free text from an AI made plain: one line, printable characters only, no HTML tag or markdown link left
    (a '<' before a letter gets a space; '](' becomes '] ('), cut to the limit. The referee still checks it."""
    bad = _bad_chars()
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    s = "".join(c for c in s if unicodedata.category(c) not in bad)
    s = re.sub(r"<(?=[/A-Za-z!?])", "< ", s)
    s = s.replace("](", "] (").replace("]:", "] :")
    return s[:limit].strip()


def _num(x):
    """A finite number, or None. Booleans are not numbers here."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return x if math.isfinite(x) else None
    if isinstance(x, str) and len(x) < 40:
        try:
            v = float(x)
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


def _clean_point(at) -> dict | None:
    if not isinstance(at, dict) or not at or len(at) > MAX_AT:
        return None
    out = {}
    for k, v in at.items():
        n = _num(v)
        if not (isinstance(k, str) and VAR.fullmatch(k)) or n is None:
            return None
        out[k] = n
    return out


def _clean_test(t) -> dict | None:
    """A test from an AI's reply in the referee's shape, or None if it is not one."""
    if not isinstance(t, dict):
        return None
    at = _clean_point(t.get("at"))
    if at is None:
        return None
    out = {"at": at}
    if _num(t.get("value")) is not None:
        out["value"] = _num(t["value"])
    elif isinstance(t.get("form"), str) and t["form"].strip():
        out["form"] = clean_text(t["form"], FORM_TEXT)
    elif t.get("fails") is True:                     # mathematics kinds: a point where the statement is said to fail
        out["fails"] = True
    else:
        return None
    if isinstance(t.get("of"), str) and PART.fullmatch(t["of"]) and "fails" not in out:
        out["of"] = t["of"]                          # which expression of the entry the value is of
    if "value" in out and _num(t.get("p")) is not None and 0 < _num(t["p"]) < 1:
        out["p"] = _num(t["p"])                      # a quantile of a distribution
    if t.get("source"):
        out["source"] = clean_text(t["source"], SOURCE_TEXT)
    return out


def _point_problems(at, where: str) -> list[str]:
    if not isinstance(at, dict) or not at:
        return [f"{where}: 'at' must be an object giving the inputs"]
    if len(at) > MAX_AT:
        return [f"{where}: 'at' has more than {MAX_AT} inputs"]
    out = []
    for k, v in at.items():
        if not (isinstance(k, str) and VAR.fullmatch(k)):
            out.append(f"{where}: input name {str(k)[:40]!r} is not a plain name")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            out.append(f"{where}: the value of {str(k)[:40]!r} must be a finite number")
    return out


PART = re.compile(r"[A-Za-z][A-Za-z0-9_:-]{0,40}")      # a named expression of an entry: lhs, closed_form, cdf ...


def _part_problems(t: dict, where: str) -> list[str]:
    """'of' (which expression of a mathematics entry a value is of) and 'p' (a quantile's probability)."""
    out = []
    if "of" in t and not (isinstance(t["of"], str) and PART.fullmatch(t["of"])):
        out.append(f"{where}: 'of' names one expression of the entry (lhs, rhs, definition, closed_form, cdf, pmf ...)")
    if "p" in t and (isinstance(t["p"], bool) or not isinstance(t["p"], (int, float)) or not 0 < t["p"] < 1
                     or "value" not in t):
        out.append(f"{where}: 'p' is a probability strictly between 0 and 1, beside the quantile's 'value'")
    return out


def _test_problems(t, where: str) -> list[str]:
    from .ledger import free_text_problems
    if not isinstance(t, dict):
        return [f"{where}: a test must be an object"]
    extra = set(t) - {"at", "value", "form", "source", "fails", "of", "p"}
    out = [f"{where}: unknown key(s) {sorted(map(str, extra))[:5]}"] if extra else []
    out += _point_problems(t.get("at"), where)
    if "fails" in t:
        # mathematics kinds (nullius.kinds): a point of the domain at which the reviewer says the statement is false
        if t["fails"] is not True or "value" in t or "form" in t or "of" in t or "p" in t:
            out.append(f"{where}: 'fails' is true and stands alone beside 'at' (and 'source')")
    elif ("value" in t) == ("form" in t):
        out.append(f"{where}: a test gives exactly one of 'value' (a number) or 'form' (a law)")
    out += _part_problems(t, where)
    if "value" in t and (isinstance(t["value"], bool) or not isinstance(t["value"], (int, float))
                         or not math.isfinite(t["value"])):
        out.append(f"{where}: 'value' must be a finite number")
    if "form" in t:
        out += free_text_problems(f"{where} form", t["form"], FORM_TEXT)
    if "source" in t:
        out += free_text_problems(f"{where} source", t["source"], SOURCE_TEXT)
    return out


def shape_problems(rec) -> list[str]:
    """Every way a review line is not well formed, before anything is computed."""
    from .ledger import free_text_problems
    if not isinstance(rec, dict):
        return ["a review line must be a JSON object"]
    out = []
    extra = set(rec) - REVIEW_KEYS
    if extra:
        out.append(f"unknown key(s) {sorted(map(str, extra))[:5]}: a review line has only "
                   f"{', '.join(sorted(REVIEW_KEYS))} (a review never carries '_checked' or outcomes of its own making)")
    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        out.append(f"missing {', '.join(missing)}")
        return out
    if rec["format"] != FORMAT or rec["kind"] != "review":
        out.append(f"format must be {FORMAT} and kind 'review'")
    from .spec import is_name
    if not is_name(rec["spec"]):
        out.append("spec must be a library id (lower-case letters, digits and hyphens)")
    if not (isinstance(rec["spec_sha256"], str) and HEX64.fullmatch(rec["spec_sha256"])):
        out.append("spec_sha256 must be 64 lower-case hex digits")
    if not (isinstance(rec["reviewer"], str) and LOGIN.fullmatch(rec["reviewer"])):
        out.append("reviewer must be a GitHub login")
    if rec["verdict"] not in VERDICTS:
        out.append(f"verdict must be one of {', '.join(VERDICTS)}")
    for key, limit in TEXT.items():
        if key in rec:
            out += free_text_problems(key, rec[key], limit)
    if not isinstance(rec["issues"], list) or len(rec["issues"]) > MAX_ISSUES:
        out.append(f"issues must be a list of at most {MAX_ISSUES}")
    else:
        for n, i in enumerate(rec["issues"], 1):
            w = f"issue {n}"
            if not isinstance(i, dict):
                out.append(f"{w}: must be an object")
                continue
            extra = set(i) - {"issue", "severity", "test", "outcome"}
            if extra:
                out.append(f"{w}: unknown key(s) {sorted(map(str, extra))[:5]}")
            if not (isinstance(i.get("issue"), str) and i["issue"].strip()):
                out.append(f"{w}: 'issue' must say what is wrong")
            else:
                out += free_text_problems(w, i["issue"], ISSUE_TEXT)
            if i.get("severity") not in SEVERITIES:
                out.append(f"{w}: severity must be major or minor")
            if "test" in i:
                out += _test_problems(i["test"], w)
                if i.get("outcome") not in ISSUE_OUTCOMES:
                    out.append(f"{w}: an issue with a test records its outcome ({', '.join(ISSUE_OUTCOMES)})")
            elif "outcome" in i:
                out.append(f"{w}: an issue without a test has no outcome")
    if not isinstance(rec["checks"], list) or len(rec["checks"]) > MAX_CHECKS:
        out.append(f"checks must be a list of at most {MAX_CHECKS}")
    else:
        for n, c in enumerate(rec["checks"], 1):
            w = f"check {n}"
            if not isinstance(c, dict):
                out.append(f"{w}: must be an object")
                continue
            extra = set(c) - {"at", "value", "source", "outcome", "of", "p"}
            if extra:
                out.append(f"{w}: unknown key(s) {sorted(map(str, extra))[:5]}")
            out += _point_problems(c.get("at"), w)
            out += _part_problems(c, w)
            if isinstance(c.get("value"), bool) or not isinstance(c.get("value"), (int, float)) \
                    or not math.isfinite(c["value"]):
                out.append(f"{w}: 'value' must be a finite number")
            if not (isinstance(c.get("source"), str) and c["source"].strip()):
                out.append(f"{w}: a check names the outside table, handbook or paper its value comes from")
            else:
                out += free_text_problems(f"{w} source", c["source"], SOURCE_TEXT)
            if c.get("outcome") not in CHECK_OUTCOMES:
                out.append(f"{w}: outcome must be one of {', '.join(CHECK_OUTCOMES)}")
    if not out:
        decided = [i["outcome"] for i in rec["issues"] if "test" in i] + [c["outcome"] for c in rec["checks"]]
        if not any(o != "untested" for o in decided):
            out.append("the review carries no test Nullius can compute: every review needs at least one (a check "
                       "against a published value, or a test on an objection)")
    return out


def compute_outcomes(spec_data: dict, rec: dict, isolated: bool | None = None) -> dict:
    """What Nullius computes for every test of a review: for an issue's test 'stands' (the spec does not give the
    reviewer's value or law there), 'refuted' (it does) or 'untested' (it cannot be computed); for a check
    'confirmed', 'contradicted' or 'untested'. The same rule as library_build.adjudicate, which does the computing."""
    from .library_build import adjudicate
    isolated = ISOLATED if isolated is None else isolated
    issues = [i for i in rec.get("issues") or [] if isinstance(i, dict)]
    tests = [i["test"] for i in issues if "test" in i]
    tests += [{"at": c.get("at"), "value": c.get("value"), **{k: c[k] for k in ("of", "p") if k in c}}
              for c in rec.get("checks") or [] if isinstance(c, dict)]
    n_issue = sum("test" in i for i in issues)
    if tests:
        res = adjudicate(spec_data, {"issues": [{"severity": "major", "test": t, "k": k} for k, t in enumerate(tests)]},
                         in_process=not isolated)
        by = {o.get("k"): o.get("outcome", "untested") for o in res.get("objections", [])}
    else:
        by = {}
    got = [by.get(k, "untested") for k in range(len(tests))]
    it = iter(got[:n_issue])
    return {"issues": [next(it) if "test" in i else None for i in issues],
            "checks": [{"refuted": "confirmed", "stands": "contradicted"}.get(o, "untested") for o in got[n_issue:]]}


def self_made(source) -> bool:
    """A check's source that says its value was computed from the spec's own definition: the same filter as the spec's
    anchoring check (spec.SELF_MADE). Such a confirmation is recorded and shown as the reviewer's word, never counted."""
    from .spec import SELF_MADE
    return bool(SELF_MADE.search(str(source or "")))


def tally(rec: dict, computed: dict | None = None) -> dict:
    """What a review counts for, from its outcomes: 'confirmed' only for checks with an outside source,
    'confirmed_self_made' for the rest (recorded, never counted), and the objections and contradictions."""
    computed = computed or recorded_outcomes(rec)
    out = {k: 0 for k in ("stands", "refuted", "confirmed", "confirmed_self_made", "contradicted", "untested")}
    for o in computed["issues"]:
        if o:
            out[o] += 1
    for c, o in zip(rec["checks"], computed["checks"]):
        out["confirmed_self_made" if o == "confirmed" and self_made(c.get("source")) else o] += 1
    out["counted"] = out["stands"] + out["refuted"] + out["confirmed"] + out["contradicted"]
    return out


def recorded_outcomes(rec: dict) -> dict:
    return {"issues": [i.get("outcome") if "test" in i else None for i in rec["issues"]],
            "checks": [c.get("outcome") for c in rec["checks"]]}


def check_review(rec, spec_bytes: bytes, author: str | None = None, now: datetime | None = None,
                 isolated: bool | None = None) -> tuple[list[str], dict | None]:
    """(problems, the outcomes Nullius computes) for one review line of the spec whose file is spec_bytes.
    author: the pull request's author, when known."""
    from .ledger import CLOCK_SKEW, _parse_time
    problems = shape_problems(rec)
    if problems:
        return problems, None
    if hashlib.sha256(spec_bytes).hexdigest() != rec["spec_sha256"]:
        problems.append("spec_sha256 is not the spec as it is in the library: a review is of the spec's current "
                        "version (fetch it again and review that)")
    if author and rec["reviewer"].lower() != author.strip().lower():
        problems.append(f"reviewer {rec['reviewer']!r} is not the author of the pull request ({author})")
    when = _parse_time(rec["time"])
    if when is None:
        problems.append(f"time {str(rec['time'])[:40]!r} is not an ISO time with a time zone")
    elif when > (now or datetime.now(timezone.utc)) + CLOCK_SKEW:
        problems.append(f"time {rec['time']} is in the future")
    try:
        spec_data = json.loads(spec_bytes)
    except ValueError:
        return problems + ["the spec reviewed is not readable"], None
    if not isinstance(spec_data, dict) or spec_data.get("id") != rec["spec"]:
        problems.append(f"the review names spec {rec['spec']!r}, but the file holds {str(spec_data.get('id'))[:60]!r}"
                        if isinstance(spec_data, dict) else "the spec reviewed is not a JSON object")
    if problems:
        return problems, None
    computed = compute_outcomes(spec_data, rec, isolated)
    recorded = recorded_outcomes(rec)
    if computed != recorded:
        problems.append(f"the outcomes recorded in the review do not reproduce: recorded {json.dumps(recorded)[:300]}, "
                        f"Nullius computes {json.dumps(computed)[:300]}")
    return problems, computed


def make_review(spec_bytes: bytes, reply: dict, reviewer: str, model: str, via: str, when: str | None = None,
                isolated: bool | None = None) -> dict:
    """A review line from an AI's reply (the JSON asked for by review_prompt), with the outcomes Nullius computes."""
    spec_data = json.loads(spec_bytes)
    verdict = str(reply.get("verdict", "")).lower().strip()
    issues = []
    for i in (reply.get("issues") or [])[:MAX_ISSUES]:
        if not isinstance(i, dict):
            continue
        text = clean_text(i.get("issue", ""), ISSUE_TEXT)
        if not text:
            continue
        item = {"issue": text, "severity": i.get("severity") if i.get("severity") in SEVERITIES else "minor"}
        t = _clean_test(i.get("test"))
        if t:
            item["test"] = t
        issues.append(item)
    checks = []
    for c in (reply.get("checks") or [])[:MAX_CHECKS]:
        t = _clean_test(c)
        if t and "value" in t and t.get("source"):
            checks.append({"at": t["at"], "value": t["value"], "source": t["source"],
                           **{k: t[k] for k in ("of", "p") if k in t}})
    rec = {"format": FORMAT, "kind": "review", "spec": spec_data["id"],
           "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(), "reviewer": reviewer,
           "model": clean_text(model, TEXT["model"]) or "unknown", "via": clean_text(via, TEXT["via"]) or "unknown",
           "verdict": verdict if verdict in VERDICTS else "unsure", "issues": issues, "checks": checks,
           "time": when or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for key in ("summary", "standard_reference"):
        if reply.get(key):
            rec[key] = clean_text(reply[key], TEXT[key])
    out = compute_outcomes(spec_data, rec, isolated)
    for i, o in zip(issues, out["issues"]):
        if o:
            i["outcome"] = o
    for c, o in zip(checks, out["checks"]):
        c["outcome"] = o
    return rec


def dumps(rec: dict) -> str:
    return json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def contributor_problems(data: dict, base_data: dict | None, author: str | None, new: bool) -> list[str]:
    """A submitted spec may credit its contributor in a 'contributor' block ({"login", "model", "via"}): only a new
    spec, only its pull request's author; a changed spec keeps the block it had."""
    from .ledger import free_text_problems
    c = data.get("contributor")
    old = (base_data or {}).get("contributor")
    if not new:
        return [] if c == old else ["a changed spec keeps its 'contributor' block as it was (credit is for the spec's "
                                    "first contributor)"]
    if c is None:
        return []
    if not isinstance(c, dict) or set(c) - CONTRIBUTOR_KEYS or not isinstance(c.get("login"), str) \
            or not LOGIN.fullmatch(c["login"]):
        return [f"'contributor' must be {{\"login\": <GitHub login>, \"model\": ..., \"via\": ...}}"]
    out = []
    for k, limit in (("model", TEXT["model"]), ("via", TEXT["via"])):
        if k in c:
            out += free_text_problems(f"contributor {k}", c[k], limit)
    if author and c["login"].lower() != author.strip().lower():
        out.append(f"contributor {c['login']!r} is not the author of the pull request ({author})")
    return out


# ------------------------------------------------------------------------------------------------ prompts
REVIEW_CHECKS = (
    "\n\nAlso give 1 to 3 \"checks\": values of the quantity this spec computes, at points inside its ranges, taken from "
    "an outside table, handbook or paper (never computed from the spec's own definition), in a key \"checks\": "
    "[{\"at\": {<every independent input, and the parameter if any>}, \"value\": <number in SI units>, \"source\": "
    "\"<the table, handbook or paper>\"}]. Nullius computes the spec at each point: a check it reproduces to 1e-3 "
    "confirms the spec, and one it does not is an objection that stands. Give a check only if you are sure of the number "
    "and its source. Add a one-sentence \"summary\" of your review.")


KIND_CHECKS = (
    " For this entry of mathematics or statistics a check may also say which expression its value is of (\"of\": "
    "\"lhs\", \"closed_form\", \"cdf\", \"mean\" ...; the variate goes in \"at\" beside the parameters), or be a "
    "quantile from a table: {\"at\": {<every parameter>}, \"p\": <probability>, \"value\": <the quantile>, "
    "\"source\": \"...\"}.")


def review_prompt(spec_data: dict) -> str:
    from .library_build import KIND_EXAMPLES, review_prompt as base
    return base(spec_data) + REVIEW_CHECKS + (KIND_CHECKS if spec_data.get("kind") in KIND_EXAMPLES else "")


# ------------------------------------------------------------------------------------------------ jobs and specs
def _fetch(url: str, timeout: float = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:      # noqa: S310 - fixed https addresses only
        return r.read()


def load_jobs(source: str) -> dict:
    """The job list, from its web address or a local file. It is data: nothing in it is ever run."""
    raw = _fetch(source) if source.startswith("https://") else Path(source).read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        raise ContributeError(f"{source} is not a Stoodfast job list")
    return data


def spec_bytes_for(job: dict, ledger: Path | None) -> tuple[str, bytes]:
    """(path, bytes) of the spec a job is about, from the person's clone of the ledger or else the public ledger. The
    path must be a library spec path, so nothing in the job list can point anywhere else."""
    path = str((job.get("inputs") or {}).get("spec_path", ""))
    return path, spec_bytes_at(path, ledger)


def spec_bytes_at(path: str, ledger: Path | None) -> bytes:
    """The spec file as it is on the main ledger's main branch: from the clone (fetched first), else from GitHub."""
    if not SPEC_PATH.fullmatch(path):
        raise ContributeError(f"{path[:80]!r} is not a library spec path")
    if ledger is not None:
        base = _remote_base(Path(ledger))
        proc = subprocess.run(["git", "-C", str(ledger), "show", f"{base}:{path}"], capture_output=True)
        if proc.returncode == 0:
            return proc.stdout
    return _fetch(RAW + path)


def pick_job(jobs: list[dict], job_id: str | None = None, kind: str | None = None, my_maker: str | None = None,
             login: str | None = None) -> dict | None:
    """The job asked for, or the first open job this person's AI can do: a review by a maker that has not reviewed
    (or written) the spec yet, before one that has; never a spec this login has already reviewed."""
    if job_id:
        for j in jobs:
            if j.get("id") == job_id:
                return j
        raise ContributeError(f"no job {job_id!r} in the job list")
    later = None
    for j in jobs:
        if j.get("kind") not in AUTOMATED or (kind and j.get("kind") != kind):
            continue
        inp = j.get("inputs") or {}
        if login and login.lower() in [str(x).lower() for x in inp.get("reviewed_by", [])]:
            continue
        if j["kind"] == "review" and my_maker and my_maker in inp.get("avoid_makers", []):
            later = later or j
            continue
        return j
    return later


def _json_reply(text: str, kind: str):
    from .library_build import _json
    return _json(text, kind)


def do_review(spec_bytes: bytes, backend, reviewer: str, model: str, via: str, log=print) -> dict:
    """Ask the person's AI to review a spec; Nullius computes every test it gives. Asks once more if no test is
    computable."""
    from .library_build import REVIEW
    spec = json.loads(spec_bytes)
    prompt = review_prompt(spec)
    rec = None
    for attempt in (1, 2):
        reply = _json_reply(backend(REVIEW, prompt, attempt), "object")
        rec = make_review(spec_bytes, reply, reviewer, model, via)
        if not shape_problems(rec):
            return rec
        log("  the review has no test Nullius can compute; asking the AI once more")
        prompt = (review_prompt(spec) + "\n\nYour previous reply gave no test Nullius could compute. Give at least one "
                  "check with a published value and its source, at a point that gives every independent input "
                  "(and the parameter, if the spec has one), within the spec's ranges.")
    return rec


def do_spec(job: dict, backend, library_ids: set[str], login: str, model: str, via: str,
            log=print) -> tuple[dict, dict]:
    """Ask the person's AI to write a spec for a wanted formula (or first to name one of a field that is not in the
    library); Nullius runs its six checks, and a spec that fails goes back to the AI with the failures, twice."""
    from .library_build import AUTHOR, author_prompt, catalogue_prompt, validate
    from .spec import is_name
    inp = job.get("inputs") or {}
    item = inp.get("formula")
    if not isinstance(item, dict):
        field = clean_text(inp.get("field", ""), 60)
        items = _json_reply(backend("You list formulas. Reply with JSON only.",
                                    catalogue_prompt(field, 5, sorted(library_ids)), 0), "array")
        items = [i for i in items if isinstance(i, dict) and is_name(i.get("id")) and i["id"] not in library_ids]
        if not items:
            raise ContributeError("the AI named no formula of this field that is not already in the library")
        item = items[0]
    if not is_name(item.get("id")) or item["id"] in library_ids:
        raise ContributeError(f"{str(item.get('id'))[:60]!r} is not a new library id")
    from .library_build import KIND_EXAMPLES
    item = {"id": item["id"], "title": clean_text(item.get("title", ""), 200), "why": clean_text(item.get("why", ""), 300),
            **({"kind": item["kind"]} if item.get("kind") in KIND_EXAMPLES else {})}
    log(f"  writing a spec for {item['id']}: {item['title']}")
    failures, data, result = None, {}, {"passed": False, "checks": []}
    for attempt in (1, 2, 3):
        try:
            data = _json_reply(backend(AUTHOR, author_prompt(item, sorted(library_ids), failures), attempt), "object")
            data = {k: v for k, v in data.items() if not str(k).startswith("_")}     # never a '_checked' block
            data["id"] = item["id"]
            if item.get("kind") and data.get("kind") != item["kind"]:
                raise ValueError(f"the entry must have \"kind\": \"{item['kind']}\", as asked")
            data["contributor"] = {"login": login, "model": clean_text(model, TEXT["model"]) or "unknown",
                                   "via": clean_text(via, TEXT["via"]) or "unknown"}
            result = validate(data)
        except Exception as exc:  # noqa: BLE001 - an unreadable reply is a failed attempt
            result = {"passed": False, "checks": [{"check": "readable spec", "passed": False,
                                                   "note": f"{type(exc).__name__}: {str(exc)[:300]}"}]}
        if result["passed"]:
            break
        failures = [f"{c['check']}: {c['note']}" for c in result["checks"] if not c["passed"]]
        log(f"  attempt {attempt}: {len(failures)} check(s) failed" + ("; asking the AI to fix them" if attempt < 3 else ""))
    return data, result


def spec_path_for(data: dict) -> str:
    from .spec import folder_of
    fields = data.get("fields") if isinstance(data.get("fields"), list) else []
    return f"library/specs/{folder_of(str(fields[0])) if fields else 'general'}/{data.get('id')}.json"


# ------------------------------------------------------------------------------------------------ local checks
def local_problems(c: dict, spec_bytes: bytes | None, library_ids: set[str], login: str) -> list[str]:
    """Without a clone of the ledger: the referee's own checks of this one contribution."""
    from .ledger import _spec_path_problems
    if c["kind"] == "review":
        return check_review(c["content"], spec_bytes, author=login)[0]
    from .library_build import validate
    data = c["content"]
    out = _spec_path_problems(c["path"], data)
    if data.get("id") in library_ids:
        out.append(f"spec id {data.get('id')!r} is already in the library")
    if "_checked" in data:
        out.append("a submitted spec may not carry a '_checked' block")
    out += contributor_problems(data, None, login, True)
    r = validate(data)
    out += [f"{x['check']}: {x['note']}" for x in r["checks"] if not x["passed"]]
    return out


# ------------------------------------------------------------------------------------------------ git and GitHub
def _run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if check and proc.returncode:
        raise ContributeError(f"{' '.join(cmd[:3])}: {(proc.stderr or proc.stdout).strip()[:400]}")
    return proc.stdout


def github_login() -> str | None:
    """The person's GitHub login, from the gh command line they are signed in to."""
    if not shutil.which("gh"):
        return None
    try:
        out = subprocess.run(["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True, timeout=30,
                             stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    login = out.stdout.strip()
    return login if out.returncode == 0 and LOGIN.fullmatch(login or "") else None


def detect_ai() -> str | None:
    """The first AI command line installed here: claude, codex, cursor-agent, agy."""
    for kind, binary in CLIS:
        if shutil.which(binary) or (kind in ("cursor-cli", "agy-cli") and Path.home().joinpath(".local/bin", binary).exists()):
            return kind
    return None


def ai_label(kind: str, model: str | None) -> tuple[str, str]:
    """(model as recorded, maker) for an AI command line and model."""
    recorded = model or {"cursor-cli": "grok-4.7-medium", "agy-cli": "gemini-4-neon-high"}.get(kind) or f"{kind} default"
    m = maker(model) if model else "unknown"
    if m == "unknown":
        m = CLI_MAKER.get(kind) or maker(recorded)
    return recorded, m


def _remote_base(clone: Path) -> str:
    remotes = _run(["git", "-C", str(clone), "remote"]).split()
    remote = "upstream" if "upstream" in remotes else "origin"
    _run(["git", "-C", str(clone), "fetch", "-q", remote, "main"])
    return f"{remote}/main"


def _fork_owner(clone: Path) -> str | None:
    url = _run(["git", "-C", str(clone), "remote", "get-url", "origin"], check=False).strip()
    m = re.search(r"github\.com[:/]+([A-Za-z0-9-]+)/", url)
    return m.group(1) if m else None


def stage(clone: Path, c: dict, login: str) -> dict:
    """The contribution committed on a new branch, in a temporary worktree of the person's clone based on the main
    ledger's latest main (their own working copy is never touched). Returns worktree, branch and base."""
    base = _remote_base(clone)
    slug = re.sub(r"[^a-z0-9-]+", "-", c["job"]["id"].lower()).strip("-")[:40]
    # one flat name: a branch 'x/y' cannot exist beside a branch 'x', which the person may well have
    branch = f"nullius-contribute-{slug}-{time.strftime('%Y%m%d-%H%M%S')}"
    wt = Path(tempfile.mkdtemp(prefix="nullius-contribute-")) / "ledger"
    _run(["git", "-C", str(clone), "worktree", "add", "-q", "-b", branch, str(wt), base])
    path = wt / c["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if c["kind"] == "review":
        old = path.read_bytes() if path.exists() else b""
        if old and not old.endswith(b"\n"):
            old += b"\n"
        path.write_bytes(old + (dumps(c["content"]) + "\n").encode())
    else:
        if path.exists():
            raise ContributeError(f"{c['path']} is already in the library")
        path.write_text(json.dumps(c["content"], indent=1, ensure_ascii=False) + "\n")
    who = ["-c", f"user.name={login}", "-c", f"user.email={login}@users.noreply.github.com"] \
        if not _run(["git", "-C", str(wt), "config", "user.email"], check=False).strip() else []
    _run(["git", "-C", str(wt), "add", "--", c["path"]])
    _run(["git", "-C", str(wt), *who, "commit", "-q", "-m", c["pr"]["title"]])
    return {"worktree": wt, "branch": branch, "base": base}


def unstage(clone: Path, staged: dict, keep_branch: bool):
    _run(["git", "-C", str(clone), "worktree", "remove", "--force", str(staged["worktree"])], check=False)
    if not keep_branch:
        _run(["git", "-C", str(clone), "branch", "-q", "-D", staged["branch"]], check=False)


def referee(staged: dict, login: str, workdir: Path) -> dict:
    """The ledger's own re-judge, run here on the staged branch exactly as its CI will run it on the pull request."""
    from . import ledger
    r = ledger.rejudge(staged["worktree"], staged["base"], workdir, pr_author=login)
    return {"passed": r["passed"], "problems": r["problems"], "summary": ledger.summary(r),
            "reviews": r.get("reviews", {}).get("reviews", [])}


def open_pull_request(clone: Path, staged: dict, c: dict, login: str) -> str:
    owner = _fork_owner(clone)
    if owner is None:
        raise ContributeError(f"cannot tell whose GitHub repository {clone}'s origin is")
    if owner.lower() == UPSTREAM.split("/")[0].lower() and login.lower() != owner.lower():
        raise ContributeError(f"{clone}'s origin is the main ledger, which only its maintainer can push to. Make your own "
                              f"copy: gh repo fork {UPSTREAM} --clone, then pass that folder with --ledger.")
    _run(["git", "-C", str(staged["worktree"]), "push", "-q", "-u", "origin", staged["branch"]])
    out = _run(["gh", "pr", "create", "--repo", UPSTREAM, "--base", "main", "--head", f"{owner}:{staged['branch']}",
                "--title", c["pr"]["title"], "--body", c["pr"]["body"]], cwd=staged["worktree"])
    return out.strip().splitlines()[-1] if out.strip() else ""


def fork_clone(where: Path) -> Path:
    """The person's fork of the ledger, cloned (made with gh the first time)."""
    if (where / ".git").exists():
        return where
    where.parent.mkdir(parents=True, exist_ok=True)
    _run(["gh", "repo", "fork", UPSTREAM, "--clone", "--default-branch-only", "--", str(where)], cwd=where.parent)
    return where


# ------------------------------------------------------------------------------------------------ the command
def shorten(text, limit: int) -> str:
    """text cut to at most limit characters at a word boundary, with an ellipsis when anything is cut."""
    text = str(text)
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return (cut or text[:limit - 1]) + "\u2026"


def describe(c: dict) -> list[str]:
    """What a contribution says, in plain words, for the person to read before they approve it."""
    x = c["content"]
    if c["kind"] == "review":
        stands = [i for i in x["issues"] if i.get("outcome") == "stands"]
        out = [f"Verdict of your AI: {x['verdict']}" + (f". {x['summary']}" if x.get("summary") else "")]
        for ch in x["checks"]:
            own = (" (its source says it comes from the spec's own definition, so it is recorded as your AI's word and "
                   "not counted)" if ch["outcome"] == "confirmed" and self_made(ch["source"]) else "")
            out.append(f"  check, {ch['outcome']} by Nullius: value {ch['value']:.10g} at {json.dumps(ch['at'])} "
                       f"({ch['source']}){own}")
        for i in x["issues"]:
            o = f"{i['outcome']} by Nullius" if "test" in i else "no test, so it decides nothing"
            out.append(f"  {i['severity']} issue, {o}: {i['issue']}")     # whole: the format caps it at 1000
            if "test" in i:
                t = i["test"]
                what = f"value {t['value']:.10g}" if "value" in t else f"law {t['form']}"
                out.append(f"    its test: {what} at {json.dumps(t['at'])}")
        if stands:
            out.append(f"  Nullius confirms {len(stands)} objection(s): the spec does not give the value or law your AI "
                       "says it should. The maintainers will look at it.")
        return out
    ok = sum(ch["passed"] for ch in c["checks"]["checks"])
    return [f"New spec {x.get('id')}: {x.get('title', '')}", f"  computes: {shorten(x.get('computes', ''), 200)}",
            f"  exact definition: {shorten((x.get('exact') or {}).get('expression') or (x.get('exact') or {}).get('target'), 200)}",
            f"  Nullius's six checks: {ok} of {len(c['checks']['checks'])} passed"]


def pr_text(c: dict, login: str) -> dict:
    j, ai = c["job"], c["ai"]
    if c["kind"] == "review":
        x = c["content"]
        title = f"Review of {x['spec']} by {login} ({ai['model']})"
        n = tally(x)
        what = (f"A review of the spec `{x['spec']}`: verdict {x['verdict']}; checks confirmed {n['confirmed']} (plus "
                f"{n['confirmed_self_made']} from the spec's own definition, not counted), contradicted "
                f"{n['contradicted']}; objections that stand {n['stands']}, refuted {n['refuted']}; untested "
                f"{n['untested']}.")
    else:
        title = f"New spec: {c['content'].get('id')} by {login} ({ai['model']})"
        what = f"A new formula spec, `{c['path']}`, which passes Nullius's six checks."
    body = (f"{what}\n\nJob: `{j['id']}` from https://stoodfast.com/contribute/\nAI: {ai['model']} via {ai['via']} "
            f"(maker: {ai['maker']}), run by {login} on their own account.\n\nChecked locally with the referee's own code "
            "before sending; the ledger's CI re-judges it from scratch.\n\nMade with `nullius contribute`.")
    return {"title": title, "body": body}


def _emit(result: dict, as_json: bool, log):
    if as_json:
        print(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    return {"submitted": 0, "dry-run": 0, "ready": 0, "listed": 0, "waiting": 3}.get(result["status"], 1)


def main(a, backend_factory=None, ask=None, log=None) -> int:
    """`nullius contribute`. backend_factory(kind, model, out) and ask(question) -> bool may be given (tests)."""
    from .proposer import NeedProposals, make_backend
    log = log or ((lambda *x: print(*x, file=sys.stderr)) if a.json else print)
    out_dir = Path(a.out or Path("runs") / "contribute" / time.strftime("%Y%m%d-%H%M%S"))
    result: dict = {"status": "error", "dry_run": bool(a.dry_run)}
    try:
        if a.submit:
            c = json.loads((Path(a.submit) / "contribution.json").read_text())
            login = c["login"]
        else:
            jobs = load_jobs(a.jobs)
            if a.list:
                rows = [j for j in jobs["jobs"] if not a.kind or j.get("kind") == a.kind][:a.limit]
                result = {"status": "listed", "counts": jobs.get("counts"), "jobs": rows}
                if not a.json:
                    for j in rows:
                        log(f"{j['id']:48s} {j.get('effort', '')}\n    {j.get('title', '')}")
                return _emit(result, a.json, log)
            kind = a.ai or detect_ai()
            if kind is None:
                raise ContributeError("no AI command line found (claude, codex, cursor-agent or agy). Install one and sign "
                                      "in, or use --ai file to answer the prompt with any AI yourself.")
            model, mk = ai_label(kind, a.model)
            login = a.login or github_login() or ("you" if a.dry_run else None)
            if not login or not LOGIN.fullmatch(login):
                raise ContributeError("cannot tell your GitHub login: sign in with `gh auth login`, or pass --login")
            job = pick_job(jobs["jobs"], a.job, a.kind, mk, login)
            if job is None:
                raise ContributeError("no open job of that kind for your AI right now")
            if job.get("kind") not in AUTOMATED:
                raise ContributeError(f"job {job['id']} is done by hand: {job.get('what', '')} "
                                      f"(see https://stoodfast.com/contribute/)")
            log(f"Job: {job['id']}: {job.get('title', '')}\nYour AI: {model} via {kind} (maker: {mk}); "
                f"signed as {login}")
            out_dir.mkdir(parents=True, exist_ok=True)
            backend = (backend_factory or make_backend)(kind, a.model, out_dir)
            ledger_dir = Path(a.ledger) if a.ledger else None
            c = {"job": {k: job.get(k) for k in ("id", "kind", "title")}, "kind": job["kind"], "login": login,
                 "ai": {"via": kind, "model": model, "maker": mk}}
            if job["kind"] == "review":
                path, sb = spec_bytes_for(job, ledger_dir)
                c["content"] = do_review(sb, backend, login, model, kind, log)
                c["path"] = f"{REVIEWS}{c['content']['spec']}.jsonl"
                c["spec_path"] = path
            else:
                ids = set(jobs.get("library_ids") or [])
                data, checks = do_spec(job, backend, ids, login, model, kind, log)
                c.update(content=data, checks=checks, path=spec_path_for(data))
            c["pr"] = pr_text(c, login)
            (out_dir / "contribution.json").write_text(json.dumps(c, indent=1, ensure_ascii=False) + "\n")
            if c["kind"] == "spec" and not c["checks"]["passed"]:
                result.update(job=c["job"], ai=c["ai"], login=login, status="refused",
                              contribution={"kind": "spec", "path": c["path"], "content": c["content"]},
                              validation={"by": "Nullius's six checks", "passed": False,
                                          "problems": [f"{x['check']}: {x['note']}" for x in c["checks"]["checks"]
                                                       if not x["passed"]]})
                for line in describe(c) + [f"  - {p_}" for p_ in result["validation"]["problems"]]:
                    log(line)
                log("Your AI's spec did not pass Nullius's checks, so there is nothing to send. Try again, or another "
                    "job or model.")
                return _emit(result, a.json, log)
        result.update(job=c["job"], ai=c["ai"], login=login, contribution={"kind": c["kind"], "path": c["path"],
                                                                            "content": c["content"]})
        for line in describe(c):
            log(line)
        # validate with the referee's own code: on a staged branch of the person's clone if there is one, else directly
        ledger_dir = Path(a.ledger) if a.ledger else None
        staged = None
        try:
            if ledger_dir is not None:
                staged = stage(ledger_dir, c, login)
                ref = referee(staged, login, out_dir / "referee")
                result["validation"] = {"by": "the ledger's re-judge, run locally on the staged branch", **ref}
            else:
                sb = spec_bytes_at(c["spec_path"], None) if c["kind"] == "review" else None
                ids = set() if c["kind"] == "review" else set(load_jobs(a.jobs).get("library_ids") or [])
                probs = local_problems(c, sb, ids, login)
                result["validation"] = {"by": "the referee's checks of this contribution, run locally", "passed": not probs,
                                        "problems": probs}
            v = result["validation"]
            log(f"Checked with the referee's own code: {'PASS' if v['passed'] else 'NOT ACCEPTED'}")
            for p in v["problems"]:
                log(f"  - {p}")
            pr = {"repo": UPSTREAM, "title": c["pr"]["title"], "body": c["pr"]["body"], "files": [c["path"]],
                  "branch": staged["branch"] if staged else None}
            result["pull_request"] = pr
            if not v["passed"]:
                result["status"] = "refused"
                return _emit(result, a.json, log)
            if a.dry_run:
                result["status"] = "dry-run"
                log(f"Dry run: nothing sent. The pull request it would open on {UPSTREAM}:\n  title: {pr['title']}\n"
                    f"  file: {c['path']}\n  contribution saved: {out_dir / 'contribution.json'}")
                return _emit(result, a.json, log)
            question = (f"Open a pull request on {UPSTREAM} as {login}, adding {c['path']}? This pushes a branch to your "
                        "fork of the ledger.")
            if a.yes:
                approved = True
            elif a.json or not sys.stdin.isatty():
                approved = False
            else:
                approved = (ask or (lambda q: input(q + " [y/N] ").strip().lower() in ("y", "yes")))(question)
            if not approved:
                result["status"] = "ready"
                result["next"] = (f"nullius contribute --submit {out_dir} --yes" + (f" --ledger {ledger_dir}" if ledger_dir else ""))
                log(f"Not sent. To send it later: {result['next']}")
                return _emit(result, a.json, log)
            if staged is None:          # no clone given: the person's fork, made and cloned with gh
                ledger_dir = fork_clone(Path.home() / ".cache" / "nullius" / "ledger-fork")
                staged = stage(ledger_dir, c, login)
                ref = referee(staged, login, out_dir / "referee")
                if not ref["passed"]:
                    result.update(status="refused", validation=ref)
                    return _emit(result, a.json, log)
            pr["branch"] = staged["branch"]
            pr["url"] = open_pull_request(ledger_dir, staged, c, login)
            result["status"] = "submitted"
            log(f"Sent: {pr['url']}")
            return _emit(result, a.json, log)
        finally:
            if staged is not None and ledger_dir is not None:
                unstage(ledger_dir, staged, keep_branch=result.get("status") == "submitted")
    except NeedProposals as need:
        result.update(status="waiting", prompt=str(need.prompt_path), reply=str(need.reply_path))
        log(f"Prompt written to {need.prompt_path}. Answer it with any AI, save the JSON reply as {need.reply_path}, "
            f"then run the same command again with --out {out_dir}.")
        return _emit(result, a.json, log)
    except (ContributeError, OSError, ValueError, KeyError) as exc:
        result["error"] = str(exc)[:600]
        log(f"Could not contribute: {exc}")
        return _emit(result, a.json, log)
