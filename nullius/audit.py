"""The tuned-number audit: an independent AI reads a formula and lists every number in it that was chosen to fit.

No program can tell a number derived from theory from one chosen to fit: 5, 3/10, sqrt(3)/2 and 1/200 look exactly
like 13/720 or sqrt(2). So before a result is called a new formula, a second AI, from a different maker than the
proposer (by default OpenAI's Codex, the proposer being Claude), reads the formula and the problem and judges every
number in it, at its place in the formula, as one of:

  theory   follows from a derivation the auditor can state (a series coefficient, a limit, an exact constant)
  tuned    chosen to make the formula fit (a switch position or steepness, a blend width, a cut-off, a rounded
           empirical value), whatever its form: decimal, fraction, whole number or square root
  unsure   neither; counted as tuned

The count a result is judged on is everything any layer found: the automatic counter (nullius.tuning), the
proposer's own list, and the auditor's tuned and unsure lists. A tuned number is allowed: it can make a formula more
accurate, and then the result is a better fit (each one must buy PER_CONSTANT times the accuracy). It is never a new
formula on the strength of tuning.
"""
from __future__ import annotations

import json
import re

from .engine import Candidate, Pack
from .quote import quoted

AUDITOR = ("You audit physics formulas for tuned numbers, for an automated referee. Judge each number at its place in "
           "the formula. It is THEORY if it follows from a derivation: a term of a known series (Taylor, asymptotic, "
           "Sommerfeld, virial), an exact limit, an exact integral, an exact constant, a normalisation, or simple "
           "algebra on those. Derive it yourself when the proposer does not: most integers and fractions inside the "
           "exact limiting forms are theory. It is TUNED if it was chosen to make the formula fit the data: a switch "
           "or blend position, a steepness, a width, a cut-off, a padding or damping term, a rounded empirical value, "
           "a coefficient picked to reduce the error. Its form does not matter: decimals, fractions, whole numbers "
           "and square roots can all be tuned. It is UNSURE only if, after trying to derive it, you cannot say "
           "which. The referee counts unsure numbers as tuned. Do not use tools. Reply with one JSON object only.")


def prompt(pack: Pack, cand: Candidate, declared: list[str]) -> str:
    return "\n".join([
        "Problem:", quoted("problem", pack.question),
        f"Target: {pack.target.name} [{pack.target.unit}]; inputs: " +
        ", ".join(f"{s.name} [{s.unit}]" for s in pack.inputs),
        f"What the referee checks against (the exact theory): {pack.sim_note}",
        "",
        "The formula, its declared fitted constants (already counted as tuned, leave them out), the proposer's own "
        "list of tuned numbers and the proposer's note:",
        quoted("formula", f"Formula: {cand.expression}\n"
                          f"Declared fitted constants: {', '.join(cand.params) or 'none'}\n"
                          f"The proposer's own list of tuned numbers: {', '.join(declared) or 'none'}\n"
                          f"The proposer's note: {cand.rationale or '(none)'}"),
        "",
        "List every number written in the formula that is not obviously structural (skip the 2 of a square, the 1 "
        "of 1 + x, and the like), each at its place. A small group acting as one number (sqrt(3)/2, 1/200, "
        "7/86400) is one entry. Reply as JSON: "
        '{"numbers": [{"text": "<the number as written>", "where": "<the shortest piece of the formula around it, '
        'copied exactly, that tells this place apart from others>", "verdict": "theory" | "tuned" | "unsure", '
        '"reason": "<the derivation for theory; the role otherwise>"}]}',
    ])


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the auditor's reply")
    out = json.loads(m.group(0))
    items = out.get("numbers")
    if not isinstance(items, list):
        raise ValueError("the auditor's reply has no 'numbers' list")
    good = []
    for x in items:
        if not isinstance(x, dict) or not str(x.get("text", "")).strip():
            continue
        v = str(x.get("verdict", "")).lower().strip()
        x["verdict"] = v if v in ("theory", "tuned") else "unsure"
        good.append(x)
    return {"numbers": good}


def declared(rationale: str) -> list[str]:
    """The proposer's own list, kept in the rationale as 'Tuned: a, b, c.'"""
    m = re.search(r"Tuned:\s*(.+?)\.?\s*$", rationale or "")
    return [t.strip() for t in m.group(1).split(",") if t.strip()] if m else []


def _norm(x: str) -> str:
    return re.sub(r"\s+", "", str(x)).strip("()")


def _contains(whole: str, part: str) -> bool:
    """`part` is a whole number inside `whole`: not a run of digits inside a longer number ('3' is in '3/10', '5' is
    not in '0.635')."""
    return bool(part) and re.search(r"(?<![\d.])" + re.escape(part) + r"(?![\d.])", whole) is not None


def run(pack: Pack, cand: Candidate, auto: list[str], auditors, name: str = "auditor") -> dict:
    """All tuned numbers found by every layer. auditors: a list of (name, backend) pairs, a single backend
    (named `name`), or None; a backend is (system, prompt, round_no) -> text. The auditors run independently and a
    number counts as tuned if ANY of them calls it tuned or unsure.
    Returns {names, count, by: {number: [layers]}, audit: {auditor: reply} (None unless every auditor answered),
    auditors: [names], error: str or None}."""
    if auditors is None:
        auditors = []
    elif callable(auditors):
        auditors = [(name, auditors)]
    own = declared(cand.rationale)
    text_prompt = prompt(pack, cand, own)
    replies, errors = {}, {}

    def ask(item):
        who, backend = item
        try:
            return who, parse(backend(AUDITOR, text_prompt, 0)), None
        except Exception as exc:                     # noqa: BLE001 - recorded, and the result is marked unaudited
            return who, None, f"{type(exc).__name__}: {exc}"[:400]

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, len(auditors))) as pool:
        for who, reply, err in pool.map(ask, auditors):
            if reply is not None:
                replies[who] = reply
            else:
                errors[who] = err
    by: dict[str, list[str]] = {}

    def add(key, layer):
        by.setdefault(key, [])
        if layer not in by[key]:
            by[key].append(layer)

    for p in cand.params:
        add(_norm(p), "declared fitted constant")
    for n in auto:
        add(_norm(n), "automatic count")
    for n in own:
        if _norm(n):
            add(_norm(n), "proposer's list")
    # Each auditor's tuned or unsure numbers, merged across auditors: two entries are the same number when one's
    # text is part of the other's (3 and 3/10) and one's place is part of the other's (the auditors quote the
    # formula around it at different lengths).
    entries = []
    for who, reply in replies.items():
        for x in reply["numbers"]:
            if x["verdict"] != "theory":
                entries.append((_norm(x["text"]), _norm(str(x.get("where", "")).replace("...", "")),
                                f"{who}: {x['verdict']} ({x.get('reason', '')})".replace(" ()", ""), who))
    group = list(range(len(entries)))

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i, (ti, wi, _, ai) in enumerate(entries):
        for j in range(i):
            tj, wj, _, aj = entries[j]
            if ai == aj and (ti, wi) != (tj, wj):   # one auditor's entries are distinct numbers by its own account
                continue
            same_text = _contains(tj, ti) or _contains(ti, tj)
            same_place = not wi or not wj or wi in wj or wj in wi
            if same_text and same_place:
                group[root(i)] = root(j)
    clusters: dict[int, list[int]] = {}
    for i in range(len(entries)):
        clusters.setdefault(root(i), []).append(i)
    for members in clusters.values():
        texts = [entries[i][0] for i in members]
        known = next((t for t in texts if t in by), None)   # the automatic count or the proposer already has it
        if known is not None:
            key = known
        else:
            text, where = max(((entries[i][0], entries[i][1]) for i in members), key=lambda tw: (len(tw[0]), len(tw[1])))
            key = f"{text} in {where}" if where else text
        for i in members:
            add(key, entries[i][2])
    ok = bool(auditors) and not errors
    return {"names": list(by), "count": len(by), "by": by, "audit": replies if ok else None,
            "auditors": [w for w, _ in auditors],
            "error": None if ok else ("no auditor" if not auditors else "; ".join(f"{w}: {e}" for w, e in errors.items()))}
