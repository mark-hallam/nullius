"""Has this law been found before? Checked in three layers, cheapest first.

  1. The shared ledger: the same law (same fingerprint, however it is written) already judged by anyone.
  2. The formula in use: the same law as a record the ledger lists as today's formula (site/problems.json).
  3. The published literature:
       a. a keyword search of two free, open indexes of papers (OpenAlex and arXiv), kept as a reading list;
       b. a reviewer AI that searches the web and reads, given the law, the problem and that reading list, and
          answers in a fixed form: found / partly known / not found, with the sources it read and what it could
          not read.

The answer is never "new". The strongest it says is "not found in the sources checked", with the sources listed,
and a person must still read them before anything is claimed in public. Only the problem's title and the law
itself are sent to the indexes; nothing about the person running Nullius is.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .engine import Candidate, Pack
from .quote import quoted

AGENT = "nullius (+https://github.com/mark-hallam/nullius)"
TIMEOUT = 30
HITS = 8
STOP = {"from", "with", "theory", "transport", "closed-form", "approximation", "the", "and", "for", "of"}

REVIEWER = ("You are a careful literature reviewer for physics and materials science. You are given a formula that an "
            "automated referee found to beat the formula in use for a problem. Your job is to find out whether this "
            "formula, or the idea behind it, is already published: in journals, arXiv, textbooks, theses or tables. "
            "Search the web, read the most relevant sources, and be sceptical: an approximation with the same form "
            "and the same limits counts as 'partly known' even if the constants differ. Reply with one JSON object "
            "only, with keys: status ('found', 'partly known' or 'not found'), summary (two sentences), sources (a "
            "list of objects with citation, url and relation: 'same formula', 'same idea' or 'related'), and "
            "not_checked (sources you could not read, such as paywalled papers).")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:       # nosec: fixed public hosts, read-only GET
        return r.read()


def openalex(query: str, n: int = HITS) -> list[dict]:
    q = urllib.parse.urlencode({"search": query, "per-page": n})
    data = json.loads(_get(f"https://api.openalex.org/works?{q}"))
    return [{"title": w.get("title") or "", "year": w.get("publication_year"), "url": w.get("doi") or w.get("id"),
             "index": "OpenAlex"} for w in data.get("results", [])]


def arxiv(query: str, n: int = HITS) -> list[dict]:
    terms = " AND ".join(f"all:{t}" for t in [w for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", query) if w.lower() not in STOP][:5])
    q = urllib.parse.urlencode({"search_query": terms, "max_results": n})
    root = ET.fromstring(_get(f"https://export.arxiv.org/api/query?{q}"))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    return [{"title": " ".join((e.findtext("a:title", "", ns) or "").split()),
             "year": int((e.findtext("a:published", "", ns) or "0000")[:4]) or None,
             "url": e.findtext("a:id", "", ns), "index": "arXiv"} for e in root.findall("a:entry", ns)]


def search(pack: Pack, extra: str = "") -> dict:
    """A reading list from the open indexes. A failed index is reported, not hidden."""
    queries = [pack.title, f"{pack.title} closed-form approximation {extra}".strip()]
    hits, failed = [], []
    for name, fn in (("OpenAlex", openalex), ("arXiv", arxiv)):
        for q in queries:
            try:
                hits += fn(q)
            except Exception as exc:
                failed.append(f"{name}: {str(exc)[:120]}")
    seen, unique = set(), []
    for h in hits:
        key = (h["title"] or "").lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(h)
    return {"queries": queries, "hits": unique, "failed": failed}


def in_ledger(pack: Pack, fingerprint: str, ledger_dir: Path | None) -> dict:
    """What the shared ledger already knows about this law, and whether it is the formula in use."""
    if ledger_dir is None:
        return {"checked": False}
    from . import ledger
    recs = ledger.known(Path(ledger_dir), pack.name).get(fingerprint, [])
    meta = Path(ledger_dir) / "site" / "problems.json"
    in_use = set()
    if meta.exists():
        in_use = set(json.loads(meta.read_text()).get("problems", {}).get(pack.name, {}).get("in_use", []))
    return {"checked": True, "records": len(recs),
            "first_by": min(recs, key=lambda r: r["time"])["contributor"] if recs else None,
            "is_formula_in_use": any(r["id"] in in_use for r in recs)}


def review_prompt(pack: Pack, cand: Candidate, error: float | None, reading: dict) -> str:
    lines = ["Problem:", quoted("problem", f"{pack.title}. {pack.question}"), "",
             f"Formula (Python/SymPy syntax, {pack.target.name} = ...):", quoted("formula", cand.expression)]
    if cand.params:
        lines += ["Fitted constants:", quoted("fitted constants", ", ".join(
            f"{p} [{s.get('unit', '1') if isinstance(s, dict) else '1'}]" for p, s in cand.params.items()))]
    if error is not None:
        lines.append(f"Largest relative error on the referee's exact test grid: {error:.3g}")
    lines += ["", "Quantities:", quoted("quantities", "; ".join(f"{s.name} [{s.unit}]: {s.meaning}"
                                                                for s in pack.inputs + pack.constants))]
    if reading.get("hits"):
        lines += ["", "A keyword search of open paper indexes returned these; start with them, then search further:"]
        lines.append(quoted("search results", "\n".join(f"- {h['title']} ({h['year']}) {h['url']}"
                                                          for h in reading["hits"][:20])))
    lines += ["", "Is this formula, or its idea, already published? Reply with the JSON object only."]
    return "\n".join(lines)


def parse_review(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the reviewer's reply")
    out = json.loads(m.group(0))
    status = str(out.get("status", "")).strip().lower()
    if status not in ("found", "partly known", "not found"):
        raise ValueError(f"reviewer status {status!r} is not one of found / partly known / not found")
    return {"status": status, "summary": str(out.get("summary", "")),
            "sources": [s for s in out.get("sources", []) if isinstance(s, dict)],
            "not_checked": [str(s) for s in out.get("not_checked", [])]}


def check(pack: Pack, cand: Candidate, fingerprint: str, ledger_dir: Path | None = None, error: float | None = None,
          reviewer=None, do_search: bool = True) -> dict:
    """Every layer that is available. `reviewer` is a proposer backend: (system, prompt, round_no) -> text."""
    led = in_ledger(pack, fingerprint, ledger_dir)
    reading = search(pack) if do_search else {"queries": [], "hits": [], "failed": ["search not run"]}
    review = None
    if reviewer is not None:
        try:
            review = parse_review(reviewer(REVIEWER, review_prompt(pack, cand, error, reading), 0))
        except Exception as exc:
            review = {"status": "review failed", "summary": str(exc)[:300], "sources": [], "not_checked": []}
    if led.get("is_formula_in_use"):
        status = "the formula in use"
    elif led.get("records"):
        status = "already in the shared ledger"
    elif review and review["status"] in ("found", "partly known"):
        status = f"{review['status']} in the literature"
    elif review and review["status"] == "not found":
        status = "not found in the sources checked"
    elif review:
        status = "literature not reviewed (the reviewer failed)"
    else:
        status = "literature not reviewed"
    return {"status": status, "ledger": led, "reading_list": reading, "review": review,
            "note": "Never a claim to be first: a person must read the sources before anything is said in public."}
