"""The shared ledger: one record per law judged, kept as append-only JSON Lines in a git repository.

  fingerprint(pack, candidate)   one identity for a law however it is written
  records(run_dir, ...)          verdicts of a run -> ledger records
  append(ledger_dir, records)    add records to ledger/<pack>/<first two hex digits>.jsonl
  rejudge(ledger_dir, base)      judge every submitted record again from scratch (what CI runs)

Nobody's word is taken, including the contributor's machine: a record is accepted only if judging the
law again, here, reproduces it. Records are data. Nothing in a record is ever executed: the expression
goes through the same safe parser as any proposal.

Fingerprint. Two expressions are the same law if they are the same function. Deciding that by rewriting
formulas is unreliable (is tanh(log(x)/2) the same as (x-1)/(x+1)?), so the fingerprint evaluates the
law instead: every declared quantity is given a fixed pseudo-random value derived from its name, the
expression is evaluated with 60 significant digits at several such points, and the results, rounded to
40 digits, are hashed. Equal functions always agree; unequal ones agree by accident with negligible
probability (polynomial identity testing). Fitted constants are matched by their declared units and the
fingerprint is the same under renaming or reordering them. It also covers the pack and the hashes of the
pack's data, so the same formula judged against different data is a different record.
What it does not do: recognise a reparametrisation (c versus 2c), or an identity between constants
(h versus 2 pi hbar). Those get different fingerprints and are simply recorded twice.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import sympy as sp

from . import lean
from .engine import Candidate, Model, Pack, judge_many
from .units import MPMATH, fmt, for_numbers, parse_unit

FORMAT = 1                 # version of the record format and of the fingerprint recipe
POINTS = 3                 # evaluation points per fingerprint
DIGITS, KEEP = 60, 40      # working precision and digits hashed
MAX_LINE = 64_000          # bytes per record
MAX_RECORDS = 500          # records per submission
# Compared when a record is re-judged; everything else (who, when, on what machine) is provenance.
JUDGED = ("fingerprint", "pack", "expression", "params", "verdict", "survived", "gates", "fitted", "bic",
          "certificate")
# Provenance is not re-judged, but it is shown on the ledger's pages and quoted to AI proposers, so it is checked:
# a length limit per field, and plain printable text only.
TEXT_LIMITS = {"reason": 2000, "rationale": 2000, "name": 200, "proposer": 200, "contributor": 200, "id": 200}
CLOCK_SKEW = timedelta(minutes=5)    # a record's time may be this far ahead of the re-judging machine's clock
_TAG = re.compile(r"</?[A-Za-z!?][^>]*>")                           # an HTML tag, comment or autolink
_MD_LINK = re.compile(r"\]\(\s*<?\s*([^)\s>]*)")                        # a markdown link or image: ](target
_MD_REF = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.M)                 # a markdown reference definition
_BAD_CATEGORIES = {"Cc", "Cf", "Co", "Cs", "Cn", "Zl", "Zp"}       # control, format (zero-width, bidi), private, ...


class LedgerError(Exception):
    pass


# ------------------------------------------------------------------ fingerprint
def _value(tag: str, k: int) -> mp.mpf:
    """A fixed number in (1, 2) for a name: the same on every machine, forever."""
    digest = hashlib.sha256(f"nullius-fingerprint-v{FORMAT}|{tag}|{k}".encode()).hexdigest()
    return 1 + mp.mpf(int(digest, 16)) / mp.mpf(16) ** 64


def data_hashes(pack: Pack) -> dict[str, str]:
    """sha256 of every data file behind a pack."""
    if hasattr(pack.load, "data_path"):                 # loaders made by packs._exact.load_csv name their own file
        path = Path(pack.load.data_path)
    else:
        mod = sys.modules[pack.load.__module__]
        path = Path(mod.data_path()) if hasattr(mod, "data_path") else Path(mod.DATA)
    if not path.exists():
        pack.load()  # downloads on first use (NIST levels)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}


def _canon_unit(text: str) -> str:
    return fmt(parse_unit(text or "1"))


def fingerprint(pack: Pack, cand: Candidate, model: Model | None = None) -> str:
    model = model or Model(pack, cand)
    known = sorted(model.syms)                                   # declared quantities and constants, by name
    groups: dict[str, list[str]] = {}
    for p in cand.params:
        groups.setdefault(_canon_unit(cand.params[p].get("unit", "1")), []).append(p)
    units = sorted(groups)
    args = [model.syms[n] for n in known] + [model.psyms[p] for u in units for p in groups[u]]
    orders = itertools.product(*(itertools.permutations(range(len(groups[u]))) for u in units))
    orders = list(itertools.islice(orders, 720))                 # at most 6 constants: 6! orderings
    with mp.workdps(DIGITS):
        try:
            fn = sp.lambdify(args, for_numbers(model.expr), modules=MPMATH)
        except Exception:
            fn = None
        best = None
        for order in orders:
            out = []
            for k in range(POINTS):
                vals = [_value(f"{pack.name}|{n}", k) for n in known]
                vals += [_value(f"param|{u}|{j}", k) for u, perm in zip(units, order) for j in perm]
                try:
                    z = mp.mpmathify(fn(*vals))
                    out.append(mp.nstr(mp.re(z), KEEP) + "," + mp.nstr(mp.im(z), KEEP)
                               if mp.isfinite(z) else "nonfinite")
                except Exception:
                    out.append("nonfinite")
            if best is None or out < best:
                best = out
    if best is None or all(o == "nonfinite" for o in best):      # cannot be evaluated: fall back to its text
        best = ["text", sp.srepr(model.expr)]
    payload = [FORMAT, pack.name, sorted(data_hashes(pack).items()),
               [[u, len(groups[u])] for u in units], best]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


# ---------------------------------------------------------------------- records
def versions(pack: Pack) -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        commit = None
    return {"nullius": metadata.version("nullius"), "nullius_commit": commit, "lean": lean.lean_version(),
            "kernel_sha256": hashlib.sha256(lean.KERNEL.encode()).hexdigest(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sympy": sp.__version__, "machine": f"{platform.system()} {platform.machine()}",
            "data": data_hashes(pack)}


def _strip(x):
    """A verdict without paths, Lean's wording and per-point residuals (what verify.compare also skips)."""
    from .verify import SKIP
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in SKIP}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def record(pack: Pack, verdict: dict, contributor: str, proposer: str, when: str | None = None,
           vers: dict | None = None) -> dict:
    cand = Candidate(verdict["id"], verdict["name"], verdict["expression"], verdict["params"],
                     verdict.get("rationale", ""))
    formal = verdict["gates"][0]["metrics"] if verdict["gates"] else {}
    proof = Path(formal.get("proof_file") or "")
    cert = None
    if formal.get("certificate") and proof.is_file():
        cert = {"theorem": formal["certificate"], "sha256": hashlib.sha256(proof.read_bytes()).hexdigest()}
    try:
        fp = fingerprint(pack, cand)
    except Exception:  # a proposal the parser rejects has no function to fingerprint: identify it by its text
        fp = hashlib.sha256(json.dumps([FORMAT, pack.name, "unreadable", cand.expression,
                                        sorted(map(str, cand.params))]).encode()).hexdigest()
    return {"format": FORMAT, "fingerprint": fp, "pack": pack.name, "id": cand.id, "name": cand.name,
            "expression": cand.expression, "params": cand.params, "rationale": cand.rationale,
            "verdict": "survived" if verdict["survived"] else verdict["killed_by"], "survived": verdict["survived"],
            "reason": verdict["reason"], "fitted": verdict["fitted"], "bic": verdict["bic"],
            "gates": _strip(verdict["gates"]), "certificate": cert, "versions": vers or versions(pack),
            **({"protocol": verdict["protocol"]} if verdict.get("protocol") else {}),
            "contributor": contributor, "proposer": proposer,
            "time": when or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def records(run_dir: Path, contributor: str, proposer: str) -> list[dict]:
    """Ledger records for every verdict of a run directory (the output of judge, loop or discover)."""
    from .packs import PACKS
    spec = json.loads((Path(run_dir) / "verdicts.json").read_text())
    pack = PACKS[spec["pack"]]
    vers = versions(pack)
    return [record(pack, v, contributor, proposer, vers=vers) for v in spec["verdicts"]]


def dumps(rec: dict) -> str:
    return json.dumps(json.loads(json.dumps(rec, default=float)), sort_keys=True, separators=(",", ":"))


def _parse_time(t) -> datetime | None:
    if not isinstance(t, str) or len(t) > 40:
        return None
    try:
        when = datetime.fromisoformat(t[:-1] + "+00:00" if t.endswith("Z") else t)
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


def free_text_problems(key: str, v, limit: int) -> list[str]:
    """Every way one piece of free text breaks the rules: not text, too long, characters that are not printable text
    (control, zero-width, bidirectional), an HTML tag, or a markdown link to anything but an https address."""
    if not isinstance(v, str):
        return [f"{key} must be text"]
    out = []
    if len(v) > limit:
        out.append(f"{key} is {len(v)} characters; the limit is {limit}")
    bad = sorted({f"U+{ord(c):04X}" for c in v if unicodedata.category(c) in _BAD_CATEGORIES})
    if bad:
        out.append(f"{key} contains characters that are not printable text ({', '.join(bad[:5])})")
    if _TAG.search(v):
        out.append(f"{key} contains an HTML tag")
    targets = _MD_LINK.findall(v) + _MD_REF.findall(v)
    if any(not t.lower().startswith("https://") for t in targets):
        out.append(f"{key} contains a markdown link to something other than an https address")
    return out


def text_problems(rec: dict, first: str | None = None, author: str | None = None,
                  now: datetime | None = None) -> list[str]:
    """Every way a record's free text breaks the rules: too long, not plain printable text (control, zero-width or
    bidirectional characters, HTML tags, markdown links to anything but https), a time that is not an ISO time with a
    time zone, lies in the future or before the ledger's first record (`first`), or a contributor who is not the
    author of the pull request (`author`, when known)."""
    out = []
    for key, limit in TEXT_LIMITS.items():
        if key not in rec or rec[key] is None:
            continue
        out += free_text_problems(key, rec[key], limit)
    when = _parse_time(rec.get("time"))
    if when is None:
        out.append(f"time {str(rec.get('time'))[:40]!r} is not an ISO time with a time zone")
    else:
        now = now or datetime.now(timezone.utc)
        if when > now + CLOCK_SKEW:
            out.append(f"time {rec['time']} is in the future")
        start = _parse_time(first) if first else None
        if start is not None and when < start:
            out.append(f"time {rec['time']} is before the ledger's first record ({first})")
    if author and (not isinstance(rec.get("contributor"), str)
                   or rec["contributor"].strip().lower() != author.strip().lower()):
        out.append(f"contributor {str(rec.get('contributor'))[:60]!r} is not the author of the pull request ({author})")
    return out


# ----------------------------------------------------------------------- ledger
def shard(ledger_dir: Path, rec: dict) -> Path:
    return Path(ledger_dir) / "ledger" / rec["pack"] / f"{rec['fingerprint'][:2]}.jsonl"


def read(ledger_dir: Path, pack: str | None = None) -> list[dict]:
    root = Path(ledger_dir) / "ledger"
    files = sorted((root / pack).glob("*.jsonl")) if pack else sorted(root.glob("*/*.jsonl"))
    return [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]


def known(ledger_dir: Path, pack: str) -> dict[str, list[dict]]:
    """fingerprint -> every record of that law in this pack."""
    out: dict[str, list[dict]] = {}
    for r in read(ledger_dir, pack):
        out.setdefault(r["fingerprint"], []).append(r)
    return out


def append(ledger_dir: Path, recs: list[dict]) -> list[Path]:
    """Append records (never edits or removes a line). Returns the files touched."""
    touched = []
    for rec in recs:
        line = dumps(rec)
        if len(line.encode()) > MAX_LINE:
            raise LedgerError(f"record {rec['id']} is larger than {MAX_LINE} bytes")
        path = shard(ledger_dir, rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.read_text() if path.exists() else ""
        if line in existing.splitlines():
            continue
        if existing and not existing.endswith("\n"):
            existing += "\n"
        path.write_text(existing + line + "\n")
        if path not in touched:
            touched.append(path)
    return touched


# ----------------------------------------------------------------------- rejudge
def _git(ledger_dir: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(ledger_dir), *args], capture_output=True, text=True)
    if proc.returncode:
        raise LedgerError(f"git {' '.join(args)}: {proc.stderr.strip()[:300]}")
    return proc.stdout


LIBRARY_SPECS = "library/specs/"
LIBRARY_CONNECTIONS = "library/connections.jsonl"
LIBRARY_PURE = "library/pure/"           # the pure forms `nullius pure` writes: the maintainers' files, judged all the same
LIBRARY_REVIEWS = "library/reviews/"     # contributed reviews, one append-only file per spec (nullius.contribute)
SPEC_PATH = re.compile(r"library/specs/([a-z0-9-]{3,60})/([a-z0-9-]{3,60})\.json")
PURE_PATH = re.compile(r"library/pure/([a-z0-9-]{3,60})\.json")
REGULAR = ("100644", "100755")       # git modes of an ordinary file; a link or a submodule is refused


def _git_bytes(ledger_dir: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(ledger_dir), *args], capture_output=True)
    if proc.returncode:
        raise LedgerError(f"git {' '.join(args)}: {proc.stderr.decode(errors='replace').strip()[:300]}")
    return proc.stdout


def _protected(path: str) -> bool:
    return (path.startswith(LIBRARY_SPECS) or path.startswith("ledger/") or path == LIBRARY_CONNECTIONS
            or path.startswith(LIBRARY_REVIEWS))


def _changes(ledger_dir: Path, base: str) -> list[tuple[str, str, str, list[str]]]:
    """(status letter, old mode, new mode, paths) for every file the change touches, renames detected."""
    out = []
    raw = _git(ledger_dir, "diff", "--raw", "-M", "--no-abbrev", "-z", base, "HEAD").split("\0")
    i = 0
    while i < len(raw) - 1:
        head = raw[i]
        if not head.startswith(":"):
            i += 1
            continue
        old_mode, new_mode, _, _, status = head[1:].split(" ")
        n = 2 if status[0] in "RC" else 1
        out.append((status[0], old_mode, new_mode, raw[i + 1:i + 1 + n]))
        i += 1 + n
    return out


def _spec_ids(ledger_dir: Path) -> dict[str, list[str]]:
    """id -> every library path that declares it."""
    ids: dict[str, list[str]] = {}
    for f in sorted((Path(ledger_dir) / LIBRARY_SPECS).glob("**/*.json")):
        try:
            sid = json.loads(f.read_text()).get("id")
        except (ValueError, AttributeError, OSError):
            continue
        ids.setdefault(str(sid), []).append(str(f.relative_to(ledger_dir)))
    return ids


def _spec_path_problems(path: str, data: dict) -> list[str]:
    """A spec lives at library/specs/<field>/<id>.json, its folder one of its fields and its file named by its id."""
    m = SPEC_PATH.fullmatch(path)
    if not m:
        return [f"a spec must be at {LIBRARY_SPECS}<field>/<id>.json with lower-case names (letters, digits, hyphens)"]
    out = []
    if m.group(2) != data.get("id"):
        out.append(f"the file is named {m.group(2)!r} but the spec's id is {str(data.get('id'))[:80]!r}")
    from .spec import folder_of
    if not isinstance(data.get("fields"), list) or m.group(1) not in [folder_of(str(f)) for f in data["fields"]]:
        out.append(f"the folder {m.group(1)!r} is not one of the spec's fields")
    return out


def check_library(ledger_dir: Path, base: str | None, trusted: bool = False, author: str | None = None) -> dict:
    """Formula-library changes: every added or changed spec must pass its six checks again, sit at
    library/specs/<field>/<id>.json, and have an id no other spec has; a submitted spec may not carry the maintainers'
    `_checked` block; every added connection that claims to hold must hold again at 50 digits.
    A submitted spec may credit its contributor ('contributor': the pull request's author, on a new spec only; a changed
    spec keeps the block it had). Without base: everything in the library."""
    from . import connect
    from .contribute import contributor_problems
    from .spec import Spec
    ledger_dir = Path(ledger_dir)
    if base:
        changed = [p for p in _git(ledger_dir, "diff", "--name-only", "--no-renames", "--diff-filter=AM", base, "HEAD")
                   .splitlines() if p.startswith(LIBRARY_SPECS) and p.endswith(".json")]
        new_lines = [raw[1:] for raw in _git(ledger_dir, "diff", "-U0", base, "HEAD", "--", LIBRARY_CONNECTIONS)
                     .splitlines() if raw.startswith("+") and not raw.startswith("+++")]
        added = set(_git(ledger_dir, "diff", "--name-only", "--no-renames", "--diff-filter=A", base, "HEAD").splitlines())
    else:
        added = set()
        changed = sorted(str(p.relative_to(ledger_dir)) for p in (ledger_dir / LIBRARY_SPECS).glob("**/*.json"))
        path = ledger_dir / LIBRARY_CONNECTIONS
        new_lines = path.read_text().splitlines() if path.exists() else []
    specs, conns, problems = [], [], []
    # One id, one formula: a second spec with an id already in the library (in a folder that sorts first) would
    # silently replace the published one wherever specs are loaded by id.
    for sid, paths in sorted(_spec_ids(ledger_dir).items()):
        if len(paths) > 1:
            problems.append(f"spec id {sid[:80]!r} is used by {len(paths)} specs ({', '.join(paths[:5])}); ids are unique")
    for p in changed:
        failed = []
        try:
            data = json.loads((ledger_dir / p).read_text())
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
            failed += _spec_path_problems(p, data)
            if base and not trusted and "_checked" in data:
                failed.append("a submitted spec may not carry a '_checked' block (only the maintainers' pipeline "
                              "writes it)")
            if base and not trusted:
                before = None
                if p not in added:
                    try:
                        before = json.loads(_git_bytes(ledger_dir, "show", f"{base}:{p}"))
                    except (LedgerError, ValueError):
                        before = None
                failed += contributor_problems(data, before if isinstance(before, dict) else None, author, p in added)
            r = Spec(data, ledger_dir / p).validate()
            failed += [c["check"] + (f" ({c['note']})" if c["check"].startswith("id, fields") else "")
                       for c in r["checks"] if not c["passed"]]
        except Exception as exc:  # noqa: BLE001 - an unreadable spec is refused
            failed.append(f"unreadable: {str(exc)[:200]}")
        specs.append({"path": p, "passed": not failed, "failed": failed})
        if failed:
            problems.append(f"{p}: fails {', '.join(failed)}")
    if sum(bool(x.strip()) for x in new_lines) > MAX_RECORDS:
        problems.append(f"more than {MAX_RECORDS} connections in one submission")
    for i, line in enumerate(new_lines, start=1):
        if not line.strip():
            continue
        if len(line.encode()) > MAX_LINE:
            problems.append(f"connection {i}: larger than {MAX_LINE} bytes")
            continue
        try:
            c = json.loads(line)
        except ValueError:
            problems.append(f"connection {i}: not JSON")
            continue
        bad = connection_problems(c)
        if bad:
            problems += [f"connection {i}: {b}" for b in bad]
            continue
        if c.get("verdict") == "holds":
            v = connect.verify(c, seed=f"{c.get('lhs')}|{c.get('rhs')}")
            ok = v["verdict"] == "holds"
            conns.append({"a": c.get("a"), "b": c.get("b"), "reproduced": ok})
            if not ok:
                problems.append(f"connection {i} ({c.get('a')} ~ {c.get('b')}) claims to hold but does not: "
                                f"{v.get('note') or v.get('largest_difference')}")
    return {"specs": specs, "connections": conns, "problems": problems}


CONNECTION_VERDICTS = {"holds", "fails", "unreadable", "trivial"}


def connection_problems(c) -> list[str]:
    """Every way one line of the connections file is malformed, whatever its verdict: not an object, ends that are
    not library ids, an unknown verdict, or any text in it (at any depth) that breaks the free-text rules."""
    from .spec import is_name
    if not isinstance(c, dict):
        return ["not a JSON object"]
    out = [f"{k} {str(c.get(k))[:60]!r} must be a library id" for k in ("a", "b") if not is_name(c.get(k))]
    if c.get("verdict") not in CONNECTION_VERDICTS:
        out.append(f"verdict {str(c.get('verdict'))[:40]!r} must be one of {sorted(CONNECTION_VERDICTS)}")

    def walk(x, where):
        if isinstance(x, str):
            out.extend(free_text_problems(where, x, 4000))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(str(k), f"{where} key")
                walk(v, f"{where}.{k}"[:80])
        elif isinstance(x, list):
            for j, v in enumerate(x):
                walk(v, f"{where}[{j}]"[:80])
    walk(c, "connection")
    return out


def check_pure_forms(ledger_dir: Path, base: str | None) -> dict:
    """The library's stored pure forms: the spec's own master tree, every printed form reading back to it, and every
    test value found again at its exact inputs, within what it states about itself: a proven value inside its
    enclosure and to every digit, a computed one to its stated digits (nullius.purecheck). With base: the files the
    change adds or edits, every value of up to purecheck.FULL of them; of a larger set, and without base, a fixed
    sample of the values of each form and everything else in full."""
    from . import purecheck
    ledger_dir = Path(ledger_dir)
    if base:
        paths = [ledger_dir / p[-1] for status, _, mode, p in _changes(ledger_dir, base)
                 if status in "AM" and mode in REGULAR and PURE_PATH.fullmatch(p[-1])]
    else:
        paths = sorted((ledger_dir / LIBRARY_PURE).glob("*.json"))
    specs = {f.stem: f for f in (ledger_dir / LIBRARY_SPECS).glob("**/*.json")}
    return purecheck.check_files(paths, specs)


def check_reviews(ledger_dir: Path, base: str | None, author: str | None = None) -> dict:
    """Contributed reviews (library/reviews/<spec id>.jsonl, format in nullius.contribute): every added line must be a
    well-formed review of a spec already in the library and unchanged by this change, by the pull request's author, at
    most one per reviewer per version of a spec, and every outcome it records must be what Nullius computes again. The
    append-only rule for these files is checked by submitted(). Without base: every review line in the library."""
    from .contribute import MAX_REVIEW_LINE, MAX_REVIEWS, REVIEW_PATH, check_review, tally
    ledger_dir = Path(ledger_dir)
    problems, rows, todo = [], [], []          # todo: (path, old lines, added lines)
    if base:
        for status, _, new_mode, paths in _changes(ledger_dir, base):
            path = paths[-1]
            if status not in "AM" or not REVIEW_PATH.fullmatch(path) or new_mode not in REGULAR:
                continue
            old = _git_bytes(ledger_dir, "show", f"{base}:{path}") if status == "M" else b""
            new = _git_bytes(ledger_dir, "show", f"HEAD:{path}")
            if not new.startswith(old):
                continue                          # refused by submitted(): existing lines changed
            try:
                added = new[len(old):].decode("utf-8")
            except UnicodeDecodeError:
                problems.append(f"{path}: the added lines are not UTF-8 text")
                continue
            todo.append((path, old.decode("utf-8", "replace").splitlines(), added.splitlines()))
    else:
        for f in sorted((ledger_dir / LIBRARY_REVIEWS).glob("*.jsonl")):
            todo.append((str(f.relative_to(ledger_dir)), [], f.read_text().splitlines()))
    if base and sum(len([x for x in a if x.strip()]) for _, _, a in todo) > MAX_REVIEWS:
        problems.append(f"more than {MAX_REVIEWS} reviews in one submission")
    ids = _spec_ids(ledger_dir)
    for path, old_lines, added in todo:
        sid = REVIEW_PATH.fullmatch(path).group(1)
        where = ids.get(sid) or []
        if len(where) != 1:
            problems.append(f"{path}: there is no spec {sid!r} in the library to review")
            continue
        spec_path = where[0]
        spec_now = (ledger_dir / spec_path).read_bytes()
        if base:
            try:
                spec_then = _git_bytes(ledger_dir, "show", f"{base}:{spec_path}")
            except LedgerError:
                problems.append(f"{path}: the spec {sid!r} is new in this change; a review is of a spec already in the "
                                "library")
                continue
            if spec_then != spec_now:
                problems.append(f"{path}: the spec {sid!r} changes in this same change; a review is of the spec as "
                                "it is in the library")
                continue
        seen = set()
        for ln in old_lines:
            try:
                o = json.loads(ln)
                seen.add((str(o.get("reviewer", "")).lower(), o.get("spec_sha256")))
            except (ValueError, AttributeError):
                pass
        for n, line in enumerate((x for x in added if x.strip()), start=1):
            w = f"{path} review {n}"
            if len(line.encode()) > MAX_REVIEW_LINE:
                problems.append(f"{w}: larger than {MAX_REVIEW_LINE} bytes")
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                problems.append(f"{w}: not JSON")
                continue
            if isinstance(rec, dict) and rec.get("spec") != sid:
                problems.append(f"{w}: a review of {str(rec.get('spec'))[:60]!r} filed under {sid!r}")
                continue
            bad, computed = check_review(rec, spec_now, author=author)
            if not bad:
                key = (rec["reviewer"].lower(), rec["spec_sha256"])
                if key in seen:
                    bad.append(f"{rec['reviewer']} has already reviewed this version of {sid!r}")
                seen.add(key)
            if bad:
                problems += [f"{w}: {b}" for b in bad]
                continue
            rows.append({"spec": sid, "reviewer": rec["reviewer"], "model": rec["model"], "verdict": rec["verdict"],
                         **tally(rec, computed)})
    return {"reviews": rows, "problems": problems}


def submitted(ledger_dir: Path, base: str, trusted: bool = False) -> tuple[list[dict], list[str]]:
    """Records added since `base`, and every way the change breaks the append-only rule: a submission may add
    records to the end of ledger/<pack>/*.jsonl, lines to the end of the connections file, and add or change specs;
    it may not delete or rename any of them, and every existing record stays byte for byte as it was. A trusted push
    (the maintainers') may also add and change pure forms: they are judged by check_pure_forms()."""
    problems, lines = [], []
    for status, _, new_mode, paths in _changes(ledger_dir, base):
        path = paths[-1]
        if status in "RC":
            what = "renames" if status == "R" else "copies"
            problems.append(f"{paths[0]} -> {paths[1]}: {what} are refused"
                            + ("; specs and ledger records are never moved" if any(map(_protected, paths)) else ""))
            continue
        if status == "D":
            problems.append(f"{path}: deleted; " + ("specs, connections, reviews and ledger records are never removed"
                                                    if _protected(path) else "a submission may only add data"))
            continue
        if status not in "AM" or new_mode not in REGULAR:
            problems.append(f"{path}: only ordinary files may be added or changed (git status {status}, mode {new_mode})")
            continue
        parts = Path(path).parts
        if path.startswith(LIBRARY_SPECS) and path.endswith(".json"):
            continue                                 # a library spec: checked by check_library()
        if trusted and PURE_PATH.fullmatch(path):
            continue                                 # a pure form: checked by check_pure_forms()
        from .contribute import REVIEW_PATH
        is_shard = len(parts) == 3 and parts[0] == "ledger" and path.endswith(".jsonl")
        is_review = REVIEW_PATH.fullmatch(path) is not None
        if not (is_shard or is_review or path == LIBRARY_CONNECTIONS):
            problems.append(f"{path}: a submission may only add records under ledger/<pack>/, specs under "
                            f"{LIBRARY_SPECS}, reviews to {LIBRARY_REVIEWS}<spec id>.jsonl and connections to "
                            f"{LIBRARY_CONNECTIONS}")
            continue
        old = _git_bytes(ledger_dir, "show", f"{base}:{path}") if status == "M" else b""
        new = _git_bytes(ledger_dir, "show", f"HEAD:{path}")
        if not new.startswith(old):
            kind = ("connections" if path == LIBRARY_CONNECTIONS else "a review file" if is_review else "the ledger")
            problems.append(f"{path}: existing line(s) changed or removed; {kind} is append-only (every existing "
                            "line must stay byte for byte as it was, and new lines go at the end)")
            continue
        if is_shard:
            try:
                added = new[len(old):].decode("utf-8")
            except UnicodeDecodeError:
                problems.append(f"{path}: the added lines are not UTF-8 text")
                continue
            lines += [(path, ln) for ln in added.splitlines() if ln.strip()]
    if problems:
        return [], problems
    recs = []
    for i, (path, line) in enumerate(lines, start=1):
        if len(line.encode()) > MAX_LINE:
            problems.append(f"record {i}: larger than {MAX_LINE} bytes")
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict) or not isinstance(rec.get("expression"), str):
                raise ValueError("not a record")
            if str(shard(Path(""), rec)) != path:
                problems.append(f"record {i}: filed in {path}, but its pack and fingerprint belong in "
                                f"{shard(Path(''), rec)}")
                continue
            recs.append(rec)
        except (ValueError, KeyError, TypeError) as exc:
            problems.append(f"record {i}: not a valid record ({exc})")
    if len(recs) > MAX_RECORDS:
        problems.append(f"{len(recs)} records in one submission; the limit is {MAX_RECORDS}")
    return recs, problems


def check(rec: dict, workdir: Path) -> list[str]:
    """Judge one record's law again from scratch; return every difference that matters."""
    from .packs import PACKS
    from .verify import compare
    if rec.get("format") != FORMAT:
        return [f"record format {rec.get('format')!r}, this referee writes format {FORMAT}"]
    if rec.get("pack") not in PACKS:
        return [f"unknown pack {rec.get('pack')!r}"]
    if not isinstance(rec.get("params"), dict):
        return ["params must be an object"]
    pack = PACKS[rec["pack"]]
    cand = Candidate(str(rec.get("id")), str(rec.get("name")), rec["expression"], rec["params"],
                     str(rec.get("rationale", "")))
    # How the law was proposed decides which rows may score it; that cannot be checked from here, so it is
    # taken from the record and applied.
    saw = bool((rec.get("protocol") or {}).get("proposer_saw_training_rows"))
    verdict = judge_many(pack, [cand], dict(pack.load(), seen_training=saw), workdir)[0]
    mine = record(pack, verdict, rec.get("contributor", ""), rec.get("proposer", ""), when=rec.get("time"))
    theirs = json.loads(json.dumps({k: rec.get(k) for k in JUDGED}))
    ours = json.loads(json.dumps({k: mine.get(k) for k in JUDGED}, default=float))
    return compare(theirs, ours)


def pull_request_author(given: str | None = None) -> str | None:
    """The author of the pull request being re-judged: given, or from the environment CI sets
    (NULLIUS_PR_AUTHOR, set by the ledger's workflow from the pull request, else GITHUB_ACTOR)."""
    return given or os.environ.get("NULLIUS_PR_AUTHOR") or os.environ.get("GITHUB_ACTOR") or None


def rejudge(ledger_dir: Path, base: str | None, workdir: Path, only: str | None = None,
            pr_author: str | None = None, trusted: bool = False) -> dict:
    """What CI runs on a submission. With `base`: the records added since that commit, plus the
    append-only rule, and each record's contributor must be the pull request's author when that is known
    (`pr_author`, or the environment: see pull_request_author). Without: every record in the ledger.
    Every record's free text (reason, rationale, name, ...) and time are checked either way (text_problems)."""
    ledger_dir = Path(ledger_dir)
    if base:
        recs, problems = submitted(ledger_dir, base, trusted)
        old = [json.loads(ln) for ln in _old_lines(ledger_dir, base)]
        author = None if trusted else pull_request_author(pr_author)
    else:
        recs, problems, old = read(ledger_dir), [], []
        author = None
    if only:                                             # one record: pack/id, e.g. hall-factor/R8
        pack_, _, id_ = only.partition("/")
        recs = [r for r in recs if r.get("pack") == pack_ and r.get("id") == id_]
        if not recs:
            raise LedgerError(f"no record {only} in the ledger")
    times = [r["time"] for r in old if _parse_time(r.get("time")) is not None]
    first = min(times, key=_parse_time) if times else None
    for rec in recs:
        problems += [f"record {str(rec.get('pack'))[:40]}/{str(rec.get('id'))[:40]}: {p}"
                     for p in text_problems(rec, first, author)]
    rows, seen = [], {}
    for r in old:
        seen.setdefault(r["fingerprint"], set()).add(r["verdict"])
    for i, rec in enumerate(recs):
        diffs = check(rec, Path(workdir) / f"r{i}")
        kind = "does not reproduce" if diffs else ("replication" if rec["fingerprint"] in seen else "new law")
        # The same law (same fingerprint) with a different verdict: both records reproduce, so the two ways
        # of writing the law are being computed differently. That is a fault in the referee, not in the law,
        # and it is flagged for a person to look at.
        conflict = not diffs and bool(seen.get(rec["fingerprint"], set()) - {rec["verdict"]})
        if not diffs:
            seen.setdefault(rec["fingerprint"], set()).add(rec["verdict"])
        rows.append({"id": rec.get("id"), "pack": rec.get("pack"), "expression": rec["expression"],
                     "verdict": rec.get("verdict"), "result": kind, "conflict": conflict, "differences": diffs[:8]})
    if base:
        _scrutinize_findings(ledger_dir, recs, rows, old, Path(workdir))
    lib = check_library(ledger_dir, base, trusted, author) if not only else {"specs": [], "connections": [], "problems": []}
    rev = check_reviews(ledger_dir, base, author) if not only else {"reviews": [], "problems": []}
    pure_ = check_pure_forms(ledger_dir, base) if not only else {"files": 0, "values": 0, "problems": []}
    problems = problems + lib["problems"] + rev["problems"] + [f"{LIBRARY_PURE}{p}" for p in pure_["problems"]]
    counts = {k: sum(r["result"] == k for r in rows) for k in ("new law", "replication", "does not reproduce")}
    counts["library specs"] = len(lib["specs"])
    counts["library connections"] = len(lib["connections"])
    counts["reviews"] = len(rev["reviews"])
    counts["pure forms"], counts["test values"] = pure_["files"], pure_["values"]
    counts["confirmed objections"] = sum(r["stands"] + r["contradicted"] for r in rev["reviews"])
    counts["verdict conflicts"] = sum(r["conflict"] for r in rows)
    counts["findings"] = sum(bool(r.get("finding")) for r in rows)
    counts["new formulas"] = sum(r.get("finding") == "new formula" for r in rows)
    counts["better fits"] = sum(r.get("finding") == "better fit" for r in rows)
    counts["findings that fail the extra checks"] = sum(r.get("finding") == "failed" for r in rows)
    return {"passed": not problems and all(r["result"] != "does not reproduce" for r in rows)
                      and not counts["findings that fail the extra checks"],
            "problems": problems, "records": rows, "counts": counts, "library": lib, "reviews": rev, "pure_forms": pure_}


def _scrutinize_findings(ledger_dir: Path, recs: list[dict], rows: list[dict], old: list[dict], workdir: Path):
    """A submitted law that reproduces, survives, and improves on the formula in use and the laws on record claims to
    be a result. Reproducing its verdict is not enough for that: it must also pass the extra checks
    (nullius.scrutiny), or the submission is not accepted. It is then labelled, by its tuned numbers
    (nullius.tuning): a 'new formula', or a 'better fit' (more tuned numbers, each earning its place), never more.
    Prior art is left to a person (see the summary)."""
    from .hunt import largest_error
    from .packs import PACKS
    from . import scrutiny, tuning
    meta = ledger_dir / "site" / "problems.json"
    problems = json.loads(meta.read_text()).get("problems", {}) if meta.exists() else {}
    in_use: dict[str, tuple[float, int]] = {}
    survivors: dict[str, list[tuple[float, int]]] = {}
    # The formula in use is what the ledger already holds (old). A submitted record is never the baseline it is
    # compared with: its id is the contributor's own text, so it could claim to be the formula in use.
    for r in old:
        e = largest_error(r.get("gates") or [])
        if e is not None and r.get("id") in problems.get(r.get("pack"), {}).get("in_use", []):
            k = tuning.count(r["expression"], r.get("params"))
            if r["pack"] not in in_use or e < in_use[r["pack"]][0]:
                in_use[r["pack"]] = (e, k)
    for r in old:
        e = largest_error(r.get("gates") or [])
        if r.get("survived") and e is not None:
            survivors.setdefault(r["pack"], []).append((e, tuning.count(r["expression"], r.get("params"))))
    for i, (rec, row) in enumerate(zip(recs, rows)):
        if row["result"] != "new law" or not rec.get("survived") or rec["pack"] not in in_use:
            continue
        e = largest_error(rec.get("gates") or [])
        if e is None:
            continue
        pack, k = rec["pack"], tuning.count(rec["expression"], rec.get("params"))
        iu_e, iu_k = in_use[pack]
        pre = tuning.classify(e, k, iu_e, iu_k, survivors.get(pack, []),
                              tuning.describe(rec["expression"], rec.get("params"), rec.get("fitted"), None, ""))
        if pre["label"] == "no improvement":
            continue
        cand = Candidate(str(rec.get("id")), str(rec.get("name")), rec["expression"], rec["params"])
        result = scrutiny.run(PACKS[pack], cand, rec["fingerprint"], workdir / f"f{i}")
        row["scrutiny"] = result["checks"]
        row["tuned_count"] = k
        if not result["passed"]:
            row["finding"] = "failed"
            row["differences"] = [f"{c['name']}: {c['detail']}" for c in result["checks"] if not c["passed"]]
            continue
        tuned = tuning.describe(rec["expression"], rec.get("params"), rec.get("fitted"), result.get("fitted_spread"),
                                "the problem's data range")
        cls = tuning.classify(e, k, iu_e, iu_k, survivors.get(pack, []), tuned)
        row["finding"], row["label_why"] = cls["label"], cls["why"]


def _old_lines(ledger_dir: Path, base: str) -> list[str]:
    out = []
    for path in _git(ledger_dir, "ls-tree", "-r", "--name-only", base).splitlines():
        if path.startswith("ledger/") and path.endswith(".jsonl"):
            out += [ln for ln in _git(ledger_dir, "show", f"{base}:{path}").splitlines() if ln.strip()]
    return out


def summary(result: dict) -> str:
    c = result["counts"]
    lines = [f"## Nullius re-judge: {'PASS' if result['passed'] else 'FAIL'}", "",
             f"{len(result['records'])} record(s): {c['new law']} new, {c['replication']} replication(s), "
             f"{c['does not reproduce']} that do not reproduce.", ""]
    if c.get("verdict conflicts"):
        lines += [f"**{c['verdict conflicts']} verdict conflict(s):** the same law, written differently, got a "
                  "different verdict. The records reproduce, so this is a fault in the referee to investigate.", ""]
    if c.get("findings"):
        lines += [f"**{c['findings']} law(s) improve on the formula in use.** Each was judged again on swapped and "
                  "resampled data and re-evaluated in 50-digit arithmetic, then labelled by its tuned numbers: "
                  f"{c.get('new formulas', 0)} new formula(s), {c.get('better fits', 0)} better fit(s) (more tuned "
                  f"numbers, each earning its place; a fit, never a discovery), "
                  f"{c['findings that fail the extra checks']} failed the extra checks. Before a new formula is shown "
                  "as literature-checked, a person must search the published literature (`nullius check-finding`).", ""]
    if c.get("library specs") or c.get("library connections"):
        lines += [f"Formula library: {c.get('library specs', 0)} spec(s) checked again (units, 30 vs 50 digits, limits, "
                  f"published values, anchoring), {c.get('library connections', 0)} connection(s) re-verified to 50 "
                  "digits.", ""]
    if c.get("pure forms"):
        lines += [f"Pure forms: {c['pure forms']} file(s) read back to their specs; {c['test values']} test value(s) found "
                  "again at their exact inputs" + ("" if result["pure_forms"].get("every") else " (a fixed sample of each form)")
                  + ".", ""]
    if c.get("reviews"):
        lines += [f"Reviews: {c['reviews']} contributed review(s), every test computed again; "
                  f"{c.get('confirmed objections', 0)} objection(s) confirmed by computation"
                  + (" (the spec does not give the reviewer's value or law: a maintainer should look at it)."
                     if c.get("confirmed objections") else "."), ""]
        for r in result.get("reviews", {}).get("reviews", []):
            lines.append(f"- review of `{r['spec']}` by {r['reviewer']} ({r['model']}): {r['verdict']}; checks confirmed "
                         f"{r['confirmed']} (and {r['confirmed_self_made']} from the spec's own definition, not "
                         f"counted), contradicted {r['contradicted']}; objections standing {r['stands']}, "
                         f"refuted {r['refuted']}")
        lines.append("")
    lines += [f"- **Not accepted:** {p}" for p in result["problems"]]
    if result["records"]:
        lines += ["| pack | law | verdict | result |", "|---|---|---|---|"]
        for r in result["records"]:
            why = f": {'; '.join(r['differences'][:3])}" if r["differences"] else ""
            flag = " (verdict conflict)" if r.get("conflict") else ""
            if r.get("finding"):
                flag += (" (failed the extra checks)" if r["finding"] == "failed" else
                         f" ({r['finding']}, {r.get('tuned_count', 0)} tuned number(s))")
            lines.append(f"| {r['pack']} | `{r['expression'][:80]}` | {r['verdict']} | {r['result']}{flag}{why} |")
    return "\n".join(lines)


# ------------------------------------------------------------------------ submit
def submit(run_dir: Path, ledger_dir: Path, contributor: str, proposer: str, open_pr: bool = False) -> dict:
    """Add a run's records to a clone of the ledger on a new branch and commit them.
    With open_pr, also push the branch and open a pull request (needs the `gh` CLI)."""
    ledger_dir = Path(ledger_dir)
    if _git(ledger_dir, "status", "--porcelain").strip():
        raise LedgerError(f"{ledger_dir} has uncommitted changes; commit or stash them first")
    recs = records(run_dir, contributor, proposer)
    if len(recs) > MAX_RECORDS:
        raise LedgerError(f"{len(recs)} records; submit at most {MAX_RECORDS} at a time")
    old = known(ledger_dir, recs[0]["pack"]) if recs else {}
    branch = "submit/" + "".join(ch if ch.isalnum() else "-" for ch in contributor)[:30] + time.strftime("-%Y%m%d-%H%M%S")
    _git(ledger_dir, "checkout", "-q", "-b", branch)
    touched = append(ledger_dir, recs)
    if not touched:
        _git(ledger_dir, "checkout", "-q", "-")
        _git(ledger_dir, "branch", "-q", "-D", branch)
        return {"branch": None, "records": 0, "new": 0, "replications": 0, "url": None}
    _git(ledger_dir, "add", "--", *[str(p.relative_to(ledger_dir)) for p in touched])
    new = len({r["fingerprint"] for r in recs} - set(old))
    msg = f"{recs[0]['pack']}: {len(recs)} record(s) from {contributor} ({new} new law(s))"
    _git(ledger_dir, "commit", "-q", "-m", msg)
    url = None
    if open_pr:
        try:
            _git(ledger_dir, "push", "-q", "-u", "origin", branch)
        except LedgerError as err:
            raise LedgerError(
                f"could not push {branch} to this clone's origin ({str(err)[:200]}). The records are committed on that "
                "branch. If this is a clone of the main ledger, you cannot push to it: make your own copy with "
                "`gh repo fork mark-hallam/nullius-ledger --clone`, run `nullius submit` against that folder, and the "
                "pull request will go to the main ledger.") from err
        proc = subprocess.run(["gh", "pr", "create", "--fill"], cwd=ledger_dir, capture_output=True, text=True)
        if proc.returncode:
            raise LedgerError(f"gh pr create: {proc.stderr.strip()[:300]}")
        url = proc.stdout.strip().splitlines()[-1]
    return {"branch": branch, "records": len(recs), "new": new,
            "replications": len({r["fingerprint"] for r in recs} & set(old)), "url": url}
