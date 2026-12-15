"""Stored pure forms (library/pure/<id>.json): judged again, and their test values brought to the current shape.

check_entry() judges one file against its spec and the ledger: the master tree is the spec's own (the same
fingerprint), every printed form reads back to it, and every test value is found again at its stated inputs: a proven
value inside its enclosure and to every digit, a computed one to its stated digits (nullius.testvalues). A file whose
test values have the shape before 0.20 is judged by the same rules, its values as what they are: the value at the
float64 number each printed input rounds to, compared to 12 digits.

refresh() gives a file new test values and changes nothing else in it.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
from fractions import Fraction
from pathlib import Path

from . import pure, testvalues
from .spec import Spec

NEW_FIELDS = ("test_values_version", "test_value_checks", "python_digits", "largest_error_at_test_values")
MEASURED = ("checks", "largest_error_at_test_points")       # measured at the test points: they move with them
FULL = 100                                                   # up to so many files, every test value is judged again
SAMPLE = 2                                                   # in a larger set, so many of each form


def forms(entry: dict) -> list[tuple[str, dict]]:
    """(name, pure form) for the definition (or statement) and every formula on record of a file."""
    out = [("exact definition", entry["exact_definition"])] if "exact_definition" in entry else []
    out += [("statement", entry["statement"])] if "statement" in entry else []
    seen: dict = {}
    for f in entry.get("formulas_on_record") or []:
        rec = f.get("record") or {}
        n = seen[rec.get("id")] = seen.get(rec.get("id"), 0) + 1
        out.append((f"formula {rec.get('id')}" + (f" ({str(rec.get('fingerprint'))[:12]})" if n > 1 else ""), f))
    return out


def recorded(entry: dict, ledger_dir) -> list[dict]:
    """The ledger's records behind the formulas a stored file shows, in its order."""
    from . import ledger as L
    if not entry.get("formulas_on_record"):
        return []
    by = {r["fingerprint"]: r for r in L.read(Path(ledger_dir), entry["id"]) if r.get("survived")}
    missing = [f["record"]["id"] for f in entry["formulas_on_record"] if f["record"]["fingerprint"] not in by]
    if missing:
        raise ValueError(f"no record in the ledger for {', '.join(missing)}")
    return [by[f["record"]["fingerprint"]] for f in entry["formulas_on_record"]]


def sample(entry_id: str, n: int, k: int = SAMPLE) -> list[int]:
    """k positions of n, the same for the same entry on every machine: the choice cannot be steered by a file."""
    import hashlib
    start = int.from_bytes(hashlib.sha256(entry_id.encode()).digest()[:4], "big")
    return sorted({(start + i * max(1, n // k)) % n for i in range(min(k, n))}) if n else []


def check_entry(entry: dict, spec: Spec, rows=None, seconds: float = testvalues.SECONDS) -> list[str]:
    """Every problem with one stored file. rows(form) -> the positions of the test values to judge (all if None)."""
    if not isinstance(entry, dict) or entry.get("id") != spec.id:
        return [f"the file is for {str(entry.get('id') if isinstance(entry, dict) else None)[:60]!r}, the spec for {spec.id!r}"]
    out = []
    if spec.kind != "formula":
        return out + _check_statement(entry, spec)
    master = entry.get("exact_definition")
    if not isinstance(master, dict):
        return ["it has no exact definition"]
    ex = spec.data["exact"]
    symbols = {k: v for k, v in pure.symbols_of(spec).items() if k != spec.data["target"]["name"]}     # as from_spec
    want = pure.build({"target": ex["target"], "inputs": ex["inputs"]} if spec.param else ex["expression"], symbols,
                      list(spec.constants), spec.param)["fingerprint"]
    if master.get("fingerprint") != want:
        out.append("the exact definition's fingerprint is not the spec's")
    for name, f in forms(entry):
        try:
            out += [f"{name}: {p}" for p in _reads_back(f)]
            of = None if name == "exact definition" else (lambda row: exact_at(spec, master["definition"], row["at"]))
            out += [f"{name}: {p}" for p in testvalues.check_values(f, rows(f) if rows else None, of, seconds)]
            if "largest_error_at_test_values" in f:
                got = float(max((testvalues.relative(testvalues.quantity(r["value"]), testvalues.quantity(r["exact"]))
                                 for r in f["test_values"]), default=0))
                said = float(f["largest_error_at_test_values"])
                if abs(got - said) > got * 1e-9 + 1e-28:
                    out.append(f"{name}: the largest error at the test values is {float(got):.6g}, not {float(said):.6g}")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            out.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
    return out


def _reads_back(f: dict) -> list[str]:
    """Every way a stored form is not one exact master with the forms printed from it. A form that says itself that one
    of its printed forms does not read back ("checks") has told the truth: that is not a problem with the file."""
    d = f["definition"]
    out = []
    told = {c.get("check", "").split(" ")[0] for c in f.get("checks") or [] if c.get("passed") is False}
    if pure.fingerprint(d, f["symbols"], f["constants"]) != f["fingerprint"]:
        out.append("its fingerprint is not the fingerprint of its own definition")
    parts = pure._parts(d)
    names = set(f["symbols"]) | set(f["constants"]) | ({d["parameter"]} if "parameter" in d and "target" in d else set())
    for k, t in parts.items():
        for label, src in (("text", lambda: f["text"][k]), ("LaTeX", lambda: pure.latex_read(f["latex"][k], names)),
                           ("MathML", lambda: pure.mathml_read(f["mathml"][k], names))):
            try:
                same = pure._tree_of(src(), names, internal=True)[0] == t
            except Exception:  # noqa: BLE001 - a form that cannot be read is not the same formula
                same = False
            if not same and label not in told:
                out.append(f"its {label} form ({k}) does not read back to its definition")
        if f["python"][k] != pure.python(t, sorted(pure._free(t))):
            out.append(f"its Python form ({k}) is not the one printed from its definition")
    return out


def _check_statement(entry: dict, spec: Spec) -> list[str]:
    """An entry of mathematics or statistics: every stored value that is digits is found again."""
    from . import exactlang as X
    f, out = entry["statement"], []
    trees = f["definition"]["parts"]
    for i, row in enumerate(f.get("test_values") or []):
        at = {k: testvalues.number(v) for k, v in row["at"].items()}
        for name, v in (row.get("values") or {}).items():
            expr = testvalues.expression(trees[name], f["symbols"], f["constants"])
            why = None
            try:
                if "exact" in v:
                    got = X.exact_or_none(expr, at)
                    why = None if got == Fraction(v["exact"]) else f"it is {got}, not {v['exact']}"
                elif "certainty" in v:
                    said = {"value": v["digits"], "digits": v["digits_known"],
                            **{k: v[k] for k in ("certainty", "lower", "upper") if k in v}}
                    why = testvalues.judge(said, trees[name], expr, at, f["constants"], None, 20)
            except (X.ExactError, ValueError, KeyError) as exc:
                why = f"{type(exc).__name__}: {str(exc)[:160]}"
            if why:
                out.append(f"test value {i + 1} ({name}): {why}")
    return out


def exact_at(spec: Spec, definition: dict, at: dict):
    """What testvalues.judge needs to find the exact definition's value at a formula-on-record's inputs."""
    xs = {i["name"]: testvalues.number(at[i["name"]]) for i in spec.inputs}
    tree, where, derived = pure.exact_at(spec, definition, xs)
    extra = {spec.param} if spec.param else set()
    expr = {k: testvalues.expression(t, pure.symbols_of(spec), spec.constants, extra) for k, t in derived.items()}
    return (tree, testvalues.expression(tree, pure.symbols_of(spec), spec.constants, extra), where, spec.constants,
            (derived, expr) if derived else None)


# ---------------------------------------------------------------------------------------------- many files
def _one(job):
    path, spec_path, k, seconds = job
    try:
        entry = json.loads(Path(path).read_text())
        spec = Spec.load(Path(spec_path))
        rows = None if k is None else (lambda f: sample(spec.id, len(f.get("test_values") or []), k))
        n = sum(len(f.get("test_values") or []) if rows is None else len(rows(f)) for _, f in forms(entry))
        return str(path), n, check_entry(entry, spec, rows, seconds)
    except Exception as exc:  # noqa: BLE001 - a file that cannot be judged does not pass
        return str(path), 0, [f"unreadable: {type(exc).__name__}: {str(exc)[:200]}"]


def check_files(paths, specs: dict, every: bool | None = None, seconds: float = 20.0, workers: int | None = None) -> dict:
    """Judge stored files. specs: id -> path of the spec. every: judge every test value; None: every one of up to FULL
    files, and a fixed SAMPLE of each form of a larger set (the rest of each file is judged in full either way)."""
    paths = [Path(p) for p in paths]
    k = None if every or (every is None and len(paths) <= FULL) else SAMPLE
    out, values, jobs = [], 0, []
    for p in paths:
        if p.stem not in specs:
            out.append(f"{p.name}: there is no spec {p.stem!r} in the library")
        else:
            jobs.append((str(p), str(specs[p.stem]), k, seconds))
    workers = min(workers or os.cpu_count() or 1, max(1, len(jobs)))
    if workers > 1 and len(jobs) > 4:
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_one, jobs))
    else:
        done = [_one(j) for j in jobs]
    for path, n, bad in done:
        values += n
        out += [f"{Path(path).name}: {b}" for b in bad]
    return {"files": len(paths), "values": values, "every": k is None, "problems": out}


# ---------------------------------------------------------------------------------------------- new test values
class WouldChange(ValueError):
    """Refreshing a file's test values would change something else in it."""


def refresh(old: dict, new: dict) -> dict:
    """The file `old` with the test values (and what is measured at them) of `new`, the same entry built again. Every
    other field stays exactly as it was, and must be what it would be if built now: WouldChange otherwise. The fields
    "checks" and "largest_error_at_test_points" of the old file were measured at its old test points: they stay as
    they are, and "test_value_checks" and "largest_error_at_test_values" hold what is measured at the new ones. A check
    that failed then may pass now (a difference that was rounding); one that passed must still pass."""
    def named(entry):
        return {f["record"]["fingerprint"] if "record" in f else name: f for name, f in forms(entry)}
    a, b = named(old), named(new)
    if set(a) != set(b):
        raise WouldChange("the formulas on record are not the same")
    for k in old:
        if k in ("exact_definition", "statement", "formulas_on_record") or (k == "all_checks_passed" and not old[k]):
            continue
        if old[k] != new.get(k):
            raise WouldChange(f"{k} would change")
    swapped = {}
    for name, f in a.items():
        g = b[name]
        for k in sorted(set(f) | set(g)):
            if k == "test_values" or k in NEW_FIELDS:
                continue
            x, y = f.get(k), g.get(k)
            if k == "checks":                                # the same checks, and none that passed fails now
                now = {c["check"]: c["passed"] for c in y or []}
                worse = [c["check"] for c in x or [] if c["check"] not in now or (c["passed"] and not now[c["check"]])]
                if worse:
                    raise WouldChange(f"{name}: no longer passes: {'; '.join(worse)}")
                continue
            elif k in MEASURED:
                continue
            elif k == "text" and any(c["check"].startswith("text ") and not c["passed"] for c in f.get("checks") or []):
                continue                                     # a text form that never read back: it says so, and it stays
            if x != y:
                raise WouldChange(f"{name}: {k} would change")
        out = {}
        for k, v in f.items():
            if k in NEW_FIELDS:
                continue
            out[k] = g["test_values"] if k == "test_values" else v
            if k == "test_values":
                out.update({n: g[n] for n in NEW_FIELDS if n in g})
        swapped[name] = out
    out = dict(old)
    for k in ("exact_definition", "statement"):
        if k in old:
            out[k] = swapped[k.replace("_", " ")]
    out["formulas_on_record"] = [swapped[f["record"]["fingerprint"]] for f in old.get("formulas_on_record") or []]
    return out


def dumps(entry: dict) -> str:
    """A file's text, as `nullius pure` writes it."""
    return json.dumps(entry, indent=1, ensure_ascii=False) + "\n"


def _refresh_one(job):
    path, spec_path, ledger_dir, out, seconds = job
    started = time.time()
    try:
        raw = Path(path).read_text()
        old = json.loads(raw)
        if dumps(old) != raw:
            raise WouldChange("the file is not laid out as `nullius pure` writes it")
        spec = Spec.load(Path(spec_path))
        new = refresh(old, pure.library_entry(spec, recorded(old, ledger_dir), seconds))
        part = Path(out).with_suffix(".part")
        part.write_text(dumps(new))
        os.replace(part, out)                                # whole or not at all: an interrupted run leaves no half file
        return old["id"], None, round(time.time() - started, 1)
    except Exception as exc:  # noqa: BLE001 - recorded; the file is not written
        return Path(path).stem, f"{type(exc).__name__}: {str(exc)[:300]}", round(time.time() - started, 1)


def refresh_library(ledger_dir, out_dir, workers: int | None = None, seconds: float = testvalues.SECONDS, only=None,
                    log=print) -> dict:
    """New test values for every stored pure form of a library, written to out_dir (the library itself is only read).
    A file already in out_dir is not made again, so an interrupted run goes on where it stopped."""
    ledger_dir, out_dir = Path(ledger_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {p.stem: p for p in (ledger_dir / "library" / "specs").glob("**/*.json")}
    jobs = [(str(p), str(specs[p.stem]), str(ledger_dir), str(out_dir / p.name), seconds)
            for p in sorted((ledger_dir / "library" / "pure").glob("*.json"))
            if p.stem in specs and (not only or p.stem in only) and not (out_dir / p.name).exists()]
    failed, done = [], 0
    with concurrent.futures.ProcessPoolExecutor(workers or os.cpu_count() or 1, max_tasks_per_child=8) as pool:
        for f in concurrent.futures.as_completed([pool.submit(_refresh_one, j) for j in jobs]):
            sid, why, took = f.result()
            done += why is None
            failed += [f"{sid}: {why}"] if why else []
            log(f"  {sid}: {'new test values' if why is None else 'FAILED: ' + why} ({took} s)")
    return {"written": done, "failed": failed}
