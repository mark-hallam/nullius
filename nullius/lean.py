"""Formal gate: transcribe candidate laws into Lean and let the Lean kernel
decide dimensional homogeneity.

Every verdict is a theorem. Each candidate is sent to Lean with BOTH statements,
`homogeneous lhs rhs = true` and `homogeneous lhs rhs = false`; exactly one must
be provable, and the one Lean proves is written out as a standalone certificate
that anyone can re-check with `lean <file>`. If Lean ever proved both, the kernel
would be inconsistent and Nullius stops.

Many candidates are checked in ONE Lean process (each in its own namespace),
and every result is cached by a hash of (Lean version, kernel, candidate), so
re-judging a law costs nothing. Set NULLIUS_NO_CACHE=1 to force re-checking.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import sympy as sp

from .units import func_name

KERNEL = (Path(__file__).parent / "NulliusKernel.lean").read_text()
KERNEL_THEOREMS = (Path(__file__).parent / "KernelTheorems.lean").read_text()
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
THEOREM = {True: "theorem homogeneous_law : homogeneous lhs rhs = true := by decide",
           False: "theorem not_homogeneous_law : homogeneous lhs rhs = false := by decide"}
NAME = {True: "homogeneous_law", False: "not_homogeneous_law"}
_FORMAT = "two-sided-v2"  # part of the cache key: bump when the shape of a check changes
_MSG = re.compile(r"^(.*?):(\d+):(\d+): (error|warning|info): ?(.*)$")
_AX = re.compile(r"^'(\w+)\.((?:not_)?homogeneous_law)' (depends on axioms: \[.*\]|does not depend on any axioms)")


def lean_binary() -> str | None:
    found = os.environ.get("LEAN_BIN") or shutil.which("lean")
    elan = Path.home() / ".elan" / "bin" / "lean"
    return found or (str(elan) if elan.exists() else None)


@lru_cache(maxsize=None)
def lean_version() -> str:
    b = lean_binary()
    return subprocess.run([b, "--version"], capture_output=True, text=True).stdout.strip() if b else ""


def cache_dir() -> Path:
    return Path(os.environ.get("NULLIUS_CACHE", Path.home() / ".cache" / "nullius")) / "lean"


def _q(r) -> str:
    r = sp.Rational(r)
    return f"(Q.mk ({r.p}) {r.q})"


def _dim(d) -> str:
    return "⟨" + ", ".join(_q(p) for p in d) + "⟩"


def to_lean(expr: sp.Expr, names: dict) -> str:
    if expr.is_Symbol:
        return names[expr]
    if expr.is_Number or expr.is_NumberSymbol:
        return ".num"
    if expr.is_Add or expr.is_Mul:
        op = ".add" if expr.is_Add else ".mul"
        terms = [to_lean(a, names) for a in expr.args]
        out = terms[-1]
        for t in reversed(terms[:-1]):
            out = f"({op} {t} {out})"
        return out
    if expr.is_Pow:
        base, ex = expr.args
        if ex.is_Rational:
            return f"(.pow {to_lean(base, names)} {_q(ex)})"
        return f"(.powe {to_lean(base, names)} {to_lean(ex, names)})"
    if isinstance(expr, sp.Abs):            # |x| = (x^2)^(1/2): the kernel has no absolute value and needs none
        return f"(.pow (.pow {to_lean(expr.args[0], names)} {_q(sp.Integer(2))}) {_q(sp.Rational(1, 2))})"
    if func_name(expr):
        return f'(.fn "{func_name(expr)}" {to_lean(expr.args[-1], names)})'
    raise ValueError(f"cannot transcribe {expr}")


def body(title: str, target, rhs: sp.Expr, decls: list) -> str:
    """Lean declarations for one candidate (no namespace, no theorem). decls: (Symbol, dim, description)."""
    names = {sym: f"q_{sym.name}" for sym, _, _ in decls}
    # A line comment: a block comment nests in Lean 4, so a '/-' in a candidate's name would leave it open and
    # comment out every later candidate in the batch. Whitespace (newlines too) is collapsed to one space.
    title = re.sub(r"\s+", " ", title)
    lines = [f"-- {title}", "-- Declared quantities. Dimension = exponents of (kg, m, s, A, K, mol, cd)."]
    for sym, d, desc in decls:
        lines.append(f'def {names[sym]} : Ex := .q "{sym.name}" {_dim(d)}  -- {re.sub(r"\s+", " ", desc)}')
    lines += [f"def lhs : Ex := {names[target]}", f"def rhs : Ex := {to_lean(rhs, names)}"]
    return "\n".join(lines)


def certificate(body_text: str, holds: bool | None) -> str:
    """A self-contained file proving the verdict (or, if Lean could not decide, showing the attempt).
    Re-check it from scratch with `lean <file>`: it compiles iff the theorem in it is true."""
    verdict = True if holds is None else holds
    return (f"{KERNEL}\nnamespace Candidate\n{body_text}\n{THEOREM[verdict]}\nend Candidate\n"
            f"#print axioms Candidate.{NAME[verdict]}\n")


def _key(body_text: str) -> str:
    return hashlib.sha256((_FORMAT + "\0" + lean_version() + "\0" + KERNEL + "\0" + body_text).encode()).hexdigest()


def _cached(p: Path):
    """A cached verdict, or None: a missing, unreadable or malformed entry is a miss (it is decided again)."""
    try:
        v = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if isinstance(v, list) and len(v) == 2 and v[0] in (True, False, None) and isinstance(v[1], str):
        return tuple(v)
    return None


def _store(p: Path, value) -> None:
    """Write a cache entry atomically (a unique temporary file, then a rename), so no reader sees half a file."""
    import tempfile
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.stem, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(value))
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def check_many(bodies: list[str], workdir: Path, timeout: float | None = None) -> list[tuple[bool | None, str]]:
    """Decide every body in one Lean process. Returns (holds, Lean output) per body: holds is True if Lean
    proved `homogeneous lhs rhs = true`, False if it proved `= false`, None if it could prove neither."""
    binary = lean_binary()
    if not binary:
        return [(None, "Lean binary not found (set LEAN_BIN or put lean on PATH)")] * len(bodies)
    use_cache = os.environ.get("NULLIUS_NO_CACHE") != "1"
    results: list = [None] * len(bodies)
    todo = []
    for i, b in enumerate(bodies):
        p = cache_dir() / f"{_key(b)}.json"
        hit = _cached(p) if use_cache else None
        if hit is not None:
            results[i] = hit
        else:
            todo.append(i)
    if not todo:
        return results
    lines = KERNEL.split("\n")
    ranges = {}
    for i in todo:
        ns = f"C{i:05d}"
        start = len(lines) + 1
        lines += [f"namespace {ns}"] + bodies[i].split("\n")
        at = {}
        for verdict in (True, False):  # one line each, so every Lean message maps to one statement
            lines.append(THEOREM[verdict])
            at[verdict] = len(lines)
        lines.append(f"end {ns}")
        ranges[ns] = (i, start, len(lines), at)
    lines += [f"#print axioms {ns}.{NAME[v]}" for ns in ranges for v in (True, False)]
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / "_batch.lean"
    path.write_text("\n".join(lines) + "\n")
    try:
        # every law makes exactly one statement fail on purpose, so lift Lean's default stop after 100 errors
        proc = subprocess.run([binary, "-DmaxErrors=0", str(path)], capture_output=True, text=True,
                              timeout=timeout or 60 + 2 * len(todo))
    except subprocess.TimeoutExpired:
        for i in todo:
            results[i] = (None, "Lean timed out")
        return results
    msgs, axioms = [], {}
    for line in (proc.stdout + proc.stderr).splitlines():
        m, a = _MSG.match(line), _AX.match(line)
        if a:
            axioms[(a.group(1), a.group(2))] = line.replace(a.group(1) + ".", "")
        elif m:
            msgs.append([int(m.group(2)), m.group(4), m.group(5)])
        elif msgs:
            msgs[-1][2] += "\n" + line
    for ns, (i, a, b, at) in ranges.items():
        errs = [(ln, text) for ln, kind, text in msgs if kind == "error" and a <= ln <= b]
        proved = {}
        for v in (True, False):
            ax = axioms.get((ns, NAME[v]), "")
            proved[v] = bool(ax) and "sorryAx" not in ax and not any(ln == at[v] for ln, _ in errs)
        if proved[True] and proved[False]:
            raise RuntimeError(f"Lean proved a law both homogeneous and not ({ns} in {path}): the kernel is "
                               "inconsistent, so no verdict can be trusted. Please report this.")
        other = [f"line {ln - a}: {text}" for ln, text in errs if ln not in at.values()]
        holds = None if other else (True if proved[True] else False if proved[False] else None)
        if holds is None and not any((ns, NAME[v]) in axioms for v in (True, False)):
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-1:] or ["no output"]
            out = f"Lean stopped before finishing this law (exit code {proc.returncode}): {tail[0][-300:]}"
        elif holds is None:
            out = "\n".join(other + [f"line {ln - a}: {text}" for ln, text in errs if ln in at.values()])
        else:  # the certificate's axioms, plus Lean's reason the opposite statement fails
            why = " ".join(" ".join(text for ln, text in errs if ln == at[not holds]).split())
            out = f"proved {NAME[holds]}; {axioms[(ns, NAME[holds])]}\nopposite statement refuted: {why}"
        results[i] = (holds, out.strip() or "Lean produced no verdict")
        if use_cache and (holds is not None or errs):  # never cache an unexplained failure (e.g. Lean crashed)
            _store(cache_dir() / f"{_key(bodies[i])}.json", results[i])
    return results


def check_file(path: Path, timeout: float = 120) -> tuple[bool, str]:
    """Run Lean on one standalone file in a fresh process: True iff it compiles with no error and no sorry."""
    proc = subprocess.run([lean_binary(), str(path)], capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0 and ": error" not in out and "sorryAx" not in out, out


def check_kernel_theorems(workdir: Path, timeout: float = 300) -> dict:
    """Prove the theorems about the kernel itself (KernelTheorems.lean) in a fresh Lean process, and
    report the axioms of EVERY declared theorem, so none can be skipped or quietly left unproved."""
    workdir.mkdir(parents=True, exist_ok=True)
    stated = re.findall(r"^theorem\s+(\S+)\s*(.*?):=", KERNEL_THEOREMS, re.M | re.S)
    body = "\n".join(ln for ln in KERNEL_THEOREMS.splitlines() if not ln.startswith("#print axioms"))
    path = workdir / "KernelTheorems_check.lean"
    path.write_text(KERNEL + "\n" + body + "\n" + "\n".join(f"#print axioms {n}" for n, _ in stated) + "\n")
    ok, out = check_file(path, timeout)
    used = {}
    for m in re.finditer(r"^'([\w.]+)' (?:depends on axioms: \[(.*?)\]|does not depend on any axioms)", out, re.M):
        used[m.group(1)] = {x.strip() for x in (m.group(2) or "").split(",") if x.strip()}
    theorems = [{"name": n, "statement": re.sub(r"\s+", " ", st).strip(), "proved": ok and n in used
                 and "sorryAx" not in used[n], "axioms": sorted(used.get(n, []))} for n, st in stated]
    clean = all(t["proved"] and set(t["axioms"]) <= STANDARD_AXIOMS for t in theorems)
    declared = len(re.findall(r"^theorem\s", KERNEL_THEOREMS, re.M))
    return {"passed": ok and clean and len(theorems) == declared > 0, "declared": declared, "theorems": theorems,
            "file": str(path), "lean_output": out[-2000:]}
