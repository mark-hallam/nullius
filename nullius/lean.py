"""Formal gate: transcribe candidate laws into Lean and let the Lean kernel
decide dimensional homogeneity.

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

from .units import FUNCS

KERNEL = (Path(__file__).parent / "NulliusKernel.lean").read_text()
_MSG = re.compile(r"^(.*?):(\d+):(\d+): (error|warning|info): ?(.*)$")
_AX = re.compile(r"^'(\w+)\.homogeneous_law' (depends on axioms: \[.*\]|does not depend on any axioms)")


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
    if isinstance(expr, sp.Function) and expr.func.__name__ in FUNCS and len(expr.args) == 1:
        return f'(.fn "{expr.func.__name__}" {to_lean(expr.args[0], names)})'
    raise ValueError(f"cannot transcribe {expr}")


def body(title: str, target, rhs: sp.Expr, decls: list, expected: bool = True) -> str:
    """Lean declarations for one candidate (no namespace). decls: (Symbol, dim, description)."""
    names = {sym: f"q_{sym.name}" for sym, _, _ in decls}
    title = re.sub(r"\s+", " ", title).replace("-/", "- /")
    lines = [f"/- {title} -/", "-- Declared quantities. Dimension = exponents of (kg, m, s, A, K, mol, cd)."]
    for sym, d, desc in decls:
        lines.append(f'def {names[sym]} : Ex := .q "{sym.name}" {_dim(d)}  -- {re.sub(r"\s+", " ", desc)}')
    lines += [f"def lhs : Ex := {names[target]}", f"def rhs : Ex := {to_lean(rhs, names)}",
              f"theorem homogeneous_law : homogeneous lhs rhs = {str(expected).lower()} := by decide"]
    return "\n".join(lines)


def standalone(body_text: str) -> str:
    """A self-contained file that re-checks one verdict: `lean <file>`."""
    return f"{KERNEL}\nnamespace Candidate\n{body_text}\nend Candidate\n#print axioms Candidate.homogeneous_law\n"


def _key(body_text: str) -> str:
    return hashlib.sha256((lean_version() + "\0" + KERNEL + "\0" + body_text).encode()).hexdigest()


def check_many(bodies: list[str], workdir: Path, timeout: float | None = None) -> list[tuple[bool, str]]:
    """Check every body; returns (passed, Lean output) per body. One Lean process for all cache misses."""
    binary = lean_binary()
    if not binary:
        return [(False, "Lean binary not found (set LEAN_BIN or put lean on PATH)")] * len(bodies)
    use_cache = os.environ.get("NULLIUS_NO_CACHE") != "1"
    results: list = [None] * len(bodies)
    todo = []
    for i, b in enumerate(bodies):
        p = cache_dir() / f"{_key(b)}.json"
        if use_cache and p.exists():
            results[i] = tuple(json.loads(p.read_text()))
        else:
            todo.append(i)
    if not todo:
        return results
    lines = KERNEL.split("\n")
    ranges = {}
    for i in todo:
        ns = f"C{i:05d}"
        start = len(lines) + 1
        lines += [f"namespace {ns}"] + bodies[i].split("\n") + [f"end {ns}"]
        ranges[ns] = (i, start, len(lines))
    lines += [f"#print axioms {ns}.homogeneous_law" for ns in ranges]
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / "_batch.lean"
    path.write_text("\n".join(lines) + "\n")
    try:
        proc = subprocess.run([binary, str(path)], capture_output=True, text=True,
                              timeout=timeout or 60 + 2 * len(todo))
    except subprocess.TimeoutExpired:
        for i in todo:
            results[i] = (False, "Lean timed out")
        return results
    msgs, axioms = [], {}
    for line in (proc.stdout + proc.stderr).splitlines():
        m, a = _MSG.match(line), _AX.match(line)
        if a:
            axioms[a.group(1)] = line
        elif m:
            msgs.append([int(m.group(2)), m.group(4), m.group(5)])
        elif msgs:
            msgs[-1][2] += "\n" + line
    for ns, (i, a, b) in ranges.items():
        errs = [f"line {ln - a}: {text}" for ln, kind, text in msgs if kind == "error" and a <= ln <= b]
        ax = axioms.get(ns, "")
        ok = not errs and bool(ax) and "sorryAx" not in ax
        results[i] = (ok, "\n".join(errs + [ax.replace(ns + ".", "")]).strip())
        if use_cache and (ok or errs):  # never cache an unexplained failure (e.g. Lean crashed)
            cache_dir().mkdir(parents=True, exist_ok=True)
            (cache_dir() / f"{_key(bodies[i])}.json").write_text(json.dumps(results[i]))
    return results


def check_file(path: Path, timeout: float = 120) -> tuple[bool, str]:
    """Run Lean on one standalone file (used to re-check a single verdict)."""
    proc = subprocess.run([lean_binary(), str(path)], capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0 and "error" not in out and "sorryAx" not in out, out
