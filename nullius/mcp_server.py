"""MCP server: use Nullius from Claude Desktop or Claude Code, on your own
Claude subscription. Claude is the proposer; these tools are the referee.

  Claude Code:     claude mcp add nullius -- nullius-mcp
  Claude Desktop:  add {"nullius": {"command": "nullius-mcp"}} under "mcpServers"
                   in claude_desktop_config.json

Ledgers are kept per session under $NULLIUS_RUNS (default ~/nullius-runs).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

try:  # MCP Python SDK v2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # v1
    from mcp.server.fastmcp import FastMCP as _Server

from . import calibrate as _calibrate
from . import mutate as _mutate
from . import report as _report
from .engine import Candidate, judge_many, write_ledger
from .packs import PACKS
from .proposer import pack_brief as _brief

INSTRUCTIONS = (
    "You are the proposer; this server is the referee. Call list_packs, then pack_brief for a problem. "
    "Propose candidate laws and send them with judge_laws. Each law is checked by the Lean kernel "
    "(dimensions), real measurements and first-principles simulation; the first failure kills it and the "
    "reason comes back. Read the kill reasons, then propose again. Fewer fitted constants rank higher.")

server = _Server(name="nullius", instructions=INSTRUCTIONS)


def _runs() -> Path:
    return Path(os.environ.get("NULLIUS_RUNS", Path.home() / "nullius-runs"))


def _session_dir(pack: str, session: str) -> Path:
    _pack(pack)                                   # a known pack name only: never a path from the client
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in session)[:60] or "default"
    return _runs() / pack / safe


def _pack(name: str):
    if name not in PACKS:
        raise ValueError(f"unknown pack {name!r}; choose from {sorted(PACKS)}")
    return PACKS[name]


def _short(v: dict) -> dict:
    return {"id": v["id"], "expression": v["expression"], "survived": v["survived"], "killed_by": v["killed_by"],
            "reason": v["reason"], "fitted": v["fitted"]}


@server.tool()
def list_packs() -> list[dict]:
    """List the problem packs the referee can judge laws for."""
    return [{"name": p.name, "title": p.title, "question": p.question} for p in PACKS.values()]


@server.tool()
def pack_brief(pack: str) -> str:
    """Everything a proposer needs for one pack: the question, quantities and units, data ranges,
    constants, the three gates and the expression syntax."""
    p = _pack(pack)
    return "\n".join(_brief(p, p.load()))


@server.tool()
def judge_laws(pack: str, laws: list[dict], session: str = "default") -> dict:
    """Judge candidate laws. Each law: {"name": str, "expression": str (right-hand side only),
    "params": {name: {"unit": SI unit string, "guess": number}} (optional), "rationale": str (optional)}.
    Verdicts are appended to the session's ledger and returned with kill reasons."""
    p = _pack(pack)
    out = _session_dir(pack, session)
    ledger = out / "verdicts.json"
    history = json.loads(ledger.read_text())["verdicts"] if ledger.exists() else []
    start = len(history)
    cands = []
    for j, law in enumerate(laws[:50]):
        c = Candidate.from_dict(law if isinstance(law, dict) else {"expression": str(law)}, f"L{start + j + 1}")
        c.id = f"L{start + j + 1}"
        cands.append(c)
    verdicts = judge_many(p, cands, p.load(), out)
    history += verdicts
    write_ledger(p, history, out)
    surv = [v for v in history if v["survived"]]
    best = min(surv, key=lambda v: v["bic"] if v["bic"] is not None else 1e99) if surv else None
    return {"verdicts": [_short(v) for v in verdicts],
            "best_survivor_so_far": _short(best) if best else None,
            "ledger": str(ledger), "laws_judged_in_session": len(history)}


@server.tool()
def session_ledger(pack: str, session: str = "default") -> list[dict]:
    """All verdicts so far in a session, oldest first."""
    ledger = _session_dir(pack, session) / "verdicts.json"
    return [_short(v) for v in json.loads(ledger.read_text())["verdicts"]] if ledger.exists() else []


@server.tool()
def html_report(pack: str, session: str = "default") -> str:
    """Write an HTML report of a session's verdicts and return its path."""
    return str(_report.write(_session_dir(pack, session)))


@server.tool()
def mutation_test(pack: str, n: int = 40, seed: int = 0, expression: str | None = None) -> dict:
    """Measure the referee's power: corrupt a known-good law n ways and report which gate kills each."""
    r = _mutate.run(_pack(pack), n=min(n, 300), seed=seed, expression=expression,
                    outdir=_session_dir(pack, f"mutants-{seed}"))
    return {k: v for k, v in r.items() if k != "verdicts"}


@server.tool()
def calibration(pack: str, n: int = 60, seed: int = 0) -> dict:
    """Monte Carlo check of the data gate: false-kill rate of the true law and kill rate by error size."""
    return _calibrate.run(_pack(pack), n=min(n, 500), seed=seed)


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
