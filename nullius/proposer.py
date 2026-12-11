"""Closed loop: Claude proposes candidate laws, the referee judges them, and the
verdicts (with kill reasons) go back to Claude for the next round.

Proposer backends (pick with --proposer):
  claude-cli  your Claude Code CLI (`claude -p`): runs on your Claude subscription, no API key
  api         Anthropic API (needs ANTHROPIC_API_KEY)
  file        writes each round's prompt to a file; paste it into any Claude (desktop, web,
              phone), save the JSON reply next to it, re-run: the loop resumes where it stopped
For Claude Desktop / Claude Code as the proposer, use the MCP server instead (nullius-mcp).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .engine import Candidate, Pack, judge_many, write_ledger
from .quote import quoted

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM = ("You are a theoretical physicist proposing candidate laws to an automated referee. "
          "The referee kills any law that is not dimensionally homogeneous (checked by the Lean kernel), "
          "that disagrees with real measurements, or that disagrees with first-principles simulation. "
          "Propose laws that could survive, and learn from every kill reason you are shown. "
          "Do not use tools. Reply with a JSON array only.")


class NeedProposals(Exception):
    """File backend: a prompt was written and the loop is waiting for a reply file."""

    def __init__(self, prompt_path: Path, reply_path: Path):
        super().__init__(f"waiting for {reply_path}")
        self.prompt_path, self.reply_path = prompt_path, reply_path


class AnthropicBackend:
    def __init__(self, model: str | None = None, client=None):
        self.model, self.client = model or DEFAULT_MODEL, client

    def __call__(self, system: str, prompt: str, round_no: int) -> str:
        if self.client is None:
            import anthropic  # needs ANTHROPIC_API_KEY
            self.client = anthropic.Anthropic()
        reply = self.client.messages.create(model=self.model, max_tokens=4000, system=system,
                                            messages=[{"role": "user", "content": prompt}])
        return "".join(getattr(b, "text", "") for b in reply.content)


class ClaudeCLIBackend:
    """Runs `claude -p` (Claude Code), billed to whatever account that CLI is signed in to.

    It runs with nothing it does not need: no built-in tools unless named in `tools` (the prior-art reviewer names
    WebSearch and WebFetch), no MCP servers, permission mode dontAsk (anything not allowed up front is refused, never
    asked), standard input closed, in an empty temporary folder, so a prompt carrying someone else's text cannot make
    it read, write or run anything on this machine."""

    def __init__(self, model: str | None = None, binary: str | None = None, timeout: float = 900,
                 tools: list[str] | None = None):
        self.model, self.timeout, self.tools = model, timeout, tools or []
        self.binary = binary or os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"

    def command(self, system: str, prompt: str) -> list[str]:
        cmd = [self.binary, "-p", prompt, "--output-format", "json", "--append-system-prompt", system,
               "--tools", ",".join(self.tools), "--permission-mode", "dontAsk",
               "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}']
        if self.tools:                     # e.g. the prior-art reviewer may search and read the web, nothing else
            cmd += ["--allowedTools", ",".join(self.tools)]
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    def __call__(self, system: str, prompt: str, round_no: int) -> str:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(self.command(system, prompt), capture_output=True, text=True, timeout=self.timeout,
                                  cwd=tmp, stdin=subprocess.DEVNULL)
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude CLI gave no JSON (exit {proc.returncode}): {proc.stderr[-500:]}") from None
        if out.get("is_error") or "result" not in out:
            raise RuntimeError(f"claude CLI error: {out.get('terminal_reason', '')}: {out.get('result') or out}"[:600])
        return out["result"]


class CodexCLIBackend:
    """Runs `codex exec` (OpenAI's Codex CLI) read-only, billed to whatever account that CLI is signed in to.
    Used for the tuned-number audit, so the auditor is from a different maker than the proposer."""

    def __init__(self, model: str | None = None, binary: str | None = None, timeout: float = 900):
        self.model, self.timeout = model, timeout
        self.binary = binary or os.environ.get("CODEX_BIN") or shutil.which("codex") or "codex"

    def __call__(self, system: str, prompt: str, round_no: int) -> str:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "reply.txt"
            cmd = [self.binary, "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", tmp,
                   "-o", str(out)]
            if self.model:
                cmd += ["-m", self.model]
            proc = subprocess.run(cmd + [f"{system}\n\n{prompt}"], capture_output=True, text=True,
                                  timeout=self.timeout, stdin=subprocess.DEVNULL)
            if proc.returncode != 0 or not out.exists():
                err = [l for l in proc.stderr.splitlines() if "ERROR" in l or "error" in l.lower()]
                raise RuntimeError(f"codex CLI error (exit {proc.returncode}): {' '.join(err)[-500:]}")
            return out.read_text()


class CursorCLIBackend:
    """Runs Cursor's agent command line (cursor-agent) with a chosen model, for example Grok (xAI): a third AI maker
    for reviews and audits."""

    def __init__(self, model: str | None = None, binary: str | None = None, timeout: float = 1800):
        self.model, self.timeout = model or "grok-4.7-medium", timeout
        self.binary = binary or os.environ.get("CURSOR_AGENT_BIN") or shutil.which("cursor-agent") or \
            os.path.expanduser("~/.local/bin/cursor-agent")

    def command(self, system: str, prompt: str, workspace: str) -> list[str]:
        # Read-only ask mode in Cursor's sandbox, nothing approved up front (no --force); --trust only spares the
        # prompt to trust the workspace, which is an empty temporary folder.
        return [self.binary, "-p", "--trust", "--mode", "ask", "--sandbox", "enabled", "--model", self.model,
                "--output-format", "text", "--workspace", workspace, f"{system}\n\n{prompt}"]

    def __call__(self, system: str, prompt: str, round_no: int) -> str:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(self.command(system, prompt, tmp), capture_output=True, text=True, cwd=tmp,
                                  timeout=self.timeout, stdin=subprocess.DEVNULL)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"cursor-agent error (exit {proc.returncode}): {proc.stderr[-400:]}")
        return proc.stdout


class AntigravityCLIBackend:
    """Runs Google's Antigravity command line (agy) with a chosen model, for example Gemini 4 Neon: Google as a
    further AI maker for reviews and audits. Uses the person's own Antigravity sign-in (their plan), never an API key."""

    def __init__(self, model: str | None = None, binary: str | None = None, timeout: float = 1800):
        self.model, self.timeout = model or "gemini-4-neon-high", timeout
        self.binary = binary or os.environ.get("AGY_BIN") or shutil.which("agy") or os.path.expanduser("~/.local/bin/agy")

    def command(self, system: str, prompt: str) -> list[str]:
        # In agy's sandbox, run from an empty temporary folder; no permission is pre-approved (never
        # --dangerously-skip-permissions).
        return [self.binary, "--sandbox", "--model", self.model, "--print-timeout", f"{int(self.timeout)}s",
                "-p", f"{system}\n\n{prompt}"]

    def __call__(self, system: str, prompt: str, round_no: int) -> str:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(self.command(system, prompt), capture_output=True, text=True, cwd=tmp,
                                  timeout=self.timeout + 60, stdin=subprocess.DEVNULL)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"agy error (exit {proc.returncode}): {proc.stderr[-400:]}")
        return proc.stdout


class FileBackend:
    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def __call__(self, system: str, prompt: str, round_no: int) -> str:
        reply = self.dir / f"round-{round_no}.json"
        if reply.exists():
            return reply.read_text()
        self.dir.mkdir(parents=True, exist_ok=True)
        ask = self.dir / f"round-{round_no}.prompt.md"
        ask.write_text(f"{system}\n\n{prompt}\n")
        raise NeedProposals(ask, reply)


def make_backend(kind: str, model: str | None, outdir: Path, tools: list[str] | None = None):
    if kind == "claude-cli":
        return ClaudeCLIBackend(model, tools=tools)
    if kind == "api":
        return AnthropicBackend(model)
    if kind == "codex-cli":
        return CodexCLIBackend(model)
    if kind == "cursor-cli":
        return CursorCLIBackend(model)
    if kind in ("agy-cli", "antigravity-cli"):
        return AntigravityCLIBackend(model)
    if kind == "file":
        return FileBackend(outdir)
    raise ValueError(f"unknown proposer {kind!r}")


def pack_brief(pack: Pack, D: dict) -> list[str]:
    # The quantities' meanings come from the problem's spec, which a contributor may have written: quoted as data.
    qs = [f"Target quantity: {pack.target.name} [{pack.target.unit}] - {pack.target.meaning}", "",
          "Input quantities (with the range covered by the measured data):"]
    for s in pack.inputs:
        if s.name in D["X"]:
            v = D["X"][s.name]
            rng = f"data range {np.min(v):.4g} .. {np.max(v):.4g}"
        else:
            rng = "fitted from the data"
        qs.append(f"- {s.name} [{s.unit}]: {s.meaning}; {rng}")
    lines = ["Problem:", quoted("problem", pack.question), "", "Quantities:", quoted("quantities", "\n".join(qs))]
    lines += ["", "Constants available:"]
    lines += [f"- {s.name} = {s.value:.10g} [{s.unit}]: {s.meaning}" for s in pack.constants]
    lines += ["", "Gates:",
              "1. Formal: Lean must prove both sides have identical SI dimensions.",
              f"2. Data: {pack.data_note} Reject if chi-squared p < {pack.alpha}.",
              f"3. Simulation: {pack.sim_note}", "",
              "Syntax: Python/SymPy using only the names above, numbers, + - * / ** ( ), pi, and "
              "exp log sqrt sin cos tan sinh cosh tanh besselk0 besselk1 (modified Bessel functions K_0, K_1), and the exact constants "
              "euler_gamma and zeta3, zeta5, zeta7, zeta9, zeta11 (the Riemann zeta function at 3, 5, 7, 9, 11). Arguments of these functions must be dimensionless. "
              "Write constants from theory exactly (e.g. pi*exp(-euler_gamma), 7*zeta3/(8*pi**2)): every decimal (0.6 "
              "included) and every fractional power with a denominator divisible by 5 counts as a tuned number, and a tuned "
              "whole number must be named as tuned in the rationale. "
              "You may introduce fitted constants: declare each with its SI unit (in kg m s A K mol cd) and an "
              "initial guess. Fewer fitted constants rank higher among survivors."]
    return lines


MAX_SHARED = 60          # laws from the shared ledger quoted in one prompt


def shared_laws(ledger_dir: Path | None, pack: Pack, pull: bool = True) -> dict[str, dict]:
    """What the shared ledger already holds for this pack: fingerprint -> the latest record of that law.
    The clone is brought up to date first when it can be (no network, no remote: it is used as it stands)."""
    if ledger_dir is None:
        return {}
    from . import ledger
    if pull:
        subprocess.run(["git", "-C", str(ledger_dir), "pull", "-q", "--ff-only"], capture_output=True, text=True, timeout=120)
    return {fp: max(recs, key=lambda r: r["time"]) for fp, recs in ledger.known(Path(ledger_dir), pack.name).items()}


def build_prompt(pack: Pack, D: dict, history: list[dict], n: int, shared: dict[str, dict] | None = None,
                 goal: str | None = None) -> str:
    lines = pack_brief(pack, D)
    if goal:
        lines += ["", f"The bar to beat: {goal}"]
    if shared:
        recs = sorted(shared.values(), key=lambda r: (not r["survived"], r["time"]))        # survivors first
        lines += ["", f"Already judged by others, from the shared ledger ({len(recs)} laws). Do not propose these again, "
                      "in any algebraic form; learn from the verdicts:"]
        block = [f"- {r['expression']} -> {'SURVIVED' if r['survived'] else 'KILLED'}: {r['reason']}"
                 for r in recs[:MAX_SHARED]]
        if len(recs) > MAX_SHARED:
            block.append(f"- ... and {len(recs) - MAX_SHARED} more.")
        lines.append(quoted("shared ledger", "\n".join(block)))
    if history:
        lines += ["", "Verdicts so far (do not repeat a killed law; learn from the reasons):"]
        block = []
        for v in history:
            status = "SURVIVED" if v["survived"] else f"KILLED by {v['killed_by']}"
            fit = ", ".join(f"{k}={a:.5g}" for k, (a, _) in v["fitted"].items())
            block.append(f"- {v['expression']} -> {status}: {v['reason']}" + (f" [fitted {fit}]" if fit else ""))
        lines.append(quoted("verdicts so far", "\n".join(block)))
    lines += ["", f"Propose {n} new candidate laws as a JSON array of objects with keys "
              '"name", "expression" (right-hand side only), "params" (object: name -> {"unit": str, '
              '"guess": number}, may be empty), "rationale" (one sentence) and "tuned" (a list of every number in '
              'the expression that you chose to make it fit rather than derived, written as it appears, e.g. '
              '["0.6", "5", "87/10"]; empty if every number comes from theory). An independent auditor from another '
              'AI maker checks every number in the formula; a tuned number you did not list is found and counted.']
    return "\n".join(lines)


def parse_candidates(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        raise ValueError("no JSON array in the model's reply")
    items = json.loads(m.group(0))
    out = []
    for c in items:
        if not (isinstance(c, dict) and isinstance(c.get("expression"), str)):
            continue
        tuned = c.get("tuned")
        if isinstance(tuned, list) and tuned:      # kept in the rationale, so the record carries it
            c["rationale"] = (str(c.get("rationale", "")).rstrip() + " Tuned: " +
                              ", ".join(str(t) for t in tuned) + ".").strip()
        out.append(c)
    return out


def run_loop(pack: Pack, rounds: int, per_round: int, outdir: Path, backend=None, client=None,
             ledger_dir: Path | None = None, first_round: int = 1, goal: str | None = None) -> list[dict]:
    """Resumable: rounds already in outdir/verdicts.json are kept and skipped.

    With ledger_dir (a clone of the shared ledger), the proposer is told what others have already had judged, and
    a proposal that is the same law as one in the ledger (same fingerprint, however it is written) is not judged
    again: it is noted in outdir/already_known.json with the verdict on record. Rounds before first_round are
    taken as done (nullius hunt runs one round at a time); goal is the bar to beat, told to the proposer."""
    outdir = Path(outdir)
    backend = backend or AnthropicBackend(client=client)
    D = pack.load()
    ledger = outdir / "verdicts.json"
    history: list[dict] = json.loads(ledger.read_text())["verdicts"] if ledger.exists() else []
    done = {int(m.group(1)) for v in history if (m := re.fullmatch(r"R(\d+)\.\d+", v["id"]))}
    todo = [r for r in range(first_round, rounds + 1) if r not in done]
    for r in todo:
        shared = shared_laws(ledger_dir, pack, pull=(r == todo[0]))
        text = backend(SYSTEM, build_prompt(pack, D, history, per_round, shared, goal), r)
        cands, repeats = [], []
        for j, c in enumerate(parse_candidates(text), start=1):
            cand = Candidate.from_dict(c, f"R{r}.{j}")
            cand.id = f"R{r}.{j}"
            fp = None
            if shared:
                from . import ledger
                try:
                    fp = ledger.fingerprint(pack, cand)
                except Exception:           # a law that cannot be fingerprinted is judged: the gates say why it fails
                    fp = None
            if fp in shared:
                repeats.append({"id": cand.id, "expression": cand.expression, "fingerprint": fp,
                                "survived": shared[fp]["survived"], "reason": shared[fp]["reason"],
                                "first_submitted_by": shared[fp]["contributor"]})
            else:
                cands.append(cand)
        if repeats:
            path = outdir / "already_known.json"
            outdir.mkdir(parents=True, exist_ok=True)
            old = json.loads(path.read_text()) if path.exists() else []
            path.write_text(json.dumps(old + repeats, indent=1) + "\n")
            print(f"round {r}: {len(repeats)} proposal(s) already in the shared ledger, not judged again")
        history += judge_many(pack, cands, D, outdir)
        write_ledger(pack, history, outdir)  # checkpoint every round
    return history
