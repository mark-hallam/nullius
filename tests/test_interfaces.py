"""Every way in: command line, Claude CLI backend, file backend, API backend, MCP server."""
import asyncio
import json
import os
import subprocess
import sys
import textwrap

import pytest
from _util import ROOT, needs_lean

from nullius.packs import PACKS
from nullius.proposer import AnthropicBackend, ClaudeCLIBackend, FileBackend, NeedProposals, run_loop

PLANCK = "2*h*nu**3/c**2/(exp(h*nu/(k_B*T))-1)"
PROPOSALS = json.dumps([{"name": "Planck", "expression": PLANCK, "params": {}, "rationale": "-"},
                        {"name": "Rayleigh-Jeans", "expression": "2*nu**2*k_B*T/c**2", "params": {}, "rationale": "-"}])


def cli(*args, cwd=ROOT, env=None):
    return subprocess.run([sys.executable, "-m", "nullius", *args], cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, **(env or {})}, timeout=600)


@needs_lean
def test_command_line_end_to_end(tmp_path):
    r = cli("packs")
    assert r.returncode == 0 and all(p in r.stdout for p in PACKS)
    r = cli("judge", "hydrogen", "candidates/hydrogen.json", "--out", str(tmp_path / "h"))
    assert r.returncode == 0 and "SURVIVES" in r.stdout and (tmp_path / "h" / "verdicts.json").exists()
    r = cli("report", str(tmp_path / "h"))
    assert r.returncode == 0 and "Bohr with reduced mass" in (tmp_path / "h" / "report.html").read_text()
    r = cli("mutate", "kepler", "--n", "8", "--out", str(tmp_path / "m"))
    assert r.returncode == 0 and json.loads(r.stdout)["judged"] >= 5
    r = cli("calibrate", "hydrogen", "--n", "5")
    assert r.returncode == 0 and "false_kill_rate" in json.loads(r.stdout)


def fake_claude(tmp_path, reply: dict):
    log = tmp_path / "calls.jsonl"
    script = tmp_path / "claude"
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys
        open({str(log)!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
        print({json.dumps(reply)!r})
        """))
    script.chmod(0o755)
    return script, log


@needs_lean
def test_claude_cli_backend_runs_the_loop(tmp_path):
    script, log = fake_claude(tmp_path, {"type": "result", "is_error": False, "result": "Here:\n" + PROPOSALS})
    verdicts = run_loop(PACKS["blackbody"], 2, 2, tmp_path / "run", ClaudeCLIBackend(binary=str(script)))
    assert [v["survived"] for v in verdicts] == [True, False, True, False]
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 2 and calls[0][0] == "-p" and "--output-format" in calls[0]
    assert "Verdicts so far" not in calls[0][1] and "KILLED by data" in calls[1][1]


def test_claude_cli_backend_reports_errors(tmp_path):
    script, _ = fake_claude(tmp_path, {"type": "result", "is_error": True, "result": "Not logged in"})
    with pytest.raises(RuntimeError, match="Not logged in"):
        ClaudeCLIBackend(binary=str(script))("sys", "prompt", 1)


@needs_lean
def test_file_backend_pauses_and_resumes(tmp_path):
    out = tmp_path / "run"
    with pytest.raises(NeedProposals) as need:
        run_loop(PACKS["blackbody"], 2, 2, out, FileBackend(out))
    assert need.value.prompt_path.exists() and "Verdicts so far" not in need.value.prompt_path.read_text()
    need.value.reply_path.write_text(PROPOSALS)
    with pytest.raises(NeedProposals) as need2:
        run_loop(PACKS["blackbody"], 2, 2, out, FileBackend(out))
    assert "round-2" in need2.value.prompt_path.name and "KILLED by data" in need2.value.prompt_path.read_text()
    need2.value.reply_path.write_text(PROPOSALS)
    verdicts = run_loop(PACKS["blackbody"], 2, 2, out, FileBackend(out))
    assert [v["id"] for v in verdicts] == ["R1.1", "R1.2", "R2.1", "R2.2"]


class StubAPI:
    """Stands in for anthropic.Anthropic()."""

    def __init__(self):
        self.messages, self.prompts = self, []

    def create(self, **kw):
        self.prompts.append(kw["messages"][0]["content"])
        return type("Reply", (), {"content": [type("Block", (), {"text": PROPOSALS})()]})()


@needs_lean
def test_api_backend_runs_the_loop(tmp_path):
    stub = StubAPI()
    verdicts = run_loop(PACKS["blackbody"], 2, 2, tmp_path, AnthropicBackend(client=stub))
    assert [v["survived"] for v in verdicts] == [True, False, True, False] and len(stub.prompts) == 2


@needs_lean
def test_mcp_server_in_process(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLIUS_RUNS", str(tmp_path))
    from nullius.mcp_server import server

    async def go():
        tools = {t.name for t in await server.list_tools()}
        assert {"list_packs", "pack_brief", "judge_laws", "session_ledger", "html_report",
                "mutation_test", "calibration"} <= tools
        res = await server.call_tool("judge_laws", {"pack": "blackbody", "session": "t",
                                                    "laws": json.loads(PROPOSALS)})
        return res
    res = asyncio.run(go())
    text = json.dumps(res.model_dump() if hasattr(res, "model_dump") else res, default=str)
    assert "passed formal, data and simulation gates" in text and "killed_by" in text
    assert (tmp_path / "blackbody" / "t" / "verdicts.json").exists()


@needs_lean
def test_mcp_server_over_stdio_like_claude_desktop(tmp_path):
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "nullius.mcp_server"], cwd=str(ROOT),
                                       env={**os.environ, "NULLIUS_RUNS": str(tmp_path)})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                packs = await session.call_tool("list_packs", {})
                brief = await session.call_tool("pack_brief", {"pack": "hydrogen"})
                return names, packs, brief
    names, packs, brief = asyncio.run(asyncio.wait_for(go(), 120))
    assert "judge_laws" in names
    assert "hydrogen" in json.dumps(packs.model_dump(), default=str)
    assert "principal quantum number" in json.dumps(brief.model_dump(), default=str)
