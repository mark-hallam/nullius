"""The shared ledger: fingerprints, records, the append-only rule and re-judging submissions."""
import json
import subprocess

import pytest
from _util import candidates, needs_lean

from nullius import ledger
from nullius.__main__ import main
from nullius.engine import Candidate, judge_all
from nullius.packs import PACKS

K = PACKS["kepler"]
fp = lambda expr, params=None, pack=K: ledger.fingerprint(pack, Candidate("x", "x", expr, params or {}))

SAME = [  # one law, written differently
    ("2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*a**(3/2)/sqrt(G*M+G*m)"),
    ("2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*sqrt(a**3/(G*M))/sqrt(1+m/M)"),
    ("2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*sqrt(a**3/(G*M))*exp(-log(1+m/M)/2)"),
    ("2*pi*sqrt(a**3/(G*(M+m)))", "sqrt(4*pi**2*a*a*a/(m*G+M*G))"),
    ("a**3/(G*M)", "a*a*a/(M*G)"),
]
DIFFERENT = [
    ("2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*sqrt(a**3/(G*M))"),
    ("2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*sqrt(a**3/(G*(M+m)))*(1+1e-12)"),
    ("2*pi*sqrt(a**3/(G*(M+m)))", "2*pi*sqrt(a**3/(G*(M+m)))*sqrt(1-e**2)"),
    ("sqrt(a**3/(G*M))", "sqrt(a**3/(G*m))"),
]


@pytest.mark.parametrize("a,b", SAME)
def test_one_law_one_fingerprint(a, b):
    assert fp(a) == fp(b)


@pytest.mark.parametrize("a,b", DIFFERENT)
def test_different_laws_differ(a, b):
    assert fp(a) != fp(b)


def test_fingerprint_ignores_names_and_order_of_fitted_constants():
    one = {"unit": "1", "guess": 1.0}
    assert fp("C*sqrt(a**3/(G*(M+m)))", {"C": one}) == fp("k*sqrt(a**3/(G*(M+m)))", {"k": one})
    assert fp("A*sqrt(a**3/(G*(M+m)))*(1+B*e)", {"A": one, "B": one}) == \
        fp("q*sqrt(a**3/(G*(M+m)))*(1+p*e)", {"p": one, "q": one})
    # a fitted constant is not a fixed number, and its unit is part of the law
    assert fp("C*sqrt(a**3/(G*(M+m)))", {"C": one}) != fp("2*pi*sqrt(a**3/(G*(M+m)))")
    assert fp("C*a", {"C": {"unit": "s/m", "guess": 1}}) != fp("C*a", {"C": {"unit": "1", "guess": 1}})


def test_fingerprint_depends_on_the_pack():
    wf, ml = PACKS["wiedemann-franz"], PACKS["metals-lattice"]
    expr = "pi**2/3*(k_B/e)**2*sigma*T"
    assert fp(expr, pack=wf) != fp(expr, pack=ml)


def test_fingerprint_is_stable():
    """Recorded once: a changed value means every existing ledger entry has lost its identity."""
    assert fp("2*pi*sqrt(a**3/(G*(M+m)))") == KEPLER_FP


KEPLER_FP = "1712d4fc1a07ba34f06617a261f8e313aaac52952afacae9bd51ba4e0db5c64f"


def _git(d, *args):
    subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   check=True, capture_output=True)


@pytest.fixture
def ledger_repo(tmp_path):
    d = tmp_path / "ledger-repo"
    d.mkdir()
    _git(d, "init", "-q", "-b", "main")
    (d / "README.md").write_text("ledger\n")
    _git(d, "add", "."), _git(d, "commit", "-q", "-m", "start")
    _git(d, "config", "user.name", "t"), _git(d, "config", "user.email", "t@example.invalid")
    return d


@pytest.fixture
def run(tmp_path):
    judge_all(K, candidates("kepler"), tmp_path / "run")
    return tmp_path / "run"


@needs_lean
def test_records_carry_the_verdict_and_its_certificate(run):
    recs = ledger.records(run, "alice", "test-model")
    assert len(recs) == 9 and {r["verdict"] for r in recs} == {"survived", "formal", "data", "simulation"}
    r = recs[0]
    assert r["certificate"]["theorem"] == "homogeneous_law" and len(r["certificate"]["sha256"]) == 64
    assert r["versions"]["data"] and r["contributor"] == "alice" and len(ledger.dumps(r)) < ledger.MAX_LINE
    assert "proof_file" not in ledger.dumps(r) and str(run) not in ledger.dumps(r)   # no local paths leave the machine


@needs_lean
def test_submit_then_rejudge_accepts_honest_records(run, ledger_repo, tmp_path):
    r = ledger.submit(run, ledger_repo, "alice", "test-model")
    assert r["records"] == 9 and r["new"] == 9 and r["branch"].startswith("submit/alice-")
    result = ledger.rejudge(ledger_repo, "main", tmp_path / "work")
    assert result["passed"] and result["counts"] == {"new law": 9, "replication": 0, "does not reproduce": 0, "verdict conflicts": 0,
                                                     "findings": 0, "findings that fail the extra checks": 0,
                                                     "new formulas": 0, "better fits": 0, "library specs": 0,
                                                     "library connections": 0, "reviews": 0,
                                                     "confirmed objections": 0, "pure forms": 0, "test values": 0}
    # merged, then submitted again by someone else: accepted as replications
    _git(ledger_repo, "checkout", "-q", "main"), _git(ledger_repo, "merge", "-q", r["branch"])
    r2 = ledger.submit(run, ledger_repo, "bob", "test-model")
    assert r2["new"] == 0 and r2["replications"] == 9
    again = ledger.rejudge(ledger_repo, "main", tmp_path / "work2")
    assert again["passed"] and again["counts"]["replication"] == 9
    assert len(ledger.known(ledger_repo, "kepler")) == 9 and len(ledger.read(ledger_repo)) == 18


def _tamper(repo, change):
    f = sorted((repo / "ledger" / "kepler").glob("*.jsonl"))[0]
    lines = f.read_text().splitlines()
    rec = json.loads(lines[0])
    change(rec)
    f.write_text("\n".join([ledger.dumps(rec)] + lines[1:]) + "\n")
    _git(repo, "commit", "-q", "-am", "tamper")


@needs_lean
@pytest.mark.parametrize("change", [
    lambda r: r.update(verdict="data" if r["survived"] else "survived", survived=not r["survived"]),  # verdict flipped
    lambda r: r["gates"][-1].update(passed=not r["gates"][-1]["passed"]),        # a gate result flipped
    lambda r: r.update(expression=r["expression"] + "*1.01"),                     # the law itself changed
    lambda r: r.update(fingerprint="00" + r["fingerprint"][2:]),                 # filed under another identity
], ids=["verdict", "gate", "expression", "fingerprint"])
def test_rejudge_refuses_a_record_that_does_not_reproduce(run, ledger_repo, tmp_path, change):
    ledger.submit(run, ledger_repo, "mallory", "test-model")
    _tamper(ledger_repo, change)
    result = ledger.rejudge(ledger_repo, "main", tmp_path / "work")
    assert not result["passed"]
    assert result["counts"]["does not reproduce"] == 1 or any("belong in" in p for p in result["problems"])


@needs_lean
def test_ledger_is_append_only_and_data_only(run, ledger_repo, tmp_path):
    r = ledger.submit(run, ledger_repo, "alice", "test-model")
    _git(ledger_repo, "checkout", "-q", "main"), _git(ledger_repo, "merge", "-q", r["branch"])
    _git(ledger_repo, "checkout", "-q", "-b", "edit")
    f = sorted((ledger_repo / "ledger" / "kepler").glob("*.jsonl"))[0]
    f.write_text("")                                                              # history erased
    _git(ledger_repo, "commit", "-q", "-am", "erase")
    assert any("append-only" in p for p in ledger.rejudge(ledger_repo, "main", tmp_path / "w1")["problems"])
    _git(ledger_repo, "checkout", "-q", "main"), _git(ledger_repo, "checkout", "-q", "-b", "code")
    (ledger_repo / "conftest.py").write_text("print('code in a submission')\n")
    _git(ledger_repo, "add", "."), _git(ledger_repo, "commit", "-q", "-m", "code")
    result = ledger.rejudge(ledger_repo, "main", tmp_path / "w2")
    assert not result["passed"] and any("may only add records" in p for p in result["problems"])


@needs_lean
def test_command_line(run, ledger_repo, tmp_path, capsys):
    assert main(["submit", str(run), "--ledger", str(ledger_repo), "--contributor", "alice"]) == 0
    assert "9 new law(s)" in capsys.readouterr().out
    assert main(["rejudge", "--ledger", str(ledger_repo), "--base", "main", "--out", str(tmp_path / "o")]) == 0
    assert "PASS" in (tmp_path / "o" / "rejudge.md").read_text()
    (ledger_repo / "junk").write_text("x")
    assert main(["submit", str(run), "--ledger", str(ledger_repo), "--contributor", "alice"]) == 1   # dirty clone


@needs_lean
def test_one_law_two_verdicts_is_flagged(ledger_repo, tmp_path, monkeypatch):
    """Two records with one fingerprint and different verdicts that both reproduce mean the referee computes
    two ways of writing a law differently. The referee no longer does (tests/test_numerics.py), so the
    situation is staged here: a second record of Newton's law claiming a kill, with the re-check stubbed."""
    judge_all(K, [Candidate("N1", "Newton", "2*pi*sqrt(a**3/(G*(M+m)))")], tmp_path / "run")
    recs = ledger.records(tmp_path / "run", "alice", "test-model")
    other = dict(recs[0], id="N2", verdict="data", survived=False, contributor="bob")
    _git(ledger_repo, "checkout", "-q", "-b", "two")
    ledger.append(ledger_repo, recs + [other])
    _git(ledger_repo, "add", "."), _git(ledger_repo, "commit", "-q", "-m", "two verdicts")
    monkeypatch.setattr(ledger, "check", lambda rec, workdir: [])
    result = ledger.rejudge(ledger_repo, "main", tmp_path / "work")
    assert result["passed"] and result["counts"]["verdict conflicts"] == 1
    assert "verdict conflict" in ledger.summary(result)


@needs_lean
def test_record_carries_the_protocol_and_rejudge_uses_it(ledger_repo, tmp_path):
    """A law proposed by someone who saw the training rows is scored on the held-out rows only, the record says
    so, and the re-judge applies the same rule."""
    D = dict(K.load(), seen_training=True)
    from nullius.engine import judge_many, write_ledger
    v = judge_many(K, [Candidate("N1", "Newton", "2*pi*sqrt(a**3/(G*(M+m)))")], D, tmp_path / "run")
    write_ledger(K, v, tmp_path / "run")
    rec = ledger.records(tmp_path / "run", "alice", "test-model")[0]
    assert rec["protocol"] == {"proposer_saw_training_rows": True}
    assert rec["gates"][1]["metrics"]["dof"] == int((~D["train"]).sum())
    ledger.submit(tmp_path / "run", ledger_repo, "alice", "test-model")
    assert ledger.rejudge(ledger_repo, "main", tmp_path / "work")["passed"]


def test_every_pack_has_a_data_file_the_ledger_can_hash():
    from nullius.ledger import data_hashes
    from nullius.packs import PACKS
    seen = {}
    for name, pack in PACKS.items():
        if name == "hydrogen":                       # its levels are downloaded on first use, not shipped
            continue
        (fname, digest), = data_hashes(pack).items()
        assert len(digest) == 64
        seen.setdefault(fname, []).append(name)
    shared = {f: p for f, p in seen.items() if len(p) > 1}
    assert shared == {"metals_lattice.csv": ["metals-lattice", "metals-magnetic"]}     # every other pack has its own file


@needs_lean
def test_loop_reads_the_shared_ledger_and_does_not_judge_a_known_law_again(run, ledger_repo, tmp_path):
    """A newcomer's loop is told what others already had judged, and a proposal that is the same law as one in
    the ledger, written differently, is noted and not judged again."""
    from nullius.proposer import run_loop
    r = ledger.submit(run, ledger_repo, "alice", "test")
    _git(ledger_repo, "checkout", "-q", "main"), _git(ledger_repo, "merge", "-q", r["branch"])
    newton = next(x for x in ledger.read(ledger_repo, "kepler") if x["survived"] and not x["params"])
    seen = {}

    def backend(system, prompt, round_no):
        seen["prompt"] = prompt
        return json.dumps([
            {"name": "Newton again, rearranged", "expression": "sqrt(4*pi**2*a*a*a/(m*G+M*G))", "params": {}, "rationale": "x"},
            {"name": "something new and wrong", "expression": "2*pi*sqrt(a**3/(G*(M+3*m)))", "params": {}, "rationale": "x"}])

    out = tmp_path / "loop"
    verdicts = run_loop(K, 1, 2, out, backend, ledger_dir=ledger_repo)
    assert "from the shared ledger" in seen["prompt"] and newton["expression"] in seen["prompt"]
    assert [v["expression"] for v in verdicts] == ["2*pi*sqrt(a**3/(G*(M+3*m)))"]       # only the new law was judged
    known = json.loads((out / "already_known.json").read_text())
    assert len(known) == 1 and known[0]["survived"] and known[0]["first_submitted_by"] == "alice"
    assert known[0]["fingerprint"] == newton["fingerprint"]
    run_loop(K, 1, 1, tmp_path / "alone", backend)                                        # without a ledger: as before
    assert "from the shared ledger" not in seen["prompt"]


def test_a_push_that_is_refused_says_to_fork(run, ledger_repo, monkeypatch):
    real = ledger._git

    def git(d, *args):
        if args and args[0] == "push":
            raise ledger.LedgerError("git push: remote: Permission to mark-hallam/nullius-ledger.git denied")
        return real(d, *args)

    monkeypatch.setattr(ledger, "_git", git)
    with pytest.raises(ledger.LedgerError, match="gh repo fork mark-hallam/nullius-ledger --clone"):
        ledger.submit(run, ledger_repo, "bob", "test", open_pr=True)
