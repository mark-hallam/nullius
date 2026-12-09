"""The hunt keeps going, checks a would-be finding twice over, and asks about prior art before reporting it.
The ledger's CI repeats the extra checks on any submitted law that claims to beat the formula in use."""
import json
import subprocess
import sys

import pytest
from _util import candidates, needs_lean

from nullius import hunt, ledger, priorart, scrutiny
from nullius.engine import Candidate, judge_all
from nullius.packs import PACKS

Z = PACKS["zt-seebeck"]
ZC = {c.id: c for c in candidates("zt_seebeck")}


def _git(d, *args):
    subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   check=True, capture_output=True)


@pytest.fixture
def zt_ledger(tmp_path):
    """A ledger holding only the formula in use for zT (Heo et al. 2026, about 3.8% off)."""
    d = tmp_path / "ledger"
    d.mkdir()
    _git(d, "init", "-q", "-b", "main")
    (d / "site").mkdir()
    (d / "site" / "problems.json").write_text(json.dumps(
        {"problems": {"zt-seebeck": {"in_use": ["Z1"], "in_use_name": "Heo et al. 2026"}}}))
    _git(d, "add", "."), _git(d, "commit", "-q", "-m", "start")
    _git(d, "config", "user.name", "t"), _git(d, "config", "user.email", "t@example.invalid")
    judge_all(Z, [ZC["Z1"]], tmp_path / "in-use")
    r = ledger.submit(tmp_path / "in-use", d, "alice", "test")
    _git(d, "checkout", "-q", "main"), _git(d, "merge", "-q", r["branch"])
    return d


def test_standing_and_goal_come_from_the_ledger(zt_ledger):
    st = hunt.standing(zt_ledger, Z)
    assert 0.03 < st["in_use"] < 0.05 and st["best"] is None
    assert "Heo et al. 2026" in hunt.goal_text(st) and "NEW FORMULA" in hunt.goal_text(st)


def test_a_tired_problem_rests_and_every_problem_wakes_when_all_are_tired(tmp_path):
    h = hunt.Hunt([PACKS["kepler"], Z], tmp_path, backend=None, plateau=2, log=lambda *_: None)
    h.state["packs"]["kepler"]["since_better"] = 2
    assert h.pick() == "zt-seebeck"
    h.state["packs"]["zt-seebeck"]["since_better"] = 2
    assert h.pick() == "kepler" and h.state["packs"]["zt-seebeck"]["since_better"] == 0


def test_tuned_numbers_are_counted_including_decimals_hidden_in_the_formula():
    from nullius.tuning import count, exact_constant, hidden
    assert hidden("1.5 + exp(-S/116) + 2.0*x") == ["1.5"]                     # every decimal; whole numbers not caught
    assert hidden("(x/0.56)**(87/10) + y**(3/2) + z**(2/3)") == ["0.56", "87/10"]  # switch numbers; theory powers kept
    assert hidden("1.17 - 0.216*exp(-x/(67.1e-6/8.617333262e-05))") == ["1.17", "0.216", "67.1e-6"]  # k_B/e is exact
    assert hidden("a*x + 0.752114255*y + 0.752114255*z") == ["0.752114255"]  # counted once
    assert exact_constant("1.763876989") and hidden("1.763876989*k_B*T_c") == []   # pi*exp(-gamma), recognised
    assert count("c*x + 0.752114255", {"c": {"unit": "1"}}) == 2


def test_a_refit_is_a_better_fit_at_most_and_never_a_new_formula():
    from nullius.tuning import classify
    ok = [{"kind": "declared fitted constant", "name": "c", "moved_across_splits": 1e-4, "relative_uncertainty": 1e-3}]
    assert classify(1e-5, 0, 1e-3, 0, [(1e-4, 0)], [])["label"] == "new formula"           # 10x, no tuned numbers
    assert classify(6e-5, 0, 1e-3, 0, [(1e-4, 0)], [])["label"] == "no improvement"        # under 2x
    assert classify(1e-6, 1, 1e-3, 0, [(1e-4, 0)], ok)["label"] == "better fit"            # 100x for 1 constant
    assert classify(5e-5, 1, 1e-3, 0, [(1e-4, 0)], ok)["label"] == "no improvement"        # 2x for 1: not earned
    loose = [dict(ok[0], moved_across_splits=0.05)]
    assert classify(1e-6, 1, 1e-3, 0, [(1e-4, 0)], loose)["label"] == "no improvement"     # not pinned down
    assert classify(1e-5, 1, 1e-3, 1, [(1e-4, 0)], loose)["label"] == "no improvement"     # for a new formula too


def test_limit_errors_are_waited_out():
    assert hunt.is_limit(RuntimeError("claude CLI error: Claude AI usage limit reached|1765000000"))
    assert hunt.is_limit(RuntimeError("Error 529 overloaded"))
    assert not hunt.is_limit(ValueError("no JSON array in the model's reply"))
    assert hunt.is_fatal(RuntimeError("claude CLI error: api_error: Not logged in · Please run /login"))


def test_a_proposer_that_cannot_run_stops_the_hunt_with_a_reason(tmp_path):
    def backend(system, prompt, round_no):
        raise RuntimeError("claude CLI error: api_error: Not logged in · Please run /login")
    h = hunt.Hunt([PACKS["kepler"]], tmp_path, backend, sleep=lambda s: pytest.fail("must not wait"), log=lambda *_: None)
    with pytest.raises(hunt.CannotPropose, match="Not logged in"):
        h.run(max_rounds=3)


def test_reviewer_replies_are_held_to_a_fixed_form():
    r = priorart.parse_review('Here: {"status": "Not found", "summary": "s", "sources": [{"citation": "c"}], '
                              '"not_checked": ["paywalled"]}')
    assert r["status"] == "not found" and r["not_checked"] == ["paywalled"]
    with pytest.raises(ValueError):
        priorart.parse_review('{"status": "new!"}')


NO_TUNED = lambda s, p, r: json.dumps({"numbers": [{"text": "72", "where": "/72", "verdict": "theory",
                                                    "reason": "series term"}]})


@needs_lean
def test_hunt_waits_out_a_limit_then_checks_a_finding_before_reporting_it(zt_ledger, tmp_path):
    z7 = ZC["Z7"]
    calls = {"n": 0}

    def backend(system, prompt, round_no):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("claude CLI error: usage limit reached")
        assert "The bar to beat" in prompt and "Heo et al. 2026" in prompt
        return json.dumps([{"name": z7.name, "expression": z7.expression, "params": {}, "rationale": "x"},
                           {"name": "wrong", "expression": "S**2/(S**2 + 1/B)", "params": {}, "rationale": "x"}])

    def reviewer(system, prompt, round_no):
        assert "already published" in prompt and z7.expression in prompt
        return json.dumps({"status": "not found", "summary": "nothing", "sources": [], "not_checked": []})

    waits, flag = [], tmp_path / "pinged.txt"
    ping = f'{sys.executable} -c "import os; open({str(flag)!r}, \'w\').write(os.environ[\'NULLIUS_STATUS\'])"'
    out = tmp_path / "hunt"
    h = hunt.Hunt([Z], out, backend, ledger_dir=zt_ledger, per_round=2, reviewer=reviewer, do_search=False,
                  on_finding=ping, sleep=waits.append, log=lambda *_: None, auditor=[("fake", NO_TUNED)])
    st = h.run(max_rounds=1)
    assert waits == [hunt.WAIT_FIRST] and st["rounds"] == 1 and st["findings"] == 1
    rec = json.loads(next((out / "findings").glob("*/finding.json")).read_text())
    assert rec["label"] == "new formula" and rec["status"].startswith("NEW FORMULA") and rec["scrutiny"]["passed"]
    assert rec["tuned_count"] == 2 and {t["name"] for t in rec["tuned_numbers"]} == {"0.72", "0.635"}  # each named
    assert rec["prior_art"]["status"] == "not found in the sources checked"
    assert rec["largest_error"] < 0.001 < rec["formula_in_use_error"]
    assert flag.read_text().startswith("NEW FORMULA")
    again = hunt.Hunt([Z], out, backend, ledger_dir=zt_ledger, log=lambda *_: None)    # resumes from saved state
    assert again.state["packs"]["zt-seebeck"]["rounds"] == 1 and again.state["findings"] == 1


@needs_lean
def test_a_law_the_literature_already_has_is_not_reported_as_a_finding(zt_ledger, tmp_path):
    z7 = ZC["Z7"]
    backend = lambda s, p, r: json.dumps([{"name": "z7", "expression": z7.expression, "params": {}}])
    reviewer = lambda s, p, r: json.dumps({"status": "found", "summary": "in X 2020", "sources": [], "not_checked": []})
    h = hunt.Hunt([Z], tmp_path / "h", backend, ledger_dir=zt_ledger, reviewer=reviewer, do_search=False,
                  log=lambda *_: None, auditor=[("fake", NO_TUNED)])
    h.run(max_rounds=1)
    rec = json.loads(next((tmp_path / "h" / "findings").glob("*/finding.json")).read_text())
    assert rec["status"] == "not new: found in the literature" and h.state["findings"] == 0


@needs_lean
def test_the_extra_checks_are_reproducible():
    z7 = ZC["Z7"]
    D = Z.load()
    a = [x[1].tolist() for x in scrutiny._splits(D, "abc")]
    assert a == [x[1].tolist() for x in scrutiny._splits(D, "abc")] != [x[1].tolist() for x in scrutiny._splits(D, "abd")]
    assert (scrutiny._splits(D, "abc")[0][1] == ~D["train"]).all()                       # the swap
    assert scrutiny._precision(Z, z7, {}, D)["passed"]


@needs_lean
@pytest.mark.parametrize("extra_passes", [True, False])
def test_ledger_ci_repeats_the_extra_checks_on_a_claimed_finding(zt_ledger, tmp_path, monkeypatch, extra_passes):
    base = subprocess.run(["git", "-C", str(zt_ledger), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    judge_all(Z, [ZC["Z7"], ZC["Z2"]], tmp_path / "new")
    r = ledger.submit(tmp_path / "new", zt_ledger, "bob", "test")
    _git(zt_ledger, "checkout", "-q", r["branch"])
    if not extra_passes:
        monkeypatch.setattr(scrutiny, "run", lambda *a, **k: {"passed": False, "checks": [
            {"name": "swap", "passed": False, "detail": "killed by data"}]})
    res = ledger.rejudge(zt_ledger, base, tmp_path / "rj")
    claimed = [x for x in res["records"] if x.get("finding")]
    assert len(claimed) == 1 and claimed[0]["expression"] == ZC["Z7"].expression
    assert res["passed"] is extra_passes and res["counts"]["findings"] == 1
    assert "improve on the formula in use" in ledger.summary(res)
    assert ("new formula, 2 tuned number" in ledger.summary(res)) is extra_passes


def test_named_constants_are_exact_in_exponents_and_evaluate():
    """A named constant in an exponent stays a rational power (the units proof can check it), and the formula still
    evaluates to the right number."""
    import mpmath as mp
    import sympy as sp
    from nullius import units
    T, Tc = sp.symbols("T T_c", positive=True)
    e = units.parse("exp((93*zeta5/(98*zeta3**2))*log(T_c/T)) * sqrt(8/(7*zeta3)) * zeta11", {"T": T, "T_c": Tc})
    assert units.dim_of(e, {T: units.parse_unit("K"), Tc: units.parse_unit("K")}) == units.ONE
    f = sp.lambdify([T, Tc], units.for_numbers(e), modules=units.NUMPY)
    want = 2.0 ** float(93 * mp.zeta(5) / (98 * mp.zeta(3) ** 2)) * float(mp.sqrt(8 / (7 * mp.zeta(3))) * mp.zeta(11))
    assert abs(f(1.0, 2.0) / want - 1) < 1e-12


def _z7_hunt(tmp_path, zt_ledger, auditor):
    z7 = ZC["Z7"]
    backend = lambda s, p, r: json.dumps([{"name": "z7", "expression": z7.expression, "params": {}, "rationale": "x"}])
    reviewer = lambda s, p, r: json.dumps({"status": "not found", "summary": "", "sources": [], "not_checked": []})
    flag = tmp_path / "pinged.txt"
    ping = f'{sys.executable} -c "open({str(flag)!r}, \'w\').write(\'x\')"'
    h = hunt.Hunt([Z], tmp_path / "h", backend, ledger_dir=zt_ledger, reviewer=reviewer, do_search=False,
                  on_finding=ping, log=lambda *_: None, auditor=auditor)
    st = h.run(max_rounds=1)
    rec = json.loads(next((tmp_path / "h" / "findings").glob("*/finding.json")).read_text())
    return st, rec, flag


@needs_lean
def test_the_audit_counts_tuned_numbers_in_any_disguise(zt_ledger, tmp_path):
    """Two auditors; a number is tuned if either says so; the same number named two ways counts once."""
    codex = lambda s, p, r: json.dumps({"numbers": [
        {"text": "15", "where": "**(15/2)", "verdict": "tuned", "reason": "steepness"},
        {"text": "2", "where": "(15/2)", "verdict": "tuned", "reason": "steepness"}]})
    claude = lambda s, p, r: json.dumps({"numbers": [
        {"text": "15/2", "where": "/0.72)**(15/2)", "verdict": "tuned", "reason": "steepness"},
        {"text": "7", "where": "/0.635)**7", "verdict": "unsure", "reason": "no derivation"},
        {"text": "72", "where": "/72", "verdict": "theory", "reason": "series term"}]})
    st, rec, flag = _z7_hunt(tmp_path, zt_ledger, [("codex", codex), ("claude", claude)])
    assert rec["tuned_count"] == 4                     # 0.72, 0.635, 15/2 (named three ways), 7
    assert rec["label"] == "better fit" and st["findings"] == 0 and not flag.exists()
    assert set(rec["tuned_audit"]["audit"]) == {"codex", "claude"}


@needs_lean
def test_nothing_is_a_new_formula_without_the_audit(zt_ledger, tmp_path):
    def broken(s, p, r):
        raise RuntimeError("codex CLI error: usage limit")
    st, rec, flag = _z7_hunt(tmp_path, zt_ledger, [("codex", broken)])
    assert rec["label"] == "unaudited" and "audit did not run" in rec["status"]
    assert st["findings"] == 0 and not flag.exists()


def test_the_proposer_lists_its_tuned_numbers_and_they_are_kept():
    from nullius.audit import declared
    from nullius.proposer import parse_candidates
    c = parse_candidates('[{"name": "n", "expression": "x", "rationale": "A switch.", "tuned": ["0.6", "5"]}]')[0]
    assert c["rationale"] == "A switch. Tuned: 0.6, 5." and declared(c["rationale"]) == ["0.6", "5"]


def test_lookup_reads_the_formula_library(tmp_path, capsys):
    from nullius.__main__ import main
    lib = {"formulas": {"bcs-gap": {
        "id": "bcs-gap", "title": "Energy gap", "computes": "the gap", "fields": ["superconductivity"],
        "exact_definition": {"text": "the gap equation", "python": "x.y"},
        "most_exact_formula": {"name": "G7", "expression": "pi*exp(-euler_gamma)", "largest_error_text": "0.01%",
                               "tuned_numbers": ["0.6", "5"], "label": "Better fit", "record": "r"},
        "formula_in_use": None, "times_more_accurate": None, "newness": "not traced", "links": [], "page": "p"}}}
    src = tmp_path / "index.json"
    src.write_text(json.dumps(lib))
    assert main(["lookup", "bcs-gap", "--source", str(src)]) == 0
    out = capsys.readouterr().out
    assert "0.01%" in out and "0.6, 5" in out and "the gap equation" in out
    assert main(["lookup", "--search", "gap", "--source", str(src)]) == 0 and "bcs-gap" in capsys.readouterr().out
    assert main(["lookup", "gap", "--source", str(src)]) == 1 and "did you mean: bcs-gap" in capsys.readouterr().out
