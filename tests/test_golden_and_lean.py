"""Golden master (every number reproduces), Lean certificates and kernel theorems, cache equivalence, speed."""
import hashlib
import json
import time

import pytest
from _util import PACK_NAMES, ROOT, candidates, needs_lean, run_seed

from nullius import lean
from nullius.engine import judge_all, judge_many
from nullius.packs import PACKS
from nullius.verify import compare

NIST_SHA256 = "4a6895d2c10d05d847851408785436921d5e2eeef8cebb291b4a5fdd3e6f3453"  # data used for the golden master


@needs_lean
@pytest.mark.parametrize("pack_name", PACK_NAMES)
def test_golden_master(pack_name, tmp_path):
    if pack_name == "hydrogen":
        from nullius.packs import hydrogen
        hydrogen.load()  # downloads from NIST on first use
        if hashlib.sha256(hydrogen.data_path().read_bytes()).hexdigest() != NIST_SHA256:
            pytest.skip("NIST has revised its hydrogen / He+ levels since the golden master was recorded")
    golden = json.loads((ROOT / "tests" / "golden" / f"{pack_name}.json").read_text())["verdicts"]
    now = judge_all(PACKS[pack_name], candidates(pack_name), tmp_path)
    diffs = compare(golden, json.loads(json.dumps(now, default=float)))
    assert not diffs, diffs[:5]


@needs_lean
def test_every_verdict_is_a_certificate_that_rechecks_on_its_own(tmp_path):
    """Lean proves `= true` for laws that pass and `= false` for laws that fail; each standalone
    certificate compiles in a fresh Lean process and states exactly the batch verdict."""
    verdicts = judge_all(PACKS["kepler"], candidates("kepler"), tmp_path)
    for v in verdicts:
        m = v["gates"][0]["metrics"]
        text = (tmp_path / "lean" / f"{v['id']}.lean").read_text()
        ok, out = lean.check_file(tmp_path / "lean" / f"{v['id']}.lean")
        assert ok, out
        expected = "homogeneous_law" if v["gates"][0]["passed"] else "not_homogeneous_law"
        assert m["certificate"] == expected and f"theorem {expected} :" in text


@needs_lean
def test_kernel_theorems_are_proved_with_standard_axioms_only(tmp_path):
    r = lean.check_kernel_theorems(tmp_path)
    assert r["passed"], r["lean_output"]
    assert len(r["theorems"]) >= 13
    assert all(t["proved"] and set(t["axioms"]) <= lean.STANDARD_AXIOMS for t in r["theorems"])


@needs_lean
def test_batches_beyond_lean_default_error_limit_are_fully_decided(tmp_path):
    """Every law makes one statement fail on purpose; Lean stops after 100 errors unless told not to."""
    from nullius.verify import random_cases
    cases, _ = random_cases(150, run_seed("bigbatch"))
    results = lean.check_many([c["body"] for c in cases], tmp_path)
    assert all(h is not None for h, _ in results), [o for h, o in results if h is None][:2]
    assert [h for h, _ in results] == [c["python"] for c in cases]


@needs_lean
def test_cache_on_and_off_give_identical_verdicts(tmp_path, monkeypatch):
    pack = PACKS["hydrogen"]
    first = judge_many(pack, candidates("hydrogen"), pack.load(), tmp_path / "a")
    cached = judge_many(pack, candidates("hydrogen"), pack.load(), tmp_path / "b")
    monkeypatch.setenv("NULLIUS_NO_CACHE", "1")
    fresh = judge_many(pack, candidates("hydrogen"), pack.load(), tmp_path / "c")
    for other in (cached, fresh):
        assert not compare(json.loads(json.dumps(first, default=float)), json.loads(json.dumps(other, default=float)))


@needs_lean
def test_one_lean_process_per_batch_and_speed(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLIUS_NO_CACHE", "1")
    t = time.time()
    for name in PACK_NAMES:
        judge_all(PACKS[name], candidates(name), tmp_path / name)
        batch = (tmp_path / name / "lean" / "_batch.lean").read_text()
        assert batch.count("theorem homogeneous_law") == len(candidates(name))  # all laws, one Lean run
    assert time.time() - t < 60
