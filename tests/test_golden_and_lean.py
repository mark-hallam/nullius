"""Golden master (every number reproduces), Lean parity, cache equivalence and speed."""
import hashlib
import json
import math
import time

import pytest
from _util import PACK_NAMES, ROOT, candidates, needs_lean

from nullius import lean
from nullius.engine import judge_all, judge_many
from nullius.packs import PACKS

SKIP = {"proof_file", "lean_output", "residuals"}  # residuals omitted: no per-level NIST data in the repo


REL = 1e-6  # every number must reproduce to 1 part in a million on any machine, except:
NEAR_ZERO = {"rel_err": 1e-12, "p_value": 1e-12}  # tiny by nature: compared on an absolute floor


def _same(a, b, path="", key=""):
    if isinstance(a, dict):
        keys = set(a) - SKIP
        assert keys == set(b) - SKIP, (path, keys ^ (set(b) - SKIP))
        for k in keys:
            if k in ("summary", "reason"):
                continue  # derived text; the numbers it is built from are compared below
            if k == "fitted":  # a fitted constant only reproduces to its optimiser tolerance:
                for name, (va, sa) in a[k].items():  # require agreement to 0.1% of its uncertainty
                    vb, sb = b[k][name]
                    assert abs(va - vb) <= 1e-3 * max(sa, sb) + REL * abs(va), f"{path}.fitted.{name}: {va} vs {vb}"
                    assert math.isclose(sa, sb, rel_tol=1e-3), f"{path}.fitted.{name} sigma: {sa} vs {sb}"
                continue
            _same(a[k], b[k], f"{path}.{k}", k)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", key)
    elif isinstance(a, float) and isinstance(b, float):
        ok = (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=REL, abs_tol=NEAR_ZERO.get(key, 0.0))
        assert ok, f"{path}: {a} vs {b}"
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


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
    _same(golden, json.loads(json.dumps(now, default=float)))


@needs_lean
def test_standalone_proof_files_reproduce_batch_verdicts(tmp_path):
    verdicts = {v["id"]: v for v in judge_all(PACKS["kepler"], candidates("kepler"), tmp_path)}
    for cid in ("K1", "K5"):
        ok, out = lean.check_file(tmp_path / "lean" / f"{cid}.lean")
        assert ok == verdicts[cid]["gates"][0]["passed"], out


@needs_lean
def test_cache_on_and_off_give_identical_verdicts(tmp_path, monkeypatch):
    pack = PACKS["hydrogen"]
    first = judge_many(pack, candidates("hydrogen"), pack.load(), tmp_path / "a")
    cached = judge_many(pack, candidates("hydrogen"), pack.load(), tmp_path / "b")
    monkeypatch.setenv("NULLIUS_NO_CACHE", "1")
    fresh = judge_many(pack, candidates("hydrogen"), pack.load(), tmp_path / "c")
    _same(json.loads(json.dumps(first, default=float)), json.loads(json.dumps(cached, default=float)))
    _same(json.loads(json.dumps(first, default=float)), json.loads(json.dumps(fresh, default=float)))


@needs_lean
def test_one_lean_process_per_batch_and_speed(tmp_path, monkeypatch):
    monkeypatch.setenv("NULLIUS_NO_CACHE", "1")
    t = time.time()
    for name in PACK_NAMES:
        judge_all(PACKS[name], candidates(name), tmp_path / name)
        batch = (tmp_path / name / "lean" / "_batch.lean").read_text()
        assert batch.count("theorem homogeneous_law") == len(candidates(name))  # all laws, one Lean run
    assert time.time() - t < 60
