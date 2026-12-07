"""The extended metals pack: data integrity, the simulator's own reference, and the verdicts that
physics fixes in advance. (Which law survives is the open question; no test asserts a survivor.)"""
import hashlib
import json

import numpy as np
import pytest

from _util import ROOT, candidates, needs_lean
from nullius.engine import judge_all
from nullius.packs import PACKS, metals_lattice


DATA_SHA = "4792761113d360f7"  # the file built by scripts/build_datasets.py


def test_data_integrity():
    D = metals_lattice.load()
    assert len(D["y"]) == 49 and int(D["train"].sum()) == 25
    assert all(np.all(np.isfinite(v)) and np.all(v > 0) for v in D["X"].values())
    assert set(D["X"]) == {s.name for s in PACKS["metals-lattice"].inputs}
    cu = D["labels"].index("Cu")
    assert D["y"][cu] == 400 and D["X"]["v_s"][cu] == 3570 and abs(D["X"]["M_a"][cu] / metals_lattice.U - 63.546) < 1e-9
    assert hashlib.sha256(metals_lattice.DATA.read_bytes()).hexdigest().startswith(DATA_SHA)


@pytest.mark.parametrize("factor", [4.0, 9.0])
def test_molecular_dynamics_measures_the_mass_scaling(factor):
    """Thermal conductivity of a classical lattice scales as mass^(-1/2): measured, not assumed."""
    assert metals_lattice.mass_scaling_ratio(factor) == pytest.approx(factor ** -0.5, rel=1e-6)
    a = metals_lattice._green_kubo(factor, seed=11) / metals_lattice._green_kubo(1.0, seed=11)
    assert a == pytest.approx(factor ** -0.5, rel=1e-6)


@needs_lean
def test_verdicts_fixed_by_physics(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["metals-lattice"], candidates("metals-lattice"), tmp_path)}
    sim = lambda i: next(g for g in v[i]["gates"] if g["gate"] == "simulation")
    assert v["M4"]["killed_by"] == "formal"                      # missing square: Lean refutes it
    assert v["M1"]["killed_by"] == "data"                        # electrons alone do not explain metals
    for i in ("M1", "M2", "M3", "M8"):                           # no lattice term, or one that ignores the mass
        assert not v[i]["survived"] and not sim(i)["passed"]
        assert any(c["name"].startswith("lattice term, all masses") and not c["passed"] for c in sim(i)["checks"])
    for i in ("M5", "M6", "M7"):                                 # lattice terms with the right symmetry
        assert sim(i)["passed"], sim(i)["summary"]
    json.dumps(list(v.values()), default=float)                  # the ledger is serialisable
