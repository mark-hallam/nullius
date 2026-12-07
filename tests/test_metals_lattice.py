"""The extended metals pack: data integrity, the simulator's own reference, and the verdicts that
physics fixes in advance. (Which law survives is the open question; no test asserts a survivor.)"""
import hashlib
import json

import numpy as np
import pytest

from _util import ROOT, candidates, needs_lean
from nullius.engine import judge_all
from nullius.packs import PACKS, metals_lattice, metals_magnetic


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


def test_4f_moments_follow_hunds_rules():
    """De Gennes factor and effective moment against the textbook table (Jensen and Mackintosh, table 1.1)."""
    table = {"La": (0, 0), "Ce": (0.18, 2.54), "Pr": (0.80, 3.58), "Nd": (1.84, 3.62), "Sm": (4.46, 0.85),
             "Gd": (15.75, 7.94), "Tb": (10.50, 9.72), "Dy": (7.08, 10.65), "Ho": (4.50, 10.61), "Er": (2.55, 9.58),
             "Tm": (1.17, 7.56), "Yb": (0, 0), "Lu": (0, 0), "Cu": (0, 0), "Fe": (0, 0)}
    for el, (dg, mu) in table.items():
        assert metals_magnetic.moments(el) == pytest.approx((dg, mu), abs=0.006), el
    D = metals_magnetic.load()
    assert int((D["X"]["dG"] > 0).sum()) == 9 and len(D["y"]) == 49


@needs_lean
def test_magnetic_pack_reduces_to_the_lattice_pack_without_moments(tmp_path):
    """A law that ignores the 4f inputs gets the same verdict and numbers in both packs."""
    from nullius.verify import compare
    cands = [c for c in candidates("metals-lattice") if c.id in ("M1", "M5", "M8")]
    a = judge_all(PACKS["metals-lattice"], cands, tmp_path / "a")
    b = judge_all(PACKS["metals-magnetic"], cands, tmp_path / "b")
    assert compare(json.loads(json.dumps(a, default=float)), json.loads(json.dumps(b, default=float))) == []
