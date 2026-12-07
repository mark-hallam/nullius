"""The Hall-factor pack: exact data and limits, the published forms die, the closed forms of
docs/findings/hall-factor.md survive, and the independent verification script passes."""
import importlib.util

import mpmath as mp
import numpy as np
import pytest
from _util import ROOT, candidates, needs_lean

from nullius.engine import judge_all
from nullius.packs import PACKS, hall_factor as hf, lorenz_seebeck as ls


def test_data_are_the_exact_relation():
    D = hf.load()
    assert len(D["y"]) == 80 and 1.0 < D["y"].min() and D["y"].max() < hf.R_CLASSICAL
    for i in (0, 29, 79):
        s = mp.mpf(float(D["X"]["S"][i])) / mp.mpf(ls.K_E)
        assert D["y"][i] == pytest.approx(float(hf.r_exact(ls.eta_of(s))[1]), rel=1e-13)


def test_limits_used_by_the_simulation_gate():
    for s, S, r, shape in hf.limits():
        expected = 3 / (4 * np.pi ** 2) if float(s) < 1 else 1 - 3 * np.sqrt(2) / 4
        assert shape == pytest.approx(expected, rel=2e-3)
    assert float(hf.r_exact(2000.0)[1]) == pytest.approx(1.0, abs=1e-5)            # Sommerfeld branch, deep in the metal
    assert float(hf.r_exact(-30.0)[1]) == pytest.approx(hf.R_CLASSICAL, rel=1e-10)


@needs_lean
def test_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["hall-factor"], candidates("hall-factor"), tmp_path)}
    worst = lambda i: next(g for g in v[i]["gates"] if g["gate"] == "simulation")["checks"][0]["predicted"] - 1
    assert v["R4"]["killed_by"] == "formal"                                # S used without k_B/e: Lean refutes it
    assert v["R1"]["killed_by"] == "data" and worst("R1") > 5e-3           # the 2022 sigmoid
    assert v["R2"]["killed_by"] == "data" and v["R3"]["killed_by"] == "data"
    assert not v["R5"]["survived"] and not v["R6"]["survived"]            # each branch fails alone
    assert v["R7"]["survived"] and worst("R7") < 4e-4                      # short form: within 0.04%
    assert v["R8"]["survived"] and worst("R8") < 7e-5                      # precise form: within 0.007%


def test_independent_verification_script():
    spec = importlib.util.spec_from_file_location("verify_hf_law", ROOT / "scripts" / "verify_hall_factor_law.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
