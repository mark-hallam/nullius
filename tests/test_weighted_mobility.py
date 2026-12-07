"""The weighted-mobility pack: exact data, the published formula dies, the closed form of
docs/findings/weighted-mobility.md survives, and the independent verification script passes."""
import importlib.util

import mpmath as mp
import numpy as np
import pytest
from _util import ROOT, candidates, needs_lean

from nullius.engine import judge_all
from nullius.packs import PACKS, lorenz_seebeck as ls, weighted_mobility as wm


def test_data_are_the_exact_relation():
    D = wm.load()
    assert len(D["y"]) == 80 and set(D["X"]) == {"S", "sigma", "T"}
    for i in (0, 23, 41, 79):
        s = mp.mpf(float(D["X"]["S"][i])) / mp.mpf(ls.K_E)
        _, g = wm.g_exact(ls.eta_of(s))
        assert D["y"][i] == pytest.approx(wm.prefactor(D["X"]["sigma"][i], D["X"]["T"][i]) * float(g), rel=1e-12)


def test_limits_used_by_the_simulation_gate():
    for s, S, g, shape in wm.limits():
        assert shape == pytest.approx(1.0 if float(s) < 1 else -1 / 72, rel=1e-3)
    assert len(wm.dense()[0]) == 400


@needs_lean
def test_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["weighted-mobility"], candidates("weighted-mobility"), tmp_path)}
    worst = lambda i: next(g for g in v[i]["gates"] if g["gate"] == "simulation")["checks"][0]["predicted"] - 1
    assert v["W4"]["killed_by"] == "formal"                              # wrong power of temperature: Lean refutes it
    assert v["W1"]["killed_by"] == "data" and worst("W1") > 0.03         # Snyder et al. 2020
    assert not v["W2"]["survived"] and not v["W3"]["survived"]           # each exact branch fails alone
    assert v["W5"]["survived"] and worst("W5") < 7e-4                    # the closed form
    assert v["W6"]["survived"] and worst("W6") < 8e-4


def test_independent_verification_script():
    spec = importlib.util.spec_from_file_location("verify_wm_law", ROOT / "scripts" / "verify_weighted_mobility_law.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
