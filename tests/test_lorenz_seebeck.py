"""The Lorenz-number pack: the data are exact theory, the published formula dies, the closed form of
docs/findings/lorenz-seebeck.md survives, and the independent verification script passes."""
import importlib.util

import mpmath as mp
import numpy as np
import pytest
from _util import ROOT, candidates, needs_lean

from nullius.engine import judge_all
from nullius.packs import PACKS, lorenz_seebeck as ls


def test_data_are_the_exact_relation():
    D = ls.load()
    assert len(D["y"]) == 80 and int(D["train"].sum()) == 40
    assert D["X"]["S"][0] == pytest.approx(2e-6) and D["X"]["S"][-1] == pytest.approx(1200e-6)
    for i in (0, 17, 40, 79):                                  # recomputed from Fermi-Dirac integrals
        s = mp.mpf(float(D["X"]["S"][i])) / mp.mpf(ls.K_E)
        _, ell = ls.exact(ls.eta_of(s))
        assert D["y"][i] == pytest.approx(float(ell) * ls.K_E ** 2, rel=1e-13)


def test_limits_used_by_the_simulation_gate():
    for name, S, ell, shape in ls.limits():
        if "non-degenerate" in name:
            assert ell == pytest.approx(2.0, abs=1e-8) and shape == pytest.approx(float(mp.e ** 2 / 4), rel=1e-6)
        else:
            assert ell == pytest.approx(float(mp.pi ** 2 / 3), abs=2e-6) and shape == pytest.approx(1.0, rel=1e-6)
    S, L = ls.dense()
    assert len(S) == 400 and np.all(np.diff(S) <= 0) and L.min() > 2 * ls.K_E ** 2 * (1 - 1e-12)


@needs_lean
def test_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["lorenz-seebeck"], candidates("lorenz-seebeck"), tmp_path)}
    worst = lambda i: next(g for g in v[i]["gates"] if g["gate"] == "simulation")["checks"][0]["predicted"] - 1
    assert v["L4"]["killed_by"] == "formal"
    assert v["L1"]["killed_by"] == "data" and worst("L1") > 0.03        # Kim et al. 2015, even refitted: > 3% off
    assert v["L2"]["killed_by"] == "data" and v["L3"]["killed_by"] == "data"
    assert v["L7"]["survived"] and worst("L7") < 6e-4                    # the closed form: within 0.06% everywhere
    assert v["L8"]["survived"] and worst("L8") < 6e-4
    assert v["L9"]["killed_by"] == "simulation" and worst("L9") < 1e-3   # accurate, but the wrong classical approach
    assert not v["L10"]["survived"] and not v["L11"]["survived"]         # each exact branch fails alone
    assert v["L12"]["survived"] and worst("L12") < 5e-5                   # the long form: within 0.005%


def test_independent_verification_script():
    spec = importlib.util.spec_from_file_location("verify_lorenz_law", ROOT / "scripts" / "verify_lorenz_law.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
