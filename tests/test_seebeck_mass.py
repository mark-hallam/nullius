"""The Seebeck-mass pack: exact data and limits, and the improved formula of docs/findings/seebeck-mass.md
(within 0.4%; the pack's own bar of 0.1% is still open)."""
import mpmath as mp
import numpy as np
import pytest
from _util import candidates, needs_lean

from nullius.engine import judge_all
from nullius.packs import PACKS, lorenz_seebeck as ls, seebeck_mass as sm


def test_data_are_the_exact_relation():
    D = sm.load()
    assert len(D["y"]) == 80 and set(D["X"]) == {"S", "n_H", "T"}
    for i in (0, 31, 79):
        s = mp.mpf(float(D["X"]["S"][i])) / mp.mpf(ls.K_E)
        _, q = sm.q_exact(ls.eta_of(s))
        assert D["y"][i] == pytest.approx(sm.prefactor(D["X"]["n_H"][i], D["X"]["T"][i]) * float(q), rel=1e-12)


def test_limits_used_by_the_simulation_gate():
    for s, S, ratio, shape in sm.limits():
        expected = 1 / (4 * np.pi ** 2) if float(s) < 1 else (1 - np.sqrt(2)) / 3
        assert ratio == pytest.approx(1.0, abs=2e-4) and shape == pytest.approx(expected, rel=2e-3)
    q_small = float(sm.q_exact(2000.0)[1])          # Sommerfeld branch of the integral, deep in the metal
    assert q_small == pytest.approx(1.5 ** (2 / 3) / 2000.0, rel=1e-5)


@needs_lean
def test_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["seebeck-mass"], candidates("seebeck-mass"), tmp_path)}
    sim = lambda i: next(g for g in v[i]["gates"] if g["gate"] == "simulation")
    assert v["E4"]["killed_by"] == "formal"                               # wrong power of the carrier density
    assert v["E1"]["killed_by"] == "data"                                  # Snyder et al. 2022: no real value at small S
    assert not v["E2"]["survived"] and not v["E3"]["survived"]            # each branch fails alone
    worst = sim("E6")["checks"][0]["predicted"] - 1
    assert 1e-3 < worst < 4e-3 and not v["E6"]["survived"]                # the improvement: within 0.4%, bar is 0.1%
    assert v["E6"]["gates"][0]["passed"]                                   # Lean: dimensionally homogeneous
    assert v["E7"]["survived"] and sim("E7")["checks"][0]["predicted"] - 1 < 5e-4   # the long form: within 0.05%
