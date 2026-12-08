"""Packs built on nullius.packs._exact: the Pisarenko relation and the Lorenz number for other scattering
mechanisms (docs/findings/pisarenko.md, docs/findings/lorenz-other-scattering.md)."""
import mpmath as mp
import numpy as np
import pytest
from _util import candidates, needs_lean

from nullius.engine import judge_all
from nullius.packs import PACKS, bcs_critical_field as bcf, bcs_gap as gap, bloch_gruneisen as bg, einstein_relation as er, lorenz_scattering as lsc, lorenz_seebeck as ls, pisarenko as pk, zt_seebeck as zs

worst = lambda v: next(g for g in v["gates"] if g["gate"] == "simulation")["checks"][0]["predicted"] - 1


def test_pisarenko_data_and_limits():
    D = PACKS["pisarenko"].load()
    assert len(D["y"]) == 80 and set(D["X"]) == {"n", "N_c"}
    for i in (0, 40, 79):
        p = mp.mpf(float(D["X"]["n"][i])) / mp.mpf(float(D["X"]["N_c"][i]))
        s, _ = pk.sp_exact(pk.eta_of_p(p))
        assert D["y"][i] == pytest.approx(float(s) * ls.K_E, rel=1e-12)
    for name, p, S, limit in pk._far():                      # the textbook limits, and how far the truth is from them
        s, lim = S / ls.K_E, limit / ls.K_E
        if p < 1:
            assert (s - lim) / p == pytest.approx((2 - np.sqrt(2)) / 4, rel=1e-3)        # first Pisarenko correction
        else:
            t = (3 * np.sqrt(np.pi) * p / 4) ** (2 / 3)
            assert (s / lim - 1) * t ** 2 == pytest.approx(np.pi ** 2 / 12, rel=1e-2)     # first degenerate correction


def test_lorenz_scattering_data_and_limits():
    for lam, classical in ((1, 3.0), (2, 4.0)):
        pack = PACKS[lsc.NAMES[lam][0]]
        D = pack.load()
        assert len(D["y"]) == 80
        s = mp.mpf(float(D["X"]["S"][37])) / mp.mpf(ls.K_E)
        assert D["y"][37] == pytest.approx(float(lsc.exact_lam(lsc.eta_of(s, lam), lam)[1]) * ls.K_E ** 2, rel=1e-12)
        assert float(lsc.exact_lam(-30, lam)[1]) == pytest.approx(classical, abs=1e-9)
        assert float(lsc.exact_lam(3000, lam)[1]) == pytest.approx(np.pi ** 2 / 3, abs=1e-4)
        ss = [float(lsc.exact_lam(e, lam)[0]) for e in np.linspace(-20, 200, 400)]
        assert np.all(np.diff(ss) < 0)                       # S falls steadily as the band fills: L(S) is single-valued
    # lam = 0 through the same code path reproduces the acoustic relation
    a, b = lsc.exact_lam(0.7, 0), ls.exact(0.7)
    assert float(a[0]) == pytest.approx(float(b[0]), rel=1e-30) and float(a[1]) == pytest.approx(float(b[1]), rel=1e-30)


@needs_lean
def test_pisarenko_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["pisarenko"], candidates("pisarenko"), tmp_path)}
    assert v["P3"]["killed_by"] == "formal"                              # log of a density: Lean refutes it
    assert v["P1"]["killed_by"] == "data" and v["P2"]["killed_by"] == "data"     # the two textbook formulas
    assert not v["P4"]["survived"] and not v["P5"]["survived"]
    assert v["P6"]["survived"] and worst(v["P6"]) < 5e-4
    approach = [c for c in v["P6"]["gates"][2]["checks"] if "approach" in c["name"]]
    assert len(approach) == 4 and all(abs(c["predicted"] - 1) < 1e-3 for c in approach)


@needs_lean
@pytest.mark.parametrize("lam,bound", [(1, 2e-4), (2, 7e-4)])
def test_lorenz_scattering_verdicts(tmp_path, lam, bound):
    name = lsc.NAMES[lam][0]
    v = {x["id"][2:]: x for x in judge_all(PACKS[name], candidates(name), tmp_path)}
    assert v["4"]["killed_by"] == "formal"
    assert v["1"]["killed_by"] == "data"                                 # the acoustic formula's shape, even refitted
    assert v["2"]["killed_by"] == "data" and v["3"]["killed_by"] == "data"
    assert not v["5"]["survived"] and not v["6"]["survived"]
    assert v["7"]["survived"] and worst(v["7"]) < bound


def test_einstein_relation_data_and_limits():
    D = PACKS["einstein-relation"].load()
    assert len(D["y"]) == 80 and set(D["X"]) == {"n", "N_c", "T"}
    i = 51
    u = mp.mpf(float(D["X"]["n"][i])) / mp.mpf(float(D["X"]["N_c"][i]))
    _, R = er.ur_exact(er.eta_of_u(u))
    assert D["y"][i] == pytest.approx(float(R) * ls.KB * D["X"]["T"][i] / ls.QE, rel=1e-12)
    kT = ls.KB * er.T0 / ls.QE
    for name, u, y, limit in er._far():
        if u < 1:
            assert (y / kT - 1) / u == pytest.approx(np.sqrt(2) / 4, rel=1e-3)           # Joyce-Dixon first term
        else:
            v = (3 * np.sqrt(np.pi) * u / 4) ** (2 / 3)
            assert (y / kT - 2 * v / 3) * v == pytest.approx(np.pi ** 2 / 18, rel=1e-2)   # first Sommerfeld correction


@needs_lean
def test_einstein_relation_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["einstein-relation"], candidates("einstein-relation"), tmp_path)}
    assert v["D3"]["killed_by"] == "formal"                              # a density added to a number
    assert v["D1"]["killed_by"] == "data" and v["D2"]["killed_by"] == "data"
    assert not v["D4"]["survived"] and not v["D5"]["survived"]
    assert v["D6"]["survived"] and worst(v["D6"]) < 5e-4


def test_bloch_gruneisen_integral_and_limits():
    assert float(bg.j5(40)) == pytest.approx(bg.J5_INF, rel=1e-9)                    # 120 zeta(5)
    assert float(bg.j5(mp.mpf("0.01"))) == pytest.approx(0.01 ** 4 / 4 * (1 - 0.01 ** 2 / 18), rel=1e-9)
    x = mp.mpf("0.999999")                                                            # the two branches of j5 agree
    assert float(bg.j5(x)) == pytest.approx(float(bg.j5(1)), rel=1e-5)
    direct = mp.quad(lambda t: t ** 5 / (mp.expm1(t) * -mp.expm1(-t)), [0, 1, 3])
    assert float(bg.j5(3)) == pytest.approx(float(direct), rel=1e-14)
    assert len(PACKS["bloch-gruneisen"].load()["y"]) == 80


@needs_lean
def test_bloch_gruneisen_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["bloch-gruneisen"], candidates("bloch-gruneisen"), tmp_path)}
    assert v["B3"]["killed_by"] == "formal"                              # T used without Theta
    assert v["B1"]["killed_by"] == "data" and v["B2"]["killed_by"] == "data"
    assert not v["B4"]["survived"] and not v["B5"]["survived"]
    assert v["B6"]["survived"] and worst(v["B6"]) < 1e-4                 # within 0.01% at every temperature


def test_bcs_gap_exact_solver():
    t, d = gap.point("0.05")                                                    # near T_c: the square-root law
    assert float(d) == pytest.approx(float(mp.sqrt(8 * mp.exp(2 * mp.euler) / (7 * mp.zeta(3)) * (1 - t))), rel=2e-3)
    t, d = gap.point(20)                                                        # low temperature: the exponential law
    a = mp.pi * mp.exp(-mp.euler)
    assert float(1 - d) == pytest.approx(float(mp.sqrt(2 * mp.pi * t / a) * mp.exp(-a / t)), rel=2e-2)
    lo, hi = gap.point("2.999999"), gap.point("3.000001")                       # the two representations join at z = 3
    assert float(hi[1] - lo[1]) == pytest.approx(1.4e-7, rel=0.05) and lo[0] > hi[0]
    z = mp.mpf(1)                                                               # the gap equation itself, by quadrature
    t, d = gap.point(z)
    integral = mp.quad(lambda y: 1 / (mp.sqrt(y * y + z * z) * (mp.exp(mp.sqrt(y * y + z * z)) + 1)), [0, 1, 4, 20, 80])
    assert float(mp.log(1 / d)) == pytest.approx(float(2 * integral), rel=1e-12)
    assert len(PACKS["bcs-gap"].load()["y"]) == 80


@needs_lean
def test_bcs_gap_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["bcs-gap"], candidates("bcs-gap"), tmp_path)}
    assert v["G3"]["killed_by"] == "formal"                              # T_c left out
    assert all(v[k]["killed_by"] == "data" for k in ("G1", "G2", "G4"))  # tanh, square root, Langmann-Triola
    assert not v["G5"]["survived"] and not v["G6"]["survived"]
    assert v["G7"]["survived"] and worst(v["G7"]) < 1.1e-4               # within 0.011% at every temperature


def test_bcs_critical_field_exact_solver():
    t, h = bcf.point("0.05")                                                    # near T_c: slope and first correction
    slope = mp.sqrt(8 * mp.exp(2 * mp.euler) / (7 * mp.zeta(3)))
    assert float(h) == pytest.approx(float(slope * (1 - t) * (1 - mp.mpf("0.2729957") * (1 - t))), rel=1e-6)
    t, h = bcf.point(60)                                                        # low temperature: 1 - (e^(2 gamma)/3) t^2
    assert float(1 - h) == pytest.approx(float(mp.exp(2 * mp.euler) / 3 * t * t), rel=1e-3)   # the next term is t^4
    lo, hi = bcf.point("7.999999"), bcf.point("8.000001")                       # the two representations join at z = 8
    assert abs(float(hi[1] - lo[1])) < 1e-6 and lo[0] > hi[0]
    z = mp.findroot(lambda q: bcf.point(q)[0] - mp.mpf("0.5"), mp.mpf("3.33"))    # h(0.5) from an entropy integral by other code
    assert float(bcf.point(z)[1]) == pytest.approx(0.72306187, abs=2e-8)
    assert len(PACKS["bcs-critical-field"].load()["y"]) == 80


@needs_lean
def test_bcs_critical_field_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["bcs-critical-field"], candidates("bcs-critical-field"), tmp_path)}
    assert v["C3"]["killed_by"] == "formal"                              # T_c left out
    assert all(v[k]["killed_by"] == "data" for k in ("C1", "C2", "C4"))  # parabola, linear law, two-term series
    assert not v["C6"]["survived"] and not v["C7"]["survived"]           # each branch fails alone
    assert v["C7"]["gates"][0]["passed"]                                 # ... but not for its units: sqrt(x**2) is certified
    assert v["C5"]["survived"] and 1e-4 < worst(v["C5"]) < 1.5e-4        # the first candidate: within 0.013%
    assert v["C8"]["survived"] and worst(v["C8"]) < 2e-5                 # short form: within 0.002%
    assert v["C9"]["survived"] and worst(v["C9"]) < 6e-6                 # within 0.0006% at every temperature


def test_zt_exact_relation_and_limits():
    s, z = zs.zt_exact(-9, 0.4)                                             # lightly doped: zT -> B s^2 exp(2 - s)
    assert float(z) == pytest.approx(float(mp.mpf("0.4") * s ** 2 * mp.exp(2 - s)), rel=2e-3)
    s, z = zs.zt_exact(400, 0.4)                                            # metal: zT -> 3 s^2/pi^2
    assert float(z) == pytest.approx(float(3 * s ** 2 / mp.pi ** 2), rel=2e-2)
    s, ell = ls.exact(mp.mpf(1))                                            # the identity zT = s^2/(g/B + L)
    g = 1 / mp.log1p(mp.e)
    assert float(zs.zt_exact(1, 0.7)[1]) == pytest.approx(float(s ** 2 / (g / mp.mpf("0.7") + ell)), rel=1e-14)
    assert len(PACKS["zt-seebeck"].load()["y"]) == 80


@needs_lean
def test_zt_verdicts(tmp_path):
    v = {x["id"]: x for x in judge_all(PACKS["zt-seebeck"], candidates("zt-seebeck"), tmp_path)}
    assert v["Z4"]["killed_by"] == "formal"                              # S used without k_B/e
    assert v["Z1"]["killed_by"] == "data" and 0.03 < worst(v["Z1"]) < 0.04   # Heo et al. 2026, Eq. 7: 3.6% on this grid
    assert not v["Z5"]["survived"] and not v["Z6"]["survived"]           # replacing one factor is not enough
    assert v["Z7"]["survived"] and worst(v["Z7"]) < 6e-4                 # within 0.06% for every S and B


@pytest.mark.parametrize("script", ["verify_bcs_superfluid_density.py", "verify_bcs_specific_heat.py"])
def test_gap_corollary_scripts(script):
    """The clean-limit superfluid density and the specific heat from the gap formula: each script asserts its numbers."""
    import subprocess
    import sys
    from pathlib import Path
    out = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "scripts" / script)],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "all assertions passed" in out.stdout, out.stdout[-500:] + out.stderr[-500:]
