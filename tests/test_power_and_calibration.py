"""The referee measured: mutation testing (power) and Monte Carlo calibration (false kills)."""
import pytest
import sympy as sp
from _util import PACK_NAMES, needs_lean, run_seed

from nullius import calibrate, mutate
from nullius.engine import Candidate, Model
from nullius.packs import PACKS
from nullius.verify import MUTATION_PACKS


@needs_lean
@pytest.mark.parametrize("pack_name", PACK_NAMES)
def test_mutants_are_killed(pack_name, tmp_path):
    seed = run_seed("mutate" + pack_name)
    r = mutate.run(PACKS[pack_name], n=40, seed=seed, outdir=tmp_path)
    assert r["judged"] >= 25, r
    if pack_name in MUTATION_PACKS:  # (the Wiedemann-Franz law itself fails the real metals data)
        assert r["control_survived"], f"seed={seed}: the unmutated law was killed in the mutant batch"
    assert not r["formal_undecided"], f"seed={seed}: Lean left mutants undecided {r['formal_undecided'][:3]}"
    # the only tolerated survivors are tiny whole-law rescalings below the pack's resolution
    blind = [s for s in r["survivors"] if s["mutation"] not in ("scale whole law by 1.001", "scale whole law by 1.01")]
    assert not blind, f"seed={seed}: unexpected surviving mutants {blind}"
    assert r["kill_rate"] >= 0.9, f"seed={seed}: {r['kill_rate']}"


def test_equivalence_detector():
    pack = PACKS["kepler"]
    base = Model(pack, Candidate("b", "b", pack.reference)).expr
    X = mutate._sample_inputs(pack, pack.load(), __import__("numpy").random.default_rng(0))
    same = Model(pack, Candidate("s", "s", "sqrt(4*pi**2*a**3/(G*M+G*m))")).expr
    assert mutate.equivalent(pack, base, same, X)
    assert not mutate.equivalent(pack, base, base * sp.Rational(1001, 1000), X)


BIG_ERROR = {"kepler": 0.1, "blackbody": 0.01, "hydrogen": 0.001, "wiedemann-franz": 0.3}


@pytest.mark.parametrize("pack_name", PACK_NAMES)
def test_calibration_false_kills_and_power(pack_name):
    seed = run_seed("calibrate" + pack_name)
    big = BIG_ERROR[pack_name]
    r = calibrate.run(PACKS[pack_name], n=60, seed=seed, deltas=(0.0, big))
    assert r["false_kill_rate"] <= 0.05, f"seed={seed}: true law wrongly killed {r['false_kill_rate']:.0%}"
    assert r["kill_rate_by_error"][f"{big:g}"] >= 0.95, f"seed={seed}: {r}"
