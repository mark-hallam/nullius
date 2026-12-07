"""Differential testing: the Lean kernel and the independent Python dimension checker must agree
on hundreds of freshly generated random laws every run. Lean decides each law on its own (it proves
either `homogeneous = true` or `homogeneous = false`); Python's verdict is only compared afterwards."""
from _util import needs_lean, run_seed

from nullius import lean
from nullius.verify import random_cases

N_LAWS = 300


@needs_lean
def test_lean_and_python_agree_on_random_laws(tmp_path):
    seed = run_seed("differential")
    cases, unsupported = random_cases(N_LAWS, seed)
    results = lean.check_many([c["body"] for c in cases], tmp_path)
    undecided = [(str(c["expr"]), out[:300]) for c, (h, out) in zip(cases, results) if h is None]
    disagreements = [(str(c["expr"]), str(c["target"]), h) for c, (h, _) in zip(cases, results)
                     if h is not None and h != c["python"]]
    n_true = sum(h is True for h, _ in results)
    assert unsupported <= 0.1 * N_LAWS, f"too many laws Lean cannot transcribe ({unsupported}); seed={seed}"
    assert 0.15 < n_true / len(cases) < 0.85, f"unbalanced sample ({n_true}/{len(cases)} homogeneous); seed={seed}"
    assert not undecided, f"Lean could not decide (seed={seed}): {undecided[:3]}"
    assert not disagreements, f"Lean and Python disagree (seed={seed}): {disagreements[:3]}"
