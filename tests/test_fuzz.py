"""Fuzzing: random text and random token soup must never crash, hang or slip through."""
import time

import sympy as sp
from _util import needs_lean, run_seed
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nullius.engine import Candidate, judge_many
from nullius.packs import PACKS
from nullius.units import DimError, parse

SYMS = {n: sp.Symbol(n, positive=True) for n in ("a", "M", "m", "G", "e")}
TOKENS = ["a", "M", "m", "G", "e", "pi", "2", "3", "0.5", "1e3", "9", "**", "*", "/", "+", "-", "(", ")",
          "sqrt(", "exp(", "log(", "sin(", ",", "^", "x", "__", ".", "[", "'", "1e999", "99999999999"]


@settings(max_examples=300, deadline=2000, suppress_health_check=[HealthCheck.too_slow])
@given(st.text(max_size=120))
def test_random_text_never_crashes(text):
    t = time.time()
    try:
        assert isinstance(parse(text, SYMS), sp.Basic)
    except DimError:
        pass
    assert time.time() - t < 2


@settings(max_examples=400, deadline=2000, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.sampled_from(TOKENS), max_size=40))
def test_token_soup_never_crashes(tokens):
    t = time.time()
    try:
        assert isinstance(parse("".join(tokens), SYMS), sp.Basic)
    except DimError:
        pass
    assert time.time() - t < 2


@needs_lean
def test_referee_survives_a_batch_of_garbage(tmp_path):
    import random
    rng = random.Random(run_seed("garbage"))
    laws = ["".join(rng.choice(TOKENS + ["nu", "T", "h", "c", "k_B"]) for _ in range(rng.randint(1, 25)))
            for _ in range(60)]
    verdicts = judge_many(PACKS["blackbody"], [Candidate(f"G{i}", "garbage", s) for i, s in enumerate(laws)],
                          PACKS["blackbody"].load(), tmp_path)
    assert len(verdicts) == 60
    for v in verdicts:  # garbage may not survive: Planck is the only law that fits the CMB
        assert v["survived"] is False or "exp" in v["expression"], v
