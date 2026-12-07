import json
import os
import random
from pathlib import Path

import pytest

from nullius import lean
from nullius.engine import Candidate

ROOT = Path(__file__).resolve().parent.parent
needs_lean = pytest.mark.skipif(lean.lean_binary() is None, reason="Lean not installed")
PACK_NAMES = ["kepler", "blackbody", "hydrogen", "wiedemann-franz"]


def candidates(pack_name):
    spec = json.loads((ROOT / "candidates" / (pack_name.replace("-", "_") + ".json")).read_text())
    return [Candidate.from_dict(c, c["id"]) for c in spec["candidates"]]


def run_seed(salt: str) -> int:
    """Fresh randomness every run (reproducible via NULLIUS_SEED); printed on failure by pytest."""
    base = int(os.environ.get("NULLIUS_SEED", random.SystemRandom().randrange(2 ** 31)))
    return (base + sum(map(ord, salt))) % (2 ** 31)
