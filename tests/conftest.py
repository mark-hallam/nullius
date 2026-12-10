import os
import tempfile

import pytest


def pytest_configure(config):
    # A fresh Lean cache for every test session (and every xdist worker), so each run
    # re-proves every law with the Lean kernel instead of reading earlier results.
    if "NULLIUS_CACHE" not in os.environ:
        os.environ["NULLIUS_CACHE"] = tempfile.mkdtemp(prefix="nullius-cache-")


@pytest.fixture(autouse=True)
def _no_pull_request_author(monkeypatch):
    # GitHub Actions sets GITHUB_ACTOR; a re-judge with a base would then require every test record's contributor
    # to be that login. Tests that check the rule pass the author explicitly.
    monkeypatch.delenv("GITHUB_ACTOR", raising=False)
    monkeypatch.delenv("NULLIUS_PR_AUTHOR", raising=False)
