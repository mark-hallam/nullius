import os
import tempfile


def pytest_configure(config):
    # A fresh Lean cache for every test session (and every xdist worker), so each run
    # re-proves every law with the Lean kernel instead of reading earlier results.
    if "NULLIUS_CACHE" not in os.environ:
        os.environ["NULLIUS_CACHE"] = tempfile.mkdtemp(prefix="nullius-cache-")
