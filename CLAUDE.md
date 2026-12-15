# Nullius: notes for Claude Code

Nullius is a referee for AI-proposed laws of nature. A law must pass three gates, and the first failure kills it:
a Lean 4 proof of dimensional consistency, a χ² test against real measurements (constants fitted on a training
split, scored on held-out data), and first-principles simulation in regimes the data never reached.
Owner: Mark Hallam. Apache 2.0 licence; keep his copyright notice and the NOTICE file's attribution.

## Setup
- `python3 -m pip install -e ".[all]"`
- Lean 4.36.0 via elan, no Mathlib: `curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain leanprover/lean4:v4.36.0`
- NIST hydrogen levels download on first use to `~/.cache/nullius/data`. Never commit or redistribute them.

## Commands
- `python -m pytest -q -n auto tests`: 208 tests, about a minute.
- `nullius verify --scale quick`: about 1 minute. It must PASS before every push.
- `nullius verify --scale full`: about 20 minutes. Run it after any change to `engine.py`, `lean.py`,
  `units.py`, `calibrate.py`, `mutate.py` or a pack, and commit its report to `docs/VERIFICATION.md`.
- `nullius judge <pack> <file.json>`; `nullius loop <pack> --proposer claude-cli`; `nullius-mcp` for Claude Desktop.
- `nullius submit <run> --ledger <clone> --contributor <name>`; `nullius rejudge --ledger <clone> --base origin/main`.
- `nullius contribute [--dry-run] [--json] [--job review/<id>]`: "Lend your AI" (`nullius/contribute.py`): a job from
  stoodfast.com/contribute/jobs.json, run with the person's own AI CLI, checked by the local re-judge, sent as a pull
  request only on their yes. Reviews live in `library/reviews/<spec id>.jsonl`, judged by `ledger.check_reviews`.
- `python scripts/discover.py <pack> --out <dir> --budget <usd>`; add `--finalists 20` to cross-validate survivors.

## Layout
- `nullius/engine.py`: the three gates, ledger and ranking.
- `nullius/lean.py`: the Lean bridge, with two-sided certificates and kernel theorems.
- `nullius/NulliusKernel.lean` (the checker) and `nullius/KernelTheorems.lean` (theorems about the checker).
- `nullius/units.py`: the safe parser. Proposal text is never executed.
- `nullius/packs/`: kepler, blackbody, hydrogen, wiedemann_franz, metals_lattice, metals_magnetic and
  lorenz_seebeck, weighted_mobility, hall_factor, pisarenko, lorenz_scattering (two packs), einstein_relation, bloch_gruneisen, bcs_gap, bcs_critical_field, zt_seebeck and seebeck_mass
  (`_exact.py` is their shared helper; their data are exact theory; the findings are in
  `docs/findings/`),
  plus `data/`
  and `SOURCES.md`.
- `nullius/ledger.py`: v0.2 shared ledger (fingerprint, records, `submit`, `rejudge`); `ledger-template/` is the
  content of the separate `mark-hallam/nullius-ledger` repo. `scripts/discover.py`: multi-session discovery campaign.
- `nullius/testvalues.py` (exact inputs, and a value with how it is known), `nullius/balls.py` (the proof of a value in
  ball arithmetic), `nullius/purecheck.py` (stored pure forms judged again; new test values for them). `nullius pure
  --ledger <clone> --check` judges every stored test value.
- `nullius/verify.py` (the verification campaign), `mutate.py`, `calibrate.py`, `proposer.py`, `mcp_server.py`.
- `docs/`: diagrams (built by `docs/diagram/build.py` from a verification.json), `VERIFICATION.md`, `LEDGER.md`.

## Invariants: do not break these
1. Lean decides and Python only transcribes. Every formal verdict is a Lean theorem (`= true` or `= false`).
   If Lean ever proves both, the run must stop.
2. Known answers (`verify.KNOWN_ANSWERS`) change only for a physics reason, stated in the commit message.
3. Regenerate the golden master (`tests/golden`) only after `verify.compare` shows every difference is understood.
4. A statistical change must keep the data gate calibrated: at full scale, false kills stay consistent with alpha = 0.1%
   (binomial p ≥ 0.001) and null p-values stay uniform (KS p ≥ 0.001).
5. Never weaken a test to make it pass. Find the cause.
6. Every derivative is exact (`Model.d`, SymPy) and every fit is finished to rounding (`engine._polish`), so numbers
   reproduce across processors to about 1e-11. Never add a finite-difference step; `tests/test_numerics.py` guards this.
7. Commit as `Mark Hallam <131664497+mark-hallam@users.noreply.github.com>`. Ask before pushing.

8. A verdict never depends on how a law is written. From the final fit onwards `Model.exact` is on and every
   float64 value is checked against multi-precision arithmetic and replaced where it is not exact to 1e-9.
9. A law with no fitted constant is scored on the held-out rows only whenever the proposer saw the training rows
   (`D["seen_training"]`; `scripts/discover.py` sets it and the ledger record carries it as `protocol`).
10. A test value is computed at the exact decimal printed, never at a float64 rounding of it, and no digit is printed
   that is neither proven nor agreed by two computations. "Proven" only when every step was a ball operation.

## Open work
- The repo is public (Apache 2.0). The `public-guard` pre-push hook scans every push; never bypass it.
- v0.2 ledger, step 1 built (`nullius/ledger.py`). Next: copy `ledger-template/` into `mark-hallam/nullius-ledger`,
  dedupe inside `nullius loop`, the scope-of-a-kill report, `nullius audit`. The design is in `docs/LEDGER.md`.
- Discovery campaigns on `metals-lattice` and `metals-magnetic` (`scripts/discover.py`); results in the README.
- v0.3 materials-design pack: Claude proposes crystals, Lean checks charge balance, data comes from open materials
  databases, and simulation uses machine-learned interatomic potentials.
