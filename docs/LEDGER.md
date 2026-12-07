# Nullius Ledger: the crowd-sourced record (v0.2)

![How the ledger works](ledger-design.png)

**Goal:** keep every law anyone tries with Nullius, so that no one re-tries a dead law, survivors accumulate
independent evidence, and contributors get credit. Nobody's word is taken, including the contributor's own
machine: every record is re-judged before it is accepted.

## Where it lives
A separate public GitHub repository, `mark-hallam/nullius-ledger`, holding append-only JSON Lines files:
`ledger/<pack>/<first two hex digits of the fingerprint>.jsonl`. Git history is the audit trail. There's no server
and no running cost, anyone can fork or audit it, and snapshots go to Zenodo for a citable DOI. Move to Postgres,
keeping git as the audit log, only if the ledger grows past about a million records.

## One record per law
`fingerprint`, `pack`, `expression`, `params` (units and guesses), `verdict` (`survived` or the gate that killed it,
with the reason), every gate's numbers (χ², dof, p, fitted constants, simulation checks), `certificate` (the Lean
theorem proved and the sha256 of the certificate file), `versions` (Nullius commit, Lean, data sha256s),
`contributor`, `proposer` (the model) and `time`.

**Fingerprint:** sha256 of the pack, the pack's data hashes, the declared units of the fitted constants and the
*values of the law* at three fixed points, computed with 60 significant digits and rounded to 40. Every declared
quantity gets a fixed pseudo-random value derived from its name, so equal functions always agree and unequal ones
agree by accident with negligible probability. The same law written differently, such as `a**3/(G*M)` and
`a*a*a/(M*G)`, or `tanh(log(x)/2)` and `(x-1)/(x+1)`, gets the same fingerprint, and so does a law whose fitted
constants are renamed or reordered. (The first design used SymPy's canonical form; rewriting formulas cannot
recognise identities like the second one, evaluating them can.) On the first 320 laws Claude proposed for the four
physics packs, 80 orbital laws had 10 distinct fingerprints: 67 were Newton's law rewritten. Not recognised: a
reparametrisation (`c` versus `2*c`) or an identity between constants (`h` versus `2*pi*hbar`).

**One law, two verdicts.** If two records share a fingerprint but not a verdict, both reproduce and the referee is
at fault: the two ways of writing the law are being computed differently. CI flags it. The first case found:
Planck's law written with `cosh(x) - 1` loses all its digits at small x and was killed by simulation.

## Flow
1. **Contribute:** `nullius loop` pulls the ledger first. Proposals whose fingerprint is already known are skipped
   before any tokens are spent, and Claude is told what died in this pack and why.
2. **Judge locally:** the three gates run on the contributor's machine, which writes the records and certificates.
3. **Submit:** `nullius submit <run>` opens a pull request adding the records. Records are data only, never code.
4. **Re-judge in CI:** a GitHub Actions workflow with read-only permissions, taken from the ledger's own main branch
   so that a pull request cannot alter it, installs the *pinned Nullius release* (never code from the pull request) and re-judges every record from scratch. Each record must reproduce under
   `nullius.verify.compare` tolerances, and `nullius verify --scale quick` must pass on the same runner.
   - Reproduces, and the fingerprint is new: the record is merged.
   - Reproduces, and the fingerprint is known: it's merged as an independent replication of the existing entry.
   - Doesn't reproduce: not merged. CI comments with the differences.
5. **Validators:** anyone can run `nullius audit`, which re-judges a random sample of records plus every survivor on
   their own machine and submits a signed attestation. Each survivor shows how many independent machines
   reproduced it, so trust doesn't rest on GitHub's runners alone.
6. **Public site:** a GitHub Pages site built from the ledger shows survivors ranked per pack (by BIC), kill
   statistics, and credit for contributors (laws judged, survivors found, validations run).
7. **Science moves:** when a pack's data or Nullius itself changes version, CI re-judges the whole ledger and appends
   new versioned verdicts, so a law can die later. Nothing is edited or deleted.

## Scope of a kill
A law killed by the data gate is re-judged on fixed, pre-declared subsets of the pack's data (for the metals
packs: by periodic-table block, so "without the rare earths" is one subset). The record then says whether the law
is wrong everywhere or survives in a narrower scope, and names that scope. Subsets are declared in the pack before
any fitting, never chosen after seeing which points failed, and each subset verdict carries its own chi2 and p.
A law that survives only in a subset is still recorded as killed for the pack's full question.

## Safety
- Proposal text is parsed, never executed (`nullius.units.parse`).
- CI uses the pinned referee, so a pull request can't change the judge.
- Only CI can merge, on a protected branch, and records are size-limited and rate-limited per contributor.

## Build plan
1. **Built:** record format, fingerprint, `nullius submit`, `nullius rejudge` and the CI workflow
   (`nullius/ledger.py`, `ledger-template/`, `tests/test_ledger.py`). The workflow pins the `v0.2.0` release;
   `ledger-template/` is the content of the ledger repository.
2. Dedupe inside `nullius loop`, the scope-of-a-kill report, plus `nullius audit` with attestations.
3. Leaderboard site and Zenodo snapshots.
