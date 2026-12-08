"""nullius hunt: keep looking for findings until told to stop.

One round at a time, over every problem (or the ones named), for as long as it is allowed to run:

  1. pick the problem: the one with the fewest rounds so far, skipping problems that have gone `plateau` rounds
     without a better law (when every problem has plateaued, all are woken again: the hunt never gives up);
  2. one round of the loop: the AI is told the problem, the bar to beat, everything already in the shared ledger
     and every verdict so far, proposes laws, and the referee judges them;
  3. a survivor that beats BOTH the formula in use AND the best law on record is a candidate finding. It is not
     reported until it has also passed:
       - the extra checks (nullius.scrutiny: swapped and resampled splits, 50-digit re-evaluation), and
       - the prior-art check (nullius.priorart: the shared ledger, open paper indexes, a reviewer AI that searches);
     then it is written to <out>/findings/, the --on-finding command runs, and with --submit it is sent to the
     shared ledger as a pull request, where CI judges it again from scratch and repeats the extra checks.

Persistence: state is saved after every round, so a stopped hunt resumes where it was. A usage limit, rate limit
or network failure is waited out (5 minutes, doubling to an hour) rather than ending the hunt. It stops only at
--max-hours, --max-rounds, Ctrl-C, or when a file named STOP appears in the output folder.

Nothing is posted anywhere public by the hunt. A finding still needs a person to read the prior-art sources.
"""
from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import time
from pathlib import Path

from .engine import Candidate, Pack

LIMIT_WORDS = ("usage limit", "rate limit", "rate_limit", "overloaded", "429", "529", "limit reached", "quota",
               "credit balance", "too many requests", "timed out", "timeout", "connection", "network", "resolve host")
FATAL_WORDS = ("not logged in", "/login", "no_credential", "invalid api key", "invalid x-api-key", "authentication",
               "permission denied", "no such file", "command not found")
WAIT_FIRST, WAIT_MAX = 300, 3600


class CannotPropose(Exception):
    """The proposer cannot run at all (not signed in, not installed): waiting will not fix it."""


def largest_error(gates: list[dict]) -> float | None:
    """The referee's largest relative error on the exact test grid, if the problem measures one (as the site)."""
    for g in gates:
        if g["gate"] == "simulation":
            for c in g.get("checks", []):
                if c["name"].startswith("largest error"):
                    v = c["predicted"]
                    return v - 1 if isinstance(v, (int, float)) and math.isfinite(v) else math.inf
    return None


def standing(ledger_dir: Path | None, pack: Pack) -> dict:
    """The formula in use and the best law on record for a problem, from the shared ledger."""
    out = {"in_use": None, "in_use_name": None, "best": None, "best_expression": None, "survivors": [],
           "in_use_params": None}
    if ledger_dir is None:
        return out
    from . import ledger
    meta = Path(ledger_dir) / "site" / "problems.json"
    p = json.loads(meta.read_text()).get("problems", {}).get(pack.name, {}) if meta.exists() else {}
    in_use = set(p.get("in_use", []))
    out["in_use_name"] = p.get("in_use_name")
    for r in ledger.read(Path(ledger_dir), pack.name):
        e = largest_error(r.get("gates", []))
        if e is None:
            continue
        if r["id"] in in_use and (out["in_use"] is None or e < out["in_use"]):
            out["in_use"], out["in_use_params"] = e, len(r.get("params") or {})
        if r["survived"]:
            out["survivors"].append((e, len(r.get("params") or {})))
            if out["best"] is None or e < out["best"]:
                out["best"], out["best_expression"] = e, r["expression"]
    return out


MARGIN = 2.0      # a finding must be at least this many times more accurate than the law it replaces


def bar_for(st: dict, n_params: int) -> float | None:
    """The error a law with n_params fitted constants must beat, or 0.0 when it cannot be a finding at all.

    A finding may use no more fitted constants than the formula in use (adding tuned constants to a known formula is
    curve fitting, not a discovery), and must beat every law on record that uses no more fitted constants than it
    does. None when nothing on record is as simple."""
    k_ref = st.get("in_use_params")
    if k_ref is not None and n_params > k_ref:
        return 0.0
    errs = [e for e, k in st.get("survivors", []) if k <= n_params]
    return min(errs) if errs else None


def goal_text(st: dict) -> str | None:
    parts = []
    if st["in_use"] is not None and math.isfinite(st["in_use"]):
        parts.append(f"the formula in use ({st['in_use_name'] or 'on record'}) is off by up to {st['in_use']:.3%}")
    if st["best"] is not None:
        parts.append(f"the best law on record is off by up to {st['best']:.4%}: {st['best_expression']}")
    if not parts:
        return None
    return "; ".join(parts) + (f". A finding must survive every gate and be at least {MARGIN:g} times more accurate than both, "
                               "using no more fitted constants than the formula in use. Adding tuned constants to a known "
                               "formula does not count; better structure (exact limits, exact series terms) does.")


def is_fatal(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, FileNotFoundError) or any(w in text for w in FATAL_WORDS)


def is_limit(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(w in text for w in LIMIT_WORDS)


class Hunt:
    def __init__(self, packs: list[Pack], outdir: Path, backend, ledger_dir: Path | None = None, per_round: int = 6,
                 plateau: int = 5, reviewer=None, do_search: bool = True, on_finding: str | None = None,
                 submit_contributor: str | None = None, proposer_name: str = "unknown",
                 sleep=time.sleep, clock=time.time, log=print):
        self.packs = {p.name: p for p in packs}
        self.out = Path(outdir)
        self.backend, self.ledger_dir, self.per_round, self.plateau = backend, ledger_dir, per_round, plateau
        self.reviewer, self.do_search, self.on_finding = reviewer, do_search, on_finding
        self.contributor, self.proposer_name = submit_contributor, proposer_name
        self.sleep, self.clock, self.log = sleep, clock, log
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else \
            {"packs": {}, "rounds": 0, "findings": 0, "waits": 0}
        for name in self.packs:
            self.state["packs"].setdefault(name, {"rounds": 0, "best": None, "since_better": 0, "failures": 0})

    # --------------------------------------------------------------- bookkeeping
    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def note(self, event: dict):
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.out / "hunt.log.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}) + "\n")

    def pick(self) -> str:
        st = self.state["packs"]
        awake = [n for n in self.packs if st[n]["since_better"] < self.plateau]
        if not awake:                                  # every problem has plateaued: wake them all and go on
            for n in self.packs:
                st[n]["since_better"] = 0
            awake = list(self.packs)
            self.note({"event": "all problems plateaued; starting a fresh pass"})
        return min(awake, key=lambda n: (st[n]["rounds"], n))

    # ------------------------------------------------------------------- a round
    def round(self, name: str) -> list[dict]:
        from .proposer import run_loop
        pack, ps = self.packs[name], self.state["packs"][name]
        st = standing(self.ledger_dir, pack)
        st["survivors"] += [tuple(x) for x in ps.get("survivors", [])]      # this hunt's own survivors count too
        if ps["best"] is not None and (st["best"] is None or ps["best"] < st["best"]):
            st["best"], st["best_expression"] = ps["best"], ps.get("best_expression")
        r = ps["rounds"] + 1
        history = run_loop(pack, r, self.per_round, self.out / name, self.backend, ledger_dir=self.ledger_dir,
                           first_round=r, goal=goal_text(st))
        ps["rounds"], ps["failures"] = r, 0
        self.state["rounds"] += 1
        mine = [v for v in history if v["id"].startswith(f"R{r}.")]
        better = False
        found = []
        for v in mine:
            e = largest_error(v["gates"]) if v["survived"] else None
            if e is None:
                continue
            if ps["best"] is None or e < ps["best"]:
                ps["best"], ps["best_expression"] = e, v["expression"]
            k = len(v.get("params") or {})
            bar = bar_for(st, k)
            ps.setdefault("survivors", []).append([e, k])
            beats_record = bar is None or e * MARGIN <= bar
            beats_in_use = st["in_use"] is not None and e * MARGIN <= st["in_use"]
            if st["best"] is None or e < st["best"]:
                better = True
            if beats_record and beats_in_use:
                st["survivors"].append((e, k))
                found.append(self.finding(pack, v, e, dict(st, best=bar)))
                st["best"], st["best_expression"] = e, v["expression"]
        ps["since_better"] = 0 if better else ps["since_better"] + 1
        self.note({"event": "round", "pack": name, "round": r, "judged": len(mine),
                   "survived": sum(v["survived"] for v in mine), "findings": len(found)})
        return found

    # ----------------------------------------------------------------- a finding
    def finding(self, pack: Pack, v: dict, err: float, st: dict) -> dict:
        from . import ledger, priorart, scrutiny
        cand = Candidate(v["id"], v["name"], v["expression"], v["params"], v.get("rationale", ""))
        fp = ledger.fingerprint(pack, cand)
        folder = self.out / "findings" / f"{pack.name}-{v['id']}"
        folder.mkdir(parents=True, exist_ok=True)
        self.log(f"{pack.name}: {v['expression']} beats the formula in use ({st['in_use']:.3%}) and the best on "
                 f"record ({'none' if st['best'] is None else format(st['best'], '.4%')}) at {err:.4%}; "
                 "running the extra checks and the prior-art check")
        extra = scrutiny.run(pack, cand, fp, folder / "scrutiny")
        prior = priorart.check(pack, cand, fp, self.ledger_dir, err, self.reviewer if extra["passed"] else None,
                               self.do_search and extra["passed"])
        known = prior["status"] in ("the formula in use", "already in the shared ledger", "found in the literature")
        if not extra["passed"]:
            status = "failed the extra checks: not a finding"
        elif known:
            status = f"not new: {prior['status']}"
        else:
            status = f"candidate finding: passed the gates and the extra checks; prior art {prior['status']}"
        rec = {"pack": pack.name, "id": v["id"], "expression": v["expression"], "params": v["params"],
               "fitted": v["fitted"], "fingerprint": fp, "largest_error": err, "formula_in_use_error": st["in_use"],
               "formula_in_use": st["in_use_name"], "previous_best": st["best"], "status": status,
               "scrutiny": extra, "prior_art": prior, "run": str(self.out / pack.name),
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (folder / "finding.json").write_text(json.dumps(rec, indent=1, default=float))
        (folder / "finding.md").write_text(render(rec) + "\n")
        with open(self.out / "findings.jsonl", "a") as f:
            f.write(json.dumps({k: rec[k] for k in ("time", "pack", "id", "expression", "largest_error",
                                                     "formula_in_use_error", "status")}, default=float) + "\n")
        self.log(f"  -> {status}  ({folder / 'finding.md'})")
        if extra["passed"] and not known:
            self.state["findings"] += 1
            if self.contributor and self.ledger_dir:
                try:
                    res = ledger.submit(self.out / pack.name, self.ledger_dir, self.contributor, self.proposer_name,
                                        open_pr=True)
                    rec["submitted"] = res
                    self.log(f"  -> sent to the shared ledger: {res.get('url') or res.get('branch')}")
                except Exception as exc:
                    self.log(f"  -> could not send to the shared ledger: {exc}")
            if self.on_finding:
                env = dict(os.environ, NULLIUS_FINDING=str(folder / "finding.md"), NULLIUS_PACK=pack.name,
                           NULLIUS_ERROR=f"{err:.6g}", NULLIUS_STATUS=status)
                subprocess.run(shlex.split(self.on_finding), env=env, timeout=300, check=False)
        return rec

    # ---------------------------------------------------------------- the hunt
    def run(self, max_rounds: int | None = None, max_hours: float | None = None) -> dict:
        start, done, wait = self.clock(), 0, WAIT_FIRST
        deadline = start + max_hours * 3600 if max_hours else None
        stop = self.out / "STOP"
        try:
            while True:
                if stop.exists():
                    self.log("STOP file found; stopping")
                    break
                if max_rounds is not None and done >= max_rounds:
                    break
                if deadline and self.clock() >= deadline:
                    break
                name = self.pick()
                try:
                    self.round(name)
                    done += 1
                    wait = WAIT_FIRST
                except Exception as exc:
                    from .proposer import NeedProposals
                    if isinstance(exc, NeedProposals):
                        raise
                    if is_fatal(exc):
                        self.save()
                        raise CannotPropose(f"the proposer cannot run: {str(exc)[:300]}") from exc
                    ps = self.state["packs"][name]
                    ps["failures"] += 1
                    self.note({"event": "error", "pack": name, "error": str(exc)[:500]})
                    if is_limit(exc) or ps["failures"] >= 3:
                        pause = wait if not deadline else max(0, min(wait, deadline - self.clock()))
                        self.log(f"{name}: {str(exc)[:160]} - waiting {pause / 60:.0f} min, then carrying on")
                        self.state["waits"] += 1
                        self.save()
                        self.sleep(pause)
                        wait = min(WAIT_MAX, wait * 2)
                        ps["failures"] = 0
                    else:
                        self.log(f"{name}: round failed ({str(exc)[:160]}); trying another problem")
                        ps["since_better"] += 1
                self.save()
        except KeyboardInterrupt:
            self.log("stopped by hand; the hunt resumes from here next time")
        self.save()
        return self.state


def render(rec: dict) -> str:
    from .scrutiny import summary
    pa = rec["prior_art"]
    lines = [f"# {rec['status']}", "", f"Problem: {rec['pack']}", "", f"Law: `{rec['expression']}`", "",
             f"Largest error: {rec['largest_error']:.4%} (formula in use, {rec['formula_in_use'] or 'on record'}: "
             f"{rec['formula_in_use_error']:.3%}; best before: "
             f"{'none' if rec['previous_best'] is None else format(rec['previous_best'], '.4%')})", "",
             summary(rec["scrutiny"]), "", f"Prior art: {pa['status']}"]
    if pa.get("review"):
        lines.append(f"- reviewer: {pa['review']['status']}: {pa['review']['summary']}")
        lines += [f"- {s.get('relation', '')}: {s.get('citation', '')} {s.get('url', '')}" for s in pa["review"]["sources"]]
        if pa["review"]["not_checked"]:
            lines.append("- could not read: " + "; ".join(pa["review"]["not_checked"]))
    if pa["reading_list"]["hits"]:
        lines.append(f"- reading list from the open indexes: {len(pa['reading_list']['hits'])} papers (finding.json)")
    lines += ["", pa["note"]]
    return "\n".join(lines)
