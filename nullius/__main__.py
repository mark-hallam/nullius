"""Nullius: Claude proposes laws; the Lean kernel, real data and simulation try to kill them.

  nullius packs                                     list problem packs
  nullius judge kepler candidates/kepler.json       judge a file of candidate laws
  nullius loop hydrogen --rounds 3                  Claude proposes, referee judges, verdicts fed back
        --proposer claude-cli (default; your Claude subscription) | api (ANTHROPIC_API_KEY) | file
  nullius hunt --ledger ../nullius-ledger             keep hunting for findings over every problem until stopped;
                                                    a finding must also pass extra checks and a prior-art check
  nullius check-finding --ledger L --pack zt-seebeck --id Z6
                                                    extra checks and prior-art check for one law in the ledger
  nullius mutate blackbody --n 60                   referee power: corrupt the accepted law n ways
  nullius calibrate kepler --n 100                  false-kill rate and sensitivity of the data gate
  nullius report runs/kepler/...                    HTML report of a run
  nullius verify --scale full                       prove and measure that the referee itself is right
  nullius submit runs/kepler/... --ledger ../nullius-ledger --contributor you
                                                    add a run's records to your clone of the shared ledger
  nullius rejudge --ledger . --base origin/main     judge submitted records again from scratch (what CI runs)
  nullius contribute                                lend your AI: do one Stoodfast job (review a formula, write a
                                                    spec) with your own AI, checked here, sent only when you say yes
  nullius-mcp                                       MCP server for Claude Desktop / Claude Code
"""
import argparse
import json
import sys
import time
from pathlib import Path

from . import calibrate, mutate, report
from .engine import Candidate, judge_all, summary_table
from .packs import PACKS


AUDITORS = "agy-cli:gemini-4-neon-high,claude-cli:claude-opus-5-5"   # two makers (Google, Anthropic); cursor-cli:grok-4.7-medium and codex-cli:gpt-6-luna also work
LIBRARY = "https://mark-hallam.github.io/nullius-ledger/formulas/index.json"
AUTHORS = "claude-cli:claude-opus-5-5,agy-cli:gemini-4-neon-high"   # two makers; cursor-cli or codex-cli also work


def load_library(source: str) -> dict:
    """The formula library's index.json, from a web address or a local file."""
    if source.startswith(("http://", "https://")):
        import urllib.request
        req = urllib.request.Request(source, headers={"User-Agent": "nullius (+https://github.com/mark-hallam/nullius)"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    return json.loads(Path(source).read_text())


def show_entry(v: dict) -> str:
    b, use = v.get("most_exact_formula"), v.get("formula_in_use")
    out = [v["title"], f"  computes: {v['computes']}", f"  exact definition: {v['exact_definition']['text']}"]
    if v["exact_definition"].get("python"):
        out.append(f"  compute it exactly: {v['exact_definition']['python']}")
    if b:
        out += [f"  most exact formula on record ({b['name']}):", f"    {b['expression']}",
                f"    largest error: {b['largest_error_text']}; tuned numbers: {', '.join(b['tuned_numbers']) or 'none'}"
                + (f"; {b['label']}" if b.get("label") else ""), f"    record: {b['record']}"]
    else:
        out.append("  most exact formula on record: none has passed the checks yet (an open question)")
    if use and use.get("largest_error_text"):
        out.append(f"  formula in use ({use.get('name') or use['id']}): largest error {use['largest_error_text']}")
    if v.get("times_more_accurate"):
        out.append(f"  {v['times_more_accurate']:,.0f} times more accurate than the formula in use")
    out.append(f"  newness: {v['newness']}")
    for l_ in v.get("links", []):
        out.append(f"  {'->' if l_['direction'] == 'out' else '<-'} {l_['type']}: {l_['to_title']}"
                   + (f" ({l_['note']})" if l_.get("note") else ""))
    out.append(f"  page: {v['page']}")
    return "\n".join(out)


def auditors(spec: str, out) -> list:
    """'kind:model,kind:model' -> [(name, backend)] for the tuned-number audit."""
    from .proposer import make_backend
    if spec.strip().lower() == "none":
        return []
    out_ = []
    for item in spec.split(","):
        kind, _, model = item.strip().partition(":")
        out_.append((f"{kind} ({model or 'default'})", make_backend(kind, model or None, out)))
    return out_


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nullius", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("packs", help="list problem packs")
    j = sub.add_parser("judge", help="judge a JSON file of candidate laws")
    j.add_argument("pack", choices=PACKS)
    j.add_argument("candidates", type=Path)
    j.add_argument("--out", type=Path)
    lp = sub.add_parser("loop", help="Claude proposes, referee judges, verdicts fed back")
    lp.add_argument("pack", choices=PACKS)
    lp.add_argument("--rounds", type=int, default=3)
    lp.add_argument("--per-round", type=int, default=6)
    lp.add_argument("--proposer", choices=["claude-cli", "api", "file"], default="claude-cli")
    lp.add_argument("--model", default=None)
    lp.add_argument("--out", type=Path)
    lp.add_argument("--ledger", type=Path, help="your clone of the shared ledger: tells the proposer what others have "
                                                "already had judged and skips laws that are already in it")
    for name, helptext in (("mutate", "mutation-test the referee on the pack's accepted law"),
                           ("calibrate", "Monte Carlo calibration of the data gate")):
        sp_ = sub.add_parser(name, help=helptext)
        sp_.add_argument("pack", choices=PACKS)
        sp_.add_argument("--n", type=int, default=60 if name == "mutate" else 100)
        sp_.add_argument("--seed", type=int, default=0)
        sp_.add_argument("--expression", default=None)
        sp_.add_argument("--out", type=Path)
    rp = sub.add_parser("report", help="write an HTML report for a run directory")
    rp.add_argument("run_dir", type=Path)
    vp = sub.add_parser("verify", help="verification campaign for the referee itself (Lean proofs + measurements)")
    vp.add_argument("--scale", choices=["quick", "standard", "full"], default="standard")
    vp.add_argument("--seed", type=int, default=2026)
    vp.add_argument("--out", type=Path)
    hp = sub.add_parser("hunt", help="keep looking for findings, over every problem, until stopped")
    hp.add_argument("packs", nargs="*", help="problems to hunt (default: all)")
    hp.add_argument("--specs", type=Path, default=None, help="also hunt every formula of the library in this folder "
                    "of specs (e.g. <ledger>/library/specs)")
    hp.add_argument("--ledger", type=Path, help="your clone of the shared ledger (strongly advised: it gives the bar "
                    "to beat and what others have already tried)")
    hp.add_argument("--proposer", choices=["claude-cli", "api"], default="claude-cli")
    hp.add_argument("--model", default=None)
    hp.add_argument("--per-round", type=int, default=6)
    hp.add_argument("--plateau", type=int, default=5, help="rounds without a better law before a problem rests")
    hp.add_argument("--max-hours", type=float, default=None)
    hp.add_argument("--max-rounds", type=int, default=None)
    hp.add_argument("--out", type=Path, default=Path("runs") / "hunt")
    hp.add_argument("--auditors", default=AUDITORS,
                    help="the AIs that audit a new formula for tuned numbers, as kind:model, comma-separated; a "
                         "number is tuned if any says so ('none': nothing is called a new formula). Default: "
                         + AUDITORS)
    hp.add_argument("--no-review", action="store_true", help="skip the reviewer AI's literature search")
    hp.add_argument("--no-search", action="store_true", help="skip the open paper indexes")
    hp.add_argument("--on-finding", default=None, help="command to run on a finding (gets NULLIUS_FINDING etc.)")
    hp.add_argument("--submit", metavar="CONTRIBUTOR", default=None,
                    help="send each finding to the shared ledger as a pull request, credited to this name "
                         "(--ledger must be your fork)")
    cf = sub.add_parser("check-finding", help="extra checks and prior-art check for one law in the ledger")
    cf.add_argument("--ledger", type=Path, required=True)
    cf.add_argument("--pack", required=True, choices=PACKS)
    cf.add_argument("--id", required=True, help="the record's id, e.g. Z6")
    cf.add_argument("--auditors", default=AUDITORS)
    cf.add_argument("--no-review", action="store_true")
    cf.add_argument("--no-search", action="store_true")
    cf.add_argument("--out", type=Path)
    sb = sub.add_parser("submit", help="add a run's records to a clone of the shared ledger, on a new branch")
    sb.add_argument("run_dir", type=Path)
    sb.add_argument("--ledger", type=Path, required=True, help="your clone of the ledger repository")
    sb.add_argument("--contributor", required=True, help="the name to credit, e.g. your GitHub login")
    sb.add_argument("--proposer", default="unknown", help="who or what proposed the laws, e.g. a model name")
    sb.add_argument("--open-pr", action="store_true", help="also push the branch and open a pull request (gh)")
    lk = sub.add_parser("lookup", help="the most exact formula on record for a problem, from the Nullius formula library")
    lk.add_argument("id", nargs="?", help="a formula id, e.g. bcs-gap; leave out to list them all")
    lk.add_argument("--search", default=None, help="list formulas whose title or description contains this text")
    lk.add_argument("--json", action="store_true", help="print the library entry as JSON (for agents)")
    lk.add_argument("--source", default=LIBRARY, help="the library's index.json: a web address or a local file")
    sv = sub.add_parser("spec", help="check formula specs (the library's entries): nullius spec FILE ...")
    sv.add_argument("files", nargs="+", type=Path)
    lb = sub.add_parser("library", help="build the formula library in parallel: AIs write specs, Nullius checks "
                        "them, an AI from another maker reviews them")
    lb.add_argument("--field", action="append", required=True, help="a field, e.g. thermodynamics (repeatable)")
    lb.add_argument("--count", type=int, default=10, help="formulas per field")
    lb.add_argument("--workers", type=int, default=6)
    lb.add_argument("--authors", default=AUTHORS, help="kind:model,kind:model; each spec is reviewed by the next one")
    lb.add_argument("--existing", type=Path, default=None, help="a folder of specs already in the library")
    lb.add_argument("--out", type=Path, default=Path("runs") / "library")
    cn = sub.add_parser("connect", help="look for connections between formulas: proposed by an AI, verified to 50 "
                        "digits, checked against the literature")
    cn.add_argument("--specs", type=Path, required=True, help="a folder of specs")
    cn.add_argument("--count", type=int, default=10)
    cn.add_argument("--rounds", type=int, default=1)
    cn.add_argument("--proposer", default="claude-cli:claude-opus-5-5")
    cn.add_argument("--no-review", action="store_true")
    cn.add_argument("--reviewer-model", default="claude-opus-5-5", help="the literature reviewer (Claude, with web search)")
    cn.add_argument("--out", type=Path, default=Path("runs") / "connections")
    pu = sub.add_parser("pure", help="write the pure form of every library formula (exact master tree, text, LaTeX, "
                        "MathML, Python, fingerprint, test values), checked")
    pu.add_argument("--ledger", type=Path, required=True)
    pu.add_argument("--out", type=Path, default=None, help="default: <ledger>/library/pure")
    pu.add_argument("--check", action="store_true", help="write nothing: judge the stored pure forms again, every test "
                    "value at its exact inputs")
    pu.add_argument("--values-only", action="store_true", help="only give the stored pure forms new test values, written "
                    "to --out; every other field stays byte for byte (goes on where an interrupted run stopped)")
    pu.add_argument("--only", nargs="+", default=None, metavar="ID", help="with --check or --values-only: these formulas")
    pu.add_argument("--workers", type=int, default=None, help="processes to use (default: one for each processor)")
    pu.add_argument("--seconds", type=float, default=60, help="time limit for proving one test value")
    ce = sub.add_parser("certify", help="prove the largest error of each library formula over its range (Arb)")
    ce.add_argument("--ledger", type=Path, required=True)
    ce.add_argument("--seconds", type=float, default=900, help="time limit per attempt")
    rj = sub.add_parser("rejudge", help="re-judge ledger records from scratch; exit 1 if any does not reproduce")
    rj.add_argument("--ledger", type=Path, required=True)
    rj.add_argument("--base", default=None, help="only records added since this commit (and the append-only rule)")
    rj.add_argument("--out", type=Path)
    rj.add_argument("--record", default=None, metavar="PACK/ID", help="re-judge one record only, e.g. hall-factor/R8")
    rj.add_argument("--pr-author", default=None, metavar="LOGIN",
                    help="with --base: every submitted record's contributor must be this GitHub login "
                         "(default: $NULLIUS_PR_AUTHOR, else $GITHUB_ACTOR)")
    rj.add_argument("--trusted-push", action="store_true",
                    help="a push to the protected main branch by its maintainer (CI sets this only on push, never on a "
                         "pull request): maintainer review blocks are allowed and contributors are not matched; "
                         "every other check still runs")
    ct = sub.add_parser("contribute", help="lend your AI: do one Stoodfast job with your own AI, check it with the "
                        "referee's code, and open a pull request when you say yes")
    ct.add_argument("--list", action="store_true", help="list open jobs and stop")
    ct.add_argument("--job", default=None, help="the job to do, e.g. review/bcs-gap (default: the next one that suits "
                    "your AI)")
    ct.add_argument("--kind", choices=["review", "spec", "prove-error", "lean"], default=None)
    ct.add_argument("--limit", type=int, default=10, help="with --list: how many")
    ct.add_argument("--ai", default=None, choices=["claude-cli", "codex-cli", "cursor-cli", "agy-cli", "file"],
                    help="your AI command line (default: the first installed of claude, codex, cursor-agent, agy); "
                         "'file' writes the prompt to a file for any AI or agent to answer")
    ct.add_argument("--model", default=None, help="the model to ask for (default: your command line's own default)")
    ct.add_argument("--ledger", type=Path, default=None, help="your fork's clone of the ledger: the contribution is "
                    "checked by the full re-judge on a branch there (default: checked directly; on sending, a fork "
                    "is made and cloned with gh)")
    ct.add_argument("--login", default=None, help="your GitHub login (default: from `gh`)")
    ct.add_argument("--jobs", default=None, help="the job list: a web address or a file (default: " + "https://stoodfast.com/contribute/jobs.json)")
    ct.add_argument("--dry-run", action="store_true", help="do the job and check it, but send nothing")
    ct.add_argument("--yes", action="store_true", help="send without asking (your explicit approval, e.g. for an agent "
                    "acting for you)")
    ct.add_argument("--json", action="store_true", help="machine-readable result on standard output; never asks")
    ct.add_argument("--submit", type=Path, default=None, metavar="DIR", help="send a contribution prepared earlier "
                    "(the folder it was saved in)")
    ct.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "packs":
        for p in PACKS.values():
            print(f"{p.name:16s} {p.title}\n{'':16s} {p.question}")
        return 0
    if a.cmd == "report":
        print(report.write(a.run_dir))
        return 0
    if a.cmd == "verify":
        from . import verify
        return 0 if verify.run(a.scale, a.out, a.seed)["passed"] else 1
    if a.cmd == "contribute":
        from . import contribute
        a.jobs = a.jobs or contribute.JOBS
        return contribute.main(a)
    if a.cmd == "submit":
        from . import ledger
        try:
            r = ledger.submit(a.run_dir, a.ledger, a.contributor, a.proposer, a.open_pr)
        except ledger.LedgerError as exc:
            print(f"not submitted: {exc}")
            return 1
        if not r["branch"]:
            print("nothing to submit: every record is already in the ledger")
            return 0
        print(f"{r['records']} record(s) committed on branch {r['branch']} of {a.ledger}: "
              f"{r['new']} new law(s), {r['replications']} already known (replications).")
        print(r["url"] or f"To propose them: git -C {a.ledger} push -u origin {r['branch']}, then open a pull request "
              "(or run submit again with --open-pr).")
        return 0
    if a.cmd == "hunt":
        from .hunt import Hunt
        from .proposer import make_backend
        pool = dict(PACKS)
        if a.specs:
            from .spec import load_dir
            for sid, sp_ in load_dir(a.specs).items():
                if sid not in pool and not sp_.closed:      # a closed form is already exact: nothing to hunt
                    pool[sid] = sp_.to_pack(a.out / "spec-data")
        unknown = [n for n in a.packs if n not in pool]
        if unknown:
            print(f"unknown problem(s): {', '.join(unknown)}; see `nullius packs`")
            return 2
        a.out.mkdir(parents=True, exist_ok=True)
        reviewer = None if a.no_review else make_backend(a.proposer, a.model, a.out, tools=["WebSearch", "WebFetch"])
        h = Hunt([pool[n] for n in (a.packs or pool)], a.out, make_backend(a.proposer, a.model, a.out),
                 ledger_dir=a.ledger, per_round=a.per_round, plateau=a.plateau, reviewer=reviewer,
                 do_search=not a.no_search, on_finding=a.on_finding, submit_contributor=a.submit,
                 auditor=auditors(a.auditors, a.out),
                 proposer_name=a.model or a.proposer)
        print(f"Hunting over {len(h.packs)} problem(s). Stop with Ctrl-C or: touch {a.out / 'STOP'}")
        from .hunt import CannotPropose
        try:
            st = h.run(a.max_rounds, a.max_hours)
        except CannotPropose as exc:
            print(f"{exc}\nFix that (for Claude Code: run `claude` once and sign in), then run the same command: "
                  "the hunt resumes where it stopped.")
            return 1
        print(f"{st['rounds']} round(s) in all, {st['findings']} candidate finding(s): {a.out / 'findings.jsonl'}")
        return 0
    if a.cmd == "check-finding":
        from . import hunt, ledger, priorart, scrutiny
        from .proposer import make_backend
        pack = PACKS[a.pack]
        recs = [r for r in ledger.read(a.ledger, pack.name) if r["id"] == a.id]
        if not recs:
            print(f"no record {a.id} in {pack.name}")
            return 1
        r = max(recs, key=lambda x: x["time"])
        cand = Candidate(r["id"], r["name"], r["expression"], r["params"], r.get("rationale", ""))
        out = a.out or Path("runs") / "check-finding" / f"{pack.name}-{a.id}"
        extra = scrutiny.run(pack, cand, r["fingerprint"], out)
        print(scrutiny.summary(extra))
        from . import audit
        from .tuning import hidden
        audited = audit.run(pack, cand, hidden(r["expression"]), auditors(a.auditors, out))
        print(f"Tuned numbers: {audited['count']}: " + "; ".join(f"{n} ({', '.join(l)})" for n, l in audited["by"].items())
              + (f"  [audit did not run: {audited['error']}]" if audited["audit"] is None else ""))
        reviewer = None if a.no_review else make_backend("claude-cli", None, out, tools=["WebSearch", "WebFetch"])
        prior = priorart.check(pack, cand, r["fingerprint"], None, hunt.largest_error(r["gates"]), reviewer,
                               not a.no_search)
        print(f"Prior art: {prior['status']}")
        if prior["review"]:
            print(f"  {prior['review']['summary']}")
            for s_ in prior["review"]["sources"]:
                print(f"  - {s_.get('relation', '')}: {s_.get('citation', '')} {s_.get('url', '')}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "check.json").write_text(json.dumps({"scrutiny": extra, "tuned_audit": audited, "prior_art": prior}, indent=1, default=float))
        return 0 if extra["passed"] else 1
    if a.cmd == "spec":
        from .spec import Spec
        bad = 0
        for f_ in a.files:
            try:
                r = Spec.load(f_).validate()
            except Exception as exc:  # noqa: BLE001
                print(f"{f_}: unreadable: {exc}")
                bad += 1
                continue
            print(f"{f_}: {'PASS' if r['passed'] else 'FAIL'}")
            for c in r["checks"]:
                print(f"  {'ok ' if c['passed'] else 'NO '} {c['check']}: {c['note']}")
            if r.get("status"):                            # mathematics and statistics: what was proven or checked
                print(f"  status ({r['status']['level']}): {r['status']['summary']}")
                for item in r["status"].get("not_checked", []):
                    print(f"  not checked: {item}")
            bad += not r["passed"]
        return 1 if bad else 0
    if a.cmd == "library":
        from .library_build import Builder
        existing = [p.stem for p in a.existing.glob("**/*.json")] if a.existing else []
        b_ = Builder(a.out, auditors(a.authors, a.out), existing=existing, workers=a.workers,
                     existing_dirs=[a.existing] if a.existing else [])
        for field in a.field:
            b_.build(field, a.count)
        return 0
    if a.cmd == "connect":
        from . import connect
        from .proposer import make_backend
        from .spec import load_dir
        specs = load_dir(a.specs)
        if len(specs) < 2:
            print(f"need at least two specs in {a.specs}")
            return 1
        prop = auditors(a.proposer, a.out)[0][1]
        rev = None if a.no_review else make_backend("claude-cli", a.reviewer_model, a.out, tools=["WebSearch", "WebFetch"])
        for r in range(a.rounds):
            print(f"round {r + 1}: {len(specs)} formulas")
            connect.find(specs, prop, rev, a.out, a.count)
        return 0
    if a.cmd == "certify":
        from .certify import for_library as cert
        res = cert(a.ledger, seconds=a.seconds)
        print(f"{sum(r.get('proven', False) for r in res.values())} of {len(res)} proven")
        return 0
    if a.cmd == "pure":
        from .pure import for_library
        if a.check:
            from .purecheck import check_files
            files = [p for p in sorted((a.ledger / "library" / "pure").glob("*.json")) if not a.only or p.stem in a.only]
            specs = {p.stem: p for p in (a.ledger / "library" / "specs").glob("**/*.json")}
            res = check_files(files, specs, every=True, seconds=a.seconds, workers=a.workers)
            for line in res["problems"]:
                print(f"  {line}")
            print(f"{res['files']} file(s), {res['values']} test value(s) judged again: {len(res['problems'])} problem(s)")
            return 1 if res["problems"] else 0
        if a.values_only:
            from .purecheck import refresh_library
            if a.out is None or a.out.resolve() == (a.ledger / "library" / "pure").resolve():
                print("--values-only writes to another folder: give it with --out, look at the difference, then copy it")
                return 2
            res = refresh_library(a.ledger, a.out, a.workers, a.seconds, set(a.only or ()))
            print(f"{res['written']} written, {len(res['failed'])} failed")
            return 1 if res["failed"] else 0
        res = for_library(a.ledger / "library" / "specs", a.ledger, a.out or a.ledger / "library" / "pure")
        print(f"{res['written']} written, {len(res['failed'])} failed")
        return 1 if res["failed"] else 0
    if a.cmd == "lookup":
        try:
            lib = load_library(a.source)["formulas"]
        except Exception as exc:                    # noqa: BLE001 - offline, moved, or not JSON
            print(f"could not read the formula library at {a.source}: {exc}")
            return 1
        if a.id:
            v = lib.get(a.id)
            if v is None:
                close = [k for k in lib if a.id.lower() in k or a.id.lower() in lib[k]["title"].lower()]
                print(f"no formula {a.id!r}" + (f"; did you mean: {', '.join(close)}" if close else "; see `nullius lookup`"))
                return 1
            print(json.dumps(v, indent=1, ensure_ascii=False) if a.json else show_entry(v))
            return 0
        hits = {k: v for k, v in lib.items() if not a.search or a.search.lower() in
                (v["title"] + " " + v["computes"] + " " + " ".join(v["fields"])).lower()}
        if a.json:
            print(json.dumps(hits, indent=1, ensure_ascii=False))
            return 0
        for k, v in sorted(hits.items()):
            b = v.get("most_exact_formula")
            print(f"{k:20s} {v['title']}: " + (f"{b['largest_error_text']}, {len(b['tuned_numbers'])} tuned" if b else "open question"))
        return 0
    if a.cmd == "rejudge":
        from . import ledger
        out = a.out or Path("runs") / "rejudge" / time.strftime("%Y%m%d-%H%M%S")
        try:
            result = ledger.rejudge(a.ledger, a.base, out, only=a.record, pr_author=a.pr_author, trusted=a.trusted_push)
        except ledger.LedgerError as exc:
            print(f"could not re-judge: {exc}")
            return 1
        out.mkdir(parents=True, exist_ok=True)
        (out / "rejudge.json").write_text(json.dumps(result, indent=1))
        (out / "rejudge.md").write_text(ledger.summary(result) + "\n")
        print(ledger.summary(result))
        return 0 if result["passed"] else 1
    pack = PACKS[a.pack]
    out = a.out or Path("runs") / pack.name / time.strftime("%Y%m%d-%H%M%S")
    if a.cmd == "judge":
        spec = json.loads(a.candidates.read_text())
        items = spec["candidates"] if isinstance(spec, dict) else spec
        verdicts = judge_all(pack, [Candidate.from_dict(c, f"C{i + 1}") for i, c in enumerate(items)], out)
    elif a.cmd == "loop":
        from .proposer import NeedProposals, make_backend, run_loop
        try:
            verdicts = run_loop(pack, a.rounds, a.per_round, out, make_backend(a.proposer, a.model, out), ledger_dir=a.ledger)
        except NeedProposals as need:
            print(f"Round prompt written to {need.prompt_path}\nPaste it into Claude, save the JSON reply as "
                  f"{need.reply_path}, then run the same command again (add --out {out}).")
            return 3
    elif a.cmd == "mutate":
        r = mutate.run(pack, n=a.n, seed=a.seed, expression=a.expression, outdir=out)
        print(json.dumps({k: v for k, v in r.items() if k != "verdicts"}, indent=2))
        return 0
    else:
        print(json.dumps(calibrate.run(pack, n=a.n, seed=a.seed, expression=a.expression), indent=2))
        return 0
    print(summary_table(verdicts))
    print(f"\nledger: {out / 'verdicts.json'}   Lean proofs: {out / 'lean'}   report: nullius report {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
