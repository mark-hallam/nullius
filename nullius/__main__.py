"""Nullius: Claude proposes laws; the Lean kernel, real data and simulation try to kill them.

  nullius packs                                     list problem packs
  nullius judge kepler candidates/kepler.json       judge a file of candidate laws
  nullius loop hydrogen --rounds 3                  Claude proposes, referee judges, verdicts fed back
        --proposer claude-cli (default; your Claude subscription) | api (ANTHROPIC_API_KEY) | file
  nullius mutate blackbody --n 60                   referee power: corrupt the accepted law n ways
  nullius calibrate kepler --n 100                  false-kill rate and sensitivity of the data gate
  nullius report runs/kepler/...                    HTML report of a run
  nullius verify --scale full                       prove and measure that the referee itself is right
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
    pack = PACKS[a.pack]
    out = a.out or Path("runs") / pack.name / time.strftime("%Y%m%d-%H%M%S")
    if a.cmd == "judge":
        spec = json.loads(a.candidates.read_text())
        items = spec["candidates"] if isinstance(spec, dict) else spec
        verdicts = judge_all(pack, [Candidate.from_dict(c, f"C{i + 1}") for i, c in enumerate(items)], out)
    elif a.cmd == "loop":
        from .proposer import NeedProposals, make_backend, run_loop
        try:
            verdicts = run_loop(pack, a.rounds, a.per_round, out, make_backend(a.proposer, a.model, out))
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
