"""`nullius verify`: a reproducible verification campaign for the referee itself.

Proved (theorems checked by the Lean kernel):
  1. Kernel theorems   properties of the dimension checker (symmetry, adding unlike quantities is
                       rejected, exp of a length is rejected, ...): no sorry, only Lean's standard axioms.
  2. Certificates      every formal verdict on the reference laws is a theorem, `= true` or `= false`,
                       re-checked from scratch in its own Lean process.
Measured (exact 95% confidence bounds where a rate is estimated):
  3. Known answers     the reference laws die at the gate physics says they should; the right ones survive.
  4. Differential      thousands of random laws: Lean's verdict vs an independent Python checker.
  5. Unit covariance   the same laws evaluated numerically in random systems of units. A law Lean proves
                       homogeneous gives the same physics in every system; one it refutes does not.
                       This oracle uses no dimension algebra at all.
  6. Calibration       synthetic data from the true law: how often the TRUE law is killed (should be
                       alpha), whether its p-values are uniform, and how large an error is caught.
  7. Mutation          corrupted versions of the accepted laws, several seeds: how many die.
  8. Simulators        every simulator against its closed-form solution.
  9. Determinism       judging everything twice from scratch gives identical numbers, equal to the
                       recorded golden master.
 10. Fuzzing           random text and token soup never crash, hang or get accepted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy
import sympy as sp
from scipy import stats

from . import calibrate, lean, mutate
from .engine import Candidate, judge_all, judge_many
from .packs import PACKS, blackbody, hydrogen, kepler, wiedemann_franz
from .units import DimError, dim_of, parse, parse_unit

ROOT = Path(__file__).resolve().parent.parent
PACK_NAMES = ["kepler", "blackbody", "hydrogen", "wiedemann-franz"]
# The Wiedemann-Franz reference law is itself rejected by the 56-metal data (real metals scatter
# beyond the 20% floor), so corrupting it tests nothing; it is calibrated on synthetic data instead.
MUTATION_PACKS = ["kepler", "blackbody", "hydrogen"]
BELOW_RESOLUTION = {"scale whole law by 1.001", "scale whole law by 1.01"}

KNOWN_ANSWERS = {  # gate that must kill each reference law (None = must survive)
    "kepler": {"K1": None, "K2": "simulation", "K3": "simulation", "K4": "data", "K5": "formal",
               "K6": "data", "K7": "simulation", "K8": None, "K9": "formal"},
    "blackbody": {"B1": None, "B2": "data", "B3": "data", "B4": "data", "B5": "formal", "B6": "formal", "B7": None},
    "hydrogen": {"H1": None, "H2": "data", "H3": "data", "H4": "data", "H5": "formal", "H6": "data", "H7": "data",
                 "H8": "simulation", "H9": None, "H10": "simulation"},
    "wiedemann-franz": {"W1": "data", "W2": "data", "W3": "data", "W4": "formal", "W5": "formal", "W6": None},
}

SCALES = {
    "quick": dict(laws=1000, covariance=300, null=500, power=100, seeds=[0], mutants=40, kernel_runs=1, fuzz=500),
    "standard": dict(laws=5000, covariance=1000, null=2000, power=200, seeds=[0, 1, 2], mutants=60,
                     kernel_runs=3, fuzz=2000),
    "full": dict(laws=10000, covariance=2000, null=50000, power=500, seeds=[0, 1, 2, 3, 4], mutants=100,
                 kernel_runs=20, fuzz=5000),
}
NIST_SHA256 = "4a6895d2c10d05d847851408785436921d5e2eeef8cebb291b4a5fdd3e6f3453"  # data behind the golden master


def exact_ci(k: int, n: int, conf: float = 0.95) -> list[float]:
    """Clopper-Pearson interval for a rate k/n: exact, never narrower than the truth."""
    a = 1 - conf
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def load_candidates(pack_name: str) -> list[Candidate]:
    text = _shipped("nullius.reference", "candidates", pack_name.replace("-", "_") + ".json")
    if text is None:
        raise SystemExit(f"reference laws for {pack_name} not found: reinstall nullius")
    return [Candidate.from_dict(c, c["id"]) for c in json.loads(text)["candidates"]]


def _shipped(package: str, folder: str, name: str) -> str | None:
    """A reference file: from the source checkout if there is one, else from the installed package."""
    local = ROOT / folder / name
    if local.exists():
        return local.read_text()
    try:
        from importlib.resources import files
        f = files(package) / name
        return f.read_text() if f.is_file() else None
    except Exception:
        return None


# ----------------------------------------------------------------- comparison
SKIP = {"proof_file", "lean_output", "residuals"}  # paths, Lean's wording, per-level NIST residuals
REL = 1e-6                                          # every number reproduces to 1 part in a million, except:
NEAR_ZERO = {"rel_err": 1e-12, "p_value": 1e-12}    # tiny by nature: compared on an absolute floor


def _pair(x) -> tuple[float, float] | None:
    """A fitted constant as recorded, [value, uncertainty] with both finite numbers; None if it is anything else."""
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in x):
        return None
    return float(x[0]), float(x[1])


def _compare_fitted(a, b, path: str) -> list[str]:
    """Every fitted constant in both, the same names on each side, each [value, uncertainty] of finite numbers."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return [f"{path}: not an object of fitted constants"]
    if set(a) != set(b):
        return [f"{path}: constants differ {sorted(map(str, set(a) ^ set(b)))}"]
    out = []
    for name in a:
        pa, pb = _pair(a[name]), _pair(b[name])
        if pa is None or pb is None:
            out.append(f"{path}.{name}: not [value, uncertainty] as finite numbers ({str(a[name])[:60]} vs "
                       f"{str(b[name])[:60]})")
            continue
        (va, sa), (vb, sb) = pa, pb
        if abs(va - vb) > 1e-3 * max(sa, sb) + REL * abs(va) or not math.isclose(sa, sb, rel_tol=1e-3):
            out.append(f"{path}.{name}: {va}±{sa} vs {vb}±{sb}")
    return out


def compare(a, b, path: str = "", key: str = "") -> list[str]:
    """Differences between two verdict structures that matter. Fitted constants must agree to 0.1% of their
    uncertainty (they only reproduce to the optimiser's tolerance); summaries are derived text, skipped."""
    out: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a) - SKIP, set(b) - SKIP
        if ka != kb:
            return [f"{path}: keys differ {sorted(ka ^ kb)}"]
        for k in ka:
            if k in ("summary", "reason"):
                continue
            if k == "fitted":
                out += _compare_fitted(a[k], b[k], f"{path}.fitted")
                continue
            out += compare(a[k], b[k], f"{path}.{k}", k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            out += compare(x, y, f"{path}[{i}]", key)
    elif isinstance(a, float) and isinstance(b, float):
        if not ((math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=REL, abs_tol=NEAR_ZERO.get(key, 0.0))):
            out.append(f"{path}: {a} vs {b}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def _canonical(verdicts: list[dict]) -> str:
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "proof_file"}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    return json.dumps(strip(verdicts), sort_keys=True, default=float)


# ---------------------------------------------------------------- random laws
UNITS = ["m", "s", "kg", "K", "A", "m/s", "kg*m**2/s**2", "1", "1", "kg/s**2", "A*s", "m**3/(kg*s**2)"]
EXPONENTS = [sp.Integer(2), sp.Integer(-1), sp.Rational(1, 2), sp.Rational(-3, 2), sp.Integer(3), sp.Rational(1, 3)]


def random_law(rng: random.Random, syms: list, dims: dict) -> sp.Expr:
    """A random law built from products, quotients, sums, rational and symbolic powers and functions;
    about half come out dimensionally consistent, half not."""
    same_dim = {s: [t for t in syms if t != s and dims[t] == dims[s]] for s in syms}

    def gen(depth):
        if depth == 0 or rng.random() < 0.2:
            return rng.choice(syms) if rng.random() < 0.85 else sp.Integer(rng.randint(2, 9))
        op = rng.random()
        a = gen(depth - 1)
        if op < 0.28:
            return a * gen(depth - 1)
        if op < 0.42:
            return a / gen(depth - 1)
        if op < 0.6:  # a sum: dimensionless correction (often consistent) or an arbitrary term
            s = rng.choice(syms)
            partner = rng.choice(same_dim[s]) if same_dim[s] and rng.random() < 0.7 else rng.choice(syms)
            return a * (1 + s / partner) if rng.random() < 0.6 else a + gen(depth - 1)
        if op < 0.8:
            return a ** rng.choice(EXPONENTS)
        if op < 0.93:
            s = rng.choice(syms)
            partner = rng.choice(same_dim[s]) if same_dim[s] and rng.random() < 0.7 else rng.choice(syms)
            return a * rng.choice([sp.exp, sp.log, sp.sin, sp.cosh])(s / partner)
        return a ** (rng.choice(syms) / rng.choice(syms))  # non-numeric power
    return gen(rng.randint(1, 4))


def random_cases(n: int, seed: int) -> tuple[list[dict], int]:
    """n random laws with a target quantity; returns (cases, number generated but not transcribable)."""
    rng = random.Random(seed)
    cases, unsupported = [], 0
    y = sp.Symbol("y", positive=True)
    while len(cases) < n:
        units = [rng.choice(UNITS) for _ in range(7)]
        syms = [sp.Symbol(f"x{j}", positive=True) for j in range(7)]
        dims = {s: parse_unit(u) for s, u in zip(syms, units)}
        expr = random_law(rng, syms, dims)
        if expr.is_Number:
            continue
        try:
            d = dim_of(expr, dims)
            target = d if rng.random() < 0.5 else parse_unit(rng.choice(UNITS))
            python = d == target
        except DimError:
            target, python = parse_unit(rng.choice(UNITS)), False
        decls = [(y, target, "target")] + [(s, dims[s], f"[{u}]") for s, u in zip(syms, units) if s in expr.free_symbols]
        try:
            body = lean.body(f"random law {len(cases)}", y, expr, decls)
        except ValueError:
            unsupported += 1
            continue
        cases.append({"expr": expr, "dims": dims, "target": target, "python": python, "body": body})
    return cases, unsupported


def _factor(d, lam) -> float:
    """How a quantity of dimension d changes its numerical value when the base units are scaled by lam."""
    return float(np.prod([l ** (-float(x)) for l, x in zip(lam, d)]))


def covariance_deviations(case: dict, rng: np.random.Generator, trials: int = 6) -> list[float]:
    """|f(x in new units) / (f(x) in new units) - 1| for random unit systems; 0 for a unit-covariant law."""
    syms = sorted(case["expr"].free_symbols, key=lambda s: s.name)
    f = sp.lambdify(syms, case["expr"], "numpy")
    x = np.exp(rng.uniform(np.log(0.5), np.log(2.0), len(syms)))
    devs = []
    with np.errstate(all="ignore"):
        y1 = complex(f(*x))
        for _ in range(trials):
            lam = np.exp(rng.uniform(np.log(0.2), np.log(5.0), 7))
            y2 = complex(f(*[v * _factor(case["dims"][s], lam) for v, s in zip(x, syms)])) / _factor(case["target"], lam)
            if all(map(math.isfinite, (y1.real, y1.imag, y2.real, y2.imag))) and y1 != 0 and not y1.imag and not y2.imag:
                devs.append(abs(y2.real / y1.real - 1))
    return devs


# ------------------------------------------------------------------- sections
def section_kernel(work: Path, runs: int) -> dict:
    results = [lean.check_kernel_theorems(work / f"run-{i + 1}") for i in range(runs)]
    first = results[0]
    return {"passed": all(r["passed"] for r in results), "runs": runs,
            "runs_all_proved": sum(r["passed"] for r in results), "theorems": first["theorems"],
            "file": "nullius/KernelTheorems.lean", "lean_output_first_run": first["lean_output"]}


def section_reference(work: Path) -> tuple[dict, dict]:
    rows, certs = [], []
    for name in PACK_NAMES:
        for v in judge_all(PACKS[name], load_candidates(name), work / name):
            m = v["gates"][0]["metrics"]
            expect = KNOWN_ANSWERS[name][v["id"]]
            rows.append({"pack": name, "id": v["id"], "name": v["name"], "expression": v["expression"],
                         "expected": expect or "survives", "got": v["killed_by"] or "survives",
                         "ok": v["killed_by"] == expect, "fitted": v["fitted"]})
            if m.get("proof_file"):
                certs.append({"pack": name, "id": v["id"], "path": m["proof_file"], "theorem": m.get("certificate"),
                              "formal_passed": v["gates"][0]["passed"]})

    def recheck(c):  # a fresh Lean process per certificate, sharing nothing with the batch that produced it
        ok, out = lean.check_file(Path(c["path"]))
        text = Path(c["path"]).read_text()
        stated = "not_homogeneous_law" if "theorem not_homogeneous_law" in text else "homogeneous_law"
        c.update(rechecked=ok and stated == c["theorem"] and (stated == "homogeneous_law") == c["formal_passed"],
                 sha256=hashlib.sha256(text.encode()).hexdigest(), axioms=out.splitlines()[-1] if out else "")
        return c

    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        certs = list(ex.map(recheck, certs))
    n_ok = sum(c["rechecked"] for c in certs)
    known = {"passed": all(r["ok"] for r in rows), "laws": len(rows), "matching": sum(r["ok"] for r in rows),
             "rows": rows}
    cert = {"passed": n_ok == len(certs) == len(rows), "certificates": len(certs), "rechecked_ok": n_ok,
            "proofs_true": sum(c["theorem"] == "homogeneous_law" for c in certs),
            "proofs_false": sum(c["theorem"] == "not_homogeneous_law" for c in certs), "rows": certs}
    return cert, known


def section_differential(work: Path, n_laws: int, n_cov: int, seed: int) -> tuple[dict, dict]:
    cases, unsupported = random_cases(n_laws, seed)
    size = 1000  # Lean slows down more than linearly on very large files; 1,000 laws take ~20 s
    chunks = [list(range(i, min(i + size, len(cases)))) for i in range(0, len(cases), size)]

    def run_chunk(k):
        return lean.check_many([cases[i]["body"] for i in chunks[k]], work / f"chunk-{k}", timeout=3600)

    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        verdicts = [h for part in ex.map(run_chunk, range(len(chunks))) for h in part]
    disagree, undecided = [], []
    for c, (holds, out) in zip(cases, verdicts):
        c["lean"] = holds
        if holds is None:
            undecided.append({"law": str(c["expr"]), "lean": out[-300:]})
        elif holds != c["python"]:
            disagree.append({"law": str(c["expr"]), "target": str(c["target"]), "lean": holds, "python": c["python"]})
    n = len(cases)
    n_true = sum(c["lean"] is True for c in cases)
    diff = {"passed": not disagree and not undecided, "laws": n, "lean_homogeneous": n_true,
            "lean_not_homogeneous": sum(c["lean"] is False for c in cases), "agree": n - len(disagree) - len(undecided),
            "disagree": disagree[:20], "undecided": undecided[:20], "not_transcribable_skipped": unsupported,
            "disagreement_rate_95ci": exact_ci(len(disagree) + len(undecided), n), "seed": seed}

    rng = np.random.default_rng(seed)
    tally = {"covariant_as_proved": 0, "violated_as_refuted": 0, "proved_but_not_covariant": [],
             "refuted_but_covariant": [], "ambiguous": 0, "no_finite_values": 0}
    for c in cases[:n_cov]:
        devs = covariance_deviations(c, rng)
        if not devs:
            tally["no_finite_values"] += 1
        elif c["lean"] is True:
            if max(devs) < 1e-9:
                tally["covariant_as_proved"] += 1
            else:
                tally["proved_but_not_covariant"].append({"law": str(c["expr"]), "max_dev": max(devs)})
        elif c["lean"] is False:
            if max(devs) > 1e-6:
                tally["violated_as_refuted"] += 1
            elif max(devs) < 1e-9:
                tally["refuted_but_covariant"].append({"law": str(c["expr"]), "max_dev": max(devs)})
            else:
                tally["ambiguous"] += 1
    checked = tally["covariant_as_proved"] + tally["violated_as_refuted"]
    bad = len(tally["proved_but_not_covariant"]) + len(tally["refuted_but_covariant"])
    cov = {"passed": bad == 0 and checked > 0.8 * min(n_cov, n), "laws": min(n_cov, n), "unit_systems_per_law": 6,
           "confirmed": checked, "contradictions": bad, "contradiction_rate_95ci": exact_ci(bad, checked + bad), **tally}
    return diff, cov


def _calibrate_one(args: tuple) -> dict:
    name, n_null, n_power, seed = args
    return calibrate.run(PACKS[name], n=n_power, seed=seed, n_null=n_null)


def section_calibration(n_null: int, n_power: int, seed: int) -> dict:
    rows = []
    with ProcessPoolExecutor(min(len(PACK_NAMES), os.cpu_count() or 1)) as ex:  # packs are independent
        results = list(ex.map(_calibrate_one, [(name, n_null, n_power, seed) for name in PACK_NAMES]))
    for r in results:
        k = r["false_kills"]
        ci = exact_ci(k, r["null_replicates"])
        # Two tests, each with a 1-in-1,000 false-alarm rate: (a) true-law p-values are uniform (KS), which
        # catches any systematic distortion; (b) kills at alpha are not significantly above alpha (exact
        # one-sided binomial), which catches an inflated tail.
        r.update(false_kill_95ci=ci, calibrated=r["excess_false_kills_p"] >= 1e-3,
                 p_values_uniform=r["p_value_uniformity_ks"]["p"] >= 1e-3)
        rows.append(r)
    return {"passed": all(r["calibrated"] and r["p_values_uniform"] for r in rows), "rows": rows, "seed": seed}


def section_mutation(work: Path, seeds: list[int], n: int) -> dict:
    rows, survivors, below = [], [], []
    for name in MUTATION_PACKS:
        for seed in seeds:
            r = mutate.run(PACKS[name], n=n, seed=seed, outdir=work / f"{name}-{seed}")
            for s in r["survivors"]:
                (below if s["mutation"] in BELOW_RESOLUTION else survivors).append({"pack": name, "seed": seed, **s})
            rows.append({k: v for k, v in r.items() if k != "verdicts"})
    judged = sum(r["judged"] for r in rows)
    killed = sum(sum(r["killed_by"].values()) for r in rows)
    by_gate = {g: sum(r["killed_by"][g] for r in rows) for g in ("formal", "data", "simulation")}
    controls = sum(r["control_survived"] for r in rows)
    undecided = [u for r in rows for u in r["formal_undecided"]]
    return {"passed": not survivors and controls == len(rows) and not undecided, "judged": judged, "killed": killed,
            "killed_by": by_gate, "controls_survived": controls, "batches": len(rows), "formal_undecided": undecided[:20],
            "equivalent_skipped": sum(r["equivalent_skipped"] for r in rows), "seeds": seeds,
            "survivors_below_resolution": below, "unexpected_survivors": survivors,
            "miss_rate_95ci": exact_ci(judged - killed, judged), "rows": rows}


def section_simulators() -> dict:
    rows = []
    G, MSUN = kepler.G, kepler.MSUN
    worst = 0.0
    for M, m, f in [(1.0, 0.5, 1.1), (1.0, 1e-3, 1.0), (1.0, 1.0, 0.75), (3.0, 1.0, 1.3), (1.0, 0.1, 1.35)]:
        T, a, _ = kepler.two_body(M * MSUN, m * MSUN, 1.0, f)
        worst = max(worst, abs(T / (2 * math.pi * math.sqrt(a ** 3 / (G * (M + m) * MSUN))) - 1))
    rows.append({"simulator": "two-body orbit integrator", "closed_form": "Newton: T = 2 pi sqrt(a^3 / G(M+m))",
                 "cases": 5, "max_rel_err": worst, "tolerance": 1e-8})
    worst = 0.0
    for Z, l, k in [(1, 0, 3), (1, 1, 2), (1, 2, 1), (3, 0, 2), (10, 0, 1)]:
        e = np.array(hydrogen.eigen_energies(Z, l, k))
        exact = np.array([-Z ** 2 / (2 * (l + 1 + i) ** 2) for i in range(k)])
        worst = max(worst, float(np.max(np.abs(e / exact - 1))))
    rows.append({"simulator": "radial Schrodinger solver", "closed_form": "E_n = -Z^2 / 2n^2 (atomic units)",
                 "cases": 9, "max_rel_err": worst, "tolerance": 1e-7})
    worst = max(abs(wiedemann_franz.lorenz_ratio(0.002, r) / (math.pi ** 2 / 3) - 1) for r in (0.0, -0.5, 1.5))
    rows.append({"simulator": "Boltzmann transport integrals", "closed_form": "Sommerfeld: L = (pi^2/3)(k_B/e)^2",
                 "cases": 3, "max_rel_err": worst, "tolerance": 1e-4})

    def planck(X):
        return blackbody.planck(X["nu"], X["T"]), np.zeros(len(X["nu"]))
    worst, n = 0.0, 0
    for c in blackbody.simulate(planck):
        if c.name.startswith("finite total energy"):
            T = float(c.name.split("T = ")[1].split(" ")[0])
            exact = (2 * blackbody.H / blackbody.C ** 2) * (blackbody.KB * T / blackbody.H) ** 4 * math.pi ** 4 / 15
            worst, n = max(worst, abs(c.predicted * blackbody.KB * T / blackbody.H / exact - 1)), n + 1
    rows.append({"simulator": "spectral energy integral", "closed_form": "Stefan-Boltzmann: pi^4/15",
                 "cases": n, "max_rel_err": worst, "tolerance": 1e-6})
    for r in rows:
        r["passed"] = r["max_rel_err"] < r["tolerance"]
    return {"passed": all(r["passed"] for r in rows), "rows": rows}


def section_determinism(work: Path) -> dict:
    hashes, mism, golden_checked = {}, [], []
    for name in PACK_NAMES:
        a = judge_all(PACKS[name], load_candidates(name), work / f"{name}-a")
        b = judge_all(PACKS[name], load_candidates(name), work / f"{name}-b")
        ha, hb = (hashlib.sha256(_canonical(v).encode()).hexdigest() for v in (a, b))
        hashes[name] = {"run_1": ha, "run_2": hb, "identical": ha == hb}
        if name == "hydrogen" and hashlib.sha256(hydrogen.data_path().read_bytes()).hexdigest() != NIST_SHA256:
            continue  # NIST revised its levels since the golden master was recorded
        gold = json.loads(_shipped("nullius.golden", "tests/golden", f"{name}.json"))["verdicts"]
        diffs = compare(gold, json.loads(json.dumps(a, default=float)))
        golden_checked.append(name)
        mism += [f"{name}{d}" for d in diffs]
    return {"passed": all(h["identical"] for h in hashes.values()) and not mism, "hashes": hashes,
            "golden_packs_checked": golden_checked, "golden_mismatches": mism[:20]}


TOKENS = ["a", "M", "m", "G", "e", "pi", "2", "3", "0.5", "1e3", "9", "**", "*", "/", "+", "-", "(", ")",
          "sqrt(", "exp(", "log(", "sin(", ",", "^", "x", "__", ".", "[", "'", "1e999", "99999999999",
          "nu", "T", "h", "c", "k_B", "import", "lambda", ":", "=", ";", "\\", "\x00"]


def section_fuzz(work: Path, n: int, seed: int) -> dict:
    rng = random.Random(seed)
    syms = {s: sp.Symbol(s, positive=True) for s in ("a", "M", "m", "G", "e", "nu", "T", "h", "c", "k_B")}
    crashes, slowest, rejected = [], 0.0, 0
    texts = []
    for i in range(n):
        if i % 2:
            text = "".join(rng.choice(TOKENS) for _ in range(rng.randint(1, 40)))
        else:
            text = "".join(chr(rng.randint(32, 126)) for _ in range(rng.randint(1, 80)))
        texts.append(text)
        t = time.perf_counter()
        try:
            parse(text, syms)
        except DimError:
            rejected += 1
        except Exception as exc:  # anything but a clean rejection is a bug
            crashes.append({"input": text, "error": repr(exc)[:200]})
        slowest = max(slowest, time.perf_counter() - t)
    garbage = [Candidate(f"G{i}", "garbage", t) for i, t in enumerate(texts[1::2][:400])]
    verdicts = judge_many(PACKS["blackbody"], garbage, PACKS["blackbody"].load(), work)
    survived = [v["expression"] for v in verdicts if v["survived"]]
    return {"passed": not crashes and slowest < 2.0 and not survived, "inputs": n, "rejected_cleanly": rejected,
            "parsed": n - rejected - len(crashes), "crashes": crashes[:20], "slowest_seconds": slowest,
            "garbage_laws_judged": len(verdicts), "garbage_survivors": survived}


# Formulas whose values at exact inputs are known in closed form: (as computed, the closed form, inputs)
TEST_VALUES = [
    ("integral(t^3/(exp(t) - 1), t, 0, oo)*x", "x*pi^4/15", {"x": "0.7"}),          # 0/0 at one end, infinity at the other
    ("integral(exp(-x*t)*t^(1/2), t, 0, oo)", "sqrt(pi)/(2*x^(3/2))", {"x": "1.3"}),
    ("integral(x/(x^2 + (t - 2)^2), t, 0, 4)", "2*atan(2/x)", {"x": "0.0001"}),     # a narrow peak
    ("nsum(1/(n + x)^2, n, 0, oo)", "pi^2/6", {"x": "1"}),
    ("nsum(x^n/n, n, 1, oo)", "-log(1 - x)", {"x": "0.3"}),
    ("root(t*exp(t) - x, t, 0.5)", "lambertw(x)", {"x": "1.1"}),
    ("nsum(k, k, 1, N)", "N*(N + 1)/2", {"N": "41"}),
]


def section_test_values() -> dict:
    """The test values a pure form carries (nullius.testvalues): right where the answer is known in closed form, found
    again as stored, and refused once altered: a changed digit, an enclosure that does not hold the value, a claim
    of more digits than are known, a fractional count."""
    from . import pure, testvalues
    rows, missed, accepted = [], [], []
    for text, closed, at in TEST_VALUES:
        form = pure.build(text, {k: {"unit": "1"} for k in at}, [], points=[at])
        v = form["test_values"][0]
        tree, _, expr = pure._tree_of(closed, set(at))
        want = testvalues.known(tree, expr, {k: testvalues.number(q) for k, q in at.items()}, [])
        same = 30 if v["value"] == want["value"] else \
            testvalues.agreed(testvalues.quantity(v["value"]), testvalues.quantity(want["value"]), v["digits"])["digits"]
        rows.append({"formula": text, "closed_form": closed, "digits": v["digits"], "certainty": v["certainty"],
                     "right": same >= v["digits"] - 1, "problems": testvalues.check_values(form)})

        def altered(**change):
            return {**form, "test_values": [{**v, **change}]}
        last = v["value"].split("e")[0]
        wrong = last[:-1] + ("1" if last[-1] != "1" else "2") + v["value"][len(last):]
        tries = {"a changed last digit": altered(value=wrong),
                 "more digits than are known": altered(digits=3) if "." in v["value"] else altered(digits=1)}
        if v["certainty"] == "proven":
            up = testvalues.number(v["upper"])
            up = testvalues.rounded(up + abs(up) / 10 ** 20, 40)
            far = testvalues.rounded(testvalues.number(up) * 2, 40)
            tries["an enclosure beside the value"] = altered(lower=min(up, far, key=testvalues.number),
                                                             upper=max(up, far, key=testvalues.number))
            tries["a wrong value with an enclosure to match"] = altered(
                value=testvalues.rounded(testvalues.quantity(up), 30), lower=up, upper=up)
            tries["no enclosure"] = {**form, "test_values": [{k: x for k, x in v.items() if k not in ("lower", "upper")}]}
        if "N" in at:
            tries["a fractional count"] = altered(at={"N": "41.5"})
        for what, bad in tries.items():
            (accepted if not testvalues.check_values(bad) else missed).append(f"{text}: {what}")
    refused = missed
    return {"passed": all(r["right"] and not r["problems"] for r in rows) and not accepted, "rows": rows,
            "alterations_refused": len(refused), "alterations_accepted": accepted,
            "proofs": testvalues.available()}


# ---------------------------------------------------------------------- report
def _env() -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "nullius", "tests",
                                     "candidates", "pyproject.toml"], capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "", False
    data = sorted((Path(__file__).parent / "packs" / "data").glob("*.csv")) + [hydrogen.data_path()]
    return {"nullius_commit": commit + ("+uncommitted code changes" if dirty else ""), "lean": lean.lean_version(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sympy": sp.__version__, "platform": platform.platform(),
            "kernel_sha256": hashlib.sha256(lean.KERNEL.encode()).hexdigest(),
            "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data if p.exists()}}


def _pct(x: float) -> str:
    return f"{100 * x:.3g}%"


def _md(r: dict) -> str:
    s = r["sections"]
    L = [f"# Nullius verification report", "",
         f"**Result: {'PASS' if r['passed'] else 'FAIL'} — {sum(x['passed'] for x in s.values())}/{len(s)} sections pass** "
         f"(scale `{r['scale']}`, seed {r['seed']}, {r['started']}, {r['seconds']:.0f} s)", "",
         f"Nullius `{r['env']['nullius_commit']}` · {r['env']['lean']} · Python {r['env']['python']} · "
         f"numpy {r['env']['numpy']} · scipy {r['env']['scipy']} · sympy {r['env']['sympy']}  ",
         f"Kernel sha256 `{r['env']['kernel_sha256'][:16]}…` · reproduce with "
         f"`nullius verify --scale {r['scale']} --seed {r['seed']}`", "",
         "Sections 1–2 are **proofs**: theorems checked by the Lean kernel. Sections 3–11 are **measurements**; "
         "where a rate is estimated, the bracket is its exact (Clopper–Pearson) 95% confidence interval.", ""]
    mark = lambda ok: "PASS" if ok else "**FAIL**"
    k = s["kernel_theorems"]
    L += [f"## 1. Kernel theorems — {mark(k['passed'])}", "",
          f"{len(k['theorems'])} theorems about the dimension checker ({k['file']}), proved from scratch in "
          f"{k['runs']} independent Lean run{'s' if k['runs'] != 1 else ''}: {k['runs_all_proved']}/{k['runs']} "
          f"proved every one. "
          "No `sorry`; the only axioms are Lean's standard three (propext, Classical.choice, Quot.sound).", "",
          "| theorem | statement | axioms |", "|---|---|---|"]
    L += [f"| `{t['name']}` | `{t['statement']}` | {', '.join(t['axioms']) or 'none'} |" for t in k["theorems"]]
    c = s["certificates"]
    L += ["", f"## 2. Verdict certificates — {mark(c['passed'])}", "",
          f"Every formal verdict on the {c['certificates']} reference laws is a Lean theorem: {c['proofs_true']} proofs of "
          f"`homogeneous lhs rhs = true`, {c['proofs_false']} proofs of `homogeneous lhs rhs = false`. Each certificate "
          f"was re-checked in its own fresh Lean process: {c['rechecked_ok']}/{c['certificates']} compile. "
          "Re-check any of them yourself with `lean <file>`.", "",
          "| law | theorem proved | re-checked | sha256 |", "|---|---|---|---|"]
    L += [f"| {x['id']} | `{x['theorem']}` | {'yes' if x['rechecked'] else '**no**'} | `{x['sha256'][:12]}` |"
          for x in c["rows"]]
    kn = s["known_answers"]
    L += ["", f"## 3. Known answers — {mark(kn['passed'])}", "",
          f"{kn['matching']}/{kn['laws']} reference laws end exactly where physics says they should.", "",
          "| law | expected | got |", "|---|---|---|"]
    L += [f"| {x['id']} {x['name']} | {x['expected']} | {x['got']} |" for x in kn["rows"]]
    d = s["differential"]
    L += ["", f"## 4. Lean vs an independent Python checker — {mark(d['passed'])}", "",
          f"{d['laws']:,} freshly generated random laws ({d['lean_homogeneous']:,} homogeneous, "
          f"{d['lean_not_homogeneous']:,} not, according to Lean). Agreement: **{d['agree']:,}/{d['laws']:,}**. "
          f"Disagreement rate 95% CI: [{_pct(d['disagreement_rate_95ci'][0])}, {_pct(d['disagreement_rate_95ci'][1])}]."]
    if d["disagree"] or d["undecided"]:
        L += ["", "Disagreements:", "```", json.dumps(d["disagree"] + d["undecided"], indent=1)[:3000], "```"]
    v = s["unit_covariance"]
    L += ["", f"## 5. Unit covariance (an oracle with no dimension algebra) — {mark(v['passed'])}", "",
          f"{v['laws']:,} of those laws evaluated numerically in {v['unit_systems_per_law']} random systems of units each. "
          f"Every law Lean proved homogeneous gave identical physics in every system ({v['covariant_as_proved']:,}); "
          f"every law Lean refuted changed its physics in some system ({v['violated_as_refuted']:,}). "
          f"Contradictions: **{v['contradictions']}** (95% CI [{_pct(v['contradiction_rate_95ci'][0])}, "
          f"{_pct(v['contradiction_rate_95ci'][1])}]). Not testable numerically (no finite values): "
          f"{v['no_finite_values']}; ambiguous (deviation between 1e-9 and 1e-6): {v['ambiguous']}."]
    cal = s["calibration"]
    L += ["", f"## 6. Calibration of the data gate — {mark(cal['passed'])}", "",
          "Synthetic data generated from the accepted law with the noise the gate assumes. A true law should be "
          "killed at rate alpha = 0.1%, and a fraction t of its p-values should fall below t for every t. The "
          "section passes when the p-values are uniform (Kolmogorov–Smirnov p ≥ 0.001) and kills are not "
          "significantly above alpha (exact one-sided binomial p ≥ 0.001); each test alone raises a false alarm "
          "1 time in 1,000.", "",
          "| pack | true law killed | 95% CI | excess over alpha (binomial p) | p below 1% / 5% | uniform (KS p) "
          "| errors caught ≥95% of the time |", "|---|---|---|---|---|---|---|"]
    for x in cal["rows"]:
        caught, n, tail = x["smallest_error_caught_95pct"], x["null_replicates"], x["null_tail"]
        L.append(f"| {x['pack']} | {x['false_kills']}/{n:,} ({_pct(x['false_kill_rate'])}) | "
                 f"[{_pct(x['false_kill_95ci'][0])}, {_pct(x['false_kill_95ci'][1])}] | "
                 f"{'none' if x['calibrated'] else '**significant**'} ({x['excess_false_kills_p']:.2g}) | "
                 f"{_pct(tail['0.01'] / n)} / {_pct(tail['0.05'] / n)} | "
                 f"{'yes' if x['p_values_uniform'] else '**no**'} ({x['p_value_uniformity_ks']['p']:.2f}) | "
                 f"{'≥ ' + _pct(caught) if caught else 'none tested'} |")
    mu = s["mutation"]
    L += ["", f"## 7. Mutation testing — {mark(mu['passed'])}", "",
          f"Accepted laws corrupted in {mu['judged']:,} distinct ways over seeds {mu['seeds']} (algebraically identical "
          f"mutants, {mu['equivalent_skipped']}, skipped). Killed: **{mu['killed']:,}/{mu['judged']:,}** — by Lean "
          f"{mu['killed_by']['formal']:,}, by data {mu['killed_by']['data']:,}, by simulation "
          f"{mu['killed_by']['simulation']:,}. Miss rate 95% CI: [{_pct(mu['miss_rate_95ci'][0])}, "
          f"{_pct(mu['miss_rate_95ci'][1])}]. Positive control: the unmutated law, judged in the same batch, "
          f"survived in {mu['controls_survived']}/{mu['batches']} batches; Lean left {len(mu['formal_undecided'])} "
          "mutants undecided (every formal kill carries a refutation certificate)."]
    if mu["survivors_below_resolution"]:
        L.append(f"Survivors below the pack's stated resolution (whole-law rescalings ≤ 1%): "
                 f"{len(mu['survivors_below_resolution'])}.")
    if mu["unexpected_survivors"]:
        L += ["", "Unexpected survivors:", "```", json.dumps(mu["unexpected_survivors"], indent=1)[:3000], "```"]
    si = s["simulators"]
    L += ["", f"## 8. Simulators vs closed-form solutions — {mark(si['passed'])}", "",
          "| simulator | closed form | cases | worst relative error | tolerance |", "|---|---|---|---|---|"]
    L += [f"| {x['simulator']} | {x['closed_form']} | {x['cases']} | {x['max_rel_err']:.2e} | {x['tolerance']:.0e} |"
          for x in si["rows"]]
    de = s["determinism"]
    L += ["", f"## 9. Determinism and golden master — {mark(de['passed'])}", "",
          f"Every pack judged twice from scratch (no cache): identical output in "
          f"{sum(h['identical'] for h in de['hashes'].values())}/{len(de['hashes'])} packs. Golden master checked for "
          f"{', '.join(de['golden_packs_checked'])}: {len(de['golden_mismatches'])} mismatches.", "",
          "| pack | sha256 of verdicts (run 1) | run 2 identical |", "|---|---|---|"]
    L += [f"| {n} | `{h['run_1'][:16]}` | {'yes' if h['identical'] else '**no**'} |" for n, h in de["hashes"].items()]
    fz = s["fuzzing"]
    L += ["", f"## 10. Fuzzing — {mark(fz['passed'])}", "",
          f"{fz['inputs']:,} random strings and token soups: {fz['crashes'] and len(fz['crashes']) or 0} crashes, slowest "
          f"{1000 * fz['slowest_seconds']:.1f} ms. {fz['garbage_laws_judged']} of them judged as laws for the CMB: "
          f"{len(fz['garbage_survivors'])} survived.", ""]
    tv = s["test_values"]
    L += [f"## 11. Test values — {mark(tv['passed'])}", "",
          f"{len(tv['rows'])} integrals, sums and roots whose values are known in closed form, at exact decimal inputs"
          + ("" if tv["proofs"] else " (python-flint is not installed: computed, not proven)") + ". Altered copies refused: "
          f"{tv['alterations_refused']}; accepted: {len(tv['alterations_accepted'])}.", "",
          "| formula | closed form | how it is known | right |", "|---|---|---|---|"]
    L += [f"| `{x['formula']}` | `{x['closed_form']}` | {x['certainty']}, {x['digits']} digits | "
          f"{'yes' if x['right'] else '**no**'} |" for x in tv["rows"]]
    L += ["", "## What this does not prove", "",
          "- Surviving all three gates means a law was not refuted by these data and simulations at the "
          "resolution in section 6; it does not make the law true.",
          "- By design the data gate kills a true law about once in a thousand trials (alpha = 0.1%).",
          "- Errors smaller than the resolution in section 6 can survive the data gate; the simulation gate "
          "catches many of them, but not all (section 7).",
          "- The trusted base is the Lean kernel, the 80-line Lean definitions in NulliusKernel.lean "
          "(section 1 proves their key properties), the Python transcription (tested in sections 4–5), the data "
          "files (hashes below) and the simulators (section 8).", "",
          "Data files: " + ", ".join(f"{n} `{h[:12]}`" for n, h in r["env"]["data_sha256"].items())]
    return "\n".join(L) + "\n"


def run(scale: str = "standard", out: Path | None = None, seed: int = 2026, log=print) -> dict:
    cfg = SCALES[scale]
    out = Path(out or Path("runs") / "verify" / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    old_cache = os.environ.get("NULLIUS_NO_CACHE")
    os.environ["NULLIUS_NO_CACHE"] = "1"  # everything from scratch
    started, t0 = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), time.time()
    sections: dict = {}

    def step(names, fn):
        t = time.time()
        result = fn()
        names, results = ((names,), (result,)) if isinstance(names, str) else (names, result)
        for key, value in zip(names, results):
            value["seconds"] = round(time.time() - t, 1)
            sections[key] = value
            log(f"  {key:18s} {'PASS' if value['passed'] else 'FAIL'}  ({value['seconds']} s)")

    try:
        hydrogen.load()  # NIST levels download on first use
        log(f"Nullius verification, scale {scale}, seed {seed} -> {out}")
        step("kernel_theorems", lambda: section_kernel(out / "kernel", cfg["kernel_runs"]))
        step(("certificates", "known_answers"), lambda: section_reference(out / "reference"))
        step(("differential", "unit_covariance"),
             lambda: section_differential(out / "differential", cfg["laws"], cfg["covariance"], seed))
        step("calibration", lambda: section_calibration(cfg["null"], cfg["power"], seed))
        step("mutation", lambda: section_mutation(out / "mutation", cfg["seeds"], cfg["mutants"]))
        step("simulators", section_simulators)
        step("determinism", lambda: section_determinism(out / "determinism"))
        step("fuzzing", lambda: section_fuzz(out / "fuzz", cfg["fuzz"], seed))
        step("test_values", section_test_values)
    finally:
        if old_cache is None:
            os.environ.pop("NULLIUS_NO_CACHE", None)
        else:
            os.environ["NULLIUS_NO_CACHE"] = old_cache
    order = ["kernel_theorems", "certificates", "known_answers", "differential", "unit_covariance", "calibration",
             "mutation", "simulators", "determinism", "fuzzing", "test_values"]
    r = {"passed": all(sections[k]["passed"] for k in order), "scale": scale, "seed": seed, "started": started,
         "seconds": time.time() - t0, "config": cfg, "env": _env(), "sections": {k: sections[k] for k in order}}
    (out / "verification.json").write_text(json.dumps(r, indent=1, default=float))
    (out / "VERIFICATION.md").write_text(_md(r))
    log(f"{'PASS' if r['passed'] else 'FAIL'}: report {out / 'VERIFICATION.md'}")
    return r
