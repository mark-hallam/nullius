"""Transport pack: the Hall factor from the Seebeck coefficient.

A Hall measurement gives the Hall carrier density n_H = 1/(e |R_H|); the true carrier density is
n = r_H n_H. For a single parabolic band with acoustic-phonon scattering the Hall factor is

    r_H = (3/4) F_{1/2}(eta) F_{-1/2}(eta) / F_0(eta)^2,

running from 1 in a metal to 3 pi/8 = 1.178 in a non-degenerate semiconductor, and the reduced chemical
potential eta is fixed by the Seebeck coefficient, s = |S| e/k_B. In practice r_H is set to 1 or to
1.18, or estimated with a fitted sigmoid in S (Lim and co-authors, ACS Applied Energy Materials 5,
4036, 2022). The question: a closed form r_H(s) good to 0.1% with exact limits.

Data: not measurements. 80 points of the exact relation, S from 2 to 1200 uV/K (Fermi-Dirac integrals,
40-digit arithmetic). 0.1% floor, fixed before any fitting; fits on even rows, scored on odd rows.
Simulation: the largest error over 400 exact points, and both limits with their approach:
(r_H - 1)/s^2 -> 3/(4 pi^2) for metals; (r_H/(3 pi/8) - 1)/u -> 1 - 3 sqrt(2)/4 with u = exp(2 - s).
"""
import csv
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np

from ..engine import Check, Pack, Sym
from .lorenz_seebeck import K_E, KB, QE, eta_of, exact
from .seebeck_mass import _sommerfeld

DATA = Path(__file__).parent / "data" / "hall_factor_spb.csv"
R_CLASSICAL = 3 * np.pi / 8


def r_exact(eta, digits=40):
    """(s, r_H) at reduced chemical potential eta."""
    with mp.workdps(digits):
        eta = mp.mpf(eta)
        half = mp.mpf(1) / 2
        if eta < 60:
            x = mp.exp(eta)
            f_plus = mp.re(-mp.gamma(half + 1) * mp.polylog(half + 1, -x))
            f_minus = mp.re(-mp.gamma(half) * mp.polylog(half, -x))
            f0 = mp.log1p(x)
        else:
            f_plus, f_minus = _sommerfeld(half, eta), _sommerfeld(-half, eta)
            f0 = eta + mp.log1p(mp.exp(-eta))
        return exact(eta, 0, digits)[0], mp.mpf(3) / 4 * f_plus * f_minus / f0 ** 2


def load():
    rows = list(csv.DictReader(open(DATA)))
    return {"X": {"S": np.array([float(r["S_V_per_K"]) for r in rows])},
            "y": np.array([float(r["r_H"]) for r in rows]), "sy": np.zeros(len(rows)), "sx": {},
            "train": np.arange(len(rows)) % 2 == 0,
            "labels": [f"S = {1e6 * float(r['S_V_per_K']):.0f} uV/K" for r in rows]}


@lru_cache(maxsize=None)
def dense():
    etas = np.concatenate([np.linspace(-28.0, 10.0, 260), np.geomspace(10.0, 3000.0, 140)])
    pts = [r_exact(float(eta)) for eta in etas]
    return np.array([float(a) for a, _ in pts]) * K_E, np.array([float(b) for _, b in pts])


@lru_cache(maxsize=None)
def limits():
    out = []
    for s in ("0.02", "0.05", "9", "12"):
        with mp.workdps(60):
            sv = mp.mpf(s)
            _, r = r_exact(eta_of(s, 60), 60)
            shape = (r - 1) / sv ** 2 if sv < 1 else (r / (3 * mp.pi / 8) - 1) / mp.exp(2 - sv)
            out.append((s, float(sv) * K_E, float(r), float(shape)))
    return tuple(out)


def simulate(predict):
    S_grid, r_grid = dense()
    r, _ = predict({"S": S_grid})
    with np.errstate(all="ignore"):
        err = np.abs(r / r_grid - 1)
    worst = float(np.nanmax(err)) if np.all(np.isfinite(err)) else float("inf")
    at = float(S_grid[int(np.nanargmax(err))]) if np.isfinite(worst) else float("nan")
    checks = [Check("largest error anywhere (400 exact points)", 1 + worst, 1.0, tol=1e-3,
                    note=f"1 + largest relative error; it occurs at S = {1e6 * at:.0f} uV/K")]
    for s, S, r_ref, shape in limits():
        r, sig = predict({"S": np.array([S])})
        rp, sv = float(r[0]), S / K_E
        checks.append(Check(f"S e/k_B = {s}: value", rp, r_ref, tol=1e-6, sigma_pred=float(sig[0])))
        if sv < 1:
            checks.append(Check(f"metal, S e/k_B = {s}: approach", (rp - 1) / sv ** 2, shape, tol=0.02,
                                sigma_pred=float(sig[0]) / sv ** 2, note="(r_H - 1)/s^2, tends to 3/(4 pi^2)"))
        else:
            u = float(np.exp(2 - sv))
            checks.append(Check(f"semiconductor, S e/k_B = {s}: approach", (rp / R_CLASSICAL - 1) / u, shape, tol=0.02,
                                sigma_pred=float(sig[0]) / R_CLASSICAL / u,
                                note="(r_H/(3 pi/8) - 1)/u with u = exp(2 - s); tends to 1 - 3 sqrt(2)/4"))
    return checks


PACK = Pack(
    name="hall-factor",
    title="Hall factor from the Seebeck coefficient (transport theory, closed form wanted)",
    question="Find a closed-form law for r_H, the Hall factor of a single parabolic band with acoustic-phonon "
             "scattering (true carrier density = r_H times Hall carrier density), as a function of the magnitude S of "
             "its Seebeck coefficient. It runs from 1 for metals to 3*pi/8 for non-degenerate semiconductors and has "
             "no closed form. Wanted: a law good to 0.1% for every S.",
    target=Sym("r_H", "1", "Hall factor (dimensionless)"),
    inputs=[Sym("S", "kg*m**2/(s**3*A*K)", "magnitude of the Seebeck coefficient (V/K)")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE)],
    load=load, simulate=simulate, floor=1e-3, reference="1 + 3*(S*e/k_B)**2/(4*pi**2)",
    data_note="80 points of the exact relation (Fermi-Dirac integrals, 40-digit arithmetic), S from 2 to 1200 uV/K; "
              "0.1% floor; fits on even rows, scored on odd rows. With s = S*e/k_B the data span s = 0.02 to 14.",
    sim_note="Largest relative error over 400 exact points (s = 0.001 to 30) below 0.1%. Metals (s = 0.02, 0.05): "
             "(r_H - 1)/s^2 = 3/(4 pi^2) to 2%. Semiconductors (s = 9, 12), u = exp(2-s): "
             "(r_H/(3 pi/8) - 1)/u = 1 - 3 sqrt(2)/4 to 2%.",
)
