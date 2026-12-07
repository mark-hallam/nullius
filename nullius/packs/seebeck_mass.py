"""Transport pack: the Seebeck effective mass from the Seebeck coefficient and the Hall carrier density.

The density-of-states effective mass of a semiconductor is read off two measurements, the Seebeck
coefficient S and the Hall carrier density n_H. For a single parabolic band with acoustic-phonon
scattering, including the Hall factor r_H (n = r_H n_H),

    m*_S = (h^2 / (2 k_B T)) * (n_H / (4 pi))^(2/3) * q(s),   q = [ (3/4) F_{-1/2}(eta) / F_0(eta)^2 ]^(2/3),

with s = |S| e/k_B and eta the reduced chemical potential that gives that Seebeck coefficient. q(s) has
no closed form. The formula in general use (Snyder, Pereyra and Gurunathan, Advanced Functional
Materials 32, 2112772, 2022) is a fit, within about 3%. The question: a closed form good to 0.1%.

Data: not measurements. 80 points of the exact relation, S from 2 to 1200 uV/K, the carrier density and
temperature cycled over fixed values (they enter only through the prefactor). 0.1% floor, fixed before
any fitting; fits on even rows, scored on odd rows.
Simulation: the largest error over 400 exact points, and the two limits with their approach.
  Metals (s -> 0): q -> (3/2)^(2/3) * 3 s/pi^2, and 1 - q/(that) -> s^2/(4 pi^2).
  Non-degenerate (s -> infinity), u = exp(2 - s): q u^(2/3) -> (3 sqrt(pi)/4)^(2/3), and
  (q u^(2/3)/(that) - 1)/u -> (1 - sqrt(2))/3.
"""
import csv
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np

from ..engine import Check, Pack, Sym
from .lorenz_seebeck import K_E, KB, QE, eta_of, exact
from .weighted_mobility import H, M_E

DATA = Path(__file__).parent / "data" / "seebeck_mass_spb.csv"
N0, T0 = 1.0e26, 300.0          # carrier density (m^-3) and temperature used by the simulation gate
A_METAL = 1.5 ** (2 / 3) * 3 / np.pi ** 2
A_CLASSICAL = (3 * np.sqrt(np.pi) / 4) ** (2 / 3)


def prefactor(n_hall, T):
    return H ** 2 / (2 * KB * T) * (n_hall / (4 * np.pi)) ** (2 / 3)


def _sommerfeld(j, eta, terms=10):
    """F_j(eta) for large eta: the Sommerfeld series (its error is of order exp(-eta))."""
    total = mp.mpf(1)
    for n in range(1, terms):
        falling = mp.mpf(1)
        for i in range(2 * n):
            falling *= (j + 1 - i)
        total += 2 * (1 - mp.mpf(2) ** (1 - 2 * n)) * mp.zeta(2 * n) * falling / eta ** (2 * n)
    return eta ** (j + 1) / (j + 1) * total


def q_exact(eta, digits=40):
    """(s, q) at reduced chemical potential eta."""
    with mp.workdps(digits):
        eta = mp.mpf(eta)
        if eta < 60:
            f_minus = mp.re(-mp.gamma(mp.mpf(1) / 2) * mp.polylog(mp.mpf(1) / 2, -mp.exp(eta)))
            f0 = mp.log1p(mp.exp(eta))
        else:
            f_minus, f0 = _sommerfeld(-mp.mpf(1) / 2, eta), eta + mp.log1p(mp.exp(-eta))
        return exact(eta, 0, digits)[0], (mp.mpf(3) / 4 * f_minus / f0 ** 2) ** (mp.mpf(2) / 3)


def load():
    rows = list(csv.DictReader(open(DATA)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return {"X": {"S": col("S_V_per_K"), "n_H": col("n_H_per_m3"), "T": col("T_K")},
            "y": col("m_S_kg"), "sy": np.zeros(len(rows)), "sx": {},
            "train": np.arange(len(rows)) % 2 == 0,
            "labels": [f"S = {1e6 * float(r['S_V_per_K']):.0f} uV/K" for r in rows]}


@lru_cache(maxsize=None)
def dense():
    etas = np.concatenate([np.linspace(-28.0, 10.0, 260), np.geomspace(10.0, 3000.0, 140)])
    pts = [q_exact(float(eta)) for eta in etas]
    return np.array([float(a) for a, _ in pts]) * K_E, np.array([float(b) for _, b in pts])


@lru_cache(maxsize=None)
def limits():
    out = []
    for s in ("0.02", "0.05", "9", "12"):
        with mp.workdps(60):
            sv = mp.mpf(s)
            _, q = q_exact(eta_of(s, 60), 60)
            if sv < 1:
                ratio = q / (mp.mpf(A_METAL) * sv)
                out.append((s, float(sv) * K_E, float(ratio), float((1 - ratio) / sv ** 2)))
            else:
                u = mp.exp(2 - sv)
                ratio = q * u ** (mp.mpf(2) / 3) / mp.mpf(A_CLASSICAL)
                out.append((s, float(sv) * K_E, float(ratio), float((ratio - 1) / u)))
    return tuple(out)


def simulate(predict):
    pf = prefactor(N0, T0)
    grid = lambda S: {"S": S, "n_H": np.full(len(S), N0), "T": np.full(len(S), T0)}
    S_grid, q_grid = dense()
    m, _ = predict(grid(S_grid))
    with np.errstate(all="ignore"):
        err = np.abs(m / pf / q_grid - 1)
    worst = float(np.nanmax(err)) if np.all(np.isfinite(err)) else float("inf")
    at = float(S_grid[int(np.nanargmax(err))]) if np.isfinite(worst) else float("nan")
    checks = [Check("largest error anywhere (400 exact points)", 1 + worst, 1.0, tol=1e-3,
                    note=f"1 + largest relative error; it occurs at S = {1e6 * at:.0f} uV/K")]
    for s, S, ratio, shape in limits():
        m, sig = predict(grid(np.array([S])))
        qp, sv = float(m[0]) / pf, S / K_E
        if sv < 1:
            rp = qp / (A_METAL * sv)
            checks.append(Check(f"metal, S e/k_B = {s}: q / ((3/2)^(2/3) 3 s/pi^2)", rp, ratio, tol=1e-5, note="tends to 1"))
            checks.append(Check(f"metal, S e/k_B = {s}: approach", (1 - rp) / sv ** 2, shape, tol=0.03,
                                note="(1 - ratio)/s^2, tends to 1/(4 pi^2)"))
        else:
            u = float(np.exp(2 - sv))
            rp = qp * u ** (2 / 3) / A_CLASSICAL
            checks.append(Check(f"semiconductor, S e/k_B = {s}: q u^(2/3) / (3 sqrt(pi)/4)^(2/3)", rp, ratio, tol=1e-6, note="tends to 1"))
            checks.append(Check(f"semiconductor, S e/k_B = {s}: approach", (rp - 1) / u, shape, tol=0.03,
                                note="(ratio - 1)/u with u = exp(2 - s); tends to (1 - sqrt(2))/3"))
    return checks


PACK = Pack(
    name="seebeck-mass",
    title="Seebeck effective mass from Seebeck coefficient and Hall density (transport theory, closed form wanted)",
    question="Find a closed-form law for m_S, the Seebeck effective mass of a single parabolic band with acoustic-phonon "
             "scattering, from the magnitude S of its Seebeck coefficient, its Hall carrier density n_H and the "
             "temperature T. Exactly, m_S = (h^2/(2 k_B T)) (n_H/(4 pi))^(2/3) q(s) with s = S e/k_B, and q has no closed "
             "form. The formula in general use is a fit within about 3%. Wanted: a law good to 0.1% for every S.",
    target=Sym("m_S", "kg", "Seebeck effective mass"),
    inputs=[Sym("S", "kg*m**2/(s**3*A*K)", "magnitude of the Seebeck coefficient (V/K)"),
            Sym("n_H", "1/m**3", "Hall carrier density"), Sym("T", "K", "temperature")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE),
               Sym("h", "kg*m**2/s", "Planck constant", H), Sym("m_e", "kg", "electron mass", M_E)],
    load=load, simulate=simulate, floor=1e-3,
    reference="h**2/(2*k_B*T)*(n_H/(4*pi))**(2/3)*(3/2)**(2/3)*3*(S*e/k_B)/pi**2",
    data_note="80 points of the exact relation (Fermi-Dirac integrals, 40-digit arithmetic), S from 2 to 1200 uV/K, "
              "n_H and T cycled over fixed values; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (s = 0.001 to 30) below 0.1%. Metals (s = 0.02, 0.05): "
             "q/((3/2)^(2/3) 3s/pi^2) to 1e-5 and (1 - that)/s^2 = 1/(4 pi^2) to 3%. Semiconductors (s = 9, 12), "
             "u = exp(2-s): q u^(2/3)/(3 sqrt(pi)/4)^(2/3) to 1e-6 and (that - 1)/u = (1 - sqrt(2))/3 to 3%.",
)
