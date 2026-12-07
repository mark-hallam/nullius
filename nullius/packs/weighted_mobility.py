"""Transport pack: the weighted mobility from the Seebeck coefficient and the conductivity.

The weighted mobility mu_w is the mobility an electron would have if the band were a free-electron
band, and it is the quantity thermoelectric materials are compared by. For a single parabolic band
with acoustic-phonon scattering it follows from two measured numbers, the conductivity sigma and the
Seebeck coefficient S:

    mu_w = 3 h^3 sigma / (8 pi e (2 m_e k_B T)^(3/2)) * g(s),   g = 1 / F_0(eta),   s = |S| e/k_B,

where eta is the reduced chemical potential that gives that Seebeck coefficient. g(s) has no closed form.
The formula in general use (Snyder, Snyder, Wood, Witting, Hanus and Dunham, Advanced Materials 32,
2001537, 2020) joins exp(s - 2) and 3 s/pi^2 with a logistic switch and is quoted as good to 3% for
|S| > 20 uV/K. The question: a closed form good to 0.1% for every S.

Data: not measurements. 80 points of the exact relation, S from 2 to 1200 uV/K, with the conductivity
and temperature cycled over fixed values (they enter only through the prefactor). 0.1% floor, fixed
before any fitting; fits on even rows, scored on odd rows.
Simulation: the largest error over 400 exact points, and the two limits with their approach:
g -> 3 s/pi^2 for metals, and g exp(2 - s) -> 1 with (g u - 1)/u^2 -> -1/72, u = exp(2 - s), for
non-degenerate semiconductors.
"""
import csv
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np

from ..engine import Check, Pack, Sym
from .lorenz_seebeck import K_E, KB, QE, eta_of, exact, fermi

DATA = Path(__file__).parent / "data" / "weighted_mobility_spb.csv"
H, M_E = 6.62607015e-34, 9.1093837015e-31       # Planck constant (exact SI), electron mass (CODATA 2018)
SIGMA0, T0 = 1.0e5, 300.0                        # conductivity and temperature used by the simulation gate


def prefactor(sigma, T):
    return 3 * H ** 3 * sigma / (8 * np.pi * QE * (2 * M_E * KB * T) ** 1.5)


def g_exact(eta, digits=40):
    """(s, g) at reduced chemical potential eta: g = 1 / F_0(eta)."""
    with mp.workdps(digits):
        return exact(eta, 0, digits)[0], 1 / fermi(0, mp.mpf(eta))


def load():
    rows = list(csv.DictReader(open(DATA)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return {"X": {"S": col("S_V_per_K"), "sigma": col("sigma_S_per_m"), "T": col("T_K")},
            "y": col("mu_w_m2_per_Vs"), "sy": np.zeros(len(rows)), "sx": {},
            "train": np.arange(len(rows)) % 2 == 0,
            "labels": [f"S = {1e6 * float(r['S_V_per_K']):.0f} uV/K" for r in rows]}


@lru_cache(maxsize=None)
def dense():
    etas = np.concatenate([np.linspace(-28.0, 10.0, 260), np.geomspace(10.0, 3000.0, 140)])
    pts = [g_exact(float(eta)) for eta in etas]
    return np.array([float(a) for a, _ in pts]) * K_E, np.array([float(b) for _, b in pts])


@lru_cache(maxsize=None)
def limits():
    out = []
    for s in ("1e-3", "1e-4", "8", "10"):
        with mp.workdps(60):
            sv = mp.mpf(s)
            _, g = g_exact(eta_of(s, 60), 60)
            u = mp.exp(2 - sv)
            shape = g / (3 * sv / mp.pi ** 2) if sv < 1 else (g * u - 1) / u ** 2
            out.append((s, float(sv) * K_E, float(g), float(shape)))
    return tuple(out)


def simulate(predict):
    pf = prefactor(SIGMA0, T0)
    grid = lambda S: {"S": S, "sigma": np.full(len(S), SIGMA0), "T": np.full(len(S), T0)}
    S_grid, g_grid = dense()
    mu, _ = predict(grid(S_grid))
    with np.errstate(all="ignore"):
        err = np.abs(mu / pf / g_grid - 1)
    worst = float(np.nanmax(err)) if np.all(np.isfinite(err)) else float("inf")
    at = float(S_grid[int(np.nanargmax(err))]) if np.isfinite(worst) else float("nan")
    checks = [Check("largest error anywhere (400 exact points)", 1 + worst, 1.0, tol=1e-3,
                    note=f"1 + largest relative error; it occurs at S = {1e6 * at:.0f} uV/K")]
    for s, S, g, shape in limits():
        mu, sig = predict(grid(np.array([S])))
        gp, sv = float(mu[0]) / pf, S / K_E
        if sv < 1:
            checks.append(Check(f"metal, S e/k_B = {s}: g / (3 s/pi^2)", gp / (3 * sv / np.pi ** 2), shape, tol=1e-4,
                                sigma_pred=float(sig[0]) / pf / (3 * sv / np.pi ** 2), note="tends to 1"))
        else:
            u = float(np.exp(2 - sv))
            checks.append(Check(f"semiconductor, S e/k_B = {s}: g exp(2 - s)", gp * u, g * u, tol=1e-6,
                                sigma_pred=float(sig[0]) / pf * u, note="tends to 1"))
            checks.append(Check(f"semiconductor, S e/k_B = {s}: approach", (gp * u - 1) / u ** 2, shape, tol=0.02,
                                sigma_pred=float(sig[0]) / pf / u, note="(g u - 1)/u^2 with u = exp(2 - s); tends to -1/72"))
    return checks


PACK = Pack(
    name="weighted-mobility",
    title="Weighted mobility from Seebeck coefficient and conductivity (transport theory, closed form wanted)",
    question="Find a closed-form law for mu_w, the weighted mobility of a single parabolic band with acoustic-phonon "
             "scattering, from its conductivity sigma, the magnitude S of its Seebeck coefficient and the temperature T. "
             "Exactly, mu_w = 3 h^3 sigma/(8 pi e (2 m_e k_B T)^(3/2)) * g(s) with s = S e/k_B, and g has no closed form. "
             "The formula in general use takes g = exp(s-2)/(1+exp(-5(s-1))) + (3 s/pi^2)/(1+exp(5(s-1))), good to "
             "about 3%. Wanted: a law good to 0.1% for every S.",
    target=Sym("mu_w", "A*s**2/kg", "weighted mobility (m^2 V^-1 s^-1)"),
    inputs=[Sym("S", "kg*m**2/(s**3*A*K)", "magnitude of the Seebeck coefficient (V/K)"),
            Sym("sigma", "s**3*A**2/(kg*m**3)", "electrical conductivity (S/m)"), Sym("T", "K", "temperature")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE),
               Sym("h", "kg*m**2/s", "Planck constant", H), Sym("m_e", "kg", "electron mass", M_E)],
    load=load, simulate=simulate, floor=1e-3,
    reference="3*h**3*sigma/(8*pi*e*(2*m_e*k_B*T)**(3/2))*3*(S*e/k_B)/pi**2",
    data_note="80 points of the exact relation (Fermi-Dirac integrals, 40-digit arithmetic), S from 2 to 1200 uV/K, "
              "sigma and T cycled over fixed values; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (s = 0.001 to 30) below 0.1%. Metals (s = 1e-3, 1e-4): "
             "g/(3 s/pi^2) = 1 to 1e-4. Semiconductors (s = 8, 10): g exp(2-s) to 1e-6 and (g u - 1)/u^2 = -1/72 to 2%.",
)
