"""Materials pack: heat vs charge transport in metals.

Data: room-temperature electrical resistivity and thermal conductivity of 56
metallic elements (pymatgen's elemental table, sourced from WebElements). Metals
chosen by standard periodic-table classification before any fitting; a 20%
model floor reflects the known phonon / magnetic-scattering scatter of real
metals at 300 K.
Simulation: Boltzmann transport for a free-electron gas with Fermi-Dirac
statistics: chemical potential solved from particle conservation, transport
integrals computed numerically for three scattering laws tau ~ E^r.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit

from ..engine import Check, Pack, Sym

DATA = Path(__file__).parent / "data" / "metals_transport.csv"
KB, QE = 1.380649e-23, 1.602176634e-19  # exact SI
T_F_CU = 8.16e4    # Fermi temperature of copper, K (E_F = 7.0 eV), sets the simulated temperatures
SIGMA_CU = 5.96e7  # S/m


def load():
    rows = list(csv.DictReader(open(DATA)))
    rho = np.array([float(r["resistivity_ohm_m"]) for r in rows])
    return {"X": {"sigma": 1 / rho, "T": np.full(len(rows), 300.0)},
            "y": np.array([float(r["thermal_conductivity_W_mK"]) for r in rows]),
            "sy": np.zeros(len(rows)), "sx": {},
            "train": np.arange(len(rows)) % 2 == 0, "labels": [r["element"] for r in rows]}


@lru_cache(maxsize=None)
def lorenz_ratio(t, r):
    """L / (k_B/e)^2 for free electrons at kT/E_F = t with scattering time tau ~ E^r."""
    n = lambda mu: quad(lambda E: np.sqrt(E) * expit(-(E - mu) / t), 0, mu + 60 * t,
                        points=[mu], limit=400)[0]
    mu = brentq(lambda mu: n(mu) - 2 / 3, 0.5, 1.5, xtol=1e-14)   # same electron density as at T = 0
    x = np.linspace(max(-mu / t, -60.0), 60.0, 600001)
    w = (mu + x * t) ** (1.5 + r) / (4 * np.cosh(x / 2) ** 2)    # sigma(E) * (-df/dx)
    I0, I1, I2 = (np.trapezoid(x ** j * w, x) for j in range(3))
    return (I0 * I2 - I1 ** 2) / I0 ** 2


def simulate(predict):
    checks = []
    for t in (0.002, 0.005):
        for r in (0.0, -0.5, 1.5):
            L = lorenz_ratio(t, r) * (KB / QE) ** 2
            T = t * T_F_CU
            k, s = predict({"sigma": np.array([SIGMA_CU]), "T": np.array([T])})
            checks.append(Check(f"electron gas kT/E_F={t:g}, tau~E^{r:g}", float(k[0] / (SIGMA_CU * T)), L,
                                tol=0.01, sigma_pred=float(s[0] / (SIGMA_CU * T)),
                                note="kappa/(sigma T) from Boltzmann transport, Fermi-Dirac statistics"))
    return checks


PACK = Pack(
    name="wiedemann-franz",
    title="Heat and charge transport in metals (materials)",
    question="Find a law for kappa, the thermal conductivity of a metal, in terms of its electrical "
             "conductivity sigma and temperature T.",
    target=Sym("kappa", "kg*m/(s**3*K)", "thermal conductivity (W m^-1 K^-1)"),
    inputs=[Sym("sigma", "s**3*A**2/(kg*m**3)", "electrical conductivity (S/m)"), Sym("T", "K", "temperature")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE)],
    load=load, simulate=simulate, floor=0.20, reference="pi**2/3*(k_B/e)**2*sigma*T",
    data_note="56 metallic elements at ~300 K (pymatgen / WebElements); 20% model floor; "
              "fits on even rows, scored on odd rows.",
    sim_note="Free-electron Boltzmann transport, kT/E_F = 0.002 and 0.005, three scattering laws; tolerance 1%.",
)
