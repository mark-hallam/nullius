"""Physics pack 2: thermal radiation spectrum.

Data: COBE/FIRAS CMB monopole spectrum (Fixsen et al. 1996), 43 frequencies,
the most precisely measured blackbody in nature. The temperature T is a
nuisance parameter fitted from the training half (interleaved split).
Simulation / limits: classical equipartition at low frequency (established
independently, e.g. radio), and finite total radiated energy (no ultraviolet
catastrophe), each checked at 2.725 K, 300 K and 5772 K.
"""
import csv
from pathlib import Path

import numpy as np

from ..engine import Check, Pack, Sym

DATA = Path(__file__).parent / "data" / "firas_monopole.csv"
H, KB, C = 6.62607015e-34, 1.380649e-23, 299792458.0  # exact SI


def planck(nu, T):
    return 2 * H * nu ** 3 / C ** 2 / np.expm1(H * nu / (KB * T))


def load():
    rows = list(csv.DictReader(open(DATA)))
    nu = np.array([float(r["freq_cm1"]) for r in rows]) * 100 * C
    return {"X": {"nu": nu}, "y": np.array([float(r["intensity_MJy_sr"]) for r in rows]) * 1e-20,
            "sy": np.array([float(r["sigma_kJy_sr"]) for r in rows]) * 1e-23, "sx": {},
            "train": np.arange(len(rows)) % 2 == 0,
            "labels": [f"{r['freq_cm1']} cm^-1" for r in rows]}


def simulate(predict):
    checks = []
    for T in (2.725, 300.0, 5772.0):
        nu0 = 1e-4 * KB * T / H
        B, s = predict({"nu": np.array([nu0]), "T": np.array([T])})
        checks.append(Check(f"classical limit (h nu/kT = 1e-4), T = {T:g} K", float(B[0]),
                            2 * nu0 ** 2 * KB * T / C ** 2, tol=1e-3, sigma_pred=float(s[0]),
                            note="Rayleigh-Jeans equipartition must hold as nu -> 0"))
        x = np.geomspace(1e-8, 160.0, 200001)
        Bx, _ = predict({"nu": x * KB * T / H, "T": np.full(x.size, T)})
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (Bx[1:] + Bx[:-1]) * np.diff(x))])
        i80 = np.searchsorted(x, 80.0)
        checks.append(Check(f"finite total energy, T = {T:g} K", float(cum[-1]), float(cum[i80]), tol=1e-6,
                            note="integral to h nu = 160 kT vs 80 kT must have converged"))
    return checks


PACK = Pack(
    name="blackbody",
    title="Thermal radiation spectrum (physics)",
    question="Find a law for B, the spectral radiance per unit frequency of a body in thermal equilibrium "
             "at temperature T, as a function of frequency nu.",
    target=Sym("B", "kg/s**2", "spectral radiance per unit frequency (W m^-2 Hz^-1 sr^-1)"),
    inputs=[Sym("nu", "1/s", "frequency"), Sym("T", "K", "temperature of the emitter")],
    constants=[Sym("h", "kg*m**2/s", "Planck constant", H), Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB),
               Sym("c", "m/s", "speed of light", C)],
    load=load, simulate=simulate, floor=0.0, nuisance={"T": 3.0},
    reference="2*h*nu**3/c**2/(exp(h*nu/(k_B*T))-1)",
    data_note="COBE/FIRAS CMB monopole spectrum, 43 points, 68-640 GHz; published 1-sigma errors; "
              "T fitted on even-indexed points, scored on odd-indexed points.",
    sim_note="Low-frequency classical limit (tolerance 0.1%) and convergence of total energy, at 2.725 K, 300 K, 5772 K.",
)
