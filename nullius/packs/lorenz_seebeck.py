"""Transport pack (an open question with an exact answer): the Lorenz number from the Seebeck coefficient.

To split a measured thermal conductivity into its electronic and lattice parts one needs the Lorenz
number L, and L depends on how degenerate the electrons are. The Seebeck coefficient S measures exactly
that, so L is a function of S. For a single parabolic band with acoustic-phonon scattering the relation
is exact but only parametric (both are ratios of Fermi-Dirac integrals of the reduced chemical potential);
it has no closed form. The formula in general use, L = 1.5 + exp(-|S| / 116 uV/K) in 1e-8 W Ohm K^-2
(Kim, Gibbs, Tang, Wang and Snyder, APL Materials 3, 041506, 2015), is a fit, good to about 4%.
The question: is there a closed form that is good to a part in a thousand?

Data: not measurements. 80 points of the exact relation, equally spaced in S from 2 to 1200 uV/K,
computed from Fermi-Dirac integrals with 40-digit arithmetic (scripts/build_datasets.py). Model floor
0.1%, fixed before any fitting: far below the few per cent to which S is ever measured, so a law that
passes is exact for every practical purpose. Fits on even rows, scored on odd rows.

Simulation: the two limits, computed from the same integrals far outside the range of the data.
  Degenerate metal (S -> 0): L -> (pi^2/3)(k_B/e)^2, and the approach is exactly L0 - L = S^2.
  Non-degenerate semiconductor (S -> infinity): L -> 2 (k_B/e)^2, and (L - 2 (k_B/e)^2) exp(S e/k_B)
  -> (e_Euler^2 / 4)(k_B/e)^2.
"""
import csv
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np

from ..engine import Check, Pack, Sym

DATA = Path(__file__).parent / "data" / "lorenz_spb.csv"
KB, QE = 1.380649e-23, 1.602176634e-19  # exact SI
K_E = KB / QE                            # V/K


def fermi(j, eta):
    """Complete Fermi-Dirac integral: int_0^inf x^j / (1 + exp(x - eta)) dx."""
    return -mp.gamma(j + 1) * mp.polylog(j + 1, -mp.exp(eta))


def exact(eta, lam=0, digits=40):
    """(S e/k_B, L (e/k_B)^2) of a parabolic band at reduced chemical potential eta; relaxation time
    tau ~ E^(lam - 1/2), lam = 0 being acoustic-phonon scattering."""
    with mp.workdps(digits):
        eta = mp.mpf(eta)
        f0, f1, f2 = fermi(lam, eta), fermi(lam + 1, eta), fermi(lam + 2, eta)
        s = (lam + 2) * f1 / ((lam + 1) * f0) - eta
        ell = ((lam + 1) * (lam + 3) * f0 * f2 - (lam + 2) ** 2 * f1 ** 2) / ((lam + 1) ** 2 * f0 ** 2)
        return s, ell


def eta_of(s, digits=40):
    """Reduced chemical potential at which the dimensionless Seebeck coefficient equals s."""
    with mp.workdps(digits):
        s = mp.mpf(s)
        guess = mp.pi ** 2 / (3 * s) if s < 1 else 2 - s
        return mp.findroot(lambda eta: exact(eta, 0, digits)[0] - s, guess)


def load():
    rows = list(csv.DictReader(open(DATA)))
    return {"X": {"S": np.array([float(r["S_V_per_K"]) for r in rows])},
            "y": np.array([float(r["L_W_Ohm_per_K2"]) for r in rows]), "sy": np.zeros(len(rows)), "sx": {},
            "train": np.arange(len(rows)) % 2 == 0,
            "labels": [f"S = {1e6 * float(r['S_V_per_K']):.0f} uV/K" for r in rows]}


@lru_cache(maxsize=None)
def limits():
    """Exact values far outside the data: (name, S in V/K, L in W Ohm K^-2, kind)."""
    out = []
    for s in ("1e-3", "1e-4"):
        with mp.workdps(60):
            _, ell = exact(eta_of(s, 60), 0, 60)
            out.append((f"degenerate, S e/k_B = {s}", float(mp.mpf(s)) * K_E, float(ell), float((mp.pi ** 2 / 3 - ell) / mp.mpf(s) ** 2)))
    for s in ("20", "24"):
        with mp.workdps(60):
            _, ell = exact(eta_of(s, 60), 0, 60)
            out.append((f"non-degenerate, S e/k_B = {s}", float(mp.mpf(s)) * K_E, float(ell), float((ell - 2) * mp.exp(mp.mpf(s)))))
    return tuple(out)


@lru_cache(maxsize=None)
def dense():
    """The exact relation on 400 points between and beyond the data rows: (S in V/K, L in W Ohm K^-2)."""
    etas = np.concatenate([np.linspace(-28.0, 10.0, 260), np.geomspace(10.0, 3000.0, 140)])
    pts = [exact(float(eta)) for eta in etas]
    return (np.array([float(a) for a, _ in pts]) * K_E, np.array([float(b) for _, b in pts]) * K_E ** 2)


def simulate(predict):
    checks = []
    S_grid, L_grid = dense()
    L, _ = predict({"S": S_grid})
    with np.errstate(all="ignore"):
        err = np.abs(L / L_grid - 1)
    worst = float(np.nanmax(err)) if np.all(np.isfinite(err)) else float("inf")
    at = float(S_grid[int(np.nanargmax(err))]) if np.isfinite(worst) else float("nan")
    checks.append(Check("largest error anywhere (400 exact points)", 1 + worst, 1.0, tol=1e-3,
                        note=f"1 + largest relative error; it occurs at S = {1e6 * at:.0f} uV/K"))
    L0 = np.pi ** 2 / 3
    for name, S, ell, shape in limits():
        L, sig = predict({"S": np.array([S])})
        lp, s = float(L[0]) / K_E ** 2, S / K_E
        checks.append(Check(f"{name}: value", lp, ell, tol=1e-6, sigma_pred=float(sig[0]) / K_E ** 2,
                            note="L (e/k_B)^2 from Fermi-Dirac integrals"))
        if s < 1:
            checks.append(Check(f"{name}: approach to the metallic limit", (L0 - lp) / s ** 2, shape, tol=0.01,
                                sigma_pred=float(sig[0]) / K_E ** 2 / s ** 2, note="(L0 - L)/S^2, exactly 1 as S -> 0"))
        else:
            checks.append(Check(f"{name}: approach to the classical limit", (lp - 2) * float(np.exp(s)), shape, tol=0.01,
                                sigma_pred=float(sig[0]) / K_E ** 2 * float(np.exp(s)),
                                note="(L (e/k_B)^2 - 2) exp(S e/k_B), tends to e^2/4"))
    return checks


PACK = Pack(
    name="lorenz-seebeck",
    title="Lorenz number from the Seebeck coefficient (transport theory, closed form wanted)",
    question="Find a closed-form law for L, the Lorenz number of a single parabolic band with acoustic-phonon "
             "scattering, as a function of the magnitude S of its Seebeck coefficient. The exact relation is "
             "parametric (ratios of Fermi-Dirac integrals) and has no closed form; the formula in general use, "
             "L = 1.5e-8 + 1e-8*exp(-S/116e-6), is a fit good to about 4%. Wanted: a law good to 0.1% for every S.",
    target=Sym("L", "kg**2*m**4/(s**6*A**2*K**2)", "Lorenz number (W Ohm K^-2)"),
    inputs=[Sym("S", "kg*m**2/(s**3*A*K)", "magnitude of the Seebeck coefficient (V/K)")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE)],
    load=load, simulate=simulate, floor=1e-3, reference="pi**2/3*(k_B/e)**2",
    data_note="80 points of the exact relation (Fermi-Dirac integrals, 40-digit arithmetic), S from 2 to 1200 uV/K; "
              "0.1% floor; fits on even rows, scored on odd rows. With s = S*e/k_B the data span s = 0.02 to 14.",
    sim_note="Exact limits outside the data. Metallic (s = 1e-3, 1e-4): L to 1e-6 and (pi^2/3 - L(e/k_B)^2)/s^2 = 1 "
             "to 1%. Largest relative error over 400 exact points from s = 0.001 to 30 must be below 0.1%. Classical (s = 20, 24): L to 1e-6 and (L(e/k_B)^2 - 2)*exp(s) = e_Euler^2/4 = 1.8473 to 1%.",
)
