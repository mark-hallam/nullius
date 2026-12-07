"""Materials pack 2 (an open question): heat conduction in metals, electrons plus lattice.

Sommerfeld's law, kappa = (pi^2/3)(k_B/e)^2 sigma T, counts only the heat carried by electrons, and the
first metals pack shows real metals do not follow it to 20%. This pack asks what the rest is: it gives the
proposer the lattice properties of each metal (atomic mass, atomic volume, sound velocity, melting point,
thermal expansion) and asks for one law that covers every metal. There is no accepted closed-form answer.

Data: 49 metallic elements at about 300 K (pymatgen's elemental table, sourced from WebElements): every
metal of the first metals pack for which all seven quantities are tabulated. Fits on even rows, scored on
odd rows. Model floor 10%, fixed before any fitting: handbook thermal conductivities of the elements
scatter by about 5-10% with purity and texture, and the resistivities by a few per cent. Every row is at
300 K, so the data cannot fix how the lattice term depends on temperature.

Simulation (three kinds of check, none of them fitted to anything):
  1. Rigid lattice. Scale every atomic mass by 1e8 with the forces unchanged: sound slows by 1e4, the
     lattice can no longer carry heat, and what is left is an electron gas. The law must then give the
     Boltzmann-transport Lorenz ratio (the first metals pack's simulator), to 1%.
  2. Mass scaling of the lattice term. With the electrons switched off (sigma -> 0), a classical lattice
     whose masses are all multiplied by 4 has exactly half the thermal conductivity: time rescales by
     sqrt(4) and nothing else changes. Measured here by molecular dynamics of an anharmonic chain
     (Green-Kubo heat-current integral), then demanded of the law to 2% for a heavy, soft metal (lead,
     whose Debye temperature is far below 300 K, so the lattice is classical).
  3. The lattice term is positive: an insulating crystal conducts heat.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..engine import Check, Pack, Sym
from .wiedemann_franz import KB, QE, SIGMA_CU, T_F_CU, lorenz_ratio

DATA = Path(__file__).parent / "data" / "metals_lattice.csv"
HBAR = 1.054571817e-34      # exact SI (h / 2 pi)
U = 1.66053906660e-27       # atomic mass constant, kg (CODATA 2018)
N_A = 6.02214076e23         # exact SI
RIGID = 1e8                 # mass factor of the rigid-lattice limit
NO_ELECTRONS = 1e-30        # S/m: electrons switched off
# name -> (atomic mass kg, atomic volume m^3, sound velocity m/s, melting point K, expansion 1/K)
COPPER = (63.546 * U, 7.11e-6 / N_A, 3570.0, 1357.77, 16.5e-6)
LEAD = (207.2 * U, 18.26e-6 / N_A, 1260.0, 600.61, 28.9e-6)


def load():
    rows = list(csv.DictReader(open(DATA)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return {"X": {"sigma": 1 / col("resistivity_ohm_m"), "T": np.full(len(rows), 300.0),
                  "M_a": col("atomic_mass_u") * U, "V_a": col("molar_volume_cm3") * 1e-6 / N_A,
                  "v_s": col("sound_velocity_m_s"), "T_m": col("melting_point_K"),
                  "alpha": col("expansion_1e6_per_K") * 1e-6},
            "y": col("thermal_conductivity_W_mK"), "sy": np.zeros(len(rows)), "sx": {},
            "train": np.arange(len(rows)) % 2 == 0, "labels": [r["element"] for r in rows]}


def _green_kubo(mass, n=32, steps=20000, seed=7):
    """Green-Kubo integral of the heat current of an anharmonic (FPU-beta) ring of n atoms.

    Atoms start at their rest positions with velocities drawn once from a fixed seed and divided by
    sqrt(mass), so every mass starts with the same kinetic energy (the same temperature); the time step
    is a fixed fraction of the harmonic period sqrt(mass / k)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1.0, n)
    w -= w.mean()
    x, v = np.zeros(n), w / np.sqrt(mass)
    dt = 0.02 * np.sqrt(mass)

    def force_and_bond(x):
        d = np.roll(x, -1) - x                 # stretch of the bond to the right of each atom
        f = d + d ** 3                          # bond tension (k = 1, beta = 1)
        return f - np.roll(f, 1), f

    a, bond = force_and_bond(x)
    a = a / mass
    J = np.empty(steps)
    for i in range(steps):
        J[i] = -0.5 * np.sum((v + np.roll(v, -1)) * bond)    # energy flowing to the right
        v_half = v + 0.5 * dt * a
        x = x + dt * v_half
        a, bond = force_and_bond(x)
        a = a / mass
        v = v_half + 0.5 * dt * a
    lags = steps // 10
    acf = np.array([np.mean(J[: steps - k] * J[k:]) for k in range(lags)])
    return float(np.trapezoid(acf) * dt)       # proportional to the thermal conductivity


@lru_cache(maxsize=None)
def mass_scaling_ratio(factor=4.0):
    """Lattice thermal conductivity with every mass multiplied by `factor`, over the original: measured."""
    return _green_kubo(factor) / _green_kubo(1.0)


def _inputs(metal, mass_factor, sigma, T):
    M, V, v, Tm, al = metal
    one = np.ones(1)
    return {"sigma": sigma * one, "T": T * one, "M_a": M * mass_factor * one, "V_a": V * one,
            "v_s": v / np.sqrt(mass_factor) * one, "T_m": Tm * one, "alpha": al * one}


def simulate(predict):
    checks = []
    for t in (0.002, 0.005):
        for r in (0.0, -0.5, 1.5):
            L = lorenz_ratio(t, r) * (KB / QE) ** 2
            T = t * T_F_CU
            k, s = predict(_inputs(COPPER, RIGID, SIGMA_CU, T))
            checks.append(Check(f"rigid lattice, electron gas kT/E_F={t:g}, tau~E^{r:g}",
                                float(k[0] / (SIGMA_CU * T)), L, tol=0.01, sigma_pred=float(s[0] / (SIGMA_CU * T)),
                                note="atomic masses x 1e8: kappa/(sigma T) from Boltzmann transport"))
    k1, s1 = predict(_inputs(LEAD, 1.0, NO_ELECTRONS, 300.0))
    k4, s4 = predict(_inputs(LEAD, 4.0, NO_ELECTRONS, 300.0))
    with np.errstate(all="ignore"):
        ratio = float(k4[0] / k1[0])
    # No allowance for the fitted constants' uncertainty: the scaling is an exact symmetry of classical
    # dynamics, so a law must have it built in (a fitted amplitude cancels in the ratio; a fitted mass
    # exponent that misses the symmetry by more than the tolerance is a wrong law).
    checks.append(Check("lattice term, all masses x 4 (electrons off)", ratio, mass_scaling_ratio(4.0), tol=0.02,
                        note="classical lattice dynamics: conductivity scales as mass^(-1/2); molecular dynamics"))
    checks.append(Check("lattice term is positive (electrons off)", float(np.sign(k1[0])), 1.0, tol=1e-9,
                        note="an insulating crystal conducts heat"))
    return checks


PACK = Pack(
    name="metals-lattice",
    title="Heat conduction in metals: electrons and lattice (materials, open question)",
    question="Find one law for kappa, the thermal conductivity of a metallic element, from its electrical "
             "conductivity sigma, the temperature T and its lattice properties: atomic mass M_a, volume per "
             "atom V_a, sound velocity v_s, melting point T_m and linear thermal expansion coefficient alpha. "
             "Electrons alone (Sommerfeld's law) do not explain the data; no accepted closed-form law exists.",
    target=Sym("kappa", "kg*m/(s**3*K)", "thermal conductivity (W m^-1 K^-1)"),
    inputs=[Sym("sigma", "s**3*A**2/(kg*m**3)", "electrical conductivity (S/m)"), Sym("T", "K", "temperature"),
            Sym("M_a", "kg", "mass of one atom"), Sym("V_a", "m**3", "volume per atom (molar volume / N_A)"),
            Sym("v_s", "m/s", "velocity of sound"), Sym("T_m", "K", "melting point"),
            Sym("alpha", "1/K", "coefficient of linear thermal expansion")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE),
               Sym("hbar", "kg*m**2/s", "reduced Planck constant", HBAR)],
    load=load, simulate=simulate, floor=0.10, reference="pi**2/3*(k_B/e)**2*sigma*T",
    data_note="49 metallic elements at ~300 K (pymatgen / WebElements); 10% model floor; fits on even rows, "
              "scored on odd rows. Every row is at 300 K: the data cannot fix a temperature dependence.",
    sim_note="(1) Rigid lattice (atomic masses x 1e8, sound velocity / 1e4, other inputs unchanged): the law must "
             "reduce to free-electron Boltzmann transport, kappa/(sigma T) to 1%. (2) Electrons off (sigma -> 0): "
             "multiplying every mass by 4 (so v_s halves; V_a, T_m, alpha unchanged) must halve kappa, to 2%. "
             "(3) Electrons off: kappa must be positive.",
)
