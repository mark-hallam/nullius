"""Materials pack 3 (an open question): heat conduction in metals, with the magnetism of the 4f shell.

The lattice pack's campaign ended with a clear pattern: no law built from mass, volume, sound velocity,
melting point and thermal expansion covers the rare-earth metals. This pack adds what that pack left out
on purpose: the magnetic moment of the 4f shell.

Data: the same 49 metals and the same file as the lattice pack. Two inputs are added, both computed from
Hund's rules for the 4f shell of the ion as it sits in the metal (trivalent, except divalent Eu and Yb;
see Jensen and Mackintosh, "Rare Earth Magnetism", ch. 1), not fitted and not measured:
  dG      de Gennes factor (g_J - 1)^2 J (J + 1): the strength of the exchange coupling between the 4f
          moment and the conduction electrons;
  mu_eff  effective moment g_J sqrt(J (J + 1)), in Bohr magnetons.
Both are zero for every metal without a 4f moment. The magnetism of the 3d metals (Fe, Co, Ni, Cr, Mn) is
carried by the conduction electrons themselves and is NOT described by these numbers: for them dG and
mu_eff are zero, by construction and stated here before any fitting.

Model floor 10% and the split (even rows fit, odd rows scored) are those of the lattice pack.
Simulation: the lattice pack's checks, for metals without a 4f moment (dG = mu_eff = 0).
"""
from fractions import Fraction

import numpy as np

from ..engine import Pack, Sym
from . import metals_lattice as lattice

# number of 4f electrons of the ion in the metal
F_ELECTRONS = {"La": 0, "Ce": 1, "Pr": 2, "Nd": 3, "Pm": 4, "Sm": 5, "Eu": 7, "Gd": 7, "Tb": 8, "Dy": 9,
               "Ho": 10, "Er": 11, "Tm": 12, "Yb": 14, "Lu": 14}


def hund(n: int):
    """Ground-state S, L, J of a 4f^n shell from Hund's rules."""
    ml = [3, 2, 1, 0, -1, -2, -3]
    up, down = min(n, 7), max(n - 7, 0)
    S = Fraction(up - down, 2)
    L = abs(sum(ml[:up]) + sum(ml[:down]))
    J = abs(L - S) if n < 7 else L + S
    return S, L, J


def moments(element: str) -> tuple[float, float]:
    """(de Gennes factor, effective moment in Bohr magnetons) of an element's 4f shell; zeros without one."""
    n = F_ELECTRONS.get(element, 0)
    S, L, J = hund(n)
    if J == 0:
        return 0.0, 0.0
    g = Fraction(3, 2) + (S * (S + 1) - L * (L + 1)) / (2 * J * (J + 1))
    return float((g - 1) ** 2 * J * (J + 1)), float(g) * float(J * (J + 1)) ** 0.5


def load():
    D = lattice.load()
    m = np.array([moments(el) for el in D["labels"]])
    D["X"] = dict(D["X"], dG=m[:, 0], mu_eff=m[:, 1])
    return D


def simulate(predict):
    def no_moment(X):
        n = len(X["sigma"])
        return predict(dict(X, dG=np.zeros(n), mu_eff=np.zeros(n)))
    return lattice.simulate(no_moment)


DATA = lattice.DATA
PACK = Pack(
    name="metals-magnetic",
    title="Heat conduction in metals: electrons, lattice and 4f magnetism (materials, open question)",
    question="Find one law for kappa, the thermal conductivity of a metallic element, from its electrical "
             "conductivity sigma, the temperature T, its lattice properties (atomic mass M_a, volume per atom V_a, "
             "sound velocity v_s, melting point T_m, linear thermal expansion alpha) and the magnetism of its 4f "
             "shell (de Gennes factor dG and effective moment mu_eff, both zero for metals without a 4f moment). "
             "Laws built from the lattice properties alone fail on the rare-earth metals.",
    target=lattice.PACK.target,
    inputs=lattice.PACK.inputs + [
        Sym("dG", "1", "de Gennes factor (g_J-1)^2 J(J+1) of the 4f shell; 0 without a 4f moment"),
        Sym("mu_eff", "1", "effective 4f moment g_J sqrt(J(J+1)) in Bohr magnetons; 0 without a 4f moment")],
    constants=lattice.PACK.constants,
    load=load, simulate=simulate, floor=0.10, reference="pi**2/3*(k_B/e)**2*sigma*T",
    data_note="49 metallic elements at ~300 K (pymatgen / WebElements); 10% model floor; fits on even rows, "
              "scored on odd rows. Every row is at 300 K. dG and mu_eff come from Hund's rules, not from data; "
              "11 of the 49 metals are rare earths and 9 of those have a 4f moment.",
    sim_note=lattice.PACK.sim_note + " All simulated metals have no 4f moment (dG = mu_eff = 0).",
)
