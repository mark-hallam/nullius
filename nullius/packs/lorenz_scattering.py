"""Transport packs: the Lorenz number from the Seebeck coefficient for other scattering mechanisms.

The Lorenz pack and the formula in general use (Kim et al. 2015) assume acoustic-phonon scattering,
relaxation time tau ~ E^(-1/2). With tau ~ E^(lam - 1/2):

    s = S e/k_B = (lam+2) F_{lam+1} / ((lam+1) F_lam) - eta
    L (e/k_B)^2 = [(lam+1)(lam+3) F_lam F_{lam+2} - (lam+2)^2 F_{lam+1}^2] / ((lam+1)^2 F_lam^2)

lam = 1 (tau ~ E^(1/2), polar-optical-like) takes L from (pi^2/3) down to 3 (k_B/e)^2; lam = 2 (tau ~ E^(3/2),
ionised-impurity scattering, which dominates in heavily doped semiconductors at low temperature) takes
it UP to 4 (k_B/e)^2, so the acoustic formula is wrong there by up to 50%. Two packs, one per lam.

Data: 80 exact points each, S from 2 to 1200 uV/K (40-digit arithmetic). 0.1% floor; even rows fit, odd
rows score. Simulation: largest error over 400 exact points, and the law's deviation from the limiting
value far out in each limit.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

from ..engine import Pack, Sym
from ._exact import load_csv, simulate_exact
from .lorenz_seebeck import K_E, KB, QE, fermi

NAMES = {1: ("lorenz-polar", "tau ~ E^(1/2), polar-optical-like scattering", 3),
         2: ("lorenz-impurity", "tau ~ E^(3/2), ionised-impurity scattering", 4)}


def _poly(j, eta):
    """F_j(eta) for integer j and large eta: a polynomial, up to terms of order exp(-eta)."""
    pi = mp.pi
    return {1: eta ** 2 / 2 + pi ** 2 / 6, 2: eta ** 3 / 3 + pi ** 2 * eta / 3,
            3: eta ** 4 / 4 + pi ** 2 * eta ** 2 / 2 + 7 * pi ** 4 / 60,
            4: eta ** 5 / 5 + 2 * pi ** 2 * eta ** 3 / 3 + 7 * pi ** 4 * eta / 15}[j]


def exact_lam(eta, lam, digits=40):
    """(S e/k_B, L (e/k_B)^2) at reduced chemical potential eta for scattering exponent lam = 1 or 2."""
    with mp.workdps(digits):
        eta = mp.mpf(eta)
        f = (lambda j: fermi(j, eta)) if eta < 80 else (lambda j: _poly(j, eta))
        f0, f1, f2 = f(lam), f(lam + 1), f(lam + 2)
        return ((lam + 2) * f1 / ((lam + 1) * f0) - eta,
                ((lam + 1) * (lam + 3) * f0 * f2 - (lam + 2) ** 2 * f1 ** 2) / ((lam + 1) ** 2 * f0 ** 2))


def eta_of(s, lam, digits=40):
    with mp.workdps(digits):
        s = mp.mpf(s)
        guess = (lam + 1) * mp.pi ** 2 / (3 * s) if s < 1 else (lam + 2) - s
        return mp.findroot(lambda eta: exact_lam(eta, lam, digits)[0] - s, guess)


def _make(lam):
    name, what, classical = NAMES[lam]

    @lru_cache(maxsize=None)
    def _dense():
        etas = np.concatenate([np.linspace(-28.0, 10.0, 260), np.geomspace(10.0, 3000.0, 140)])
        pts = [exact_lam(float(eta), lam) for eta in etas]
        return np.array([float(a) for a, _ in pts]) * K_E, np.array([float(b) for _, b in pts]) * K_E ** 2

    def dense():
        S, L = _dense()
        return {"S": S}, L

    @lru_cache(maxsize=None)
    def _far():
        out = []
        for s in ("0.02", "0.05", str(lam + 9), str(lam + 12)):
            with mp.workdps(60):
                sv = mp.mpf(s)
                _, ell = exact_lam(eta_of(sv, lam, 60), lam, 60)
                limit = mp.pi ** 2 / 3 if sv < 1 else mp.mpf(classical)
                out.append((f"{'metal' if sv < 1 else 'semiconductor'}, S e/k_B = {s}", float(sv) * K_E,
                            float(ell) * K_E ** 2, float(limit) * K_E ** 2))
        return tuple(out)

    def far():
        return [(n, {"S": np.array([S])}, L, lim) for n, S, L, lim in _far()]

    return Pack(
        name=name,
        title=f"Lorenz number from the Seebeck coefficient, {what} (transport theory, closed form wanted)",
        question=f"Find a closed-form law for L, the Lorenz number of a single parabolic band with {what}, as a "
                 "function of the magnitude S of its Seebeck coefficient. With s = S*e/k_B, L*(e/k_B)**2 runs from "
                 f"pi**2/3 for metals to {classical} for non-degenerate semiconductors; the exact relation is parametric "
                 "and has no closed form, and the formula in general use, fitted for acoustic-phonon scattering, "
                 f"is off by up to {33 if lam == 1 else 50}% here. Wanted: a law good to 0.1% for every S.",
        target=Sym("L", "kg**2*m**4/(s**6*A**2*K**2)", "Lorenz number (W Ohm K^-2)"),
        inputs=[Sym("S", "kg*m**2/(s**3*A*K)", "magnitude of the Seebeck coefficient (V/K)")],
        constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE)],
        load=load_csv(f"lorenz_lam{lam}_spb.csv", ["S"], "L", lambda r: f"S = {1e6 * float(r['S']):.0f} uV/K"),
        simulate=simulate_exact(dense, far, where=lambda X, i: f"S = {1e6 * X['S'][i]:.0f} uV/K"),
        floor=1e-3, reference="pi**2/3*(k_B/e)**2",
        data_note="80 points of the exact relation (Fermi-Dirac integrals, 40-digit arithmetic), S from 2 to 1200 uV/K; "
                  "0.1% floor; fits on even rows, scored on odd rows.",
        sim_note="Largest relative error over 400 exact points (s = 0.001 to 30) below 0.1%. At s = 0.02 and 0.05 the "
                 f"law's deviation from pi^2/3, and at s = {lam + 9} and {lam + 12} its deviation from {classical}, must "
                 "match the exact deviation to 2%.",
    )


POLAR, IMPURITY = _make(1), _make(2)
