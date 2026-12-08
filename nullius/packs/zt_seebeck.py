"""Transport pack: the thermoelectric figure of merit from the Seebeck coefficient and the quality factor.

How well a material converts heat into electricity is its figure of merit, zT = S^2 sigma T / kappa. For one
parabolic band with acoustic-phonon scattering it depends on two numbers only: the Seebeck coefficient S, which
says how heavily the sample is doped, and the quality factor B = (k_B/e)^2 sigma_E0 T / kappa_L, which says how
good the material is. With s = |S| e/k_B, exactly,

    zT = s^2 / ( g(s)/B + L(s) ),

where g = 1/F_0(eta) is the weighted-mobility factor and L the Lorenz number in units of (k_B/e)^2; neither has
a closed form in s. Heo, Snyder and co-authors (Energy Environ. Sci. 19, 2026, Eq. 7) give zT(S, B) with the 2020
blend for g and Kim's 2015 fit for L. This pack asks for the same thing to 0.1%.

Data: not measurements. 80 points of the exact relation, S from about 5 to 600 uV/K, B cycled over five values.
0.1% floor; even rows fit, odd rows score.
Simulation: largest error over 400 exact points with B cycled, and the law's deviation from each limiting form.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

from ..engine import Pack, Sym
from . import lorenz_seebeck as ls
from ._exact import load_csv, simulate_exact

KB, QE, K_E = ls.KB, ls.QE, ls.K_E
BS = (0.1, 0.2, 0.4, 0.7, 1.0, 2.0)          # quality factors the grids cycle over


def zt_exact(eta, B, digits=40):
    """(s, zT) at reduced chemical potential eta and quality factor B."""
    with mp.workdps(digits):
        eta, B = mp.mpf(eta), mp.mpf(B)
        s, ell = ls.exact(eta, 0, digits)
        G = mp.log1p(mp.exp(eta)) if eta < 100 else eta + mp.log1p(mp.exp(-eta))
        return s, s * s / (1 / (B * G) + ell)


def _X(s, B):
    return {"S": np.atleast_1d(np.asarray(s, float)) * K_E, "B": np.atleast_1d(np.asarray(B, float))}


@lru_cache(maxsize=None)
def _dense():
    s, B, y = [], [], []
    for i in range(400):
        eta = mp.mpf(-10) + mp.mpf(70) * i / 399 if i < 320 else mp.mpf(60) * (mp.mpf(50)) ** (mp.mpf(i - 319) / 80)
        b = BS[i % len(BS)]
        sv, z = zt_exact(eta, b)
        s.append(float(sv)); B.append(b); y.append(float(z))
    return np.array(s), np.array(B), np.array(y)


def dense():
    s, B, y = _dense()
    return _X(s, B), y


@lru_cache(maxsize=None)
def _far():
    out, b = [], 0.4
    for s in ("0.02", "0.05", "9", "12"):
        with mp.workdps(60):
            sv = mp.mpf(s)
            _, z = zt_exact(ls.eta_of(sv, 60), b, 60)
            limit = 3 * sv ** 2 / mp.pi ** 2 if sv < 1 else b * sv ** 2 * mp.exp(2 - sv)
            out.append((f"{'metal' if sv < 1 else 'semiconductor'}, S e/k_B = {s}, B = {b}", float(sv), b, float(z), float(limit)))
    return tuple(out)


def far():
    return [(name, _X(s, b), y, lim) for name, s, b, y, lim in _far()]


PACK = Pack(
    name="zt-seebeck",
    title="Thermoelectric figure of merit from the Seebeck coefficient and the quality factor (transport theory)",
    question="Find a closed-form law for zT, the thermoelectric figure of merit of a single parabolic band with "
             "acoustic-phonon scattering, from the magnitude S of its Seebeck coefficient and its quality factor B. "
             "Exactly, zT = s**2/(g(s)/B + L(s)) with s = S*e/k_B, g the weighted-mobility factor and L the Lorenz "
             "number in units of (k_B/e)**2; neither has a closed form. For s << 1, zT = 3*s**2/pi**2 minus a term "
             "of order s**3/B; for s >> 1, zT = B*s**2*exp(2 - s). The formula in use (Heo et al. 2026) is off by "
             "up to 4%. Wanted: a law good to 0.1% for every S and every B from 0.1 to 2.",
    target=Sym("zT", "1", "thermoelectric figure of merit"),
    inputs=[Sym("S", "kg*m**2/(s**3*A*K)", "magnitude of the Seebeck coefficient (V/K)"),
            Sym("B", "1", "thermoelectric quality factor")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE)],
    load=load_csv("zt_seebeck.csv", ["S", "B"], "zT", lambda r: f"S = {1e6 * float(r['S']):.3g} uV/K, B = {r['B']}"),
    simulate=simulate_exact(dense, far, where=lambda X, i: f"S = {1e6 * X['S'][i]:.3g} uV/K, B = {X['B'][i]:g}"),
    floor=1e-3, reference="3*(S*e/k_B)**2/pi**2",
    data_note="80 points of the exact relation (40-digit arithmetic), S from about 5 to 600 uV/K, B cycled over 0.1, 0.2, "
              "0.4, 0.7, 1 and 2; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (every S; B cycled over 0.1 to 2) below 0.1%. At S e/k_B = 0.02 "
             "and 0.05 the law's deviation from 3 s^2/pi^2, and at 9 and 12 its deviation from B s^2 exp(2 - s), must "
             "match the exact deviation to 2%.",
)
