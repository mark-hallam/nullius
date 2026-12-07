"""Transport pack: the Seebeck coefficient from the carrier density (the Pisarenko relation), one formula.

For a single parabolic band with acoustic-phonon scattering the Seebeck coefficient depends on the
carrier density n only through p = n/N_c, where N_c = 2 (2 pi m_d k_B T/h^2)^(3/2) is the effective
density of states (an input here, so that laws stay short). Two textbook formulas
cover the two ends: Pisarenko's, S = (k_B/e)(2 - ln p), for lightly doped samples, and the degenerate
(Mott) form, S = (k_B/e) pi^2/(3 t) with t = (3 sqrt(pi) p/4)^(2/3), for heavily doped ones. Where
thermoelectric materials actually work, in between, the better of the two is wrong by up to 13%.
The exact relation is parametric (p = (2/sqrt(pi)) F_{1/2}(eta), s = 2 F_1/F_0 - eta) and has no closed
form. The question: one law S(n) good to 0.1% for every n.

Data: not measurements. 80 points of the exact relation, p from 1e-3 to 1e3 on a logarithmic grid, with
N_c cycled over fixed values. 0.1% floor; even rows fit, odd rows score.
Simulation: largest error over 400 exact points, and at both ends the law's deviation from the textbook
limit (from Pisarenko's formula at p = 1e-6 and 1e-8, from the degenerate form at p = 1e3 and 1e4).
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

from ..engine import Pack, Sym
from ._exact import load_csv, simulate_exact
from .lorenz_seebeck import K_E, KB, QE, exact
from .seebeck_mass import _sommerfeld

NC0 = 2.5e25          # effective density of states used by the simulation gate, m^-3


def sp_exact(eta, digits=40):
    """(s, p) at reduced chemical potential eta: p = n/N_c = (2/sqrt(pi)) F_{1/2}(eta)."""
    with mp.workdps(digits):
        eta = mp.mpf(eta)
        half = mp.mpf(1) / 2
        f = mp.re(-mp.gamma(half + 1) * mp.polylog(half + 1, -mp.exp(eta))) if eta < 60 else _sommerfeld(half, eta)
        return exact(eta, 0, digits)[0], 2 / mp.sqrt(mp.pi) * f


def eta_of_p(p, digits=40):
    with mp.workdps(digits):
        p = mp.mpf(p)
        guess = mp.log(p) if p < 1 else (3 * mp.sqrt(mp.pi) * p / 4) ** (mp.mpf(2) / 3)
        return mp.findroot(lambda eta: sp_exact(eta, digits)[1] - p, guess)


def _X(p):
    p = np.atleast_1d(np.asarray(p, float))
    return {"n": p * NC0, "N_c": np.full(len(p), NC0)}


@lru_cache(maxsize=None)
def _dense():
    etas = np.concatenate([np.linspace(-28.0, 10.0, 260), np.geomspace(10.0, 3000.0, 140)])
    pts = [sp_exact(float(eta)) for eta in etas]
    return np.array([float(b) for _, b in pts]), np.array([float(a) for a, _ in pts]) * K_E


def dense():
    p, S = _dense()
    return _X(p), S


@lru_cache(maxsize=None)
def _far():
    out = []
    for p in ("1e-6", "1e-8", "1e3", "1e4"):
        with mp.workdps(60):
            pv = mp.mpf(p)
            s, _ = sp_exact(eta_of_p(pv, 60), 60)
            t = (3 * mp.sqrt(mp.pi) * pv / 4) ** (mp.mpf(2) / 3)
            limit = 2 - mp.log(pv) if pv < 1 else mp.pi ** 2 / (3 * t)
            name = f"lightly doped, n/N_c = {p}" if pv < 1 else f"heavily doped, n/N_c = {p}"
            out.append((name, float(pv), float(s) * K_E, float(limit) * K_E))
    return tuple(out)


def far():
    return [(name, _X(p), S, lim) for name, p, S, lim in _far()]


PACK = Pack(
    name="pisarenko",
    title="Seebeck coefficient from carrier density: the Pisarenko relation in one formula (transport theory)",
    question="Find one closed-form law for S, the magnitude of the Seebeck coefficient of a single parabolic band "
             "with acoustic-phonon scattering, from its carrier density n and its effective density of states N_c "
             "(N_c = 2*(2*pi*m_d*k_B*T/h**2)**(3/2)). Only p = n/N_c matters. Pisarenko's formula "
             "S = (k_B/e)*(2 - log(p)) holds for p << 1 and the degenerate form S = (k_B/e)*pi**2/(3*t), "
             "t = (3*sqrt(pi)*p/4)**(2/3), for p >> 1; in between the better of the two is off by up to 13%. "
             "Wanted: a law good to 0.1% for every n.",
    target=Sym("S", "kg*m**2/(s**3*A*K)", "magnitude of the Seebeck coefficient (V/K)"),
    inputs=[Sym("n", "1/m**3", "carrier density"), Sym("N_c", "1/m**3", "effective density of states")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE)],
    load=load_csv("pisarenko_spb.csv", ["n", "N_c"], "S", lambda r: f"n/N_c = {float(r['p']):.3g}"),
    simulate=simulate_exact(dense, far, where=lambda X, i: f"n/N_c = {X['n'][i] / NC0:.3g}"),
    floor=1e-3, reference="k_B/e*(2 - log(n/N_c))",
    data_note="80 points of the exact relation (Fermi-Dirac integrals, 40-digit arithmetic), n/N_c from 1e-3 to 1e3, "
              "N_c cycled over fixed values; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (n/N_c from 1e-12 to 1e5) below 0.1%. At n/N_c = 1e-6 and "
             "1e-8 the law's deviation from Pisarenko's formula, and at 1e3 and 1e4 its deviation from the degenerate "
             "form, must match the exact deviation to 2%.",
)
