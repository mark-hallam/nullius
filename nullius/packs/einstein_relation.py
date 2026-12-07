"""Device-physics pack: the generalised Einstein relation, diffusion coefficient over mobility.

In a non-degenerate semiconductor D/mu = k_B T/e. In a doped one the carriers are a degenerate gas and
D/mu = (k_B T/e) R, R = d eta / d ln u = 2 F_{1/2}(eta)/F_{-1/2}(eta), where u = n/N_c = (2/sqrt(pi)) F_{1/2}(eta)
and N_c is the effective density of states. Device simulators need R, and the reduced Fermi level eta,
as functions of u. The classical series is Joyce and Dixon's (1977); full-range fits were given by
Nilsson (1973, 1978) and others, good to about 0.005-0.01 in eta and about 1% in D/mu.
The question: a closed form for D/mu good to 0.1% at every carrier density, with exact limits.

Data: not measurements. 80 points of the exact relation, u from 1e-3 to 1e3 on a logarithmic grid, with
N_c and the temperature cycled over fixed values. 0.1% floor; even rows fit, odd rows score.
Simulation: largest error over 400 exact points, and the law's deviation from the limiting form far out
in each limit: from k_B T/e at u = 1e-6 and 1e-8, from (k_B T/e)(2 v/3), v = (3 sqrt(pi) u/4)^(2/3), at
u = 1e4 and 1e5.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

from ..engine import Pack, Sym
from ._exact import load_csv, simulate_exact
from .lorenz_seebeck import KB, QE
from .seebeck_mass import _sommerfeld

NC0, T0 = 2.5e25, 300.0


def ur_exact(eta, digits=40):
    """(u, R) at reduced Fermi level eta: u = n/N_c, R = (D/mu)/(k_B T/e)."""
    with mp.workdps(digits):
        eta = mp.mpf(eta)
        half = mp.mpf(1) / 2
        if eta < 60:
            x = mp.exp(eta)
            fp = mp.re(-mp.gamma(half + 1) * mp.polylog(half + 1, -x))
            fm = mp.re(-mp.gamma(half) * mp.polylog(half, -x))
        else:
            fp, fm = _sommerfeld(half, eta), _sommerfeld(-half, eta)
        return 2 / mp.sqrt(mp.pi) * fp, 2 * fp / fm


def eta_of_u(u, digits=40):
    with mp.workdps(digits):
        u = mp.mpf(u)
        guess = mp.log(u) if u < 1 else (3 * mp.sqrt(mp.pi) * u / 4) ** (mp.mpf(2) / 3)
        return mp.findroot(lambda eta: ur_exact(eta, digits)[0] - u, guess)


def _X(u):
    u = np.atleast_1d(np.asarray(u, float))
    return {"n": u * NC0, "N_c": np.full(len(u), NC0), "T": np.full(len(u), T0)}


@lru_cache(maxsize=None)
def _dense():
    etas = np.concatenate([np.linspace(-28.0, 10.0, 260), np.geomspace(10.0, 2000.0, 140)])
    pts = [ur_exact(float(eta)) for eta in etas]
    return np.array([float(a) for a, _ in pts]), np.array([float(b) for _, b in pts]) * KB * T0 / QE


def dense():
    u, y = _dense()
    return _X(u), y


@lru_cache(maxsize=None)
def _far():
    out = []
    for u in ("1e-6", "1e-8", "1e4", "1e5"):
        with mp.workdps(60):
            uv = mp.mpf(u)
            _, R = ur_exact(eta_of_u(uv, 60), 60)
            limit = mp.mpf(1) if uv < 1 else 2 * (3 * mp.sqrt(mp.pi) * uv / 4) ** (mp.mpf(2) / 3) / 3
            name = f"non-degenerate, n/N_c = {u}" if uv < 1 else f"degenerate, n/N_c = {u}"
            out.append((name, float(uv), float(R) * KB * T0 / QE, float(limit) * KB * T0 / QE))
    return tuple(out)


def far():
    return [(name, _X(u), y, lim) for name, u, y, lim in _far()]


PACK = Pack(
    name="einstein-relation",
    title="Generalised Einstein relation: diffusion coefficient over mobility (device physics, closed form wanted)",
    question="Find a closed-form law for D_mu, the ratio of diffusion coefficient to mobility of carriers in a "
             "parabolic band, from the carrier density n, the effective density of states N_c and the temperature T. "
             "With u = n/N_c: D_mu = k_B*T/e for u << 1 (first correction factor 1 + u/sqrt(8)) and "
             "D_mu = (k_B*T/e)*(2*v/3), v = (3*sqrt(pi)*u/4)**(2/3), for u >> 1; the exact relation is a ratio of "
             "Fermi-Dirac integrals with no closed form. Wanted: a law good to 0.1% for every n.",
    target=Sym("D_mu", "kg*m**2/(s**3*A)", "diffusion coefficient over mobility (V)"),
    inputs=[Sym("n", "1/m**3", "carrier density"), Sym("N_c", "1/m**3", "effective density of states"),
            Sym("T", "K", "temperature")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB), Sym("e", "A*s", "elementary charge", QE)],
    load=load_csv("einstein_relation.csv", ["n", "N_c", "T"], "D_mu", lambda r: f"n/N_c = {float(r['u']):.3g}"),
    simulate=simulate_exact(dense, far, where=lambda X, i: f"n/N_c = {X['n'][i] / NC0:.3g}"),
    floor=1e-3, reference="k_B*T/e",
    data_note="80 points of the exact relation (Fermi-Dirac integrals, 40-digit arithmetic), n/N_c from 1e-3 to 1e3, "
              "N_c and T cycled over fixed values; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (n/N_c from 1e-12 to 7e4) below 0.1%. At n/N_c = 1e-6 and "
             "1e-8 the law's deviation from k_B*T/e, and at 1e4 and 1e5 its deviation from (k_B*T/e)*(2*v/3), must "
             "match the exact deviation to 2%.",
)
