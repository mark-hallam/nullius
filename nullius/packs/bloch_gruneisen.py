"""Transport pack: the Bloch-Gruneisen resistivity of a metal, in closed form.

The electrical resistivity of a metal from electron-phonon scattering is

    rho(T) = A (T/Theta)^5 J_5(Theta/T),   J_5(x) = int_0^x t^5 / ((e^t - 1)(1 - e^(-t))) dt,

with Theta the Debye (Bloch-Gruneisen) temperature. It is fitted to resistivity-against-temperature
data throughout condensed-matter physics and used in conductor design. J_5 has no closed form, so a fit
evaluates an integral at every step. Both ends are simple: rho = (A/4)(T/Theta) at high temperature,
rho = 124.43 A (T/Theta)^5 at low temperature.

Data: not measurements. 80 points of the exact relation, T/Theta from 0.02 to 5 on a logarithmic grid,
with Theta and A cycled over fixed values. 0.1% floor; even rows fit, odd rows score.
Simulation: largest error over 400 exact points (T/Theta from 0.001 to 1000), and the law's deviation
from each limiting form far out in each limit.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

from ..engine import Pack, Sym
from ._exact import load_csv, simulate_exact

THETA0, A0 = 300.0, 1.0e-7          # used by the simulation gate: Theta in K, A in Ohm m
J5_INF = 124.43133061720440        # 120 zeta(5)


def j5(x, digits=40):
    """J_5(x): the convergent power series for small x, the exact exponential sum otherwise."""
    with mp.workdps(digits):
        x = mp.mpf(x)
        if x < 1:
            return mp.nsum(lambda m: (1 - 2 * m) * mp.bernoulli(int(2 * m)) / mp.factorial(2 * m) * x ** (4 + 2 * m) / (4 + 2 * m),
                           [0, mp.inf])
        tail = mp.nsum(lambda k: mp.exp(-k * x) * sum(mp.factorial(5) / mp.factorial(5 - j) * x ** (5 - j) / k ** j
                                                       for j in range(6)), [1, mp.inf])
        return 120 * mp.zeta(5) - tail


def _X(t):
    t = np.atleast_1d(np.asarray(t, float))
    return {"T": t * THETA0, "Theta": np.full(len(t), THETA0), "A": np.full(len(t), A0)}


@lru_cache(maxsize=None)
def _dense():
    t = np.geomspace(1e-3, 1e3, 400)
    return t, np.array([float(A0 * mp.mpf(float(v)) ** 5 * j5(1 / mp.mpf(float(v)))) for v in t])


def dense():
    t, y = _dense()
    return _X(t), y


@lru_cache(maxsize=None)
def _far():
    out = []
    for t in ("0.04", "0.033", "20", "50"):
        with mp.workdps(50):
            tv = mp.mpf(t)
            y = A0 * tv ** 5 * j5(1 / tv, 50)
            limit = A0 * tv ** 5 * 120 * mp.zeta(5) if tv < 1 else A0 * tv / 4
            out.append((f"{'low' if tv < 1 else 'high'} temperature, T/Theta = {t}", float(tv), float(y), float(limit)))
    return tuple(out)


def far():
    return [(name, _X(t), y, lim) for name, t, y, lim in _far()]


PACK = Pack(
    name="bloch-gruneisen",
    title="Bloch-Gruneisen resistivity of a metal (transport theory, closed form wanted)",
    question="Find a closed-form law for rho, the electron-phonon resistivity of a metal, from the temperature T, the "
             "Bloch-Gruneisen temperature Theta and the coefficient A. Exactly, rho = A*(T/Theta)**5*J_5(Theta/T) with "
             "J_5(x) the integral of t**5/((exp(t)-1)*(1-exp(-t))) from 0 to x, which has no closed form. For T >> Theta, "
             "rho = (A/4)*(T/Theta)*(1 - x**2/18 + ...) with x = Theta/T; for T << Theta, "
             "rho = A*(T/Theta)**5*(124.4313306 - exp(-x)*(x**5 + 5*x**4 + 20*x**3 + 60*x**2 + 120*x + 120) - ...). "
             "Wanted: a law good to 0.1% at every temperature.",
    target=Sym("rho", "kg*m**3/(s**3*A**2)", "electrical resistivity (Ohm m)"),
    inputs=[Sym("T", "K", "temperature"), Sym("Theta", "K", "Bloch-Gruneisen (Debye) temperature"),
            Sym("A", "kg*m**3/(s**3*A**2)", "electron-phonon coefficient (Ohm m)")],
    constants=[],
    load=load_csv("bloch_gruneisen.csv", ["T", "Theta", "A"], "rho", lambda r: f"T/Theta = {float(r['t']):.3g}"),
    simulate=simulate_exact(dense, far, where=lambda X, i: f"T/Theta = {X['T'][i] / THETA0:.3g}"),
    floor=1e-3, reference="A*T/(4*Theta)",
    data_note="80 points of the exact relation (40-digit arithmetic), T/Theta from 0.02 to 5, Theta and A cycled over "
              "fixed values; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (T/Theta from 0.001 to 1000) below 0.1%. At T/Theta = 0.04 and "
             "0.033 the law's deviation from 124.43*A*(T/Theta)**5, and at 20 and 50 its deviation from A*T/(4*Theta), "
             "must match the exact deviation to 2%.",
)
