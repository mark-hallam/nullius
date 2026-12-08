"""Superconductivity pack: the temperature dependence of the BCS energy gap, in closed form.

In the weak-coupling theory of Bardeen, Cooper and Schrieffer the gap Delta(T) of a superconductor is fixed
by the gap equation, which has no closed-form solution:

    ln(T_c/T) = 2 sum_{n>=0} [ 1/(2n+1) - 1/sqrt((2n+1)^2 + (Delta/(pi k_B T))^2) ].

Delta(0) = pi exp(-gamma) k_B T_c = 1.7639 k_B T_c, and Delta falls to zero at T_c as
sqrt(8 pi^2/(7 zeta(3))) k_B T_c sqrt(1 - T/T_c). The gap against temperature is fitted to tunnelling,
penetration-depth, specific-heat and muon data, usually through tanh(1.74 sqrt(T_c/T - 1)), good to 1.9%.

Data: not measurements. 80 points of the exact relation, T/T_c from about 0.05 to 0.997, T_c cycled over the
values of four elemental superconductors. 0.1% floor; even rows fit, odd rows score.
Simulation: largest error over 400 exact points, and the law's deviation from each limiting form.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

from ..engine import Pack, Sym
from ._exact import load_csv, simulate_exact

KB = 1.380649e-23
TC0 = 7.2                              # used by the simulation gate, K


def point(z, digits=40):
    """(T/T_c, Delta(T)/Delta(0)) at z = Delta(T)/(k_B T), exactly: for z > 3 from
    ln(Delta(0)/Delta) = 2 sum_k (-1)^(k+1) K_0(k z), otherwise from the Matsubara sum above."""
    with mp.workdps(digits):
        z, a = mp.mpf(z), mp.pi * mp.exp(-mp.euler)
        if z > 3:
            s, k = mp.mpf(0), 1
            while True:
                term = mp.besselk(0, k * z)
                s += term if k % 2 else -term
                if term < mp.mpf(10) ** (-digits - 4):
                    break
                k += 1
            d = mp.exp(-2 * s)
            return a * d / z, d
        x2, N = (z / mp.pi) ** 2, 12
        s = mp.fsum(1 / mp.mpf(2 * n + 1) - 1 / mp.sqrt((2 * n + 1) ** 2 + x2) for n in range(N))
        c, k = mp.mpf(1), 1                 # the tail, term by term in powers of x2, summed exactly over n >= N
        while True:
            c *= -mp.mpf(2 * k - 1) / (2 * k)
            term = -c * x2 ** k * mp.zeta(2 * k + 1, N + mp.mpf(1) / 2) / mp.mpf(2) ** (2 * k + 1)
            s += term
            if abs(term) < mp.mpf(10) ** (-digits - 4):
                break
            k += 1
        t = mp.exp(-2 * s)
        return t, z * t / a


def _X(t):
    t = np.atleast_1d(np.asarray(t, float))
    return {"T": t * TC0, "T_c": np.full(len(t), TC0)}


def _delta0():
    return float(mp.pi * mp.exp(-mp.euler)) * KB * TC0


@lru_cache(maxsize=None)
def _dense():
    pts = [point(mp.mpf(10) ** (mp.mpf(-2) + mp.mpf(4) * i / 399)) for i in range(400)]     # z from 0.01 to 100
    return np.array([float(t) for t, _ in pts]), np.array([float(d) for _, d in pts]) * _delta0()


def dense():
    t, y = _dense()
    return _X(t), y


@lru_cache(maxsize=None)
def _far():
    out = []
    with mp.workdps(50):
        slope = mp.sqrt(8 * mp.exp(2 * mp.euler) / (7 * mp.zeta(3)))
        for z in ("12", "15"):
            t, d = point(z, 50)
            out.append((f"low temperature, T/T_c = {mp.nstr(t, 3)}", float(t), float(d) * _delta0(), _delta0()))
        for z in ("0.3", "0.2"):
            t, d = point(z, 50)
            out.append((f"near T_c, T/T_c = {mp.nstr(t, 4)}", float(t), float(d) * _delta0(),
                        float(slope * mp.sqrt(1 - mp.mpf(float(t)))) * _delta0()))
    return tuple(out)


def far():
    return [(name, _X(t), y, lim) for name, t, y, lim in _far()]


PACK = Pack(
    name="bcs-gap",
    title="BCS superconducting gap against temperature (superconductivity, closed form wanted)",
    question="Find a closed-form law for Delta, the weak-coupling BCS energy gap of a superconductor, from the temperature T "
             "and the critical temperature T_c. With t = T/T_c: Delta = 1.7638769*k_B*T_c*(1 - sqrt(3.5621*t)*exp(-1.7638769/t)) "
             "for t << 1 and Delta = 3.0633*k_B*T_c*sqrt(1 - t) for t -> 1; the exact relation is the solution of the gap "
             "equation and has no closed form. The formula in general use, 1.764*k_B*T_c*tanh(1.74*sqrt(1/t - 1)), is good to "
             "about 2%. Wanted: a law good to 0.1% at every temperature below T_c.",
    target=Sym("Delta", "kg*m**2/s**2", "energy gap (J)"),
    inputs=[Sym("T", "K", "temperature"), Sym("T_c", "K", "critical temperature")],
    constants=[Sym("k_B", "kg*m**2/(s**2*K)", "Boltzmann constant", KB)],
    load=load_csv("bcs_gap.csv", ["T", "T_c"], "Delta", lambda r: f"T/T_c = {float(r['t']):.3g}"),
    simulate=simulate_exact(dense, far, where=lambda X, i: f"T/T_c = {X['T'][i] / TC0:.3g}"),
    floor=1e-3, reference="1.764*k_B*T_c*tanh(1.74*sqrt(T_c/T - 1))",
    data_note="80 points of the exact relation (40-digit arithmetic), T/T_c from 0.05 to 0.997, T_c cycled over 1.18, 3.72, "
              "7.2 and 9.25 K; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (T/T_c from 0.018 to 0.99999) below 0.1%. At T/T_c near 0.147 and "
             "0.118 the law's deviation from Delta(0), and near 0.989 and 0.995 its deviation from "
             "3.0633*k_B*T_c*sqrt(1 - T/T_c), must match the exact deviation to 2%.",
)
