"""Superconductivity pack: the thermodynamic critical field of a BCS superconductor against temperature.

The field H_c(T) that destroys superconductivity measures the free-energy difference between the normal and
the superconducting state, H_c^2 proportional to F_n - F_s. In weak-coupling BCS theory it is an integral
over the gap with no closed form. The formula in general use is the parabola H_c(0) (1 - (T/T_c)^2), which is
3.7% of H_c(0) off in the middle and 15% off, relative to the field itself, near T_c.

Exactly, with z = Delta(T)/(k_B T), d = Delta(T)/Delta(0) and K_1 the modified Bessel function:

    (H_c(T)/H_c(0))^2 = d^2 [ 1 + 2 ln(1/d) + (8/z) sum_k (-1)^(k+1) K_1(k z)/k - 2 pi^2/(3 z^2) ]
                      = (4 pi^2 t^2/a^2) sum_{n>=0} (e_n - m_n)^2/e_n,   m_n = 2n+1, e_n = sqrt(m_n^2 + (z/pi)^2)

(t = T/T_c, a = pi exp(-gamma)). The first form is used for z > 8, the second below; both parametrised by z,
with T/T_c from the gap pack.

Data: not measurements. 80 points of the exact relation, T/T_c from about 0.05 to 0.997, T_c and H_c(0) cycled
over fixed values. 0.1% floor; even rows fit, odd rows score.
Simulation: largest error over 400 exact points, and the law's deviation from each limiting form.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

from ..engine import Pack, Sym
from . import bcs_gap
from ._exact import load_csv, simulate_exact

TC0, HC0 = 7.2, 6.39e4               # used by the simulation gate: K and A/m


def point(z, digits=40):
    """(T/T_c, H_c(T)/H_c(0)) at z = Delta(T)/(k_B T), exactly."""
    with mp.workdps(digits + 10):
        z = mp.mpf(z)
        t, d = bcs_gap.point(z, digits + 10)
        if z > 8:
            s, k = mp.mpf(0), 1
            while True:
                term = mp.besselk(1, k * z) / k
                s += term if k % 2 else -term
                if term < mp.mpf(10) ** (-digits - 8):
                    break
                k += 1
            h2 = d * d * (1 + 2 * mp.log(1 / d) + 8 / z * s - 2 * mp.pi ** 2 / (3 * z * z))
        else:
            x2, N = (z / mp.pi) ** 2, 12
            s = mp.fsum((mp.sqrt(m * m + x2) - m) ** 2 / mp.sqrt(m * m + x2) for m in (2 * n + 1 for n in range(N)))
            k, ch, cm = 2, mp.mpf(1) / 2, -mp.mpf(1) / 2           # binomial(1/2, 1) and binomial(-1/2, 1)
            while True:                # the tail: (e - m)^2/e = m sum_{k>=2} [C(1/2,k) + C(-1/2,k)] (x2/m^2)^k
                ch, cm = ch * (mp.mpf(1) / 2 - (k - 1)) / k, cm * (-mp.mpf(1) / 2 - (k - 1)) / k
                term = (ch + cm) * x2 ** k * mp.zeta(2 * k - 1, N + mp.mpf(1) / 2) / mp.mpf(2) ** (2 * k - 1)
                s += term
                if abs(term) < mp.mpf(10) ** (-digits - 8) * abs(s):
                    break
                k += 1
            a = mp.pi * mp.exp(-mp.euler)
            h2 = 4 * mp.pi ** 2 * t * t / (a * a) * s
        return t, mp.sqrt(h2)


def _X(t):
    t = np.atleast_1d(np.asarray(t, float))
    return {"T": t * TC0, "T_c": np.full(len(t), TC0), "H_c0": np.full(len(t), HC0)}


@lru_cache(maxsize=None)
def _dense():
    pts = [point(mp.mpf(10) ** (mp.mpf(-2) + mp.mpf(4) * i / 399), 22) for i in range(400)]     # z from 0.01 to 100
    return np.array([float(t) for t, _ in pts]), np.array([float(h) for _, h in pts]) * HC0


def dense():
    t, y = _dense()
    return _X(t), y


@lru_cache(maxsize=None)
def _far():
    out = []
    with mp.workdps(50):
        slope = mp.sqrt(8 * mp.exp(2 * mp.euler) / (7 * mp.zeta(3)))
        for z in ("60", "90"):
            t, h = point(z, 50)
            out.append((f"low temperature, T/T_c = {mp.nstr(t, 3)}", float(t), float(h) * HC0, HC0))
        for z in ("0.3", "0.2"):
            t, h = point(z, 50)
            out.append((f"near T_c, T/T_c = {mp.nstr(t, 4)}", float(t), float(h) * HC0,
                        float(slope * (1 - mp.mpf(float(t)))) * HC0))
    return tuple(out)


def far():
    return [(name, _X(t), y, lim) for name, t, y, lim in _far()]


PACK = Pack(
    name="bcs-critical-field",
    title="BCS thermodynamic critical field against temperature (superconductivity, closed form wanted)",
    question="Find a closed-form law for H_c, the thermodynamic critical field of a weak-coupling BCS superconductor, from "
             "the temperature T, the critical temperature T_c and the zero-temperature field H_c0. With t = T/T_c: "
             "H_c = H_c0*(1 - 1.0574*t**2) for t << 1 and H_c = 1.73666*H_c0*(1 - t)*(1 - 0.27300*(1 - t)) for t -> 1; "
             "the exact relation is an integral over the BCS gap and has no closed form. The formula in general use, "
             "H_c0*(1 - t**2), is up to 15% off near T_c. besselk0 and besselk1 are available. "
             "Wanted: a law good to 0.1% at every temperature below T_c.",
    target=Sym("H_c", "A/m", "thermodynamic critical field"),
    inputs=[Sym("T", "K", "temperature"), Sym("T_c", "K", "critical temperature"),
            Sym("H_c0", "A/m", "critical field at zero temperature")],
    constants=[],
    load=load_csv("bcs_critical_field.csv", ["T", "T_c", "H_c0"], "H_c", lambda r: f"T/T_c = {float(r['t']):.3g}"),
    simulate=simulate_exact(dense, far, where=lambda X, i: f"T/T_c = {X['T'][i] / TC0:.3g}"),
    floor=1e-3, reference="H_c0*(1 - (T/T_c)**2)",
    data_note="80 points of the exact relation (40-digit arithmetic), T/T_c from 0.05 to 0.997, T_c and H_c0 cycled over "
              "fixed values; 0.1% floor; fits on even rows, scored on odd rows.",
    sim_note="Largest relative error over 400 exact points (T/T_c from 0.018 to 0.99999) below 0.1%. At T/T_c near 0.029 and "
             "0.020 the law's deviation from H_c0, and near 0.9905 and 0.9958 its deviation from "
             "1.73666*H_c0*(1 - T/T_c), must match the exact deviation to 2%.",
)
