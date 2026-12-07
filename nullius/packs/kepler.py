"""Physics pack 1: orbital periods.

Data: NASA NSSDC fact sheets: 9 Sun-orbiting bodies, plus 4 Galilean moons of
Jupiter and 8 major moons of Saturn. Train on planets, score on moons (a
different central mass, so fitted constants must transfer).
Simulation: direct numerical integration of two bodies under Newtonian
gravity, including comparable-mass binaries and eccentric orbits that the
solar-system data never probes.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from ..engine import Check, Pack, Sym

DATA = Path(__file__).parent / "data" / "kepler_orbits.csv"
G = 6.67430e-11          # CODATA 2018
AU = 1.495978707e11      # m (IAU 2012)
MSUN = 1.98847e30        # kg, only sets simulation scale


def load():
    rows = list(csv.DictReader(open(DATA)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return {"X": {"a": col("a_m"), "M": col("M_kg"), "m": col("m_kg"), "e": col("e")},
            "y": col("T_s"), "sy": col("sigma_T_s"),
            "sx": {"a": col("sigma_a_m"), "M": col("sigma_M_kg"), "m": col("sigma_m_kg")},
            "train": np.array([r["primary"] == "Sun" for r in rows]),
            "labels": [f"{r['body']} ({r['primary']})" for r in rows]}


def two_body(M, m, r0_au, f, rtol=1e-11):
    """Integrate both bodies (no centre-of-mass shortcut) and *measure* the
    period, semi-major axis and eccentricity from the trajectory."""
    t0 = np.sqrt(AU ** 3 / (G * MSUN))          # time unit; in scaled units G = 1
    Ms, ms = M / MSUN, m / MSUN
    mt = Ms + ms
    r = np.array([r0_au, 0.0])
    v = np.array([0.0, f * np.sqrt(mt / r0_au)])   # just an initial speed; any bound value works
    y0 = np.concatenate([-ms / mt * r, Ms / mt * r, -ms / mt * v, Ms / mt * v])

    def rhs(t, y):
        d = y[2:4] - y[0:2]
        r3 = np.dot(d, d) ** 1.5
        return np.concatenate([y[4:6], y[6:8], ms * d / r3, -Ms * d / r3])

    def crossing(t, y):  # relative position crosses the +x axis upward: one full revolution
        d = y[2:4] - y[0:2]
        return d[1] if d[0] > 0 else 1.0

    crossing.direction = 1.0
    t_end = 10.0
    while True:
        sol = solve_ivp(rhs, (0, t_end), y0, method="DOP853", rtol=rtol, atol=rtol * 1e-2,
                        events=crossing, dense_output=True)
        tc = sol.t_events[0]
        tc = tc[tc > 1e-9]
        if len(tc) >= 2:
            break
        t_end *= 2
        if t_end > 1e5:
            raise RuntimeError("orbit did not close")
    T = (tc[-1] - tc[0]) / (len(tc) - 1) if len(tc) > 1 else tc[0]
    ys = sol.sol(np.linspace(0, T, 40001))
    sep = np.hypot(ys[2] - ys[0], ys[3] - ys[1])
    rp, ra = sep.min(), sep.max()
    return T * t0, (rp + ra) / 2 * AU, (ra - rp) / (ra + rp)


# (M [Msun], m/M, start separation [AU], speed factor): circular to e~0.6, mass ratio 1e-3 to 1
CASES = [(1.0, 1e-3, 1.0, 1.00), (1.0, 0.3, 2.0, 0.80), (1.0, 1.0, 1.0, 1.25),
         (2.5, 0.32, 5.0, 1.10), (1.0, 0.01, 0.5, 0.60)]


@lru_cache(maxsize=None)
def references():
    """Simulated (M, m, a, e, T, m/M) per case: computed once, shared by every candidate."""
    out = []
    for M, q, r0, f in CASES:
        T, a, e = two_body(M * MSUN, q * M * MSUN, r0, f)
        out.append((M * MSUN, q * M * MSUN, a, e, T, q))
    return tuple(out)


def simulate(predict):
    M, m, a, e, T, q = (np.array(c) for c in zip(*references()))
    pred, sig = predict({"a": a, "M": M, "m": m, "e": e})
    return [Check(f"binary M={M[i] / MSUN:g} Msun, m/M={q[i]:g}, e={e[i]:.2f}", float(pred[i]), float(T[i]),
                  tol=1e-3, sigma_pred=float(sig[i]), note=f"a = {a[i] / AU:.4f} AU, simulated T = {T[i] / 86400:.3f} d")
            for i in range(len(T))]


PACK = Pack(
    name="kepler",
    title="Orbital periods (physics)",
    question="Find a law for T, the orbital period of a body of mass m orbiting a body of mass M.",
    target=Sym("T", "s", "orbital period"),
    inputs=[Sym("a", "m", "semi-major axis of the relative orbit"), Sym("M", "kg", "mass of the central body"),
            Sym("m", "kg", "mass of the orbiting body"), Sym("e", "1", "orbital eccentricity")],
    constants=[Sym("G", "m**3/(kg*s**2)", "Newtonian constant of gravitation", G)],
    load=load, simulate=simulate,
    floor=0.01,  # published mean elements agree with the two-body law to ~1% (planetary perturbations)
    reference="2*pi*sqrt(a**3/(G*(M+m)))",
    data_note="NASA NSSDC planetary and satellite fact sheets: 9 Sun-orbiting bodies (train), "
              "12 moons of Jupiter and Saturn (held out). 1% model floor for real-system perturbations.",
    sim_note="Direct two-body Newtonian integration; mass ratios 0.001-1, eccentricities 0-0.6; tolerance 0.1%.",
)
