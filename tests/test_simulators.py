"""The simulators are trusted references, so they get their own convergence and physics tests."""
import math

import numpy as np

from nullius.packs import blackbody, hydrogen, kepler, wiedemann_franz


def test_two_body_period_matches_newton_and_converges():
    G, MSUN = kepler.G, kepler.MSUN
    T, a, e = kepler.two_body(MSUN, 0.5 * MSUN, 1.0, 1.1)
    assert abs(T / (2 * math.pi * math.sqrt(a ** 3 / (G * 1.5 * MSUN))) - 1) < 1e-8
    assert abs(e - 0.21) < 1e-6  # speed factor 1.1 at periapsis -> e = 1.1^2 - 1
    T2, a2, _ = kepler.two_body(MSUN, 0.5 * MSUN, 1.0, 1.1, rtol=1e-13)
    assert abs(T2 / T - 1) < 1e-9 and abs(a2 / a - 1) < 1e-8


def test_two_body_handles_circular_and_equal_mass_orbits():
    G, MSUN = kepler.G, kepler.MSUN
    for M, m, f in [(1.0, 1e-3, 1.0), (1.0, 1.0, 0.75), (3.0, 1.0, 1.3)]:
        T, a, e = kepler.two_body(M * MSUN, m * MSUN, 1.0, f)
        assert abs(T / (2 * math.pi * math.sqrt(a ** 3 / (G * (M + m) * MSUN))) - 1) < 1e-8


def test_schrodinger_solver_matches_closed_form_scaling_and_degeneracy():
    for Z, l, k in [(1, 0, 3), (1, 1, 2), (3, 0, 2), (10, 0, 1)]:
        e = np.array(hydrogen.eigen_energies(Z, l, k))
        exact = np.array([-Z ** 2 / (2 * (l + 1 + i) ** 2) for i in range(k)])
        assert np.max(np.abs(e / exact - 1)) < 1e-7
    s2 = hydrogen.eigen_energies(1, 0, 2)[1]
    p2 = hydrogen.eigen_energies(1, 1, 1)[0]
    assert abs(s2 / p2 - 1) < 1e-7  # 2s and 2p are degenerate without fine structure


def test_boltzmann_transport_gives_sommerfeld_lorenz_number():
    for r in (0.0, -0.5, 1.5):
        assert abs(wiedemann_franz.lorenz_ratio(0.002, r) / (math.pi ** 2 / 3) - 1) < 1e-4


def test_blackbody_energy_integral_matches_stefan_boltzmann():
    def planck(X):
        return blackbody.planck(X["nu"], X["T"]), np.zeros(len(X["nu"]))
    checks = blackbody.simulate(planck)
    for c in checks:
        assert c.passed, c
        if c.name.startswith("finite total energy"):
            T = float(c.name.split("T = ")[1].split(" ")[0])
            exact = (2 * blackbody.H / blackbody.C ** 2) * (blackbody.KB * T / blackbody.H) ** 4 * math.pi ** 4 / 15
            # the check integrates over x = h nu / kT, so rescale to frequency
            assert abs(c.predicted * blackbody.KB * T / blackbody.H / exact - 1) < 1e-6
