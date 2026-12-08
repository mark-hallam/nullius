"""BCS electronic specific heat as a Bessel sum at the closed-form gap.

C / (gamma T_c) = (3 / (2 pi^2)) * (t * I2(z) - Delta * dDelta/dt * I0(z))
I0 = 4 sum_{n>=1} (-1)^{n+1} n z K_1(n z)
I2 = 4 sum_{n>=1} (-1)^{n+1} n z^3 (K_1(w) + K_0(w)/w + 2 K_1(w)/w^2), w = n z
z = Delta / T, Delta and dDelta/dt from the published gap formula.
No import from the referee. Written by Grok Build; re-checked by Claude with separate code (Tinkham's integral
with the exact gap and its derivative gives 0.053%). Run: python scripts/verify_bcs_specific_heat.py
"""
from math import pi, exp, log
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import k0, k1

G = 0.5772156649015328606
A = pi * exp(-G)
GAMMA = 2 * pi ** 2 / 3


def gfun(z):
    if z > 50.0:
        return 0.0
    return z / (exp(z) + 1.0) + log(1.0 + exp(-z))


def entropy(T, delta):
    z = delta / T
    val, _ = quad(lambda u: gfun((u * u + z * z) ** 0.5), 0.0, max(50.0, 10.0 * z), epsabs=1e-12, limit=400)
    return 4.0 * T * val


def t_and_delta(z):
    s = 0.0
    k = 1
    while k < 500:
        term = float(k0(k * z))
        s += term if k % 2 else -term
        if term < 1e-18:
            break
        k += 1
    d = exp(-2.0 * s)
    t = A * d / z
    return t, z * t


def gap_ratio(t):
    """Published Delta(T)/Delta(0)."""
    t = np.asarray(t, dtype=float)
    L = -np.log(t)
    H = t * np.sqrt(3.0159912 * L * np.exp(0.6810129 * L + 0.1582828 * L ** 2 + 0.0357996 * L ** 3))
    Lo = 1.0 - np.sqrt(3.562145 * t) * np.exp(-1.763877 / t) * (1.0 - t / 14.11102)
    w = np.exp(-(0.6 * (1.0 / t - 1.0)) ** 5)
    return w * H + (1.0 - w) * Lo


def dgap_dt(t):
    """Derivative of Delta(T) = A * gap_ratio(t). Five-point stencil."""
    t = np.asarray(t, dtype=float)
    h = 1e-5
    d = A * (-gap_ratio(t + 2 * h) + 8 * gap_ratio(t + h) - 8 * gap_ratio(t - h) + gap_ratio(t - 2 * h)) / (12 * h)
    return d


def moments(z):
    z = float(z)
    I0 = 0.0
    I2 = 0.0
    n = 1
    while n < 400:
        w = n * z
        if w > 80.0 and n > 2:
            break
        sg = 1.0 if n % 2 else -1.0
        K1 = float(k1(w))
        K0 = float(k0(w))
        I0 += sg * n * z * K1
        I2 += sg * n * (z ** 3) * (K1 + K0 / w + 2.0 * K1 / w ** 2)
        n += 1
    return 4.0 * I0, 4.0 * I2


def C_over_gamma(t, delta, ddelta):
    z = delta / t
    I0, I2 = moments(z)
    return (t * I2 - delta * ddelta * I0) / GAMMA


def tanh_delta(t):
    t = np.asarray(t, dtype=float)
    return A * np.tanh(1.74 * np.sqrt(np.maximum(1.0 / t - 1.0, 0.0)))


def dtanh_dt(t):
    t = np.asarray(t, dtype=float)
    h = 1e-5
    return (-tanh_delta(t + 2 * h) + 8 * tanh_delta(t + h) - 8 * tanh_delta(t - h) + tanh_delta(t - 2 * h)) / (12 * h)


def main():
    # Reference: the same Bessel sum at the gap solved from the gap equation.
    # dDelta/dt along that curve from a spline of Delta(t).
    zs = np.geomspace(0.06, 30.0, 400)
    rows = []
    for z in zs:
        t, delta = t_and_delta(float(z))
        if 0.05 < t < 0.992:
            rows.append((t, delta))
    rows.sort()
    t = np.array([r[0] for r in rows])
    delta = np.array([r[1] for r in rows])
    keep = np.concatenate([[True], np.diff(t) > 1e-7])
    t, delta = t[keep], delta[keep]
    ddelta = CubicSpline(t, delta)(t, 1)
    Cref = np.array([C_over_gamma(float(tt), float(d), float(dp)) for tt, d, dp in zip(t, delta, ddelta)])
    m = (t > 0.08) & (t < 0.98) & (Cref > 0)
    ts, Cr = t[m], Cref[m]
    Cg = np.array([C_over_gamma(float(tt), float(d), float(dp)) for tt, d, dp in zip(ts, A * gap_ratio(ts), dgap_dt(ts))])
    Ct = np.array([C_over_gamma(float(tt), float(d), float(dp)) for tt, d, dp in zip(ts, tanh_delta(ts), dtanh_dt(ts))])
    e = np.abs(Cg / Cr - 1.0)
    e_t = np.abs(Ct / Cr - 1.0)
    exp_fit = 8.5 * np.exp(-1.44 / ts)
    e_exp = np.abs(exp_fit / Cr - 1.0)
    ferrell = ts * 2.43 * (1.0 + 0.936 * np.log(ts))
    upper = ts > 0.65
    e_f = np.abs(ferrell / Cr - 1.0)
    print(f"points {m.sum()} on (0.08, 0.98)")
    print(f"Bessel sum at the gap formula: largest rel {100*e.max():.4f}% at t={ts[e.argmax()]:.4f}")
    print(f"same sum at tanh(1.74...):     largest rel {100*e_t.max():.3f}% at t={ts[e_t.argmax()]:.4f}")
    print(f"8.5 exp(-1.44/t):               largest rel {100*e_exp.max():.2f}% at t={ts[e_exp.argmax()]:.4f}")
    print(f"Ferrell on t>0.65:              largest rel {100*e_f[upper].max():.2f}% at t={ts[upper][e_f[upper].argmax()]:.4f}")
    print(f"tanh route / this formula: {e_t.max()/e.max():.0f}x")
    print(f"exponential / this formula: {e_exp.max()/e.max():.0f}x")
    print(f"Ferrell upper / this formula: {e_f[upper].max()/e.max():.0f}x")
    assert e.max() < 1e-3
    assert e_t.max() / e.max() > 50
    assert e_exp.max() > 0.5
    print("all assertions passed")


if __name__ == "__main__":
    main()
