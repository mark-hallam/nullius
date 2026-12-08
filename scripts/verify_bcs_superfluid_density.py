"""The clean-limit superfluid density is the Yosida sum at the gap formula.

Largest relative error of rho_s on (0.05, 0.99) is asserted below 0.01%.
The two-fluid law 1-t^4 is asserted above 50% on the same points.
No import from the referee. Written by Grok Build; re-checked by Claude with separate code (a Matsubara sum
and a direct integral agree, and give 0.0074%). Run: python scripts/verify_bcs_superfluid_density.py
"""
from math import pi, exp
import numpy as np
from scipy.special import k0, k1

G = 0.5772156649015328606
A = pi * exp(-G)


def yosida_rho(z):
    """rho_s = 1 - Y(z), z = Delta/T. Bessel sum for z>=1.2, else Matsubara."""
    z = float(z)
    if z >= 1.2:
        y = 0.0
        k = 1
        while k < 200:
            term = k * z * float(k1(k * z))
            y += term if k % 2 else -term
            if abs(term) < 1e-16:
                break
            k += 1
        return 1.0 - 2.0 * y
    x2 = (z / pi) ** 2
    acc = 0.0
    for n in range(8000):
        m = 2 * n + 1.0
        acc += x2 / (m * m + x2) ** 1.5
    return 2.0 * acc


def t_of_z(z):
    s = 0.0
    k = 1
    while k < 500:
        term = float(k0(k * z))
        s += term if k % 2 else -term
        if term < 1e-18:
            break
        k += 1
    d = exp(-2.0 * s)
    return A * d / z, d


def gap_ratio(t, kind):
    """Delta(T)/Delta(0). kind is 'closed' or 'tanh'."""
    t = np.asarray(t, dtype=float)
    if kind == "tanh":
        return np.tanh(1.74 * np.sqrt(np.maximum(1.0 / t - 1.0, 0.0)))
    L = -np.log(t)
    H = t * np.sqrt(3.0159912 * L * np.exp(0.6810129 * L + 0.1582828 * L ** 2 + 0.0357996 * L ** 3))
    Lo = 1.0 - np.sqrt(3.562145 * t) * np.exp(-A / t) * (1.0 - t / (8.0 * A))
    w = np.exp(-(0.6 * (1.0 / t - 1.0)) ** 5)
    return w * H + (1.0 - w) * Lo


def main():
    zs = np.geomspace(0.08, 50.0, 360)
    rows = []
    for z in zs:
        t, d = t_of_z(float(z))
        if not (0.02 < t < 0.9995):
            continue
        rows.append((t, yosida_rho(z)))
    rows.sort()
    t = np.array([r[0] for r in rows])
    rho = np.array([r[1] for r in rows])
    mid = (t > 0.05) & (t < 0.99)

    def predict(kind):
        d = gap_ratio(t, kind)
        z = A * d / t
        return np.array([yosida_rho(zi) for zi in z])

    closed = predict("closed")
    tanh = predict("tanh")
    two = 1.0 - t ** 4
    e_c = np.abs(closed / rho - 1.0)
    e_t = np.abs(tanh / rho - 1.0)
    e_2 = np.abs(two / rho - 1.0)
    lam_c = np.abs(np.sqrt(rho / np.clip(closed, 1e-30, None)) - 1.0)

    Y = 1.0 - rho
    Yc = 1.0 - closed
    ymask = mid & (Y > 0.01)
    e_y = np.abs(Yc[ymask] / Y[ymask] - 1.0)

    print(f"points in (0.05, 0.99): {mid.sum()}")
    print(f"gap formula -> Yosida:  largest rel {100*e_c[mid].max():.5f}% at t={t[mid][e_c[mid].argmax()]:.4f}")
    print(f"tanh(1.74 ...) -> Yosida: largest rel {100*e_t[mid].max():.3f}% at t={t[mid][e_t[mid].argmax()]:.4f}")
    print(f"two-fluid 1-t^4:          largest rel {100*e_2[mid].max():.2f}% at t={t[mid][e_2[mid].argmax()]:.4f}")
    print(f"lambda from the gap formula: largest rel {100*lam_c[mid].max():.5f}%")
    print(f"Yosida Y where Y>0.01:    largest rel {100*e_y.max():.5f}% at t={t[ymask][e_y.argmax()]:.4f}")
    print(f"two-fluid / this formula, peak ratio: {e_2[mid].max()/e_c[mid].max():.0f}x")
    print(f"tanh route / this formula, peak ratio: {e_t[mid].max()/e_c[mid].max():.0f}x")
    assert e_c[mid].max() < 1e-4
    assert e_2[mid].max() > 0.5
    print("all assertions passed")


if __name__ == "__main__":
    main()
