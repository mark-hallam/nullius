"""Exact references for a third batch of published approximations and constants (batch 3), as Arb enclosures for
certify.prove_ratio, with the written lemmas that cover the parts of each range running to an end.

Each exact reference takes an env {input: ball or jet} (see certify.prove_ratio) and returns a ball or jet that
contains the exact value for every point of the ball. Nothing is fitted or sampled.

  1. Peters 1964 inspiral time of an eccentric binary, as the ratio T(e0)/T_circ   (Mandel 2021 fit; Peters' own
     (one integral, enclosed by Arb's rigorous quadrature; the ratio is written so     two limiting forms; the bare
     that nothing cancels)                                                             (1 - e^2)^(7/2) rule; Lu fit)
  2. Randles-Sevcik peak: the maximum of F_(-3/2)(x) = -Li_(-1/2)(-e^x), the complete Fermi-Dirac integral of order
     -3/2 (the half-derivative of the logistic function); position by interval Newton, tails by written lemmas
  3. Blasius f''(0) and the Thomas-Fermi slope y'(0): a validated Taylor-series integrator (Moore's method with a
     Picard a-priori enclosure), Toepfer's scaling for Blasius, and a two-sided shooting bracket for Thomas-Fermi
  4. Worm-like chain force-extension: the ground state of L^2/2 - f cos(theta) through its Jacobi (continued-fraction)
     form, with a rigorous enclosure of the infinite tail and of its derivatives
  5. SIR peak time: the exact peak time as one integral, enclosed by Arb's quadrature
"""
from __future__ import annotations

import math

from flint import acb, arb, ctx

from .certify import D1, root


def _n(s: str) -> acb:
    """A decimal number as a ball that contains it exactly as written."""
    return acb(arb(s))


def _q(p: int, q: int = 1) -> acb:
    return acb(arb(p) / q)


def _ball(z) -> acb:
    return z.v if isinstance(z, D1) else acb(z)


def _re(z) -> arb:
    return acb(z).real


def _ends(z) -> tuple[arb, arb]:
    """The two ends of a real ball, as exact balls."""
    x = _re(_ball(z))
    return arb(x.lower()), arb(x.upper())


def _up(x) -> float:
    return float(arb(x).upper())


def _ratio_errors(r_lo: arb, r_hi: arb) -> float:
    """Given R = approx/exact in [r_lo, r_hi], a proven bound of |R - 1|."""
    return float(arb(max(abs(arb(r_lo) - 1).upper(), abs(arb(r_hi) - 1).upper())).upper())


def _hull(a, b) -> arb:
    return _re(a).union(_re(b))


def _rpow(z, q: acb):
    """z^q for a real z >= 0 (a jet, or a ball that may touch 0: then [0, upper^q], q > 0)."""
    if isinstance(z, D1):
        return z ** q
    x = _re(z)
    if x.lower() > 0:
        return acb(z) ** q
    if not x.upper() >= 0:
        raise ValueError("a power of a negative ball")
    return acb(arb(0).union((acb(arb(x.upper())) ** q).real))


# ============================================================================ 1. Peters inspiral time
#
# Peters 1964: a(e) = c0 g(e), g(e) = e^(12/19) (1 + 121 e^2/304)^(870/2299)/(1 - e^2), and
#   T(a0, e0) = (12/19) (c0^4/beta) integral_0^e0 e^(29/19) (1 + 121 e^2/304)^(1181/2299) (1 - e^2)^(-3/2) de,
#   T_circ = a0^4/(4 beta).
# So the ratio R(e0) = T/T_circ = (48/19) g(e0)^-4 integral_0^e0 e^(29/19) h(e) de with
#   h(e) = (1 + 121 e^2/304)^(1181/2299) (1 - e^2)^(-3/2).
# Writing e = e0 s and s = u^19, the factor e0^(48/19) cancels exactly:
#   R(e0) = 48 J(e0)/H(e0),  J(e0) = integral_0^1 u^47 h(e0 u^19) du,  H(e0) = (1 + 121 e0^2/304)^(3480/2299)/(1-e0^2)^4.
# h increases on [0, 1), so J increases with e0 (its two end values enclose it on a ball). The input is
# y = 1 - e0 (so that 1 - e0^2 = y (2 - y) keeps its digits as e0 -> 1).

_PA = _q(121, 304)
_P_J = _q(1181, 2299)
_P_H = _q(3480, 2299)
_P_G = _q(870, 2299)


def _peters_J_point(y: arb, tol: int = 64) -> arb:
    """J(e0) = integral_0^1 u^47 h(e0 u^19) du at e0 = 1 - y (a ball), by Arb's rigorous quadrature. The factor
    1 - e0^2 u^38 is written eps + e0^2 (1 - u^38), eps = y (2 - y), so nothing cancels near e0 = 1."""
    y = acb(y)
    e2 = (1 - y) ** 2
    eps = y * (2 - y)

    def f(u, analytic):
        v = u ** 38
        a = 1 + _PA * e2 * v
        b = eps + e2 * (1 - v)
        if analytic and not (a.real > 0 and b.real > 0):
            return acb("nan")
        return u ** 47 * a ** _P_J / (b * b.sqrt())
    old = ctx.prec
    try:
        ctx.prec = max(old, 128)
        J = acb.integral(f, 0, 1, rel_tol=arb(2) ** -tol, eval_limit=200000)
    finally:
        ctx.prec = old
    if not J.is_finite():
        raise ValueError("the Peters integral is not enclosed")
    return J.real


def _peters_J(Y) -> arb:
    """J over a ball of y: J decreases in y (increases in e0), so its two end values enclose it."""
    lo, hi = _ends(Y)
    if lo == hi:
        return _peters_J_point(lo)
    return _peters_J_point(hi).union(_peters_J_point(lo))


def _peters_parts(Y: acb):
    """e0, eps = 1 - e0^2 and H(e0) on a ball of y."""
    e0 = 1 - Y
    eps = Y * (2 - Y)
    H = (1 + _PA * e0 * e0) ** _P_H / eps ** 4
    return e0, eps, H


def peters_ratio(env):
    """T(e0)/T_circ of Peters 1964, exact (env['y'] = 1 - e0, a ball or a jet). On a jet D1(Y, y1) the derivative is
    dR/de0 = (48/19) h(e0)/(e0 H(e0)) - 4 (g'/g)(e0) R, enclosed over the whole ball (the first term is the
    integrand at the upper limit, the second the derivative of g^-4), times de0/dy = -1."""
    y = env["y"]
    Y = _ball(y)
    e0, eps, H = _peters_parts(Y)
    R = acb(48 * _peters_J(Y)) / H
    if not isinstance(y, D1):
        return R
    if not _re(e0).lower() > 0:
        raise ValueError("the Peters derivative is enclosed here only for e0 > 0")
    h = (1 + _PA * e0 * e0) ** _P_J / (eps * eps.sqrt())
    gg = _q(12, 19) / e0 + 2 * e0 / eps + _P_G * 2 * _PA * e0 / (1 + _PA * e0 * e0)
    dR = _q(48, 19) * h / (e0 * H) - 4 * gg * R
    return D1(R, -dR * y.d)


def _e_eps(env):
    """(e0, 1 - e0^2) from env['y'] = 1 - e0, as balls or jets."""
    y = env["y"]
    return 1 - y, y * (2 - y)


def mandel(exponent: int = 1000, c=("0.27", "0.33", "0.2")):
    """Mandel 2021, Eq. 5: T/T_circ = (1 + 0.27 e0^10 + 0.33 e0^20 + 0.2 e0^1000)(1 - e0^2)^(7/2)."""
    def f(env):
        e, eps = _e_eps(env)
        return (1 + _n(c[0]) * e ** 10 + _n(c[1]) * e ** 20 + _n(c[2]) * e ** exponent) * _rpow(eps, _q(7, 2))
    return f


def peters_high_e(env):
    """Peters 1964 (after Eq. 5.14), Mandel Eq. 4: T/T_circ = (768/425)(1 - e0^2)^(7/2), for e0 -> 1."""
    _, eps = _e_eps(env)
    return _q(768, 425) * _rpow(eps, _q(7, 2))


def peters_low_e(env):
    """Peters 1964 (after Eq. 5.14), Mandel Eq. 3: T/T_circ = [(1 - e0^2)/(1 + 121 e0^2/304)^(870/2299)]^4, e0 -> 0.
    (It equals 1/H(e0).)"""
    e, eps = _e_eps(env)
    return eps ** 4 / (1 + _PA * e * e) ** _P_H


def bare_rule(env):
    """The rule T/T_circ = (1 - e0^2)^(7/2)."""
    _, eps = _e_eps(env)
    return _rpow(eps, _q(7, 2))


def lu_fit(p: str = "2.66"):
    """W. Lu's fit: T/T0 = 768/425 - p (1 - e0^2)^0.5 + (p - 343/425)(1 - e0^2)^0.8, T0 = T_circ (1 - e0^2)^(7/2)."""
    def f(env):
        _, eps = _e_eps(env)
        P = _n(p)
        return (_q(768, 425) - P * _rpow(eps, _q(1, 2)) + (P - _q(343, 425)) * _rpow(eps, _q(4, 5))) * _rpow(eps, _q(7, 2))
    return f


def zwick(env):
    """Zwick et al. 2020: t = t_peters 8^(1 - sqrt(1 - e0)), t_peters = T_circ (1 - e0^2)^(7/2)/(1 + 73/24 e0^2
    + 37/96 e0^4) (Peters' constant-eccentricity estimate)."""
    y = env["y"]
    e, eps = _e_eps(env)
    e2 = e * e
    return _rpow(eps, _q(7, 2)) / (1 + _q(73, 24) * e2 + _q(37, 96) * e2 * e2) * \
        (acb(8).log() * (1 - _rpow(y, _q(1, 2)))).exp()


def _peters_A(e: arb) -> arb:
    return (1 + arb(121) / 304 * e * e) ** (arb(1181) / 2299)


def peters_small_e_lemma(approx, delta: float = 0.01) -> dict:
    """A proven bound of |approx/R - 1| for 0 <= e0 <= delta.
    Lemma: R(e0) = (48/19) integral_0^1 s^(29/19) h(e0 s) ds / H(e0) and (48/19) integral_0^1 s^(29/19) ds = 1, so
    h(0)/H(e0) <= R <= h(e0)/H(e0); h(0) = 1 and h/H = (1 + 121 e0^2/304)^(-1) (1 - e0^2)^(5/2) <= 1, so
    1/H(delta) <= 1/H(e0) <= R(e0) <= 1 (H increases). The approximation is enclosed on the ball [0, delta] by
    interval arithmetic (y = 1 - e0 in [1 - delta, 1])."""
    d = arb(repr(delta))
    H = (1 + arb(121) / 304 * d * d) ** (arb(3480) / 2299) / (1 - d * d) ** 4
    A = None                                                  # y in [1 - delta, 1], in 256 pieces
    for i in range(256):
        a, b = 1 - d * (i + 1) / 256, 1 - d * i / 256
        Ai = _re(approx({"y": acb((a + b) / 2 + arb(0, 1) * ((b - a) / 2))}))
        A = Ai if A is None else A.union(Ai)
    r = [A.lower() / arb(1), A.upper() / arb(1), arb(A.lower()) * H, arb(A.upper()) * H]
    return {"range": f"0 <= e0 <= {delta:g}", "bound": _ratio_errors(min(r), max(r)),
            "exact_enclosure": [float((1 / H).lower()), 1.0]}


def peters_high_e_lemma(prefactor, y1: float = 1e-12) -> dict:
    """A proven bound of |approx/R - 1| for 1 - y1 <= e0 < 1, for approx = c(e0) (1 - e0^2)^(7/2), with c enclosed on
    the ball (prefactor(Y) gives c).
    Lemma: with v = u^38, J = (1/38) integral_0^1 v^(5/19) A(e0 sqrt v) (1 - e0^2 v)^(-3/2) dv, A(e) = (1 + 121 e^2/304)
    ^(1181/2299) increasing. Put eps = 1 - e0^2 and K = 19 e0^2 sqrt(eps) J. Upper: v^(5/19) <= 1, A <= A(1), and
    integral_0^1 (1 - e0^2 v)^(-3/2) dv = (2/e0^2)(eps^(-1/2) - 1), so K <= A(1). Lower: keep only v in [1 - w, 1],
    w = eps^(1/3): K >= (1 - w)^(5/19) A(e0 sqrt(1 - w)) (1 - (1 + e0^2 w/eps)^(-1/2)), each factor decreasing in eps.
    Then R = 48 J/H = 96 K eps^(7/2)/(38 e0^2 P), P = (1 + 121 e0^2/304)^(3480/2299), and
    approx/R = c 38 e0^2 P/(96 K), all factors enclosed on e0 in [1 - y1, 1]."""
    y1 = arb(repr(y1))
    e1 = 1 - y1
    eps1 = y1 * (2 - y1)
    w1 = eps1 ** (arb(1) / 3)
    Klo = (1 - w1) ** (arb(5) / 19) * _peters_A(e1 * (1 - w1).sqrt()) * (1 - (1 + e1 * e1 / eps1 ** (arb(2) / 3)) ** -0.5)
    Khi = _peters_A(arb(1))
    E2 = _hull(e1 * e1, arb(1))
    P = _hull((1 + arb(121) / 304 * e1 * e1) ** (arb(3480) / 2299), (arb(425) / 304) ** (arb(3480) / 2299))
    Y = acb(y1 / 2 + arb(0, 1) * (y1 / 2))
    c = _re(prefactor({"y": Y}))
    K = _hull(Klo, Khi)
    ratio = c * 38 * E2 * P / (96 * K)
    return {"range": f"1 - {float(y1):g} <= e0 < 1", "bound": _ratio_errors(arb(ratio.lower()), arb(ratio.upper())),
            "K_enclosure": [float(Klo.lower()), float(Khi.upper())]}


def mandel_prefactor(env):
    e, _ = _e_eps(env)
    return 1 + _n("0.27") * e ** 10 + _n("0.33") * e ** 20 + _n("0.2") * e ** 1000


def peters_high_e_prefactor(env):
    return _q(768, 425)


def lu_prefactor(p: str = "2.66"):
    def f(env):
        _, eps = _e_eps(env)
        P = _n(p)
        return _q(768, 425) - P * _rpow(eps, _q(1, 2)) + (P - _q(343, 425)) * _rpow(eps, _q(4, 5))
    return f


# ============================================================================ 2. Randles-Sevcik peak
#
# The reversible linear-sweep current function pi^(1/2) chi(x) (Nicholson and Shain 1964, x = nF(E_1/2 - E)/RT up
# to sign) is the half-derivative of the logistic function L(x) = 1/(1 + e^-x):
#   pi^(1/2) chi(x) = D^(1/2) L(x) = (1/sqrt pi) integral_0^oo s^(-1/2) L'(x - s) ds = -Li_(-1/2)(-e^x) = F_(-3/2)(x),
# the complete Fermi-Dirac integral of order -3/2 (for x < 0 term by term: L = sum (-1)^(j+1) e^(jx) and
# D^(1/2) e^(jx) = sqrt(j) e^(jx); both sides are real-analytic in x, so the identity holds for all x).
# Its derivative is F_(-5/2)(x) = -Li_(-3/2)(-e^x).

def fd_neg(order2: int, x: acb) -> acb:
    """-Li_(s)(-e^x) with s = order2/2 (so F_(s-1)(x)), on a real ball x, by Arb's polylog."""
    z = -acb(x).exp()
    v = -z.polylog(acb(order2) / 2)
    if not v.is_finite():
        raise ValueError("polylog not enclosed")
    return v


def randles_sevcik_tail_lemmas(left: float = -1.0, right: float = 8.0) -> dict:
    """Proven upper bounds of F_(-3/2) on x <= left and x >= right.
    Lemma: F(x) = (1/sqrt pi) integral_0^oo s^(-1/2) L'(x - s) ds with 0 < L'(u) = e^u/(1 + e^u)^2 <= min(e^u, 1/4)
    and integral L' = 1. (a) x <= left: L'(x - s) <= e^(x - s), so F <= e^x integral s^(-1/2) e^(-s) ds/sqrt pi
    = e^x <= e^left. (b) x >= right: on s <= x/2, L'(x - s) <= e^(-x/2) and integral_0^(x/2) s^(-1/2) ds = sqrt(2x);
    on s >= x/2, s^(-1/2) <= sqrt(2/x) and integral L' <= 1; so F <= (sqrt(2x) e^(-x/2) + sqrt(2/x))/sqrt pi, which
    decreases for x >= 1, so F <= its value at right."""
    L, Rt = arb(repr(left)), arb(repr(right))
    a = L.exp()
    b = ((2 * Rt).sqrt() * (-Rt / 2).exp() + (2 / Rt).sqrt()) / arb.pi().sqrt()
    return {"left": {"range": f"x <= {left:g}", "F_at_most": _up(a)},
            "right": {"range": f"x >= {right:g}", "F_at_most": _up(b)}}


def randles_sevcik_peak(left: float = -1.0, right: float = 8.0, prec: int = 256, pieces: int = 400) -> dict:
    """The maximum of F_(-3/2)(x) = pi^(1/2) chi over all real x, proven.
    Steps: (1) interval Newton on G(x) = F_(-5/2)(x) = 0 with G' = F_(-7/2) proves exactly one zero x* in a narrow
    interval Z; (2) on [left, right] minus Z, G > 0 left of Z and G < 0 right of Z on every one of the pieces (ball
    evaluation, bisected until the sign is proven; on U = [1.0, 1.2], which contains Z, G' < 0 is proven, so G has no
    zero there but x*), so F increases up to Z and decreases after it; (3) the tail
    lemmas show F is smaller than F(x*) outside [left, right]. So max F = F(Z), enclosed by ball arithmetic."""
    old = ctx.prec
    ctx.prec = prec
    try:
        G = lambda X: _re(fd_neg(-3, X))
        Gd = lambda X: _re(fd_neg(-5, X))
        Z = arb("1.1089492334222986765056759981") + arb(0, 1e-24)
        for i in range(6):
            d = Gd(acb(Z))
            if d.contains(0):
                raise ValueError("G' may vanish")
            N = Z.mid() - G(acb(arb(Z.mid()))) / d
            if i == 0 and not (N.lower() > Z.lower() and N.upper() < Z.upper()):
                raise ValueError("no zero proven in Z")
            Z = N.intersection(Z)
        zl, zh = arb(Z.lower()), arb(Z.upper())

        def sign_on(a: arb, b: arb, want: int, depth: int = 0) -> int:
            X = acb((a + b) / 2 + arb(0, 1) * ((b - a) / 2))
            g = G(X)
            if (want > 0 and g > 0) or (want < 0 and g < 0):
                return 1
            if depth > 40:
                raise ValueError(f"sign of G not proven near {float(a.mid())}")
            m = (a + b) / 2
            return sign_on(a, m, want, depth + 1) + sign_on(m, b, want, depth + 1)
        ul, uh = arb("1.0"), arb("1.2")                      # G decreasing on U = [ul, uh], which contains Z
        if not (Gd(acb((ul + uh) / 2 + arb(0, 1) * ((uh - ul) / 2))) < 0 and ul < zl and zh < uh):
            raise ValueError("G is not proven decreasing around its zero")
        n_left = sign_on(arb(repr(left)), ul, +1)
        n_right = sign_on(uh, arb(repr(right)), -1)
        Fpk = _re(fd_neg(-1, acb(Z)))
        tails = randles_sevcik_tail_lemmas(left, right)
        if not (Fpk.lower() > tails["left"]["F_at_most"] and Fpk.lower() > tails["right"]["F_at_most"]):
            raise ValueError("the tails are not proven below the peak")
        return {"x_star": Z, "peak": Fpk, "x_star_str": Z.str(30, radius=True), "peak_str": Fpk.str(30, radius=True),
                "sign_pieces": [n_left, n_right], "tails": tails}
    finally:
        ctx.prec = old


# exact SI constants (2019 SI): F = N_A e, R = N_A k


def si_F_R() -> tuple[arb, arb]:
    NA, e, k = arb("6.02214076e23"), arb("1.602176634e-19"), arb("1.380649e-23")
    return NA * e, NA * k


def randles_sevcik_constant(peak: arb, T: str = "298.15") -> arb:
    """The Randles-Sevcik constant at temperature T: k = peak F^(3/2)/(R T)^(1/2), in C mol^-1 V^-1/2 (the same number
    as A s^1/2 mol^-1 V^-1/2 with i in A, area in cm^2, concentration in mol/cm^3, D in cm^2/s, v in V/s)."""
    F, R = si_F_R()
    return peak * F * (F / (R * arb(T))).sqrt()


# ============================================================================ 3. validated Taylor integration
#
# Moore's method for an autonomous system y' = f(y): on a step [t, t + h],
#   (a) an a-priori box B with y0 + [0, h] f(B) inside B proves (Picard-Lindeloef) that the solution exists on the
#       step and stays in B;
#   (b) y(t + h) = sum_(k < n) c_k(y0) h^k + c_n(y(xi)) h^n for some xi in the step (Taylor's theorem), where c_k(z)
#       is the k-th Taylor coefficient of the solution through z, given by a recurrence in z; so
#       y(t + h) lies in sum_(k < n) c_k(Y0) h^k + c_n(B) h^n for every start in the ball Y0.
# Ball arithmetic throughout (Arb): every result encloses every true solution from every start in the ball.

def _unit(h: arb) -> arb:
    """The interval [0, h]."""
    return h / 2 + arb(0, 1) * (h / 2)


def _contains(B: list, C: list) -> bool:
    return all(b.contains(c) for b, c in zip(B, C))


def _inflate(v: list, f: list, h: arb) -> list:
    out = []
    for a, d in zip(v, f):
        c = a + _unit(h) * d
        r = arb(c.rad()) * 2 + abs(arb(d.mid())) * h * arb("0.1") + arb(2) ** (-ctx.prec // 2)
        out.append(arb(c.mid()) + arb(0, 1) * arb(r.upper()))
    return out


def taylor_step(coefs, y0: list, h: arb, order: int):
    """One validated step: returns (y(t + h) enclosure, the a-priori box) or raises ValueError (then halve h).
    coefs(y, n) -> list of per-component coefficient lists [c_0..c_n] (balls) for the solution through the ball y."""
    f0 = [c[1] for c in coefs(y0, 1)]
    B = _inflate(y0, f0, h)
    for _ in range(12):
        fB = [c[1] for c in coefs(B, 1)]
        Bn = [a + _unit(h) * d for a, d in zip(y0, fB)]
        if _contains(B, Bn):
            break
        B = _inflate([a.union(b) for a, b in zip(Bn, B)], fB, h)
    else:
        raise ValueError("no a-priori enclosure: step too long")
    cy = coefs(y0, order)
    cB = coefs(B, order)
    out = []
    for i in range(len(y0)):
        s = arb(0)
        for k in range(order - 1, -1, -1):
            s = s * h + cy[i][k]
        s = s + cB[i][order] * h ** order
        out.append(s)
    return out, B


def _miller_pow(z: list, a: arb, k: int, w: list) -> arb:
    """The k-th Taylor coefficient of z^a from those of z (z_0 != 0) and the earlier ones of w = z^a (J.C.P. Miller:
    k z_0 w_k = sum_(j=1..k) (a j - (k - j)) z_j w_(k-j))."""
    s = arb(0)
    for j in range(1, k + 1):
        s += (a * j - (k - j)) * z[j] * w[k - j]
    return s / (k * z[0])


def blasius_coefs(y: list, n: int) -> list:
    """Taylor coefficients of F''' = -F F''/2 (state F, F', F'')."""
    F, P, Q = [y[0]], [y[1]], [y[2]]
    for k in range(n):
        conv = sum((F[i] * Q[k - i] for i in range(k + 1)), arb(0))
        F.append(P[k] / (k + 1))
        P.append(Q[k] / (k + 1))
        Q.append(-conv / (2 * (k + 1)))
    return [F, P, Q]


def blasius_constant(T: float = 10.0, h: float = 0.05, order: int = 30, prec: int = 192) -> dict:
    """f''(0) of the Blasius problem f''' + f f''/2 = 0, f(0) = f'(0) = 0, f'(oo) = 1, proven.
    Toepfer's scaling: if F''' + F F''/2 = 0, F(0) = F'(0) = 0, F''(0) = 1, then f(eta) = a F(a eta) solves the same
    equation with f''(0) = a^3 and f'(oo) = a^2 F'(oo); so f''(0) = F'(oo)^(-3/2). F is integrated with validated
    Taylor steps from 0 to T. Tail lemma: F'' = exp(-(1/2) integral_0 F) > 0, so F' increases and F increases; for
    eta >= T, F'' = F''(T) exp(-(1/2) integral_T^eta F) <= F''(T) exp(-F(T)(eta - T)/2), hence
    F'(T) <= F'(oo) <= F'(T) + 2 F''(T)/F(T)."""
    old = ctx.prec
    ctx.prec = prec
    try:
        y = [arb(0), arb(0), arb(1)]
        t, H, steps = arb(0), arb(repr(h)), 0
        Tb = arb(repr(T))
        while t < Tb:
            hh = H if t + H <= Tb else Tb - t
            y, _ = taylor_step(blasius_coefs, y, hh, order)
            t += hh
            steps += 1
        F, P, Q = y
        if not (F > 0 and Q > 0):
            raise ValueError("F(T) or F''(T) not proven positive")
        Pinf = P.union(P + 2 * Q / F)
        fpp = Pinf ** (arb(-3) / 2)
        return {"fpp0": fpp, "fpp0_str": fpp.str(25, radius=True), "Fp_inf": Pinf, "steps": steps, "T": T,
                "tail_width": _up(2 * Q / F), "width": _up(2 * fpp.rad())}
    finally:
        ctx.prec = old


def tf_coefs(z: list, n: int) -> list:
    """Taylor coefficients of y'' = y^(3/2) x^(-1/2) as the autonomous system (x, y, p): x' = 1, y' = p,
    p' = y^(3/2) x^(-1/2) (needs x > 0 and y > 0 on the ball)."""
    if not (z[0] > 0 and z[1] > 0):
        raise ValueError("x or y not positive on the ball")
    X, Y, Pp = [z[0], arb(1)], [z[1]], [z[2]]
    U, W = [z[0] ** arb(-0.5)], [z[1] ** arb(1.5)]
    a_u, a_w = arb(-1) / 2, arb(3) / 2
    for k in range(n):
        if k >= 1:
            if len(X) <= k:
                X.append(arb(0))
            U.append(_miller_pow(X, a_u, k, U))
            W.append(_miller_pow(Y, a_w, k, W))
        conv = sum((W[i] * U[k - i] for i in range(k + 1)), arb(0))
        Y.append(Pp[k] / (k + 1))
        Pp.append(conv / (k + 1))
    while len(X) < n + 1:
        X.append(arb(0))
    return [X[: n + 1], Y[: n + 1], Pp[: n + 1]]


def tf_start(B: arb, x0: arb) -> list:
    """(x0, y(x0), y'(x0)) for the Thomas-Fermi solution with y(0) = 1, y'(0) = B, x0 small, proven.
    Lemma: y(x) = 1 + B x + integral_0^x (x - s) s^(-1/2) y(s)^(3/2) ds and
    y'(x) = B + integral_0^x s^(-1/2) y(s)^(3/2) ds. (a) If y stays in a ball Yb on [0, x0] (checked: 1 + B [0, x0]
    + (4/3) [0, x0^(3/2)] Yb^(3/2) lies inside Yb), then y(x0) is in 1 + B x0 + (4/3) x0^(3/2) Yb^(3/2) (mean value
    theorem for integrals, weight (x0 - s) s^(-1/2) >= 0). (b) y(s)^(3/2) = 1 + D(s) g(s), g(s) = y(s) - 1 =
    B s + (4/3) s^(3/2) c(s), c(s) in Yb^(3/2), and D(s) = (3/2) xi^(1/2) in (3/2) Yb^(1/2); g < 0 on (0, x0] (checked),
    so integral_0^x0 s^(-1/2) D g ds lies in (3/2) Yb^(1/2) (B (2/3) x0^(3/2) + (2/3) x0^2 Yb^(3/2)), and
    y'(x0) = B + 2 x0^(1/2) + that."""
    s = _unit(x0)
    Yb = arb(1) + arb(0, 1) * (abs(B) * x0 * 2 + 4 * x0 ** 1.5)
    if not Yb.contains(1 + B * s + arb(4) / 3 * _unit(x0 ** 1.5) * Yb ** 1.5) or not Yb > 0:
        raise ValueError("no a-priori enclosure at the origin")
    Y32 = Yb ** 1.5
    if not (B + arb(4) / 3 * x0.sqrt() * Y32 < 0):
        raise ValueError("g not proven negative near the origin")
    y = 1 + B * x0 + arb(4) / 3 * x0 ** 1.5 * Y32
    yp = B + 2 * x0.sqrt() + arb(3) / 2 * Yb.sqrt() * (B * arb(2) / 3 * x0 ** 1.5 + arb(2) / 3 * x0 ** 2 * Y32)
    return [x0, y, yp]


def tf_shoot(B: arb, x0: float = 1e-14, ratio: float = 0.08, order: int = 36, x_max: float = 2000.0,
             hmax: float = 0.25) -> dict:
    """Integrates the Thomas-Fermi equation from the slope B until the outcome is proven:
    'up'   : y > 0 and y' > 0 at some x (then B is above the true slope), or
    'cross': y > 0, y' < 0 and y' ^2 > 2 y^(5/2)/sqrt(x) at some x (then y reaches 0 at a finite x: B is below).
    Lemma for 'cross': while y decreases from x1, y'' = y^(3/2)/sqrt(x) <= y1^(3/2)/sqrt(x1), so
    y(x) <= y1 + y1' (x - x1) + y1^(3/2)(x - x1)^2/(2 sqrt(x1)), whose discriminant is that condition: it reaches 0
    while its slope is still negative, and y lies below it. (Comparison: two solutions with slopes B1 < B2 keep
    y1 < y2 while both are positive, and the Thomas-Fermi solution y* is positive and decreasing to 0, so 'up' means
    B > B* and 'cross' means B < B*.)"""
    z = tf_start(B, arb(repr(x0)))
    steps = 0
    while True:
        x, y, p = z
        if y > 0 and p > 0:
            return {"outcome": "up", "x": float(x.mid()), "steps": steps}
        if y > 0 and p < 0 and p * p > 2 * y ** arb(2.5) / x.sqrt():
            return {"outcome": "cross", "x": float(x.mid()), "steps": steps}
        if not (y > 0) or x > x_max:
            return {"outcome": "undecided", "x": float(x.mid()), "steps": steps, "y": y.str(5, radius=True),
                    "p": p.str(5, radius=True)}
        h = arb(min(ratio * float(x.mid()), hmax))
        for _ in range(30):
            try:
                z, _ = taylor_step(tf_coefs, z, h, order)
                break
            except ValueError:
                h = h / 2
        else:
            return {"outcome": "undecided", "x": float(x.mid()), "steps": steps, "reason": "step"}
        steps += 1


def thomas_fermi_slope(lo: str, hi: str, prec: int = 256, **kw) -> dict:
    """Proves lo < y'(0) < hi for the Thomas-Fermi solution (y'' = y^(3/2)/sqrt(x), y(0) = 1, y(oo) = 0):
    the slope lo must end in 'cross' and hi in 'up' (see tf_shoot)."""
    old = ctx.prec
    ctx.prec = prec
    try:
        a = tf_shoot(arb(lo), **kw)
        b = tf_shoot(arb(hi), **kw)
        return {"lo": lo, "hi": hi, "lo_outcome": a, "hi_outcome": b,
                "proven": a["outcome"] == "cross" and b["outcome"] == "up"}
    finally:
        ctx.prec = old


# ============================================================================ 4. worm-like chain force-extension
#
# Inextensible worm-like chain, force f in units of kT/Lp: the relative extension is x(f) = -E0'(f), E0 the ground
# state of L^2/2 - f cos(theta) (Marko and Siggia 1995). In the Legendre basis (m = 0) it is the Jacobi operator J
# with diagonal d_l = l(l+1)/2 and off-diagonal b_l = -f (l+1)/sqrt((2l+1)(2l+3)) (l, l+1).
# Schur complements: R_k = d_k - lambda - b_k^2/R_(k+1) is 1/((J_[k,oo) - lambda)^-1)_kk, positive exactly when
# J_[k,oo) - lambda is positive definite given J_[k+1,oo) - lambda is. E0 is the only root of
# Phi(lambda, f) = -lambda - b_0^2/R_1 below the spectrum of J_[1,oo) (interlacing), and x = Phi_f/Phi_lambda at
# lambda = E0 (implicit function theorem). The tail R_N is enclosed without truncation:
#   - Gershgorin: J_[N,oo) - lambda >= m = d_N - lambda - 2 f c_N, c_N = (N+1)/sqrt(4(N+1)^2 - 1) (the largest
#     |b_l|/f for l >= N; d_l increases), and G = (J_[N,oo) - lambda)^-1 has 1/(d_N - lambda) <= G_NN <= 1/m
#     ((T^-1)_kk >= 1/T_kk for T > 0), so R_N = 1/G_NN lies in [m, d_N - lambda];
#   - derivatives: dG/dlambda = G^2, dG/df = G C G with ||C|| <= 1 (C = -cos(theta) on the tail), so with
#     K = (d_N - lambda)/m: |dR_N/dlambda|, |dR_N/df| <= K^2 and every second derivative is at most 4 K^3/m.
# Each R_k carries (value, d/dlambda, d/df); each of those is a ball or a jet along the box variable.

class _P3:
    """(value, d/dlambda, d/df), each a ball or a jet D1."""
    __slots__ = ("v", "l", "f")

    def __init__(self, v, l, f):
        self.v, self.l, self.f = v, l, f

    def __sub__(self, o):
        return _P3(self.v - o.v, self.l - o.l, self.f - o.f)

    def __mul__(self, o):
        return _P3(self.v * o.v, self.l * o.v + self.v * o.l, self.f * o.v + self.v * o.f)

    def __truediv__(self, o):
        i = 1 / o.v
        q = self.v * i
        return _P3(q, (self.l - q * o.l) * i, (self.f - q * o.f) * i)


def _cN(N: int) -> arb:
    return arb(N + 1) / (4 * arb(N + 1) ** 2 - 1).sqrt()


def _wlc_N(fmax: float) -> int:
    return int(40 + 2.5 * math.sqrt(max(fmax, 0.0)))


def _wlc_phi(lam, f, N: int):
    """Phi and its partials as _P3 at (lambda, f): balls, or jets along the box variable."""
    jet = isinstance(lam, D1) or isinstance(f, D1)
    if jet:
        lam = lam if isinstance(lam, D1) else D1(lam, 0)
        f = f if isinstance(f, D1) else D1(f, 0)
    L, Fb = _ball(lam), _ball(f)
    if not (Fb.real.lower() >= 0):
        raise ValueError("the force must be >= 0")
    dN = arb(N) * (N + 1) / 2
    lam_hi, f_hi = arb(L.real.upper()), arb(Fb.real.upper())
    m = dN - lam_hi - 2 * f_hi * _cN(N)
    if not m > 0:
        raise ValueError("tail not proven positive definite")
    top = arb((dN - L.real).upper())
    K = top / m
    k1, k2 = K * K, 4 * K ** 3 / m
    val = acb(m.union(top))
    pm = lambda r: acb(arb(0, 1) * arb(r.upper()))
    if jet:
        rate = arb((abs(lam.d.real) + abs(lam.d.imag)).upper() + (abs(f.d.real) + abs(f.d.imag)).upper())
        R = _P3(D1(val, pm(k1 * rate)), D1(pm(k1), pm(k2 * rate)), D1(pm(k1), pm(k2 * rate)))
        zero, one = D1(0, 0), D1(1, 0)
        lamP = _P3(lam, one, zero)
    else:
        R = _P3(val, pm(k1), pm(k1))
        zero, one = acb(0), acb(1)
        lamP = _P3(lam, one, zero)
    for k in range(N - 1, -1, -1):
        c = acb(arb(k + 1) ** 2 / ((2 * k + 1) * (2 * k + 3)))
        b2 = _P3(f * f * c, zero, 2 * f * c)
        if k == 0:
            return _P3(zero, zero, zero) - lamP - b2 / R
        if not _ball(R.v).real > 0:
            raise ValueError("a Schur complement is not proven positive")
        dk = arb(k) * (k + 1) / 2
        R = _P3(dk + zero, zero, zero) - lamP - b2 / R
    raise AssertionError


def _wlc_E0_float(f: float, N: int = 60) -> float:
    import numpy as np
    d = np.array([l * (l + 1) / 2 for l in range(N)], dtype=float)
    o = np.array([-f * (l + 1) / math.sqrt((2 * l + 1) * (2 * l + 3)) for l in range(N - 1)])
    H = np.diag(d) + np.diag(o, 1) + np.diag(o, -1)
    return float(np.linalg.eigvalsh(H)[0])


def wlc_E0(env):
    """E0(f), the WLC ground-state energy (env['f']: a ball or jet), by interval Newton on Phi(lambda, f) = 0. The
    Newton step proves one root in the interval; the positive Schur complements R_1..R_N there prove it lies below
    the spectrum of J_[1,oo), so it is the ground state."""
    f = env["f"]
    lo, hi = (float(v) for v in (_re(_ball(f)).lower(), _re(_ball(f)).upper()))
    N = _wlc_N(hi)

    def start(P):
        a, b = _wlc_E0_float(hi, max(N, 60)), _wlc_E0_float(lo, max(N, 60))      # E0 decreases in f
        pad = 1e-9 * (1 + abs(a)) + 0.25 * (b - a)
        return a - pad, b + pad
    return root(lambda z, p: _wlc_phi(z, p, N).v, lambda z, p: _wlc_phi(z, p, N).l,
                lambda z, p: _wlc_phi(z, p, N).f, f, start)


def wlc_extension(env):
    """x(f) = -E0'(f) = Phi_f/Phi_lambda at lambda = E0(f): a ball, or on a jet a jet (its derivative is the total
    derivative of Phi_f/Phi_lambda along the curve lambda = E0(f), enclosed over the whole box)."""
    f = env["f"]
    lam = wlc_E0(env)
    N = _wlc_N(float(_re(_ball(f)).upper()))
    P = _wlc_phi(lam, f, N)
    x = P.f / P.l
    if isinstance(f, D1) and _wide(f):
        # x increases with f (E0 is concave: a minimum of functions linear in f), so its values at the two ends of
        # the ball enclose it, much more tightly than the jet's own value
        a, b = _ends(f)
        lo, hi = wlc_extension({"f": acb(a)}), wlc_extension({"f": acb(b)})
        x = D1(acb(_hull(lo, hi).intersection(_re(x.v))), x.d)
    return x


def _poly_coefs(x, coefs, start: int):
    s = 0
    for i, c in reversed(list(enumerate(coefs))):
        s = (s + _n(c)) * x if i else (s + _n(c)) * x ** start
    return s


def marko_siggia_force(x):
    """Marko-Siggia 1995: f = 1/(4 (1 - x)^2) - 1/4 + x."""
    return 1 / (4 * (1 - x) * (1 - x)) - _q(1, 4) + x


BOUCHIAT = ("-0.5164228", "-2.737418", "16.07497", "-38.87607", "39.49944", "-14.17718")


def bouchiat_force(coefs=BOUCHIAT):
    """Bouchiat et al. 1999, Eq. 11: f = Marko-Siggia + sum_(i=2..7) a_i x^i."""
    def g(x):
        s = 0
        for i, c in enumerate(coefs):
            s = s + _n(c) * x ** (i + 2)
        return marko_siggia_force(x) + s
    return g


def petrosyan_force(c: str = "0.8", p: str = "2.15"):
    """Petrosyan 2017, Eq. 2: f = Marko-Siggia - 0.8 x^2.15."""
    def g(x):
        return marko_siggia_force(x) - _n(c) * x ** _n(p)
    return g


def force_of(formula):
    """approx for prove_ratio: the formula's force at the exact extension x(f) (exact = f): the error at fixed x."""
    return lambda env: formula(wlc_extension(env))


def force_exact(env):
    return env["f"]


def wlc_low_force_lemma(formula_over_x, f0: float = 1e-3) -> dict:
    """A proven bound of |F_a(x(f))/f - 1| for 0 < f <= f0 (f0 <= 0.01).
    Lemma: (i) -E0 in [f^2/3 (1 - 0.37 f^2), f^2/3 (1 + 0.1 f^2)]: -E0 = (f^2/3)/R_1 with R_1 <= 1 - E0 <= 1 + f
    and then <= 1 + 0.34 f^2, and R_1 >= 1 - (4 f^2/15)/R_2 >= 1 - 0.09 f^2 (R_2 >= 3 - 0.51 f by Gershgorin).
    (ii) E0 is concave (a minimum of functions linear in f), so for 0 < h < f, (E0(f) - E0(f+h))/h <= x(f) <=
    (E0(f-h) - E0(f))/h; with h = f^2 and (i): 2/3 - (0.1 + 0.37 (1 + f)^4 - 1) f/3 <= x/f <= 2/3 + (0.47 - 1) f/3.
    (iii) F_a(x)/f = (x/f) Q(x) with Q(x) = F_a(x)/x enclosed on x in [0, 2 f0/3] by interval arithmetic."""
    F = arb(repr(f0))
    rlo = arb(2) / 3 - (arb("0.1") + arb("0.37") * (1 + F) ** 4 - 1) * F / 3
    rlo = rlo.min(arb(2) / 3 - (arb("0.1") + arb("0.37") * (1 + F) ** 4) * F / 3)
    rhi = arb(2) / 3
    X = acb(F / 3 + arb(0, 1) * (F / 3))
    Q = _re(formula_over_x(X))
    r = _hull(rlo, rhi) * Q
    return {"range": f"0 < f <= {f0:g}", "bound": _ratio_errors(arb(r.lower()), arb(r.upper())),
            "x_over_f": [float(rlo.lower()), float(rhi.upper())]}


def ms_over_x(x):
    return (2 - x) / (4 * (1 - x) * (1 - x)) + 1


def bouchiat_over_x(coefs=BOUCHIAT):
    def g(x):
        s = 0
        for i, c in enumerate(coefs):
            s = s + _n(c) * x ** (i + 1)
        return ms_over_x(x) + s
    return g


def petrosyan_over_x(x):
    return ms_over_x(x) - _n("0.8") * _rpow(x, _n("1.15"))


# ============================================================================ 5. SIR epidemic peak time
#
# dS/dtau = -S I, dI/dtau = S I - k I (k = 1/R0, tau = beta t with S + I + R = 1), S(0) = 1 - eta, I(0) = eta.
# I as a function of S: I = 1 - S + k ln(S/s0), s0 = 1 - eta; I peaks where S = k, so (for eta < 1 - k)
#   tau_peak = integral_k^s0 dS/(S I(S)).
# With S = s0 e^-v (v from 0 to V = ln(s0/k)):
#   tau_peak = integral_0^V dv/I(v),  I(v) = 1 - e^-v - k v + eta e^-v  (> 0 on [0, V]: I rises from eta to its peak).
# Each parameter appears once in I, so ball arithmetic on a box of (k, eta) gives I's true range. The partials:
#   d tau/dk   = -1/(k I(V)) + integral_0^V v/I^2 dv,
#   d tau/deta = -1/(s0 I(V)) - integral_0^V e^-v/I^2 dv,       I(V) = 1 - k + k ln(k/s0).
# On a box, V is a ball [V_lo, V_hi]: integral_0^V = integral_0^V_lo + a piece in [0, V_hi - V_lo] x (range of the
# integrand on [V_lo, V_hi]).

def _sir_I(v, k, eta):
    e = (-v).exp()
    return 1 - e - k * v + eta * e


def _sir_int(kind: str, k: acb, eta: acb, V0: arb, tol: int) -> acb:
    def f(v, analytic):
        I = _sir_I(v, k, eta)
        if analytic and not I.real > 0:
            return acb("nan")
        if kind == "v":
            return 1 / I
        if kind == "k":
            return v / (I * I)
        return (-v).exp() / (I * I)
    r = acb.integral(f, 0, V0, rel_tol=arb(2) ** -tol, eval_limit=200000)
    if not r.is_finite():
        raise ValueError("SIR integral not enclosed")
    return acb(r.real)


def _sir_piece(kind: str, k: acb, eta: acb, Va: arb, Vb: arb) -> acb:
    """integral over [Va, V] for every V in [Va, Vb]: in [0, Vb - Va] x the integrand's range on [Va, Vb]."""
    if Vb == Va:
        return acb(0)
    vv = acb(Va.union(Vb))
    I = _sir_I(vv, k, eta)
    if not I.real > 0:
        raise ValueError("I not proven positive near the peak")
    g = 1 / I if kind == "v" else (vv / (I * I) if kind == "k" else (-vv).exp() / (I * I))
    return acb(arb(0).union(_re(g * acb(Vb - Va)).union(arb(0))))


def _sir_full(kind: str, K: acb, E: acb, tol: int) -> acb:
    V = (((1 - E) / K).log()).real
    Va, Vb = arb(V.lower()), arb(V.upper())
    if not Va > 0:
        raise ValueError("need eta < 1 - k")
    return _sir_int(kind, K, E, Va, tol) + _sir_piece(kind, K, E, Va, Vb)


def _wide(z) -> bool:
    return not (_re(_ball(z)).rad() < arb(2) ** -80)


def sir_peak_time(env):
    """The exact reduced peak time tau_peak(k, eta) (env['k'], env['eta']: balls or jets)."""
    k, eta = env["k"], env["eta"]
    K, E = _ball(k), _ball(eta)
    if not (_re(E).lower() > 0 and _re(K).lower() > 0 and _re(1 - E - K).lower() > 0):
        raise ValueError("need 0 < k, 0 < eta < 1 - k")
    tol = 30 if (_wide(K) or _wide(E)) else 64
    v = _sir_full("v", K, E, tol)
    if not (isinstance(k, D1) or isinstance(eta, D1)):
        return v
    IV = 1 - K + K * (K / (1 - E)).log()
    if not _re(IV) > 0:
        raise ValueError("peak not proven positive")
    d = acb(0)
    if isinstance(k, D1):
        d += (-1 / (K * IV) + _sir_full("k", K, E, 24)) * k.d
    if isinstance(eta, D1):
        d += (-1 / ((1 - E) * IV) - _sir_full("e", K, E, 24)) * eta.d
    return D1(v, d)


def _atanh(z):
    """artanh on a real ball or jet (the jet carries d/(1 - z^2), enclosed over the ball)."""
    if isinstance(z, D1):
        return D1(z.v.atanh(), z.d / (1 - z.v * z.v))
    return acb(z).atanh()


def _acoth(z):
    return _atanh(1 / z)


def sir_mt(env):
    """Turkyilmazoglu 2021, Eq. 7b (Kroger, Turkyilmazoglu and Schlickeiser 2021, Eqs. 14-15), with s0 + i0 = 1,
    S_m = k:  tau = [ln A - B (arcoth C + artanh D)/E]/(2 - 3k),
    A = (4 (1-eta) k^2 - k^3 + 2 (1-eta)^2 - 5 (1-eta)^2 k)/(2 eta k^2), B = 2 (1 - 2k - eta),
    C = (1 - eta) E/(1 - k - eta)^2, D = (k + eta - 1)/E, E = sqrt((1 - k - eta)^2 + 2 k eta).
    Evaluated in an algebraically identical form that keeps its digits (d = 1 - k - eta, s0 = 1 - eta):
    artanh D = -ln(E + d) + ln(2 k eta)/2 (as E - d = 2 k eta/(E + d)); arcoth C = [ln(C + 1) - ln(C - 1)]/2 with
    C + 1 = (s0 E + d^2)/d^2 and C - 1 = (d^2 k (s0 + d) + 2 k eta s0^2)/((s0 E + d^2) d^2), so
    arcoth C = ln(s0 E + d^2) - ln(d^2 k (s0 + d) + 2 k eta s0^2)/2; A's numerator equals d^2 (d + s0) + 2 eta s0^2
    (expand with k = s0 - d). Every logarithm then has a sum of positive terms as its argument. At k = 2/3 the printed form is 0/0 (a removable
    point); boxes must keep away from it."""
    k, eta = env["k"], env["eta"]
    s0 = 1 - eta
    d = s0 - k
    d2 = d * d
    E = (d2 + 2 * k * eta).sqrt()
    lnA = (d2 * (d + s0) + 2 * eta * s0 * s0).log() - (2 * eta * k * k).log()
    B = 2 * (s0 - 2 * k)
    acothC = (s0 * E + d2).log() - (d2 * k * (s0 + d) + 2 * k * eta * s0 * s0).log() / 2
    atanhD = -(E + d).log() + (2 * k * eta).log() / 2
    return (lnA - B * (acothC + atanhD) / E) / (2 - 3 * k)
