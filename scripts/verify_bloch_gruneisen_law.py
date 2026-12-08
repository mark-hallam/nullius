"""Independent check of the closed form for the Bloch-Gruneisen function.

J_n(x) = int_0^x t^n / ((e^t - 1)(1 - e^-t)) dt,   x = Theta/T,   R_n = J_n(x) / x^n.

Recomputes everything from scratch (mpmath 40 digits, sympy exact rationals; nothing imported
from the nullius repository) and asserts the headline numbers.  Runs in about a minute.
"""
import csv, math, os
import mpmath as mp
import sympy as sp

mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- exact function ----------
def J_series(n, x):                      # convergent for |x| < 2 pi
    return sum((1 - 2*m) * mp.bernoulli(2*m) / mp.factorial(2*m) * x**(n - 1 + 2*m) / (n - 1 + 2*m)
               for m in range(70))

def J_polylog(n, x):                     # exact for every x > 0
    q = mp.exp(-x)
    return mp.factorial(n) * mp.zeta(n) - sum(
        mp.factorial(n) / mp.factorial(n - j) * x**(n - j) * mp.polylog(j, q) for j in range(n + 1))

def J_quad(n, x):
    f = lambda t: t**n / ((mp.exp(t) - 1) * (1 - mp.exp(-t)))
    pts = [mp.mpf(0)] + [x * mp.mpf(i) / 8 for i in range(1, 9)]
    return mp.quad(f, pts)

def J_exact(n, x):
    return J_series(n, x) if x < mp.mpf('0.5') else J_polylog(n, x)

# ---------- closed form ----------
# derived numbers: every coefficient in L and H.  tuned numbers: (a, m) in the switch only.
TUNED = {5: (mp.mpf('4.405'), mp.mpf('9.55')), 3: (mp.mpf('4.32'), mp.mpf('9.2')), 2: (mp.mpf('4.5'), mp.mpf('9'))}
PADE = {5: (mp.mpf(1)/4, mp.mpf(13)/720, mp.mpf(3)/80),      # H = x^4/4 (1 - 13x^2/720)/(1 + 3x^2/80)
        3: (mp.mpf(1)/2, mp.mpf(1)/120, mp.mpf(1)/30),       # H = x^2/2 (1 - x^2/120)/(1 + x^2/30)
        2: (mp.mpf(1),  -mp.mpf(1)/450, mp.mpf(3)/100)}      # H = x (1 + x^2/450)/(1 + 3x^2/100)

def L_branch(n, x, K=1):                 # low-temperature branch: exact up to exp(-(K+1)x)
    s = mp.factorial(n) * mp.zeta(n)
    for k in range(1, K + 1):
        s -= mp.exp(-k*x) * sum(mp.factorial(n) / mp.factorial(n - j) * x**(n - j) / mp.mpf(k)**j
                                for j in range(n + 1))
    return s

def H_branch(n, x):                      # high-temperature branch: Pade [1/1] in x^2 of the series
    c0, p, b = PADE[n]
    return c0 * x**(n - 1) * (1 - p * x**2) / (1 + b * x**2)

def switch(x, a, m):
    return 1 / (1 + mp.sinh(x / a)**m)

def J_closed(n, x, am=None):
    a, m = am or TUNED[n]
    w = switch(x, a, m)
    return w * H_branch(n, x) + (1 - w) * L_branch(n, x)

def J5_long(x):                          # longer form: two exponential terms, Pade [1/2]
    H = x**4 * (mp.mpf(1)/4 - mp.mpf(5)/3276 * x**2) / (1 + mp.mpf(9)/182 * x**2 + mp.mpf(29)/43680 * x**4)
    w = switch(x, mp.mpf('4.169'), mp.mpf('13.2'))
    return w * H + (1 - w) * L_branch(5, x, K=2)

# ---------- published: Goetsch, Anand, Pandey, Johnston, PRB 85, 054517 (2012), Eq. (8), Table I ----------
GN = [mp.mpf(s) for s in ('1083.12777', '401.67991', '-16.7879036', '3.71714628')]
GD = [mp.mpf(s) for s in ('1025.14090', '380.175373', '41.0631390', '24.5809524', '0.177731204',
                           '0.586502906', '-0.0183658233', '0.00706844359')]
def goetsch(Tn):                         # normalised resistivity rho(T)/rho(Theta)
    u = 1 / Tn
    return sum(c * u**i for i, c in enumerate(GN)) / sum(c * u**(i + 1) for i, c in enumerate(GD))

def main():
    # 1. the three ways of computing J agree
    for n in (2, 3, 5):
        for x in ('0.01', '0.3', '0.49', '0.51', '1', '2.5', '4.4', '7', '30', '200'):
            x = mp.mpf(x)
            a, b = J_exact(n, x), J_quad(n, x)
            assert abs(a / b - 1) < mp.mpf(10)**-25, (n, x)
        assert abs(J_series(n, mp.mpf(3)) / J_polylog(n, mp.mpf(3)) - 1) < mp.mpf(10)**-20
    assert abs(J_exact(5, mp.mpf(1)) - mp.mpf('0.2366158792')) < 1e-9
    assert abs(120 * mp.zeta(5) - mp.mpf('124.4313306172')) < 1e-9
    print('exact: series, polylogarithm sum and quadrature agree to 25 digits; J5(inf) = 120 zeta(5) =',
          mp.nstr(120 * mp.zeta(5), 12))

    # 2. the high-temperature series and its Pade form, in exact rationals
    y = sp.symbols('y')
    for n in (5, 3, 2):
        c = [sp.Rational(1 - 2*m) * sp.bernoulli(2*m) / sp.factorial(2*m) / (n - 1 + 2*m) for m in range(4)]
        b = -c[2] / c[1]
        p = -(c[1] + c[0] * b) / c[0]
        assert abs(mp.mpf(sp.N(p, 40)) - PADE[n][1]) < mp.mpf(10)**-30 and abs(mp.mpf(sp.N(b, 40)) - PADE[n][2]) < mp.mpf(10)**-30
        assert abs(mp.mpf(sp.N(c[0], 40)) - PADE[n][0]) < mp.mpf(10)**-30
        ser = sp.series(c[0] * (1 - p*y) / (1 + b*y), y, 0, 3).removeO()
        assert sp.expand(ser - (c[0] + c[1]*y + c[2]*y**2)) == 0
        print(f'n={n}: J/x^{n-1} = {c[0]} + ({c[1]}) x^2 + ({c[2]}) x^4 + ({c[3]}) x^6 ...; Pade p={p}, b={b}')

    # 3. largest errors, 5000 points, x = Theta/T from 1e-3 to 1e3 (T/Theta from 1000 down to 0.001)
    N = 5000
    xs = [mp.mpf(10)**(-3 + 6 * mp.mpf(i) / (N - 1)) for i in range(N)]
    rows, worst = [], {}
    def track(name, e, x):
        if name not in worst or abs(e) > abs(worst[name][0]):
            worst[name] = (e, x)
    for x in xs:
        ex = {n: J_exact(n, x) for n in (2, 3, 5)}
        for n in (2, 3, 5):
            track(f'closed n={n}', J_closed(n, x) / ex[n] - 1, x)
        track('closed n=5 rounded a=4.4 m=9.5', J_closed(5, x, (mp.mpf('4.4'), mp.mpf('9.5'))) / ex[5] - 1, x)
        track('long n=5', J5_long(x) / ex[5] - 1, x)
        Tn = 1 / x
        rn = ex[5] / x**5 / J_exact(5, mp.mpf(1))
        eg = goetsch(Tn) / rn - 1
        track('Goetsch Pade, all T', eg, x)
        if Tn <= 2:
            track('Goetsch Pade, T<=2 Theta', eg, x)
            if 'gabs' not in worst or abs(goetsch(Tn) - rn) > abs(worst['gabs'][0]):
                worst['gabs'] = (goetsch(Tn) - rn, x)
        if Tn >= mp.mpf('0.2'):
            track('Goetsch Pade, T>=0.2 Theta', eg, x)
        if x >= 4:
            track('one exponential term alone, T<=Theta/4', L_branch(5, x) / ex[5] - 1, x)
        if x <= 1:
            track('x^4/4 (1 - x^2/18) alone, T>=Theta', (x**4/4 - x**6/72) / ex[5] - 1, x)
        rows.append((mp.nstr(Tn, 12), mp.nstr(x, 12), mp.nstr(ex[5] / x**5, 15), mp.nstr(J_closed(5, x) / x**5, 15),
                     mp.nstr(ex[3] / x**3, 15), mp.nstr(ex[2] / x**2, 15)))
    for k, (e, x) in worst.items():
        print(f'{k:42s} largest error {mp.nstr(100*e, 4):>10s} %  at Theta/T = {mp.nstr(x, 4)} (T/Theta = {mp.nstr(1/x, 4)})'
              if k != 'gabs' else f'Goetsch largest absolute difference in rho_n for T<=2 Theta: {mp.nstr(e, 3)} at T/Theta = {mp.nstr(1/x, 4)}')
    assert abs(worst['closed n=5'][0]) < mp.mpf('7e-5')          # 0.007 %
    assert abs(worst['closed n=5 rounded a=4.4 m=9.5'][0]) < mp.mpf('3e-4')
    assert abs(worst['closed n=3'][0]) < mp.mpf('5e-5')
    assert abs(worst['closed n=2'][0]) < mp.mpf('5e-5')
    assert abs(worst['long n=5'][0]) < mp.mpf('3e-6')
    assert mp.mpf('0.02') < abs(worst['Goetsch Pade, all T'][0])

    # 4. sensitivity of the tuned pair (n = 5)
    sub = xs[::10]
    for am in (('4.36', '9.55'), ('4.45', '9.55'), ('4.405', '9.0'), ('4.405', '10')):
        e = max(abs(J_closed(5, x, (mp.mpf(am[0]), mp.mpf(am[1]))) / J_exact(5, x) - 1) for x in sub)
        print(f'sensitivity: a={am[0]} m={am[1]} -> {mp.nstr(100*e, 3)} %')

    # 5. approach to each limit (n = 5)
    C = 120 * mp.zeta(5)
    for x in (mp.mpf(12), mp.mpf(20), mp.mpf(40)):
        P = x**5 + 5*x**4 + 20*x**3 + 60*x**2 + 120*x + 120
        ratio = (C - J_closed(5, x)) / (mp.exp(-x) * P)          # -> 1: first exponential correction exact
        print(f'low T, x={x}: (C - J_closed)/(exp(-x) P(x)) = {mp.nstr(ratio, 12)}; exact fn gives {mp.nstr((C - J_exact(5, x)) / (mp.exp(-x) * P), 12)}')
        assert abs(ratio - (C - J_exact(5, x)) / (mp.exp(-x) * P)) < mp.exp(-x) * 10
    for x in (mp.mpf('0.2'), mp.mpf('0.05'), mp.mpf('0.01')):
        g = J_closed(5, x) / (x**4 / 4)
        c1 = (g - 1) / x**2                                       # -> -1/18
        c2 = (g - 1 + x**2 / 18) / x**4                           # -> 1/480
        print(f'high T, x={x}: (4J/x^4 - 1)/x^2 = {mp.nstr(c1, 10)} (-1/18 = {mp.nstr(-mp.mpf(1)/18, 10)}); next = {mp.nstr(c2, 8)} (1/480 = {mp.nstr(mp.mpf(1)/480, 8)})')
    assert abs(c1 + mp.mpf(1)/18) < 1e-6 and abs(c2 - mp.mpf(1)/480) < 1e-6

    # 6. the formula as typed in ordinary double precision
    def J5_float(x):
        L = 124.43133061720439 - math.exp(-x) * (x**5 + 5*x**4 + 20*x**3 + 60*x**2 + 120*x + 120)
        H = 0.25 * x**4 * (1 - 13*x*x/720) / (1 + 3*x*x/80)
        s = math.sinh(min(x / 4.405, 50.0))
        w = 1 / (1 + s**9.55)
        return w * H + (1 - w) * L
    ef = max(abs(mp.mpf(J5_float(float(x))) / J_exact(5, x) - 1) for x in xs)
    print('double-precision implementation, largest error', mp.nstr(100 * ef, 4), '%')
    assert ef < mp.mpf('7e-5')

    print('ALL ASSERTIONS PASSED')

if __name__ == '__main__':
    main()
