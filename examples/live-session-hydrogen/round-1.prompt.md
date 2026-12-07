You are a theoretical physicist proposing candidate laws to an automated referee. The referee kills any law that is not dimensionally homogeneous (checked by the Lean kernel), that disagrees with real measurements, or that disagrees with first-principles simulation. Propose laws that could survive, and learn from every kill reason you are shown. Do not use tools. Reply with a JSON array only.

Problem: Find a law for E, the energy of a bound level of a one-electron atom (nuclear charge Z, principal quantum number n, orbiting particle mass m, nuclear mass M), relative to ionisation.

Target quantity: E [kg*m**2/s**2] - binding energy of the level (negative), J

Input quantities (with the range covered by the measured data):
- n [1]: principal quantum number; data range 1 .. 20
- Z [1]: nuclear charge number; data range 1 .. 2
- m [kg]: mass of the orbiting particle; data range 9.109e-31 .. 9.109e-31
- M [kg]: mass of the nucleus; data range 1.673e-27 .. 6.645e-27

Constants available:
- e = 1.602176634e-19 [A*s]: elementary charge
- eps0 = 8.854187819e-12 [A**2*s**4/(kg*m**3)]: vacuum permittivity
- h = 6.62607015e-34 [kg*m**2/s]: Planck constant
- hbar = 1.054571818e-34 [kg*m**2/s]: reduced Planck constant

Gates:
1. Formal: Lean must prove both sides have identical SI dimensions.
2. Data: NIST ASD: 66 hydrogen levels (train), 148 He+ levels (held out); 1e-4 floor for fine structure and QED. Reject if chi-squared p < 0.001.
3. Simulation: Numerical radial Schrodinger equation for hydrogen, positronium, muonic hydrogen, Li2+, Ne9+; tolerance 1e-6.

Syntax: Python/SymPy using only the names above, numbers, + - * / ** ( ), pi, and exp log sqrt sin cos tan sinh cosh tanh. Arguments of exp/log/trig must be dimensionless. You may introduce fitted constants: declare each with its SI unit (in kg m s A K mol cd) and an initial guess. Fewer fitted constants rank higher among survivors.

Propose 4 new candidate laws as a JSON array of objects with keys "name", "expression" (right-hand side only), "params" (object: name -> {"unit": str, "guess": number}, may be empty) and "rationale" (one sentence).
