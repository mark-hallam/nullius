/-
  Nullius formal kernel.

  Every candidate law `lhs = rhs` is transcribed into the small expression
  language `Ex` below.  The Lean kernel itself then computes the physical
  dimension of both sides and checks they agree (`homogeneous`).  Python only
  transcribes; it is never trusted to do the dimension algebra.

  Dimensions are exponent vectors over the SI base quantities
  (kg, m, s, A, K, mol, cd) with rational exponents, so laws such as
  T ∝ a^(3/2) are handled exactly.
-/

/-- Rational exponent `num / den`; `den = 0` is rejected as ill-formed. -/
structure Q where
  num : Int
  den : Nat

namespace Q
def add (a b : Q) : Q := ⟨a.num * Int.ofNat b.den + b.num * Int.ofNat a.den, a.den * b.den⟩
def mul (a b : Q) : Q := ⟨a.num * b.num, a.den * b.den⟩
def beq (a b : Q) : Bool := a.num * Int.ofNat b.den == b.num * Int.ofNat a.den
def ok (a : Q) : Bool := a.den != 0
end Q

/-- A physical dimension: exponents of kg, m, s, A, K, mol, cd. -/
structure Dim where
  kg : Q
  m : Q
  s : Q
  A : Q
  K : Q
  mol : Q
  cd : Q

namespace Dim
def one : Dim := ⟨⟨0, 1⟩, ⟨0, 1⟩, ⟨0, 1⟩, ⟨0, 1⟩, ⟨0, 1⟩, ⟨0, 1⟩, ⟨0, 1⟩⟩
def mul (a b : Dim) : Dim :=
  ⟨a.kg.add b.kg, a.m.add b.m, a.s.add b.s, a.A.add b.A, a.K.add b.K, a.mol.add b.mol, a.cd.add b.cd⟩
def pow (a : Dim) (k : Q) : Dim :=
  ⟨a.kg.mul k, a.m.mul k, a.s.mul k, a.A.mul k, a.K.mul k, a.mol.mul k, a.cd.mul k⟩
def beq (a b : Dim) : Bool :=
  a.kg.beq b.kg && a.m.beq b.m && a.s.beq b.s && a.A.beq b.A && a.K.beq b.K &&
  a.mol.beq b.mol && a.cd.beq b.cd
def ok (a : Dim) : Bool :=
  a.kg.ok && a.m.ok && a.s.ok && a.A.ok && a.K.ok && a.mol.ok && a.cd.ok
end Dim

/-- Expressions a candidate law may use. -/
inductive Ex where
  | q (name : String) (d : Dim)   -- a declared physical quantity
  | num                           -- a pure number (2, π, 1/3, ...)
  | add (a b : Ex)                -- sums and differences
  | mul (a b : Ex)                -- products (division is mul by pow -1)
  | pow (a : Ex) (k : Q)          -- rational power
  | powe (a b : Ex)               -- non-numeric power: base and exponent must be dimensionless
  | fn (name : String) (a : Ex)   -- exp, log, sin, ...: argument must be dimensionless

/-- The dimension of an expression, or `none` if it is ill-formed
    (adds unlike quantities, takes exp of a length, ...). -/
def Ex.dim : Ex → Option Dim
  | .q _ d => if d.ok then some d else none
  | .num => some Dim.one
  | .add a b =>
    match a.dim, b.dim with
    | some x, some y => if x.beq y then some x else none
    | _, _ => none
  | .mul a b =>
    match a.dim, b.dim with
    | some x, some y => some (x.mul y)
    | _, _ => none
  | .pow a k =>
    match a.dim with
    | some x => if k.ok then some (x.pow k) else none
    | none => none
  | .powe a b =>
    match a.dim, b.dim with
    | some x, some y => if x.beq Dim.one && y.beq Dim.one then some Dim.one else none
    | _, _ => none
  | .fn _ a =>
    match a.dim with
    | some x => if x.beq Dim.one then some Dim.one else none
    | none => none

/-- `lhs = rhs` is dimensionally homogeneous: both sides well-formed, same dimension. -/
def homogeneous (lhs rhs : Ex) : Bool :=
  match lhs.dim, rhs.dim with
  | some x, some y => x.beq y
  | _, _ => false

namespace Candidate
/- seebeck-mass-new1 seebeck-mass-new1: m_S = h**2/(2*k_B*T)*(n_H/(4*pi))**(2/3)*((1 - tanh(4*(S*e/k_B - k_B/(2*S*e))))/2*(3/2)*(3*S*e/(pi**2*k_B))**(3/2)*(1 - 3*(S*e/k_B)**2/(8*pi**2) - 567*(S*e/k_B)**4/(384*pi**4))*(1 + (9/pi**2 + 3*k_B/(2*S*e) - 3*S*e/(2*pi**2*k_B))*exp(-pi**2*k_B/(3*S*e))) + (1 + tanh(4*(S*e/k_B - k_B/(2*S*e))))/2*(3*sqrt(pi)/4)*(exp(S*e/k_B - 2) - (sqrt(2) - 1)/2 + (11/72 - 1/sqrt(2) + 1/sqrt(3))*exp(2 - S*e/k_B)/(1 + 0.20794*exp(2 - S*e/k_B) + 0.005*exp(4 - 2*S*e/k_B))))**(2/3) -/
-- Declared quantities. Dimension = exponents of (kg, m, s, A, K, mol, cd).
def q_m_S : Ex := .q "m_S" ⟨(Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- Seebeck effective mass [kg]
def q_S : Ex := .q "S" ⟨(Q.mk (1) 1), (Q.mk (2) 1), (Q.mk (-3) 1), (Q.mk (-1) 1), (Q.mk (-1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- magnitude of the Seebeck coefficient (V/K) [kg*m**2/(s**3*A*K)]
def q_T : Ex := .q "T" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- temperature [K]
def q_e : Ex := .q "e" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- elementary charge [A*s]
def q_h : Ex := .q "h" ⟨(Q.mk (1) 1), (Q.mk (2) 1), (Q.mk (-1) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- Planck constant [kg*m**2/s]
def q_k_B : Ex := .q "k_B" ⟨(Q.mk (1) 1), (Q.mk (2) 1), (Q.mk (-2) 1), (Q.mk (0) 1), (Q.mk (-1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- Boltzmann constant [kg*m**2/(s**2*K)]
def q_n_H : Ex := .q "n_H" ⟨(Q.mk (0) 1), (Q.mk (-3) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- Hall carrier density [1/m**3]
def lhs : Ex := q_m_S
def rhs : Ex := (.mul .num (.mul (.pow .num (Q.mk (2) 3)) (.mul (.pow .num (Q.mk (-2) 3)) (.mul (.pow q_T (Q.mk (-1) 1)) (.mul (.pow q_h (Q.mk (2) 1)) (.mul (.pow q_k_B (Q.mk (-1) 1)) (.mul (.pow q_n_H (Q.mk (2) 3)) (.pow (.add (.mul .num (.mul (.pow .num (Q.mk (1) 2)) (.mul (.add .num (.mul .num (.fn "tanh" (.add (.mul .num (.mul q_k_B (.mul (.pow q_S (Q.mk (-1) 1)) (.pow q_e (Q.mk (-1) 1))))) (.mul .num (.mul q_S (.mul q_e (.pow q_k_B (Q.mk (-1) 1))))))))) (.add .num (.add (.mul .num (.pow .num (Q.mk (1) 2))) (.add (.mul (.pow (.add .num (.add (.mul .num (.fn "exp" (.add .num (.mul .num (.mul q_S (.mul q_e (.pow q_k_B (Q.mk (-1) 1)))))))) (.mul .num (.fn "exp" (.add .num (.mul .num (.mul q_S (.mul q_e (.pow q_k_B (Q.mk (-1) 1)))))))))) (Q.mk (-1) 1)) (.mul (.add .num (.add (.mul .num (.pow .num (Q.mk (1) 2))) (.mul .num (.pow .num (Q.mk (1) 2))))) (.fn "exp" (.add .num (.mul .num (.mul q_S (.mul q_e (.pow q_k_B (Q.mk (-1) 1))))))))) (.fn "exp" (.add .num (.mul q_S (.mul q_e (.pow q_k_B (Q.mk (-1) 1)))))))))))) (.mul .num (.mul (.pow .num (Q.mk (1) 2)) (.mul (.pow .num (Q.mk (-3) 1)) (.mul (.pow q_S (Q.mk (3) 2)) (.mul (.pow q_e (Q.mk (3) 2)) (.mul (.pow q_k_B (Q.mk (-3) 2)) (.mul (.add .num (.mul (.add (.mul .num (.pow .num (Q.mk (-2) 1))) (.add (.mul .num (.mul q_k_B (.mul (.pow q_S (Q.mk (-1) 1)) (.pow q_e (Q.mk (-1) 1))))) (.mul .num (.mul q_S (.mul q_e (.mul (.pow .num (Q.mk (-2) 1)) (.pow q_k_B (Q.mk (-1) 1)))))))) (.fn "exp" (.mul .num (.mul q_k_B (.mul (.pow .num (Q.mk (2) 1)) (.mul (.pow q_S (Q.mk (-1) 1)) (.pow q_e (Q.mk (-1) 1))))))))) (.mul (.add .num (.mul .num (.fn "tanh" (.add (.mul .num (.mul q_k_B (.mul (.pow q_S (Q.mk (-1) 1)) (.pow q_e (Q.mk (-1) 1))))) (.mul .num (.mul q_S (.mul q_e (.pow q_k_B (Q.mk (-1) 1))))))))) (.add .num (.add (.mul .num (.mul (.pow .num (Q.mk (-4) 1)) (.mul (.pow q_S (Q.mk (4) 1)) (.mul (.pow q_e (Q.mk (4) 1)) (.pow q_k_B (Q.mk (-4) 1)))))) (.mul .num (.mul (.pow .num (Q.mk (-2) 1)) (.mul (.pow q_S (Q.mk (2) 1)) (.mul (.pow q_e (Q.mk (2) 1)) (.pow q_k_B (Q.mk (-2) 1))))))))))))))))) (Q.mk (2) 3)))))))))
theorem homogeneous_law : homogeneous lhs rhs = true := by decide
end Candidate
#print axioms Candidate.homogeneous_law
