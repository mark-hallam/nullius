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
/- D6 Two branches joined by one switch (Nullius, 2026): D_mu = k_B*T/e*((2*((3*sqrt(pi)*(n/N_c)/4)**(2/3))/3 + pi**2/(18*((3*sqrt(pi)*(n/N_c)/4)**(2/3)))) + ((1 + sqrt(2)/4*(n/N_c) + (3/8 - 2*sqrt(3)/9)*(n/N_c)**2 + (3/8 + 5*sqrt(2)/16 - sqrt(6)/3)*(n/N_c)**3) - (2*((3*sqrt(pi)*(n/N_c)/4)**(2/3))/3 + pi**2/(18*((3*sqrt(pi)*(n/N_c)/4)**(2/3)))))/(1 + ((n/N_c)/7)**(11/2))) -/
-- Declared quantities. Dimension = exponents of (kg, m, s, A, K, mol, cd).
def q_D_mu : Ex := .q "D_mu" ⟨(Q.mk (1) 1), (Q.mk (2) 1), (Q.mk (-3) 1), (Q.mk (-1) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- diffusion coefficient over mobility (V) [kg*m**2/(s**3*A)]
def q_N_c : Ex := .q "N_c" ⟨(Q.mk (0) 1), (Q.mk (-3) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- effective density of states [1/m**3]
def q_T : Ex := .q "T" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- temperature [K]
def q_e : Ex := .q "e" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- elementary charge [A*s]
def q_k_B : Ex := .q "k_B" ⟨(Q.mk (1) 1), (Q.mk (2) 1), (Q.mk (-2) 1), (Q.mk (0) 1), (Q.mk (-1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- Boltzmann constant [kg*m**2/(s**2*K)]
def q_n : Ex := .q "n" ⟨(Q.mk (0) 1), (Q.mk (-3) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- carrier density [1/m**3]
def lhs : Ex := q_D_mu
def rhs : Ex := (.mul q_T (.mul q_k_B (.mul (.pow q_e (Q.mk (-1) 1)) (.add (.mul (.pow (.add .num (.mul .num (.mul (.pow .num (Q.mk (1) 2)) (.mul (.pow q_N_c (Q.mk (-11) 2)) (.pow q_n (Q.mk (11) 2)))))) (Q.mk (-1) 1)) (.add .num (.add (.mul (.pow q_N_c (Q.mk (-3) 1)) (.mul (.pow q_n (Q.mk (3) 1)) (.add .num (.add (.mul .num (.pow .num (Q.mk (1) 2))) (.mul .num (.pow .num (Q.mk (1) 2))))))) (.add (.mul (.pow q_N_c (Q.mk (-2) 1)) (.mul (.pow q_n (Q.mk (2) 1)) (.add .num (.mul .num (.pow .num (Q.mk (1) 2)))))) (.add (.mul .num (.mul q_n (.mul (.pow .num (Q.mk (1) 2)) (.pow q_N_c (Q.mk (-1) 1))))) (.add (.mul .num (.mul (.pow .num (Q.mk (2) 3)) (.mul (.pow .num (Q.mk (1) 3)) (.mul (.pow q_N_c (Q.mk (-2) 3)) (.pow q_n (Q.mk (2) 3)))))) (.mul .num (.mul (.pow .num (Q.mk (1) 3)) (.mul (.pow .num (Q.mk (5) 3)) (.mul (.pow q_N_c (Q.mk (2) 3)) (.pow q_n (Q.mk (-2) 3)))))))))))) (.add (.mul .num (.mul (.pow .num (Q.mk (2) 3)) (.mul (.pow .num (Q.mk (1) 3)) (.mul (.pow q_N_c (Q.mk (-2) 3)) (.pow q_n (Q.mk (2) 3)))))) (.mul .num (.mul (.pow .num (Q.mk (1) 3)) (.mul (.pow .num (Q.mk (5) 3)) (.mul (.pow q_N_c (Q.mk (2) 3)) (.pow q_n (Q.mk (-2) 3)))))))))))
theorem homogeneous_law : homogeneous lhs rhs = true := by decide
end Candidate
#print axioms Candidate.homogeneous_law
