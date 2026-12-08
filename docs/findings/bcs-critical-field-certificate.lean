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
/- C9 Two exact branches joined by one switch (Nullius, 2026): H_c = H_c0*sqrt(exp(-(0.705*(T_c/T - 1))**(51/5))*3.0159912*(T/T_c)**2*log(T_c/T)**2*exp(0.4540086*log(T_c/T) + 0.0920241*log(T_c/T)**2 + 0.0211161*log(T_c/T)**3 + 0.00406162*log(T_c/T)**4) + (1 - exp(-(0.705*(T_c/T - 1))**(51/5)))*(1 - 2.1148126*(T/T_c)**2 + 4.535463*(T/T_c)*besselk1(1.763877*T_c/T) + 8*besselk0(1.763877*T_c/T)**2 - 2.2677315*(T/T_c)*besselk1(3.527754*T_c/T))) -/
-- Declared quantities. Dimension = exponents of (kg, m, s, A, K, mol, cd).
def q_H_c : Ex := .q "H_c" ⟨(Q.mk (0) 1), (Q.mk (-1) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- thermodynamic critical field [A/m]
def q_H_c0 : Ex := .q "H_c0" ⟨(Q.mk (0) 1), (Q.mk (-1) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- critical field at zero temperature [A/m]
def q_T : Ex := .q "T" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- temperature [K]
def q_T_c : Ex := .q "T_c" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- critical temperature [K]
def lhs : Ex := q_H_c
def rhs : Ex := (.mul q_H_c0 (.pow (.add (.mul (.add .num (.mul .num (.fn "exp" (.mul .num (.pow (.add .num (.mul .num (.mul q_T_c (.pow q_T (Q.mk (-1) 1))))) (Q.mk (51) 5)))))) (.add .num (.add (.mul .num (.pow (.fn "besselk0" (.mul .num (.mul q_T_c (.pow q_T (Q.mk (-1) 1))))) (Q.mk (2) 1))) (.add (.mul .num (.mul (.pow q_T (Q.mk (2) 1)) (.pow q_T_c (Q.mk (-2) 1)))) (.add (.mul .num (.mul q_T (.mul (.pow q_T_c (Q.mk (-1) 1)) (.fn "besselk1" (.mul .num (.mul q_T_c (.pow q_T (Q.mk (-1) 1)))))))) (.mul .num (.mul q_T (.mul (.pow q_T_c (Q.mk (-1) 1)) (.fn "besselk1" (.mul .num (.mul q_T_c (.pow q_T (Q.mk (-1) 1))))))))))))) (.mul .num (.mul (.pow q_T (Q.mk (7729957) 5000000)) (.mul (.pow q_T_c (Q.mk (-7729957) 5000000)) (.mul (.pow (.fn "log" (.mul q_T_c (.pow q_T (Q.mk (-1) 1)))) (Q.mk (2) 1)) (.mul (.fn "exp" (.mul .num (.pow (.add .num (.mul .num (.mul q_T_c (.pow q_T (Q.mk (-1) 1))))) (Q.mk (51) 5)))) (.fn "exp" (.add (.mul .num (.pow (.fn "log" (.mul q_T_c (.pow q_T (Q.mk (-1) 1)))) (Q.mk (4) 1))) (.add (.mul .num (.pow (.fn "log" (.mul q_T_c (.pow q_T (Q.mk (-1) 1)))) (Q.mk (3) 1))) (.mul .num (.pow (.fn "log" (.mul q_T_c (.pow q_T (Q.mk (-1) 1)))) (Q.mk (2) 1)))))))))))) (Q.mk (1) 2)))
theorem homogeneous_law : homogeneous lhs rhs = true := by decide
end Candidate
#print axioms Candidate.homogeneous_law
