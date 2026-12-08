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
/- B6 Two exact branches joined by one switch (Nullius, 2026): rho = A*(T/Theta)**5*((1/(1 + sinh((Theta/T)/4.405)**(191/20)))*((Theta/T)**4/4*(1 - 13*(Theta/T)**2/720)/(1 + 3*(Theta/T)**2/80)) + (1 - (1/(1 + sinh((Theta/T)/4.405)**(191/20))))*(124.4313306172 - exp(-(Theta/T))*((Theta/T)**5 + 5*(Theta/T)**4 + 20*(Theta/T)**3 + 60*(Theta/T)**2 + 120*(Theta/T) + 120))) -/
-- Declared quantities. Dimension = exponents of (kg, m, s, A, K, mol, cd).
def q_rho : Ex := .q "rho" ⟨(Q.mk (1) 1), (Q.mk (3) 1), (Q.mk (-3) 1), (Q.mk (-2) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- electrical resistivity (Ohm m) [kg*m**3/(s**3*A**2)]
def q_A : Ex := .q "A" ⟨(Q.mk (1) 1), (Q.mk (3) 1), (Q.mk (-3) 1), (Q.mk (-2) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- electron-phonon coefficient (Ohm m) [kg*m**3/(s**3*A**2)]
def q_T : Ex := .q "T" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- temperature [K]
def q_Theta : Ex := .q "Theta" ⟨(Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (0) 1), (Q.mk (1) 1), (Q.mk (0) 1), (Q.mk (0) 1)⟩  -- Bloch-Gruneisen (Debye) temperature [K]
def lhs : Ex := q_rho
def rhs : Ex := (.mul q_A (.mul (.pow q_T (Q.mk (5) 1)) (.mul (.pow q_Theta (Q.mk (-5) 1)) (.add (.mul (.add .num (.mul .num (.pow (.add .num (.pow (.fn "sinh" (.mul .num (.mul q_Theta (.pow q_T (Q.mk (-1) 1))))) (Q.mk (191) 20))) (Q.mk (-1) 1)))) (.add .num (.mul .num (.mul (.add .num (.add (.mul (.pow q_T (Q.mk (-5) 1)) (.pow q_Theta (Q.mk (5) 1))) (.add (.mul .num (.mul (.pow q_T (Q.mk (-4) 1)) (.pow q_Theta (Q.mk (4) 1)))) (.add (.mul .num (.mul (.pow q_T (Q.mk (-3) 1)) (.pow q_Theta (Q.mk (3) 1)))) (.add (.mul .num (.mul (.pow q_T (Q.mk (-2) 1)) (.pow q_Theta (Q.mk (2) 1)))) (.mul .num (.mul q_Theta (.pow q_T (Q.mk (-1) 1))))))))) (.fn "exp" (.mul .num (.mul q_Theta (.pow q_T (Q.mk (-1) 1))))))))) (.mul .num (.mul (.pow q_T (Q.mk (-4) 1)) (.mul (.pow q_Theta (Q.mk (4) 1)) (.mul (.pow (.add .num (.pow (.fn "sinh" (.mul .num (.mul q_Theta (.pow q_T (Q.mk (-1) 1))))) (Q.mk (191) 20))) (Q.mk (-1) 1)) (.mul (.pow (.add .num (.mul .num (.mul (.pow q_T (Q.mk (-2) 1)) (.pow q_Theta (Q.mk (2) 1))))) (Q.mk (-1) 1)) (.add .num (.mul .num (.mul (.pow q_T (Q.mk (-2) 1)) (.pow q_Theta (Q.mk (2) 1))))))))))))))
theorem homogeneous_law : homogeneous lhs rhs = true := by decide
end Candidate
#print axioms Candidate.homogeneous_law
