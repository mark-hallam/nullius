/-
  Theorems about the Nullius kernel itself (appended to NulliusKernel.lean and
  checked by the Lean kernel in `nullius verify` and the test suite).
  They prove that the dimension checker behaves as dimensional analysis requires.
-/

theorem Q.beq_refl (a : Q) : a.beq a = true := by
  simp [Q.beq]

theorem Q.beq_comm (a b : Q) : a.beq b = b.beq a := by
  unfold Q.beq
  apply Bool.eq_iff_iff.mpr
  constructor <;> intro h <;> exact beq_iff_eq.mpr (beq_iff_eq.mp h).symm

theorem Dim.beq_refl (d : Dim) : d.beq d = true := by
  simp [Dim.beq, Q.beq_refl]

theorem Dim.beq_comm (a b : Dim) : a.beq b = b.beq a := by
  unfold Dim.beq
  rw [Q.beq_comm a.kg, Q.beq_comm a.m, Q.beq_comm a.s, Q.beq_comm a.A, Q.beq_comm a.K,
      Q.beq_comm a.mol, Q.beq_comm a.cd]

theorem homogeneous_self (e : Ex) (d : Dim) (h : e.dim = some d) : homogeneous e e = true := by
  simp [homogeneous, h, Dim.beq_refl]

theorem homogeneous_comm (a b : Ex) : homogeneous a b = homogeneous b a := by
  unfold homogeneous
  cases a.dim <;> cases b.dim <;> simp [Dim.beq_comm]

theorem add_unlike_is_ill_formed (a b : Ex) (x y : Dim) (ha : a.dim = some x) (hb : b.dim = some y)
    (hxy : x.beq y = false) : (Ex.add a b).dim = none := by
  simp [Ex.dim, ha, hb, hxy]

theorem fn_of_dimensional_is_ill_formed (s : String) (a : Ex) (d : Dim) (h : a.dim = some d)
    (hd : d.beq Dim.one = false) : (Ex.fn s a).dim = none := by
  simp [Ex.dim, h, hd]

theorem mul_adds_exponents (a b : Ex) (x y : Dim) (ha : a.dim = some x) (hb : b.dim = some y) :
    (Ex.mul a b).dim = some (x.mul y) := by
  simp [Ex.dim, ha, hb]

theorem ill_formed_never_homogeneous (a b : Ex) (h : b.dim = none) : homogeneous a b = false := by
  unfold homogeneous
  cases a.dim <;> simp [h]

theorem numbers_are_dimensionless : Ex.num.dim = some Dim.one := rfl


theorem pow_scales_exponents (a : Ex) (x : Dim) (k : Q) (ha : a.dim = some x) (hk : k.ok = true) :
    (Ex.pow a k).dim = some (x.pow k) := by
  simp [Ex.dim, ha, hk]

theorem fitted_power_of_dimensional_is_ill_formed (a b : Ex) (x y : Dim) (ha : a.dim = some x)
    (hb : b.dim = some y) (hx : x.beq Dim.one = false) : (Ex.powe a b).dim = none := by
  simp [Ex.dim, ha, hb, hx]

#print axioms Q.beq_refl
#print axioms Q.beq_comm
#print axioms Dim.beq_refl
#print axioms Dim.beq_comm
#print axioms homogeneous_self
#print axioms homogeneous_comm
#print axioms add_unlike_is_ill_formed
#print axioms fn_of_dimensional_is_ill_formed
#print axioms mul_adds_exponents
#print axioms ill_formed_never_homogeneous
#print axioms numbers_are_dimensionless
#print axioms pow_scales_exponents
#print axioms fitted_power_of_dimensional_is_ill_formed
