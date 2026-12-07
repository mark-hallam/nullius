# Lean checks of the old and the new formulas

Every formula below was sent to the Lean 4 kernel as a statement of dimensional homogeneity. Each verdict is a theorem; the certificate files are in [`lean/`](lean/) and re-check with `lean <file>`.
A formula published with bare numbers and stated units ("S in µV/K") is checked twice: as printed, where the kernel refutes it because the numbers hide units, and with each number given its unit, which is how it is meant. Regenerate with `python scripts/compare_findings.py`.

| Finding | Formula | Lean verdict | Certificate |
|---|---|---|---|
| Lorenz number from the Seebeck coefficient | old: Kim et al. 2015 | proved homogeneous | [`lorenz-old1.lean`](lean/lorenz-old1.lean) |
| | old, exactly as printed: `1.5e-8 + 1e-8*exp(-S/116e-6)` | proved NOT homogeneous: exp() of a dimensional quantity [kg m^2 s^-3 A^-1 K^-1] | [`lorenz-old1-as-printed.lean`](lean/lorenz-old1-as-printed.lean) |
| Lorenz number from the Seebeck coefficient | new: Nullius 2026 | proved homogeneous | [`lorenz-new1.lean`](lean/lorenz-new1.lean) |
| Weighted mobility | old: Snyder et al. 2020 | proved homogeneous | [`weighted-mobility-old1.lean`](lean/weighted-mobility-old1.lean) |
| Weighted mobility | new: Nullius 2026 | proved homogeneous | [`weighted-mobility-new1.lean`](lean/weighted-mobility-new1.lean) |
| Hall factor | old: Lim et al. 2022 | proved homogeneous | [`hall-factor-old1.lean`](lean/hall-factor-old1.lean) |
| | old, exactly as printed: `1.17 - 0.216/(1 + exp((S - 101e-6)/67.1e-6))` | proved NOT homogeneous: adds [dimensionless] to [kg m^2 s^-3 A^-1 K^-1] (term 10000000*S/671) | [`hall-factor-old1-as-printed.lean`](lean/hall-factor-old1-as-printed.lean) |
| Hall factor | old: r_H = 1 | proved homogeneous | [`hall-factor-old2.lean`](lean/hall-factor-old2.lean) |
| Hall factor | old: r_H = 3π/8 | proved homogeneous | [`hall-factor-old3.lean`](lean/hall-factor-old3.lean) |
| Hall factor | new: Nullius 2026, short | proved homogeneous | [`hall-factor-new1.lean`](lean/hall-factor-new1.lean) |
| Hall factor | new: Nullius 2026, precise | proved homogeneous | [`hall-factor-new2.lean`](lean/hall-factor-new2.lean) |
| Seebeck effective mass | old: Snyder et al. 2022 | proved homogeneous | [`seebeck-mass-old1.lean`](lean/seebeck-mass-old1.lean) |
| Seebeck effective mass | new: Nullius 2026 (campaign) | proved homogeneous | [`seebeck-mass-new1.lean`](lean/seebeck-mass-new1.lean) |
| Seebeck effective mass | new: Nullius 2026, short | proved homogeneous | [`seebeck-mass-new2.lean`](lean/seebeck-mass-new2.lean) |
| Seebeck coefficient from carrier density (Pisarenko relation) | old: Pisarenko's formula | proved homogeneous | [`pisarenko-old1.lean`](lean/pisarenko-old1.lean) |
| Seebeck coefficient from carrier density (Pisarenko relation) | old: degenerate (Mott) formula | proved homogeneous | [`pisarenko-old2.lean`](lean/pisarenko-old2.lean) |
| Seebeck coefficient from carrier density (Pisarenko relation) | new: Nullius 2026 | proved homogeneous | [`pisarenko-new1.lean`](lean/pisarenko-new1.lean) |
| Lorenz number, polar-optical-like scattering | old: Kim et al. 2015 (acoustic formula) | proved homogeneous | [`lorenz-lam1-old1.lean`](lean/lorenz-lam1-old1.lean) |
| | old, exactly as printed: `1.5e-8 + 1e-8*exp(-S/116e-6)` | proved NOT homogeneous: exp() of a dimensional quantity [kg m^2 s^-3 A^-1 K^-1] | [`lorenz-lam1-old1-as-printed.lean`](lean/lorenz-lam1-old1-as-printed.lean) |
| Lorenz number, polar-optical-like scattering | new: Nullius 2026 | proved homogeneous | [`lorenz-lam1-new1.lean`](lean/lorenz-lam1-new1.lean) |
| Lorenz number, ionised-impurity scattering | old: Kim et al. 2015 (acoustic formula) | proved homogeneous | [`lorenz-lam2-old1.lean`](lean/lorenz-lam2-old1.lean) |
| | old, exactly as printed: `1.5e-8 + 1e-8*exp(-S/116e-6)` | proved NOT homogeneous: exp() of a dimensional quantity [kg m^2 s^-3 A^-1 K^-1] | [`lorenz-lam2-old1-as-printed.lean`](lean/lorenz-lam2-old1-as-printed.lean) |
| Lorenz number, ionised-impurity scattering | new: Nullius 2026 | proved homogeneous | [`lorenz-lam2-new1.lean`](lean/lorenz-lam2-new1.lean) |
| Einstein relation: diffusion coefficient over mobility | old: classical Einstein relation | proved homogeneous | [`einstein-old1.lean`](lean/einstein-old1.lean) |
| Einstein relation: diffusion coefficient over mobility | old: degenerate limit | proved homogeneous | [`einstein-old2.lean`](lean/einstein-old2.lean) |
| Einstein relation: diffusion coefficient over mobility | new: Nullius 2026 | proved homogeneous | [`einstein-new1.lean`](lean/einstein-new1.lean) |
