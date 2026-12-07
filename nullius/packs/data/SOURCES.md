# Data sources (retrieved 2026-12-07)

| Data | Source | Notes |
|---|---|---|
| `kepler_orbits.csv` | NASA NSSDC fact sheets: [planetary](https://nssdc.gsfc.nasa.gov/planetary/factsheet/), [Sun](https://nssdc.gsfc.nasa.gov/planetary/factsheet/sunfact.html), [Jovian satellites](https://nssdc.gsfc.nasa.gov/planetary/factsheet/joviansatfact.html), [Saturnian satellites](https://nssdc.gsfc.nasa.gov/planetary/factsheet/saturniansatfact.html) | US government work. 9 Sun-orbiting bodies (the Moon is excluded: it orbits Earth), the 4 Galilean moons and the 8 major Saturnian moons as listed. Sigma = rounding of the last published digit (unit/√12). |
| `firas_monopole.csv` | [COBE/FIRAS CMB monopole spectrum](https://lambda.gsfc.nasa.gov/data/cobe/firas/monopole_spec/firas_monopole_spec_v1.txt), Fixsen et al. 1996, ApJ 473, 576 | NASA LAMBDA archive, unmodified columns. Column 2 equals a 2.725015 K blackbody plus column 3, to rounding. |
| `metals_transport.csv` | `pymatgen/core/periodic_table.json` from the pymatgen 2025.1.9 wheel (MIT licence; values from WebElements) | Metals by standard periodic-table classification, fixed before any fitting; Hg excluded (liquid), Tc, Pm and short-lived actinides excluded (estimated values). |
| hydrogen and He+ levels | [NIST Atomic Spectra Database](https://physics.nist.gov/PhysRefData/ASD/levels_form.html) (H I, He II) | NIST Standard Reference Data: **not redistributed here**. The hydrogen pack downloads them from NIST on first use into `~/.cache/nullius/data` (override with `NULLIUS_DATA`). |

Physical constants: CODATA 2018 / SI 2019 exact values; masses and other measured constants from `scipy.constants` (CODATA 2022).
