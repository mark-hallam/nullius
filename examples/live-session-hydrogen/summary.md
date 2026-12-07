# Energy levels of one-electron atoms (quantum)

| id | candidate | formal (Lean) | data | simulation | verdict |
|---|---|---|---|---|---|
| R1.1 | Bohr, fixed nucleus `-m*Z**2*e**4/(8*eps0**2*h**2*n**2)` | PASS | FAIL chi2/dof=10.1 | FAIL 0/13 | killed by data |
| R1.2 | Bohr with reduced mass `-(m*M/(m+M))*Z**2*e**4/(8*eps0**2*h**2*n**2)` | PASS | PASS chi2/dof=0.0177 | PASS 13/13 | SURVIVES |
| R1.3 | Empirical Rydberg with Z squared `-R*Z**2/n**2` (R=2.17869e-18±2.7e-23) | PASS | FAIL chi2/dof=17.1 | FAIL 5/13 | killed by data |
| R1.4 | Screened nuclear charge `-(m*M/(m+M))*(Z-s)**2*e**4/(8*eps0**2*h**2*n**2)` (s=-2.0974e-06±6.2e-06) | PASS | PASS chi2/dof=0.0206 | PASS 13/13 | SURVIVES |
| R2.1 | Rydberg scaled by the nuclear mass ratio `-R*Z**2*M/((m+M)*n**2)` (R=2.17988e-18±2.7e-23) | PASS | PASS chi2/dof=0.0178 | FAIL 11/13 | killed by simulation |
| R2.2 | Reduced-mass Bohr with a relativistic-style correction `-(m*M/(m+M))*Z**2*e**4/(8*eps0**2*h**2*n**2)*(1 + c*Z**2/n)` (c=1.8917e-05±5.2e-05) | PASS | PASS chi2/dof=0.00971 | PASS 13/13 | SURVIVES |
| R2.3 | First-order reduced mass `-m*(1-m/M)*Z**2*e**4/(8*eps0**2*h**2*n**2)` | PASS | PASS chi2/dof=0.0178 | FAIL 9/13 | killed by simulation |
| R2.4 | Reduced-mass Bohr written with hbar `-(m*M/(m+M))*Z**2*e**4/(32*pi**2*eps0**2*hbar**2*n**2)` | PASS | PASS chi2/dof=0.0177 | PASS 13/13 | SURVIVES |

Best survivor (lowest BIC, penalises fitted constants): R1.2 Bohr with reduced mass
