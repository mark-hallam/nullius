"""Physics pack 3: energy levels of one-electron atoms (quantum mechanics).

Data: NIST Atomic Spectra Database levels of hydrogen (66 levels, n <= 12; train)
and He+ (148 levels, n <= 20; held out: twice the charge, four times the
nuclear mass). Binding energy = level - ionisation limit. 1e-4 model floor:
non-relativistic theory omits fine structure and QED, at most ~7e-5 of the
binding energy for Z <= 2.
Simulation: the radial Schrodinger equation solved numerically (finite
differences + Richardson extrapolation) for hydrogen, positronium, muonic
hydrogen, Li2+ and Ne9+: mass ratios and charges no dataset here contains.
"""
import csv
import io
import os
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import constants as sc
from scipy.linalg import eigh_tridiagonal

from ..engine import Check, Pack, Sym

# NIST ASD data are Standard Reference Data, so they are downloaded from NIST on first use
# rather than redistributed in this repository.
NIST_URL = ("https://physics.nist.gov/cgi-bin/ASD/energy1.pl?de=0&spectrum={spectrum}&submit=Retrieve+Data"
            "&units=0&format=2&output=0&page_size=15&multiplet_ordered=0&conf_out=on&term_out=on&level_out=on"
            "&unc_out=1&j_out=on&lande_out=on&perc_out=on&biblio=on&temp=")
SPECIES = [("H I", "H+I", 1), ("He II", "He+II", 2)]
L_LETTERS = "spdfghiklmnoqrtuvwxyz"  # spectroscopic notation (no j)
FIELDS = ["species", "Z", "config", "n", "l", "J", "level_cm1", "unc_cm1", "limit_cm1", "limit_unc_cm1"]
QE, EPS0, H, HBAR, C = sc.e, sc.epsilon_0, sc.h, sc.hbar, sc.c
M_E, M_P, M_MU = sc.m_e, sc.m_p, sc.physical_constants["muon mass"][0]
M_ALPHA = sc.physical_constants["alpha particle mass"][0]
U = sc.physical_constants["atomic mass constant"][0]
M_LI7 = 7.0160034366 * U - 3 * M_E   # nuclear masses from atomic masses (AME2020)
M_NE20 = 19.9924401762 * U - 10 * M_E
NUCLEUS = {"H I": M_P, "He II": M_ALPHA}


def data_path() -> Path:
    bundled = Path(__file__).parent / "data" / "hydrogenic_levels.csv"
    if bundled.exists():
        return bundled
    return Path(os.environ.get("NULLIUS_DATA", Path.home() / ".cache" / "nullius" / "data")) / "hydrogenic_levels.csv"


def parse_nist_levels(text: str):
    """NIST ASD energy-level CSV (format=2, cells like ="2p") -> (levels, (limit, limit_uncertainty))."""
    rows, limit = [], None
    for rec in csv.DictReader(io.StringIO(text)):
        cell = {k: (v or "").strip().lstrip("=").strip('"') for k, v in rec.items()}
        if cell.get("Term") == "Limit":
            limit = (cell["Level (cm-1)"], cell.get("Uncertainty (cm-1)") or "0")
            continue
        m = re.fullmatch(r"(\d+)([a-z])", cell.get("Configuration", ""))
        if not m or m.group(2) not in L_LETTERS or not cell.get("Level (cm-1)"):
            continue  # skips n-centroid rows such as "2" (unresolved averages)
        rows.append(dict(config=cell["Configuration"], n=m.group(1), l=L_LETTERS.index(m.group(2)), J=cell["J"],
                         level_cm1=cell["Level (cm-1)"], unc_cm1=cell.get("Uncertainty (cm-1)") or "0"))
    if limit is None:
        raise ValueError("no ionisation limit in NIST response")
    return rows, limit


def build(texts: dict, dest: Path) -> Path:
    """texts: species -> raw NIST CSV text. Writes the pack's CSV."""
    out = []
    for species, _, Z in SPECIES:
        rows, (lim, lim_unc) = parse_nist_levels(texts[species])
        out += [dict(species=species, Z=Z, **r, limit_cm1=lim, limit_unc_cm1=lim_unc) for r in rows]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    return dest


def fetch(dest: Path | None = None) -> Path:
    """Download hydrogen and He+ levels from the NIST Atomic Spectra Database (one time)."""
    texts = {}
    for species, query, _ in SPECIES:
        req = urllib.request.Request(NIST_URL.format(spectrum=query),
                                     headers={"User-Agent": "nullius/0.1 (+https://github.com/mark-hallam/nullius)"})
        with urllib.request.urlopen(req, timeout=120) as r:
            texts[species] = r.read().decode("utf-8", "replace")
    return build(texts, dest or data_path())


def load():
    path = data_path()
    if not path.exists():
        fetch(path)
    rows = list(csv.DictReader(open(path)))
    hc = H * C * 100  # J per cm^-1
    lev = np.array([float(r["level_cm1"]) for r in rows])
    lim = np.array([float(r["limit_cm1"]) for r in rows])
    unc = np.hypot([float(r["unc_cm1"]) for r in rows], [float(r["limit_unc_cm1"]) for r in rows])
    return {"X": {"n": np.array([float(r["n"]) for r in rows]), "Z": np.array([float(r["Z"]) for r in rows]),
                  "m": np.full(len(rows), M_E), "M": np.array([NUCLEUS[r["species"]] for r in rows])},
            "y": (lev - lim) * hc, "sy": unc * hc, "sx": {},
            "train": np.array([r["species"] == "H I" for r in rows]),
            "labels": [f"{r['species']} {r['config']} J={r['J']}" for r in rows]}


def _radial(Z, l, k, N, rmax):
    """Lowest k eigenvalues of -u''/2 + (-Z/r + l(l+1)/2r^2) u on (0, rmax), u = 0 at both ends."""
    h = rmax / (N + 1)
    r = h * np.arange(1, N + 1)
    return eigh_tridiagonal(1 / h ** 2 - Z / r + l * (l + 1) / (2 * r ** 2), np.full(N - 1, -0.5 / h ** 2),
                            select="i", select_range=(0, k - 1), eigvals_only=True)


@lru_cache(maxsize=None)
def eigen_energies(Z, l, k, N=40000):
    """k lowest levels with angular momentum l, in units of mu e^4 / ((4 pi eps0)^2 hbar^2).
    Computed numerically (the closed form is never used); Richardson-extrapolated in h^2."""
    nmax = l + k
    rmax = (2 * nmax ** 2 + 40 * nmax) / Z
    coarse, fine = _radial(Z, l, k, N, rmax), _radial(Z, l, k, 2 * N + 1, rmax)
    return tuple((4 * fine - coarse) / 3)


# (system, Z, orbiting mass, nuclear mass, [(l, number of levels)])
CASES = [("hydrogen", 1, M_E, M_P, [(0, 3), (1, 2)]), ("positronium", 1, M_E, M_E, [(0, 2)]),
         ("muonic hydrogen", 1, M_MU, M_P, [(0, 2)]), ("Li2+", 3, M_E, M_LI7, [(0, 2), (1, 1)]),
         ("Ne9+", 10, M_E, M_NE20, [(0, 1)])]


@lru_cache(maxsize=None)
def references():
    out = []
    for name, Z, m, M, sets in CASES:
        mu = m * M / (m + M)
        Eh = mu * QE ** 4 / ((4 * np.pi * EPS0) ** 2 * HBAR ** 2)
        for l, k in sets:
            for i, eps in enumerate(eigen_energies(Z, l, k)):
                out.append((name, Z, m, M, l + 1 + i, l, eps * Eh))
    return tuple(out)


def simulate(predict):
    name, Z, m, M, n, l, E = zip(*references())
    pred, sig = predict({"n": np.array(n, float), "Z": np.array(Z, float), "m": np.array(m), "M": np.array(M)})
    return [Check(f"{name[i]} n={n[i]} l={l[i]}", float(pred[i]), float(E[i]), tol=1e-6, sigma_pred=float(sig[i]),
                  note=f"Z={Z[i]}, m/M={m[i] / M[i]:.3g}") for i in range(len(E))]


PACK = Pack(
    name="hydrogen",
    title="Energy levels of one-electron atoms (quantum)",
    question="Find a law for E, the energy of a bound level of a one-electron atom (nuclear charge Z, "
             "principal quantum number n, orbiting particle mass m, nuclear mass M), relative to ionisation.",
    target=Sym("E", "kg*m**2/s**2", "binding energy of the level (negative), J"),
    inputs=[Sym("n", "1", "principal quantum number"), Sym("Z", "1", "nuclear charge number"),
            Sym("m", "kg", "mass of the orbiting particle"), Sym("M", "kg", "mass of the nucleus")],
    constants=[Sym("e", "A*s", "elementary charge", QE), Sym("eps0", "A**2*s**4/(kg*m**3)", "vacuum permittivity", EPS0),
               Sym("h", "kg*m**2/s", "Planck constant", H), Sym("hbar", "kg*m**2/s", "reduced Planck constant", HBAR)],
    load=load, simulate=simulate, floor=1e-4,
    reference="-(m*M/(m+M))*Z**2*e**4/(8*eps0**2*h**2*n**2)",
    data_note="NIST ASD: 66 hydrogen levels (train), 148 He+ levels (held out); 1e-4 floor for fine structure and QED.",
    sim_note="Numerical radial Schrodinger equation for hydrogen, positronium, muonic hydrogen, Li2+, Ne9+; tolerance 1e-6.",
)
