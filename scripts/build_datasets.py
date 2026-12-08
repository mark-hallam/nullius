"""Rebuild the packaged CSV datasets from the raw public sources.

Usage:
  python scripts/build_datasets.py RAW_DIR

RAW_DIR must contain (downloaded unmodified, see nullius/packs/data/SOURCES.md):
  nasa/planetary_index.html     https://nssdc.gsfc.nasa.gov/planetary/factsheet/
  nasa/sunfact.html             https://nssdc.gsfc.nasa.gov/planetary/factsheet/sunfact.html
  nasa/joviansatfact.html       https://nssdc.gsfc.nasa.gov/planetary/factsheet/joviansatfact.html
  nasa/saturniansatfact.html    https://nssdc.gsfc.nasa.gov/planetary/factsheet/saturniansatfact.html
  firas/firas_monopole_spec_v1.txt
      https://lambda.gsfc.nasa.gov/data/cobe/firas/monopole_spec/firas_monopole_spec_v1.txt
  pymatgen_periodic_table.json  pymatgen 2025.1.9 wheel: pymatgen/core/periodic_table.json
  nist/h1.csv, nist/he2.csv     NIST ASD energy levels, H I and He II (optional: the pack downloads them itself)
"""
import csv
import html
import json
import math
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "nullius" / "packs" / "data"


def table_rows(path):
    text = Path(path).read_text(encoding="latin-1")
    text = re.sub(r"(?is)<(script|style).*?</\1>", "", text)
    rows = []
    for tr in re.findall(r"(?is)<tr.*?>(.*?)</tr>", text):
        cells = [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c))).strip()
                 for c in re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", tr)]
        if any(cells):
            rows.append(cells)
    return rows


def num_and_sigma(s):
    """Parse a published number; sigma = std of rounding to its last digit (unit/sqrt 12)."""
    s = s.replace(",", "").replace("*", "").strip()
    m = re.fullmatch(r"-?\d+(\.(\d*))?", s)
    if not m:
        raise ValueError(f"not a number: {s!r}")
    decimals = len(m.group(2)) if m.group(2) is not None else 0
    return float(s), 10.0 ** (-decimals) / math.sqrt(12)


def kepler(raw):
    rows = table_rows(raw / "nasa/planetary_index.html")
    header = next(r for r in rows if len(r) > 1 and r[1] == "MERCURY")
    get = {r[0].split(" (")[0]: r for r in rows if r and r[0]}
    sun = {r[0].split(" (")[0]: r for r in table_rows(raw / "nasa/sunfact.html") if r}
    M_sun, sM_sun = num_and_sigma(sun["Mass"][1])
    out = []
    for j, body in enumerate(header[1:], start=1):
        if body == "MOON":  # orbits Earth, not the Sun
            continue
        m, sm = num_and_sigma(get["Mass"][j])
        a, sa = num_and_sigma(get["Distance from Sun"][j])
        T, sT = num_and_sigma(get["Orbital Period"][j])
        e, _ = num_and_sigma(get["Orbital Eccentricity"][j])
        out.append(dict(body=body.title(), primary="Sun", a_m=a * 1e9, sigma_a_m=sa * 1e9,
                        M_kg=M_sun * 1e24, sigma_M_kg=sM_sun * 1e24, m_kg=m * 1e24,
                        sigma_m_kg=sm * 1e24, e=e, T_s=T * 86400, sigma_T_s=sT * 86400))
    planets = {o["body"]: o for o in out}
    for fname, primary, section in [("joviansatfact.html", "Jupiter", "Galilean Satellites"),
                                    ("saturniansatfact.html", "Saturn", "Major Satellites")]:
        rows = table_rows(raw / "nasa" / fname)
        masses, orbits, where = {}, {}, None
        for r in rows:
            if r[0] in ("Galilean Satellites", "Major Satellites"):
                where = "first" if where is None else "second"
                continue
            if r[0] == "Lesser Satellites":
                where = where + "-done" if where else where
                continue
            if where == "first" and len(r) >= 2:
                masses[r[0].split(" (")[0]] = r[1]
            elif where == "second" and len(r) >= 7:
                orbits[r[0].split(" (")[0]] = r
        P = planets[primary]
        for name, r in orbits.items():
            m, sm = num_and_sigma(masses[name])
            a, sa = num_and_sigma(r[1])
            T, sT = num_and_sigma(r[3])
            e, _ = num_and_sigma(r[6])
            out.append(dict(body=name, primary=primary, a_m=a * 1e6, sigma_a_m=sa * 1e6,
                            M_kg=P["m_kg"], sigma_M_kg=P["sigma_m_kg"], m_kg=m * 1e20,
                            sigma_m_kg=sm * 1e20, e=e, T_s=T * 86400, sigma_T_s=sT * 86400))
    write(OUT / "kepler_orbits.csv", out)


def firas(raw):
    out = []
    for line in (raw / "firas/firas_monopole_spec_v1.txt").read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            f, I, res, sig, gal = line.split()
            out.append(dict(freq_cm1=f, intensity_MJy_sr=I, residual_kJy_sr=res,
                            sigma_kJy_sr=sig, galaxy_kJy_sr=gal))
    write(OUT / "firas_monopole.csv", out)


# Metals by standard periodic-table classification, fixed before looking at any fit.
METALS = ("Li Na K Rb Cs Be Mg Ca Sr Ba "
          "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au "
          "Al Ga In Sn Tl Pb Bi "
          "La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Th U").split()
# Excluded a priori: Hg (liquid at 300 K); Tc, Pm and short-lived actinides (no stable
# isotopes, tabulated values are largely estimates).


def metals(raw):
    data = json.loads((raw / "pymatgen_periodic_table.json").read_text())
    out = []
    for el in METALS:
        rho_s, k_s = data[el].get("Electrical resistivity"), data[el].get("Thermal conductivity")
        if not rho_s or not k_s or "no data" in (rho_s + k_s).lower():
            continue
        m = re.match(r"\s*([\d.]+)\s*10<sup>(-?\d+)</sup>", rho_s)
        k = re.match(r"\s*([\d.]+)", k_s)
        if not (m and k):
            continue
        rho = float(m.group(1)) * 10.0 ** int(m.group(2))
        out.append(dict(element=el, resistivity_ohm_m=f"{rho:.4g}", thermal_conductivity_W_mK=k.group(1)))
    write(OUT / "metals_transport.csv", out)


def _num(text, pattern=r"\s*([\d.]+)"):
    m = re.match(pattern, str(text or ""))
    return float(m.group(1)) if m else None


def metals_lattice(raw):
    """Metals with lattice properties: every metal in METALS that has all seven quantities tabulated."""
    data = json.loads((raw / "pymatgen_periodic_table.json").read_text())
    out = []
    for el in METALS:
        d = data[el]
        m = re.match(r"\s*([\d.]+)\s*10<sup>(-?\d+)</sup>", str(d.get("Electrical resistivity") or ""))
        a = re.match(r"\s*([\d.]+)\s*x10<sup>-6</sup>", str(d.get("Coefficient of linear thermal expansion") or ""))
        vals = dict(resistivity_ohm_m=float(m.group(1)) * 10.0 ** int(m.group(2)) if m else None,
                    thermal_conductivity_W_mK=_num(d.get("Thermal conductivity")),
                    atomic_mass_u=float(d["Atomic mass"]) if d.get("Atomic mass") else None,
                    molar_volume_cm3=_num(d.get("Molar volume")),
                    sound_velocity_m_s=_num(d.get("Velocity of sound")),
                    melting_point_K=_num(d.get("Melting point")),
                    expansion_1e6_per_K=float(a.group(1)) if a else None)
        if any(v is None for v in vals.values()):
            continue
        out.append(dict(element=el, **{k: f"{v:.6g}" for k, v in vals.items()}))
    write(OUT / "metals_lattice.csv", out)


def lorenz_spb(_raw=None):
    """Exact Lorenz number against Seebeck coefficient for a parabolic band with acoustic-phonon scattering:
    80 points equally spaced in S, from Fermi-Dirac integrals in 40-digit arithmetic. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import lorenz_seebeck as ls
    out = []
    for i in range(80):
        S = mp.mpf(2 + i * (1200 - 2) / 79) * mp.mpf("1e-6")          # V/K
        eta = ls.eta_of(S / mp.mpf(ls.K_E))
        s, ell = ls.exact(eta)
        out.append(dict(eta=mp.nstr(eta, 17), S_V_per_K=mp.nstr(s * mp.mpf(ls.K_E), 17),
                        L_W_Ohm_per_K2=mp.nstr(ell * mp.mpf(ls.K_E) ** 2, 17)))
    write(OUT / "lorenz_spb.csv", out)


def weighted_mobility_spb(_raw=None):
    """Exact weighted mobility for a parabolic band with acoustic-phonon scattering: 80 points equally spaced
    in S, conductivity and temperature cycled over fixed values. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import lorenz_seebeck as ls, weighted_mobility as wm
    out = []
    for i in range(80):
        S = mp.mpf(2 + i * (1200 - 2) / 79) * mp.mpf("1e-6")
        sigma, T = (1e4, 3e4, 1e5, 3e5, 1e6)[i % 5], (300.0, 500.0, 800.0, 1000.0)[i % 4]
        s, g = wm.g_exact(ls.eta_of(S / mp.mpf(ls.K_E)))
        out.append(dict(S_V_per_K=mp.nstr(s * mp.mpf(ls.K_E), 17), sigma_S_per_m=repr(sigma), T_K=repr(T),
                        mu_w_m2_per_Vs=mp.nstr(mp.mpf(wm.prefactor(sigma, T)) * g, 17)))
    write(OUT / "weighted_mobility_spb.csv", out)


def seebeck_mass_spb(_raw=None):
    """Exact Seebeck effective mass for a parabolic band with acoustic-phonon scattering (Hall factor included):
    80 points equally spaced in S, Hall density and temperature cycled over fixed values. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import lorenz_seebeck as ls, seebeck_mass as sm
    out = []
    for i in range(80):
        S = mp.mpf(2 + i * (1200 - 2) / 79) * mp.mpf("1e-6")
        n_hall, T = (1e24, 1e25, 1e26, 1e27)[i % 4], (300.0, 500.0, 800.0)[i % 3]
        s, q = sm.q_exact(ls.eta_of(S / mp.mpf(ls.K_E)))
        out.append(dict(S_V_per_K=mp.nstr(s * mp.mpf(ls.K_E), 17), n_H_per_m3=repr(n_hall), T_K=repr(T),
                        m_S_kg=mp.nstr(mp.mpf(sm.prefactor(n_hall, T)) * q, 17)))
    write(OUT / "seebeck_mass_spb.csv", out)


def hall_factor_spb(_raw=None):
    """Exact Hall factor against Seebeck coefficient for a parabolic band with acoustic-phonon scattering:
    80 points equally spaced in S. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import hall_factor as hf, lorenz_seebeck as ls
    out = []
    for i in range(80):
        S = mp.mpf(2 + i * (1200 - 2) / 79) * mp.mpf("1e-6")
        s, r = hf.r_exact(ls.eta_of(S / mp.mpf(ls.K_E)))
        out.append(dict(S_V_per_K=mp.nstr(s * mp.mpf(ls.K_E), 17), r_H=mp.nstr(r, 17)))
    write(OUT / "hall_factor_spb.csv", out)


def pisarenko_spb(_raw=None):
    """Exact Seebeck coefficient against carrier density for a parabolic band with acoustic-phonon scattering:
    80 points, n/N_c from 1e-3 to 1e3 on a logarithmic grid. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import lorenz_seebeck as ls, pisarenko as pk
    out = []
    for i in range(80):
        p = mp.mpf(10) ** (mp.mpf(-3) + mp.mpf(6) * i / 79)
        nc = (2.5e24, 2.5e25, 1.0e26, 5.0e25)[i % 4]
        s, _ = pk.sp_exact(pk.eta_of_p(p))
        out.append(dict(p=mp.nstr(p, 17), n=mp.nstr(p * mp.mpf(nc), 17), N_c=repr(nc), S=mp.nstr(s * mp.mpf(ls.K_E), 17)))
    write(OUT / "pisarenko_spb.csv", out)


def lorenz_scattering_spb(_raw=None):
    """Exact Lorenz number against Seebeck coefficient for tau ~ E^(lam - 1/2), lam = 1 and 2: 80 points each,
    equally spaced in S. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import lorenz_scattering as lsc, lorenz_seebeck as ls
    for lam in (1, 2):
        out = []
        for i in range(80):
            S = mp.mpf(2 + i * (1200 - 2) / 79) * mp.mpf("1e-6")
            s, ell = lsc.exact_lam(lsc.eta_of(S / mp.mpf(ls.K_E), lam), lam)
            out.append(dict(S=mp.nstr(s * mp.mpf(ls.K_E), 17), L=mp.nstr(ell * mp.mpf(ls.K_E) ** 2, 17)))
        write(OUT / f"lorenz_lam{lam}_spb.csv", out)


def einstein_relation(_raw=None):
    """Exact diffusion-coefficient-over-mobility ratio for a parabolic band: 80 points, n/N_c from 1e-3 to 1e3 on a
    logarithmic grid, N_c and temperature cycled over fixed values. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import einstein_relation as er, lorenz_seebeck as ls
    out = []
    for i in range(80):
        u = mp.mpf(10) ** (mp.mpf(-3) + mp.mpf(6) * i / 79)
        nc, T = (2.5e24, 2.5e25, 1.0e26, 5.0e25)[i % 4], (300.0, 77.0, 500.0)[i % 3]
        _, R = er.ur_exact(er.eta_of_u(u))
        out.append(dict(u=mp.nstr(u, 17), n=mp.nstr(u * mp.mpf(nc), 17), N_c=repr(nc), T=repr(T),
                        D_mu=mp.nstr(R * mp.mpf(ls.KB) * mp.mpf(T) / mp.mpf(ls.QE), 17)))
    write(OUT / "einstein_relation.csv", out)


def bloch_gruneisen(_raw=None):
    """Exact Bloch-Gruneisen resistivity: 80 points, T/Theta from 0.02 to 5 on a logarithmic grid, Theta and the
    coefficient A cycled over fixed values. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import bloch_gruneisen as bg
    out = []
    for i in range(80):
        t = mp.mpf("0.02") * (mp.mpf(250)) ** (mp.mpf(i) / 79)
        theta, A = (100.0, 300.0, 450.0)[i % 3], (1e-8, 1e-7, 5e-7, 2e-6)[i % 4]
        out.append(dict(t=mp.nstr(t, 17), T=mp.nstr(t * mp.mpf(theta), 17), Theta=repr(theta), A=repr(A),
                        rho=mp.nstr(mp.mpf(A) * t ** 5 * bg.j5(1 / t), 17)))
    write(OUT / "bloch_gruneisen.csv", out)


def bcs_gap(_raw=None):
    """Exact BCS gap: 80 points, Delta/(k_B T) from 0.15 to 35 on a logarithmic grid (T/T_c from 0.997 down to 0.05),
    T_c cycled over four elemental superconductors. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import bcs_gap as bg
    out = []
    for i in range(80):
        z = mp.mpf("0.15") * (mp.mpf(35) / mp.mpf("0.15")) ** (mp.mpf(i) / 79)
        t, d = bg.point(z)
        tc = (1.18, 3.72, 7.2, 9.25)[i % 4]
        out.append(dict(t=mp.nstr(t, 17), T=mp.nstr(t * mp.mpf(tc), 17), T_c=repr(tc),
                        Delta=mp.nstr(d * mp.pi * mp.exp(-mp.euler) * mp.mpf(bg.KB) * mp.mpf(tc), 17)))
    write(OUT / "bcs_gap.csv", out)


def bcs_critical_field(_raw=None):
    """Exact BCS thermodynamic critical field: 80 points, Delta/(k_B T) from 0.15 to 35 on a logarithmic grid
    (T/T_c from 0.997 down to 0.05), T_c and H_c(0) cycled over fixed values. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import bcs_critical_field as cf
    out = []
    for i in range(80):
        z = mp.mpf("0.15") * (mp.mpf(35) / mp.mpf("0.15")) ** (mp.mpf(i) / 79)
        t, h = cf.point(z)
        tc, h0 = (1.18, 3.72, 7.2, 9.25)[i % 4], (7.9e3, 2.46e4, 6.39e4)[i % 3]
        out.append(dict(t=mp.nstr(t, 17), T=mp.nstr(t * mp.mpf(tc), 17), T_c=repr(tc), H_c0=repr(h0),
                        H_c=mp.nstr(h * mp.mpf(h0), 17)))
    write(OUT / "bcs_critical_field.csv", out)


def zt_seebeck(_raw=None):
    """Exact figure of merit zT(S, B): 80 points, reduced chemical potential from -5 to 30 (S from about 600 down
    to 5 uV/K), the quality factor B cycled over six values. No raw source: theory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import mpmath as mp
    from nullius.packs import zt_seebeck as zs
    out = []
    for i in range(80):
        eta, b = mp.mpf(-5) + mp.mpf(35) * i / 79, zs.BS[i % len(zs.BS)]
        s, z = zs.zt_exact(eta, b)
        out.append(dict(eta=mp.nstr(eta, 17), S=mp.nstr(s * mp.mpf(zs.KB) / mp.mpf(zs.QE), 17), B=repr(b), zT=mp.nstr(z, 17)))
    write(OUT / "zt_seebeck.csv", out)


def hydrogenic(raw):
    """NIST ASD levels are not redistributed: this writes them to the user data cache
    (the hydrogen pack downloads them itself on first use if they are missing)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from nullius.packs import hydrogen
    texts = {sp: (raw / f).read_text() for sp, f in [("H I", "nist/h1.csv"), ("He II", "nist/he2.csv")]}
    print("wrote", hydrogen.build(texts, hydrogen.data_path()))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows):3d} rows -> {path}")


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    kepler(raw)
    firas(raw)
    metals(raw)
    metals_lattice(raw)
    hydrogenic(raw)
