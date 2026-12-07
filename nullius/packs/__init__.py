from . import blackbody, hydrogen, kepler, metals_lattice, metals_magnetic, wiedemann_franz

PACKS = {p.name: p for p in (kepler.PACK, blackbody.PACK, hydrogen.PACK, wiedemann_franz.PACK, metals_lattice.PACK,
                             metals_magnetic.PACK)}
