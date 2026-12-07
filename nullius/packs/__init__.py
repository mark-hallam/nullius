from . import blackbody, hydrogen, kepler, wiedemann_franz

PACKS = {p.name: p for p in (kepler.PACK, blackbody.PACK, hydrogen.PACK, wiedemann_franz.PACK)}
