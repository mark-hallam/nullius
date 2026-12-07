from . import (blackbody, hall_factor, hydrogen, kepler, lorenz_seebeck, metals_lattice, metals_magnetic,
               seebeck_mass, weighted_mobility, wiedemann_franz)

PACKS = {p.name: p for p in (kepler.PACK, blackbody.PACK, hydrogen.PACK, wiedemann_franz.PACK, metals_lattice.PACK,
                             metals_magnetic.PACK, lorenz_seebeck.PACK, weighted_mobility.PACK, seebeck_mass.PACK,
                             hall_factor.PACK)}
