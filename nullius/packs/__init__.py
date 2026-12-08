from . import (bcs_critical_field, bcs_gap, blackbody, bloch_gruneisen, einstein_relation, hall_factor, hydrogen, kepler, lorenz_scattering, lorenz_seebeck, metals_lattice, metals_magnetic,
               pisarenko, seebeck_mass, weighted_mobility, wiedemann_franz, zt_seebeck)

PACKS = {p.name: p for p in (kepler.PACK, blackbody.PACK, hydrogen.PACK, wiedemann_franz.PACK, metals_lattice.PACK,
                             metals_magnetic.PACK, lorenz_seebeck.PACK, weighted_mobility.PACK, seebeck_mass.PACK,
                             hall_factor.PACK, pisarenko.PACK,
                             lorenz_scattering.POLAR, lorenz_scattering.IMPURITY, einstein_relation.PACK, bloch_gruneisen.PACK, bcs_gap.PACK, bcs_critical_field.PACK, zt_seebeck.PACK)}
