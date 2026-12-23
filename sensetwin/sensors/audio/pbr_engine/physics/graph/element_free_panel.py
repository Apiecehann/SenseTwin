"""Free rectangular plate field, port traces and acoustic aperture."""

import numpy as np

from ..faces import ON_AXIS
from ..modal.free_panel import basis
from ..radiation import PlateAperture
from . import element_numeric as en
from .inertia import mass_inertia
from .model import ComponentModel
from .plate_rigid import with_rigid_body


def uses_free_field(spec):
    return (spec.vector_traction, spec.boundary, spec.profile,
            spec.max_modes) == (True, "free", None, None)


def _aperture(spec, field, mass):
    rows = [(i, 0, hz, mass) for i, hz in enumerate(field.hz)]
    cache = None

    def shape(points, index, _):
        nonlocal cache
        if cache is None or cache[0] is not points:
            values = field.sample(points).T
            values.setflags(write=False)
            cache = (points, values)
        return cache[1][index]

    return PlateAperture(field.dims, rows, shape,
                         receiver=spec.face_receiver or ON_AXIS,
                         position=spec.face_position, normal=spec.face_normal)


def component(spec, mat, dims, mass):
    field = basis(mat, dims, mass, spec.ports)
    n = len(field.hz)
    maps = {p.id: field.port(p)[:, None] / np.sqrt(mass) for p in spec.ports}
    base = ComponentModel(
        element_id=spec.id,
        kind="plate",
        M=np.eye(n),
        K=en.stiffness(field.hz),
        damping_eta=en.damping(mat, field.hz),
        port_maps=maps,
        radiation_resistance=np.zeros(n),
        labels=tuple(f"plate_free_{i}" for i in range(n)),
        material=mat,
        total_mass_kg=mass,
        aperture=_aperture(spec, field, mass),
        faces=(None,) * n,
        modal_inertia=(mass_inertia(mass),) * n,
    )
    return with_rigid_body(spec, base, dims, spec.rigid_mass_kg or mass,
                           spec.face_receiver or ON_AXIS, None,
                           vector_traction=True)
