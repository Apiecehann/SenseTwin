"""Free solid ball with point traction in the affine Ritz subspace."""

import math

import numpy as np

from ..faces import aperture, sphere
from ..modal.sphere import displacement, surface
from .drive_calibration import aperture_rows
import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en
from .inertia import mass_inertia
from .model import ComponentModel, VectorPortMap
from .spec import AssemblySpecError
from .traction import channel_frame


def _require(ok, message):
    if not ok:
        raise AssemblySpecError(f"vector sphere requires {message}")


def validate_sphere(spec):
    radius = spec.dims_m[0]
    _require(spec.rigid_body and spec.boundary == "free", "free rigid body")
    _require(spec.dims_m == (radius,) * 3, "three equal radii")
    if spec.max_modes is not None:
        _require(spec.max_modes >= 6, "six elastic modes")
    _require(tuple(spec.face_position) == (0, 0, 0), "centred origin")
    overrides = (spec.drive, spec.profile, spec.rigid_mass_kg,
                 spec.modal_mass_kg, spec.grain_axis)
    _require(all(item is None for item in overrides), "homogeneous stock")
    for port in spec.ports:
        _validate_port(port, radius)


def _validate_port(port, radius):
    _require(port.kind == "point" and not port.footing, "point traction")
    _require(port.area_m2 is None and port.radius_m is None,
             "a point without a patch")
    outward = np.asarray(port.position) / radius
    _require(np.allclose(outward, port.normal, rtol=0., atol=1.e-9),
             "radial outward surface points")
    _require(np.isclose(np.linalg.norm(outward), 1., atol=0., rtol=1.e-9),
             "surface points")
    _require(np.linalg.norm(np.cross(port.normal, port.direction)) > 1.e-10,
             "independent tangent direction")


def _maps(spec, masses):
    vectors = {}
    for port in spec.ports:
        frame = channel_frame(port.normal, port.direction)
        unit = surface(port.position, spec.dims_m[0])
        columns = en.vector_map(frame, displacement(unit), masses)
        vectors[port.id] = VectorPortMap(columns, frame)
    scalar = {key: item.columns[:, :1] for key, item in vectors.items()}
    return scalar, vectors


def build_sphere(spec, mat, mass):
    from .element_solid import _damping, _radiation

    validate_sphere(spec)
    _require(not mat.is_liquid and mat.category != "wood", "isotropic solid")
    _require(mat.transverse_modulus_ratio is None, "isotropic stock")
    radius = spec.dims_m[0]
    params = [mat.youngs_pa, mat.poisson, mat.density_kg_m3,
              radius, mat.bulk_modulus_pa, mass]
    omega2, frequencies, masses = en.run(826, params, 36, []).reshape(3, 12)
    scalar, vectors = _maps(spec, masses)
    faces = tuple(sphere(radius, (1, i)) for i in range(12))
    rows = aperture_rows(faces, frequencies, masses)
    resistance = _radiation(frequencies, masses, math.pi * radius**2)
    labels = ("sphere_translation",) * 3 + ("sphere_rotation",) * 3
    return ComponentModel(
        element_id=spec.id, kind=spec.kind, M=np.eye(12), K=np.diag(omega2),
        damping_eta=_damping(mat, frequencies), port_maps=scalar,
        radiation_resistance=resistance, material=mat, total_mass_kg=mass,
        labels=labels + ("spheroidal",) * 5 + ("breathing",),
        aperture=aperture(faces[0], rows), faces=faces,
        modal_inertia=tuple(map(mass_inertia, masses)),
        vector_port_maps=vectors,
    )


def sphere_sampler(element, port, rows, rotation, inertia):
    """Elastic pickup change only. Rigid moment transport is separate."""
    radius = element.dims_m[0]
    anchor = surface(port.position, radius)
    masses = np.array([item.value for item in inertia[6:]])

    def sample(offset):
        point = en.local_point(port.position, rotation, offset)
        unit = surface(point, radius)
        delta = displacement(unit - anchor)[6:]
        return en.elastic(rows[6:], rotation, masses, delta)

    return sample
