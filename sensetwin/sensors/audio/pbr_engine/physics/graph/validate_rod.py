"""Supported vector cylinder geometry and surface points."""

import numpy as np

from .spec import AssemblySpecError


def _require(ok, reason):
    if not ok:
        raise AssemblySpecError("vector rod needs " + reason)


def surface_normal(dims, position):
    """Use the end normal where the end and barrel meet."""
    length, diameter, _ = dims
    x, y, z = position
    r = np.hypot(y, z)
    axial = abs(x) / (length / 2)
    radial = r / (diameter / 2)
    _require(np.isclose(max(axial, radial), 1., atol=0, rtol=1e-9),
             "a point on the cylinder surface")
    if axial >= radial:
        return np.array([np.sign(x), 0., 0.])
    return np.array([0., y / r, z / r])


def _port(dims, port):
    _require(port.kind == "point" and not port.footing, "a point port")
    normal = surface_normal(dims, port.position)
    _require(np.allclose(normal, port.normal, atol=1e-10, rtol=0),
             "an outward surface normal")
    _require(port.area_m2 is None and port.radius_m is None,
             "a point without a patch")
    _require(port.length_m is None, "a point without line extent")


def validate_rod(element):
    length, diameter, second = element.dims_m
    _require(element.rigid_body and element.boundary == "free",
             "free rigid coordinates")
    _require(diameter == second, "equal diameters")
    _require(1 <= length / diameter <= 2, "length/diameter in [1,2]")
    _require(isinstance(element.max_modes, int), "integer mode count")
    _require(2 <= element.max_modes <= 12, "2 to 12 elastic modes")
    _require(tuple(element.face_position) == (0, 0, 0), "centred geometry")
    overrides = (element.profile, element.modal_mass_kg,
                 element.rigid_mass_kg, element.grain_axis)
    _require(all(item is None for item in overrides),
             "homogeneous isotropic material and derived mass")
    for port in element.ports:
        _port(element.dims_m, port)
