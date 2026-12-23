"""Rectangular plate element: Kirchhoff modes and point/area/ring ports."""
from __future__ import annotations

import math

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...core.constants import PI
from ...material.si.catalog import resolve_si_material
from ...material.si.prior import SIMaterialPrior
from ..bodies import BodyGeometrySpec
from ..faces import ON_AXIS, aperture as face_aperture
from ..faces import panel
from ..modal.plate import (
    _plate_area_mean,
    _plate_is_clamped,
    _plate_modal_mass,
    _plate_phi,

)
from ..modal.panel import cell_shape, table
from ..sided_kernel import BackSide
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec
from .element_circular_plate import build_circular_plate
from .plate_frame_line import bending_trace, frame_edge

_SUPPORT = {
    "clamped": "edge_clamped",
    "simply_supported": "free",
    "free": "free",
}


def _plate_shape(spec: ElementSpec, support: str) -> str:
    if spec.profile is None or not spec.profile.isotropic_basis:
        return "orthotropic_plate"
    if support == "edge_clamped":
        raise ValueError(
            f"plate {spec.id!r}: an isotropic plate cannot be clamped"
        )
    return "isotropic_plate"


def _geometry(mat: SIMaterialPrior, spec: ElementSpec, thickness: float,
              body_mass: float) -> BodyGeometrySpec:
    support = _SUPPORT.get(spec.boundary)
    if support is None:
        raise ValueError(
            f"plate {spec.id!r} does not support {spec.boundary!r}"
        )
    shape = _plate_shape(spec, support)
    a, b, _ = spec.dims_m
    return BodyGeometrySpec(
        mat.name, shape, body_mass, (a, b, thickness), thickness, support,
        environment=spec.environment,
    )


def _body_mass(mat: SIMaterialPrior, spec: ElementSpec,
               thickness: float) -> float:
    a, b, _ = spec.dims_m
    if spec.modal_mass_kg is None:
        return mat.density_kg_m3 * a * b * thickness
    unit = _geometry(mat, spec, thickness, 1.0)
    factor = _plate_modal_mass(unit, 1.0, 1, 1)
    return spec.modal_mass_kg / factor


def _ring_points(port, samples: int) -> np.ndarray:
    return en.ring(port.position, port.radius_m, samples)


def _point_map(port, geom, rows):
    orders = [(m, n) for m, n, _, _ in rows]
    shape = cell_shape(geom.dims_m, _plate_is_clamped(geom),
                       port.position, port.cell_m, orders)
    return (shape / np.sqrt([row[3] for row in rows]))[:, None]


def _area_map(port, geom, rows):
    column = [_plate_area_mean(geom, m, n) / math.sqrt(mass)
              for m, n, _, mass in rows]
    return np.asarray(column, dtype=float)[:, None]


def _ring_map(port, geom, rows):
    points = _ring_points(port, port.samples)
    columns = [_plate_phi(geom, points, m, n) / math.sqrt(mass)
               for m, n, _, mass in rows]
    return np.asarray(columns, dtype=float)


def _line_points(port) -> np.ndarray:
    direction = np.asarray(port.direction[:2], dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:
        raise ValueError(f"plate line port {port.id!r} needs a direction")
    if port.length_m is None:
        raise ValueError(f"plate line port {port.id!r} needs length_m")
    return en.line(port, (*direction, 0.))


def _line_map(port, geom, rows):
    points = _line_points(port)
    if port.cell_m:
        orders = [(m, n) for m, n, _, _ in rows]
        traces = [cell_shape(geom.dims_m, _plate_is_clamped(geom),
                             point, port.cell_m, orders) for point in points]
        return np.array(traces).T / np.sqrt([r[3] for r in rows])[:, None]
    columns = [_plate_phi(geom, points, m, n) / math.sqrt(mass)
               for m, n, _, mass in rows]
    return np.asarray(columns, dtype=float)


def _frame_line_map(port, geom, rows):
    edge = frame_edge(port, geom.dims_m)
    return bending_trace(edge, geom.dims_m, _plate_is_clamped(geom), rows)


_PORT_MAPS = {
    "point": _point_map,
    "area": _area_map,
    "ring": _ring_map,
    "line": _line_map,
    "frame_line": _frame_line_map,
}


def _port_map(port, geom, rows) -> np.ndarray:
    function = _PORT_MAPS.get(port.kind)
    if function is None:
        raise ValueError(
            f"plate port {port.id!r} does not support {port.kind!r}"
        )
    return function(port, geom, rows)


def _radiation(geom, rows) -> np.ndarray:
    areas = [geom.area_m2 / (m*n) for m, n, _, _ in rows]
    return en.radiation([row[2] for row in rows], areas)


def _material_damping(mat, frequencies: np.ndarray) -> np.ndarray:
    return en.damping(mat, frequencies)


def _back(spec: ElementSpec, geom: BodyGeometrySpec) -> BackSide | None:
    """The second side the plate states, as its body would state it."""
    if not spec.environment:
        return None
    return BackSide(geom.dims_m[2], spec.environment)


def _radiating_faces(spec: ElementSpec, geom, rows):
    """The plate's shared face and the face of every bending mode."""
    boundary = "clamped" if _plate_is_clamped(geom) else "supported"
    receiver = spec.face_receiver or ON_AXIS
    back = _back(spec, geom)
    pose = {"position": spec.face_position, "normal": spec.face_normal}
    shared = panel(geom.dims_m, (), boundary, receiver=receiver, back=back,
                   **pose)
    faces = tuple(
        panel(geom.dims_m, (m, n), boundary, receiver=receiver, back=back,
              **pose)
        for m, n, _, _ in rows
    )
    return shared, faces


def _wavenumbers(geom, rows) -> tuple[tuple[float, float], ...]:
    """The surface wavenumber each bending coordinate carries."""
    a, b, _ = geom.dims_m
    return tuple((m * PI / a, n * PI / b) for m, n, _, _ in rows)


def _plain_plate(spec: ElementSpec, mat, geom, rows, face, faces):
    """A plate with no scene calibration: material loss and physical ports."""
    frequencies = np.asarray([hz for _, _, hz, _ in rows])
    port_maps = {
        port.id: _port_map(port, geom, rows) for port in spec.ports
    }
    aperture = face_aperture(
        face, [((m, n), hz, mass) for m, n, hz, mass in rows])
    return ComponentModel(
        element_id=spec.id,
        kind="plate",
        M=np.eye(len(rows)),
        K=en.stiffness(frequencies),
        damping_eta=_material_damping(mat, frequencies),
        port_maps=port_maps,
        radiation_resistance=_radiation(geom, rows),
        labels=tuple(f"plate_{m}{n}" for m, n, _, _ in rows),
        material=mat,
        total_mass_kg=geom.mass_kg,
        aperture=aperture,
        faces=faces,
        wavenumbers=_wavenumbers(geom, rows),
        modal_inertia=tuple(
            mass_inertia(mass) for _, _, _, mass in rows
        ),
    )


def _with_frame(spec: ElementSpec, component: ComponentModel, geom,
                body_mass: float) -> ComponentModel:
    """Add the plate's rigid-body coordinates when its scene asks for them."""
    if not spec.rigid_body:
        return component
    from .plate_rigid import with_rigid_body
    from .pose import face_group_receiver

    rigid_mass = spec.rigid_mass_kg or body_mass
    return with_rigid_body(
        spec, component, geom.dims_m, rigid_mass,
        face_group_receiver(spec) or ON_AXIS, _back(spec, geom),
        vector_traction=spec.vector_traction,
    )


def _plate_rows(spec: ElementSpec, mat, geom, body_mass: float):
    def physical(entries):
        return [(m, n, hz, _plate_modal_mass(geom, body_mass, m, n))
                for m, n, hz in entries]

    def traces(entries):
        rows = physical(entries)
        maps = [_port_map(port, geom, rows) for port in spec.ports]
        return np.hstack(maps) if maps else np.ones(len(rows))

    projection = traces
    if spec.profile and not spec.profile.physical_ports:
        # The calibrated pickup varies with event history. Refine the
        # unit trace envelope so the basis is stable across strikes.
        projection = None
    return physical(table(mat, geom, spec.max_modes, projection))


def _plate_component(spec, mat, geom, rows, body_mass, face, faces):
    if spec.profile is not None:
        from .plate_calibration import build_calibrated_plate

        return build_calibrated_plate(
            mat, geom, rows, spec, body_mass, face, faces)
    return _plain_plate(spec, mat, geom, rows, face, faces)


def _build_rectangular(spec: ElementSpec, named: frozenset[str]):
    mat = resolve_si_material(spec.material)
    thickness = spec.thickness_m or spec.dims_m[2]
    body_mass = _body_mass(mat, spec, thickness)
    geom = _geometry(mat, spec, thickness, body_mass)
    from .element_free_panel import component as free_panel, uses_free_field

    if uses_free_field(spec):
        return free_panel(spec, mat, geom.dims_m, body_mass)
    return _supported(spec, mat, geom, body_mass, named)


def _supported(spec, mat, geom, body_mass, named):
    rows = _plate_rows(spec, mat, geom, body_mass)
    if not rows:
        raise ValueError(f"plate {spec.id!r} computed no mode")
    face, faces = _radiating_faces(spec, geom, rows)
    component = _plate_component(
        spec, mat, geom, rows, body_mass, face, faces)
    component = _with_frame(spec, component, geom, body_mass)
    if not named:
        return component
    from .boundary_coordinates import with_boundary_coordinates

    return with_boundary_coordinates(
        spec, component, geom, mat, rows, named)


def build_plate(spec: ElementSpec,
                named: frozenset[str] = frozenset()) -> ComponentModel:
    """Compile a plate into unit-modal-mass coordinates.

    ``named`` activates frame edge coordinates or legacy boundary coordinates.
    With no such port the component is exactly the one it always built.
    """
    if spec.planform == "circular":
        return build_circular_plate(spec, named)
    return _build_rectangular(spec, named)

