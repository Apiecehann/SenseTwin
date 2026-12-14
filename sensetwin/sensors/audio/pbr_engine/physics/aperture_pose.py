"""Apply one member's complete rigid pose at the component boundary."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .graph.model import ComponentModel, VectorPortMap
from .graph.spec import ElementSpec

_IDENTITY = np.eye(3)


@dataclass(frozen=True)
class PosedAperture:
    """A live local aperture evaluated after one local-to-group transform."""

    base: object
    rotation: np.ndarray
    translation: np.ndarray
    reference_receiver: np.ndarray
    frequencies: np.ndarray

    def __post_init__(self):
        for name in ("rotation", "translation", "reference_receiver",
                     "frequencies"):
            value = np.asarray(getattr(self, name), dtype=float)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "rotation", self.rotation.copy())
        self.rotation.setflags(write=False)
        self.translation.setflags(write=False)
        self.reference_receiver.setflags(write=False)
        self.frequencies.setflags(write=False)

    def local_receiver(self, receiver):
        values = np.asarray(receiver, dtype=float)
        return (values - self.translation) @ self.rotation

    def local_geometry(self, receivers, receiver_at, times):
        world = np.asarray(receiver_at(times), dtype=float)
        positions = self.local_receiver(world)

        def local_at(_emission):
            return positions

        return positions, local_at

    def track_geometry(self, geometry):
        return _PosedTrackGeometry(self, geometry)

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        from .graph.assembly_radiation import _redirect

        receiver = self.local_receiver(self.reference_receiver)
        redirected = _redirect(self.base, receiver)
        if redirected is not None:
            return redirected.gain_at(float(frequency_hz))
        return _circular_gain_at(self.base, receiver, frequency_hz)

    def gain_modal(self) -> np.ndarray:
        count = len(self.frequencies)
        gains = [self.gain_at(float(value)) for value in self.frequencies]
        if any(np.shape(gain) != (count,) for gain in gains):
            raise ValueError(
                "posed aperture frequencies must match its coordinates")
        return np.asarray(
            [gain[index] for index, gain in enumerate(gains)], dtype=complex)

    def gain_track(self, frequencies, receivers, receiver_at, sample_rate):
        from .radiation_track import project_aperture_track

        return project_aperture_track(
            self, frequencies, receivers, receiver_at, sample_rate)

    def with_receiver(self, receiver):
        """Redirect the fixed group-frame receiver, not the member pose."""
        return replace(
            self, reference_receiver=np.asarray(receiver, dtype=float))


class _PosedTrackGeometry:
    """View a component track geometry through one static group pose."""

    def __init__(self, aperture, geometry):
        self.aperture = aperture
        self.geometry = geometry
        self.times = geometry.times

    @property
    def minimum_hold_steps(self):
        return self.geometry.minimum_hold_steps

    def current(self, points, times):
        world = self.geometry.current(points, times)
        return world @ self.aperture.rotation.T + self.aperture.translation

    def distance(self, points, emission, receive):
        local = self.geometry.in_frame(
            self.aperture.rotation, self.aperture.translation)
        return local.distance(points, emission, receive)


def _circular_gain_at(aperture, receiver, frequency_hz):
    from ..core.constants import C_AIR, PI
    from .radiation import CircularPlateAperture
    from .radiation_track import project_aperture_track

    if not isinstance(aperture, CircularPlateAperture):
        raise ValueError(
            f"aperture {type(aperture).__name__} has no reference redirect")
    positions = receiver[None, :]

    def fixed(times):
        return np.broadcast_to(receiver, times.shape + (3,))

    absolute = project_aperture_track(
        aperture, [frequency_hz], positions, fixed, 1.0)[0, 0]
    wave = 2.0 * PI * float(frequency_hz) / C_AIR
    return absolute * np.exp(1j * wave)


def pose_component(spec: ElementSpec, component: ComponentModel
                   ) -> ComponentModel:
    """Place radiation in the group frame while leaving mechanics local."""
    rotation = _group_rotation(spec)
    if rotation is None:
        return component
    translation = np.asarray(spec.group_face_position, dtype=float)
    if np.array_equal(rotation, _IDENTITY) and not np.any(translation):
        return component
    aperture = _posed_aperture(spec, component, rotation, translation)
    faces = tuple(_posed_face(face, rotation, translation)
                  for face in component.faces)
    vectors = _posed_vectors(component, rotation)
    return replace(component, aperture=aperture, faces=faces,
                   vector_port_maps=vectors)


def _posed_vectors(component: ComponentModel, rotation: np.ndarray) -> dict:
    """Rotate tangential columns while retaining modal normal reciprocity."""
    return {
        port_id: _posed_vector(mapping, rotation)
        for port_id, mapping in component.vector_port_maps.items()
    }


def _posed_vector(mapping, rotation: np.ndarray) -> VectorPortMap:
    columns = mapping.columns @ rotation.T
    columns[:, 0] = mapping.columns[:, 0]
    return VectorPortMap(columns, rotation @ mapping.frame)


def _posed_aperture(spec, component, rotation, translation):
    aperture = getattr(component, "aperture", None)
    if aperture is None:
        return None
    _require_projectable(aperture)
    receiver = spec.group_face_receiver
    if receiver is None:
        receiver = default_receiver(aperture)
    return PosedAperture(
        aperture, rotation, translation, receiver, _frequencies(component))


def _group_rotation(spec: ElementSpec):
    rotation = spec.group_face_rotation
    derived = (spec.group_face_position, spec.group_face_normal)
    if rotation is None:
        if any(value is not None for value in derived):
            raise ValueError(
                f"element {spec.id!r}: group pose needs group_face_rotation")
        return None
    return np.asarray(rotation, dtype=float)


def _frequencies(component: ComponentModel) -> np.ndarray:
    return np.sqrt(np.maximum(np.diag(component.K), 0.0)) / (2.0 * np.pi)


def _posed_face(face, rotation, translation):
    if face is None:
        return None
    position = rotation @ np.asarray(face.position) + translation
    normal = rotation @ np.asarray(face.normal)
    return replace(face, position=tuple(position), normal=tuple(normal))


def default_receiver(aperture) -> np.ndarray:
    """Read the base aperture's own reference, including nested wrappers."""
    from .radiation import CircularPlateAperture

    if isinstance(aperture, CircularPlateAperture):
        return np.asarray((0.0, 0.0, 1.0), dtype=float)
    if hasattr(aperture, "receiver"):
        return np.asarray(aperture.receiver, dtype=float)
    return _nested_receiver(aperture)


def _nested_receiver(aperture) -> np.ndarray:
    cases = (
        ("base", lambda value: value),
        ("rigid", lambda value: value[0]),
        ("groups", lambda value: value[0][1]),
        ("surface", lambda value: value),
    )
    for name, select in cases:
        if hasattr(aperture, name):
            return default_receiver(select(getattr(aperture, name)))
    raise ValueError(f"aperture {type(aperture).__name__} has no receiver")


def _require_projectable(aperture) -> None:
    from .radiation import PresetAperture

    if isinstance(aperture, PresetAperture):
        raise ValueError("a posed group member cannot use PresetAperture")
    _require_live(aperture)


def _require_live(aperture) -> None:
    from .graph.boundary_aperture import BoundaryAperture
    from .graph.drive_calibration import GroupedAperture
    from .graph.element_wall import WallAperture
    from .graph.frame3d_aperture import FrameAperture
    from .graph.plate_rigid import _Coordinates, _SilentAperture
    from .radiation import (
        CircularPlateAperture, PlateAperture, SurfaceAperture,
    )

    live = (PlateAperture, CircularPlateAperture, SurfaceAperture,
            WallAperture, FrameAperture, _SilentAperture)
    cases = (
        (live, _allow),
        (BoundaryAperture, _require_boundary),
        (_Coordinates, _require_coordinates),
        (GroupedAperture, _require_grouped),
    )
    for kinds, require in cases:
        if isinstance(aperture, kinds):
            return require(aperture)
    raise ValueError(
        f"a posed group member cannot project {type(aperture).__name__}")


def _allow(_aperture) -> None:
    return None


def _require_boundary(aperture) -> None:
    _require_projectable(aperture.base)
    _require_projectable(aperture.boundary)


def _require_coordinates(aperture) -> None:
    for each in (*aperture.rigid, aperture.modal):
        _require_projectable(each)


def _require_grouped(aperture) -> None:
    for _, each in aperture.groups:
        _require_projectable(each)
