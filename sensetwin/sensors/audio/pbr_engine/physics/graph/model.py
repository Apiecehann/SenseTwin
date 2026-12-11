"""One element's reduced generalized coordinates and port projections."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ...material.si.prior import SIMaterialPrior
from ..faces import Face
from .inertia import ModalInertia


def _matrix_size(owner) -> int:
    size = np.shape(owner.M)[0]
    if np.shape(owner.M) != (size, size) or np.shape(owner.K) != (size, size):
        raise ValueError("ComponentModel M and K must be square and equal")
    if size < 1:
        raise ValueError("ComponentModel needs at least one coordinate")
    return size


def _finite_arrays(owner) -> None:
    for name in ("M", "K", "damping_eta", "radiation_resistance"):
        if not np.all(np.isfinite(getattr(owner, name))):
            raise ValueError(f"ComponentModel {name} must be finite")


def _vector_shape(value, size: int, name: str) -> None:
    if np.shape(value) != (size,):
        raise ValueError(
            f"ComponentModel {name} must match the coordinates"
        )


def _optional_length(values, size: int, name: str) -> None:
    if values and len(values) != size:
        raise ValueError(
            f"ComponentModel {name} must match the coordinates"
        )


def _modal_inertia_record(record) -> None:
    if not isinstance(record, ModalInertia):
        raise ValueError(
            "ComponentModel modal_inertia entries must be ModalInertia"
        )
    ModalInertia(record.value, record.coordinate, record.unit)


def _modal_inertias(owner, size: int) -> None:
    records = owner.modal_inertia
    if not isinstance(records, tuple):
        raise ValueError("ComponentModel modal_inertia must be a tuple")
    _optional_length(records, size, "modal_inertia")
    for record in records:
        _modal_inertia_record(record)


def _damping_shape(damping, size: int) -> None:
    if np.shape(damping) != (size, size):
        raise ValueError("ComponentModel damping_matrix must be square")


def _damping_values(damping) -> None:
    if not np.all(np.isfinite(damping)):
        raise ValueError("ComponentModel damping_matrix must be finite")
    if not np.allclose(damping, np.asarray(damping).T,
                       rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("ComponentModel damping_matrix must be symmetric")


def _port_map(port_id, mapping, size: int) -> None:
    if np.ndim(mapping) != 2 or np.shape(mapping)[0] != size:
        raise ValueError(
            f"ComponentModel port {port_id!r} must be "
            "(n_coords, n_channels)"
        )
    if not np.all(np.isfinite(mapping)):
        raise ValueError(f"ComponentModel port {port_id!r} must be finite")


def _positive_arrays(owner) -> None:
    if np.any(np.diag(owner.M) <= 0.0):
        raise ValueError("ComponentModel diagonal mass must be positive")
    if np.any(owner.damping_eta <= 0.0):
        raise ValueError("ComponentModel damping_eta must be positive")


def _port_maps(owner, size: int) -> None:
    for port_id, mapping in owner.port_maps.items():
        _port_map(port_id, mapping, size)


@dataclass(frozen=True)
class ComponentModel:
    """A component's generalized mass, stiffness, damping and port maps.

    ``q`` is a vector of generalized coordinates. A port map ``B`` maps a
    physical port force to ``B f`` and a physical port displacement to
    ``B.T q``. The maps are mass-normalized, so a single free element's bank
    is the element's own modal bank. ``faces`` names the surface each
    coordinate moves, when the element resolves one; an assembled mode
    inherits the face of its dominant coordinate.
    """

    element_id: str
    kind: str
    M: np.ndarray
    K: np.ndarray
    damping_eta: np.ndarray
    port_maps: Mapping[str, np.ndarray]
    radiation_resistance: np.ndarray
    labels: tuple[str, ...]
    material: SIMaterialPrior | None
    total_mass_kg: float
    aperture: object | None = None
    faces: tuple[Face | None, ...] = ()
    # (kx, ky) in rad/m per coordinate; None where a coordinate moves the
    # whole surface at once and therefore carries no bending wavenumber.
    wavenumbers: tuple[tuple[float, float] | None, ...] = ()
    # Each generalized coordinate's physical inertia and SI unit. The bank
    # remains unit-modal-mass; a body adapter re-references rows through these
    # records instead of recomputing a family's mass formula.
    modal_inertia: tuple[ModalInertia, ...] = ()
    # Full physical damping for coupled coordinates such as 3D rails.
    damping_matrix: np.ndarray | None = None

    def __post_init__(self) -> None:
        size = _matrix_size(self)
        _finite_arrays(self)
        _vector_shape(self.damping_eta, size, "damping_eta")
        _vector_shape(self.radiation_resistance, size,
                      "radiation_resistance")
        _positive_arrays(self)
        _optional_length(self.labels, size, "labels")
        _optional_length(self.faces, size, "faces")
        _optional_length(self.wavenumbers, size, "wavenumbers")
        _modal_inertias(self, size)
        if self.damping_matrix is not None:
            _damping_shape(self.damping_matrix, size)
            _damping_values(self.damping_matrix)
        _port_maps(self, size)
