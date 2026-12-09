"""One element's reduced generalized coordinates and port projections."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ...material.si.prior import SIMaterialPrior
from ..faces import Face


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
    # The physical mass each generalized coordinate carries, in kg. The
    # assembled bank is unit modal mass, so this is the only place a scene
    # states what one mode weighs; a body adapter re-references its rows
    # through it instead of recomputing a family's mass formula.
    modal_mass_kg: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        n = np.shape(self.M)[0]
        if np.shape(self.M) != (n, n) or np.shape(self.K) != (n, n):
            raise ValueError("ComponentModel M and K must be square and equal")
        if n < 1:
            raise ValueError("ComponentModel needs at least one coordinate")
        for name, value in (
            ("M", self.M),
            ("K", self.K),
            ("damping_eta", self.damping_eta),
            ("radiation_resistance", self.radiation_resistance),
        ):
            if not np.all(np.isfinite(value)):
                raise ValueError(f"ComponentModel {name} must be finite")
        if np.shape(self.damping_eta) != (n,):
            raise ValueError(
                "ComponentModel damping_eta must match the coordinates"
            )
        if np.shape(self.radiation_resistance) != (n,):
            raise ValueError(
                "ComponentModel radiation_resistance must match the coordinates"
            )
        if np.any(np.diag(self.M) <= 0.0):
            raise ValueError("ComponentModel diagonal mass must be positive")
        if np.any(self.damping_eta <= 0.0):
            raise ValueError("ComponentModel damping_eta must be positive")
        if len(self.labels) != n:
            raise ValueError("ComponentModel labels must match the coordinates")
        if self.faces and len(self.faces) != n:
            raise ValueError("ComponentModel faces must match the coordinates")
        if self.wavenumbers and len(self.wavenumbers) != n:
            raise ValueError(
                "ComponentModel wavenumbers must match the coordinates"
            )
        if self.modal_mass_kg and len(self.modal_mass_kg) != n:
            raise ValueError(
                "ComponentModel modal_mass_kg must match the coordinates"
            )
        if self.modal_mass_kg and not np.all(
                np.isfinite(self.modal_mass_kg)):
            raise ValueError(
                "ComponentModel modal_mass_kg must be finite"
            )
        if self.modal_mass_kg and np.any(
                np.asarray(self.modal_mass_kg) <= 0.0):
            raise ValueError(
                "ComponentModel modal_mass_kg must be positive"
            )
        for port_id, mapping in self.port_maps.items():
            if np.ndim(mapping) != 2 or np.shape(mapping)[0] != n:
                raise ValueError(
                    f"ComponentModel port {port_id!r} must be "
                    "(n_coords, n_channels)"
                )
            if not np.all(np.isfinite(mapping)):
                raise ValueError(
                    f"ComponentModel port {port_id!r} must be finite"
                )
