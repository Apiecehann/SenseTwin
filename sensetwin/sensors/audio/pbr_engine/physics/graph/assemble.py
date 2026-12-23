"""Assemble components and junctions into one mass-normalized modal bank."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from ...material.si.prior import SIMaterialPrior
from ..bank import ModalBank
from ..faces import Face
from ..listener import RadiationSource
from .assembly_radiation import radiation_metrics
from .component_cache import build_components
from .equilibrium import (
    StructuralReference, freeze_reference, reduce_structure,
)
from .inertia import ModalInertia, mass_inertia
from .junctions import build_junctions
from .contact_patch import boundary_names
from .model import ComponentModel
from .numeric import assembled, modal_outputs, project, run
from .radiation_model import assembly_radiation_source
from .independent_modes import independent
from .spec import AssemblySpec, split_port_ref
from .traction import assembled_vector_pickups, freeze_traction_arrays


@dataclass(frozen=True)
class AssemblyDiagnostics:
    """Numerical facts a caller needs to trust or debug a compile."""

    rank: int
    condition: float
    n_coordinates: int
    n_modes: int
    truncated_modes: int
    truncated_fraction: float
    grounded: bool
    min_frequency_hz: float
    max_frequency_hz: float


@dataclass(frozen=True)
class FreeMotion:
    """Mass-normalized null vectors and their work-conjugate port traces."""

    vectors: np.ndarray
    pickups: np.ndarray
    port_vectors: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class CompiledAssembly:
    """A modal bank plus the port rows that excite it."""

    bank: ModalBank
    port_rows: Mapping[str, int]
    diagnostics: AssemblyDiagnostics
    spec: AssemblySpec
    primary_material: SIMaterialPrior | None
    mode_faces: tuple[Face | None, ...] = ()
    mode_inertia: tuple[ModalInertia, ...] | None = None
    radiation_source: RadiationSource | None = field(
        default=None, compare=False, repr=False)
    # Full port references to assembled modes-by-3 matrices and their frames.
    port_vectors: Mapping[str, np.ndarray] = field(default_factory=dict)
    port_vector_frames: Mapping[str, np.ndarray] = field(default_factory=dict)
    reference: StructuralReference | None = field(
        default=None, compare=False, repr=False)

    free_motion: FreeMotion | None = field(
        default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "port_rows", MappingProxyType(dict(self.port_rows))
        )
        vectors, frames = freeze_traction_arrays(
            self.port_vectors, self.port_vector_frames)
        object.__setattr__(self, "port_vectors", MappingProxyType(vectors))
        object.__setattr__(
            self, "port_vector_frames", MappingProxyType(frames))


def _offsets(components: list[ComponentModel]) -> dict[str, int]:
    offsets: dict[str, int] = {}
    start = 0
    for component in components:
        offsets[component.element_id] = start
        start += component.M.shape[0]
    return offsets


def _block_diagonal(components, attribute, total):
    out = np.zeros((total, total))
    start = 0
    for component in components:
        block = getattr(component, attribute)
        size = block.shape[0]
        out[start:start + size, start:start + size] = block
        start += size
    return out


def _dominant(components, indices):
    locations = [(part, i) for part in components
                 for i in range(part.M.shape[0])]
    return tuple(locations[int(index)] for index in indices)


def _labels(dominant) -> tuple[str, ...]:
    """One readable label per assembled mode, naming its dominant part."""
    return tuple(
        f"{component.element_id}:{component.labels[index]}"
        for component, index in dominant
    )


def _mode_faces(dominant) -> tuple[Face | None, ...]:
    """The face of each mode's dominant coordinate, when it names one."""
    return tuple(
        component.faces[index] if 0 <= index < len(component.faces) else None
        for component, index in dominant
    )


def _mode_inertia(dominant) -> tuple[ModalInertia, ...]:
    """Each mode's dominant-coordinate inertia record, when it states one."""
    return tuple(
        component.modal_inertia[index]
        if 0 <= index < len(component.modal_inertia) else mass_inertia(1.0)
        for component, index in dominant
    )


def _stated_pair(component, index: int):
    """The wavenumber a coordinate states, or None when it states none."""
    stated = component.wavenumbers
    if not stated or index >= len(stated):
        return None
    return stated[index]


def _mode_wavenumbers(dominant):
    """One surface wavenumber per assembled mode, or none for the bank.

    A bank states wavenumbers only when every mode names one: a partial array
    would let a consumer read a surface on a mode that has none, and the
    bending mask is exactly that question.
    """
    pairs = [_stated_pair(component, index)
             for component, index in dominant]
    if not pairs or any(pair is None for pair in pairs):
        return None
    return np.asarray(pairs, dtype=float)


def _pickups(spec: AssemblySpec, components: list[ComponentModel],
             offsets: dict[str, int], vectors: np.ndarray) -> np.ndarray:
    by_id = {component.element_id: component for component in components}
    rows = []
    for ref in spec.contact_ports:
        element_id, port_id = split_port_ref(ref)
        component = by_id[element_id]
        block = component.port_maps[port_id]
        start = offsets[element_id]
        rows.append(project(block, vectors[start:start + block.shape[0]]))
    if not rows:
        return np.zeros((0, vectors.shape[1]))
    return np.vstack(rows)


def _frequency_bounds(frequencies: np.ndarray, kept: int) -> tuple:
    if not kept:
        return 0.0, 0.0
    return float(frequencies[0]), float(frequencies[-1])


def _diagnostics(grounded, reduction, frequencies) -> AssemblyDiagnostics:
    kept = len(frequencies)
    minimum, maximum = _frequency_bounds(frequencies, kept)
    count, fraction, condition = _summary(reduction, kept)
    return AssemblyDiagnostics(
        reduction.rank, condition, int(reduction.N.shape[0]), kept,
        int(count), float(fraction), grounded, minimum, maximum)


def _summary(reduction, kept):
    rank = reduction.rank
    extremes = reduction.singular_values[[0, rank-1]] if rank else [0., 1.]
    count, fraction, condition = run(514, [kept, kept], 3, extremes)
    return count, fraction, float(condition) if rank else float("inf")


def _named_ports(spec, mounts=()) -> dict[str, frozenset[str]]:
    """Activate authored mount points before building the component."""
    named = boundary_names(spec)
    for mount in mounts:
        owner, port = split_port_ref(mount.edge.ports[0])
        named[owner] = named.get(owner, frozenset()).union((port,))
    return named


def _free_motion(spec, components, offsets, rigid):
    pickups = _pickups(spec, components, offsets, rigid)
    vectors, _ = assembled_vector_pickups(components, offsets, rigid)
    pickups.setflags(write=False)
    return FreeMotion(rigid, pickups, MappingProxyType(vectors))


def _compile(key, component_cache=None) -> CompiledAssembly:
    spec = getattr(key, "structure", key)
    named = _named_ports(spec, getattr(key, "restraints", ()))
    components = build_components(spec.elements, named, component_cache)
    offsets = _offsets(components)
    junction = build_junctions(key, components, offsets)
    M, K, damping = assembled(components, junction)
    reduction, reference = reduce_structure(junction, K)
    modes = independent(M, K, reference[0], reduction.N)
    frequencies = modes.frequency_hz
    vectors = modes.vectors
    gain, mean_square = radiation_metrics(
        components, offsets, vectors, frequencies)
    eta, r_eff, rt60, indices = modal_outputs(
        vectors, damping, frequencies, mean_square)
    pickups = _pickups(spec, components, offsets, vectors)
    port_vectors, port_vector_frames = assembled_vector_pickups(
        components, offsets, vectors)
    dominant = _dominant(components, indices)
    labels = _labels(dominant)
    faces = _mode_faces(dominant)
    inertia = _mode_inertia(dominant)
    source = assembly_radiation_source(
        components, offsets, vectors, frequencies, spec.elements)
    bank = ModalBank(frequencies, rt60, np.ones_like(frequencies), gain,
                     pickups, labels, eta, radiation_resistance=r_eff,
                     plate_wavenumbers=_mode_wavenumbers(dominant),
                     radiation_source=source)
    port_rows = {ref: index for index, ref in enumerate(spec.contact_ports)}
    materials = (c.material for c in components if c.material is not None)
    material = next(materials, None)
    grounded = any(trace.fixed for trace in junction.supports)
    diagnostics = _diagnostics(grounded, reduction, frequencies)
    state = freeze_reference(
        components, reference, vectors, M, K, damping, modes.rigid)
    free = _free_motion(spec, components, offsets, modes.rigid)
    return CompiledAssembly(bank, port_rows, diagnostics, spec, material,
                            faces, inertia, radiation_source=source,
                            reference=state, free_motion=free,
                            port_vectors=port_vectors,
                            port_vector_frames=port_vector_frames)
