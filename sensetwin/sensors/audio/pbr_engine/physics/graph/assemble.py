"""Assemble components and junctions into one mass-normalized modal bank."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from ...core.constants import AIR_IMPEDANCE, PI
from ...material.si.prior import SIMaterialPrior
from ..bank import ModalBank
from ..faces import Face
from ..listener import RadiationSource
from .assembly_radiation import radiation_metrics
from .elements import build_component
from .inertia import ModalInertia, mass_inertia
from .junctions import build_junctions
from .contact_patch import boundary_names
from .model import ComponentModel
from .radiation_model import assembly_radiation_source
from .reduce import keep_in_band, nullspace, solve_modes
from .spec import AssemblySpec, split_port_ref
from .traction import assembled_vector_pickups, freeze_traction_arrays

_MASS_ONLY_REFERENCE_HZ = 100.0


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


def _block_diagonal(components: list[ComponentModel], attribute: str,
                    total: int) -> np.ndarray:
    out = np.zeros((total, total))
    start = 0
    for component in components:
        block = getattr(component, attribute)
        size = block.shape[0]
        out[start:start + size, start:start + size] = block
        start += size
    return out


def _damping_blocks(components: list[ComponentModel], total: int) -> np.ndarray:
    out = np.zeros((total, total))
    start = 0
    for component in components:
        size = component.M.shape[0]
        if component.damping_matrix is not None:
            out[start:start + size, start:start + size] = (
                component.damping_matrix)
            start += size
            continue
        scale = np.sqrt(np.diag(component.M) * np.diag(component.K))
        scale = np.where(scale > 0.0, scale,
                         2.0 * PI * _MASS_ONLY_REFERENCE_HZ)
        out[start:start + size, start:start + size] = np.diag(
            component.damping_eta * scale
        )
        start += size
    return out


def _cores(components: list[ComponentModel], offsets: dict[str, int],
           vectors: np.ndarray, column: int) -> list[tuple]:
    """Each component's strongest coordinate in one assembled mode."""
    found = []
    for component in components:
        start = offsets[component.element_id]
        block = vectors[start:start + component.M.shape[0], column]
        index = int(np.argmax(np.abs(block)))
        found.append((component, index, float(np.abs(block[index]))))
    return found


def _dominant(components: list[ComponentModel], offsets: dict[str, int],
              vectors: np.ndarray) -> tuple[tuple[ComponentModel, int], ...]:
    """The component and coordinate carrying most of each assembled mode."""
    return tuple(
        max(_cores(components, offsets, vectors, column),
            key=lambda core: core[2])[:2]
        for column in range(vectors.shape[1])
    )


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


def _mode_damping(vectors: np.ndarray, damping: np.ndarray,
                  frequencies: np.ndarray) -> np.ndarray:
    projected = np.diag(vectors.T @ damping @ vectors)
    omega = 2.0 * PI * np.maximum(frequencies, 1.0e-12)
    return np.maximum(projected / omega, 1.0e-5)


def _pickups(spec: AssemblySpec, components: list[ComponentModel],
             offsets: dict[str, int], vectors: np.ndarray) -> np.ndarray:
    by_id = {component.element_id: component for component in components}
    rows = []
    for ref in spec.contact_ports:
        element_id, port_id = split_port_ref(ref)
        component = by_id[element_id]
        block = component.port_maps[port_id]
        start = offsets[element_id]
        rows.append(block.T @ vectors[start:start + block.shape[0]])
    if not rows:
        return np.zeros((0, vectors.shape[1]))
    return np.vstack(rows)


def _constraint_condition(reduction) -> float:
    singular = reduction.singular_values
    rank = reduction.rank
    if rank > 0 and singular[rank - 1] > 0:
        return float(singular[0] / singular[rank - 1])
    return float("inf")


def _frequency_bounds(frequencies: np.ndarray, kept: int) -> tuple:
    if not kept:
        return 0.0, 0.0
    return float(frequencies[0]), float(frequencies[-1])


def _diagnostics(spec: AssemblySpec, reduction, modes, kept: int,
                 frequencies: np.ndarray) -> AssemblyDiagnostics:
    total = int(modes.frequency_hz.size)
    minimum, maximum = _frequency_bounds(frequencies, kept)
    return AssemblyDiagnostics(
        rank=reduction.rank,
        condition=_constraint_condition(reduction),
        n_coordinates=int(reduction.N.shape[0]),
        n_modes=kept,
        truncated_modes=int(total - kept),
        truncated_fraction=float((total - kept) / total) if total else 0.0,
        grounded=any(junction.kind == "ground" for junction in spec.junctions),
        min_frequency_hz=minimum,
        max_frequency_hz=maximum,
    )


def _named_ports(spec: AssemblySpec) -> dict[str, frozenset[str]]:
    """Boundary-capable ports active before a component is built.

    Line ports keep their junction-driven activation. Point ports activate
    through binding junctions or the contact set; support-only foundation
    points remain legacy nodes. The immutable spec is the cache key.
    """
    return boundary_names(spec)


def _compile(spec: AssemblySpec) -> CompiledAssembly:
    named = _named_ports(spec)
    components = [
        build_component(element, named.get(element.id, frozenset()))
        for element in spec.elements
    ]
    offsets = _offsets(components)
    total = sum(component.M.shape[0] for component in components)
    M = _block_diagonal(components, "M", total)
    K = _block_diagonal(components, "K", total)
    damping = _damping_blocks(components, total)
    junction = build_junctions(spec, components, offsets)
    M += junction.M
    K += junction.K
    damping += junction.D
    rows = junction.rows
    constraints = np.vstack(rows) if rows else np.zeros((0, total))
    reduction = nullspace(constraints)
    modes = solve_modes(M, K, reduction.N)
    keep = keep_in_band(modes.frequency_hz)
    # Nothing kept is an answer: the body's modes are all outside the band,
    # are all zero-frequency motions, or were all reduced away. The spec and
    # the element models already guarantee a built graph, so an empty bank
    # here can only mean silence, never a family nobody compiled.
    frequencies = modes.frequency_hz[keep]
    vectors = modes.vectors[:, keep]
    eta_struct = _mode_damping(vectors, damping, frequencies)
    gain, mean_square = radiation_metrics(
        components, offsets, vectors, frequencies)
    r_eff = 4.0 * PI * mean_square / AIR_IMPEDANCE
    eta = eta_struct + r_eff / (2.0 * PI * frequencies)
    rt60 = np.log(1000.0) / (PI * frequencies * eta)
    pickups = _pickups(spec, components, offsets, vectors)
    port_vectors, port_vector_frames = assembled_vector_pickups(
        components, offsets, vectors)
    dominant = _dominant(components, offsets, vectors)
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
    material = next((c.material for c in components if c.material is not None),
                    None)
    diagnostics = _diagnostics(spec, reduction, modes, int(np.sum(keep)),
                               frequencies)
    return CompiledAssembly(bank, port_rows, diagnostics, spec, material,
                            faces, inertia, radiation_source=source,
                            port_vectors=port_vectors,
                            port_vector_frames=port_vector_frames)
