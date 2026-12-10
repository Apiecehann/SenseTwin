"""Assemble components and junctions into one mass-normalized modal bank."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.constants import AIR_IMPEDANCE, PI
from ...material.si.prior import SIMaterialPrior
from ..bank import ModalBank
from ..faces import Face
from .elements import build_component
from .junctions import build_junctions
from .model import ComponentModel
from .reduce import keep_in_band, nullspace, solve_modes
from .spec import AssemblySpec, split_port_ref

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
    port_rows: dict[str, int]
    diagnostics: AssemblyDiagnostics
    spec: AssemblySpec
    primary_material: SIMaterialPrior | None
    mode_faces: tuple[Face | None, ...] = ()
    mode_mass_kg: np.ndarray | None = None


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


def _mode_mass(dominant) -> np.ndarray:
    """The physical mass of each mode's dominant coordinate, in kg.

    An element that states no mass leaves the bank's unit-modal-mass
    convention in place; a row adapter that needs a physical mass then has
    to reject the mode rather than invent one.
    """
    return np.asarray([
        component.modal_mass_kg[index]
        if 0 <= index < len(component.modal_mass_kg) else 1.0
        for component, index in dominant
    ], dtype=float)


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


def _radiation(components: list[ComponentModel], offsets: dict[str, int],
               vectors: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Coherent complex one-metre gain of every assembled mode."""
    n_modes = vectors.shape[1]
    gain = np.zeros(n_modes, dtype=complex)
    for component in components:
        start = offsets[component.element_id]
        size = component.M.shape[0]
        block = vectors[start:start + size]
        aperture = getattr(component, "aperture", None)
        if aperture is None:
            amplitude = np.sqrt(
                AIR_IMPEDANCE / (4.0 * PI)
                * np.maximum(component.radiation_resistance, 0.0)
            )
            gain += block.T @ amplitude
            continue
        for index in range(n_modes):
            local = aperture.gain_at(float(frequencies[index]))
            gain[index] += np.dot(block[:, index], local)
    return gain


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


def _diagnostics(spec: AssemblySpec, reduction, modes, kept: int,
                 frequencies: np.ndarray) -> AssemblyDiagnostics:
    singular = reduction.singular_values
    rank = reduction.rank
    condition = (float(singular[0] / singular[rank - 1])
                 if rank > 0 and singular[rank - 1] > 0 else float("inf"))
    total = int(modes.frequency_hz.size)
    return AssemblyDiagnostics(
        rank=rank,
        condition=condition,
        n_coordinates=int(reduction.N.shape[0]),
        n_modes=kept,
        truncated_modes=int(total - kept),
        truncated_fraction=float((total - kept) / total) if total else 0.0,
        grounded=any(junction.kind == "ground" for junction in spec.junctions),
        min_frequency_hz=float(frequencies[0]) if kept else 0.0,
        max_frequency_hz=float(frequencies[-1]) if kept else 0.0,
    )


def _named_ports(spec: AssemblySpec) -> dict[str, frozenset[str]]:
    """Every port a junction names, per element, before a component is built.

    A boundary constraint coordinate exists only for a port some junction
    binds, so the assembler has to know the named ports before it builds an
    element. The spec is the cache key, so the derived set is stable.
    """
    named: dict[str, set[str]] = {}
    for junction in spec.junctions:
        for ref in junction.ports:
            element_id, port_id = split_port_ref(ref)
            named.setdefault(element_id, set()).add(port_id)
    return {key: frozenset(value) for key, value in named.items()}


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
    gain = _radiation(components, offsets, vectors, frequencies)
    r_eff = 4.0 * PI * np.abs(gain) ** 2 / AIR_IMPEDANCE
    eta = eta_struct + r_eff / (2.0 * PI * frequencies)
    rt60 = np.log(1000.0) / (PI * frequencies * eta)
    pickups = _pickups(spec, components, offsets, vectors)
    dominant = _dominant(components, offsets, vectors)
    labels = _labels(dominant)
    faces = _mode_faces(dominant)
    mass = _mode_mass(dominant)
    bank = ModalBank(frequencies, rt60, np.ones_like(frequencies), gain,
                     pickups, labels, eta,
                     plate_wavenumbers=_mode_wavenumbers(dominant))
    port_rows = {ref: index for index, ref in enumerate(spec.contact_ports)}
    material = next((c.material for c in components if c.material is not None),
                    None)
    diagnostics = _diagnostics(spec, reduction, modes, int(np.sum(keep)),
                               frequencies)
    return CompiledAssembly(bank, port_rows, diagnostics, spec, material,
                            faces, mass)
