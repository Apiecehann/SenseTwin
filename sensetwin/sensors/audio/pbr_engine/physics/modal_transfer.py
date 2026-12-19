"""Carry detached motion between equivalent mass-normalized assemblies."""

from dataclasses import replace

import numpy as np

from .assembly_radiation_source import AssemblyRadiationSource
from .graph.assemble import _block_diagonal, _offsets
from .graph.component_cache import build_components
from .graph.contact_patch import boundary_names
from .graph.junctions import build_junctions


def _require(condition):
    if not condition:
        raise ValueError("unsupported basis change")


def _snapshot(block):
    frozen = block.copy()
    frozen.setflags(write=False)
    return frozen


def retain(compiled):
    """Detach shape evidence from mutable nested compiler arrays."""
    source = compiled.radiation_source
    _require(isinstance(source, AssemblyRadiationSource))
    _require(source.component_keys == compiled.spec.elements)
    _require(np.array_equal(source.frequencies, compiled.bank.frequency_hz))
    _require(np.all(compiled.bank.mass_kg == 1.))
    blocks = tuple(map(_snapshot, source.blocks))
    return replace(compiled, radiation_source=replace(source, blocks=blocks))


def _mass(spec, size):
    parts = build_components(spec.elements, boundary_names(spec))
    junctions = build_junctions(spec, parts, _offsets(parts))
    return _block_diagonal(parts, "M", size) + junctions.M


def _check(actual, expected):
    """Roundoff relative to each row, including cancellation at nodes."""
    _require(actual.shape == expected.shape)
    _require(np.isfinite(actual).all() and np.isfinite(expected).all())
    scale = np.max(abs(expected), axis=-1, keepdims=True, initial=0.)
    _require(np.all(abs(actual - expected) <= 2.e-12 * scale))


def _projection(before, after, mass):
    """Modal mass is identity, so the mass adjoint is the left inverse."""
    unit = np.eye(before.shape[1])
    dual = after.T @ mass
    _check(dual @ after, unit)
    _check(before.T @ mass @ before, unit)
    change = dual @ before
    _check(change.T @ change, unit)
    # Avoid cross-mode roundoff for exact signed permutations, especially
    # when a mode has strictly zero radiation resistance.
    signed = np.rint(change)
    if np.array_equal(after @ signed, before):
        return signed
    _check(after @ change, before)
    return change


def _coordinates(old, new):
    a = old.radiation_source.blocks
    b = new.radiation_source.blocks
    _require(tuple(map(np.shape, a)) == tuple(map(np.shape, b)))
    before, after = np.vstack(a), np.vstack(b)
    if np.array_equal(before, after):
        return np.eye(before.shape[1])
    return _projection(before, after, _mass(old.spec, len(before)))


def _operators(a, b, change):
    # Diagonal modal operators must commute with the coordinate map.
    # This also excludes rotations splitting a dissipative eigenspace.
    _check(b.frequency_hz[:, None] * change, change * a.frequency_hz)
    _check(change / b.rt60_s[:, None], change / a.rt60_s)
    _check(b.radiation_resistance[:, None] * change,
           change * a.radiation_resistance)
    _check(b.radiation_gain @ change, a.radiation_gain)
    _check(b.per_event_pickup_gains @ change, a.per_event_pickup_gains)


def _ports(old, new, change):
    _require(old.port_rows == new.port_rows)
    _require(old.port_vectors.keys() == new.port_vectors.keys())
    for ref, vectors in old.port_vectors.items():
        _check(new.port_vector_frames[ref], old.port_vector_frames[ref])
        _check(new.port_vectors[ref].T @ change, vectors.T)


def transfer(old, new, terminal):
    """Preserve component displacement and momentum in the same system."""
    _require(old.spec == new.spec)
    _require(old.diagnostics.rank == new.diagnostics.rank)
    _require(old.primary_material == new.primary_material)
    change = _coordinates(old, new)
    _operators(old.bank, new.bank, change)
    _ports(old, new, change)
    result = terminal @ change.T
    _check(result @ change, terminal)
    return result
