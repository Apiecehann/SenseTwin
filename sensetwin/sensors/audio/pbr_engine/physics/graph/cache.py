"""Compile cache keyed by the immutable assembly spec."""
from __future__ import annotations

from dataclasses import fields, replace
from functools import lru_cache

import numpy as np

from .assemble import CompiledAssembly, _compile
from .physical import PhysicalGraph
from .spec import AssemblySpec


def _freeze_arrays(owner) -> None:
    """Make every stored NumPy array read-only without replacing it."""
    for field in fields(owner):
        value = getattr(owner, field.name)
        if isinstance(value, np.ndarray):
            value.setflags(write=False)


@lru_cache(maxsize=64)
def compile_assembly(spec: AssemblySpec | PhysicalGraph) -> CompiledAssembly:
    """Compile one shared assembly and protect its cached numeric state."""
    return _frozen_compile(_compile(spec))


def compile_assembly_with_components(spec: AssemblySpec | PhysicalGraph,
                                      component_cache) -> CompiledAssembly:
    """Compile once per exact spec when the component scope opts in."""
    cached = component_cache.assembly(spec)
    if cached is not None:
        return replace(cached, bank=replace(cached.bank))
    compiled = _frozen_compile(_compile(spec, component_cache=component_cache))
    component_cache.store_assembly(spec, compiled)
    return compiled


def _frozen_compile(compiled: CompiledAssembly) -> CompiledAssembly:
    """Protect compiled arrays with the public assembly-cache behavior."""
    _freeze_arrays(compiled.bank)
    _freeze_arrays(compiled)
    return compiled


def clear_cache() -> None:
    """Drop every cached compile; tests and long-lived authors call this."""
    compile_assembly.cache_clear()
