"""Compile cache keyed by the immutable assembly spec."""
from __future__ import annotations

from dataclasses import fields
from functools import lru_cache

import numpy as np

from .assemble import CompiledAssembly, _compile
from .spec import AssemblySpec


def _freeze_arrays(owner) -> None:
    """Make every stored NumPy array read-only without replacing it."""
    for field in fields(owner):
        value = getattr(owner, field.name)
        if isinstance(value, np.ndarray):
            value.setflags(write=False)


@lru_cache(maxsize=64)
def compile_assembly(spec: AssemblySpec) -> CompiledAssembly:
    """Compile one shared assembly and protect its cached numeric state."""
    compiled = _compile(spec)
    _freeze_arrays(compiled.bank)
    _freeze_arrays(compiled)
    return compiled


def clear_cache() -> None:
    """Drop every cached compile; tests and long-lived authors call this."""
    compile_assembly.cache_clear()
