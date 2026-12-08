"""Compile cache keyed by the immutable assembly spec."""
from __future__ import annotations

from functools import lru_cache

from .assemble import CompiledAssembly, _compile
from .spec import AssemblySpec


@lru_cache(maxsize=64)
def compile_assembly(spec: AssemblySpec) -> CompiledAssembly:
    """Compile and cache one assembly; identical specs share the result."""
    return _compile(spec)


def clear_cache() -> None:
    """Drop every cached compile; tests and long-lived authors call this."""
    compile_assembly.cache_clear()
