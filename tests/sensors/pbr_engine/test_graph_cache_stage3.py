"""Cached compiled assemblies share read-only numeric array identity."""
from __future__ import annotations

from dataclasses import fields
from types import MappingProxyType

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    clear_cache,
    compile_assembly,
    sealed_box_lid,
)


def _arrays(owner):
    return [getattr(owner, field.name) for field in fields(owner)
            if isinstance(getattr(owner, field.name), np.ndarray)]


def test_cached_bank_and_metadata_arrays_are_read_only():
    first = compile_assembly(sealed_box_lid())
    second = compile_assembly(sealed_box_lid())
    assert second is first
    assert second.bank is first.bank
    assert second.mode_mass_kg is first.mode_mass_kg
    assert isinstance(first.port_rows, MappingProxyType)
    assert second.port_rows is first.port_rows
    with pytest.raises(TypeError):
        first.port_rows["new"] = 0
    arrays = _arrays(first.bank) + _arrays(first)
    assert arrays
    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 0.0


def test_repeated_compiles_preserve_each_array_identity():
    first = compile_assembly(sealed_box_lid())
    arrays = _arrays(first.bank) + _arrays(first)
    second = compile_assembly(sealed_box_lid())
    repeated = _arrays(second.bank) + _arrays(second)
    assert all(old is new for old, new in zip(arrays, repeated))


def test_clearing_the_cache_keeps_values_but_replaces_objects():
    first = compile_assembly(sealed_box_lid())
    expected = first.bank.frequency_hz.copy()
    clear_cache()
    second = compile_assembly(sealed_box_lid())
    assert second is not first
    assert second.bank.frequency_hz is not first.bank.frequency_hz
    np.testing.assert_array_equal(second.bank.frequency_hz, expected)
