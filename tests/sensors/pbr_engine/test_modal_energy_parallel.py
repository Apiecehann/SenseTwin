"""Concurrency and ordering contracts for independent modal energy audits."""
from __future__ import annotations

from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_friction_render import (
    _bank, _observation, _prepare, _renderer, _source,
)
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.render import (
    modal_energy, modal_energy_objects,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap, _audit_workers, _object_audits, source_key,
)


def test_audit_worker_override_defaults_validates_and_caps(monkeypatch):
    monkeypatch.delenv("SENSETWIN_ENERGY_AUDIT_WORKERS", raising=False)
    assert _audit_workers() == 1
    monkeypatch.setenv("SENSETWIN_ENERGY_AUDIT_WORKERS", "9")
    assert _audit_workers() == 4
    for value in ("0", "-1", "invalid"):
        monkeypatch.setenv("SENSETWIN_ENERGY_AUDIT_WORKERS", value)
        with pytest.raises(ValueError, match="positive integer"):
            _audit_workers()


def test_single_audit_item_avoids_executor(monkeypatch):
    monkeypatch.setenv("SENSETWIN_ENERGY_AUDIT_WORKERS", "4")
    with patch.object(modal_energy_objects, "ThreadPoolExecutor") as executor:
        result = modal_energy_objects._parallel_map(
            lambda value: value + 1, (1,))
    executor.assert_not_called()
    assert result == [2]


def test_source_fits_audit_concurrently_in_deterministic_order(
        native_lib, monkeypatch):
    monkeypatch.setenv("SENSETWIN_ENERGY_AUDIT_WORKERS", "2")
    renderer = _renderer(native_lib)
    observation = _observation((_source("a"), _source("b")))
    expected = _prepare(renderer, observation)
    barrier = Barrier(2, timeout=5)
    source_audit = modal_energy_objects._source_audit

    def concurrent_audit(*args):
        barrier.wait()
        return source_audit(*args)

    with patch.object(modal_energy_objects, "_source_audit",
                      side_effect=concurrent_audit):
        actual = _prepare(renderer, observation)
    assert [source_key(item) for item in actual.sources] == [
        source_key(item) for item in expected.sources]
    assert actual.meta == expected.meta
    for left, right in zip(actual.sources, expected.sources):
        assert left.scale == right.scale
        for left_bank, right_bank in zip(left.banks, right.banks):
            np.testing.assert_array_equal(left_bank.drive, right_bank.drive)


def test_object_audits_run_concurrently_in_group_order(native_lib, monkeypatch):
    monkeypatch.setenv("SENSETWIN_ENERGY_AUDIT_WORKERS", "2")
    renderer = _renderer(native_lib)
    bank = _bank()

    def source(owner):
        plan = SimpleNamespace(
            owner=owner, members=(owner,), identity=object(), bank=bank,
            drive=np.ones((1, 4)), start=0)
        return SimpleNamespace(banks=(plan,))

    sources = (source("A"), source("B"))
    owners = OwnerMap(sources)
    expected = _object_audits(renderer, sources, owners)
    barrier = Barrier(2, timeout=5)
    audit_bank = modal_energy_objects.audit_bank

    def concurrent_audit(*args):
        barrier.wait()
        return audit_bank(*args)

    with patch.object(modal_energy_objects, "audit_bank",
                      side_effect=concurrent_audit):
        actual = _object_audits(renderer, sources, owners)
    assert list(actual) == list(expected) == ["A", "B"]
    assert actual == expected


def test_lazy_native_binding_is_cached_across_parallel_audits(native_lib):
    renderer = _renderer(native_lib)
    first = modal_energy_objects.audit_bank(
        renderer, _bank(), np.ones((1, 4)))
    second = modal_energy_objects.audit_bank(
        renderer, _bank(), np.ones((1, 4)))
    assert first == second
    cached = renderer._modal_energy_export
    assert modal_energy._energy_export(renderer) is cached
