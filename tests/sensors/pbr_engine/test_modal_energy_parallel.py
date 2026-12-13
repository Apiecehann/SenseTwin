"""Native dispatch, ordering, and equivalence contracts for energy audits."""
from __future__ import annotations

from threading import get_ident
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_friction_render import (
    _bank, _observation, _prepare, _renderer, _source,
)
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.render import (
    modal_energy_batch, modal_energy_objects,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyAudit, ModalEnergyError, audit_bank, audit_bank_checkpoints,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap, _group_source_results, _object_audits, source_key,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind,
)


class _BatchSpy:
    def __init__(self, batch):
        self.batch = batch
        self.calls = []

    def run(self, jobs):
        jobs = tuple(jobs)
        self.calls.append((get_ident(), jobs))
        return self.batch.run(jobs)


def _status_batch(code):
    def run(jobs, count, options, statuses):
        assert count == 1
        statuses[0] = code
        return 0

    return NativeBatch(SimpleNamespace(sdt_pbr_run_jobs=run))


def _assert_metadata_close(actual, expected):
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key, value in expected.items():
            _assert_metadata_close(actual[key], value)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert actual == pytest.approx(expected, rel=2.0e-13, abs=1.0e-15)
    else:
        assert actual == expected


def test_source_and_owner_audits_use_two_caller_thread_batches(
        native_lib, monkeypatch):
    monkeypatch.setenv("SENSETWIN_ENERGY_AUDIT_WORKERS", "invalid")
    renderer = _renderer(native_lib)
    spy = _BatchSpy(renderer.native_batch)
    renderer.native_batch = spy
    caller = get_ident()
    prepared_threads = []
    prepare = modal_energy_batch._prepare_audit

    def caller_prepare(spec):
        prepared_threads.append(get_ident())
        return prepare(spec)

    pool = patch("concurrent.futures.ThreadPoolExecutor",
                 side_effect=AssertionError("Python energy pool used"))
    with pool, patch.object(modal_energy_batch, "_prepare_audit",
                            side_effect=caller_prepare):
        actual = _prepare(renderer, _observation((_source("a"), _source("b"))))

    assert not hasattr(modal_energy_objects, "ThreadPoolExecutor")
    assert len(spy.calls) == 2
    assert [thread for thread, _jobs in spy.calls] == [caller, caller]
    assert prepared_threads and set(prepared_threads) == {caller}
    first, second = (jobs for _thread, jobs in spy.calls)
    assert len(first) == 4 and len(second) == 2
    assert {job.kind for job in first + second} == {
        int(PbrJobKind.FORCED_SPARSE_SUMMARY)}
    assert spy.batch.parallelism == 8
    assert list(actual.meta["modal_energy"]) == ["A", "B"]


def test_descriptor_ordinals_reconstruct_each_source_in_insertion_order():
    audits = [ModalEnergyAudit(input_work=float(index)) for index in range(4)]
    results = [(audit, None) for audit in audits]
    grouped = _group_source_results(results, (1, 0, 1, 0), 2)
    assert grouped == [[audits[1], audits[3]], [audits[0], audits[2]]]


def test_object_audits_submit_one_ordered_batch(native_lib):
    renderer = _renderer(native_lib)
    spy = _BatchSpy(renderer.native_batch)
    renderer.native_batch = spy
    bank = _bank()

    def source(owner):
        plan = SimpleNamespace(
            owner=owner, members=(owner,), identity=object(), bank=bank,
            drive=np.ones((1, 4)), start=0)
        return SimpleNamespace(banks=(plan,))

    sources = (source("A"), source("B"))
    actual = _object_audits(renderer, sources, OwnerMap(sources))
    assert list(actual) == ["A", "B"]
    assert len(spy.calls) == 1
    assert len(spy.calls[0][1]) == 2


@pytest.mark.parametrize("code,message", [
    (-1, "job 0 rejected input"),
    (-2, "job 0 failed with code -2"),
    (-99, "job 0 failed with code -99"),
])
def test_native_status_mapping_preserves_modal_energy_error(code, message):
    renderer = SimpleNamespace(native_batch=_status_batch(code))
    with pytest.raises(ModalEnergyError, match=message):
        audit_bank(renderer, _bank(), np.ones((1, 4)))


def test_missing_native_batch_has_no_energy_fallback():
    renderer = SimpleNamespace(native_batch=None)
    message = "native_batch.*run|NoneType.*run"
    with pytest.raises(ModalEnergyError, match=message):
        audit_bank(renderer, _bank(), np.ones((1, 4)))
