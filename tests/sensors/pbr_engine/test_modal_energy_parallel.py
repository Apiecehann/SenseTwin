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
    modal_energy_objects,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError, audit_bank,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    source_key,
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


def test_shared_source_and_owner_audit_in_one_batch(native_lib):
    renderer = _renderer(native_lib)
    spy = _BatchSpy(renderer.native_batch)
    renderer.native_batch = spy
    pool = patch("concurrent.futures.ThreadPoolExecutor",
                 side_effect=AssertionError("Python energy pool used"))
    with pool:
        actual = _prepare(renderer, _observation((_source("a"), _source("b"))))
    assert not hasattr(modal_energy_objects, "ThreadPoolExecutor")
    (thread, jobs), = spy.calls
    assert thread == get_ident()
    assert len(jobs) == 2
    assert {job.kind for job in jobs} == {int(PbrJobKind.SHARED_WORK)}
    assert list(actual.meta["modal_energy"]) == ["A", "B"]
    assert list(actual.meta["source_energy"]) == [
        source_key(item) for item in actual.sources]


def test_shared_work_is_signed_and_order_independent(native_lib):
    renderer = _renderer(native_lib)
    a, b = _source("a", force=1.), _source("b", force=-2.)
    first = _prepare(renderer, _observation((a, b)))
    second = _prepare(renderer, _observation((b, a)))
    energy = first.meta["source_energy"]
    assert energy == second.meta["source_energy"]
    assert energy[source_key(first.sources[0])]["input_work_j"] < 0.
    assert energy[source_key(first.sources[1])]["input_work_j"] > 0.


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


def test_work_uses_opening_motion_and_only_owned_samples(native_lib):
    from sensetwin.sensors.audio.pbr_engine.render.friction_batch import (
        _bank_key, render_span,
    )
    from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
        modal_energy_totals,
    )

    renderer = _renderer(native_lib)
    obs = _observation((_source(),))
    first = _prepare(renderer, obs)
    part = first.sources[0].banks[0]
    renderer.modal_state = {_bank_key(part): np.array([[0.], [1.]])}
    token = render_span.set((200, 201))
    try:
        measured = _prepare(renderer, obs)
        assert measured.meta["modal_energy"]["A"]["opening_energy_j"] == .5
        assert measured.meta["modal_energy"]["A"]["audited_samples"] == 1
        totals = modal_energy_totals(measured.meta)
        assert totals["input_work_j"] < 0.
        assert totals["energy_balance_residual_j"] == pytest.approx(
            0., abs=1.e-15)
        np.testing.assert_array_equal(
            renderer.modal_state[_bank_key(part)], [[0.], [1.]])
        measured.render_raw(renderer, False)
        q, v = renderer.modal_state[_bank_key(part)]
        closing = 0.5 * ((2 * np.pi * 1000 * q[0]) ** 2 + v[0] ** 2)
        assert measured.meta["modal_energy"]["A"]["vibration_energy_j"] == (
            pytest.approx(closing, rel=1.e-13))
    finally:
        render_span.reset(token)


def test_simultaneous_sources_do_not_share_world_motion(native_lib):
    from dataclasses import replace
    from sensetwin.sensors.audio.pbr_engine.render.friction_bank import (
        FrictionBankPlan, FrictionSourcePlan,
    )

    renderer = _renderer(native_lib)
    bank = _bank()
    drive = np.ones((1, 1))
    a = FrictionBankPlan("A", bank, drive, members=("A",), world=0)
    b = replace(a, world=1, drive=-drive)
    first = FrictionSourcePlan(_source("a"), (a,), np.zeros(3), np.zeros(1),
                               0, "A", prescribed=True)
    second = replace(first, source=_source("b"), banks=(b,))
    _, meta = modal_energy_objects.prepare_energy_sources(
        renderer, (first, second), 1)
    assert len(meta["modal_energy"]) == 2
    assert all(r["input_work_j"] > 0. for r in meta["source_energy"].values())
