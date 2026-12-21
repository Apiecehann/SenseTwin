"""Verify component-local audits against independent native replays."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.native_interval import (
    measure_interval,
)
from sensetwin.sensors.audio.pbr_engine.render.native_linear import (
    measure_linear,
)
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession
from sensetwin.sensors.audio.pbr_engine.render.shared_work import Drive
from sensetwin.sensors.audio.pbr_engine.render.transmission import Transmission
from sensetwin.sensors.audio.strict_session import (
    PointEnergy, StrictRenderer, session_renderer,
)
from sensetwin.sensors.audio.system_audit import SystemAudit, SystemImbalance
from test_measured_point_scene import _record
from test_native_linear import BANKS, ONE, _link, _start, _step
from test_native_parity import native_lib
from test_point_scene import observations
from test_point_stream import _compare
from test_prefix_balance import A, B, LEFT, RIGHT, ROBOT
from test_transfer_audit import _render

N = 12


def _session(batch, enabled):
    return session_renderer(StrictRenderer(batch, audit_systems=enabled))


def test_session_and_replay(native_lib, observations):
    batch = NativeBatch(native_lib)
    plain = _session(batch, False)
    live = _session(batch, True)
    assert not plain.check_systems()["available"]
    assert not live.check_systems()["available"]
    first, second = (_record(obs, False) for obs in observations)
    rows, waves = [], []
    for start, obs in ((0, first), (960, second)):
        actual = _render(live, obs, start)
        np.testing.assert_array_equal(actual, _render(plain, obs, start))
        _compare(live.previous.verified, plain.previous.verified)
        assert plain.energy == live.energy
        assert live.check_systems()["available"]
        rows.extend(live.systems.rows)
        waves.append(actual)
    assert live.systems.checked == len(rows) > len(live.systems.rows)
    replay = _session(batch, True)
    combined = replace(first, point_bindings=(
        first.point_bindings + second.point_bindings))
    window = SimpleNamespace(start_sample=0, stop_sample=1920,
                             observation=combined)
    np.testing.assert_array_equal(replay.render(window, 0, 2),
                                  np.hstack(waves))
    assert replay.systems.rows == tuple(rows)


def test_only_explicit_check_raises(native_lib, observations, monkeypatch):
    batch = NativeBatch(native_lib)
    first, second = (_record(obs, False) for obs in observations)
    expected = _session(batch, False)
    _render(expected, first)
    wave = _render(expected, second, 960)
    session = RenderSession(_session(batch, True), ".", channels=2)
    _render(session.renderer, first)
    original = session.renderer.systems
    monkeypatch.setattr(Transmission, "parameter_j", property(lambda _: 0.))
    trial = session.trial_core()
    np.testing.assert_array_equal(_render(trial.renderer, second, 960), wave)
    assert session.renderer.systems is original
    retry = session.trial_core()
    np.testing.assert_array_equal(_render(retry.renderer, second, 960), wave)
    assert trial.renderer.systems == retry.renderer.systems
    session.accept_core(retry)
    with pytest.raises(SystemImbalance):
        session.renderer.check_systems()
    _compare(session.renderer.previous.verified, expected.previous.verified)


def _steps(results, opening=None):
    items = []
    for i, measurement in enumerate(results):
        if opening is None:
            opening = {k: 0. for k, _ in measurement.banks}
        state = SimpleNamespace(banks=tuple(opening.items()))
        step = SimpleNamespace(span=slice(i * N, (i + 1) * N),
                               opening=state, measurement=measurement)
        items.append(SimpleNamespace(verified=step))
        opening = {k: m.stored_j for k, m in measurement.banks}
    return items


def _record_links(*links):
    v = np.ones((1, N))
    drives = {}
    for link in links:
        for k, pickup in link.pickup.items():
            load = v * pickup[0]
            drives.setdefault(k, {})[link.event] = Drive(load, -.25 * load)
    return SimpleNamespace(length=N, links=links, drives=drives)


def _second(u, v):
    pickup = {u: np.ones(1), v: -np.ones(1)}
    return replace(_link(N), event=B, pickup=pickup)


def _row(audit, *banks):
    expected = tuple(sorted(banks))
    result, = [r for r in audit.rows if r.banks == expected]
    return result


def test_native_merges_splits_and_expiry(native_lib):
    batch = NativeBatch(native_lib)
    a, b = _link(N), _second(RIGHT, ROBOT)
    banks = {**BANKS, ROBOT: ONE}
    records = [_record_links(a), _record_links(a, b),
               _record_links(replace(b, active=5)), _record_links()]
    results = measure_linear(batch, banks, records, {})
    opening = {LEFT: _start(), RIGHT: 0., ROBOT: 0.}
    items = _steps(results, opening)
    audit = SystemAudit()
    blocks = []
    for item in items:
        audit = audit.advance([item], PointEnergy())
        assert audit.check()["available"]
        blocks.append(audit)
    first, merged, split, gap = blocks
    assert _row(first, ROBOT).energy == PointEnergy()
    assert len(_row(merged, *banks).contacts) == 2
    released = _row(split)
    assert released.energy.parameter == -released.opening_contact_j < 0.
    assert _row(split, LEFT).energy.normal == 0.
    assert _row(split, RIGHT, ROBOT).energy.parameter < 0.
    assert len(gap.rows) == 3
    assert all(r.energy.stored < r.opening_modal_j for r in gap.rows)


def test_disconnected_native_replay(native_lib):
    batch = NativeBatch(native_lib)
    other = (0, "other")
    banks = {**BANKS, ROBOT: ONE, other: ONE}
    a, b = _link(N), _second(ROBOT, other)
    full = measure_linear(batch, banks, [_record_links(a, b)], {})
    opening = {LEFT: _start(), RIGHT: 0., ROBOT: 0., other: 0.}
    items = _steps(full, opening)
    audit = SystemAudit().advance(items, PointEnergy())
    assert audit.check()["checked"] == 2
    for link in (a, b):
        selected = {k: banks[k] for k in link.pickup}
        alone, = measure_linear(batch, selected, [_record_links(link)], {})
        _compare_component(audit, alone, full[0], selected, opening)
    _corrupt_work(items)


def _compare_component(audit, alone, combined, selected, opening):
    for k in selected:
        np.testing.assert_array_equal(alone.terminal[k], combined.terminal[k])
    before = {k: opening[k] for k in selected}
    ref = SystemAudit().advance(_steps([alone], before), PointEnergy())
    assert ref.rows == (_row(audit, *selected),)
    row, = ref.rows
    assert row.energy.normal * row.energy.friction < 0.
    assert row.energy.contact_storage > 0.
    assert row.energy.contact_loss > 0.
    assert row.energy.radiation > 0.
    assert row.energy.loss > 0.


def _corrupt_work(items):
    step = items[0].verified
    rows = step.measurement.transmission.external
    rows[LEFT][0, -1] += .1
    rows[ROBOT][0, -1] -= .1
    total = PointEnergy().advance(step)
    aggregate = total.metrics(_start())
    assert abs(aggregate["energy_balance_residual_j"]) <= total.tolerance
    audit = SystemAudit().advance(items, PointEnergy())
    assert audit.failed == 2
    with pytest.raises(SystemImbalance) as caught:
        audit.check()
    assert caught.value.row in audit.rows
    rows.pop(ROBOT)
    partial = SystemAudit().advance(items, PointEnergy())
    assert partial.unavailable == partial.failed == 1
    with pytest.raises(SystemImbalance):
        partial.check()


def _isolated(lib):
    v = np.ones((1, N))
    banks = {LEFT: ONE, RIGHT: ONE}
    drives = {k: {A: Drive(v, v)} for k in banks}
    return measure_interval(NativeBatch(lib), banks, [drives, {}], [N, N])


@pytest.mark.parametrize("double", [False, True])
def test_radiation_and_negative_loss(native_lib, double):
    active, quiet = _isolated(native_lib)
    (_, modal), right = active.banks
    corrupt = replace(modal, radiated_j=2 * modal.radiated_j)
    if not double:
        total = modal.radiated_j + modal.loss_j
        corrupt = replace(modal, radiated_j=2 * total, loss_j=-total)
    active = active._replace(banks=((LEFT, corrupt), right))
    first, second = _steps((active, quiet))
    audit = SystemAudit().advance([first], PointEnergy())
    assert audit.failed == 1
    assert _row(audit, LEFT).nonnegative == double
    later = audit.advance([second], PointEnergy())
    assert all(r.passed for r in later.rows)
    with pytest.raises(SystemImbalance):
        later.check()


def test_omitted_parameter_and_missing_evidence(native_lib, monkeypatch):
    steps = [_step(N, _link(N)), _step(N, _link(N, stiffness=6.e8))]
    results = measure_linear(NativeBatch(native_lib), BANKS, steps, {})
    items = _steps(results, {LEFT: _start(), RIGHT: 0.})
    audit = SystemAudit().advance(items, PointEnergy())
    assert audit.check()["checked"] == 2
    assert audit.rows[-1].energy.parameter > 0.
    monkeypatch.setattr(Transmission, "parameter_j", property(lambda _: 0.))
    broken = SystemAudit().advance(items, PointEnergy())
    assert broken.failed == 1
    results[1].transmission.external.pop(LEFT)
    incomplete = SystemAudit().advance(items, PointEnergy())
    assert not incomplete.check()["available"]
    assert incomplete.unavailable == 1


def test_gap_in_carried_bank_and_contact_evidence(native_lib):
    steps = [_step(N, _link(N)), _step(N)]
    results = measure_linear(NativeBatch(native_lib), BANKS, steps, {})
    first, second = _steps(results, {LEFT: _start(), RIGHT: 0.})
    audit = SystemAudit().advance([first], PointEnergy())
    assert audit.check()["available"]
    opening = second.verified.opening.banks
    second.verified.opening.banks = opening[:1]
    assert not audit.advance([second], PointEnergy()).check()["available"]
    second.verified.opening.banks = opening
    results[1].transmission.opening.clear()
    assert not audit.advance([second], PointEnergy()).check()["available"]


def test_missing_measurement_preserves_pressure(monkeypatch):
    from sensetwin.sensors.audio import strict_session
    from tests.sensors.audio.test_strict_session import (
        Observer, OnlinePBR, Sensor, _captures, _control, _read, _solver,
    )

    monkeypatch.setattr(strict_session, "render_measured_interval", _solver)
    renderer = StrictRenderer(object(), audit_systems=True)
    client = OnlinePBR(Observer(), (Sensor(), Sensor()), 0, renderer)
    _read(client, _control(_captures(1)[0]))
    history = client.session.renderer
    assert history.systems.unavailable == 6
    assert not history.check_systems()["available"]
