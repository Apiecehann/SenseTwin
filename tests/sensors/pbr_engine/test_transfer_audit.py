"""Compare accepted point histories against independent Newton endpoints."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_point_binding import _freeze
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.strict_session import (
    StrictRenderer, session_renderer,
)
from sensetwin.sensors.audio.transfer_audit import (
    MechanicalEvent, MechanicalState, TransferExcess, TransferWindow,
    capture_id,
)
from test_measured_point_scene import _record
from test_native_parity import native_lib
from test_point_scene import observations
from test_point_stream import _compare
from test_point_trial import scene


def _history(lib, window=None):
    renderer = StrictRenderer(NativeBatch(lib), "summary", window)
    return session_renderer(renderer)


def _render(history, obs, start=0):
    span = SimpleNamespace(start_sample=start, stop_sample=start + 960,
                           observation=obs)
    return history.render(span, start, 2)


def _event(window, bindings, before, after):
    return MechanicalEvent(
        window=window, interaction=(0, (0, 1)),
        captures=tuple(map(capture_id, bindings)), frame="newton_world",
        work_convention="positive_into_system", measured=True,
        boundary="pair_including_recoverable_storage", isolated=True,
        opening=MechanicalState(before, 0., 0.),
        closing=MechanicalState(after, 0., 0.),
        external_work_j=0., uncertainty_j=1.e-15)


def _rebind(binding, **updates):
    values = binding.contact_points()
    values.update(updates)
    columns = tuple(_freeze(k, v) for k, v in values.items())
    return replace(binding, columns=columns)


def _impact(obs, restitution):
    # Equal, opposite 1 N loads over one substep. Both bodies start
    # with equal inward speed and leave with the prescribed restitution.
    first, second = obs.point_bindings
    data = first.contact_points()
    a, b = obs.group_objects
    assert a.mass_kg == b.mass_kg
    speed = data["duration_s"][0] / (a.mass_kg * (1 + restitution))
    pre = np.zeros((6, 3))
    pre[0, 2] = 2 * speed
    force = np.zeros_like(pre)
    force[0, 2] = -1.
    changed = _rebind(first, force_on_body0_world_n=force,
                      relative_velocity_m_s=pre,
                      post_relative_velocity_m_s=-restitution * pre)
    energy = a.mass_kg * speed**2
    event = _event(TransferWindow(0, 80), (changed,), energy,
                   energy * restitution**2)
    return replace(obs, point_bindings=(changed, second)), event


@pytest.mark.parametrize("restitution", [0., 1.])
def test_independent_collision(native_lib, observations, restitution):
    obs, event = _impact(_record(observations[0], False), restitution)
    plain = _history(native_lib)
    debug = _history(native_lib, event.window)
    expected = _render(plain, obs)
    actual = _render(debug, obs)
    assert not plain.check_transfer(event)["available"]
    assert not debug.check_transfer()["available"]
    result = _check(debug, event, restitution)
    assert result["available"]
    assert result["vibration_input_j"] > result["radiated_energy_j"] > 0
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(debug.acquisition_pa, plain.acquisition_pa)
    _compare(debug.previous.verified, plain.previous.verified)
    assert plain.energy == debug.energy
    assert plain.report == debug.report


def _check(history, event, restitution):
    if not restitution:
        result = history.check_transfer(event)
        assert result["mechanical_loss_j"] == event.opening.kinetic_j
        return result
    with pytest.raises(TransferExcess) as caught:
        history.check_transfer(event)
    result = caught.value.result
    assert result["mechanical_loss_j"] == 0.
    assert result["excess_j"] > result["tolerance_j"]
    return result


def test_storage_and_external_work(native_lib, observations):
    first, last = (_record(o, False) for o in observations)
    span = TransferWindow(80, 1920)
    debug = _history(native_lib, span)
    event = _event(span, first.point_bindings + last.point_bindings, 1., 1.)
    event = replace(event, opening=MechanicalState(1., -.4, .25),
                    closing=MechanicalState(1., -.3, .2),
                    external_work_j=.2)
    _render(debug, first)
    assert not debug.check_transfer(event)["available"]
    _render(debug, last, 960)
    result = debug.check_transfer(event)
    assert result["mechanical_loss_j"] == pytest.approx(.15)
    assert result["contact_storage_change_j"] < 0.
    assert result["opening_modal_j"] > 0.
    assert result["parameter_work_j"] < 0.
    combined = result["input_work_j"] + result["parameter_work_j"]
    assert result["vibration_input_j"] == combined
    residual = abs(result["energy_balance_residual_j"])
    assert residual <= result["balance_tolerance_j"]
    assert not debug.check_transfer(replace(event, captures=()))["available"]


def test_incomparable_never_asserts(native_lib, observations):
    obs, event = _impact(_record(observations[0], False), 1.)
    history = _history(native_lib, event.window)
    _render(history, obs)
    updates = (
        dict(isolated=False), dict(measured=False), dict(boundary="rigid"),
        dict(window=TransferWindow(0, 160)), dict(frame="body"),
        dict(work_convention="positive_out"), dict(interaction=(1, (0, 1))),
        dict(external_work_j=None), dict(uncertainty_j=-1.),
        dict(closing=MechanicalState(0., 0., float("nan"))),
        dict(opening=MechanicalState(0., 0., None)))
    for fields in updates:
        result = history.check_transfer(replace(event, **fields))
        assert not result["available"]
    uncertain = replace(event, uncertainty_j=.01)
    assert history.check_transfer(uncertain)["available"]


def test_prediction_and_isolation(native_lib, scene):
    from test_point_recovery import _inputs, _render as recover

    items = recover(NativeBatch(native_lib), scene, _inputs((48, 8)))
    bindings = tuple(item.normals.binding for item in items)
    assert bindings[1].clock[0].predictions
    assert bindings[2].clock[0].faults
    span = TransferWindow(0, 72)
    event = _event(span, bindings, 0., 0.)
    report = _history(native_lib, span).transfer.advance(items)
    assert report.captures == event.captures
    assert report.end == span.stop
    assert not report.check(event)["available"]


def test_multiple_interactions(native_lib, scene):
    from test_point_recovery import _raw
    from test_point_stream import _observation, render_point_interval
    from test_point_trial import _data

    obs = _observation(scene, _data())
    binding, = obs.point_bindings
    poses = _raw(1, 0)["body_pose_pre"]
    binding = _rebind(binding, body_pose_pre=np.repeat(poses, 2, axis=0))
    obs.point_bindings = (binding,)
    items = render_point_interval(NativeBatch(native_lib), obs, {0: scene})
    span = TransferWindow(48000, 48750)
    event = _event(span, (binding,), 0., 0.)
    report = _history(native_lib, span).transfer.advance(items)
    assert len(report.interactions) == 2
    assert not report.check(event)["available"]


def _rigid(member):
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        AssemblySpec, ElementSpec, JunctionSpec,
    )

    # Constrain a single elastic coordinate against its rigid footing.
    # The remaining free translations and rotations store no strain.
    point = member.spec.elements[0].ports[0]
    seat = replace(point, id="seat", footing=True)
    block = ElementSpec(
        "face", "solid", "hardwood", (.1, .08, .04), max_modes=1,
        rigid_body=True, vector_traction=True, ports=(point, seat))
    holds = tuple(JunctionSpec(
        p.id, "glue", ("face." + p.id, "Fixed." + p.id))
        for p in (point, seat))
    spec = AssemblySpec((block,), holds, contact_ports=("face.p",))
    return replace(member, spec=spec)


def test_zero_modes_positive_rigid_work(native_lib, observations):
    obs = _record(observations[0], False)
    v = np.zeros((6, 3))
    v[:, 2] = -5.847e-6 / .02
    points = tuple(_rebind(b, relative_velocity_m_s=v,
                           post_relative_velocity_m_s=v)
                   for b in obs.point_bindings)
    members = tuple(map(_rigid, obs.group_objects))
    obs = replace(obs, point_bindings=points, group_objects=members)
    span = TransferWindow(0, 960)
    debug = _history(native_lib, span)
    assert not _render(debug, obs).any()
    banks = debug.previous.verified.basis.values()
    assert all(not len(c.bank.mass_kg) for c in banks)
    pair, = debug.report.result()["pairs"]
    assert pair["net_j"] == pytest.approx(5.847e-6)
    result = debug.check_transfer()
    assert not result["available"]
    assert result["input_work_j"] == result["radiated_energy_j"] == 0.
