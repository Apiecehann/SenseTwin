"""Newton contact impulses map onto explicit acoustic support ports."""
from __future__ import annotations

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.newton_contact import measured_preloads
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObject
from sensetwin.sim.backends.newton_contact_force import (
    NewtonContactSample,
    NewtonContactTrace,
)

_DT = 0.001
_POINTS = ((-0.1, -0.1, 0.0), (-0.1, 0.1, 0.0),
           (0.1, -0.1, 0.0), (0.1, 0.1, 0.0))


def _sample(point, load, step, time_s, sequence):
    impulse = (0.0, 0.0, load * _DT)
    return NewtonContactSample(
        sequence, step, time_s, _DT, 0, 0, 1, 0, 1,
        point, point, point, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0), tuple(item / _DT for item in impulse),
        (0.0, 0.0, 0.0), impulse, (0.0, 0.0, 0.0),
    )


def _trace(samples, substeps=2):
    return NewtonContactTrace(
        tuple(samples), ("A.shape", "bench.shape"),
        ("A", "bench"), substeps, substeps * _DT, 0)


def _objects():
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point, radius_m=0.01)
        for index, point in enumerate(_POINTS)
    )
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.4, 0.3, 0.005),
        boundary="free", thickness_m=0.005, ports=ports,
    )
    refs = tuple(f"plate.{port.id}" for port in ports)
    scene = AssemblySpec(
        (element,), (), contact_ports=refs, support_ports=refs)
    return GroupObject("A", scene, 0.2), GroupObject("bench", scene, 0.2)


def _measure(trace, event_time_s=0.002, physics_tick_s=0.002, frame=None):
    return measured_preloads(
        _objects(), trace, event_time_s=event_time_s,
        physics_tick_s=physics_tick_s, world=0,
        shape_members={0: "A", 1: "bench"},
        capture_radius_m=0.01, frame=frame)


def test_contact_torque_alias_states_its_reference_point():
    sample = _sample(_POINTS[0], 10.0, 0, 0.0, 0)
    assert sample.torque_on_body0_contact_nm == sample.torque_on_body0_com_nm


def test_four_eccentric_contacts_keep_their_individual_loads():
    loads = (10.0, 20.0, 40.0, 50.0)
    samples = [
        _sample(point, load, step, step * _DT, step * 4 + index)
        for step in range(2)
        for index, (point, load) in enumerate(zip(_POINTS, loads))
    ]
    values = _measure(_trace(samples))
    assert [value.normal_force_n for value in values] == pytest.approx(loads)
    assert all(value.window_end_s == pytest.approx(0.002) for value in values)


def test_multiple_manifold_points_sum_before_division():
    point = _POINTS[0]
    samples = [
        _sample(point, 10.0, step, step * _DT, step * 2 + half)
        for step in range(2) for half in range(2)
    ]
    values = _measure(_trace(samples))
    assert len(values) == 1
    assert values[0].normal_force_n == pytest.approx(20.0)


def test_one_substep_pulse_is_not_smoothed():
    sample = _sample(_POINTS[0], 1000.0, 0, 0.0, 0)
    value = _measure(_trace((sample,), substeps=1),
                     event_time_s=0.001, physics_tick_s=0.001)[0]
    assert value.duration_s == pytest.approx(0.001)
    assert value.normal_force_n == pytest.approx(1000.0)


def test_a_group_contact_without_a_port_mapping_is_rejected():
    sample = _sample((0.5, 0.5, 0.0), 10.0, 0, 0.0, 0)
    with pytest.raises(ValueError, match="no support-port"):
        _measure(_trace((sample,), substeps=1),
                 event_time_s=0.001, physics_tick_s=0.001)


def test_contact_torque_is_not_translated_to_the_body_com():
    sample = replace(
        _sample(_POINTS[0], 10.0, 0, 0.0, 0),
        body0_com_world_m=(5.0, 6.0, 7.0),
        torque_impulse_on_body0_nms=(0.001, -0.002, 0.003),
    )
    value = _measure(_trace((sample,), substeps=1),
                     event_time_s=0.001, physics_tick_s=0.001)[0]
    assert value.torque_nm == pytest.approx((-1.0, 2.0, -3.0))


def test_independent_lever_does_not_invent_a_contact_couple():
    sample = replace(
        _sample(_POINTS[0], 10.0, 0, 0.0, 0),
        body0_com_world_m=(5.0, 6.0, 7.0),
    )
    value = _measure(_trace((sample,), substeps=1),
                     event_time_s=0.001, physics_tick_s=0.001)[0]
    assert value.torque_nm == pytest.approx((0.0, 0.0, 0.0))


def test_pure_couple_is_independent_of_contact_and_com_positions():
    sample = replace(
        _sample(_POINTS[0], 10.0, 0, 0.0, 0),
        body0_com_world_m=(5.0, 6.0, 7.0),
        torque_impulse_on_body0_nms=(0.001, -0.002, 0.003),
    )
    moved = replace(
        sample, point0_world_m=(0.2, 0.3, 0.4),
        point1_world_m=(0.2, 0.3, 0.4),
        body0_com_world_m=(-5.0, -6.0, -7.0),
    )
    values = tuple(
        _measure(_trace((item,), substeps=1),
                 event_time_s=0.001, physics_tick_s=0.001)[0]
        for item in (sample, moved)
    )
    assert values[0].torque_nm == pytest.approx((-1.0, 2.0, -3.0))
    assert values[1].torque_nm == pytest.approx(values[0].torque_nm)


def test_contact_torque_is_transformed_with_the_group_frame():
    from sensetwin.sensors.audio.newton_contact import GroupFrame

    frame = GroupFrame((1.0, 2.0, 3.0),
                       ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    world_point = (0.9, 2.1, 3.0)
    sample = replace(
        _sample(world_point, 10.0, 0, 0.0, 0),
        torque_impulse_on_body0_nms=(0.001, 0.0, 0.0),
    )
    value = _measure(_trace((sample,), substeps=1), frame=frame,
                     event_time_s=0.001, physics_tick_s=0.001)[0]
    assert value.torque_nm == pytest.approx((0.0, -1.0, 0.0))


def test_worlds_are_not_mixed_into_one_preload():
    first = _sample(_POINTS[0], 10.0, 0, 0.0, 0)
    second = replace(_sample(_POINTS[0], 999.0, 0, 0.0, 1), world=1)
    value = _measure(_trace((first, second), substeps=1),
                     event_time_s=0.001, physics_tick_s=0.001)[0]
    assert value.normal_force_n == pytest.approx(10.0)


def test_missing_substeps_in_the_static_window_are_rejected():
    sample = _sample(_POINTS[0], 10.0, 1, _DT, 0)
    with pytest.raises(ValueError, match="missing contact substeps"):
        _measure(_trace((sample,), substeps=2))
