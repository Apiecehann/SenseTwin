"""Soft patch evidence, joint funding and causal radiation."""

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Infeasible, State, Trial, Work,
)
from sensetwin.sensors.audio.pbr_engine.physics.soft_response import (
    Fracture, Motion, Slip, stored,
)
from sensetwin.sensors.audio.pbr_engine.render.air_pumping import (
    Scene as AirScene,
)
from sensetwin.sensors.audio.pbr_engine.render.soft_response import (
    Scene, patch_mode, replay, step,
)
from test_air_pumping import END, PUMP
from test_prefix_balance import A, LEFT, bind, point

DT = 1 / 48000
MODE = patch_mode(resolve_si_material("paper"), .003, .0001, 800.)
INITIAL = State(0., ((LEFT, 0.),))
SCENE = Scene(AirScene(INITIAL, ()), LEFT, A, MODE)
TRIAL = Trial(0, DT, (), ())
REST = Motion(0., (Slip(0, 0., 0.),), 0., 0., 0.)
LOAD = replace(REST, compression_j=1e-6)
FOLD = replace(REST, strain_change=-.08, strain_work_j=1e-6)
BOUND = bind([point(normal=-1e-6)], dt=DT)


def test_no_contact_and_static_press():
    quiet = step(SCENE, bind([], dt=DT), TRIAL, None)
    assert not any(quiet.waves)
    pressed = step(SCENE, BOUND, TRIAL, LOAD)
    assert not any(pressed.waves)
    assert pressed.pulses == ()
    assert pressed.scene.air.state.compression == ((A, 1e-6),)
    binding = bind([], [point()], dt=DT)
    held = step(pressed.scene, binding, Trial(1, 2*DT, (), ()), LOAD)
    assert not any(held.waves)


def test_local_signed_slip_and_stick():
    binding = bind([point(slide=-1e-6)], dt=DT)
    left = replace(REST, slips=(Slip(0, -1e-5, 1e-6),))
    right = replace(REST, slips=(Slip(0, 1e-5, 1e-6),))
    a = step(SCENE, binding, TRIAL, left)
    b = step(SCENE, binding, TRIAL, right)
    assert a.waves.slip == -b.waves.slip < 0.
    assert a.trial == b.trial
    assert a.trial.banks[0][1].sources == ((A, Work(0., 1e-6)),)
    with pytest.raises(ValueError, match="without motion"):
        step(SCENE, binding, TRIAL, REST)
    assert not step(SCENE, BOUND, TRIAL, REST).waves.slip


def test_multiple_points_keep_positive_work_as_debit():
    binding = bind([point(slide=-1e-6), point(1, slide=1e-7)], dt=DT)
    motion = replace(REST, slips=(Slip(0, .001, 1e-6), Slip(1, -.001, 0.)))
    with pytest.raises(Infeasible):
        step(SCENE, binding, TRIAL, motion)


def test_bend_and_sudden_fold_do_not_tear():
    bend = replace(FOLD, strain_change=.001, strain_work_j=1e-9)
    gentle = step(SCENE, BOUND, TRIAL, bend)
    snap = step(SCENE, BOUND, TRIAL, FOLD)
    assert snap.waves.strain < 0 < gentle.waves.strain
    assert abs(snap.waves.strain) > gentle.waves.strain
    assert snap.waves.fracture == gentle.waves.fracture == 0.
    crack = replace(REST, fracture=Fracture(1e-10, 1e-7))
    torn = step(SCENE, BOUND, TRIAL, crack)
    assert torn.waves.fracture > 0 == torn.waves.strain
    with pytest.raises(Infeasible):
        step(SCENE, BOUND, TRIAL, replace(FOLD, fracture=crack.fracture))


def test_release_free_decay_replay_and_prefix_energy():
    binding = bind([point(normal=-1e-6)], [point()], [], dt=DT)
    records = (
        (binding, TRIAL, LOAD),
        (binding, Trial(1, 2*DT, (), ()), replace(REST, release_j=1e-6)),
        (binding, Trial(2, 3*DT, (), ()), None),
    )
    first = step(SCENE, *records[0])
    second = step(first.scene, *records[1])
    third = step(second.scene, *records[2])
    assert tuple(replay(SCENE, records)) == (first, second, third)
    assert second.waves.release < 0 and third.waves.release < 0
    remaining = 1e-6
    for item in (second, third):
        modal = item.trial.banks[0][1]
        assert stored(item.waves) == modal.radiated_j > 0.
        remaining -= modal.loss_j + modal.radiated_j
        assert remaining == pytest.approx(modal.stored_j, abs=1e-20)


def test_air_shares_normal_budget_and_retry():
    scene = replace(SCENE, air=AirScene(INITIAL, (PUMP,)))
    with pytest.raises(Infeasible):
        step(scene, BOUND, TRIAL, LOAD, (END,))
    with pytest.raises(Infeasible):
        step(scene, BOUND, TRIAL, FOLD, (END,))
    result = step(scene, BOUND, TRIAL, REST, (END,))
    assert result.pulses[0].radiated_j > 0
    assert not any(result.waves)


def test_vent_and_vibration_share_local_slip():
    pump = replace(PUMP, mechanism="friction")
    scene = replace(SCENE, air=AirScene(INITIAL, (pump,)))
    binding = bind([point(slide=-1e-6)], dt=DT)
    full = replace(REST, slips=(Slip(0, .001, 1e-6),))
    with pytest.raises(Infeasible):
        step(scene, binding, TRIAL, full, (END,))
    with pytest.raises(ValueError, match="local slide"):
        step(scene, BOUND, TRIAL, full, (END,))
    part = replace(REST, slips=(Slip(0, .001, 5e-7),))
    result = step(scene, binding, TRIAL, part, (END,))
    assert result.pulses[0].radiated_j > 0
    assert result.waves.slip > 0


def test_requirements():
    with pytest.raises(ValueError):
        Fracture(0., 1.)
    with pytest.raises(ValueError):
        replace(REST, strain_work_j=.001)
    with pytest.raises(ValueError):
        patch_mode(resolve_si_material("paper"), 0., .001, 100.)


@pytest.mark.parametrize("motion", [
    None, replace(REST, release_j=1e-6), replace(REST, slips=()),
])
def test_missing_evidence(motion):
    with pytest.raises(ValueError):
        step(SCENE, BOUND, TRIAL, motion)
