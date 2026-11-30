"""The instance config: what a process owns, and the check that a task's requirement is met.

Two properties are worth pinning here, and both are about *ownership* rather than about numbers:

* the resolution, the width, the seed, the device and the capture flag are written by **one** object
  (:class:`runtime.cfg.InstanceCfg`), so a run record and a built simulation cannot disagree about what was run, and a
  task config cannot smuggle a second opinion in;
* a task's requirement is *checked* against the supply. A 120 Hz arm — 2.5 samples per period of this task's
  contact, 32 % faster and a tie on the grasp — is not merely undefaulted here, it is a preset this task refuses. A
  judgement that lives only in a docstring is one a later edit can walk past.
"""

from __future__ import annotations

import json

import pytest

from runtime.cfg import (
    DEFAULT_PHYSICS_PRESET,
    PHYSICS_PRESETS,
    InstanceCfg,
    InstanceSpecError,
    PhysicsPreset,
)
from tasks.cfg import PhysicsRequirementCfg
from tasks.move_cup.cfg import CONTROL_HZ, CONTACT_FREQUENCY, MoveCupCfg, MoveCupPlayCfg


def test_a_bare_task_config_is_the_default_instance_and_nothing_else():
    """A task config has to stay runnable on its own — every diagnostic builds one — so it applies the default instance.

    The numbers are asserted *through* the instance rather than as literals: if the default instance changes, this test
    is supposed to follow it, and what it is really pinning is that the two agree.
    """
    instance = InstanceCfg()
    cfg = MoveCupCfg()
    preset = instance.preset()

    assert (DEFAULT_PHYSICS_PRESET, instance.physics_preset) == ("precise", "precise")
    assert float(cfg.sim.dt) == pytest.approx(preset.physics_dt)
    assert int(cfg.decimation) == preset.decimation
    assert int(cfg.sim.physics.num_substeps) == preset.num_substeps
    assert cfg.scene.num_envs == instance.num_envs == 1, "a task config describes one environment"
    assert cfg.seed == instance.seed
    assert cfg.sim.device == instance.device
    assert bool(cfg.sim.physics.use_cuda_graph) is instance.cuda_graph


def test_the_task_config_does_not_carry_the_resolution_or_the_width():
    """The fields that belong to the simulation are not on the task, so there is no second place to set them."""
    cfg = MoveCupCfg()

    assert not hasattr(cfg, "physics_preset"), "the preset name is the instance's"
    assert hasattr(cfg, "physics_requirement"), "the task declares what it needs instead"
    assert cfg.physics_requirement.control_hz == CONTROL_HZ
    assert cfg.physics_requirement.contact_hz == CONTACT_FREQUENCY
    assert cfg.physics_requirement.min_contact_samples > 0.0
    assert cfg.physics_requirement.max_solver_us is not None


def test_apply_writes_the_instance_and_does_not_leak_into_the_next_config():
    """`configclass` deep-copies nested defaults per instance, which is what makes mutating a built config safe."""
    cheap = InstanceCfg(physics_preset="approximate", num_envs=64, seed=11, cuda_graph=False).apply(MoveCupCfg())

    assert float(cheap.sim.dt) == pytest.approx(1.0 / 300.0)
    assert (int(cheap.decimation), int(cheap.sim.physics.num_substeps)) == (10, 20)
    assert (cheap.scene.num_envs, cheap.seed) == (64, 11)
    assert bool(cheap.sim.physics.use_cuda_graph) is False

    fresh = MoveCupCfg()
    assert float(fresh.sim.dt) == pytest.approx(1.0 / 600.0), "a second config inherited the cheap resolution"
    assert fresh.scene.num_envs == 1 and fresh.seed == 7


def test_the_preset_holds_the_control_rate_by_construction():
    """The controller is written per control step, so a preset that moved the rate would be a different controller."""
    for preset in PHYSICS_PRESETS.values():
        assert preset.control_hz == CONTROL_HZ
        assert preset.control_dt == pytest.approx(1.0 / CONTROL_HZ)
        assert preset.decimation == round(preset.physics_hz / CONTROL_HZ)
        assert preset.num_substeps == max(1, round(preset.physics_dt / preset.solver_dt))


def test_a_requirement_the_preset_cannot_meet_is_refused_with_the_numbers_in_it():
    """The check names the numbers a preset fails on, so its message has to be readable on its own."""
    requirement = MoveCupCfg().physics_requirement
    instance = InstanceCfg()

    # Both shipped settings satisfy this task, which is the whole claim behind shipping two.
    assert instance.violations({"slot": requirement}) == ()
    assert InstanceCfg(physics_preset="approximate").violations({"slot": requirement}) == ()

    # The cheap arm: 120 Hz samples this task's ~48 Hz contact 2.5 times per period.
    coarse = PhysicsPreset(name="coarse", physics_hz=120.0, solver_us=166.7)
    found = instance.violations({"slot": requirement}, preset=coarse)
    assert len(found) == 1
    assert "2.50" in found[0] and "6" in found[0], found

    # Off the plateau in the other direction: the step itself is too coarse for this contact.
    slow = PhysicsPreset(name="slow", physics_hz=600.0, solver_us=400.0)
    found = instance.violations({"slot": requirement}, preset=slow)
    assert found and "400" in found[0], found

    # A preset that held a different control rate is refused before any of that matters.
    other_rate = PhysicsPreset(name="fast", physics_hz=600.0, solver_us=166.7, control_hz=60.0)
    found = instance.violations({"slot": requirement}, preset=other_rate)
    assert found and "60" in found[0], found


def test_verify_names_the_slot_that_asked_and_an_unknown_preset_names_what_exists():
    requirement = MoveCupCfg().physics_requirement
    with pytest.raises(InstanceSpecError) as caught:
        InstanceCfg().verify({"arm-a": requirement}, preset=PhysicsPreset("coarse", 120.0, 166.7))
    assert "arm-a" in str(caught.value)

    with pytest.raises(InstanceSpecError) as caught:
        InstanceCfg(physics_preset="fast").preset()
    assert "approximate" in str(caught.value) and "precise" in str(caught.value)


def test_a_task_with_no_measured_contact_bound_accepts_any_resolution():
    """The requirement is opt-in: a task that has not measured a contact must not inherit this task's numbers."""
    loose = PhysicsRequirementCfg()
    assert loose.contact_hz == 0.0 and loose.min_contact_samples == 0.0 and loose.max_solver_us is None
    assert InstanceCfg().violations({"slot": loose}, preset=PhysicsPreset("coarse", 120.0, 166.7)) == ()


def test_the_instance_is_recordable_next_to_the_config():
    """A run records both: what the task was, and what the process it ran in was."""
    payload = json.loads(json.dumps(InstanceCfg(physics_preset="approximate", num_envs=16).as_dict(), default=str))
    assert payload["physics_preset"] == "approximate"
    assert payload["num_envs"] == 16
    assert payload["viewer"] == "none"


def test_the_two_variants_of_the_task_agree_about_what_they_need():
    """A requirement that differed between the train and play variants would be a scene that cannot share a run."""
    assert MoveCupCfg().physics_requirement == MoveCupPlayCfg().physics_requirement
