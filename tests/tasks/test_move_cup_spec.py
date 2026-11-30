"""Task identity, declared observation surface, and registration.

Two properties matter here beyond the numbers themselves:

* a task id can be enumerated **without importing the simulator** — that is what lets a sweep be planned and verified
  before any GPU time is spent;
* the spec hash is stable for equal semantics and changes when semantics change — that is what makes a checkpoint or a
  dataset interpretable later.

The camera half of the same spec — which views a run carries, what an observed view becomes, and the lens, backend and
frame each recorded camera states — is `test_move_cup_camera_spec.py`; the sheet both files read, with the pair of
mounts it states, is `_move_cup_spec_scene.py`.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import pytest

from _move_cup_spec_scene import REPO_ROOT, _entries


def test_task_ids_are_enumerable_without_importing_the_stack():
    """A task registry that needs the simulator to list task ids would be useless for planning."""
    program = (
        "import sys;"
        "import tasks.move_cup as mc;"
        "ids = mc.task_ids();"
        "heavy = [m for m in ('isaaclab', 'isaaclab_newton', 'newton', 'warp', 'omni', 'pxr', 'torch') "
        "if any(name == m or name.startswith(m + '.') for name in sys.modules)];"
        "print(ids);"
        "print(heavy)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = completed.stdout.strip().splitlines()
    assert "OSL-MoveCup-Franka-Warp-v0" in lines[0]
    assert lines[-1] == "[]", f"importing the task registry pulled in {lines[-1]}"


def test_gym_registration_exposes_the_task_id():
    import gymnasium as gym

    import tasks.move_cup  # noqa: F401  (registers on import)

    spec = gym.spec("OSL-MoveCup-Franka-Warp-v0")
    assert spec.kwargs["env_cfg_entry_point"].endswith("cfg:MoveCupCfg")


def _move_cup_cfg():
    from tasks.move_cup.cfg import MoveCupCfg

    return MoveCupCfg()


def test_physics_is_newton_and_never_inherited_from_a_default():
    from deps import NewtonCfg

    cfg = _move_cup_cfg()
    assert isinstance(cfg.sim.physics, NewtonCfg)


def test_the_solver_resolves_the_contact_the_grip_is_standing_on():
    """The physics default is a *measurement*, and one sub-step was an order of magnitude short of it.

    Newton's sub-stepping divides the physics step without changing it or the control rate
    (``_solver_dt = get_physics_dt() / num_substeps``), so ``num_substeps`` is the integrator's own step and nothing
    else. One 1667 us step does this to the contact: the contact sensor's physics-rate load through the lift is
    **75.8 N mean with 9.2 kN substep peaks**, the cube rides 5.63 mm up the pads in 7 cycles of 8, turns 16.3 deg
    median and 26.2 max, reaches the palm at 200.9 N, and drives the pads 6.64 mm open. At four sub-steps the same eight
    pinned layouts give **6.9 N and 144 N, 0.61 mm with none past a millimetre, 5.1 and 6.9 deg, 0.0 N, and 0.00 mm**.
    This pins the resolution so that a "faster" edit has to argue with the measurement, and it pins the *control rate*
    too, because sub-stepping must not be bought by changing the controller's own period.

    **Ten is Newton's own count**, from the manipulation example this task's solver block is copied from, and it is worth
    **enough, not special**. Eight sub-steps at this rate is already on the plateau and four times finer than ten is not
    measurably better — the 2x2 read as an ordering (3.7 / 3.6 / 8.1 / 1.7) is not one, because a per-arm maximum over
    eight cycles is a tail draw and one configuration read 2.1, 8.7 and 4.1 deg of wedge on three layout samples. What
    is outside that noise is the one-sub-step era the assertion below is really about.

    **A finer step exists, is measured, and is not shipped.** The cube-in-plate family stiffened its *object* contact to
    250 kN/m (``tasks.cube_plate.cfg``), which makes it a 241 Hz spring, and on the shipped plate's placement 4 of 6
    attempts latch at 166.7 us against **14 of 16** at 55.6 us — about 2.5x the cost per control step, which is out of
    budget. So this stays the default and the object contact runs with its manifold rebuilt 2.5 times per period; the
    numbers above are what the finer arm is worth if the budget changes (``runtime.cfg.PHYSICS_PRESETS``).

    The count arrives through the **instance** now (:class:`runtime.cfg.InstanceCfg`), because a solver step is a
    property of the simulation rather than of the task; the task says what it needs and
    :meth:`runtime.cfg.InstanceCfg.verify` refuses a supply that does not deliver it. The last assertion is that check
    running against this very config, so a "faster" edit has to argue with the framework rather than with a literal.
    """
    from runtime.cfg import InstanceCfg

    cfg = _move_cup_cfg()
    solver_dt = cfg.sim.dt / cfg.sim.physics.num_substeps

    assert cfg.sim.physics.num_substeps == 10, "Newton's own example's count, and on the measured plateau"
    assert solver_dt <= 1.0 / 2400.0 + 1e-12, (
        f"the solver step is {solver_dt * 1e6:.0f} us, coarser than the 417 us this contact was measured to need"
    )
    assert cfg.sim.dt * cfg.decimation == pytest.approx(1.0 / 30.0), (
        "sub-stepping must not have been bought by moving the control rate the controller is tuned for"
    )
    InstanceCfg().verify({"OSL-MoveCup-Franka-Warp-v0": cfg.physics_requirement}, context="shipped task")


def test_the_two_named_settings_move_the_contact_pitch_and_nothing_else():
    """``"precise"`` and ``"approximate"`` are one model at two resolutions, and the difference is where the cost is.

    Both hold the control rate at 30 Hz — the scripted controller's pacing is *per control step*, so a setting that moved it
    would be a different controller — and both hold the integrator's step at **166.7 us**, which sits on the plateau
    (eight sub-steps at 600 Hz is already there, and 52.1 us over 160 sub-steps reads the same wedge, costs 3.3x and
    placed one object fewer). What is left to differ is the **contact pitch**, and it is the one knob not measured to
    move the grasp between 120 and 600 Hz: 600 against 120 at the same solver step reads 2.3 deg of blocked wedge
    against 2.1.

    So the choice between them is a sampling argument and a cost argument, and both halves are asserted here rather
    than described. A stiff contact has to be sampled several times per period: this one is about 48 Hz
    (:data:`tasks.move_cup.cfg.CONTACT_FREQUENCY`), ``precise`` samples it 12.5 times and ``approximate`` 6.25 — the
    ratio being exactly what Newton's own manipulation example runs, ``frame_dt = 1/60`` with ``collide_substeps = 2``.

    **The settings live on the instance, and the task's requirement is what refuses a bad one.** The cheap arm was
    **120 Hz**, i.e. 2.5 samples per period: 32 % faster and a tie on the grasp, and marginal by construction. It is not
    merely undefaulted here — it is a preset that fails this task's requirement, which the last block of this test runs
    explicitly. That is the difference between a documented judgement and an enforced one.
    """
    from runtime.cfg import (
        DEFAULT_PHYSICS_PRESET,
        PHYSICS_PRESETS,
        InstanceCfg,
        InstanceSpecError,
        PhysicsPreset,
    )
    from tasks.move_cup.cfg import CONTACT_FREQUENCY, CONTROL_HZ, MoveCupCfg, MoveCupPlayCfg

    precise, approximate = PHYSICS_PRESETS["precise"], PHYSICS_PRESETS["approximate"]

    # The more correct of the two is what ships, and it is the instance's default rather than a task field's.
    assert DEFAULT_PHYSICS_PRESET == "precise"
    assert InstanceCfg().physics_preset == "precise"
    assert not hasattr(MoveCupCfg(), "physics_preset"), (
        "the resolution is a property of the simulation; a task config carrying a preset name would be declaring "
        "something it cannot own"
    )

    # One model at two resolutions: the same integrator step and the same number of solver steps per control step, so
    # neither setting is a finer *integration* than the other.
    assert precise.solver_dt == pytest.approx(approximate.solver_dt)
    assert precise.solver_steps_per_control == approximate.solver_steps_per_control

    # The only quantity either one moves is how often the collision pipeline rebuilds its manifold, and that is where
    # the cost is: a collision rebuild is worth 2.8 solver sub-steps.
    assert (precise.collision_hz, approximate.collision_hz) == (600.0, 300.0)
    assert precise.collisions_per_control == 2 * approximate.collisions_per_control

    # Held by construction, not by hand: the control period follows from the preset and cannot drift with it.
    for preset in (precise, approximate):
        assert preset.control_dt == pytest.approx(1.0 / CONTROL_HZ)

    # The criterion itself. Both clear the contact they press on; the default clears it by twice as much.
    assert approximate.samples_per_period(CONTACT_FREQUENCY) >= 6.0, (
        "the cheap setting must still resolve the contact it presses on"
    )
    assert precise.samples_per_period(CONTACT_FREQUENCY) >= 2.0 * approximate.samples_per_period(CONTACT_FREQUENCY)

    # Applied and not merely declared, and one instance cannot leak a resolution into another: the nested config
    # defaults are deep-copied per instance, which is what makes mutating `sim` here safe.
    requirement = MoveCupCfg().physics_requirement
    assert not InstanceCfg(physics_preset="precise").violations({"slot": requirement})
    assert not InstanceCfg(physics_preset="approximate").violations({"slot": requirement})
    cheap = InstanceCfg(physics_preset="approximate", num_envs=8).apply(MoveCupCfg())
    assert (
        cheap.sim.dt,
        cheap.decimation,
        cheap.sim.physics.num_substeps,
        cheap.scene.num_envs,
    ) == (pytest.approx(1.0 / 300.0), 10, 20, 8)
    assert MoveCupCfg().sim.dt == pytest.approx(1.0 / 600.0), "a second instance inherited the cheap resolution"
    assert MoveCupCfg().scene.num_envs == 1, "a task config describes one environment, not a run's width"

    # The cheap arm, as a preset that exists only here: it fails the requirement on sampling, and the failure names the
    # numbers rather than the name.
    coarse = PhysicsPreset(name="coarse", physics_hz=120.0, solver_us=166.7)
    violations = InstanceCfg().violations({"slot": requirement}, preset=coarse)
    assert violations and "2.50" in violations[0], violations
    too_coarse_a_step = PhysicsPreset(name="slow", physics_hz=600.0, solver_us=400.0)
    assert InstanceCfg().violations({"slot": requirement}, preset=too_coarse_a_step), (
        "a solver step off the plateau must not pass the requirement"
    )

    with pytest.raises(InstanceSpecError):
        InstanceCfg(physics_preset="fast").preset()

    # The play variant inherits the same instance default; its own differences are sampling and horizon.
    assert MoveCupPlayCfg().sim.dt == pytest.approx(1.0 / 600.0)


def test_the_solver_block_is_newtons_own_and_the_contact_block_is_not():
    """Newton's manipulation example's solver tuning was copied and its shape block measured as a regression.

    The two halves of that example are separable, and they were separated rather than taken together. Its solver block
    — the same solver, the same ``use_mujoco_contacts=False`` pipeline, the same elliptic cone — is the largest single
    improvement measured on this task. The measurement is quoted on the **blocked** component of the object's rotation,
    the one perpendicular to the jaws' closing axis that tips an edge toward a pad and widens the grasp: it goes 3.6 deg
    to **1.7**, the hand-frame rate 1.74 to **0.23 rad/s**, and the clean whole-carry count 2/8 to 8/8. The other
    component, rotation *about* the closing axis, is 5.7 deg to 1.8 — real, invisible to the jaws, and not a defect this
    task cares about, which is why the two are not quoted as one scalar. Its *shape* block zeroes the two rotational
    friction levers, and that costs **6 of 8 placements** however it is applied — by zeroing the coefficients at
    ``condim`` 6, or by dropping to the example's own default 3, which makes MuJoCo ignore them. So the levers stay, and
    this test is what stops a later "align with the reference" edit from taking the whole example at once.

    The block is also *not* a substitute for the sub-step count pinned above, which the design's missing cell settles:
    at one sub-step this same block gives **18.0 deg** of blocking tipping against 3.6 at ten sub-steps with the task's
    block, and buys almost nothing on the scalar (16.3 to 15.2) while making the ride-up worse (-10.81 mm worst) and
    reaching the palm at 731.3 N. The integrator's step is the gate; the block is the margin measured once it is passed.
    ``num_substeps`` is asserted above for that reason and not merely as a default.

    ``njmax``/``nconmax`` are the third case: the example's 500/500 sizes *its* scene, and this one carries three
    objects to its one. An undersized budget here was measured as a reported-then-silently-dropped constraint overflow,
    so they stay high.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    solver = MoveCupCfg().sim.physics.solver_cfg
    assert (solver.impratio, solver.iterations, solver.ls_iterations, solver.ccd_iterations) == (1000.0, 15, 100, 35), (
        "Newton's own manipulation example's solver block"
    )
    assert solver.njmax >= 1200 and solver.nconmax >= 600, (
        "sized for this scene's three objects, not for the example's one"
    )

    cfg = MoveCupCfg()
    assert cfg.contact_mu_torsional > 0.0 and cfg.contact_mu_rolling > 0.0, (
        "the example zeroes both, and zeroing them costs the task 6 of 8 placements"
    )
    assert cfg.contact_condim >= 6, "at the example's default 3 the two levers above are not read at all"


def test_gripper_action_class_type_resolves_to_our_warp_term():
    cfg = _move_cup_cfg()
    assert str(cfg.actions.gripper_action.class_type).endswith("actions:GripperWidthAction")
    assert str(cfg.actions.arm_action.class_type).endswith("joint_actions:JointPositionAction")


def test_declared_observation_surface():
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    spec = MoveCupTask(MoveCupCfg()).spec
    assert spec.observations.total_dim("policy") == 17, "proprioception and the command, and nothing about the cup"
    assert spec.observations.total_dim("privileged") == 16, "3 cup pos + 4 cup quat + 3 cup velocity + 3 goal + 1 + 2"
    assert spec.observations.group("policy").terms == (
        "joint_pos_rel",
        "joint_vel_rel",
        "gripper_joint_pos",
        "side_command",
    )
    assert spec.observations.group("privileged").terms == (
        "cup_pos_in_base",
        "cup_quat_in_base",
        "cup_lin_vel",
        "goal_pos_in_base",
        "gripper_open_ratio",
        "gripper_contact_forces",
    )
    assert spec.action.dim == 8
    assert spec.action.arm_dim == 7 and spec.action.gripper_dim == 1
    assert spec.success.kind == "move_relative"
    assert set(spec.required_capabilities()) == {"newton.mjwarp", "env.warp.manager"}


def test_the_grasp_width_is_derived_from_the_cup_not_the_mechanical_stop():
    """The closed endpoint is the *grasp width*: the cup's surface less a small commanded interference.

    Regression: it used to be the mechanical stop (``0.0``), which asks the jaws for 30 mm of penetration per side on
    a 60 mm cup. Measured, the cup was extruded out along the one axis two flat plates cannot block — from 0.601 m to
    0.666 m to 0.96 m, ending on its side. The value must also leave a *positive* grip width: commanding the jaws to
    the cup's exact surface loads them with nothing, so friction cannot hold anything.
    """
    from tasks.move_cup.assets import CUP_RADIUS, GRASP_INTERFERENCE
    from tasks.move_cup.cfg import GRIPPER_CLOSED_Q, GRIPPER_OPEN_Q

    assert GRIPPER_CLOSED_Q == pytest.approx(CUP_RADIUS - GRASP_INTERFERENCE)
    assert 0.0 < GRIPPER_CLOSED_Q < CUP_RADIUS, "the jaws must stop *inside* the cup's surface, but not at zero"
    assert GRIPPER_CLOSED_Q < GRIPPER_OPEN_Q
    assert 0.0 < GRASP_INTERFERENCE < 0.5 * CUP_RADIUS, "interference stays a bite, not a squeeze-through"


def test_the_declared_privileged_dimension_matches_the_built_terms():
    """The declared surface and the composed group must agree, term by term, without a simulator.

    The environment checks the built dimension against the declared one at construction, but that check only exists on
    a machine with CUDA. This is the same arithmetic done from the config, so a term added to one side and not the
    other fails here first.
    """
    import dataclasses

    from deps import ObservationTermCfg

    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    cfg = MoveCupCfg()
    spec = MoveCupTask(cfg).spec
    group = cfg.observations.privileged
    # Only the fields that are actually MDP terms: the group base class also carries settings like
    # `enable_corruption`, which are not observations and must not be counted.
    terms = [
        f.name
        for f in dataclasses.fields(type(group))
        if isinstance(getattr(group, f.name), ObservationTermCfg)
    ]
    assert sorted(terms) == sorted(spec.observations.group("privileged").terms)


def test_spec_hash_is_stable_and_semantics_sensitive():
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    first = MoveCupTask(MoveCupCfg()).spec
    second = MoveCupTask(MoveCupCfg()).spec
    assert first.spec_hash() == second.spec_hash()

    changed_cfg = MoveCupCfg()
    changed_cfg.success_x_tolerance = first.success.x_tolerance + 0.01
    assert MoveCupTask(changed_cfg).spec.spec_hash() != first.spec_hash()


def test_manifest_is_json_serializable_and_carries_the_layout():
    import json

    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    record = MoveCupTask(MoveCupCfg()).record_spec()
    payload = json.dumps(record)  # must not raise
    assert "spec_hash" in record
    assert record["metadata"]["cup_colors"] == ["yellow", "green", "blue"]
    assert len(payload) > 0


def test_contradictory_task_choice_is_rejected_at_config_time():
    from tasks.move_cup.cfg import MoveCupCfg

    with pytest.raises(ValueError, match="must differ"):
        MoveCupCfg(target_cup="blue", reference_cup="blue")
    with pytest.raises(ValueError, match="placement_side"):
        MoveCupCfg(placement_side="up")


def test_play_variant_is_deterministic():
    from runtime.cfg import InstanceCfg
    from tasks.move_cup.cfg import MoveCupPlayCfg

    cfg = MoveCupPlayCfg()
    assert cfg.cup_reset_xy_noise == 0.0
    assert cfg.placement_side == "left"
    assert cfg.target_cup == "blue" and cfg.reference_cup == "yellow"
    # The width is the instance's, so a bare play config is one environment and a run decides the rest. The variant's
    # own differences are all in the task's sampling, the horizon and the cup choice.
    assert cfg.scene.num_envs == 1
    assert InstanceCfg(num_envs=16).apply(MoveCupPlayCfg()).scene.num_envs == 16


def test_the_geometry_hash_is_the_same_across_a_two_step_collect():
    """The second hash exists so that the two processes of one run can agree about the scene.

    A state-only collection builds no camera and therefore declares no camera group, and the camera group is part of the
    full hash -- so `spec_hash` can never match across the two steps, however much they agree about everything else
    (measured: the two steps below differ there by construction). `geometry_hash` leaves the camera half out and *must*
    match, or a two-step collect could not be verified at all; and it must still move when something a drawing has to
    reproduce moves, or it would verify nothing. **What a state-only run is at the config is an empty sensor block**,
    which is what `tools/run_task.py --no-camera` reaches by dropping the camera entries
    (:meth:`tasks.cfg.SensorsCfg.drop_kind`) — the group goes with them, because it is derived from them.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    wrist, scene = _entries()

    def spec(*, observe=("wrist",), views=("wrist", "scene"), length_s=None):
        entries = tuple(
            replace(entry, role="observe" if entry.name in observe else "record")
            for entry in (wrist, scene)
            if entry.name in views
        )
        cfg = MoveCupCfg(sensors=SensorsCfg(entries=entries)) if entries else MoveCupCfg()
        if length_s is not None:
            cfg.episode.length_s = length_s
        return MoveCupTask(cfg).spec

    def state_only(*, length_s=None):
        sensors = SensorsCfg(entries=(wrist, scene))
        sensors.drop_kind("camera")
        cfg = MoveCupCfg(sensors=sensors)
        if length_s is not None:
            cfg.episode.length_s = length_s
        return MoveCupTask(cfg).spec

    observed, collected = spec(), state_only()
    assert observed.spec_hash() != collected.spec_hash(), (
        "a camera-free run and a camera-observing one share a spec hash, so the second hash has nothing to do"
    )
    assert observed.geometry_hash() == collected.geometry_hash(), (
        "the two steps of one collection disagree about the scene they share"
    )
    # The narrowing is only about the cameras: adding a view to what is observed is not a geometry change...
    assert spec(observe=("wrist", "scene"), views=("wrist", "scene")).geometry_hash() == observed.geometry_hash()
    # ... while anything a drawing does have to reproduce still moves it.
    assert state_only(length_s=9.5).geometry_hash() != collected.geometry_hash()
    assert spec(length_s=9.5).spec_hash() != observed.spec_hash()
