"""The robot definition: names, named poses, and what the config assembler does and does not touch.

These tests deliberately do not build a scene. What they pin is the part tasks used to re-derive by hand: the name
expressions, the grasp-ready pose, and the rule that the USD path stays at upstream's default unless a caller (the
environment, after checking the asset cache) supplies one.
"""

from __future__ import annotations

import json

import pytest

from hardware import (
    FRANKA_ARM_JOINT_EXPR,
    FRANKA_EE_BODY,
    FRANKA_GRASP_READY_JOINT_POS,
    FRANKA_GRIPPER_JOINT_EXPR,
    FRANKA_GRIPPER_OPEN_Q,
    FRANKA_SCRIPTED_DAMPING,
    FRANKA_SCRIPTED_GRAVCOMP,
    FRANKA_SCRIPTED_STIFFNESS,
    franka_panda_cfg,
    franka_panda_scripted_cfg,
)
from hardware.robots.franka import FRANKA_GRIPPER_CLOSED_Q, franka_joint_summary
from deps import MujocoRigidBodyPropertiesCfg


def test_name_expressions_are_the_panda_names():
    assert FRANKA_ARM_JOINT_EXPR == "panda_joint.*"
    assert FRANKA_GRIPPER_JOINT_EXPR == "panda_finger.*"
    assert FRANKA_EE_BODY == "panda_hand"


def test_grasp_ready_pose_covers_the_arm_and_the_gripper():
    named = [key for key in FRANKA_GRASP_READY_JOINT_POS if key.startswith("panda_joint")]
    assert len(named) == 7, "the seven arm joints must all be specified"
    assert FRANKA_GRASP_READY_JOINT_POS["panda_finger_joint.*"] == FRANKA_GRIPPER_OPEN_Q
    assert FRANKA_GRIPPER_CLOSED_Q < FRANKA_GRIPPER_OPEN_Q


def test_config_keeps_the_upstream_usd_path_unless_one_is_given():
    """Building a config must not require the asset cache; only running does."""
    default = franka_panda_cfg()
    assert isinstance(default.spawn.usd_path, str) and default.spawn.usd_path
    assert default.spawn.usd_path.startswith(("http://", "https://", "omniverse://"))

    explicit = franka_panda_cfg(usd_path="/tmp/cache/franka_panda/panda_instanceable.usd")
    assert explicit.spawn.usd_path == "/tmp/cache/franka_panda/panda_instanceable.usd"


def test_config_sets_the_prim_path_and_rigid_body_properties():
    cfg = franka_panda_cfg(prim_path="/World/envs/env_0/Robot")
    assert cfg.prim_path == "/World/envs/env_0/Robot"
    assert cfg.spawn.rigid_props is not None


def test_config_applies_the_grasp_ready_pose_and_accepts_an_override():
    default = franka_panda_cfg()
    assert dict(default.init_state.joint_pos) == FRANKA_GRASP_READY_JOINT_POS

    override = franka_panda_cfg(joint_pos={"panda_joint1": 0.5})
    assert dict(override.init_state.joint_pos) == {"panda_joint1": 0.5}


def test_config_copies_rather_than_mutating_the_upstream_singleton():
    first = franka_panda_cfg(prim_path="/A")
    second = franka_panda_cfg(prim_path="/B", usd_path="/tmp/x.usd")
    assert first.prim_path == "/A" and second.prim_path == "/B"
    assert first.spawn.usd_path != second.spawn.usd_path, "the two configs must not share the spawn block"


def test_joint_summary_is_json_serializable_and_reports_the_usd_path():
    cfg = franka_panda_cfg(usd_path="/tmp/x.usd")
    summary = franka_joint_summary(cfg)
    assert summary["usd_path"] == "/tmp/x.usd"
    assert summary["prim_path"] == cfg.prim_path
    assert summary["init_joint_pos"]["panda_finger_joint.*"] == pytest.approx(FRANKA_GRIPPER_OPEN_Q)
    assert json.loads(json.dumps(summary)) == summary


# ---------------------------------------------------------------------------- scripted-control gains


def test_the_physical_robot_is_soft_and_has_gravity():
    """The default must stay the physical robot: a learned policy has to cope with gravity."""
    cfg = franka_panda_cfg()
    assert cfg.actuators["panda_shoulder"].stiffness == pytest.approx(80.0)
    assert cfg.actuators["panda_forearm"].stiffness == pytest.approx(80.0)
    assert not cfg.spawn.rigid_props.disable_gravity


def test_the_scripted_robot_is_stiff_and_weightless():
    """The scripted arm needs both halves: upstream's differential-IK gains *and* a real weightless body.

    Regression: the weightlessness used to be requested with ``RigidBodyPropertiesCfg(disable_gravity=True)``, which
    the Newton path silently ignores — it writes a PhysX attribute the MuJoCo model builder never reads. Measured, that
    arm held its default pose with a 0.052 rad error and 23.0 N·m of steady effort, i.e. its full weight. Newton
    compensates per body instead, as ``mjc:gravcomp``.
    """
    cfg = franka_panda_scripted_cfg()
    for group in ("panda_shoulder", "panda_forearm"):
        assert cfg.actuators[group].stiffness == pytest.approx(FRANKA_SCRIPTED_STIFFNESS)
        assert cfg.actuators[group].damping == pytest.approx(FRANKA_SCRIPTED_DAMPING)
    assert cfg.actuators["panda_shoulder"].stiffness > franka_panda_cfg().actuators["panda_shoulder"].stiffness
    assert cfg.actuators["panda_hand"].stiffness == pytest.approx(2e3), "the gripper gains are untouched"

    props = cfg.spawn.rigid_props
    assert isinstance(props, MujocoRigidBodyPropertiesCfg), "weightlessness must go through Newton's own schema"
    assert props.gravcomp == pytest.approx(FRANKA_SCRIPTED_GRAVCOMP)


def test_scripted_gains_can_keep_gravity():
    """Stiffening without weightlessness is the honest middle option, and must be reachable."""
    cfg = franka_panda_scripted_cfg(disable_gravity=False)
    assert not isinstance(cfg.spawn.rigid_props, MujocoRigidBodyPropertiesCfg), (
        "keeping gravity must not author a gravcomp: the cups stay weighted either way, and so does the arm"
    )
    assert cfg.actuators["panda_shoulder"].stiffness == pytest.approx(FRANKA_SCRIPTED_STIFFNESS)


def test_scripted_cfg_honours_prim_path_usd_path_and_joint_pos():
    cfg = franka_panda_scripted_cfg(
        prim_path="/World/envs/env_3/Robot", usd_path="/tmp/cache/panda_instanceable.usd"
    )
    assert cfg.prim_path == "/World/envs/env_3/Robot"
    assert cfg.spawn.usd_path == "/tmp/cache/panda_instanceable.usd"
    assert dict(cfg.init_state.joint_pos) == FRANKA_GRASP_READY_JOINT_POS

    custom = franka_panda_scripted_cfg(joint_pos={"panda_joint2": -1.0})
    assert dict(custom.init_state.joint_pos) == {"panda_joint2": -1.0}


def test_scripted_cfg_does_not_mutate_the_upstream_singleton():
    from deps import FRANKA_PANDA_CFG

    before = FRANKA_PANDA_CFG.actuators["panda_shoulder"].stiffness
    franka_panda_scripted_cfg()
    assert FRANKA_PANDA_CFG.actuators["panda_shoulder"].stiffness == before


def test_the_task_defaults_to_the_stiff_arm_carrying_its_own_weight():
    """The arm a demonstration is collected on has to be the arm a policy is evaluated on, and this is both.

    The task used to default to upstream's 80/4 arm and to swap in a *weightless* stiff one for the scripted expert,
    which made every collection a recording of a plant no policy met. The shipped arm is now the stiff one
    (``tasks.cfg.robot_high_pd``) **with its weight kept**, which is the only combination the expert solves reliably
    and a policy can be trained against (see the measure in ``tasks/cfg.py``).
    """
    from tasks.move_cup.cfg import MoveCupCfg

    cfg = MoveCupCfg()
    assert cfg.robot_high_pd is True, "the task ships the stiff differential-IK arm"
    assert cfg.robot_gravity_compensated is False, "and it carries its own weight: the weightless arm is a diagnostic"


def test_the_weightless_arm_is_reachable_and_is_not_the_default():
    """The expert's tuning arm, kept because the plant verifier compares against it and nothing else should pick it."""
    from tasks.move_cup.cfg import MoveCupCfg

    cfg = MoveCupCfg()
    cfg.robot_gravity_compensated = True
    from tasks.kit import plant_name

    assert plant_name(scripted=cfg.robot_high_pd, gravity_compensated=cfg.robot_gravity_compensated) == (
        "high-pd-weightless"
    )
    assert plant_name(scripted=False, gravity_compensated=False) == "upstream"
    assert plant_name(scripted=True, gravity_compensated=False) == "high-pd"


def test_the_task_settles_the_arm_at_reset_by_default():
    """A position servo rests 0.220 rad below its command, so writing the command at reset drops the arm 152 mm.

    The flag is the switch between "the reset writes what the event asks for" and "the reset writes where the plant
    holds"; the second is what an episode wants, so it is the default. It is asserted here because flipping it
    silently restores the fall on every episode — and the *size* of that fall is checked at runtime instead, by
    ``tools/diag_robot_plant.py``, since a config-level test cannot see what a plant does.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    assert MoveCupCfg().robot_settle_at_reset is True


# ---------------------------------------------------------------------------- the asset's mass properties


def _require_cached_franka():
    """Skips the test when the Panda is not in the local asset cache."""
    import assets.registry

    try:
        assets.registry.franka_usd_path()
    except Exception as exc:  # assets.AssetCacheError when the robot is not fetched
        pytest.skip(f"the Panda USD is not in the local cache: {exc}")


def test_the_robot_leaves_the_assets_mass_properties_alone():
    """The arm's mass and inertia must come from the USD, not from a spawner override.

    ``RigidObjectSpawnerCfg.mass_props`` defaults to ``None``, which upstream documents as "no properties will be added
    or modified". Setting it would replace the asset's dynamics with whatever this framework guessed, and the guess
    would be invisible: the solver would simply integrate a different robot. The cups do the opposite on purpose —
    they *are* procedural, so ``build_cup_objects`` authors their density itself.
    """
    for cfg in (franka_panda_cfg(), franka_panda_scripted_cfg()):
        assert cfg.spawn.mass_props is None, "the robot's dynamics belong to the asset, not to this config"


def test_the_asset_uses_the_specs_compute_from_density_form():
    """Every link must stay resolvable by the rule the USD specification gives for an unset mass.

    The build prints a per-link warning claiming a "negative mass" and an inertia of ``{1.0, 1.0, 1.0}``. That triple is
    authored nowhere in the asset: reading the local ``pxr`` schema documentation, ``physics:mass`` says "if mass is 0.0
    it is ignored", ``physics:density`` "indirectly results in setting mass via (mass = density x volume)", and
    ``physics:diagonalInertia`` "if diagonalInertial is (0.0, 0.0, 0.0) it is ignored". The asset authors exactly that
    arrangement, plus one collision mesh per link — which is the only thing the mass can be computed *from*.

    This test exists so that the warning is never "fixed" by removing one of those three pieces. If a link loses its
    collider or its density, Newton has nothing to compute a mass from and the arm silently becomes weightless or
    infinite — and ``tools/diag_mass_props.py`` is the runtime check that catches it if this one is skipped.
    """
    from pxr import Usd, UsdPhysics

    import assets.registry

    _require_cached_franka()
    stage = Usd.Stage.Open(assets.registry.franka_usd_path())
    links = [
        prim
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName().startswith("panda_")
    ]
    assert len(links) == 11, f"expected the eleven Panda links, found {[p.GetName() for p in links]}"
    for prim in links:
        name = prim.GetName()
        assert prim.HasAPI(UsdPhysics.MassAPI), f"{name} has no mass schema, so nothing can resolve its mass"
        api = UsdPhysics.MassAPI(prim)
        mass = api.GetMassAttr().Get()
        density = api.GetDensityAttr().Get()
        inertia = api.GetDiagonalInertiaAttr().Get()
        colliders = [
            child
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
            if child.HasAPI(UsdPhysics.CollisionAPI)
        ]
        assert mass in (None, 0.0), f"{name} authors mass {mass}; 0 (or unset) is what defers to the density"
        assert inertia is None or tuple(inertia) == (0.0, 0.0, 0.0), (
            f"{name} authors a diagonal inertia {inertia}, which would override the computed one"
        )
        assert density not in (None, 0.0), f"{name} authors no density, so a zero mass would stay zero"
        assert colliders, f"{name} has no collider, so density x volume has nothing to measure"
