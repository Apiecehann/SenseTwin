"""The cube-in-plate task actually runs: build the scene, step the physics, latch success.

The test the runtime findings in `docs/02-tasks` §7c are about — a collection that cannot be constructed, a
world-frame drop check that terminates every environment on step 0, missing collision properties that let objects fall
through the table — plus this task's own two: that the *plate* is a body with the contact model the cube needs to settle
on it, and that the place-absolute predicate latches on a cube that is actually on the plate.

It is marked `slow` and skips itself when the machine has no CUDA device or the asset cache is not populated, because it
builds a real Newton scene and loads an 11 MB USD.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from control import ZeroController  # noqa: E402
from deps import RigidBodyPropertiesCfg  # noqa: E402
from tasks.interfaces import TaskState  # noqa: E402

pytestmark = pytest.mark.slow

OBJECT_Z_TOLERANCE = -0.01
"""An object centre travelling below this means it fell through the table [m]."""


def _held_plate() -> RigidBodyPropertiesCfg:
    """Returns the plate's rigid properties for the placement test: held, the way the table is held.

    The plate ships dynamic and the family's own contact is now stiff enough that a set-down no longer *throws* it: at
    Newton's 2500 N/m a placed cube was measured **9.2 mm inside** the plate, the plate reached 2.6 mm into the table,
    and 7 mm to 74 m of plate travel ended the episode; at the family's 250 kN/m (``tasks.cube_plate.cfg``) a failed
    attempt has moved the plate a few millimetres and nothing is ejected (docs/02-tasks §9.2).

    What the stiff contact does *not* change is the task's placement tolerance, which is the plate's own 17 mm
    footprint against a body as heavy as the cube, and at the shipped 166.7 us solver step it shows plainly: **4 of 6**
    placement attempts latched against **14 of 16** at a 55.6 us step, which is measured and not shipped because it
    costs 2.5x a control step. Re-measuring the task's difficulty is not this test's job -- it pins the predicate, its
    device twin and the hold latch -- so it holds the plate and leaves the cube to the solver: the cube still falls,
    rests, slides and is released, and all five conditions are still measured.
    """
    return RigidBodyPropertiesCfg(kinematic_enabled=True)


def _require_cuda_and_assets() -> None:
    """Skips the test unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    spec = get_spec("franka_panda")
    status, _ = verify_asset(spec)
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


def test_cube_plate_constructs_steps_and_latches_success():
    """One environment, three phases: the interface, resting objects, and a placement that latches."""
    _require_cuda_and_assets()

    from tasks.cube_plate.assets import OBJECT_NAMES, place_z_offset
    from tasks.cube_plate.cfg import CubePlatePlayCfg
    from tasks.cube_plate.env import CubePlateEnv

    cfg = CubePlatePlayCfg()
    cfg.seed = 3
    cfg.scene.num_envs = 1
    cfg.episode.length_s = 4.0
    cfg.episode_length_s = 4.0
    # Held for this test's sake, not the task's: see `_held_plate` for the measurement behind it.
    cfg.scene.plate.spawn.rigid_props = _held_plate()
    # The shipped default, not an override: the task config ships the CUDA graph on and the evaluation tier runs it.
    assert cfg.sim.physics.use_cuda_graph, "the task must still ship the captured path this test exercises"

    env = CubePlateEnv(cfg)
    try:
        # -- the declared interface is what the spec says it is
        assert env.action_manager.total_action_dim == 8
        assert tuple(env.observation_manager.group_obs_dim["policy"]) == (17,)
        assert tuple(env.observation_manager.group_obs_dim["privileged"]) == (16,)
        assert env.object_names == ("cube", "plate") == OBJECT_NAMES

        # -- the contact sensor built on the Newton path, and it senses the two jaws
        sensor = env.scene["contact"]
        assert type(sensor).__module__.startswith("isaaclab_newton"), (
            f"the scene built {type(sensor).__module__}.{type(sensor).__name__}, not the Newton contact sensor"
        )
        forces = env.contact_force_warps()
        assert tuple(forces.shape) == (env.num_envs, 2), "one net force channel per jaw"
        assert all(
            float(magnitude) < 1e-6 for magnitude in wp.to_torch(forces).reshape(-1, 3).norm(dim=-1)
        ), "the jaws start in mid-air, so they must report no contact"

        # -- neutral actions: both objects rest on the table instead of falling through it
        zero = ZeroController()
        for _ in range(3):
            env.step(zero.act(env))
        assert env.drain_episodes() == [], "a neutral controller must not end an episode in three steps"
        for name in env.object_names:
            pose = wp.to_torch(env.scene[name].data.body_link_pose_w.warp).reshape(env.num_envs, -1)
            assert float(pose[:, 2].min()) > OBJECT_Z_TOLERANCE, f"{name} fell through the table"

        # -- the friction the asset layer configures is in the *solver*, for the objects and the table
        from deps import NewtonManager
        from deps.newton_contact import contact_stiffness
        from tasks.kit import CONTACT_FRICTION

        model = NewtonManager.get_model()
        labels = list(model.shape_label)
        friction = model.shape_material_mu.numpy()
        stiffness, damping = contact_stiffness()
        carrying = {group: [] for group in ("cube", "plate", "table")}
        for label, value in zip(labels, friction, strict=True):
            for group, token in (("cube", "Cube"), ("plate", "Plate"), ("table", "Table")):
                if token in label:
                    carrying[group].append(float(value))
        for group, values in carrying.items():
            assert values, f"no {group} shapes found in {labels}"
            assert all(abs(value - CONTACT_FRICTION) < 1e-6 for value in values), (
                f"{group} friction is {values}, not {CONTACT_FRICTION}: the material did not reach the solver"
            )

        # -- and the contact *stiffness* this family asked for is in the solver too, for the same three bodies
        #
        # The read-back that makes the set-down fix a claim about the built model rather than about a config field: at
        # Newton's 2500 N/m the cube rested 0.85 mm inside its support and the plate could be thrown metres; the family
        # asks for 100x that (docs/02-tasks §9.2), and a write that never reached the builder would leave the scene
        # looking identical to a config that asked for nothing.
        for group, indices in (
            ("cube", [index for index, label in enumerate(labels) if "Cube" in label]),
            ("plate", [index for index, label in enumerate(labels) if "Plate" in label]),
            ("table", [index for index, label in enumerate(labels) if "Table" in label]),
        ):
            assert indices, f"no {group} shapes found in {labels}"
            for index in indices:
                assert stiffness[index] == pytest.approx(cfg.contact_ke), (
                    f"{group} shape {index} has contact stiffness {stiffness[index]}, not {cfg.contact_ke}"
                )
                assert damping[index] == pytest.approx(cfg.contact_kd), (
                    f"{group} shape {index} has contact damping {damping[index]}, not {cfg.contact_kd}"
                )

        # -- the success path: put the cube where the task says it belongs, and the latch must fire
        #
        # This is the *whole* placement path — the pure predicate, its device twin and the hold latch — and it is a
        # teleport rather than a grasp, deliberately: what is being tested is the judgement, and a scripted cycle is
        # minutes of physics for the same verdict.
        ids = torch.arange(env.num_envs, dtype=torch.int64, device=env.device)
        plate = wp.to_torch(env.scene["plate"].data.body_link_pose_w.warp).reshape(env.num_envs, -1)
        goal = plate[:, :3].clone()
        goal[:, 2] += place_z_offset()
        identity = torch.zeros((env.num_envs, 4), dtype=torch.float32, device=env.device)
        identity[:, 3] = 1.0
        env.scene["cube"].write_root_link_pose_to_sim_index(
            root_pose=torch.cat([goal, identity], dim=-1).contiguous(), env_ids=ids
        )
        # ... and at rest: a teleport leaves whatever velocity the object had, and the predicate's stability condition
        # is a *measurement*, so leaving a residual speed in is leaving a flake in.
        env.scene["cube"].write_root_link_velocity_to_sim_index(
            root_velocity=torch.zeros((env.num_envs, 6), dtype=torch.float32, device=env.device), env_ids=ids
        )

        action = torch.zeros((env.num_envs, 8), device=env.device)
        action[:, -1] = 1.0  # the gripper open, which is where the channel resets anyway
        records: list[dict] = []
        for _ in range(300):
            env.step(action)
            records.extend(env.drain_episodes())
            if len(records) >= env.num_envs:
                break

        def why() -> str:
            """Returns the pure predicate's verdict on the live state, for a failure message that says which one."""
            cube = wp.to_torch(env.scene["cube"].data.body_link_pose_w.warp).reshape(env.num_envs, -1)
            plate_now = wp.to_torch(env.scene["plate"].data.body_link_pose_w.warp).reshape(env.num_envs, -1)
            fingers = [int(index) for index in env.finger_joint_ids]
            joints = wp.to_torch(env.scene["robot"].data.joint_pos.warp)[:, fingers]
            span = float(cfg.gripper_open_q) - float(cfg.gripper_closed_q)
            ratio = ((joints - float(cfg.gripper_closed_q)) / span).clamp(0.0, 1.0).mean(dim=-1)
            lines = []
            for index in range(env.num_envs):
                state = TaskState(
                    target_pos=cube[index, :3].tolist(),
                    target_quat=cube[index, 3:7].tolist(),
                    reference_pos=plate_now[index, :3].tolist(),
                    gripper_open_ratio=float(ratio[index]),
                )
                check = env.task.success_check(state)
                lines.append(
                    f"env {index}: {check.failed_conditions() or 'ok'} "
                    f"centre={check.centre_error:.5f} bottom={check.bottom_error:.5f} "
                    f"speed={check.speed:.4f} ratio={check.gripper_open_ratio:.2f}"
                )
            return "; ".join(lines)

        assert len(records) == env.num_envs, (
            f"only {len(records)} of {env.num_envs} episodes finished; {why()}"
        )
        for record in records:
            assert record["success"] is True, f"the placement did not latch: {why()}"
            assert record["first_success_step"] > 0
            assert record["terminated"] is True, "success should terminate, not time out"
            assert record["total_return"] > 0.0

        # -- the spec manifest is a JSON object, not a JSON-encoded string (the run dir persists it verbatim)
        import json

        manifest = json.loads(env.spec.manifest_json())
        assert isinstance(manifest, dict)
        assert manifest["task_id"] == cfg.meta.task_id
        assert manifest["success"]["kind"] == "place_absolute"
        assert manifest["observations"]["groups"][0]["dim"] == 17
        assert env.spec.spec_hash()
    finally:
        env.close()


def test_the_two_families_can_be_built_in_one_process():
    """A family is a scene contract: two of them cannot share a scene, and neither can break the other's.

    The registry's ``family_of`` is what a plan uses to group slots into waves, so a second family that could not be
    built beside the first would make every sweep either single-family or wrong.
    """
    _require_cuda_and_assets()

    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tasks.move_cup.env import MoveCupEnv
    from tasks.cube_plate.cfg import CubePlatePlayCfg
    from tasks.cube_plate.env import CubePlateEnv
    from tasks.registry import family_of

    plate_cfg = CubePlatePlayCfg()
    plate_cfg.seed = 5
    plate_cfg.scene.num_envs = 1
    env = CubePlateEnv(plate_cfg)
    try:
        assert env.object_names == ("cube", "plate")
        assert family_of(plate_cfg.meta.task_id) == "cube_plate"
    finally:
        env.close()

    cup_cfg = MoveCupPlayCfg()
    cup_cfg.seed = 5
    cup_cfg.scene.num_envs = 1
    env = MoveCupEnv(cup_cfg)
    try:
        assert env.object_names == ("cup_yellow", "cup_green", "cup_blue")
        assert family_of(cup_cfg.meta.task_id) == "move_cup"
    finally:
        env.close()
