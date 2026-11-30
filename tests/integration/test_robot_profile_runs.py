"""Physical transfers and recorded kinematics for every robot (docs/04-hardware §2)."""

import pytest


@pytest.mark.slow
@pytest.mark.parametrize(
    "profile", ("franka_panda", "flexiv_panda", "franka_robotiq", "flexiv_robotiq")
)
def test_robot_physically_picks_records_and_replays_cube(profile, tmp_path):
    import torch
    from assets.cache import CacheStatus, verify_asset
    from assets.manifest import get_spec

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    asset_sets = ["embodied_robots"] if profile != "franka_panda" else []
    if "robotiq" in profile:
        asset_sets.append("menagerie_robotiq")
    for name in asset_sets:
        if verify_asset(get_spec(name))[0] is not CacheStatus.COMPLETE:
            pytest.skip(f"requires optional {name} assets")
    from control.scripted import PickPlaceScriptedController
    from runtime.cfg import InstanceCfg
    from tasks.cube_plate.cfg import CubePlatePlayCfg
    from tasks.cube_plate.env import CubePlateEnv
    import numpy as np
    from control.cartesian import PoseServo
    from runtime.record import EpisodeRecorder
    from recording.recorder import RunRecorder
    from recording.reader import read_recording
    from recording.schema import scene_joint_path
    from tools.replay_render_scene import _write_poses

    cfg = CubePlatePlayCfg(robot=profile, robot_settle_at_reset=False)
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = CubePlateEnv(cfg)
    sink = None
    try:
        robot = env.scene["robot"]
        episode = EpisodeRecorder(env, fps=1 / (cfg.sim.dt * cfg.decimation))
        servo = PoseServo(env)
        before = robot.data.joint_pos.torch.clone()
        measured = servo.position(env).clone()
        fk = episode.fk.evaluate(before[:, env.arm_joint_ids]).clone()
        torch.testing.assert_close(fk[:, 0, :3], measured, atol=1e-5, rtol=0)
        torch.testing.assert_close(robot.data.joint_pos.torch, before, atol=0, rtol=0)
        assert episode.robot.name == profile
        assert episode.scene_joints["robot"] == tuple(robot.joint_names)
        path = tmp_path / "physical.rrd"
        sink = RunRecorder(
            path,
            robot=episode.robot,
            fps=1 / (cfg.sim.dt * cfg.decimation),
            num_envs=1,
            task="cube_plate",
            identity={"run_id": profile, "task_id": "physical-regression"},
            scene_bodies=episode.scene_bodies,
            scene_joints=episode.scene_joints,
        )
        episode.attach(sink)
        controller = PickPlaceScriptedController(gravity_compensation=True)
        start = env.scene["cube"].data.root_link_pose_w.torch[:, :3].clone()
        max_lift = 0.0
        phases = set()
        recorded_links = None
        for step in range(700):
            action = controller.act(env)
            episode.before_step(env)
            if step == 200:
                recorded_links = robot.data.body_link_pose_w.torch.clone()
            env.step(action)
            episode.after_step(env, action)
            phases.add(controller.last_phase)
            pos = env.scene["cube"].data.root_link_pose_w.torch[:, :3]
            max_lift = max(max_lift, float((pos[:, 2] - start[:, 2]).max()))
            if env.episode_log:
                break
        assert max_lift > 0.1
        assert {"close", "lift", "move", "release"} <= phases
        assert env.episode_log and env.episode_log[0]["success"], env.episode_log
        episode.close(0, success=True)
        sink.close()
        sink = None
        recording = read_recording(path)
        state = recording.channel(scene_joint_path("robot"))
        assert state.shape[-1] == len(robot.joint_names)
        assert np.isfinite(state).all()
        _write_poses(env, recording, 200, episode.scene_bodies)
        env.sim.forward()
        actual = robot.data.body_link_pose_w.torch
        torch.testing.assert_close(
            actual[:, :, :3], recorded_links[:, :, :3], atol=2e-4, rtol=0
        )
        # Quaternions q and -q encode the same orientation.
        dots = (actual[:, :, 3:] * recorded_links[:, :, 3:]).sum(-1).abs()
        torch.testing.assert_close(dots, torch.ones_like(dots), atol=2e-4, rtol=0)
    finally:
        if sink is not None:
            sink.close()
        env.close()
