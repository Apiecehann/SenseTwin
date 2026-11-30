"""The clip cannot pull particles without reacting, or retain broken bonds."""

import numpy as np
import warp as wp
from deps.newton_audio_soft import attachments


def test_task_sheet_selects_the_clip_manager_at_both_configuration_levels():
    from tasks.config_file import load_task_config

    cfg = load_task_config("examples/configs/audio-soft-stretch.yml")
    physics = cfg.sim.physics
    expected = "deps.newton_audio_soft:NewtonCoupledAudioSoftManager"
    assert physics.class_type == physics.solver_cfg.class_type == expected


def test_rubbing_sheet_is_fixed_under_its_clamps_but_free_under_the_probe(monkeypatch):
    from types import SimpleNamespace as NS
    import newton
    import deps.newton_audio_soft as adapter
    from tasks.audio_soft.cfg import SheetRubCfg

    cfg = SheetRubCfg()
    builder = newton.ModelBuilder()
    builder.begin_world()
    builder.add_body(label="AudioSpecimen")
    builder.end_world()
    monkeypatch.setattr(adapter, "resolve_symbol", lambda name: (NS(_builder=builder),))
    binding = adapter.SoftBinding.__new__(adapter.SoftBinding)
    binding.mode = "sheet_rub"
    binding.handles = [NS(deregister=lambda: None)]
    binding._build()
    points = np.asarray(builder.particle_q)
    fixed = np.asarray(builder.particle_mass) == 0
    under_clamps = np.zeros(len(points), dtype=bool)
    for name in ("sheet_clamp_left", "sheet_clamp_right"):
        bar = getattr(cfg.scene, name)
        under_clamps |= (
            np.abs(points - np.array(bar.init_state.pos))
            <= np.array(bar.spawn.size) / 2
        ).all(axis=1)
    assert fixed.any() and (~fixed).any()
    np.testing.assert_array_equal(fixed, under_clamps)
    assert not fixed[np.abs(points[:, 0] - 0.5) < 0.03].any()


def simulate(breaking=0.0):
    v = lambda a: wp.array(a, dtype=wp.vec3, device="cpu")
    f = wp.zeros(1, dtype=wp.vec3, device="cpu")
    b = wp.zeros(1, dtype=wp.spatial_vector, device="cpu")
    active = wp.ones(1, dtype=int, device="cpu")
    inputs = [
        wp.array([0], dtype=int, device="cpu"),
        wp.array([0], dtype=int, device="cpu"),
        v([[0.01, 0, 0]]),
        wp.array([100.0], dtype=float, device="cpu"),
        wp.array([breaking], dtype=float, device="cpu"),
        active,
        v([[0, 0, 0]]),
        v([[0, 0, 0]]),
        wp.array([wp.transform_identity()], dtype=wp.transform, device="cpu"),
        wp.zeros(1, dtype=wp.spatial_vector, device="cpu"),
        v([[0, 0.02, 0]]),
        f,
        b,
    ]
    wp.launch(attachments, dim=1, inputs=inputs, device="cpu")
    return f.numpy()[0], b.numpy()[0], active.numpy()[0]


def test_attachment_conserves_force_and_applies_torque():
    particle, body, active = simulate()
    assert active == 1
    np.testing.assert_allclose(particle, [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(particle + body[:3], 0, atol=1e-6)
    np.testing.assert_allclose(body[3:], [0, 0, -0.02], atol=1e-6)


def test_broken_bond_transmits_no_force():
    particle, body, active = simulate(0.005)
    assert active == 0
    assert not np.any(particle)
    assert not np.any(body)


def material_fixture():
    from types import SimpleNamespace as NS
    import torch

    rest = torch.tensor(
        [
            [x, y, z]
            for x in (0.48, 0.50, 0.52)
            for y in (0.06, 0.08, 0.10)
            for z in (0.024, 0.042)
        ]
    )
    pose = torch.tensor([[0.5, 0.08, 0.072, 0, 0, 0, 1.0]])
    q = wp.array(rest.numpy(), dtype=wp.vec3, device="cpu")
    state = NS(
        particle_q=q, particle_qd=wp.zeros(len(rest), dtype=wp.vec3, device="cpu")
    )

    class Scene(dict):
        env_origins = torch.zeros((1, 3))

    env = NS(
        soft=NS(
            state=lambda: state,
            impulse=wp.zeros(1, dtype=float, device="cpu"),
            breaking=wp.zeros(0, dtype=float, device="cpu"),
            active=wp.zeros(0, dtype=int, device="cpu"),
        ),
        scene=Scene(
            specimen=NS(
                data=NS(
                    root_link_pose_w=NS(torch=pose),
                    root_com_vel_w=NS(torch=torch.zeros((1, 6))),
                )
            )
        ),
        cfg=NS(
            interaction="soft_compress",
            sim=NS(dt=1 / 600),
            decimation=20,
            episode=NS(success_hold_steps=lambda dt: 1),
        ),
        rest_particles=rest,
        soft_metrics=torch.zeros((1, 13)),
        device="cpu",
        jaw_forces=lambda: torch.full((1, 2), 2.0),
        previous_tool=pose[0, :3].clone(),
        previous_patch=torch.zeros(2),
        _hold_torch=torch.zeros(1, dtype=torch.long),
        _step_count_torch=torch.zeros(1, dtype=torch.long),
        _first_success_torch=torch.full((1,), -1),
    )
    return env, pose, wp.zeros(1, dtype=wp.bool, device="cpu")


def test_material_deformation_without_tool_load_cannot_pass():
    from tasks.audio_soft.mdp import soft_success

    env, pose, out = material_fixture()
    wp.to_torch(env.soft.state().particle_q)[:, 2] *= 0.8
    pose[:, 2] = 0.2
    soft_success(env, out)
    assert env.soft_metrics[0, 0] == 0
    assert not out.numpy()[0]


def test_control_interval_impulse_registers_compression_and_recovery():
    from tasks.audio_soft.mdp import soft_success

    env, pose, out = material_fixture()
    q = wp.to_torch(env.soft.state().particle_q)
    q[:, 2] = 0.022 + (q[:, 2] - 0.022) * 0.6
    env.soft.impulse.fill_(1 / 30)
    soft_success(env, out)
    assert env.soft_metrics[0, 0] > 0.3
    assert not out.numpy()[0]
    q.copy_(env.rest_particles)
    pose[:, 2] = 0.18
    soft_success(env, out)
    assert out.numpy()[0]


def test_untwisting_in_air_is_not_material_recovery():
    import torch
    from tasks.audio_soft.mdp import soft_success

    env, pose, out = material_fixture()
    env.cfg.interaction = "soft_twist"
    env.soft_metrics[0, 2] = 0.7
    q = wp.to_torch(env.soft.state().particle_q)
    q += torch.tensor([0.0, 0.06, 0.13])
    soft_success(env, out)
    assert not out.numpy()[0]
    q.copy_(env.rest_particles)
    soft_success(env, out)
    assert out.numpy()[0]


def test_slow_dragging_is_not_stopping_even_after_the_goal_is_reached():
    import torch
    from tasks.audio_soft.mdp import soft_success

    env, pose, out = material_fixture()
    env.cfg.interaction = "sheet_drag"
    q = wp.to_torch(env.soft.state().particle_q)
    velocity = wp.to_torch(env.soft.state().particle_qd)
    clip_velocity = env.scene["specimen"].data.root_com_vel_w.torch
    q += torch.tensor([0.0, -0.08, 0.0])
    velocity[:, 1] = -0.02
    soft_success(env, out)
    assert env.soft_metrics[0, 12] > 0.07
    assert not out.numpy()[0]
    velocity.zero_()
    clip_velocity[:, 1] = -0.02
    soft_success(env, out)
    assert not out.numpy()[0]
    clip_velocity.zero_()
    soft_success(env, out)
    assert out.numpy()[0]


def test_latch_measures_added_deflection_and_returns_to_its_unloaded_height():
    from tasks.audio_soft.mdp import soft_success

    env, pose, out = material_fixture()
    env.cfg.interaction = "latch"
    tip = env.rest_particles[:, 1] < env.rest_particles[:, 1].min() + 0.002
    env.latch_reference_tip = env.rest_particles[tip, 2].mean().clone()
    env.latch_loaded = False
    q = wp.to_torch(env.soft.state().particle_q)
    q[:, 2] -= 0.006
    unloaded = q.clone()
    pose[0, :3] = pose.new_tensor([0.45, -0.17, 0.03])
    soft_success(env, out)
    reference = env.latch_reference_tip.clone()
    assert env.soft_metrics[0, 0] == 0
    assert not out.numpy()[0]
    # A further 6 mm of deflection under load crosses the 5 mm milestone.
    q[tip, 2] -= 0.006
    pose[0, :3] = pose.new_tensor([0.5, 0.08, 0.066])
    env.soft.impulse.fill_(2 / 30)
    soft_success(env, out)
    assert env.soft_metrics[0, 0] > 0.25
    assert env.latch_loaded
    assert not out.numpy()[0]
    pose[:, 2] = 0.18
    soft_success(env, out)
    assert not out.numpy()[0]
    assert env.latch_reference_tip == reference
    q.copy_(unloaded)
    soft_success(env, out)
    assert out.numpy()[0]
