"""Loaded sliding can unload a raised surface (docs/06-control §8)."""

from types import SimpleNamespace

import torch

from control import audio_physical


def setup():
    def body(z):
        pose = torch.tensor([[.5, .1, z, 0., 0., 0., 1.]])
        return SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose)))

    env = SimpleNamespace(
        cfg=SimpleNamespace(interaction="slide", support_half_height=.01,
                            specimen_half_size=.03, contact_tolerance=.004,
                            minimum_slide=.08, gripper_closed_q=.028),
        scene={"specimen": body(.052), "support": body(.01)},
        normal_force=torch.tensor([12.]), slide_distance=torch.zeros(1),
        device="cpu", num_envs=1,
    )
    controller = audio_physical.AudioPhysicalController()
    controller.servo = SimpleNamespace(
        act=lambda env, target, rotation, grip: target,
        position=lambda env: env.scene['specimen'].data.root_link_pose_w.torch[:, :3],
        rotation=lambda env: torch.eye(3)[None],
    )
    controller.phase = "slide"
    controller.height = torch.tensor([.052])
    return controller, env


def test_high_load_can_raise_target_above_nominal_plane_and_recover():
    controller, env = setup()
    for _ in range(40):
        target = controller.act(env)
    assert .052 < float(target[0, 2]) <= .05401
    raised = float(target[0, 2])
    env.normal_force.zero_()
    for _ in range(10):
        target = controller.act(env)
    assert float(target[0, 2]) < raised
    # Returning to low load must not fabricate measured surface travel or finish.
    assert controller.phase == "slide"
    assert float(env.slide_distance[0]) == 0


def test_intermittent_ridge_load_does_not_lift_scraper_above_crest():
    controller, env = setup()
    env.cfg.interaction = "scrape"
    env.cfg.surface_relief = .002
    env.cfg.press_depth = .0003
    for force in [0., 12.] * 30:
        env.normal_force.fill_(force)
        target = controller.act(env)
        assert .051 < float(target[0, 2]) < .052
    assert float(env.slide_distance[0]) == 0
