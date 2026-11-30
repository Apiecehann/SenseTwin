"""Transport, spilled contents and empty paddle motions are negative controls."""

from tasks.audio_contents.acceptance import ReversalCounter, contents_conditions


def test_transfer_grasps_keep_both_jaws_level_and_leave_the_mouth_free():
    from tasks.audio_contents.cfg import PourCfg, FillCfg, SloshCfg
    for cfg_type in (PourCfg, FillCfg):
        cfg = cfg_type()
        assert cfg.grasp_approach == 'side'
        assert cfg.grasp_closing_axis == 'free'  # Fixed horizontal X in side mode.
        assert 0 < cfg.side_grasp_height < .04
        assert cfg.pour_angle_sign > 0
    assert SloshCfg().grasp_approach == 'top'


def test_jitter_and_one_way_travel_do_not_register_shaking():
    counter = ReversalCounter(0.0)
    for x in (0.0, 0.001, -0.001, 0.0, 0.02, 0.04, 0.08, 0.12):
        counter.update(x)
    assert counter.count == 0
    for x in (0.08, 0.12, 0.08, 0.12):
        counter.update(x)
    assert counter.count == 4


def test_transport_and_spill_cannot_pass_as_shaking():
    values = dict(
        invalid=False,
        stopped=True,
        lifted=1,
        relative_motion_m=0.02,
        relative_speed_m_s=0.12,
        vessel_travel_m=0.8,
        retained_fraction=1.0,
    )
    assert not all(contents_conditions("shake", values).values())
    values["vessel_reversals"] = 4
    assert all(contents_conditions("shake", values).values())
    values["retained_fraction"] = 0.2
    assert not all(contents_conditions("shake", values).values())


def test_empty_transfer_and_air_stirring_fail():
    assert not all(
        contents_conditions(
            "pour", dict(invalid=False, stopped=True, lifted=1, received_fraction=0.0)
        ).values()
    )
    values = dict(
        invalid=False, stopped=True, received_fraction=1.0, immersed_moving_ticks=0
    )
    assert not all(contents_conditions("stir", values).values())
    values["immersed_moving_ticks"] = 61
    assert all(contents_conditions("stir", values).values())


def test_stirring_requires_local_horizontal_motion_of_both_paddle_and_fluid():
    import torch
    from tasks.audio_contents.mdp import moving_fluid_at_paddle

    points = torch.tensor([[0.02, 0.0, -0.065]]).repeat(16, 1)
    flow = torch.tensor([[0.05, 0.0, 0.0]]).repeat(16, 1)
    paddle = torch.tensor([0.04, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert moving_fluid_at_paddle(points, flow, paddle)
    assert not moving_fluid_at_paddle(points, flow, paddle * 0)
    assert not moving_fluid_at_paddle(points, flow * 0, paddle)
    assert not moving_fluid_at_paddle(points - torch.tensor([0, 0, 0.02]), flow, paddle)
    falling = torch.tensor([[0.0, 0.0, -0.3]]).repeat(16, 1)
    assert not moving_fluid_at_paddle(points, falling, paddle)
