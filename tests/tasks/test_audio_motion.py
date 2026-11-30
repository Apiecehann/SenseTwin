"""Negative controls distinguish held, sliding and released body motion."""

from tasks.audio_motion.acceptance import motion_conditions


def passes(mode, **values):
    return all(motion_conditions(mode, values).values())


def test_sliding_sphere_does_not_count_as_rolling():
    assert not passes(
        "roll",
        invalid=False,
        surface_path_m=0.12,
        rotation_rad=0.0,
        rolling_ratio=0.0,
        free=True,
        withdrawn=True,
    )
    assert passes(
        "roll",
        invalid=False,
        surface_path_m=0.12,
        rotation_rad=4.0,
        rolling_ratio=1.0,
        free=True,
        withdrawn=True,
    )


def test_rolling_requires_vertical_hand_withdrawal():
    v = dict(invalid=False, surface_path_m=.12, rotation_rad=4., rolling_ratio=1., free=True)
    assert not passes("roll", **v, withdrawn=False)
    assert passes("roll", **v, withdrawn=True)


def test_spin_in_air_does_not_have_loaded_rotation():
    assert not passes("spin", invalid=False, lifted=1, height_m=0.2, rotation_rad=0.0)


def test_ramp_rejects_spinning_free_flight_and_requires_supported_roll():
    v = dict(invalid=False, lifted=1, released=1, rotation_rad=4., y_m=.18, free=True)
    assert not passes("roll_ramp", **v, surface_path_m=0., rolling_ratio=0.)
    assert passes("roll_ramp", **v, surface_path_m=.12, rolling_ratio=1.)
    assert not passes("roll_ramp", **{**v, "free": False}, surface_path_m=.12, rolling_ratio=1.)


def test_held_bounces_do_not_count_as_a_released_drop():
    v = dict(invalid=False, bounces=3, rebound_height_m=0.03, free=True)
    assert not passes("bounce", **v, released=0)
    assert passes("bounce", **v, released=1)
    assert not passes("bounce", **{**v, "free": False}, released=1)


def test_collision_must_settle_after_hand_withdrawal():
    v = dict(invalid=False, receiver_travel_m=0.1, free=True)
    assert not passes("collide", **v, speed_m_s=0.3)
    assert passes("collide", **v, speed_m_s=0.01)
    assert not passes("collide", **{**v, "free": False}, speed_m_s=0.01)
