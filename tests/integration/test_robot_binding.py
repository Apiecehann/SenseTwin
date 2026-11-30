"""Robot selection preserves task contact semantics (docs/02-tasks §14.6)."""

import pytest


@pytest.mark.parametrize("profile", ("franka_robotiq", "flexiv_robotiq"))
@pytest.mark.parametrize("dimension", (3, 4, 6))
def test_robot_binding_preserves_declared_object_contact_dimension(profile, dimension):
    from tasks.cube_plate.cfg import CubePlatePlayCfg
    from tasks.robot_binding import bind_robot

    cfg = CubePlatePlayCfg(robot=profile, contact_condim=dimension)
    torsion, rolling = cfg.contact_mu_torsional, cfg.contact_mu_rolling
    bind_robot(cfg)
    bind_robot(cfg)
    assert cfg.contact_condim == dimension
    assert cfg.contact_mu_torsional == torsion
    assert cfg.contact_mu_rolling == rolling
