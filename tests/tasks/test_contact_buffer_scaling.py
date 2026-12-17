"""Unit tests for the shared rigid-contact buffer budget."""

from types import SimpleNamespace

import pytest

from sensetwin.envs.scenes.construction import _size_contact_buffer


def _config(
    *,
    num_envs: int,
    nconmax: int | None,
    rigid_contact_max: int | None,
) -> SimpleNamespace:
    """Builds the smallest config tree the sizing function reads."""
    solver = SimpleNamespace(nconmax=nconmax)
    collision = SimpleNamespace(rigid_contact_max=rigid_contact_max)
    return SimpleNamespace(
        scene=SimpleNamespace(num_envs=num_envs),
        sim=SimpleNamespace(
            physics=SimpleNamespace(
                solver_cfg=solver,
                collision_cfg=collision,
            )
        ),
    )


def test_batched_low_contact_budget_is_scaled() -> None:
    cfg = _config(num_envs=8, nconmax=600, rigid_contact_max=2048)

    _size_contact_buffer(cfg)

    assert cfg.sim.physics.collision_cfg.rigid_contact_max == 4800


def test_single_environment_low_contact_budget_is_unchanged() -> None:
    cfg = _config(num_envs=1, nconmax=600, rigid_contact_max=2048)

    _size_contact_buffer(cfg)

    assert cfg.sim.physics.collision_cfg.rigid_contact_max == 2048


@pytest.mark.parametrize(
    ("num_envs", "nconmax", "configured", "expected"),
    (
        (8, 600, 8192, 8192),
        (4, 2048, 10000, 10000),
        (2, 2048, None, 4096),
        (1, 2048, None, 2048),
        (1, 2048, 100, 2048),
        (1, 600, None, None),
        (1, 600, 100, 100),
        (8, 600, None, 4800),
        (1, 600, 0, 0),
        (8, None, 2048, 2048),
        (8, 0, 2048, 2048),
        (8, -1, 2048, 2048),
    ),
    ids=(
        "8-600-8192",
        "4-2048-10000",
        "2-2048-None",
        "1-2048-None",
        "1-2048-100",
        "1-600-None",
        "1-600-100",
        "8-600-None",
        "1-600-0",
        "8-None-2048",
        "8-0-2048",
        "8--1-2048",
    ),
)
def test_existing_or_missing_budget_is_lowered_only_when_required(
    num_envs: int,
    nconmax: int | None,
    configured: int | None,
    expected: int | None,
) -> None:
    cfg = _config(
        num_envs=num_envs,
        nconmax=nconmax,
        rigid_contact_max=configured,
    )

    _size_contact_buffer(cfg)

    assert cfg.sim.physics.collision_cfg.rigid_contact_max == expected
