"""Validate a selected remote policy against an evaluation environment."""

from __future__ import annotations

from typing import Any


def validate_remote_policy(
    env: Any,
    config: Any,
    cameras: tuple[str, ...],
) -> None:
    """Checks the shared and mode-specific remote contracts."""
    _validate_cameras(config, cameras)
    _validate_action_contract(env, config)


def _validate_cameras(config: Any, cameras: tuple[str, ...]) -> None:
    missing = _missing_cameras(config.cameras, cameras)
    if missing:
        raise ValueError(
            f"Pi0.5 reads cameras {list(config.cameras)} and this "
            f"run observes {list(cameras)}; missing {missing}"
        )


def _missing_cameras(
    required: tuple[str, ...],
    observed: tuple[str, ...],
) -> list[str]:
    return [name for name in required if name not in observed]


def _validate_action_contract(env: Any, config: Any) -> None:
    if config.control_mode == "delta_eef":
        _validate_eef_remote(env, config)
        return
    env_action_dim = int(env.action_manager.total_action_dim)
    if int(config.action_dim) != env_action_dim:
        raise ValueError(
            f"Pi0.5 action_dim={config.action_dim} and the task "
            f"has {env_action_dim} channels"
        )


def _validate_eef_remote(env: Any, config: Any) -> None:
    """Checks the simulator surfaces and widths for delta EEF."""
    if int(config.action_dim) != 7:
        raise ValueError(
            f"Pi0.5 delta_eef action_dim must be 7; got {config.action_dim}"
        )
    if int(env.action_manager.total_action_dim) != 8:
        raise ValueError(
            "Pi0.5 delta_eef needs a seven-joint arm and one "
            "gripper channel in the environment"
        )
    _require_surfaces(env)


def _require_surfaces(env: Any) -> None:
    names = ("eef_state_observation", "delta_eef_channels")
    for name in names:
        if not callable(getattr(env, name, None)):
            raise ValueError(
                f"Pi0.5 delta_eef needs environment method {name}"
            )
