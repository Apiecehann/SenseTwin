"""Per-pad force monitors shared by Bench collection and preview."""

from __future__ import annotations

from typing import Any

from sensetwin.sim.backends.newton_pair_force import PairNormalForce


def build_per_pad_force_monitors(
    physics_manager: Any,
    robot_mode: str,
    entities: dict[str, Any],
    device: str = "cuda:0",
    num_envs: int = 1,
) -> dict[str, PairNormalForce]:
    """Creates exact per-pad force monitors against task objects."""
    names = _entity_names(entities)
    if not names:
        return {}
    labels = list(physics_manager.get_model().shape_label)
    specs = _pad_specs(robot_mode, labels)
    return _build_monitors(
        physics_manager,
        names,
        specs,
        device,
        num_envs,
    )


def _entity_names(entities: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(cfg.prim_path).rsplit("/", 1)[-1]
        for cfg in entities.values()
        if hasattr(cfg, "prim_path")
    )


def _pad_specs(
    robot_mode: str,
    labels: list[str],
) -> dict[str, tuple[str, ...]]:
    if robot_mode == "franka_robotiq":
        return _franka_pad_specs(labels)
    return _aloha_pad_specs(labels)


def _franka_pad_specs(
    labels: list[str],
) -> dict[str, tuple[str, ...]]:
    return {
        side: tuple(
            label for label in labels if f"/{side}_pad/" in label
        )
        for side in ("left", "right")
    }


def _aloha_pad_specs(
    labels: list[str],
) -> dict[str, tuple[str, ...]]:
    specs = {}
    for arm in ("RobotLeft", "RobotRight"):
        for side in ("left", "right"):
            body = f"aloha_{side}_finger_link"
            specs[f"{arm.lower()}_{side}"] = tuple(
                label
                for label in labels
                if f"/{arm}/" in label and f"/{body}/" in label
            )
    return specs


def _build_monitors(
    physics_manager: Any,
    names: tuple[str, ...],
    specs: dict[str, tuple[str, ...]],
    device: str,
    num_envs: int,
) -> dict[str, PairNormalForce]:
    monitors: dict[str, PairNormalForce] = {}
    for key, pad_labels in specs.items():
        monitor = _make_monitor(
            physics_manager,
            names,
            pad_labels,
            device,
            num_envs,
        )
        if monitor is not None:
            monitors[key] = monitor
    return monitors


def _make_monitor(
    physics_manager: Any,
    names: tuple[str, ...],
    pad_labels: tuple[str, ...],
    device: str,
    num_envs: int,
) -> PairNormalForce | None:
    if not pad_labels:
        return None
    try:
        return PairNormalForce(
            physics_manager,
            pad_labels,
            names,
            int(num_envs),
            device,
        )
    except Exception:
        return None
