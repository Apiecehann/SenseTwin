"""Read a live environment's recording schema from its managers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sensetwin.envs.spec import ObservationKind, observation_channel_names
from sensetwin.learning.export.episode import ObservationBlock

TOOL_BODIES: tuple[str, ...] = (
    "panda_leftfinger",
    "panda_rightfinger",
)
ORIENTATION_BODY: str = "panda_hand"
SCENE_FAMILIES: tuple[str, ...] = ("articulations", "rigid_objects")


def body_pose(env: Any, name: str) -> np.ndarray:
    """Returns one body's root world pose on the host."""
    pose = env.scene[name].data.root_link_pose_w.torch
    return (
        pose.detach()
        .to("cpu")
        .numpy()
        .astype(np.float32)
    )


def scene_body_names(env: Any) -> tuple[str, ...]:
    """Returns poseable scene bodies in recording order."""
    scene = getattr(env, "scene", None)
    if scene is None:
        return ()
    names: list[str] = []
    for family in SCENE_FAMILIES:
        members = getattr(scene, family, None) or {}
        names.extend(str(name) for name in members)
    return tuple(names)


def scene_joint_names(
    env: Any,
    record_scene: bool,
) -> dict[str, tuple[str, ...]]:
    """Returns recordable scene articulations and their joints."""
    articulations = getattr(env.scene, "articulations", {}) or {}
    return {
        name: tuple(asset.joint_names)
        for name, asset in articulations.items()
        if record_scene and len(asset.joint_names) > 0
    }


def scene_joints(
    env: Any,
    names: Mapping[str, tuple[str, ...]],
) -> dict[str, np.ndarray]:
    """Reads each recordable articulation's joint values."""
    return {
        name: (
            env.scene[name]
            .data.joint_pos.torch.detach()
            .cpu()
            .numpy()
            .copy()
        )
        for name in names
    }


def blocks_for_groups(
    env: Any,
    groups: Sequence[str],
) -> tuple[ObservationBlock, ...]:
    """Returns one state block per declared observation term."""
    if not groups:
        return ()
    manager = env.observation_manager
    _require_groups(manager, groups)
    kinds = _observation_kinds(env)
    blocks: list[ObservationBlock] = []
    for group in groups:
        _require_state_group(group, kinds)
        _require_vector_group(manager, group)
        blocks.extend(_group_blocks(manager, group))
    return tuple(blocks)


def _require_groups(
    manager: Any,
    groups: Sequence[str],
) -> None:
    available = tuple(manager.active_terms)
    missing = [name for name in groups if name not in available]
    if missing:
        raise ValueError(
            f"environment publishes observation groups {available}, "
            f"which do not include {missing}; a recording's groups are "
            f"declared, not discovered"
        )


def _observation_kinds(env: Any) -> dict[str, ObservationKind]:
    spec = getattr(env, "spec", None)
    observations = getattr(spec, "observations", None)
    if observations is None:
        return {}
    return {
        group.name: group.kind
        for group in observations.groups
    }


def _require_state_group(
    group: str,
    kinds: Mapping[str, ObservationKind],
) -> None:
    kind = kinds.get(group)
    if kind is None or kind is ObservationKind.STATE:
        return
    raise ValueError(
        f"observation group {group!r} carries {kind} data and "
        f"not state columns, so there is no one column per "
        f"channel to write: a camera's frames are recorded as "
        f"frames against the step timeline "
        f"(`tools/run_task.py --video`), and a dataset takes "
        f"them from the recording as videos. Record {group!r} "
        f"out of the group list, or record it with `--video`"
    )


def _require_vector_group(manager: Any, group: str) -> None:
    if manager.group_obs_concatenate.get(group, True):
        return
    raise ValueError(
        f"observation group {group!r} concatenates its terms into a "
        f"dict rather than a vector, so its columns have no single "
        f"order to record them in"
    )


def _group_blocks(
    manager: Any,
    group: str,
) -> list[ObservationBlock]:
    terms = list(manager.active_terms[group])
    dims = list(manager.group_obs_term_dim[group])
    if len(terms) != len(dims):
        raise ValueError(
            f"observation group {group!r} names {len(terms)} term(s) "
            f"and describes {len(dims)} shape(s)"
        )
    blocks: list[ObservationBlock] = []
    for term, shape in zip(terms, dims, strict=True):
        blocks.append(_term_block(group, term, shape))
    return blocks


def _term_block(
    group: str,
    term: str,
    shape: Sequence[int],
) -> ObservationBlock:
    widths = tuple(int(size) for size in shape)
    if len(widths) > 1:
        raise ValueError(
            f"observation term {group}.{term} has shape {widths}; "
            f"a recording names one channel per column, so a term "
            f"has to be a vector"
        )
    width = widths[0] if widths else 1
    return ObservationBlock(
        name=f"{group}.{term}",
        channels=observation_channel_names(group, term, width),
    )
