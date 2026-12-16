"""The observation side of the model wrapper: which groups a model is handed, and its own channels out of them.

``_ObservationsMixin`` holds the four methods that turn an environment's observation surface into the input a model
reads: the declared groups (``observation``), the checkpoint's own channels out of their rows (``_named``), the column
layout they are read from (``_published``) and the sensed groups a run fills (``sensed``). It reaches the controller's
state through ``self``, and imports :mod:`policy.adapter` not at all.
"""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.learning.policies.adapter_channel_layout import (
    _add_group_columns,
    _observation_group_map,
    _require_vector_group,
)
from sensetwin.learning.policies.adapter_sensed import _SensedMixin
from sensetwin.envs.spec import ObservationKind


class _ObservationsMixin(_SensedMixin):
    # ------------------------------------------------------------------ observations

    def observation(self, env: Any) -> dict[str, torch.Tensor]:
        """Returns the declared groups' observations for the environment's whole batch.

        The rows are the groups the run publishes, **narrowed to the channels this model was trained on** and in its
        own column order (:meth:`_named`): a group is a run's observation surface and a model reads a selection of it,
        so a checkpoint that was trained on the proprioceptive terms of the group named ``policy`` is handed those and
        not the object's pose that shares their row.

        Args:
            env: The environment.

        Returns:
            Group name to a ``(num_envs, dim)`` tensor, in the declared order.

        Raises:
            ValueError: If the environment does not expose one of the declared groups, naming both the groups it does
                expose and the ones that are missing; if one of them is not a vector of state — a camera group is an
                image, and an image is not a row of observation channels to concatenate; or if the model reads a
                channel this run does not publish.
        """
        manager = getattr(env, "observation_manager", None)
        if manager is None and callable(getattr(env, "read_state", None)):
            return self._benchmark_env_observation(env)
        native = _native_observation(self.model, env)
        _require_groups(self.groups, manager, native)
        _require_state_groups(self.groups, env)
        rows = _observation_rows(manager, self.groups, native)
        return self._named(env, rows)

    def _benchmark_env_observation(self, env: Any) -> dict[str, torch.Tensor]:
        """Decodes native `BenchmarkEnv` `22D/40D` raw sim state into policy state (`8D` width-m or `14D` bimanual)."""
        raw = env.read_state()
        raw_t = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw, dtype=torch.float32)
        if raw_t.ndim == 1:
            raw_t = raw_t.unsqueeze(0)
        robot_mode = getattr(getattr(env, "task", None), "robot_mode", None)
        cfg = getattr(self.model, "config", None)
        expected_dim = int(getattr(cfg, "observation_dim", raw_t.shape[-1]))
        if robot_mode in ("franka_robotiq", "aloha_bimanual"):
            from sensetwin.learning.twin26.contracts import codec_for_robot_mode

            codec = codec_for_robot_mode(robot_mode)
            if expected_dim == codec.state_dim:
                decoded = codec.sim_state_to_policy_state(raw_t.detach().cpu().numpy())
                out = torch.as_tensor(decoded, device=getattr(env, "device", raw_t.device), dtype=torch.float32)
                return {self.groups[0]: out}
        return {self.groups[0]: raw_t[:, :expected_dim].to(dtype=torch.float32)}

    def _named(self, env: Any, rows: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Returns the groups' rows narrowed to the **channels the model was trained on**, by name.

        A group is what a run's observation surface publishes, and a model is trained on a *selection* of it: a
        campaign that asks whether a policy needs to see the object it is moving trains on the proprioceptive terms of
        the group named ``policy`` and not on the object's pose that sits beside them in the same row. The channels a
        model reads are part of its identity — a checkpoint records them and a training stage selects them by name
        (``--observation policy.joint_pos_rel``) — so the row it is handed is *its* row and not the group's.

        Selecting by name rather than by width is what makes a subtle disagreement visible: two orders of the same
        channels are the same vector width, so a model fed the right columns in the wrong order trains and evaluates
        happily, and the names are the only thing that says which column is which.

        Args:
            env: The environment.
            rows: Group name to the row the manager just computed for it, in the declared order.

        Returns:
            The same keys, each narrowed to the model's own channels and in the model's own order.

        Raises:
            ValueError: If the model names a channel this run's groups do not publish, or names channels from a group
                it is not declared with — both naming the channels and the groups; or if a group carries history, whose
                row is not one channel per name.
        """
        names = _observation_names(self.model)
        if not names:
            return rows
        columns = self._published(env)
        picked = _picked_channels(names, columns, self.groups)
        return _select_rows(rows, picked, columns)

    def _published(self, env: Any) -> dict[str, int]:
        """Returns the column each published observation channel sits at, by name.

        One name per channel — ``"privileged.cube_pos_in_base.2"``, ``"policy.side_command"`` — built from the manager's own
        account of its groups: the terms in order and each term's shape, which is what the row is the concatenation of.
        The names come from :func:`tasks.spec.observation_channel_names`, the same function a recording names its
        observation columns with, so "the channels this dataset was trained on" and "the channels this run publishes"
        are one vocabulary rather than two that agree by hand.

        Cached per environment, because the layout is a property of a built scene and rebuilding it every step would be
        a second copy of the same dictionary 660 times a wave.

        Args:
            env: The environment.

        Returns:
            Channel name to its column in its group's row.

        Raises:
            ValueError: If a declared group carries history, whose row holds more than one value per channel, or does
                not concatenate its terms into one vector, or holds a term that is not a vector — the three shapes whose
                row is not one column per name.
        """
        cached = _cached_layout(self._layout, env)
        if cached is not None:
            return cached
        manager = env.observation_manager
        terms = manager.active_terms
        dims = manager.group_obs_term_dim
        groups = _observation_group_map(env)
        columns: dict[str, int] = {}
        for group in self.groups:
            _require_vector_group(manager, group, groups.get(group))
            _add_group_columns(columns, group, terms, dims)
        self._layout = (env, columns)
        return columns


def _native_observation(model: Any, env: Any) -> dict[str, torch.Tensor]:
    provider = getattr(model, "environment_observation", None)
    return provider(env) if callable(provider) else {}


def _require_groups(
    groups: tuple[str, ...],
    manager: Any,
    native: dict[str, torch.Tensor],
) -> None:
    available = tuple(manager.group_obs_dim) + tuple(native)
    missing = _missing_groups(groups, available)
    if missing:
        raise ValueError(
            f"environment exposes observation groups {available}, "
            f"which do not include {missing}; a model's groups are "
            "declared, not discovered"
        )


def _missing_groups(
    groups: tuple[str, ...],
    available: tuple[str, ...],
) -> list[str]:
    return [name for name in groups if name not in available]


def _require_state_groups(groups: tuple[str, ...], env: Any) -> None:
    images = _image_groups(groups, env)
    if images:
        raise ValueError(
            f"the declared groups {images} carry sensed arrays rather "
            "than state, and this model is handed one vector per "
            "environment: a camera group is a picture, and its frames "
            "are the model's own sensed input rather than part of that "
            "vector (name them with the controller's cameras=, or with "
            "the checkpoint's own camera list)"
        )


def _image_groups(groups: tuple[str, ...], env: Any) -> list[str]:
    kinds = _declared_kinds(env)
    return [
        name
        for name in groups
        if kinds.get(name) not in (None, ObservationKind.STATE)
    ]


def _declared_kinds(env: Any) -> dict[str, ObservationKind]:
    observations = getattr(
        getattr(env, "spec", None),
        "observations",
        None,
    )
    if observations is None:
        return {}
    return {group.name: group.kind for group in observations.groups}


def _observation_rows(
    manager: Any,
    groups: tuple[str, ...],
    native: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    rows: dict[str, torch.Tensor] = {}
    for name in groups:
        rows[name] = (
            native[name]
            if name in native
            else manager.compute_group(name)
        )
    return rows


def _observation_names(model: Any) -> tuple[str, ...]:
    names = getattr(model, "observation_names", None) or ()
    return tuple(str(name) for name in names)


def _picked_channels(
    names: tuple[str, ...],
    columns: dict[str, int],
    groups: tuple[str, ...],
) -> dict[str, list[str]]:
    _require_declared_groups(names, groups)
    _require_published_channels(names, columns, groups)
    picked: dict[str, list[str]] = {group: [] for group in groups}
    for name in names:
        picked[name.split(".", 1)[0]].append(name)
    return picked


def _require_declared_groups(
    names: tuple[str, ...],
    groups: tuple[str, ...],
) -> None:
    outside = _outside_channels(names, groups)
    if outside:
        raise ValueError(
            f"the checkpoint reads {len(names)} channel(s) of which "
            f"{outside} are not in the groups this run declares "
            f"({list(groups)}); a model's groups are part of its "
            "identity, and a channel from a group it was not declared "
            "with has no row to be read out of"
        )


def _outside_channels(
    names: tuple[str, ...],
    groups: tuple[str, ...],
) -> list[str]:
    return [
        name for name in names if name.split(".", 1)[0] not in groups
    ]


def _require_published_channels(
    names: tuple[str, ...],
    columns: dict[str, int],
    groups: tuple[str, ...],
) -> None:
    missing = _missing_channels(names, columns)
    if missing:
        raise ValueError(
            f"the checkpoint reads the channels {missing}, which this "
            f"run does not publish: its groups {list(groups)} hold "
            f"{sorted(columns)}; a channel is selected by name because "
            "a name is the only thing that says which column of a row "
            "a model was trained on"
        )


def _missing_channels(
    names: tuple[str, ...],
    columns: dict[str, int],
) -> list[str]:
    return [name for name in names if name not in columns]


def _select_rows(
    rows: dict[str, torch.Tensor],
    picked: dict[str, list[str]],
    columns: dict[str, int],
) -> dict[str, torch.Tensor]:
    selected: dict[str, torch.Tensor] = {}
    for group, row in rows.items():
        index = _row_indices(picked[group], columns, row.device)
        selected[group] = row.index_select(-1, index)
    return selected


def _row_indices(
    names: list[str],
    columns: dict[str, int],
    device: torch.device,
) -> torch.Tensor:
    return torch.tensor(
        [columns[name] for name in names],
        dtype=torch.int64,
        device=device,
    )


def _cached_layout(
    layout: tuple[Any, dict[str, int]] | None,
    env: Any,
) -> dict[str, int] | None:
    if layout is not None and layout[0] is env:
        return layout[1]
    return None
