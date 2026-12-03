"""The observation side of the model wrapper: which groups a model is handed, and its own channels out of them.

``_ObservationsMixin`` holds the four methods that turn an environment's observation surface into the input a model
reads: the declared groups (``observation``), the checkpoint's own channels out of their rows (``_named``), the column
layout they are read from (``_published``) and the sensed groups a run fills (``sensed``). It reaches the controller's
state through ``self``, and imports :mod:`policy.adapter` not at all.
"""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.learning.policies.encoders import CAMERA_GROUP
from sensetwin.envs.spec import ObservationKind, observation_channel_names


class _ObservationsMixin:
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
        manager = env.observation_manager
        available = tuple(manager.group_obs_dim)
        missing = [name for name in self.groups if name not in available]
        if missing:
            raise ValueError(
                f"environment exposes observation groups {available}, which do not include {missing}; "
                f"a model's groups are declared, not discovered"
            )
        observations = getattr(getattr(env, "spec", None), "observations", None)
        kinds = (
            {group.name: group.kind for group in observations.groups} if observations is not None else {}
        )
        images = [name for name in self.groups if kinds.get(name) not in (None, ObservationKind.STATE)]
        if images:
            raise ValueError(
                f"the declared groups {images} carry sensed arrays rather than state, and this model is handed one "
                f"vector per environment: a camera group is a picture, and its frames are the model's own sensed input "
                f"rather than part of that vector (name them with the controller's cameras=, or with the checkpoint's "
                f"own camera list)"
            )
        return self._named(env, {name: manager.compute_group(name) for name in self.groups})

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
        names = tuple(str(name) for name in (getattr(self.model, "observation_names", None) or ()))
        if not names:
            return rows
        columns = self._published(env)
        picked: dict[str, list[str]] = {group: [] for group in self.groups}
        outside = [name for name in names if name.split(".", 1)[0] not in picked]
        if outside:
            raise ValueError(
                f"the checkpoint reads {len(names)} channel(s) of which {outside} are not in the groups this run "
                f"declares ({list(self.groups)}); a model's groups are part of its identity, and a channel from a group "
                f"it was not declared with has no row to be read out of"
            )
        missing = [name for name in names if name not in columns]
        if missing:
            raise ValueError(
                f"the checkpoint reads the channels {missing}, which this run does not publish: its groups "
                f"{list(self.groups)} hold {sorted(columns)}; a channel is selected by name because a name is the only "
                f"thing that says which column of a row a model was trained on"
            )
        for name in names:
            picked[name.split(".", 1)[0]].append(name)
        out: dict[str, torch.Tensor] = {}
        for group, row in rows.items():
            index = torch.tensor([columns[name] for name in picked[group]], dtype=torch.int64, device=row.device)
            out[group] = row.index_select(-1, index)
        return out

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
        if self._layout is not None and self._layout[0] is env:
            return self._layout[1]
        manager = env.observation_manager
        terms = manager.active_terms
        dims = manager.group_obs_term_dim
        observations = getattr(getattr(env, "spec", None), "observations", None)
        groups = {group.name: group for group in getattr(observations, "groups", ())}
        columns: dict[str, int] = {}
        for group in self.groups:
            declared = groups.get(group)
            if declared is not None and int(declared.flattened_dim) != int(declared.dim):
                raise ValueError(
                    f"the group {group!r} carries {declared.history_length} step(s) of history, so its row holds "
                    f"{declared.flattened_dim} values for {declared.dim} channels; a channel selected out of a "
                    f"history's row is not the channel the model was trained on"
                )
            if not manager.group_obs_concatenate.get(group, True):
                raise ValueError(
                    f"observation group {group!r} concatenates its terms into a dict rather than a vector, so its "
                    f"columns have no single order for a model's channels to be read out of"
                )
            offset = 0
            for term, shape in zip(terms[group], dims[group], strict=True):
                widths = tuple(int(size) for size in shape)
                if len(widths) > 1:
                    raise ValueError(
                        f"observation term {group}.{term} has shape {widths}; a channel is one column, so a term has "
                        f"to be a vector"
                    )
                names = observation_channel_names(group, term, widths[0] if widths else 1)
                for index, name in enumerate(names):
                    columns[name] = offset + index
                offset += len(names)
        self._layout = (env, columns)
        return columns

    def sensed(self, env: Any) -> dict[str, torch.Tensor] | None:
        if not self.sensor_groups:
            return None
        observations = getattr(getattr(env, "spec", None), "observations", None)
        groups = {group.name: group for group in getattr(observations, "groups", ())}
        arrays: dict[str, torch.Tensor] = {}
        live_sensed_cache: dict[str, dict] | None = None
        target_device = getattr(self.model, "device", None) or getattr(env, "device", "cpu")

        for name in self.sensor_groups:
            native = getattr(env, "sensed_group", None)
            if callable(native):
                value = native(name)
                if value is not None:
                    arrays[name] = value
                    continue
            declared = groups.get(name)
            if declared is not None:
                observed = tuple(str(view) for view in declared.terms)
                if name == CAMERA_GROUP:
                    selected = self.cameras
                else:
                    selected = tuple(entry.source for entry in self.model.sensors.inputs(name))
                missing = [view for view in selected if view not in observed]
                if missing:
                    raise ValueError(f"the {name} sources {list(observed)} do not include required {missing}")
                if len(declared.image_shape) != 2:
                    raise ValueError(f"sensed group {name!r} has no declared spatial shape")
                height, width = (int(size) for size in declared.image_shape)
                counts = getattr(self.model, "sensor_channels", None)
                channels = int(counts(name)) if callable(counts) else 3
                actual = int(declared.metadata.get("channels", 3)) if hasattr(declared, "metadata") else 3
                if channels != actual:
                    raise ValueError(f"{name}: model expects {channels} channels, sensor declares {actual}")
                row = env.observation_manager.compute_group(name)
                frames = row.reshape(int(env.num_envs), len(observed), height, width, channels)
                positions = torch.tensor([observed.index(view) for view in selected],
                                         dtype=torch.int64, device=frames.device)
                arrays[name] = frames.index_select(1, positions)
                continue

            # Live multimodal sensed groups (tactile, tactile_depth, audio, depth, pointcloud, pointcloud_fused, voxels, force)
            if name not in ("tactile", "tactile_depth", "audio", "depth", "pointcloud", "pointcloud_fused", "voxels", "force"):
                raise ValueError(f"required sensed group {name!r} is absent; environment observes no {name} group")

            import numpy as np
            from sensetwin.envs.sensed import (
                jaw_forces_6d,
                read_sensed,
                sensed_specs,
            )

            entries = self.model.sensors.inputs(name)
            selected = tuple(entry.source for entry in entries)
            num_envs = int(env.num_envs)

            if live_sensed_cache is None:
                mods_list: list[str] = []
                if any(g in self.sensor_groups for g in ("pointcloud_fused", "voxels", "depth")):
                    mods_list.append("rgb")
                    mods_list.append("depth")
                if "pointcloud" in self.sensor_groups:
                    if "rgb" not in mods_list:
                        mods_list.append("rgb")
                    mods_list.append("pointcloud")
                live_sensed_cache = read_sensed(env, sensed_specs(env, modalities=tuple(mods_list)))

            if name in ("tactile", "tactile_depth", "audio", "depth", "pointcloud"):
                per_src = []
                for src in selected:
                    key = f"{name}:{src}"
                    if key not in live_sensed_cache:
                        raise ValueError(f"required live sensed source {key!r} is absent; available: {sorted(live_sensed_cache)}")
                    per_src.append(live_sensed_cache[key]["values"])  # (E, H, W, C)
                stacked = np.stack(per_src, axis=1)  # (E, K, H, W, C)
                arrays[name] = torch.from_numpy(np.ascontiguousarray(stacked)).to(target_device)
            elif name in ("pointcloud_fused", "voxels"):
                captures = live_sensed_cache.get("_pointcloud_captures")
                if captures is None:
                    captures = self._capture_live_3d(
                        env,
                        live_sensed_cache,
                    )
                    live_sensed_cache["_pointcloud_captures"] = captures
                if name == "pointcloud_fused":
                    points = [item.points for item in captures]
                    if any(item is None for item in points):
                        raise ValueError(
                            "point-cloud capture returned no points"
                        )
                    stacked = np.stack(points, axis=0)[:, None, :, :]
                    arrays[name] = torch.from_numpy(np.ascontiguousarray(stacked)).to(target_device)
                else:
                    batch_vox = [item.voxel_volume for item in captures]
                    if any(item is None for item in batch_vox):
                        raise ValueError("voxel capture returned no grids")
                    stacked = np.stack(batch_vox, axis=0)[:, None, ...]  # (E, 1, Vx, Vy, Vz, 4)
                    arrays[name] = torch.from_numpy(np.ascontiguousarray(stacked)).to(target_device)
            elif name == "force":
                f_arr = jaw_forces_6d(env)[:, None, :]  # (E, 1, 6) unified [left_xyz, right_xyz]
                arrays[name] = torch.from_numpy(np.ascontiguousarray(f_arr)).to(target_device)
        return arrays

    def _capture_live_3d(
        self,
        env: Any,
        sensed: dict[str, dict],
    ) -> tuple[Any, ...]:
        from sensetwin.envs.pointcloud_capture import (
            capture_pointclouds,
        )
        from sensetwin.sensors.geometry.geometry_3d import (
            DEFAULT_WORKSPACE_BOUNDS,
        )

        groups = set(self.sensor_groups)
        point_count = None
        if "pointcloud_fused" in groups:
            entries = self.model.sensors.inputs("pointcloud_fused")
            point_count = (
                int(entries[0].option_map().get("num_points", 512))
                if entries
                else 512
            )
        voxel_size = None
        if "voxels" in groups:
            entries = self.model.sensors.inputs("voxels")
            voxel_size = (
                float(
                    entries[0].option_map().get(
                        "voxel_size_m",
                        0.010,
                    )
                )
                if entries
                else 0.010
            )
        return capture_pointclouds(
            env,
            tuple(range(int(env.num_envs))),
            sensed=sensed,
            num_points=point_count,
            voxel_size_m=voxel_size,
            bounds=DEFAULT_WORKSPACE_BOUNDS,
        )
