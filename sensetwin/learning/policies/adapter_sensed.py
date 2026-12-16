"""Sensed-array inputs for the model controller."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sensetwin.learning.policies.adapter_live_3d import _Live3DMixin
from sensetwin.learning.policies.encoders import CAMERA_GROUP

_LIVE_GROUPS = (
    "tactile",
    "tactile_diff",
    "tactile_depth",
    "audio",
    "depth",
    "pointcloud",
    "pointcloud_fused",
    "voxels",
    "force",
)
_LIVE_DECODERS = {
    "tactile": "_decode_live_image",
    "tactile_diff": "_decode_live_tactile_diff",
    "tactile_depth": "_decode_live_image",
    "audio": "_decode_live_image",
    "depth": "_decode_live_image",
    "pointcloud": "_decode_live_image",
    "pointcloud_fused": "_decode_live_3d",
    "voxels": "_decode_live_3d",
    "force": "_decode_live_force",
}


class _SensedMixin(_Live3DMixin):
    """Resolves the sensor groups a model reads."""

    def sensed(self, env: Any) -> dict[str, torch.Tensor] | None:
        """Returns the model's sensed inputs in its declared order."""
        if not self.sensor_groups:
            return None
        groups = self._declared_groups(env)
        arrays: dict[str, torch.Tensor] = {}
        live_cache: dict[str, dict] | None = None
        for name in self.sensor_groups:
            value, live_cache = self._sensed_group(
                env,
                name,
                groups,
                live_cache,
            )
            arrays[name] = value
        return arrays

    @staticmethod
    def _declared_groups(env: Any) -> dict[str, Any]:
        observations = getattr(
            getattr(env, "spec", None),
            "observations",
            None,
        )
        return {
            group.name: group
            for group in getattr(observations, "groups", ())
        }

    def _sensed_group(
        self,
        env: Any,
        name: str,
        groups: dict[str, Any],
        live_cache: dict[str, dict] | None,
    ) -> tuple[torch.Tensor, dict[str, dict] | None]:
        native = self._native_sensed(env, name)
        if native is not None:
            return native, live_cache
        declared = groups.get(name)
        if declared is not None:
            return self._declared_sensed(env, name, declared), live_cache
        return self._live_sensed(env, name, live_cache)

    def _native_sensed(
        self,
        env: Any,
        name: str,
    ) -> torch.Tensor | None:
        native = getattr(env, "sensed_group", None)
        return native(name) if callable(native) else None

    def _declared_sensed(
        self,
        env: Any,
        name: str,
        declared: Any,
    ) -> torch.Tensor:
        observed = tuple(str(view) for view in declared.terms)
        selected = self._selected_sources(name)
        self._require_sources(name, observed, selected)
        height, width = self._image_shape(name, declared)
        channels = self._sensor_channels(name, self.model, declared)
        row = env.observation_manager.compute_group(name)
        frames = row.reshape(
            int(env.num_envs),
            len(observed),
            height,
            width,
            channels,
        )
        positions = torch.tensor(
            [observed.index(view) for view in selected],
            dtype=torch.int64,
            device=frames.device,
        )
        return frames.index_select(1, positions)

    def _selected_sources(self, name: str) -> tuple[str, ...]:
        if name == CAMERA_GROUP:
            return self.cameras
        return tuple(
            entry.source for entry in self.model.sensors.inputs(name)
        )

    @staticmethod
    def _require_sources(
        name: str,
        observed: tuple[str, ...],
        selected: tuple[str, ...],
    ) -> None:
        missing = _missing_sources(observed, selected)
        if missing:
            raise ValueError(
                f"the {name} sources {list(observed)} do not include "
                f"required {missing}"
            )

    @staticmethod
    def _image_shape(name: str, declared: Any) -> tuple[int, int]:
        if len(declared.image_shape) != 2:
            raise ValueError(
                f"sensed group {name!r} has no declared spatial shape"
            )
        return tuple(int(size) for size in declared.image_shape)

    @staticmethod
    def _sensor_channels(
        name: str,
        model: Any,
        declared: Any,
    ) -> int:
        counts = getattr(model, "sensor_channels", None)
        channels = int(counts(name)) if callable(counts) else 3
        metadata = getattr(declared, "metadata", {})
        actual = int(metadata.get("channels", 3))
        if channels != actual:
            raise ValueError(
                f"{name}: model expects {channels} channels, "
                f"sensor declares {actual}"
            )
        return channels

    def _live_sensed(
        self,
        env: Any,
        name: str,
        live_cache: dict[str, dict] | None,
    ) -> tuple[torch.Tensor, dict[str, dict] | None]:
        if name not in _LIVE_GROUPS:
            raise ValueError(
                f"required sensed group {name!r} is absent; "
                f"environment observes no {name} group"
            )
        if live_cache is None:
            live_cache = self._read_live_sensed(env)
        decoder_name = _LIVE_DECODERS[name]
        value = getattr(self, decoder_name)(
            env,
            name,
            live_cache,
        )
        return value, live_cache

    def _read_live_sensed(self, env: Any) -> dict[str, dict]:
        from sensetwin.envs.sensed import read_sensed, sensed_specs

        modalities = self._live_modalities()
        return read_sensed(
            env,
            sensed_specs(env, modalities=modalities),
        )

    def _live_modalities(self) -> tuple[str, ...]:
        names = set(self.sensor_groups)
        modalities: list[str] = []
        if names & {"pointcloud_fused", "voxels", "depth"}:
            modalities.extend(("rgb", "depth"))
        if "pointcloud" in names:
            modalities.append("pointcloud")
        return tuple(dict.fromkeys(modalities))

    def _decode_live_image(
        self,
        env: Any,
        name: str,
        live_cache: dict[str, dict],
    ) -> torch.Tensor:
        entries = self.model.sensors.inputs(name) if name != CAMERA_GROUP else ()
        selected = self._input_sources(name)
        values = []
        baselines: dict[str, np.ndarray] = getattr(self, "_tactile_diff_baseline", {})
        for idx, source in enumerate(selected):
            key = f"{name}:{source}"
            if key not in live_cache:
                raise ValueError(
                    f"required live sensed source {key!r} is absent; "
                    f"available: {sorted(live_cache)}"
                )
            arr = np.asarray(live_cache[key]["values"])
            use_diff = (
                name == "tactile"
                and idx < len(entries)
                and str(entries[idx].option_map().get("mode", "")).lower() == "diff"
            )
            if use_diff:
                base = baselines.get(key)
                if base is None or base.shape != arr.shape:
                    base = arr.astype(np.float32)
                    baselines[key] = base
                arr = np.clip(np.rint((arr.astype(np.float32) - base) * 2.0 + 128.0), 0.0, 255.0).astype(np.uint8)
            values.append(arr)
        stacked = np.stack(values, axis=1)
        return torch.from_numpy(
            np.ascontiguousarray(stacked)
        ).to(self._target_device(env))

    def _decode_live_tactile_diff(
        self,
        env: Any,
        name: str,
        live_cache: dict[str, dict],
    ) -> torch.Tensor:
        selected = self._input_sources(name)
        baselines: dict[str, np.ndarray] = getattr(self, "_tactile_diff_baseline", {})
        values = []
        for source in selected:
            diff_key = f"tactile_diff:{source}"
            raw_key = f"tactile:{source}"
            if diff_key in live_cache:
                values.append(np.asarray(live_cache[diff_key]["values"]))
                continue
            if raw_key not in live_cache:
                raise ValueError(
                    f"required live sensed source {diff_key!r} (or {raw_key!r}) is absent; "
                    f"available: {sorted(live_cache)}"
                )
            raw_arr = np.asarray(live_cache[raw_key]["values"])
            base = baselines.get(raw_key)
            if base is None or base.shape != raw_arr.shape:
                base = raw_arr.astype(np.float32)
                baselines[raw_key] = base
            diff_arr = np.clip(np.rint((raw_arr.astype(np.float32) - base) * 2.0 + 128.0), 0.0, 255.0).astype(np.uint8)
            values.append(diff_arr)
        stacked = np.stack(values, axis=1)
        return torch.from_numpy(
            np.ascontiguousarray(stacked)
        ).to(self._target_device(env))

    def _input_sources(self, name: str) -> tuple[str, ...]:
        if name == CAMERA_GROUP:
            return self.cameras
        return tuple(
            entry.source for entry in self.model.sensors.inputs(name)
        )

    def _decode_live_force(
        self,
        env: Any,
        name: str,
        live_cache: dict[str, dict],
    ) -> torch.Tensor:
        del name, live_cache
        from sensetwin.envs.sensed import jaw_forces_6d

        values = jaw_forces_6d(env)[:, None, :]
        return torch.from_numpy(
            np.ascontiguousarray(values)
        ).to(self._target_device(env))

    def _target_device(self, env: Any) -> torch.device | str:
        return getattr(self.model, "device", None) or getattr(
            env,
            "device",
            "cpu",
        )


def _missing_sources(
    observed: tuple[str, ...],
    selected: tuple[str, ...],
) -> list[str]:
    return [view for view in selected if view not in observed]
