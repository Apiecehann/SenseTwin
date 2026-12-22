"""Dataset-facing specifications for declared sensed modalities."""

from __future__ import annotations

from typing import Literal

CAMERA_MODALITIES = {
    "rgb": ("camera", 3, "uint8", "sRGB", "image"),
    "depth": ("depth", 2, "float32", "m,valid", "ray_distance"),
    "pointcloud": ("pointcloud", 4, "float32", "m,m,m,valid", "camera_opengl"),
}
SENSED_STORAGES = ("all", "frame", "scalar")
FRAME_MODALITIES = ("rgb", "tactile_rgb")


def sensed_specs(
    env,
    *,
    modalities: tuple[str, ...] | None = None,
    storage: Literal["all", "frame", "scalar"] = "all",
) -> dict[str, dict]:
    """Returns declared sensed arrays, optionally for one storage layer."""
    if storage not in SENSED_STORAGES:
        raise ValueError(
            f"storage must be one of {SENSED_STORAGES}, got {storage!r}"
        )
    sensors = env.cfg.sensors
    active_mods = _active_modes(sensors, modalities)
    if not _has_non_rgb(sensors, active_mods):
        return {}
    result = _build_specs(sensors, active_mods)
    return _select_storage(result, storage)


def _active_modes(sensors, modalities) -> tuple[str, ...]:
    if modalities is None:
        return tuple(sensors.modalities)
    return tuple(modalities)


def _build_specs(sensors, active_mods) -> dict[str, dict]:
    mounts = {mount.name: mount for mount in sensors.resolved_mounts()}
    result: dict[str, dict] = {}
    for modality in active_mods:
        _camera_specs(result, mounts, sensors, modality)
    _declared_specs(result, sensors)
    return result


def _declared_specs(result, sensors) -> None:
    for name in sensors.tactile_observe:
        _tactile_specs(result, sensors, name)
    for name in sensors.audio_observe:
        _audio_spec(result, sensors, name)


def _has_non_rgb(sensors, active_mods) -> bool:
    return (
        bool(sensors.record_samples)
        or active_mods != ("rgb",)
        or bool(sensors.tactile_observe)
        or bool(sensors.audio_observe)
    )


def _camera_specs(result, mounts, sensors, modality) -> None:
    group, channels, dtype, units, frame = CAMERA_MODALITIES[modality]
    for view in sensors.observe:
        lens = mounts[view].lens
        result[f"{group}:{view}"] = {
            "group": group, "source": view, "modality": modality,
            "shape": [lens.height, lens.width, channels], "dtype": dtype,
            "storage": (
                "frame" if modality in FRAME_MODALITIES else "scalar"
            ),
            "units": units, "coordinate_frame": frame,
            "privileged": False, "lens": lens.to_dict(),
            "clock": "simulation_seconds",
            "timing": ["acquired", "available", "decision", "valid"],
            "pose": "camera_to_world_position_m_quaternion_xyzw",
            "sampling": "all_pixels_row_major",
        }


def _pad_size(sensors, name) -> tuple[int, int]:
    entry = sensors.entry(name)
    height = 64 if entry is None or entry.height is None else int(entry.height)
    width = 64 if entry is None or entry.width is None else int(entry.width)
    return height, width


def _tactile_specs(result, sensors, name) -> None:
    height, width = _pad_size(sensors, name)
    common = {
        "source": name, "clock": "simulation_seconds",
        "timing": ["acquired", "available", "decision", "valid"],
        "pose": "pad_to_world_position_m_quaternion_xyzw",
        "sampling": "all_pixels_row_major",
    }
    result[f"tactile:{name}"] = {
        **common, "group": "tactile", "modality": "tactile_rgb",
        "shape": [height, width, 3], "dtype": "uint8",
        "storage": "frame", "units": "sRGB",
        "coordinate_frame": "pad_local", "privileged": False,
    }
    result[f"tactile_depth:{name}"] = {
        **common, "group": "tactile_depth", "modality": "tactile_depth",
        "shape": [height, width, 1], "dtype": "float32",
        "storage": "scalar", "units": "m",
        "coordinate_frame": "pad_local", "privileged": False,
    }


def _audio_spec(result, sensors, name) -> None:
    entry = sensors.entry(name)
    n_mels = (
        64 if entry is None or entry.n_mels is None else int(entry.n_mels)
    )
    result[f"audio:{name}"] = {
        "group": "audio", "source": name, "modality": "audio_mel",
        "shape": [n_mels, 16, 1], "dtype": "float32",
        "storage": "scalar", "units": "log_mel",
        "coordinate_frame": "world_mic", "privileged": False,
        "clock": "simulation_seconds",
        "timing": ["acquired", "available", "decision", "valid"],
        "pose": "mic_to_world_position_m_quaternion_xyzw",
        "sampling": "causal_rolling_window",
    }


def _select_storage(result, storage) -> dict[str, dict]:
    if storage == "all":
        return result
    return {
        key: spec
        for key, spec in result.items()
        if spec["storage"] == storage
    }
