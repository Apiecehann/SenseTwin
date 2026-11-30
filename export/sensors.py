"""A recorded sensor's values and causal acquisition metadata across HDF5 and Zarr."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

__all__ = [
    "SensorSeries",
    "read_hdf5_sensors",
    "write_hdf5_sensors",
    "read_zarr_sensors",
    "write_zarr_sensors",
]


def _zarr_key_encode(key: str) -> str:
    """Encode sensor key safely for cross-platform filesystem Zarr stores (no ':' on NTFS)."""
    return key.replace(":", "__")


@dataclass(frozen=True)
class SensorSeries:
    values: np.ndarray
    timing: np.ndarray
    pose: np.ndarray
    spec: Mapping[str, Any]

    def __post_init__(self):
        shape = tuple(int(x) for x in self.spec["shape"])
        if self.values.ndim != len(shape) + 1 or self.values.shape[1:] != shape:
            raise ValueError(f"sensed values {self.values.shape} disagree with declared {shape}")
        length = len(self.values)
        if self.timing.shape != (length, 4) or self.pose.shape != (length, 7):
            raise ValueError("sensor timing/pose length or shape disagrees with values")
        if self.values.dtype != np.dtype(self.spec["dtype"]):
            raise ValueError("sensor values have a different dtype from their spec")
        if not all(np.isfinite(array).all() for array in (self.values, self.timing, self.pose)):
            raise ValueError("sensor series contains non-finite values")
        times = self.timing
        if np.any(times[:, 0] > times[:, 1] + 1e-5) or np.any(times[:, 1] > times[:, 2] + 1e-5):
            raise ValueError("sensor acquisition/availability lies after a decision")
        if not np.isin(times[:, 3], [0, 1]).all():
            raise ValueError("sensor sample validity is not binary")

    def __len__(self):
        return len(self.values)


def read_hdf5_sensors(group) -> dict[str, SensorSeries]:
    if "observation.sensors" not in group:
        return {}
    result = {}
    for key, sensor in group["observation.sensors"].items():
        spec = json.loads(sensor.attrs["spec"])
        result[key] = SensorSeries(sensor["values"][()], sensor["timing"][()], sensor["pose"][()], spec)
    return result


def write_hdf5_sensors(group, sensors) -> None:
    if not sensors:
        return
    root = group.create_group("observation.sensors")
    for key, series in sensors.items():
        sensor = root.create_group(key)
        sensor.attrs["spec"] = json.dumps(dict(series.spec), sort_keys=True, default=str)
        for name in ("values", "timing", "pose"):
            sensor.create_dataset(name, data=getattr(series, name), compression="lzf")


def write_zarr_sensors(group, sensors) -> None:
    if not sensors:
        return
    root = group.create_group("observation.sensors")
    for key, series in sensors.items():
        sub = root.create_group(_zarr_key_encode(key))
        sub.attrs["key"] = str(key)
        sub.attrs["spec"] = json.loads(json.dumps(dict(series.spec), sort_keys=True, default=str))
        for name in ("values", "timing", "pose"):
            data = np.ascontiguousarray(getattr(series, name))
            arr = sub.create_array(name, shape=data.shape, dtype=data.dtype, chunks=data.shape, compressors=None)
            arr[:] = data


def read_zarr_sensors(group) -> dict[str, SensorSeries]:
    if "observation.sensors" not in group:
        return {}
    result: dict[str, SensorSeries] = {}
    root = group["observation.sensors"]
    for name in root.keys():
        sub = root[name]
        key = str(sub.attrs.get("key", name))
        spec = dict(sub.attrs["spec"])
        result[key] = SensorSeries(sub["values"][:], sub["timing"][:], sub["pose"][:], spec)
    return result
