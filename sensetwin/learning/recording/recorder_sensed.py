"""Sensed arrays use the recording's existing numeric channels and timeline."""
from __future__ import annotations

import numpy as np

from sensetwin.learning.recording.schema_channel import ChannelSpec
from sensetwin.learning.recording.schema_names import ROLE_SENSOR
from sensetwin.learning.recording.schema import RecordingError


def sensed_path(key: str, field: str) -> str:
    parts = key.split(":")
    if len(parts) != 2 or any(not p or "/" in p or p.strip() != p for p in parts):
        raise ValueError(f"sensor key must be group:source, got {key!r}")
    return f"sensors/{parts[0]}/{parts[1]}/{field}"


def sensed_channels(specs) -> list[ChannelSpec]:
    result = []
    for key, spec in specs.items():
        if spec.get("storage") == "frame":
            raise ValueError(
                f"{key}: frame sensors use the recording's camera path"
            )
        shape = tuple(spec["shape"])
        if len(shape) < 1 or any(int(x) != x or x < 1 for x in shape):
            raise ValueError(f"{key}: sensed shape must have positive integer dimensions")
        if spec.get("group") + ":" + spec.get("source") != key:
            raise ValueError(f"{key}: source/group disagree with key")
        for name, width in (("values", int(np.prod(shape))), ("timing", 4), ("pose", 7)):
            result.append(ChannelSpec(path=sensed_path(key, name), name=f"{key}.{name}",
                                      role=ROLE_SENSOR, width=width))
    return result


class SensedMixin:
    def _check_sensed_complete(self):
        if self.schema.sensors and self._index and self._sensed_step != self._index - 1:
            raise RecordingError("the preceding row is missing its declared sensed arrays")

    def log_sensed(self, samples):
        self._check_open()
        if self._index == 0:
            raise RecordingError("no row exists for sensed arrays")
        if self._sensed_step == self._index - 1:
            raise RecordingError("sensed arrays already written for this row")
        if set(samples) != set(self.schema.sensors):
            raise RecordingError(f"sensed sources differ: expected {sorted(self.schema.sensors)}, got {sorted(samples)}")
        prepared = {}
        for key, spec in self.schema.sensors.items():
            sample = samples[key]
            for name, shape in (("values", (self.schema.num_envs, *spec["shape"])),
                                ("timing", (self.schema.num_envs, 4)), ("pose", (self.schema.num_envs, 7))):
                if name not in sample:
                    raise RecordingError(f"{key}: missing {name}")
                value = np.asarray(sample[name])
                if name == "values" and value.dtype != np.dtype(spec["dtype"]):
                    raise RecordingError(f"{key}: expected dtype {spec['dtype']}, got {value.dtype}")
                if value.shape != shape or not np.isfinite(value).all():
                    raise RecordingError(f"{key}.{name}: expected finite {shape}, got {value.shape}")
                prepared[sensed_path(key, name)] = value.reshape(-1)
            times = np.asarray(sample["timing"])
            if np.any(times[:, 0] > times[:, 1] + 1e-5) or np.any(times[:, 1] > times[:, 2] + 1e-5):
                raise RecordingError(f"{key}: acquisition/availability lies after the decision")
            if not np.isin(times[:, 3], [0, 1]).all():
                raise RecordingError(f"{key}: sample validity is not binary")
        self._set_time(self._index - 1)
        for path, value in prepared.items():
            self._stream.log(path, self._rr.Scalars(value))
        self._sensed_step = self._index - 1
        return self._sensed_step
