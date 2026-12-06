"""Serialize and restore the resolved sensor block carried by a checkpoint."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Mapping

__all__ = [
    "restore_sensor_config",
    "sensor_config_snapshot",
]


def sensor_config_snapshot(sensors: Any) -> dict[str, Any]:
    """Return a JSON-safe statement of a resolved sensor block."""
    block = dict(sensors.to_dict())
    block["entries"] = [asdict(entry) for entry in sensors.entries]
    return _drop_none(json.loads(json.dumps(block)))


def restore_sensor_config(
    statement: Mapping[str, Any],
    source: str,
) -> Any:
    """Rebuild a sensor block from a collect-time snapshot."""
    from sensetwin.config.settings import build
    from sensetwin.envs.cfg_sensors import SensorsCfg

    if not isinstance(statement, Mapping):
        raise ValueError(
            f"{source} is {type(statement).__name__}, not a sensor block"
        )
    return build(SensorsCfg, _drop_none(dict(statement)), source)


def _drop_none(value: Any) -> Any:
    """Remove null settings so the config builder keeps their defaults."""
    if isinstance(value, Mapping):
        return {
            str(key): _drop_none(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, (list, tuple)):
        return [_drop_none(item) for item in value]
    return value
