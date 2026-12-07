"""Normalize optional camera image-signal configuration without owning it."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

import numpy as np

__all__ = [
    "ISP_AUTO_ANY",
    "ISP_AUTO_CAMERA",
    "ISP_MODES",
    "isp_requested",
    "isp_summary",
    "normalize_isp",
]

ISP_AUTO_CAMERA = "auto_camera"
ISP_AUTO_ANY = "auto_any"
ISP_MODES = (ISP_AUTO_CAMERA, ISP_AUTO_ANY)


def _types() -> tuple[Any, Any]:
    """Return upstream PPISP config and sentinel types."""
    from isaaclab.sensors.camera import CameraISPMode
    from isaaclab_ppisp import PpispCfg

    return PpispCfg, CameraISPMode


def _normalized_concrete(value: Any) -> Any:
    """Copy and validate a concrete config without requiring a USD stage."""
    from isaaclab_ppisp import normalize_ppisp_cfg

    concrete = copy.deepcopy(value)
    if concrete.camera_prim_path is None:
        return normalize_ppisp_cfg(concrete)
    return concrete


def normalize_isp(value: Any) -> Any:
    """Convert an ISP statement to an upstream camera config value."""
    if value is None or value == "":
        return None
    ppisp_cfg, mode = _types()
    if isinstance(value, Mapping):
        return _normalized_concrete(_from_mapping(value, ppisp_cfg))
    return _resolve_value(value, ppisp_cfg, mode)


def _resolve_value(value: Any, ppisp_cfg: Any, mode: Any) -> Any:
    """Resolve a concrete configuration or a discovery-mode name."""
    if isinstance(value, str):
        return _discovery_mode(value, mode)
    return _concrete_or_invalid(value, ppisp_cfg)


def _concrete_or_invalid(value: Any, ppisp_cfg: Any) -> Any:
    """Copy a concrete config, or reject another value type."""
    if isinstance(value, ppisp_cfg):
        return _normalized_concrete(value)
    raise _invalid_value(value)


def _discovery_mode(value: str, mode: Any) -> Any:
    """Resolve one discovery-mode name."""
    word = value.strip().lower()
    if word not in ISP_MODES:
        raise ValueError(
            f"camera ISP mode {value!r} is not one of {ISP_MODES}; "
            "leave isp unset to disable PPISP"
        )
    return getattr(mode, word.upper())


def _invalid_value(value: Any) -> ValueError:
    """Return the one error a non-config, non-mode value receives."""
    return ValueError(
        "camera isp must be auto_camera, auto_any, a PpispCfg or a "
        f"PpispCfg mapping; got {type(value).__name__}"
    )


def _inputs(value: Any) -> dict[str, Any]:
    """Validate a mapping's explicitly stated input values."""
    if isinstance(value, Mapping):
        return dict(value)
    raise ValueError("camera ISP field inputs must be a mapping")


def _weights(value: Any) -> tuple[float, ...] | None:
    """Convert controller weights without accepting a scalar string."""
    if value is None:
        return None
    return tuple(value)


def _from_mapping(value: Mapping[str, Any], cfg_type: Any) -> Any:
    """Build an upstream PpispCfg from its file-compatible mapping."""
    allowed = {field.name for field in fields(cfg_type)}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(
            f"camera ISP mapping has unknown field(s) {unknown}; "
            f"its fields are {sorted(allowed)}"
        )
    kwargs = dict(value)
    kwargs["inputs"] = _inputs(kwargs.get("inputs", {}))
    kwargs["controller_weights"] = _weights(
        kwargs.get("controller_weights")
    )
    return cfg_type(**kwargs)


def isp_requested(value: Any) -> bool:
    """Return whether a camera entry asks for any PPISP path."""
    return value is not None and value != ""


def _mode_of(value: Any) -> str | None:
    """Return a discovery mode name for an upstream sentinel."""
    if isinstance(value, str):
        return value
    name = getattr(value, "value", None)
    return None if name is None else str(name)


def _json_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return PPISP inputs as JSON-compatible scalars and lists."""
    return {
        str(name): list(item) if isinstance(item, tuple) else item
        for name, item in inputs.items()
    }


def isp_summary(value: Any) -> dict[str, Any] | None:
    """Return the compact provenance a recording stores for one camera ISP."""
    if value is None:
        return None
    return _summary_of_value(value)


def _summary_of_value(value: Any) -> dict[str, Any]:
    """Summarize a discovery mode or a concrete config."""
    mode = _mode_of(value)
    if mode is not None:
        return {"mode": mode}
    return _concrete_summary_or_invalid(value)


def _concrete_summary_or_invalid(value: Any) -> dict[str, Any]:
    """Summarize one verified concrete config."""
    ppisp_cfg, _ = _types()
    if not isinstance(value, ppisp_cfg):
        raise ValueError(f"cannot summarize camera ISP value {value!r}")
    return _explicit_summary(value)


def _explicit_summary(value: Any) -> dict[str, Any]:
    """Return the JSON-sized description of one concrete ISP config."""
    weights = getattr(value, "controller_weights", None)
    digest, count = _weight_facts(weights)
    return {
        "mode": "explicit",
        "camera_prim_path": value.camera_prim_path,
        "inputs": _json_inputs(dict(value.inputs)),
        "controller_prior_exposure": float(
            value.controller_prior_exposure
        ),
        "controller_responsivity": (
            None
            if value.controller_responsivity is None
            else float(value.controller_responsivity)
        ),
        "controller_weights_sha256": digest,
        "controller_weights_count": count,
        "controller_enabled": weights is not None,
    }


def _weight_facts(
    weights: tuple[float, ...] | None,
) -> tuple[str | None, int]:
    """Return a digest and element count without serializing the weights."""
    if weights is None:
        return None, 0
    payload = np.asarray(weights, dtype=np.float64).tobytes()
    return hashlib.sha256(payload).hexdigest(), len(weights)
