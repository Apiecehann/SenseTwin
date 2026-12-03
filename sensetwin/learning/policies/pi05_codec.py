"""NumPy-aware msgpack codec used by the OpenPI websocket protocol."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["packb", "unpackb"]


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return _pack_ndarray(obj)
    if isinstance(obj, np.generic):
        return _pack_scalar(obj)
    return obj


def _pack_ndarray(array: np.ndarray) -> dict[bytes, Any]:
    _refuse_dtype(array.dtype, "NumPy")
    return {
        b"__ndarray__": True,
        b"data": array.tobytes(),
        b"dtype": array.dtype.str,
        b"shape": array.shape,
    }


def _pack_scalar(scalar: np.generic) -> dict[bytes, Any]:
    _refuse_dtype(scalar.dtype, "NumPy scalar")
    return {
        b"__npgeneric__": True,
        b"data": scalar.item(),
        b"dtype": scalar.dtype.str,
    }


def _refuse_dtype(dtype: np.dtype, kind: str) -> None:
    if dtype.kind in ("V", "O", "c"):
        raise ValueError(f"unsupported {kind} dtype {dtype}")


def _unpack_array(obj: dict[bytes, Any]) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=obj[b"shape"],
        )
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def _msgpack() -> Any:
    try:
        import msgpack
    except ImportError as exc:
        raise RuntimeError(
            "Pi0.5 remote inference requires the 'msgpack' package; "
            "install the SenseTwin project dependencies"
        ) from exc
    return msgpack


def packb(value: Any) -> bytes:
    """Packs a Python/NumPy value into OpenPI-compatible msgpack bytes."""
    return bytes(_msgpack().packb(value, default=_pack_array))


def unpackb(value: bytes | bytearray | memoryview) -> Any:
    """Unpacks OpenPI msgpack bytes, restoring NumPy arrays and scalars."""
    return _msgpack().unpackb(value, object_hook=_unpack_array)
