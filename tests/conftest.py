"""Mark CUDA tests so parallel regressions can run them in a serial phase."""
from __future__ import annotations

import pytest


def _has_device_parameter(item: pytest.Item) -> bool:
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return False
    return any(
        isinstance(value, str)
        and (value.split(":", 1)[0] == "cuda" or value == "warp")
        for value in callspec.params.values()
    )


def _has_cuda_skip(item: pytest.Item) -> bool:
    return any(
        "cuda" in str(argument).lower()
        for marker in item.iter_markers(name="skipif")
        for argument in (*marker.args, *marker.kwargs.values())
    )


def _is_cuda_test(item: pytest.Item) -> bool:
    return (
        "cuda_runtime" in item.fixturenames
        or _has_device_parameter(item)
        or _has_cuda_skip(item)
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark CUDA items for the serial device regression phase."""
    for item in items:
        if _is_cuda_test(item):
            item.add_marker(pytest.mark.gpu)
