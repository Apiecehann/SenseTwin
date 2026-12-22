"""Reset must report failures while marking camera freshness."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.env_reset import _mark_camera_outdated


def test_outdated_write_failure_keeps_cause_and_context(monkeypatch) -> None:
    failure = RuntimeError("CUDA out of memory")

    class BrokenOutdated:
        def __setitem__(self, ids, value):
            raise failure

    monkeypatch.setitem(
        sys.modules,
        "warp",
        SimpleNamespace(to_torch=lambda values: BrokenOutdated()),
    )
    ids = torch.tensor([1, 3], dtype=torch.int64)

    message = "camera 'scene'.*\\[1, 3\\]"
    with pytest.raises(RuntimeError, match=message) as caught:
        _mark_camera_outdated(object(), ids, "scene")
    assert caught.value.__cause__ is failure
