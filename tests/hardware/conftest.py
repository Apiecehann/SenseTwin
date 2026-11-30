"""The two fixtures every test module in this directory shares: the autouse device release and the shipped pad.

`tests/hardware/test_gel.py` and its siblings are one subject split across files, so the pad they all read and
the release they all need are stated once here — a fixture in this file is visible to every test module in the
directory without an import, which is what keeps the split files from importing one another."""

from __future__ import annotations

import gc

import pytest
import torch

from hardware.sensors.pad import read_pad

from _gel_scene import PAD


@pytest.fixture(autouse=True, scope="module")
def _release_the_gpu():
    """Releases what this module leaves on the device, which is load-bearing rather than tidy.

    A Newton model, its two states and a VBD solver hold device buffers for as long as they are referenced, and this
    module runs *before* the integration tests that build a scene in the same process — so a module that kept them
    resident would make their outcome depend on which tests ran before them. That is the caution
    ``tests/hardware/test_curobo_planner.py`` records for the same reason, and the one ``tests/integration/*`` state as
    why a scene is closed on teardown.
    """
    yield
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def rig():
    """The shipped pad, read once."""
    return read_pad(PAD)
