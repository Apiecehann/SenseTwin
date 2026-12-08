"""Shared state for the layer1 extraction pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class SceneFinished(BaseException):
    """Carry the finished observation out of a pipeline stage."""

    def __init__(self, observation):
        super().__init__("scene extraction finished")
        self.observation = observation


@dataclass
class SceneContext:
    """Extraction inputs plus the state that pipeline stages derive from them.

    The constructor takes only the immutable inputs of one scene. Every later
    attribute is attached by a stage, so the pipeline modules own the meaning
    of the derived names.
    """

    row: Any
    resources: dict
    duration_s: float
    files: Any
    drv: Any
    audit_geometry: bool = False
