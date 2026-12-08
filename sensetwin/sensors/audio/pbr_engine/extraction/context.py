"""Scene context and the stage-finished signal for the extraction pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.flow import StageFinished

SceneFinished = StageFinished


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
