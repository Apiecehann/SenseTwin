"""Module 07 — Visualization.

Public surface for watching a run. See :mod:`visualization.viewer` for the viewer backends,
:mod:`visualization.software` for the state-drawn frame that stands in for a camera on this box and the two layouts a
set of panels is written in, :mod:`visualization.reproject` for the same frame seen through another lens,
:mod:`visualization.video` for the video a run's recording is turned into, :mod:`visualization.track` for where a
trial's tool went and the frames it went through, :mod:`visualization.gallery` for the trials of a collection or an
evaluation named by seed and outcome, and ``docs/07-visualization`` for the boundary: a camera is Module 04's, the
observation group is Module 02's, and this module watches and never renders.
"""

from __future__ import annotations

from visualization.gallery import (
    GALLERY_FILE,
    GALLERY_INDEX,
    OUTCOMES,
    outcome_of,
    trial_stem,
    write_gallery,
)
from visualization.reproject import ReprojectionError, reproject
from visualization.software import grid, side_by_side
from visualization.track import (
    INSET_BORDER_RGB,
    ORIGIN_TRIAD_M,
    OUTLINE_RGB,
    PATH_END_RGB,
    PATH_START_RGB,
    ToolPath,
    TrackError,
    annotate,
    draw_inset,
    draw_origin,
    draw_path,
    path_numbers,
    perspective_camera,
    plan_camera,
    stroke_width,
)
from visualization.video import CameraRecorder
from visualization.viewer import (
    FRAMING,
    VIEWER_TYPES,
    ensure_utf8_streams,
    viewer_cfg,
    viewer_url,
)

__all__ = [
    "FRAMING",
    "GALLERY_FILE",
    "GALLERY_INDEX",
    "INSET_BORDER_RGB",
    "ORIGIN_TRIAD_M",
    "OUTCOMES",
    "OUTLINE_RGB",
    "PATH_END_RGB",
    "PATH_START_RGB",
    "VIEWER_TYPES",
    "CameraRecorder",
    "ToolPath",
    "ReprojectionError",
    "TrackError",
    "annotate",
    "draw_inset",
    "draw_origin",
    "draw_path",
    "ensure_utf8_streams",
    "grid",
    "outcome_of",
    "path_numbers",
    "perspective_camera",
    "plan_camera",
    "reproject",
    "side_by_side",
    "stroke_width",
    "trial_stem",
    "viewer_cfg",
    "viewer_url",
    "write_gallery",
]
