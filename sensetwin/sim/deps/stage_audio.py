"""Compatibility shim split across content and task scene modules."""

from sensetwin.compat import forward_split

forward_split(
    globals(),
    "sensetwin.content.stage_audio",
    {"refine_workpiece": "sensetwin.envs.scenes.refinement"},
)
