"""Compatibility shim split across content and task scene modules."""

from sensetwin.compat import forward_split

forward_split(
    globals(),
    "sensetwin.content.stage_tap",
    {"light_workpiece": "sensetwin.envs.scenes.lighting"},
)
