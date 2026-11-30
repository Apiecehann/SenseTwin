"""Audio coverage targets; registration separately states runnable robot tasks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskDefinition:
    number: int
    name: str
    family: str
    description: str
    task_id: str
    controller: str
    max_steps: int = 1800
    config_path: str | None = None

    @property
    def selector_args(self):
        if self.config_path is None:
            return ("--task", self.task_id)
        return ("--task-config", self.config_path)


_ROWS = (
    ("tap", "rigid", "Repeated impacts on a supported specimen"),
    ("place", "rigid", "Lower, release, and withdraw"),
    ("collide", "rigid", "Free body strikes another free body"),
    ("push", "rigid", "Push a block to its goal and let it settle"),
    ("slide", "rigid", "Loaded sliding contact"),
    ("scrape", "rigid", "Held specimen across geometric ridges"),
    ("wipe", "deformable", "Reciprocating compliant pad"),
    ("roll", "rigid", "Sphere rolling on a plane"),
    ("roll_ramp", "rigid", "Sphere rolls down a ramp"),
    ("bounce", "rigid", "Drop and repeated rebounds"),
    ("sheet_rub", "deformable", "Probe rubbing a sheet"),
    ("sheet_fold", "deformable", "Fold and unfold a sheet edge"),
    ("sheet_crumple", "deformable", "Compress and release a sheet"),
    ("sheet_drag", "deformable", "Drag a sheet over a table"),
    ("soft_compress", "deformable", "Compress, hold, and release"),
    ("soft_stretch", "deformable", "Stretch and release"),
    ("soft_twist", "deformable", "Twist and release"),
    ("pour", "liquid", "Tilt a source vessel over a receiver"),
    ("fill", "liquid", "Liquid falls from a stationary outlet"),
    ("stir", "liquid", "Paddle moves through liquid"),
    ("drawer", "mechanism", "Open and close a guided slider"),
    ("hinge", "mechanism", "Open and close a hinged panel"),
    ("latch", "deformable", "Elastic latch deflects against a stop"),
    ("button", "mechanism", "Depress and release a passive spring"),
    ("spin", "rigid", "Rotate a loaded contact patch"),
    ("screw", "mechanism", "Advance and reverse a helical mechanism"),
    ("slosh", "liquid", "Move a liquid vessel and stop"),
    ("shake", "rigid", "Shake a vessel containing solid beads"),
    ("granular_pour", "rigid", "Pour free solid beads into a tray"),
    ("peel", "deformable", "Peel a bonded strip"),
    ("tear", "deformable", "Separate a breakable sheet"),
    ("cut", "deformable", "Blade loads a breakable specimen"),
)
_REUSED = {
    "collide": ("OSL-AudioCollide-Warp-v0", "audio_collide", 900),
    "place": ("OSL-AudioPlace-Warp-v0", "scripted", 1800),
    "push": ("OSL-AudioPush-Warp-v0", "push_scripted", 900),
    "button": ("OSL-SpringButton-Warp-v0", "button_scripted", 1800),
    "drawer": ("OSL-DrawerCycle-Warp-v0", "drawer_scripted", 1800),
    "screw": ("OSL-ThreadCycle-Warp-v0", "thread_scripted", 10000),
    "cut": ("OSL-SliceFruit-Warp-v0", "fruit_scripted", 10000),
}
_MOTION = {"collide", "roll", "roll_ramp", "bounce", "spin"}
_CONTENTS = {"pour", "fill", "stir", "slosh", "shake", "granular_pour"}


def _binding(name, family):
    if name in _REUSED:
        return _REUSED[name]
    title = "".join(word.title() for word in name.split("_"))
    controller = (
        "audio_motion"
        if name in _MOTION
        else (
            "audio_contents"
            if name in _CONTENTS
            else (
                "audio_hinge"
                if name == "hinge"
                else "audio_soft" if family == "deformable" else "audio_physical"
            )
        )
    )
    return f"OSL-Audio{title}-Warp-v0", controller, 1800


TASKS = {
    name: TaskDefinition(
        i, name, family, description, *_binding(name, family),
        config_path=None if name in {"tap", "place", "collide", "push"} else f'examples/configs/audio-{name.replace("_", "-")}.yml',
    )
    for i, (name, family, description) in enumerate(_ROWS, 1)
}
