"""Module 06 — Control: the action producers a run drives a task with.

A controller turns an environment into an action tensor, and it is the runtime-facing half of the two vocabularies this
repository keeps apart: a **policy** is a model — ACT, pi0.5, a VLA — and lives in :mod:`policy`, while a **controller**
is what a run actually steps the environment with. Everything in this module is hand-written code, which is what makes
it usable as a reference: a model reaches the runtime through :mod:`policy` rather than by being one of these.

The interface is deliberately the smallest useful thing (:mod:`control.interfaces`)::

    class Controller(Protocol):
        def act(self, env) -> torch.Tensor: ...
        def reset(self, env_ids=None) -> None: ...

The registry includes zero/random diagnostics, a teleport-only acceptance fixture,
the physical pick/place controller, and the bulb, egg, fruit and table controllers.
The task controllers actuate the robot through its arm and gripper action channels.
Only the explicitly named teleport fixture writes an object pose.

Design: ``docs/06-control §1``.
"""

from __future__ import annotations

from control.charger_insertion import ChargerController
from control.daily_cloth import ClothController
from control.daily_manipulation import DailyController
from control.base import RandomController, ZeroController, resets_per_environment
from control.interfaces import Controller
from control.bulb import BulbScriptedController
from control.push import PushScriptedController
from control.audio_physical import AudioPhysicalController
from control.audio_motion import AudioMotionController
from control.audio_collide import AudioCollideController
from control.audio_soft import AudioSoftController
from control.audio_hinge import AudioHingeController
from control.audio_contents import AudioContentsController
from control.button import ButtonScriptedController
from control.peg import PegScriptedController
from control.thread import ThreadCycleScriptedController
from control.drawer import DrawerScriptedController
from control.eggs import EggCartonScriptedController
from control.fruit import SliceFruitScriptedController
from control.ikea import IkeaTableScriptedController
from control.scripted import PickPlaceScriptedController, TeleportPlaceController

__all__ = [
    "CONTROLLERS",
    "PickPlaceScriptedController",
    "Controller",
    "RandomController",
    "TeleportPlaceController",
    "ZeroController",
    "build_controller",
    "resets_per_environment",
]

CONTROLLERS: tuple[str, ...] = ("zero", "random", "teleport", "scripted", "bulb_scripted", "eggs_scripted", "fruit_scripted", "ikea_scripted", "push_scripted", "button_scripted", "peg_scripted", "thread_scripted", "drawer_scripted", "audio_physical", "audio_motion", "audio_collide", "audio_soft")
CONTROLLERS += ('daily_manipulation', 'daily_cloth', 'charger_insertion')
CONTROLLERS += ('audio_hinge',)
CONTROLLERS += ('audio_contents',)
"""Controller names a run may ask for, blunt about what each proves.

``zero`` proves the environment steps, ``random`` proves actions reach the physics, and ``teleport`` forces the success
condition to prove the *success, evaluation and logging* path. The scripted
controllers perform manipulation through contact and are selected for their task
family by the names in this registry.
"""


REGISTERED_CONTROLLERS = {}


def register_controller(name, factory):
    """Register an external model adapter in the runtime controller vocabulary."""
    global CONTROLLERS
    if name in CONTROLLERS:
        raise ValueError(f'Controller {name!r} is already registered')
    REGISTERED_CONTROLLERS[name] = factory
    CONTROLLERS += (name,)


def build_controller(name: str, seed: int | None = None) -> Controller:
    """Builds a controller by name.

    Args:
        name: One of :data:`CONTROLLERS`.
        seed: Seed for the stochastic controllers.

    Returns:
        The controller object, not yet reset.

    Raises:
        ValueError: If the name is unknown.
    """
    factories = {
        "charger_insertion": ChargerController,
        "daily_manipulation": DailyController,
        "daily_cloth": ClothController,
        "zero": lambda: ZeroController(),
        "random": lambda: RandomController(seed=seed),
        "teleport": lambda: TeleportPlaceController(),
        "scripted": lambda: PickPlaceScriptedController(),
        "bulb_scripted": BulbScriptedController,
        "eggs_scripted": EggCartonScriptedController,
        "fruit_scripted": SliceFruitScriptedController,
        "ikea_scripted": IkeaTableScriptedController,
        "push_scripted": PushScriptedController,
        "audio_physical": AudioPhysicalController,
        "audio_motion": AudioMotionController,
        "audio_collide": AudioCollideController,
        "audio_soft": AudioSoftController,
        "audio_hinge": AudioHingeController,
        "audio_contents": AudioContentsController,
        "button_scripted": ButtonScriptedController,
        "peg_scripted": PegScriptedController,
        "thread_scripted": ThreadCycleScriptedController,
        "drawer_scripted": DrawerScriptedController,
    }
    factories.update(REGISTERED_CONTROLLERS)
    try:
        factory = factories[name]
    except KeyError:
        raise ValueError(f"unknown controller {name!r}; expected one of {CONTROLLERS}") from None
    return factory()
