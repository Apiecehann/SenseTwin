"""Reaching the live tracer state behind an environment's cameras.

:func:`tracer_appearance` is the one name that finds a renderer at all, and the two accessors under it resolve the
context and the settings through names the declared Newton moved. It is separate because nothing reads or writes an
array: what it returns is the handle the rest of the tier works on.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sensetwin.sensors.vision.appearance_state import ShapeRow, TracerAppearance


def tracer_appearance(env: Any, *, views: Sequence[str] | None = None) -> TracerAppearance | None:
    """Returns the tracer state behind an environment's cameras, or ``None`` when it carries none.

    Resolved from a **camera sensor**, because that is what owns a renderer: the sensor's render data holds the Newton
    sensor, which holds both the model and the render context. A task that declares no camera builds no renderer, so
    there is nothing to draw an appearance into and the caller has nothing to do.

    **Which cameras are asked, when a run draws some of its views with another backend.** ``views`` names the cameras
    whose renderer *is* the tracer's — ``tasks.cfg.SensorsCfg.views_drawing(APPEARANCE_TRACER)``, which is what a run
    that mixes backends passes — and only those are looked at. Left out, every camera entity the scene carries is
    considered, which is the single-backend case this was written for and is still the right answer there: a camera of
    another backend is not a camera whose render data is missing, it is a camera reading a *different* appearance
    mechanism, and a mixed run writes each into the one its cameras read (``docs/04-hardware`` §9.1, §10).

    The cameras are named the way a camera entry becomes an entity (:data:`CAMERA_ENTITY_PREFIX`), not by a list of
    view names spelled here: this tier carries no camera of its own, so a task's cameras are whatever its sheet declares
    and the only thing common to them is the field a camera kind writes them as.

    Args:
        env: The environment, i.e. a :class:`tasks.env.ManipulationTaskEnv`.
        views: The cameras to ask, by their own names, or ``None`` for every camera entity the scene carries.

    Returns:
        The live tracer state, or ``None`` for a task with no camera of that backend.

    Raises:
        RuntimeError: If a camera exists but has no render data — the scene was not built, so there is no model to
            write into — or if its sensor class does not carry the light-type enum this module maps kinds onto.
    """
    from sensetwin.sensors.vision.camera import CAMERA_ENTITY_PREFIX, camera_entity_name

    scene = getattr(env, "scene", None)
    names = [key for key in (scene.keys() if scene is not None else ()) if str(key).startswith(CAMERA_ENTITY_PREFIX)]
    if views is not None:
        wanted = {camera_entity_name(str(view)) for view in views}
        names = [name for name in names if str(name) in wanted]
    for name in names:
        sensor = scene[name]
        render_data = getattr(sensor, "_render_data", None)
        newton_sensor = getattr(render_data, "newton_sensor", None)
        if newton_sensor is None:
            raise RuntimeError(
                f"camera {name!r} has no render data, so there is no model to draw an appearance into; an appearance is "
                f"written after the scene is built"
            )
        light_type = getattr(type(newton_sensor), "RenderLightType", None)
        if light_type is None:
            raise RuntimeError(
                f"the sensor behind {name!r} ({type(newton_sensor).__name__}) carries no RenderLightType, so a light "
                f"kind cannot be mapped onto a code the tracer shades with"
            )
        codes = {"spot": int(light_type.SPOTLIGHT), "directional": int(light_type.DIRECTIONAL)}
        return TracerAppearance(
            model=newton_sensor.model,
            context=_render_context(newton_sensor, name),
            config=_render_config(newton_sensor, name),
            kind_codes=codes,
            device=newton_sensor.model.device,
        )
    return None


def _render_context(newton_sensor: Any, name: str) -> Any:
    """Returns a Newton sensor's render context, without upstream's deprecation warning reaching the run.

    Two names, and the second is what the declared Newton left behind. ``SensorTiledCamera.render_context`` was the
    public accessor, deprecated upstream while the context was being reshaped, and it is what the Newton the vendored
    stack was built against answered; the declared Newton **removed it**, and the private field it forwarded to —
    ``_SensorTiledCamera__render_context``, name-mangled from the ``self.__render_context`` the class sets in
    ``__init__`` — is the only handle left. The private name is asked for second and only second, so a Newton that puts
    the public one back is used through it.

    The warning is suppressed rather than echoed because the decision is this module's and it is made once per
    environment: the run's output should not carry a warning per camera about a call the framework has already weighed.

    Note which object it is reached on: the *Newton* sensor behind Isaac Lab's camera, not the camera. The camera is the
    scene's entity and publishes the frame; the renderer, the model and the light arrays belong to the sensor inside it.

    Raises:
        RuntimeError: If the sensor exposes neither name, which means the renderer is not the Warp tracer.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        context = getattr(newton_sensor, "render_context", None)
        if context is None:
            context = getattr(newton_sensor, "_SensorTiledCamera__render_context", None)
    if context is None:
        raise RuntimeError(
            f"the Newton sensor behind camera {name!r} ({type(newton_sensor).__name__}) exposes no render context, so "
            f"there are no light arrays to write; the appearance tier is Newton's Warp ray tracer's"
        )
    return context


def _render_config(newton_sensor: Any, name: str) -> Any:
    """Returns the render settings the sensor was built with, from the object that now holds them.

    The second accessor the declared Newton moved. On the Newton the vendored stack was built against the settings were
    a **field of the context** (``render_context.config``); the declared one made them a parameter of every render call
    and left them on the sensor, as ``default_render_config`` — which is exactly what the vendored renderer passes when
    it builds that sensor, so the sensor is where the answer is and the context no longer knows it. The private field
    the public property reads is the fallback, for the same reason ``_render_context`` has one.

    Args:
        newton_sensor: The Newton sensor behind a camera, which is what built the context.
        name: The camera's name, for the failure message.

    Returns:
        The :class:`RenderConfig` in effect.

    Raises:
        RuntimeError: If the sensor exposes neither name, which means this is not a sensor whose settings are readable.
    """
    for attribute in ("default_render_config", "_SensorTiledCamera__default_render_config"):
        config = getattr(newton_sensor, attribute, None)
        if config is not None:
            return config
    raise RuntimeError(
        f"the Newton sensor behind camera {name!r} ({type(newton_sensor).__name__}) exposes no render config, so "
        f"whether the tracer walls the sky off with ambient light or samples a texture cannot be read"
    )
