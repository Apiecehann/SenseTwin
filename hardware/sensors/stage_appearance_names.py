"""The stage's own names: a rig's prims and scene fields, the scene's paths, and what a drawn light is authored at.

``STAGE_RIG_ROOT`` and ``STAGE_RIG_FIELD_PREFIX`` name a rig's prims and its scene fields, ``STAGE_DOME_PATH`` and
``STAGE_ENV_ROOT`` are the scene's own conventions rather than settings, and ``STAGE_LIGHT_LEVEL`` and
``SPOT_CONE_HALF_ANGLE_DEG`` are the numbers a drawn light is authored with. They are here rather than in the face so a
sibling can read one without importing it; every one is re-exported by ``hardware/sensors/stage_appearance.py``.
"""

from __future__ import annotations

from collections.abc import Mapping


STAGE_RIG_ROOT: str = "Appearance"
"""The prim the rig's lights hang under, inside the world or inside one environment [-].

A rig light's prim path is ``/World/Appearance/<name>`` for a *directional* light — one prim for the whole scene, the
way the tracer's light array holds one entry for it — and ``{ENV_REGEX_NS}/Appearance/<name>`` for a **spot**, one per
environment, because a position means nothing without the frame it is in (``docs/04-hardware`` §9).
"""

STAGE_RIG_FIELD_PREFIX: str = "appearance_"
"""What a rig light's **scene field** is called [-], e.g. ``appearance_key`` for the light named ``key``.

A scene field *is* an entity, so a light the rig declares is a field the scene carries: :func:`rig_fields` builds them
and ``tasks.kit.bind_appearance`` writes them, which is what makes a rig's prims part of the scene rather than something
a reset adds afterwards — and a reset is too late (the module docstring).
"""

STAGE_DOME_PATH: str = "/World/Light"
"""Where the scene's own ``DomeLight`` stands [-]: the light a rig replaces, and the surface a sky is drawn on."""

STAGE_ENV_ROOT: str = "/World/envs"
"""The prefix every environment's prim path has, for reading a surface's environment out of its path [-].

The scene's own convention rather than a setting: ``InteractiveScene`` builds ``/World/envs/env_<i>``, and its
``env_regex_ns`` is that path with ``.*`` where the index is.
"""

STAGE_LIGHT_LEVEL: Mapping[str, float] = {"directional": 100000.0, "spot": 1000000.0}
"""What an **active** light of each kind is authored at [-]: a USD light has an intensity and the tracer has none.

The sim path's own numbers, chosen from the module docstring's measurements so that one active light lights the play
scene to the order the scene's own dome does — a ``DistantLight`` at 2e4 read a mean of 51.22 of 255 with the dome off,
so this is five times that. A **spot** is a cone at a distance and falls off as ``1/r^2``, which is why its number is
the larger one.
"""

SPOT_CONE_HALF_ANGLE_DEG: float = 32.0
"""The cone an authored ``SpotLight`` opens at [deg] — **the tracer's own**, so a spot is one shape on both paths.

The tracer's shading pass clamps between cosines 0.85 and 0.95 of its spot's axis, about 32 degrees half-angle, and no
config states one (``docs/04-hardware`` §9). A USD spot has a cone to state, and stating the tracer's is what makes
"spot" one kind of light here rather than two.
"""
