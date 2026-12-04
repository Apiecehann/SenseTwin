"""The ball a scene is wrapped in, so a frame's background is an environment rather than a void.

**The tracer has no sky.** A ray that hits nothing writes a *flat* value — ``RenderContext.ClearData.clear_color``, one
packed ``uint32`` — and it is folded into the shading kernel as ``wp.static``, so it is chosen when the renderer is built
and there is no direction in it to sample a map at. What the tracer does read is ``texture_data`` on a ``MESH`` carrying
per-vertex UVs, so a textured ball the camera stands *inside* is a sky. This module builds that ball and adds it to the
builder through the ``MODEL_INIT`` window :mod:`deps.newton_contact` already uses.

**Four things about the ball are decided here, and each was read off the tracer or off a built scene rather than
assumed.**

* **The winding is reversed.** ``enable_backface_culling`` is true in this stack and the test is
  ``dot(ray_direction_local, query.normal) < 0.0`` against the **winding** normal (``raytrace._ray_intersect_mesh_smooth``
  over ``wp.mesh_query_ray``, whose normal is ``cross(b - a, c - a)`` and is never flipped towards the ray). A ball wound
  for viewing from outside therefore fails its own culling test from within: the camera sees straight through it and the
  frame keeps the flat miss colour. ``reverse_winding=True`` puts the geometric normals inward, which is what the test
  wants, and costs nothing — the intersection itself accepts either orientation.
* **The vertex normals are pinned to one direction.** Every non-Gaussian surface is ``albedo * (ambient + sum(lights))``
  (``warp_raytrace.render``): there is no emissive or unlit material, and a ball's own normals point along the ray, so an
  environment map would come out multiplied by a factor running from about **0.05** looking down to about **0.78**
  looking up — a sky that is dark wherever it is not lit. Pinning every vertex normal to one direction makes that factor
  a single number for a rig of directional lights, which :func:`hardware.sensors.appearance.write_sky` cancels with the
  ball's colour row; ``docs/04-hardware`` §9 carries the measurement.
* **The poles are moved onto Z, and the v axis is left as Newton generates it.** ``Mesh.create_sphere`` builds a Y-up
  UV sphere and this scene is Z-up, so the vertices are rotated here rather than by the shape transform: that keeps the
  shape's own transform a translation and makes the pinned normal in the mesh's frame the world's own up. The v axis
  needs no such care — the tracer samples ``flip_v(uv)``, and with the pole Newton generates first moved onto ``-Z`` the
  map's first row lands at the zenith, so the environment is upright (``tests/integration/test_sky_render.py`` measures
  which stripe of a marked map lands where).
* **It is one ball for the whole scene, not one per environment.** ``ModelBuilder.finalize`` validates that
  ``shape_world`` is non-decreasing with the global shapes at either end, and a shape appended in the ``MODEL_INIT``
  window lands *after* the last world with ``current_world == -1``: a ball per environment cannot be appended without
  splicing every parallel shape list, and one shape carries one transform, so one ball cannot stand in N places either.
  The ball is therefore scene-wide, centred on the bounding box of the scene's own bodies and far enough away that the
  environments of a wave share it — which is what a sky box is: something at infinity, whose bearing does not depend on
  where the camera stands. The residual is that a camera away from that centre sees the map turned by its own offset over
  the radius, which the shipped radius holds under a degree for the shipped scene.

**What this module does not own.** The map the ball wears is handed in as a path and set on the mesh, so the renderer
loads it once with the scene, exactly as it loads any other mesh's map. The ball's colour row — the number that cancels
its own shading — is written per reset by :func:`hardware.sensors.appearance.write_sky`. And *whether* a run has a sky at
all is a statement in :class:`tasks.appearance.SkyCfg`, which is where the radius and the segment count live too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from sensetwin.sim.backends._upstream import resolve_symbol
from sensetwin.sim.backends.newton_builder import current_builder

if TYPE_CHECKING:
    from newton import ModelBuilder

__all__ = [
    "SKY_LABEL",
    "add_sky",
    "bind_sky",
    "scene_bounds",
    "sky_mesh",
    "sky_shape_indices",
]

SKY_LABEL: str = "Sky"
"""The label the ball's shape carries [-].

The one thing the geometry and the appearance tier agree on, and the reason it lives here: this module names the shape
it adds, and a caller that has to find the ball's row *reads this name* rather than restating it — the pattern
``tasks.kit.VASE_BODY`` follows for the scene's painted object.
"""

_PINNED_NORMAL: tuple[float, float, float] = (0.0, 0.0, 1.0)
"""The normal every vertex of the ball is given, in the mesh's own frame [-].

World up, because the mesh is built Z-up here. It is the direction the tracer's ambient term is evaluated at, and pinning
it is what turns the ball's shading into one number per channel.
"""

_MIN_SEGMENTS: int = 4
"""The fewest latitude bands a ball may be built with [-]. Below this an equirectangular map reads as facets."""


def sky_mesh(radius: float, *, segments: int, image: str | None = None) -> Any:
    """Returns the ball's mesh: an inside-out UV sphere with pinned normals, Z-up.

    Args:
        radius: The ball's radius [m].
        segments: Latitude bands from pole to pole [-]. The longitudes are twice this, so the mesh is
            ``4 * segments ** 2`` triangles and the texels of an equirectangular map stay close to square.
        image: Path to the map the ball wears, or ``None`` for a ball that carries none — which the tracer draws as the
            ball's own colour, a flat sky. Set on the mesh rather than written later so the renderer loads it once, with
            the scene: ``RenderContext`` builds its texture table from ``model.shape_source``.

    Returns:
        Newton's ``Mesh``, ready to be the source of a ``GeoType.MESH`` shape.

    Raises:
        ValueError: If the radius is not positive, or the segment count is too low to carry a map.
    """
    Mesh = resolve_symbol("Mesh")[0]
    if not float(radius) > 0.0:
        raise ValueError(f"a sky ball needs a positive radius [m], got {radius!r}")
    if int(segments) < _MIN_SEGMENTS:
        raise ValueError(
            f"a sky ball is at least {_MIN_SEGMENTS} latitude bands so an equirectangular map does not read as facets, "
            f"got {segments!r}"
        )

    base = Mesh.create_sphere(
        radius=float(radius),
        num_latitudes=int(segments),
        num_longitudes=2 * int(segments),
        reverse_winding=True,
        compute_normals=True,
        compute_uvs=True,
        compute_inertia=False,
    )
    vertices = np.asarray(base.vertices, dtype=np.float32)
    # A rotation, so the reversed winding survives it and the UVs need no change at all (see the module docstring).
    vertices = np.stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]], axis=1)
    return Mesh(
        vertices=vertices,
        indices=base.indices,
        normals=np.tile(np.asarray(_PINNED_NORMAL, dtype=np.float32), (len(vertices), 1)),
        uvs=base.uvs,
        compute_inertia=False,
        texture=image,
    )


def scene_bounds(builder: "ModelBuilder") -> tuple[tuple[float, float, float], float]:
    """Returns a scene's centre and its reach from that centre, over the bodies the builder holds.

    The ball's placement and the smallest radius that can wrap the scene, read off the builder rather than stated by a
    caller: what has to fit inside the sky is the scene, and in the ``MODEL_INIT`` window the bodies are what the scene
    is.

    **Bodies, not geometry.** This measures body origins, so it is a floor on how far a scene reaches rather than a proof
    — a table 1 m wide has a body at its centre. It is used to refuse a ball that is obviously too small, which is the
    mistake a stated radius can make; the margin the shipped default leaves is tens of metres past anything geometry adds.

    Args:
        builder: The populated :class:`newton.ModelBuilder`.

    Returns:
        The centre of the bodies' bounding box [m], and the largest distance from that centre to a body origin [m]. A
        builder with no bodies answers ``((0, 0, 0), 0.0)``.
    """
    count = int(getattr(builder, "body_count", 0) or 0)
    if count <= 0:
        return (0.0, 0.0, 0.0), 0.0
    origins = np.array([list(builder.body_q[index])[:3] for index in range(count)], dtype=np.float64)
    lower, upper = origins.min(axis=0), origins.max(axis=0)
    centre = (lower + upper) / 2.0
    reach = float(np.linalg.norm(origins - centre, axis=1).max())
    return (float(centre[0]), float(centre[1]), float(centre[2])), reach


def add_sky(
    builder: "ModelBuilder",
    *,
    radius: float,
    segments: int,
    image: str | None = None,
    label: str = SKY_LABEL,
) -> int:
    """Adds the ball to a populated, not-yet-finalized builder as one non-colliding shape, and returns its index.

    **Non-colliding and static, because a sky is not in the way.** The shape is added with ``has_shape_collision`` and
    ``has_particle_collision`` false — the ``ShapeFlags`` the renderer reads, since a shape is drawn iff it is ``VISIBLE``
    and of a supported type (``newton.geometry.bvh.compute_enabled_shapes``). The ball is therefore in every frame and in
    no contact, and ``is_static`` keeps it out of the solver's mass bookkeeping as well.

    **Its world is the global one.** No world context is open in the ``MODEL_INIT`` window, so ``add_shape`` records
    ``shape_world`` as ``-1``: the group the renderer's BVH keeps for shapes that belong to no world and tests for every
    world's rays. That is what makes one ball a sky for all the environments. It is checked rather than assumed — a shape
    recording any other world would be tested for one world's rays, and the other environments would keep the flat miss
    colour.

    Args:
        builder: The populated :class:`newton.ModelBuilder`, before ``finalize``.
        radius: The ball's radius [m].
        segments: Latitude bands from pole to pole [-].
        image: Path to the map the ball wears, or ``None`` for a flat sky.
        label: The shape's label; see :data:`SKY_LABEL`.

    Returns:
        The index of the added shape in the builder.

    Raises:
        ValueError: If the radius does not exceed the scene's own reach, so the ball would cut through the scene rather
            than wrap it.
        RuntimeError: If the shape did not land in the global world.
    """
    centre, reach = scene_bounds(builder)
    if float(radius) <= reach:
        raise ValueError(
            f"a sky ball of radius {float(radius):.3f} m does not enclose a scene whose own bodies stand up to "
            f"{reach:.3f} m from its centre {tuple(round(value, 3) for value in centre)}: a ray that leaves the ball is "
            f"a miss rather than a sky, so the ball would cut through the scene"
        )
    # The shape's flags are stated here rather than inherited: a scene-wide default would reach a shape the USD importer
    # already specified, which is the trap ``deps.newton_contact`` documents for the same builder.
    ModelBuilder, GeoType = resolve_symbol("ModelBuilder")[0], resolve_symbol("GeoType")[0]
    import warp as wp

    index = builder.add_shape(
        body=-1,
        type=GeoType.MESH,
        xform=wp.transform(wp.vec3(*[float(value) for value in centre]), wp.quat_identity()),
        cfg=ModelBuilder.ShapeConfig(is_visible=True, has_shape_collision=False, has_particle_collision=False),
        src=sky_mesh(radius, segments=int(segments), image=image),
        is_static=True,
        color=(1.0, 1.0, 1.0),
        label=str(label),
    )
    world = builder.shape_world[index]
    if int(world) != -1:
        raise RuntimeError(
            f"the sky ball was added as world {world} rather than the global world (-1), so only one environment would "
            f"draw it; a ball is added in the MODEL_INIT window, where no world context is open"
        )
    return int(index)


def bind_sky(
    *,
    radius: float,
    segments: int,
    image: str | None = None,
    label: str = SKY_LABEL,
) -> Any:
    """Registers :func:`add_sky` on the physics manager's ``MODEL_INIT`` event, **once**.

    Called before the simulation starts — the environment does it at the top of its constructor, which is the last point
    at which nothing has been built yet — for the reason :func:`deps.newton_contact.bind_hydroelastic` is: the builder is
    reachable from nowhere else, and ``finalize`` is what turns a shape into something the renderer and the solver see.

    One-shot for that function's reason too: callbacks live on the physics *class*, and this stack builds more than one
    environment per process, so a permanent registration would wrap the first environment's scene and leave every later
    one carrying a ball sized for it.

    Args:
        radius: The ball's radius [m].
        segments: Latitude bands from pole to pole [-].
        image: Path to the map the ball wears, or ``None`` for a flat sky.
        label: The shape's label; see :data:`SKY_LABEL`.

    Returns:
        The callback handle, already deregistered once the event has fired.
    """
    NewtonManager, PhysicsEvent = resolve_symbol("NewtonManager")[0], resolve_symbol("PhysicsEvent")[0]
    registered: list[Any] = []

    def once(payload: Any = None) -> None:
        """Adds the ball, then unregisters itself.

        Args:
            payload: The event payload, which ``MODEL_INIT`` does not carry.
        """
        # Deregistered *before* the work, so a rebuild after a failure does not inherit a half-added sky.
        for handle in registered:
            handle.deregister()
        registered.clear()
        del payload
        add_sky(
            current_builder(),
            radius=radius,
            segments=segments,
            image=image,
            label=label,
        )

    registered.append(NewtonManager.register_callback(once, event=PhysicsEvent.MODEL_INIT))
    return registered[0]


def sky_shape_indices() -> list[int]:
    """Returns the shape indices of the **finalized** model whose label carries the ball's marker.

    The read-back that makes the sky a measurement rather than an intention, on the pattern of
    :func:`deps.newton_contact.hydroelastic_shape_indices`: the ball is added by a callback on a window this module does
    not own, so "the scene has a sky" is a question for the model the solver was handed and not for the registration.

    Returns:
        Ascending shape indices, empty when the model carries no ball.

    Raises:
        RuntimeError: If no simulation has been started, so there is no model to read.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    model = NewtonManager.get_model()
    if model is None:
        raise RuntimeError("sky: no finalized model; the simulation has not been started")
    marker = SKY_LABEL.lower()
    labels = list(getattr(model, "shape_label", None) or [])
    return [index for index, label in enumerate(labels) if marker in str(label).lower()]
