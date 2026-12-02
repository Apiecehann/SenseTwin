"""The hydroelastic switch: the flag, the SDF that has to back it, and the read-back.

Newton takes the hydroelastic path only for a pair whose *both* shapes carry the flag. A primitive gets its
SDF from ``finalize``; anything else — ``CONVEX_MESH`` above all — must arrive with one, so this file holds
the constants, the mesh bake-and-retype, the two callbacks and the read-back that counts the flag on the
finalized model. The selection itself is :func:`deps.newton_contact_shapes._select_shapes`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

from sensetwin.sim.backends._upstream import resolve_symbol
from sensetwin.sim.backends.newton_contact_shapes import _UNIT_SCALE, _round_scale, _select_shapes

if TYPE_CHECKING:  # pragma: no cover - the symbols resolve lazily at call time
    from isaaclab.physics import CallbackHandle


HYDROELASTIC_KH: float = 1.0e11
"""Hydroelastic contact stiffness [N/m^3], the value Newton's own Panda manipulation example uses.

It reaches ``Model.shape_material_kh`` and is read by MuJoCo, Featherstone and SemiImplicit — **not** by the solver this
project runs. ``newton/_src/solvers/mujoco/`` never mentions ``material_kh``, so the number that actually sets how hard
the pads press back on the MJWarp path is the contact solver's own ``solref``/``impratio``, not this one. It is set
anyway so the model is not left describing a contact it does not have, and so a solver swap is not silently different.
"""

HYDROELASTIC_MAX_RESOLUTION: int = 64
"""Sparse SDF grid resolution along the longest axis [voxel]. Newton's default when neither resolution field is set.

At a 60 mm object this is a **0.94 mm** voxel — about a twelfth of the pad's 17 mm inner face, so the pressure field can
vary across the face rather than being flat. Must be divisible by 8, because the sparse volume is allocated in 8x8x8
tiles; ``ShapeConfig.validate`` enforces that.
"""

HYDROELASTIC_NARROW_BAND: tuple[float, float] = (-0.01, 0.01)
"""Signed narrow-band distance range of the SDF [m], matching Newton's Panda example.

Ten millimetres either side of the surface. Both this scene and that example run a 10 mm contact ``gap``, and a
narrow band that ends where ``gap`` begins would leave the pipeline's own detection volume unsampled.
"""

_PRIMITIVE_SDF_TYPES: tuple[str, ...] = ("SPHERE", "BOX", "CAPSULE", "CYLINDER", "ELLIPSOID", "CONE")
"""``GeoType`` members ``finalize`` generates a texture SDF for when they are flagged hydroelastic.

Read as *names* rather than as values because it mirrors the tuple in ``ShapeConfig.validate`` and in ``finalize``'s
``_create_primitive_mesh``, and a Newton version that renumbers the enum would otherwise silently change which shapes
get an SDF. Everything else — ``MESH``, ``CONVEX_MESH``, ``PLANE``, ``HFIELD`` — must arrive with one.
"""


def _attach_mesh_sdf(
    builder: Any,
    indices: Sequence[int],
    *,
    max_resolution: int,
    narrow_band_range: tuple[float, float],
    device: Any,
) -> None:
    """Gives each shape's source mesh an SDF, and retypes the shape so ``finalize`` reads it.

    Grouped by mesh *identity*, not by shape, and the case that needs it is the **bake**: a scale-baked SDF is built on
    a copy of the mesh, and a per-shape loop would re-bake from the original — which still carries its own non-unit
    scale — once for every shape. At 4096 environments that is 8192 cook attempts on 8192 distinct hulls instead of
    two, which is invisible at one environment and is the kind of cost that gets found in a throughput regression
    rather than in a scene that fails to build.

    A non-unit shape scale is baked into a copy of the mesh, as upstream's Panda example does, because
    ``HydroelasticSDF._from_model`` refuses a shape whose SDF is not scale-baked and the SDF API bakes only when handed
    the scale at build time. Baking is done by transforming the vertices and resetting the shape's scale to unit, which
    leaves the world-space geometry identical while making ``shape_scale`` agree with the mesh it describes.

    Args:
        builder: The populated :class:`newton.ModelBuilder`.
        indices: Shape indices to attach an SDF to. All must have a mesh source.
        max_resolution: SDF grid resolution along the longest axis [voxel].
        narrow_band_range: Signed narrow-band distance range [m].
        device: Device the SDF textures are allocated on.

    Raises:
        RuntimeError: If a shape has no mesh source, or two shapes sharing one mesh disagree about its scale.
    """
    groups: dict[int, list[int]] = {}
    mesh_type = int(resolve_symbol("GeoType")[0].MESH)
    for index in indices:
        source = builder.shape_source[index]
        if source is None:
            raise RuntimeError(
                f"hydroelastic: shape {index} ({builder.shape_type[index]}) has no source mesh to build an SDF from; "
                "only primitives get one generated at finalize"
            )
        groups.setdefault(id(source), []).append(index)

    for members in groups.values():
        scales = {_round_scale(builder.shape_scale[index]) for index in members}
        if len(scales) > 1:
            raise RuntimeError(
                f"hydroelastic: shapes {members} share one source mesh but declare different scales {sorted(scales)}; "
                "a baked SDF cannot describe both"
            )
        source = builder.shape_source[members[0]]
        scale = tuple(float(value) for value in builder.shape_scale[members[0]])
        if any(abs(value - 1.0) > _UNIT_SCALE for value in scale):
            source = source.copy(
                vertices=np.asarray(source.vertices, dtype=np.float32) * np.asarray(scale, dtype=np.float32),
                recompute_inertia=True,
            )
            for index in members:
                builder.shape_source[index] = source
                builder.shape_scale[index] = (1.0, 1.0, 1.0)
        if getattr(source, "sdf", None) is None:
            source.build_sdf(
                max_resolution=max_resolution,
                narrow_band_range=narrow_band_range,
                margin=float(builder.shape_gap[members[0]]),
                device=device,
            )
        for index in members:
            builder.shape_type[index] = mesh_type


def hydroelastic_callback(
    bodies: Sequence[str],
    *,
    kh: float = HYDROELASTIC_KH,
    max_resolution: int = HYDROELASTIC_MAX_RESOLUTION,
    narrow_band_range: tuple[float, float] = HYDROELASTIC_NARROW_BAND,
    device: Any = None,
) -> Callable[[Any], None]:
    """Builds the ``MODEL_INIT`` callback that makes the named bodies' colliders hydroelastic.

    Returned rather than registered so the whole selection-and-setup path can be tested against a stub builder, with no
    simulator and no GPU: what is hard to get right here is *which* shapes are picked and *what* is written to them,
    and neither needs physics.

    Args:
        bodies: Body-label substrings identifying the shapes to make compliant. Both shapes of a pair must be listed
            for the pair to take the hydroelastic path.
        kh: Hydroelastic contact stiffness [N/m^3]. See :data:`HYDROELASTIC_KH`.
        max_resolution: SDF grid resolution along the longest axis [voxel].
        narrow_band_range: Signed narrow-band distance range [m].
        device: Device for SDF textures, e.g. ``"cuda:0"``. ``None`` resolves the simulation's device at apply time,
            which is what a builder hook wants: the device is not known when the callback is registered.

    Returns:
        A callback taking the (unused) event payload.
    """

    def apply(_payload: Any = None) -> None:
        """Flags the matching shapes and gives their geometry an SDF.

        Args:
            _payload: The event payload; ``MODEL_INIT`` carries none.

        Raises:
            RuntimeError: If the builder is unavailable, or if the builder has no per-shape stiffness slot for a
                matched shape — see the length check below for why that is fatal rather than ignorable.
        """
        NewtonManager = resolve_symbol("NewtonManager")[0]
        ShapeFlags = resolve_symbol("ShapeFlags")[0]
        GeoType = resolve_symbol("GeoType")[0]
        builder = NewtonManager._builder
        if builder is None:
            raise RuntimeError("hydroelastic: MODEL_INIT fired with no builder on the manager")

        found = _select_shapes(builder, bodies)
        indices = sorted({index for group in found.values() for index in group})
        hydro = int(ShapeFlags.HYDROELASTIC)
        for index in indices:
            builder.shape_flags[index] = int(builder.shape_flags[index]) | hydro

        # ``kh`` is a parallel list appended once per shape by ``add_shape``. Checked rather than assumed: an
        # off-by-one here would put a pad's stiffness on a neighbouring shape and read as "hydroelastic changed
        # nothing", which is the exact failure this module exists to avoid repeating. Mutated **in place**, because
        # rebuilding the list would write to a copy and leave the builder's own array untouched.
        stiffness = list(getattr(builder, "shape_material_kh", None) or [])
        if len(stiffness) != int(builder.shape_count):
            raise RuntimeError(
                f"hydroelastic: builder has {len(stiffness)} stiffness entries for {builder.shape_count} shapes, so "
                "the per-shape contact stiffness cannot be addressed; see Newton's ModelBuilder.add_shape"
            )
        for index in indices:
            builder.shape_material_kh[index] = kh

        primitives = [
            index for index in indices if GeoType(int(builder.shape_type[index])).name in _PRIMITIVE_SDF_TYPES
        ]
        meshes = [index for index in indices if index not in set(primitives)]
        for index in primitives:
            builder.shape_sdf_max_resolution[index] = max_resolution
            builder.shape_sdf_narrow_band_range[index] = narrow_band_range
        if meshes:
            target = device if device is not None else resolve_symbol("PhysicsManager")[0].get_device()
            _attach_mesh_sdf(
                builder,
                meshes,
                max_resolution=max_resolution,
                narrow_band_range=narrow_band_range,
                device=target,
            )

    return apply


def bind_hydroelastic(
    bodies: Sequence[str],
    *,
    kh: float = HYDROELASTIC_KH,
    max_resolution: int = HYDROELASTIC_MAX_RESOLUTION,
    narrow_band_range: tuple[float, float] = HYDROELASTIC_NARROW_BAND,
) -> CallbackHandle:
    """Registers :func:`hydroelastic_callback` on the physics manager's ``MODEL_INIT`` event, **once**.

    Called before the simulation starts — the environment does it at the top of its constructor, which is the last
    point at which nothing has been built yet.

    The callback removes itself as it fires, and it is one-shot on purpose. Callbacks live on the physics *class*, and
    this stack builds more than one environment per process (every diagnostic and every integration test does), so a
    permanent registration would apply the first environment's contact model to every later one — including the ones
    that asked for the point-contact baseline. The cost is that a scene rebuilt from scratch inside one environment
    would not be re-flagged; :func:`hydroelastic_shape_indices` exists so that a caller can check rather than assume.

    Args:
        bodies: Body-label substrings identifying the shapes to make compliant.
        kh: Hydroelastic contact stiffness [N/m^3].
        max_resolution: SDF grid resolution along the longest axis [voxel].
        narrow_band_range: Signed narrow-band distance range [m].

    Returns:
        The callback handle, already deregistered once the event has fired.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    PhysicsEvent = resolve_symbol("PhysicsEvent")[0]
    callback = hydroelastic_callback(
        bodies,
        kh=kh,
        max_resolution=max_resolution,
        narrow_band_range=narrow_band_range,
    )
    registered: list[Any] = []

    def once(payload: Any = None) -> None:
        """Applies the contact model, then unregisters itself.

        Args:
            payload: The event payload, forwarded to the callback.
        """
        # Deregistered *before* the work, so that a rebuild after a failure does not inherit a half-applied model.
        # ``dispatch_event`` iterates a snapshot of the registry, so removing an entry mid-dispatch is safe.
        for handle in registered:
            handle.deregister()
        registered.clear()
        callback(payload)

    registered.append(NewtonManager.register_callback(once, event=PhysicsEvent.MODEL_INIT))
    return registered[0]


def hydroelastic_shape_indices() -> list[int]:
    """Returns the shape indices of the **finalized** model that carry the hydroelastic flag.

    The read-back that makes the flag a measurement rather than an intention. A hydroelastic shape needs an SDF, and
    the ways to end up with a flag and no SDF — a shape type ``finalize`` cannot generate one for, a mesh whose build
    silently fell back to a BVH — produce a *different contact model*, not an error. Counting the flags on the model
    the solver was actually handed is the only place that distinction is visible.

    Returns:
        Ascending shape indices, empty when the model has no hydroelastic shape.

    Raises:
        RuntimeError: If no simulation has been started, so there is no model to read.
    """
    NewtonManager = resolve_symbol("NewtonManager")[0]
    ShapeFlags = resolve_symbol("ShapeFlags")[0]
    model = NewtonManager.get_model()
    if model is None:
        raise RuntimeError("hydroelastic: no finalized model; the simulation has not been started")
    flags = np.asarray(model.shape_flags.numpy())
    hydro = int(ShapeFlags.HYDROELASTIC)
    return [index for index in range(int(model.shape_count)) if int(flags[index]) & hydro]
