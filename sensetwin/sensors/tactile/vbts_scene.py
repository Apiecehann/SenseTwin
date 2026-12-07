"""The other surface a pad's rays can be cast at: the model's own shapes, which is what a camera inside the gel sees.

:mod:`sensetwin.sensors.vbts_cast` casts the pad's own grid at its **coat** — the elastomer's contact face, refitted to
the solver's vertices every frame — and that is what every number in `docs/sensors_and_calibration.md` was measured with. This is
the second surface the same grid can be cast at, and the reason it exists is a resolution: the coat is an *asset*, and
the pad this tier ships has 43 cast vertices and 59 triangles whose median edge is **7.967 mm** across a **31.67 mm**
picture, so a plane taken from it is a mosaic of the gel's own facets. The object the gel is pressed against has no such
limit — it is a shape in the model's BVH, at whatever resolution its own mesh is — and a camera standing inside the gel
looking out along the pad's axis sees *it* and not the elastomer. That is the arrangement ViTaForge's own sensor camera
has (TacEx's `GelSightSensor` reads the depth of its own RGB-D camera, `resolution=(320, 240)`,
`clipping_range=(0.024, 0.034)`), and it is what `cast_at: shapes` selects.

**The rays begin just in front of the pad's mounting face, and it is the one thing about this cast that a picture cannot
show.** The grid's own rays cross ``z = ray_start_level`` — 10 mm, which on the shipped pad is **4.075 mm past the
mounting face** and therefore *inside the body the gel is glued to*. Measured on a box stood where that body stands,
**more than 90 %** of the grid's rays meet it, and a cast that leaves the origins where the grid puts them reads that
box as though it were the object — at the depth clip, over the whole picture, which is exactly what a working sensor
looks like (`tests/hardware/test_vbts_scene.py`). So the cast starts at the mounting face and then one grid pixel
further along, because a gel glued flush to a body puts that body's own surface *exactly* on the mounting face and a ray
that starts on a face meets it at distance zero (:data:`CAST_CLEARANCE_PIXELS`). A ray that starts there has the whole
elastomer in front of it and the finger behind it, whatever the pose.

**A height, and not a drop.** :meth:`ShapesSight.heights` answers each pixel's **height above the contact face** [m] of
the nearest shape along that ray: ``thickness + distance * direction_z``, which is where the hit stands in the pad's own
frame. The mounting face is at ``+thickness`` and the contact face at ``0``, so a shape in front of the sensor reads
negative — a table 400 mm away and a ray that hits nothing both read the same as a pad at rest — and only a shape that
has come *inside* the gel reads positive. Clipped to ``[0, depth_clip]`` it is the same quantity the coat's own plane
is, in the same units and on the same grid, so a caller cannot tell the two apart except by what is in them.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import warp as wp

from sensetwin.sim.backends import resolve_symbol
from sensetwin.sensors.tactile.pad import PadGrid

__all__ = ["CAST_CLEARANCE_PIXELS", "ShapesSight", "current_state", "pad_rays_to_world_kernel", "scene_model"]

CAST_CLEARANCE_PIXELS: float = 1.0
"""How far in front of the mounting face a ray begins, in pixels of the grid it is cast on [-].

One, and it is not a safety epsilon: **a gel glued flush to a body puts that body's own surface exactly on the mounting
face**, and a ray that starts *on* a face meets it at distance zero — measured on a box stood on the mounting face, the
whole picture came back at the depth clip. One pixel of the grid clears it, and what it costs is the sliver of gel
between the margin and the mounting face: 0.0794 mm of a 5.9253 mm pad, which is a sixteenth of the shallowest
indentation this tier's own depth clip is stated against (`docs/sensors_and_calibration.md`).
"""


def scene_model() -> Any:
    """Returns the model this process has built [-], which is where a scene's shapes are.

    The one place this module reaches into the simulator, and the same handle
    :meth:`sensetwin.sensors.tactile.TactileSensor._update_buffers_impl` reads its particles through.
    """
    return resolve_symbol("NewtonManager")[0].get_model()


def current_state() -> Any:
    """Returns the state the built model is in **now** [-], which is what a cast's BVH is refit against.

    A callable rather than a value: a sight lives as long as its renderer, and a state read once when that renderer was
    built would pin every later frame to the instant the first picture was taken. A pad's vertices and the shapes its
    rays meet have to come out of one snapshot, so this is asked once per cast.
    """
    return resolve_symbol("NewtonManager")[0].get_state_0()


@wp.kernel
def pad_rays_to_world_kernel(
    origins_local: wp.array(dtype=wp.vec3),
    directions_local: wp.array(dtype=wp.vec3),
    rotation: wp.array(dtype=wp.mat33),
    translation: wp.array(dtype=wp.vec3),
    start_level: wp.float32,
    ray_start_level: wp.float32,
    origins: wp.array(dtype=wp.vec3),
    directions: wp.array(dtype=wp.vec3),
) -> None:
    """Turns the pad's own ray grid into the world's, starting each ray in front of the mounting face.

    One thread per pixel, the same flat index :class:`sensetwin.sensors.pad.PadGrid` states, and the whole of what this
    cast does besides the query itself. The grid is **asset state**: it does not change between frames, so it is uploaded
    once and this runs over it per frame, which is the arrangement the coat's own cast has had all along
    (:func:`sensetwin.sensors.vbts_cast.raycast_depth_kernel`, whose docstring measures the same transform done on the
    host at **6.87 ms** against **0.05 ms** in a kernel).

    **Where a ray begins is a shift along its own line, and that is why a start level is an argument at all.** The grid's
    origins are where each ray crosses ``z = ray_start_level``; the cast begins at
    ``thickness - CAST_CLEARANCE_PIXELS * pixel_size`` instead, and the two are the same line, so the shift is
    ``(start - ray_start_level) / direction_z`` — the direction's own ``z``, negative and non-zero for every ray a
    :class:`~sensetwin.sensors.pad.PadGrid` can state, because the grid refuses a camera at or below its start level. A
    hit's height does not depend on where on its own line the ray started, so this is the visibility choice
    :data:`CAST_CLEARANCE_PIXELS` states and not a measurement one.

    Both levels are floats by value and the pose is two one-element buffers, which is not an inconsistency: a warp kernel
    takes a ``float`` by value and a ``mat33`` by reference, so a pose that changes every frame has to travel as a
    buffer either way.
    """
    tid = wp.tid()
    direction = directions_local[tid]
    shift = (start_level - ray_start_level) / direction[2]
    origins[tid] = rotation[0] * (origins_local[tid] + shift * direction) + translation[0]
    directions[tid] = rotation[0] * direction



def _build_shapes_sight_kernel():
    from newton._src.core import MAXVAL
    from newton._src.geometry.raycast import (
        GeoType,
        map_ray_to_local,
        ray_intersect_mesh,
        ray_intersect_shape,
    )

    @wp.kernel(enable_backward=False, module="unique", module_options={"fast_math": True})
    def _shapes_sight_ray_kernel(
        bvh_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_shape_enabled: wp.array[wp.uint32],
        shape_exclude: wp.array[wp.uint8],
        shape_transform_world: wp.array[wp.transform],
        shape_type: wp.array[int],
        shape_scale: wp.array[wp.vec3],
        shape_source_ptr: wp.array[wp.uint64],
        ray_origin: wp.array[wp.vec3],
        ray_direction: wp.array[wp.vec3],
        ray_world: wp.array[wp.int32],
        out_dist: wp.array[float],
    ):
        rayid = wp.tid()
        origin = ray_origin[rayid]
        direction = ray_direction[rayid]

        min_dist = float(MAXVAL)
        min_shape_id = wp.int32(-1)

        for i in range(2):
            groupid = ray_world[rayid] if i == 0 else (bvh_shapes_group_roots.shape[0] - 1)
            if groupid < 0 or groupid >= bvh_shapes_group_roots.shape[0]:
                continue
            bvh_root = bvh_shapes_group_roots[groupid]
            if bvh_root < 0:
                continue

            query = wp.bvh_query_ray(bvh_id, origin, direction, bvh_root)
            bvh_shape_id = wp.int32(0)

            while wp.bvh_query_next(query, bvh_shape_id, min_dist):
                shape_id = wp.int32(bvh_shape_enabled[bvh_shape_id])
                if shape_exclude[shape_id] != wp.uint8(0):
                    continue
                geom_type = shape_type[shape_id]
                if geom_type == GeoType.MESH or geom_type == GeoType.CONVEX_MESH or geom_type == GeoType.HFIELD:
                    geom_to_world = shape_transform_world[shape_id]
                    ray_origin_local, ray_direction_local = map_ray_to_local(
                        geom_to_world, origin, direction, shape_scale[shape_id]
                    )
                    hit_dist, _hit_normal_local, _u, _v, _face = ray_intersect_mesh(
                        ray_origin_local,
                        ray_direction_local,
                        shape_scale[shape_id],
                        shape_source_ptr[shape_id],
                        False,
                        min_dist,
                    )
                else:
                    hit_dist, _hit_normal = ray_intersect_shape(
                        shape_transform_world[shape_id],
                        shape_scale[shape_id],
                        geom_type,
                        origin,
                        direction,
                        False,
                    )
                if hit_dist >= 0.0 and hit_dist < min_dist:
                    min_dist = hit_dist
                    min_shape_id = shape_id

        out_dist[rayid] = wp.where(min_shape_id < 0, -1.0, min_dist)

    return _shapes_sight_ray_kernel


_SHAPES_SIGHT_KERNEL = None


class ShapesSight:
    """The scene's own shapes, as the surface a pad's rays are cast at instead of its coat.

    Built once per pad tier from the model, and handed a pad's rays per read: the model's shape BVH is refit against the
    current state (which is what makes a *moving* object be where it is), the rays are cast at it with
    :func:`newton.intersect_ray`, and what comes back is a height per pixel.

    Attributes:
        model: The built Newton model whose shapes are cast.
        state_of: A callable returning the state the BVH is refit against, so a cast is of the instant it is taken in.
        device: The warp device the cast runs on.
    """

    def __init__(self, model: Any, state_of: Callable[[], Any], *, device: str = "cuda:0") -> None:
        """Builds the sight.

        Args:
            model: The built Newton model.
            state_of: A callable returning the current state; :func:`scene_state` is one half of it.
            device: The warp device to cast on.
        """
        self.model = model
        self.state_of = state_of
        self.device = wp.get_device(device)
        self._prepared: tuple[Any, float] | None = None
        """Which ``(grid, thickness)`` the buffers below hold, so the second cast of a grid is a pose write and nothing
        else — and a *different* grid is re-read rather than cast at the last one's rays."""
        self._count: int = 0
        """How many rays the buffers below hold [-], which is the grid's own and changes only with the grid."""
        self._world: int | None = None
        """Which world the world buffer was filled with [-], so a one-world pad's is written once."""
        self._origins_local: Any = None
        self._directions_local: Any = None
        self._direction_z: np.ndarray | None = None
        """Each ray's own ``z`` direction [-] on the host, ``(n_pixels,)`` float32: the one number of the grid the
        height of a hit is read with, and the grid's own rather than the pose's, because the answer is in the pad's
        frame."""
        self._start_level: float = 0.0
        """Where this cast's rays begin along the pad's own ``z`` [m], which is what a height is counted from."""
        self._rotation: Any = None
        self._translation: Any = None
        self._origins: Any = None
        self._directions: Any = None
        self._worlds: Any = None
        self._distance: Any = None
        self._shape_exclude: Any = self._build_shape_exclude()

    def _build_shape_exclude(self) -> Any:
        """Exclude visual-only meshes (e.g. XenseVisual) and robot finger links so ShapesSight sees only target objects."""
        flags = np.asarray(self.model.shape_flags.numpy(), dtype=np.int64)
        n_shapes = int(flags.shape[0])
        # Only exclude robot links (including visual finger housings like XenseVisual under /Robot/)
        # so high-res visual product shells (e.g. AudioSpecimen/product/shell) remain visible to ShapesSight.
        excl = np.zeros((n_shapes,), dtype=np.uint8)
        labels = getattr(self.model, "shape_label", None) or getattr(self.model, "shape_key", None) or ()
        for i in range(min(n_shapes, len(labels))):
            lbl = str(labels[i])
            if "/Robot/" in lbl:
                excl[i] = 1
        self._has_robot_exclusions = bool(excl.any())
        return wp.array(excl, dtype=wp.uint8, device=self.device)

    @classmethod
    def of_scene(cls, *, device: str = "cuda:0") -> "ShapesSight":
        """Returns a sight over the scene this process has built, which is the constructor a sensor calls."""
        return cls(scene_model(), current_state, device=device)

    def heights(self, pad_frame: np.ndarray, grid: PadGrid, thickness: float, *, world: int = 0) -> np.ndarray:
        """Returns the height of the nearest shape each pixel's ray meets [m], ``(height, width)`` float32.

        Each pixel's ray leaves the pad's grid where the grid says it does and begins
        :data:`CAST_CLEARANCE_PIXELS` in front of the mounting face, which is where the sensor's own volume ends; the
        first shape it meets is the surface it reads, and the answer is that surface's height in the pad's own frame.
        Clipped at zero and at the grid's ``depth_clip``, so a ray that meets nothing — or meets something out in front
        of the contact face — is a pad at rest.

        **What a cast costs is the query and nothing else, and the two things that used to be on this path are why it
        did not.** The grid is asset state — the same 160,000 rays every frame of a run — so it is uploaded once, and
        the transform into the world is a kernel's (:func:`pad_rays_to_world_kernel`) rather than a host matrix multiply.
        Measured by `python tools/diag_tactile.py --push-mm 3.0`: **4.847 ms** a cast against **19.786 ms** before, so
        **7.0x** the same tool's coat cast (**0.693 ms**) where it was 27x. Of the 15 ms that went, **10.5 ms** was
        :meth:`~sensetwin.sensors.pad.PadGrid.rays` recomputed on every frame and **3.7 ms** was the host transform. What
        is left is :func:`newton.intersect_ray`'s own Python — it builds its kernel on every call, and the tool's own
        count of that is **4.101 ms for 160,000 rays against 4.002 ms for one**, so the query is not the cost
        (`docs/sensors_and_calibration.md`).

        Args:
            pad_frame: ``(4, 4)`` the pad's transform to the world [-].
            grid: The grid to cast, which is the sensor's and not the asset's.
            thickness: The pad's own thickness [m] (:attr:`sensetwin.sensors.pad.PadMesh.thickness`), which is where the
                cast begins and what a height is counted from.
            world: Which world's shapes the rays are tested against [-]: a pad is one of a scene's environments, and
                this is its index. ``-1`` is the world shared by every environment, which no pad's own shapes are in.

        Returns:
            The height per pixel [m], ``(grid.height, grid.width)`` float32, in ``[0, depth_clip]``.

        Raises:
            RuntimeError: If the model carries no shape BVH to cast at, which is a scene with nothing rigid in it.
        """
        if self.model.bvh_shapes is None:
            raise RuntimeError(
                "a pad's rays are cast at the scene's shapes and this model has no shape BVH; "
                "`ModelBuilder.finalize` builds one for the initial state, and a manually populated model needs "
                "`bvh_build_shapes`"
            )
        if self._prepared != (grid, float(thickness)):
            self._upload(grid, float(thickness))
        self.model.bvh_refit_shapes(self.state_of())
        frame = np.asarray(pad_frame, dtype=np.float32)
        self._rotation.assign(np.ascontiguousarray(frame[:3, :3]))
        self._translation.assign(np.ascontiguousarray(frame[:3, 3]))
        if self._world != int(world):
            self._worlds.fill_(int(world))
            self._world = int(world)
        wp.launch(
            kernel=pad_rays_to_world_kernel,
            dim=self._count,
            inputs=[
                self._origins_local,
                self._directions_local,
                self._rotation,
                self._translation,
                self._start_level,
                float(grid.ray_start_level),
            ],
            outputs=[self._origins, self._directions],
            device=self.device,
        )
        global _SHAPES_SIGHT_KERNEL
        if _SHAPES_SIGHT_KERNEL is None:
            _SHAPES_SIGHT_KERNEL = _build_shapes_sight_kernel()
        if (
            getattr(self.model, "bvh_shapes_group_roots", None) is not None
            and getattr(self.model, "bvh_shape_enabled", None) is not None
            and getattr(self.model, "bvh_shape_world_transforms", None) is not None
        ):
            wp.launch(
                kernel=_SHAPES_SIGHT_KERNEL,
                dim=self._count,
                inputs=[
                    self.model.bvh_shapes.id,
                    self.model.bvh_shapes_group_roots,
                    self.model.bvh_shape_enabled,
                    self._shape_exclude,
                    self.model.bvh_shape_world_transforms,
                    self.model.shape_type,
                    self.model.shape_scale,
                    self.model.shape_source_ptr,
                    self._origins,
                    self._directions,
                    self._worlds,
                    self._distance,
                ],
                device=self.device,
            )
        else:
            resolve_symbol("intersect_ray")[0](
                self.model,
                ray_origins=self._origins,
                ray_directions=self._directions,
                ray_worlds=self._worlds,
                out_dist=self._distance,
            )
        travelled = self._distance.numpy()
        # `start + distance * direction_z` is where the hit stands along the pad's own `z`, taken on the ray's own two
        # numbers: the cast begins at the launch plane, so that is the height a hit at distance zero would have.
        height = self._start_level + travelled * self._direction_z
        height[travelled < 0.0] = -1.0
        return np.clip(height, 0.0, grid.depth_clip).reshape(grid.height, grid.width).astype(np.float32)

    def _upload(self, grid: PadGrid, thickness: float) -> None:
        """Uploads one grid's rays and the buffers a cast writes, and does nothing per frame after that.

        **The grid is the cost, and it was the one thing here that was read per cast.** ``PadGrid.rays`` builds 160,000
        rays out of :meth:`~sensetwin.sensors.pad.PadGrid.pixel_axes` every time it is called — **10.5 ms**, measured as
        the difference between a cast that reads it and one that does not — and a grid does not change between frames,
        so it is read once per grid and the *pose* is what is written per frame.

        The buffers below are the smaller half of the same statement, and the measured one: a cast is one ray per pixel
        of a grid that does not change, so the four arrays are allocated once and written per frame, which is worth
        **nothing measurable** on its own (19.866 ms a cast with them allocated per frame against 19.786 ms reused).
        They are kept because they follow the grid, not because they pay.

        Args:
            grid: The grid to upload.
            thickness: The pad's thickness [m], which is where this cast begins.
        """
        origins, directions = grid.rays()
        count = int(grid.n_pixels)
        self._prepared = (grid, thickness)
        self._count = count
        self._origins_local = wp.array(origins, dtype=wp.vec3, device=self.device)
        self._directions_local = wp.array(directions, dtype=wp.vec3, device=self.device)
        self._direction_z = directions[:, 2].copy()
        # Where each ray crosses the launch plane — one grid pixel in front of the mounting face — which is the same
        # line the grid states, started further along it. The height a hit reads does not depend on where on its own
        # line a ray started, so this is a *visibility* choice and not a measurement one: it is what puts the body the
        # gel is glued to behind the cast, and the margin is what keeps a face exactly on the mounting face off it.
        base_start = thickness - CAST_CLEARANCE_PIXELS * grid.pixel_size
        self._start_level = (
            max(base_start, float(grid.depth_clip) + 0.001)
            if getattr(self, "_has_robot_exclusions", False)
            else base_start
        )
        self._rotation = wp.zeros(1, dtype=wp.mat33, device=self.device)
        self._translation = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self._origins = wp.zeros(count, dtype=wp.vec3, device=self.device)
        self._directions = wp.zeros(count, dtype=wp.vec3, device=self.device)
        self._worlds = wp.zeros(count, dtype=wp.int32, device=self.device)
        self._distance = wp.zeros(count, dtype=wp.float32, device=self.device)
        self._world = None
