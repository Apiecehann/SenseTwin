"""Cast pad rays at the model's rigid shapes instead of the soft coat.

The fused path transforms each cached pad ray into its selected world, queries
the refitted shape BVH, computes pad-frame height and clips it in one launch.
Only the final height plane crosses to the host. The launch plane remains one
pixel in front of the mounting face; a miss keeps its negative sentinel until
the epilogue turns it into a rest-state zero.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import warp as wp

from sensetwin.sim.backends import resolve_symbol
from sensetwin.sensors.tactile.pad import PadGrid
from sensetwin.sensors.tactile.vbts_shapes import (
    fused_shapes_sight_kernel,
    pad_rays_to_world_kernel,
)

__all__ = [
    "CAST_CLEARANCE_PIXELS", "ShapesSight", "current_state",
    "pad_rays_to_world_kernel", "scene_model",
]

CAST_CLEARANCE_PIXELS: float = 1.0
"""Grid pixels of mounting-face clearance before the ray query begins."""


def scene_model() -> Any:
    """Return the model built by the pinned Newton manager."""
    return resolve_symbol("NewtonManager")[0].get_model()


def current_state() -> Any:
    """Return the current state against which each cast refits the BVH."""
    return resolve_symbol("NewtonManager")[0].get_state_0()


class ShapesSight:
    """The scene's rigid shapes seen as a height plane through a pad grid."""

    def __init__(
        self, model: Any, state_of: Callable[[], Any], *,
        device: str = "cuda:0",
    ) -> None:
        self.model = model
        self.state_of = state_of
        self.device = wp.get_device(device)
        self._prepared: tuple[Any, float] | None = None
        self._count = 0
        self._world: int | None = None
        self._origins_local: Any = None
        self._directions_local: Any = None
        self._direction_z: np.ndarray | None = None
        self._start_level = 0.0
        self._rotation: Any = None
        self._translation: Any = None
        self._worlds: Any = None
        self._height: Any = None
        self._origins: Any = None
        self._directions: Any = None
        self._distance: Any = None
        self._shape_exclude = self._build_shape_exclude()

    def _build_shape_exclude(self) -> Any:
        """Exclude robot links, including their visual finger housings."""
        flags = np.asarray(self.model.shape_flags.numpy(), dtype=np.int64)
        labels = (
            getattr(self.model, "shape_label", None)
            or getattr(self.model, "shape_key", None)
            or ()
        )
        excluded = np.array([
            "/Robot/" in str(labels[index])
            for index in range(len(flags))
        ], dtype=np.uint8)
        self._has_robot_exclusions = bool(excluded.any())
        return wp.array(excluded, dtype=wp.uint8, device=self.device)

    @classmethod
    def of_scene(cls, *, device: str = "cuda:0") -> "ShapesSight":
        """Return a sight over the process's built model."""
        return cls(scene_model(), current_state, device=device)

    def heights(
        self, pad_frame: np.ndarray, grid: PadGrid,
        thickness: float, *, world: int = 0,
    ) -> np.ndarray:
        """Return clipped pad-frame heights with one device launch."""
        self._require_bvh()
        if self._prepared != (grid, float(thickness)):
            self._upload(grid, float(thickness))
        self.model.bvh_refit_shapes(self.state_of())
        self._update_pose(pad_frame, world)
        if self._has_grouped_bvh():
            self._launch_fused(grid)
        else:
            self._launch_legacy_query(grid)
        return self._height.numpy().reshape(grid.height, grid.width)

    def _require_bvh(self) -> None:
        """Refuse a model that carries no queryable shape BVH."""
        if self.model.bvh_shapes is None:
            raise RuntimeError(
                "a pad's rays are cast at the scene's shapes and this model "
                "has no shape BVH; finalize the model or build its shape BVH"
            )

    def _update_pose(self, pad_frame: np.ndarray, world: int) -> None:
        """Upload the pose and fill the world buffer only when it changes."""
        frame = np.asarray(pad_frame, dtype=np.float32)
        self._rotation.assign(np.ascontiguousarray(frame[:3, :3]))
        self._translation.assign(np.ascontiguousarray(frame[:3, 3]))
        if self._world != int(world):
            self._worlds.fill_(int(world))
            self._world = int(world)

    def _has_grouped_bvh(self) -> bool:
        """Whether this Newton model exposes the fused query's buffers."""
        return all(getattr(self.model, name, None) is not None for name in (
            "bvh_shapes_group_roots", "bvh_shape_enabled",
            "bvh_shape_world_transforms",
        ))

    def _launch_fused(self, grid: PadGrid) -> None:
        """Transform, query and clip without intermediate device transfers."""
        wp.launch(
            kernel=fused_shapes_sight_kernel(),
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
                self._origins_local,
                self._directions_local,
                self._rotation,
                self._translation,
                self._worlds,
                self._start_level,
                float(grid.ray_start_level),
                float(grid.depth_clip),
            ],
            outputs=[self._height],
            device=self.device,
        )

    def _launch_legacy_query(self, grid: PadGrid) -> None:
        """Preserve compatibility with older ungrouped Newton models."""
        self._world_rays(grid)
        resolve_symbol("intersect_ray")[0](
            self.model,
            ray_origins=self._origins,
            ray_directions=self._directions,
            ray_worlds=self._worlds,
            out_dist=self._distance,
        )
        travelled = self._distance.numpy()
        height = self._start_level + travelled * self._direction_z
        height[travelled < 0.0] = -1.0
        self._height.assign(np.clip(
            height, 0.0, grid.depth_clip,
        ).astype(np.float32).reshape(-1))

    def _world_rays(self, grid: PadGrid) -> None:
        """Build temporary world rays for the ungrouped compatibility path."""
        wp.launch(
            kernel=pad_rays_to_world_kernel,
            dim=self._count,
            inputs=[
                self._origins_local, self._directions_local,
                self._rotation, self._translation,
                self._start_level, float(grid.ray_start_level),
            ],
            outputs=[self._origins, self._directions],
            device=self.device,
        )

    def _upload(self, grid: PadGrid, thickness: float) -> None:
        """Cache asset rays and all shape-specific device buffers."""
        origins, directions = grid.rays()
        count = int(grid.n_pixels)
        self._prepared = (grid, thickness)
        self._count = count
        self._origins_local = wp.array(
            origins, dtype=wp.vec3, device=self.device,
        )
        self._directions_local = wp.array(
            directions, dtype=wp.vec3, device=self.device,
        )
        self._direction_z = directions[:, 2].copy()
        base_start = thickness - CAST_CLEARANCE_PIXELS * grid.pixel_size
        self._start_level = (
            max(base_start, float(grid.depth_clip) + 0.001)
            if self._has_robot_exclusions else base_start
        )
        self._rotation = wp.zeros(1, dtype=wp.mat33, device=self.device)
        self._translation = wp.zeros(1, dtype=wp.vec3, device=self.device)
        self._origins = wp.zeros(count, dtype=wp.vec3, device=self.device)
        self._directions = wp.zeros(count, dtype=wp.vec3, device=self.device)
        self._worlds = wp.zeros(count, dtype=wp.int32, device=self.device)
        self._distance = wp.zeros(count, dtype=wp.float32, device=self.device)
        self._height = wp.zeros(count, dtype=wp.float32, device=self.device)
        self._world = None
