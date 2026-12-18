"""Warp kernels for the fused ShapesSight ray query and height epilogue."""

from __future__ import annotations

from typing import Any

import warp as wp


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
    """Reference transform retained for callers and CPU equivalence tests."""
    tid = wp.tid()
    direction = directions_local[tid]
    shift = (start_level - ray_start_level) / direction[2]
    origins[tid] = rotation[0] * (origins_local[tid] + shift * direction)
    origins[tid] = origins[tid] + translation[0]
    directions[tid] = rotation[0] * direction


def _build_shape_distance(raycast: Any) -> Any:
    @wp.func
    def shape_distance(
        shape_id: wp.int32,
        origin: wp.vec3,
        direction: wp.vec3,
        max_dist: wp.float32,
        transforms: wp.array(dtype=wp.transform),
        types: wp.array(dtype=int),
        scales: wp.array(dtype=wp.vec3),
        sources: wp.array(dtype=wp.uint64),
    ) -> wp.float32:
        geom_type = types[shape_id]
        mesh = geom_type == raycast.GeoType.MESH
        convex = geom_type == raycast.GeoType.CONVEX_MESH
        heightfield = geom_type == raycast.GeoType.HFIELD
        if mesh or convex or heightfield:
            local_origin, local_direction = raycast.map_ray_to_local(
                transforms[shape_id], origin, direction, scales[shape_id]
            )
            hit, _normal, _u, _v, _face = raycast.ray_intersect_mesh(
                local_origin, local_direction, scales[shape_id],
                sources[shape_id], False, max_dist,
            )
            return hit
        hit, _normal = raycast.ray_intersect_shape(
            transforms[shape_id], scales[shape_id], geom_type,
            origin, direction, False,
        )
        return hit

    return shape_distance


def _build_nearest(shape_distance: Any) -> Any:
    @wp.func
    def closer_hit(hit: wp.float32, nearest: wp.float32) -> wp.float32:
        if hit >= 0.0:
            if hit < nearest:
                return hit
        return nearest

    @wp.func
    def nearest_in_query(
        query: Any,
        origin: wp.vec3,
        direction: wp.vec3,
        max_dist: wp.float32,
        enabled: wp.array(dtype=wp.uint32),
        excluded: wp.array(dtype=wp.uint8),
        transforms: wp.array(dtype=wp.transform),
        types: wp.array(dtype=int),
        scales: wp.array(dtype=wp.vec3),
        sources: wp.array(dtype=wp.uint64),
    ) -> wp.float32:
        nearest = max_dist
        candidate = wp.int32(0)
        while wp.bvh_query_next(query, candidate, nearest):
            shape_id = wp.int32(enabled[candidate])
            if excluded[shape_id] != wp.uint8(0):
                continue
            hit = shape_distance(
                shape_id, origin, direction, nearest,
                transforms, types, scales, sources,
            )
            nearest = closer_hit(hit, nearest)
        return nearest

    return nearest_in_query


def _build_query_group(maximum: float, nearest_in_query: Any) -> Any:
    @wp.func
    def query_group(
        group_id: wp.int32,
        bvh_id: wp.uint64,
        roots: wp.array(dtype=wp.int32),
        origin: wp.vec3,
        direction: wp.vec3,
        enabled: wp.array(dtype=wp.uint32),
        excluded: wp.array(dtype=wp.uint8),
        transforms: wp.array(dtype=wp.transform),
        types: wp.array(dtype=int),
        scales: wp.array(dtype=wp.vec3),
        sources: wp.array(dtype=wp.uint64),
    ) -> wp.float32:
        if group_id < 0 or group_id >= roots.shape[0]:
            return maximum
        root = roots[group_id]
        if root < 0:
            return maximum
        query = wp.bvh_query_ray(bvh_id, origin, direction, root)
        return nearest_in_query(
            query, origin, direction, maximum,
            enabled, excluded, transforms, types, scales, sources,
        )

    return query_group


def build_shapes_sight_kernel():
    """Build the query over Newton's current shape-BVH representation."""
    from newton._src.core import MAXVAL
    from newton._src.geometry import raycast

    maximum = float(MAXVAL)
    shape_distance = _build_shape_distance(raycast)
    nearest = _build_nearest(shape_distance)
    query_group = _build_query_group(maximum, nearest)

    @wp.kernel(
        enable_backward=False, module="unique",
        module_options={"fast_math": True},
    )
    def shapes_sight_height_kernel(
        bvh_id: wp.uint64,
        bvh_shapes_group_roots: wp.array[wp.int32],
        bvh_shape_enabled: wp.array[wp.uint32],
        shape_exclude: wp.array[wp.uint8],
        shape_transform_world: wp.array[wp.transform],
        shape_type: wp.array[int],
        shape_scale: wp.array[wp.vec3],
        shape_source_ptr: wp.array[wp.uint64],
        origins_local: wp.array(dtype=wp.vec3),
        directions_local: wp.array(dtype=wp.vec3),
        rotation: wp.array(dtype=wp.mat33),
        translation: wp.array(dtype=wp.vec3),
        ray_world: wp.array[wp.int32],
        start_level: wp.float32,
        ray_start_level: wp.float32,
        depth_clip: wp.float32,
        heights: wp.array(dtype=wp.float32),
    ) -> None:
        ray_id = wp.tid()
        local_direction = directions_local[ray_id]
        shift = (start_level - ray_start_level) / local_direction[2]
        origin = rotation[0] * (
            origins_local[ray_id] + shift * local_direction
        ) + translation[0]
        direction = rotation[0] * local_direction
        distance = query_group(
            ray_world[ray_id], bvh_id, bvh_shapes_group_roots,
            origin, direction, bvh_shape_enabled, shape_exclude,
            shape_transform_world, shape_type, shape_scale,
            shape_source_ptr,
        )
        shared = query_group(
            bvh_shapes_group_roots.shape[0] - 1,
            bvh_id, bvh_shapes_group_roots,
            origin, direction, bvh_shape_enabled, shape_exclude,
            shape_transform_world, shape_type, shape_scale,
            shape_source_ptr,
        )
        nearest_distance = wp.min(distance, shared)
        height = start_level + nearest_distance * local_direction[2]
        height = wp.where(nearest_distance == maximum, -1.0, height)
        heights[ray_id] = wp.clamp(height, 0.0, depth_clip)

    return shapes_sight_height_kernel


_SHAPES_SIGHT_KERNEL = None


def fused_shapes_sight_kernel():
    """Return the process-wide lazily compiled fused kernel."""
    global _SHAPES_SIGHT_KERNEL
    if _SHAPES_SIGHT_KERNEL is None:
        _SHAPES_SIGHT_KERNEL = build_shapes_sight_kernel()
    return _SHAPES_SIGHT_KERNEL
