"""Coordinate and pose adapters for bilateral friction rendering."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

def group_friction_sources(sources, frame) -> tuple:
    """Express world friction geometry in the active acoustic group frame."""
    if frame is None:
        return tuple(sources)
    return tuple(_group_source(source, frame) for source in sources)


def _group_source(source, frame):
    fields = _group_vector_tracks(source, frame)
    world = source.position_world_m
    if world is not None:
        fields["position_world_m"] = _points(world, frame)
    poses = source.poses_xyzw
    if poses is not None:
        fields["poses_xyzw"] = _group_poses(poses, frame)
    fields.update(_group_member_poses(source, frame))
    return replace(source, **fields)


def _group_member_poses(source, frame) -> dict:
    if getattr(source, "member_pose_frame", "world") != "world":
        return {}
    return {name: _group_poses(values, frame)
            for name in ("member_a_poses_xyzw", "member_b_poses_xyzw")
            if (values := getattr(source, name, None)) is not None}


def _group_vector_tracks(source, frame) -> dict:
    fields = {}
    for name in ("normal", "tangential_force_world_n", "signed_traction_n"):
        values = getattr(source, name)
        if values is not None:
            fields[name] = _vectors(values, frame)
    return fields


def _vectors(values, frame) -> np.ndarray:
    rotation = np.asarray(frame.world_to_group_rotation, dtype=np.float64)
    return np.asarray(values, dtype=np.float64) @ rotation.T


def _points(values, frame) -> np.ndarray:
    relative = np.asarray(values, dtype=np.float64) - frame.origin_world_m
    return _vectors(relative, frame)


def _group_poses(poses, frame) -> np.ndarray:
    rotation = Rotation.from_matrix(frame.world_to_group_rotation)
    quaternion = rotation.as_quat()
    positions = _points(poses[:, :3], frame)
    orientations = _quaternion_product(quaternion, poses[:, 3:])
    return np.column_stack((positions, orientations))


def _quaternion_product(first, seconds) -> np.ndarray:
    first_vector, first_scalar = first[:3], first[3]
    vectors, scalars = seconds[:, :3], seconds[:, 3:4]
    cross = np.cross(np.broadcast_to(first_vector, vectors.shape), vectors)
    vector = (first_scalar * vectors + scalars * first_vector + cross)
    scalar = first_scalar * scalars - vectors @ first_vector[:, None]
    return np.column_stack((vector, scalar))


def tangential_force(source) -> np.ndarray:
    """The source's explicit three-component tangential force track."""
    values = source.tangential_force_world_n
    if values is None:
        values = source.signed_traction_n
    return np.asarray(values, dtype=np.float64)


def frozen_traction_force(source, member: str = "member_b") -> np.ndarray:
    """Express measured traction in the source graph's first-pose frame."""
    force = tangential_force(source)
    poses = getattr(source, f"{member}_poses_xyzw", None)
    if poses is None:
        return force
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    relative = np.einsum(
        "ij,njk->nik", rotations[0].T, rotations.transpose(0, 2, 1))
    return np.einsum("nij,nj->ni", relative, force)


def contact_position(source) -> np.ndarray:
    """The sample-aligned contact position in acoustic group coordinates."""
    if source.position_world_m is not None:
        return np.asarray(source.position_world_m, dtype=np.float64)
    return contact_positions(source, np.arange(len(source.poses_xyzw)))


def contact_positions(source, indices) -> np.ndarray:
    """Contact positions at selected zero-order-held source samples."""
    if source.position_world_m is not None:
        return np.asarray(source.position_world_m, dtype=np.float64)[indices]
    poses = np.asarray(source.poses_xyzw, dtype=np.float64)[indices]
    local = np.asarray(source.position_body_m, dtype=np.float64)[indices]
    return poses[:, :3] + _rotate(local, poses[:, 3:])


def _rotate(values, quaternions) -> np.ndarray:
    vectors = quaternions[..., :3]
    scalars = quaternions[..., 3:4]
    cross = np.cross(vectors, values)
    return values + 2.0 * scalars * cross + 2.0 * np.cross(vectors, cross)


def identity_poses(n_samples: int) -> np.ndarray:
    """A fixed identity component pose for one complete audio prefix."""
    poses = np.zeros((n_samples, 7), dtype=np.float64)
    poses[:, 3] = 1.0
    return poses


def component_pose_tracks(source, compiled, n_samples: int) -> tuple:
    """Place each stated moving member pose on its assembled components."""
    fixed = identity_poses(n_samples)
    pair_poses = getattr(source, "member_a_poses_xyzw", None)
    if pair_poses is not None:
        return tuple(_member_pose(source, element.id, fixed)
                     for element in compiled.spec.elements)
    return _position_pose_tracks(source, compiled, fixed)


def _position_pose_tracks(source, compiled, fixed) -> tuple:
    if source.position_body_m is None:
        return (fixed,) * len(compiled.spec.elements)
    return tuple(
        source.poses_xyzw
        if element.id.partition(".")[0] == source.position_member else fixed
        for element in compiled.spec.elements
    )


def _member_pose(source, element_id: str, fixed) -> np.ndarray:
    member = element_id.partition(".")[0]
    if member == source.member_a:
        return source.member_a_poses_xyzw
    if member == source.member_b:
        return source.member_b_poses_xyzw
    return fixed
