"""Restore selected articulation rows and their position targets."""


def reset_joints(entity, ids, positions=None):
    if not hasattr(entity, "write_joint_position_to_sim_index"):
        return
    data = entity.data
    if positions is None:
        positions = data.default_joint_pos.torch[ids]
    entity.write_joint_position_to_sim_index(
        position=positions, env_ids=ids
    )
    entity.write_joint_velocity_to_sim_index(
        velocity=data.default_joint_vel.torch[ids], env_ids=ids
    )
    target = data.joint_pos_target.torch.clone()
    target[ids] = positions
    entity.set_joint_position_target(target)
