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


def apply_ready_pose(task, servo, name, positions):
    """Seed A05 from the settled scripted start before adding arm noise."""
    if getattr(task, "task_id", "") != "aud_05_bimanual_ukulele_tuning":
        return
    if name == "robot_left":
        arm = servo.left
        joints = (-.606557, -.149986, .366428, -.005180, 1.352247, -1.964846)
        gap = .016
    else:
        arm = servo.right
        joints = (.206832, -.326872, .614348, .000035, 1.282339, .206671)
        gap = .030
    positions[:, arm.arm_ids] = positions.new_tensor(joints)
    positions[:, arm.finger_ids] = gap
