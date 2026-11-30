"""Bind a robot selection to actions, observations and sensor mounts (docs/02-tasks §14)."""

from dataclasses import replace

from sensetwin.robots.profiles import robot_profile


def bind_robot(cfg):
    profile = robot_profile(getattr(cfg, "robot", "franka_panda"))
    cfg.actions.arm_action.joint_names = [profile.arm_joints]
    if profile.gripper_kind == "robotiq":
        cfg.gripper_open_q = 0.0425
        for group_name in ("observations", "rewards", "terminations"):
            group = getattr(cfg, group_name, None)
            if group is None:
                continue
            terms = list(vars(group).values())
            if group_name == "observations":
                terms = [
                    term
                    for subgroup in terms
                    if hasattr(subgroup, "__dict__")
                    for term in vars(subgroup).values()
                ]
            for term in terms:
                params = getattr(term, "params", None)
                if isinstance(params, dict) and "open_q" in params:
                    params["open_q"] = cfg.gripper_open_q
        cfg.sim.physics.solver_cfg.impratio = 10.0
        cfg.sim.physics.solver_cfg.iterations = 50
        cfg.sim.physics.solver_cfg.nconmax = 2048
        cfg.sim.physics.solver_cfg.njmax = 8192
        from sensetwin.envs.mdp.robotiq import RobotiqWidthActionCfg

        old = cfg.actions.gripper_action
        cfg.actions.gripper_action = RobotiqWidthActionCfg(
            asset_name=old.asset_name,
            joint_names=[profile.gripper_joints],
            open_expr={profile.gripper_joints: cfg.gripper_open_q},
            closed_expr={profile.gripper_joints: cfg.gripper_closed_q},
            max_close_step=old.max_close_step,
        )
    gripper = cfg.actions.gripper_action
    gripper.joint_names = [profile.gripper_joints]
    gripper.open_expr = {profile.gripper_joints: cfg.gripper_open_q}
    gripper.closed_expr = {profile.gripper_joints: cfg.gripper_closed_q}
    for group in vars(cfg.observations).values():
        if group is None or not hasattr(group, "__dict__"):
            continue
        for term in vars(group).values():
            params = getattr(term, "params", {})
            asset = params.get("asset_cfg")
            if (
                asset is not None
                and getattr(asset, "name", None) == "robot"
                and getattr(asset, "joint_names", None)
                in (["panda_joint.*"], ["joint[1-7]"], ["fr3_joint.*"])
            ):
                asset.joint_names = [profile.arm_joints]
    # The public sheet names bodies relative to Robot. Resolve the composite mount
    # once; repeated config validation must not duplicate the prefix.
    entries = []
    prefix = profile.hand_prefix
    for entry in cfg.sensors.entries:
        changes = {}
        if profile.gripper_kind == "robotiq":
            paths = {
                "panda_.*finger": "gripper/Geometry/base_mount/base/.*_spring_link/.*_follower/.*_pad",
                "panda_hand": "gripper/Geometry/base_mount/base",
                "panda_leftfinger": "gripper/Geometry/base_mount/base/left_spring_link/left_follower/left_pad",
                "panda_rightfinger": "gripper/Geometry/base_mount/base/right_spring_link/right_follower/right_pad",
            }
            if entry.bodies in paths:
                changes["bodies"] = paths[entry.bodies]
            for old, new in paths.items():
                if entry.bind == "Robot/" + old:
                    changes["bind"] = "Robot/" + new
        if prefix and entry.bodies.startswith("panda_"):
            changes["bodies"] = prefix + entry.bodies
        if prefix and entry.bind.startswith("Robot/panda_"):
            changes["bind"] = "Robot/" + prefix + entry.bind[len("Robot/") :]
        entries.append(replace(entry, **changes) if changes else entry)
    cfg.sensors.entries = tuple(entries)
    return profile
