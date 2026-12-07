"""Bind a robot selection to actions, observations and sensor mounts (docs/envs/README.md)."""

from dataclasses import replace

from sensetwin.envs.kit_geometry import pad_standoff
from sensetwin.robots.profiles import robot_profile


def _write_closed_q(term, width: float) -> None:
    """Writes ``closed_q`` into one MDP term's params, when that term is measured against it.

    Args:
        term: The term, or ``None`` when the family does not declare one.
        width: The value to write [m, per jaw].
    """
    params = getattr(term, "params", None)
    if isinstance(params, dict) and "closed_q" in params:
        params["closed_q"] = width


def bind_grasp_width(cfg) -> float | None:
    """Writes the run's **final** grasp width into every term measured against it [m, per jaw].

    A task publishes the width its *object* asks for (``cfg.grasp_width_base``), and the jaws also hold whatever a run
    put in them: a gel pad mounted on a jaw's face puts its contact face :func:`pad_standoff` nearer the closing axis, so
    the jaw has to stop that much further out to press the object by the amount its own ``grasp_press`` means. Both
    halves meet in one number, and the *pads* are only final here: a caller that installs its own sensor sheet does so
    after building the config, which the family's ``__post_init__`` cannot see.

    Args:
        cfg: The task config, after its sensor sheet and robot have been bound.

    Returns:
        The width written, or ``None`` for a family that derives its own.
    """
    base = getattr(cfg, "grasp_width_base", None)
    if base is None:
        return None
    profile = robot_profile(getattr(cfg, "robot", "franka_panda"))
    width = float(base) + pad_standoff(cfg.sensors.pads())
    cfg.gripper_closed_q = width
    cfg.actions.gripper_action.closed_expr = {profile.gripper_joints: width}
    privileged = getattr(cfg.observations, "privileged", None)
    for term in (
        getattr(cfg.rewards, "grasp", None),
        getattr(cfg.terminations, "success", None),
        getattr(privileged, "gripper_open_ratio", None),
    ):
        _write_closed_q(term, width)
    return width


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
