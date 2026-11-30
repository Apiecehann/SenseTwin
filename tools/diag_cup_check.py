"""Whether the setup the measurement implies is real: the wrappers compose the cup, and the task spawns it.

The rigid-body wrapper check and the ``usd``-mode spawn are the two verdicts that open a stage, so they live apart
from the pure measurement. ``MASS_TOLERANCE`` and ``REST_TOLERANCE`` are the bounds those two checks state. The face
(``tools.diag_cup``) keeps ``main`` and the stages of a verify.
"""

from __future__ import annotations

MASS_TOLERANCE = 1.0e-4
"""Mass the spawner's body may differ from the measured material volume by [kg]."""

REST_TOLERANCE = 1.0e-3
"""Height a settled cup's origin may sit from the table surface [m].

The origin is at the *base* of a reference cup, so a settled cup's origin belongs on the table, not at the 2 mm it is
spawned 2 mm above. The tolerance is the contact penetration, which at this contact's ~94 kN/m and a 0.43 N cup is
measured at 0.11 mm.
"""


def check_wrapper() -> bool:
    """Checks that every cup's committed wrapper composes a rigid body over the right cached layer.

    Returns:
        Whether all three wrappers are correct.
    """
    from pxr import Usd, UsdPhysics

    from assets.manifest import CUP_COLORS
    from assets.registry import cup_rigid_usd_path, cup_usd_path

    print("\n=== rigid-body wrappers ===")
    ok = True
    for colour in CUP_COLORS:
        wrapper = cup_rigid_usd_path(colour)
        stage = Usd.Stage.Open(wrapper)
        if stage is None:
            print(f"  [FAIL] cup_{colour}: pxr could not open {wrapper}")
            ok = False
            continue
        root = stage.GetPrimAtPath("/cup")
        has_body = bool(root) and root.HasAPI(UsdPhysics.RigidBodyAPI)
        # The mesh has to come *through* the wrapper, not be copied into it: the whole point of a wrapper is that the
        # geometry stays the cached upstream file.
        meshes = [prim for prim in stage.Traverse() if prim.GetTypeName() == "Mesh"]
        referenced = str(stage.GetRootLayer().ExportToString()).find(cup_usd_path(colour).replace("\\", "/").split("/")[-1])
        good = has_body and bool(meshes) and referenced >= 0
        ok = ok and good
        print(
            f"  [{'ok  ' if good else 'FAIL'}] cup_{colour}: rigidBodyAPI={has_body} meshPrims={len(meshes)} "
            f"referencesCacheLayer={referenced >= 0}"
        )
    return ok


def check_spawn(mass: float) -> bool:
    """Builds the task in ``usd`` mode and checks the cups spawn as resting rigid bodies.

    Args:
        mass: The mass the measured material volume implies [kg].

    Returns:
        Whether all three cups spawn, weigh what they should, and stay on the table.
    """
    import torch

    from tasks.move_cup.assets import TABLE_HEIGHT
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tasks.move_cup.env import MoveCupEnv

    print("\n=== the task, in usd mode ===")
    cfg = MoveCupPlayCfg(cup_spawn_mode="usd")
    cfg.scene.num_envs = 1
    # The CUDA graph is deliberately *not* overridden.
    cfg.episode.length_s = 1000.0
    cfg.episode_length_s = 1000.0
    env = MoveCupEnv(cfg)
    print(f"  grasp height     {cfg.grasp_z_offset:.4f} m above each cup's origin")
    print(f"  grip width       {cfg.gripper_closed_q:.4f} m per jaw (open {cfg.gripper_open_q:.4f})")

    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    spawn = {}
    ok = True
    for name in env.object_names:
        asset = env.scene[name]
        bodies = int(asset.num_bodies)
        measured = float(asset.data.body_mass.torch.reshape(-1)[0])
        delta = abs(measured - mass)
        good = bodies == 1 and delta <= MASS_TOLERANCE
        ok = ok and good
        spawn[name] = asset.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, 0, :3].clone()
        print(
            f"  [{'ok  ' if good else 'FAIL'}] {name}: bodies={bodies} mass={measured:.6f} kg "
            f"(expected {mass:.6f}, delta {delta:.2e})"
        )
    print(f"  settling for 300 steps at zero action ...")
    for _ in range(300):
        env.step(action)
    for name in env.object_names:
        pose = env.scene[name].data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, 0]
        z = float(pose[2])
        drift = float(torch.linalg.norm(pose[:2] - spawn[name][:2]))
        upright = 1.0 - 2.0 * (float(pose[3]) ** 2 + float(pose[4]) ** 2)
        # The cup's origin is at its base, so a settled cup sits *on* the table: its origin belongs at the table
        # surface, and a cup that fell through or was knocked over fails here.
        good = abs(z - TABLE_HEIGHT) <= REST_TOLERANCE and drift <= 0.02 and upright >= 0.95
        ok = ok and good
        print(
            f"  [{'ok  ' if good else 'FAIL'}] {name}: rests at z={z:+.5f} m (table at {TABLE_HEIGHT:+.5f}), "
            f"drifted {drift * 1000:.2f} mm, upright={upright:+.3f}"
        )
    return ok
