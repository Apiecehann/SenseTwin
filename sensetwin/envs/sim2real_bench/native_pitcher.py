"""D02 upper peg contact profile and measurements on unfiltered simulated poses."""

import numpy as np

# Effective rolling friction length for the wood/handle contact, in metres.
# Selected in simulation. This is not a measurement of the physical rack.
PEG_ROLLING_M = 0.005


def configure_pitcher(task):
    """Change only the target peg material, leaving grip, controller and scoring intact."""
    from sensetwin.sim.backends.newton_materials import bind_materials

    if task.task_id != "3d_02_hang_mug":
        raise ValueError("Unexpected native pitcher task")
    original_entities = task.build_entities
    original_controller = task.controller_factory

    def entities():
        objects = original_entities()
        bind_materials({"*/MugRack/Collision/target*": {"condim": 6, "mu_rolling": PEG_ROLLING_M}})
        return objects

    def controller(ctx):
        ctrl = original_controller(ctx)
        model = ctx.sim.physics_manager._solver.mj_model
        peg, = ctx.observation.groups["peg"]
        if model.geom_condim[peg] != 6 or not np.isclose(model.geom_friction[peg, 2], PEG_ROLLING_M):
            raise ValueError("D02 target peg is missing rolling resistance")
        return ctrl

    task.build_entities = entities
    task.controller_factory = controller


def swing_metrics(objects, cue):
    """Report peak-to-peak ranges, with no changes to the official pass criteria."""
    mug = np.asarray(objects, dtype=float)[:, 0]
    if not 0 < cue < len(mug) - 30 or len(mug) < 150 or not np.isfinite(mug).all():
        raise ValueError("Incomplete D02 hanging record")
    q = mug[:, 3:7]  # xyzw
    if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5):
        raise ValueError("D02 poses require unit quaternions")
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * np.sum(q[:, :2] ** 2, axis=1), -1, 1)))

    def span(start):
        return dict(tilt_deg=float(np.ptp(tilt[start:])), x_mm=float(np.ptp(mug[start:, 0]) * 1000))

    return dict(release_frame=int(cue), from_release=span(cue), after_one_second=span(cue + 30),
                last_five_seconds=span(-150))
