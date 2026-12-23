"""Static scene evidence for independent Bench interval replay."""

from dataclasses import asdict
import json

import numpy as np

from . import aud05_capture
from .audio_publication import declarations, require

SCRAPE = "aud_04_spatula_scrape"
TUNING = aud05_capture.TASK
BODY = "body_com body_mass body_inertia".split()
SHAPE = (
    "shape_type shape_body shape_scale shape_transform shape_gap "
    "shape_margin shape_material_ke shape_material_kd shape_material_kf "
    "shape_material_mu shape_material_mu_torsional shape_material_mu_rolling "
    "shape_material_restitution shape_material_ka shape_material_kh"
).split()


def revision(task):
    common = declarations(
        "audio_intervals.py", "../../sim/backends/newton_trial*.py",
    )
    if task == TUNING:
        return common + aud05_capture.scene_digest()
    require(task == SCRAPE, "unknown physical drive task")
    return common + declarations(
        "aud04*.py", "audio_solver.py", "tac_01_fragile_chip.py",
        "../../sensors/audio/pbr_engine/material/si/*.py",
    )


def estimates(task):
    if task == SCRAPE:
        from .audio_solver import BLADE, PATTY, PLATE

        return dict(blade=asdict(BLADE), patty=asdict(PATTY),
                    plate=vars(PLATE))
    from .aud05_graph import geometry
    from .aud05_law import AXIAL, BENDING, LINE_DENSITY, RADIUS, SCALE

    box = geometry()
    return dict(
        wood=asdict(box.wood), wall_modulus=box.wall_modulus,
        radius=RADIUS, length=SCALE, line_density=LINE_DENSITY,
        axial=AXIAL, bending=BENDING,
    )


def geometry(model):
    data = {key: getattr(model, key).numpy() for key in BODY + SHAPE}
    data.update(shape_label=model.shape_label, body_label=model.body_label)
    meshes = []
    for i, mesh in enumerate(model.shape_source):
        if mesh is not None:
            meshes.append(i)
            data[f"vertices{i}"] = np.asarray(mesh.vertices).reshape(-1, 3)
            data[f"indices{i}"] = np.asarray(mesh.indices).reshape(-1, 3)
    data["meshes"] = np.array(meshes, int)
    return data


def opening(env, ctx):
    import newton

    task = env.task.task_id
    scene = geometry(env.sim.physics_manager._solver.model)
    scene.update(
        task=task, revision=revision(task), solver=newton.__version__,
        episode=json.dumps(asdict(ctx.ep_spec), allow_nan=False),
        seed=ctx.ep_spec.seed, estimates=json.dumps(estimates(task)),
        initial="settled, no acoustic history",
        state=env.read_state_action()[0],
        origin=env.sim.get_physics_step_count() * env.cfg.sim.dt,
        steps=env.cfg.decimation * env.task.physics_substeps,
    )
    return scene


def finite(data):
    for key, values in data.items():
        if values.dtype.kind in "fi":
            require(np.isfinite(values).all(), f"nonfinite {key}")
        values.setflags(write=False)


def validate(scene):
    import newton

    finite(scene)
    task = scene["task"].item()
    require(scene["revision"] == revision(task), "changed model revision")
    require(scene["solver"] == newton.__version__, "changed solver revision")
    require(scene["steps"] > 0, "invalid solver count")
    require(scene["origin"] >= 0, "invalid opening time")
    episode = json.loads(scene["episode"].item())
    require(episode["seed"] == scene["seed"], "different episode seed")
    expected = json.loads(json.dumps(estimates(task)))
    require(json.loads(scene["estimates"].item()) == expected,
            "changed material estimates")
    require(scene["initial"] == "settled, no acoustic history",
            "unknown acoustic opening")
    require(scene["state"].size > 0, "empty state")
    _layout(scene)


def _layout(scene):
    bodies = len(scene["body_label"])
    shapes = len(scene["shape_label"])
    require(min(bodies, shapes) > 0, "missing geometry")
    _rows(scene, BODY, bodies)
    _rows(scene, SHAPE, shapes)
    ids = scene["shape_body"]
    require(ids.min() >= -1 and ids.max() < bodies, "invalid body mapping")
    for i in scene["meshes"]:
        vertices = scene[f"vertices{i}"]
        faces = scene[f"indices{i}"]
        require(faces.min() >= 0 and faces.max() < len(vertices),
                f"invalid mesh {i}")


def _rows(scene, keys, count):
    for key in keys:
        require(len(scene[key]) == count, f"incomplete {key}")
