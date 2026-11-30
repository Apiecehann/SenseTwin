"""The scene's painted object on a real scene: what the tracer holds for it, and the frame it draws.

Every other object in a manipulation scene is *flat* — the tracer shades it from one colour row and can sample no
texture on it at all (`tests/integration/test_appearance_mesh_cup.py`). This file is the one object that is not: its mesh
carries ``primvars:st`` and its material binds a 2048 x 2048 albedo, so `hardware/sensors/appearance.py`'s tier has a
surface to draw a map on and `tasks.appearance` will have one to vary. It is its own module because this stack keeps one
live simulation per process.

**What is claimed, and measured here at two environments:**

* read off the built model, the object arrives as **two** shapes per environment — a ``CONVEX_MESH`` collider (64 points,
  the wrapper's own approximation) and the **``MESH``** the camera sees (77,760 points) — and the visual mesh carries
  **77,760 UVs** and the albedo's path inside the cache;
* the render context therefore holds **1** texture — one map, the object's — and one mesh-data entry per visual mesh of
  the whole scene, of which **2** are the object's, one per environment; every one of the object's ``shape_texture_ids``
  and ``shape_mesh_data_ids`` rows points at them, and no other shape's ``shape_texture_ids`` row points at anything,
  because a texture id is a row a draw writes while a UV set is what the importer now loads for a mesh;
* a frame draws it: its own pixels are **432** of the 480 x 270 scene view (**0.33 %**), a 20 x 34 px region, measured by
  rendering the frame with the object and again with it moved out of view;
* **the map multiplies the colour row rather than replacing it** (Newton's shading pass, ``render.py``:
  ``albedo_color = wp.cw_mul(albedo_color, tex_color)``), which is the fact that makes the appearance tier's two draws
  compose: the **colour** is the row the paint draw writes and the **pattern** is the map the texture draw writes;
* and the texture table is **live**: a map written after the scene is built is the map the next frame samples.

The object rests on the table rather than falling through it, which is what the wrapper's collision override is for: the
reference layer carries no collision API, and a body without a collider has zero mass.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.appearance import shape_rows, tracer_appearance  # noqa: E402
from hardware.sensors.camera import CAMERA_KIND, frame_rgb  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.kit import TABLE_HEIGHT, VASE_BODY, VASE_POSITION, vase_object_cfg  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

pytestmark = pytest.mark.slow

NUM_ENVS = 2
"""Two environments, because the object's rows are per (shape, world) and a paint or texture row belongs to one."""

VIEW = "scene"
"""The fixed camera: the object stands in its frame, which is the whole point of placing it where it is."""

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""


def _sensors(views: tuple[str, ...] = (VIEW,)) -> SensorsCfg:
    """Returns the sensor block this file builds: the sheet's entries, narrowed to the views it names.

    The mount is **data** in the sheet — the same numbers `docs/04-hardware` §13.1 records — so this file states no
    camera of its own. Every non-camera entry is kept: the contact sensors are the MDP's own gripper signal, and a run
    that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    return SensorsCfg(entries=(*others, *(sheet.entry(view) for view in views)))

SETTLE_STEPS = 60
"""Steps before any frame is measured [steps]: the arm arrives over the first tens of steps (see
`tests/integration/test_appearance_mesh_cup.py`), and the object settles onto the table in them."""

FLOOR_LIMIT = 2.0
"""The most two identical scenes may differ by, on the mean absolute difference of 255. Measured at 0.0 after settling."""

FOOTPRINT_PIXELS = 200
"""The least of the frame the object may occupy [px]. Measured: **432** of 129,600 (0.33 %), a 20 x 34 px region."""

OUT_OF_VIEW_Z = -5.0
"""Where the object is moved to measure its footprint [m]: under the floor, so its pixels are the ones that differ."""


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and every asset set the scene needs are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    for name in ("franka_panda", "cups", "vase"):
        spec = get_spec(name)
        status, _ = verify_asset(spec)
        if status is not CacheStatus.COMPLETE:
            pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


@pytest.fixture(scope="module")
def scene():
    """Builds the play scene with the painted object on the table, and hands over the environment and its tracer state.

    Closed on teardown, which is load-bearing rather than tidy: one live simulation per process means a module that
    leaves its environment open makes the next scene build fail on a prim that already exists.

    Yields:
        The environment, the tracer state, the scene camera's sensor and the object's entity.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(sensors=_sensors())
    cfg.scene.vase = vase_object_cfg()
    InstanceCfg(num_envs=NUM_ENVS).apply(cfg)
    env = MoveCupEnv(cfg)
    _step(env, SETTLE_STEPS)
    yield env, env._appearance, env.scene[f"camera_{VIEW}"], env.scene[VASE_BODY.lower()]
    env.close()


def _step(env, count: int = 1) -> None:
    """Steps the environment, so the next frame read is a frame of the physics just stepped."""
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, -1] = 1.0
    for _ in range(count):
        env.step(action)


def _frames(env, sensor) -> np.ndarray:
    """Returns every environment's newest frame as ``(n, h, w, 3)`` integers, after a step."""
    _step(env)
    frame = frame_rgb(sensor)
    array = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
    return array.astype(np.int16)


def _difference(first: np.ndarray, second: np.ndarray, world: int) -> float:
    """Returns the mean absolute difference of one world's frame, of 255."""
    return float(np.abs(first[world] - second[world]).mean())


def _moved_share(first: np.ndarray, second: np.ndarray, world: int) -> float:
    """Returns the share of one world's pixels that changed by more than 32 of 255 [-]."""
    return float((np.abs(first[world].astype(int) - second[world].astype(int)).max(axis=-1) > 32).mean())


def _object_rows(appearance):
    """Returns the shape rows the object owns, which is one per (mesh role, environment)."""
    return [row for row in shape_rows(appearance) if VASE_BODY in row.label]


@pytest.fixture(scope="module")
def object_view(scene):
    """The object's own pixels in the scene camera, measured by rendering with it and again with it moved away.

    The mask is the object's footprint, and it is what lets a test say "the *object* changed" rather than "the frame
    changed": the object is 0.33 % of the frame, so a frame-wide number alone cannot tell a change on it from noise.

    Yields:
        The boolean mask, the frame that carries the object, and the frame without it.
    """
    env, _appearance, sensor, entity = scene
    with_object = _frames(env, sensor)
    pose = entity.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7).clone()
    moved = pose.clone()
    moved[:, 0, 2] = OUT_OF_VIEW_Z
    for world in range(NUM_ENVS):
        entity.write_root_pose_to_sim_index(
            root_pose=moved[world : world + 1, 0], env_ids=torch.tensor([world], device=env.device)
        )
    without = _frames(env, sensor)
    for world in range(NUM_ENVS):
        entity.write_root_pose_to_sim_index(
            root_pose=pose[world : world + 1, 0], env_ids=torch.tensor([world], device=env.device)
        )
    _frames(env, sensor)
    mask = np.abs(with_object[0].astype(int) - without[0].astype(int)).max(axis=-1) > 8
    yield mask, with_object, without


def test_the_object_reaches_the_tracer_with_its_map(scene) -> None:
    """What the tracer holds: a mesh with UVs, the albedo it binds, and a texture entry to sample it from.

    Every number here is the difference between this object and every other one in the scene. The collider is a
    ``CONVEX_MESH`` because the wrapper's override asks for one, and it is the *visual* mesh that matters: 77,760 points
    with 77,760 UVs, against the cups' boxes and cylinders that carry no UVs at all.
    """
    from newton import GeoType, Mesh

    _env, appearance, _sensor, _entity = scene
    model, context = appearance.model, appearance.context
    types = model.shape_type.numpy()
    sources = list(model.shape_source)

    rows = _object_rows(appearance)
    assert len(rows) == 2 * NUM_ENVS, f"one collider and one visual mesh per environment, and there are {len(rows)}"
    assert {row.world for row in rows} == set(range(NUM_ENVS))

    kinds = {}
    for row in rows:
        assert isinstance(sources[row.index], Mesh), f"{row.label} is not a mesh"
        kinds.setdefault(GeoType(int(types[row.index])).name, []).append(row)
    assert set(kinds) == {"CONVEX_MESH", "MESH"}, f"the object is {sorted(kinds)} and not a collider plus a mesh"

    for row in kinds["MESH"]:
        mesh = sources[row.index]
        uvs = np.asarray(mesh.uvs) if mesh.uvs is not None else None
        assert uvs is not None and len(uvs) == len(mesh.vertices), (
            f"{row.label} has {len(mesh.vertices)} points and {0 if uvs is None else len(uvs)} UVs; the tracer needs "
            f"one UV per vertex or it returns white"
        )
        assert getattr(mesh, "texture", None), f"{row.label} binds no texture, so there is nothing to sample"
        assert "vase_albedo.jpg" in mesh.texture, f"{row.label} binds {mesh.texture!r}, not the cached albedo"

    assert context.texture_data.shape[0] == 1, "the object's one material is one map"
    assert context.mesh_data.shape[0] >= len(kinds["MESH"]), (
        "the object's own visual meshes are entries of `mesh_data`; the declared Newton loads UVs for every visual mesh "
        "of the scene, so this is a lower bound and not a count"
    )
    texture_ids = context.shape_texture_ids.numpy()
    mesh_ids = context.shape_mesh_data_ids.numpy()
    for row in rows:
        assert int(texture_ids[row.index]) == 0, f"{row.label} does not point at the map"
        assert int(mesh_ids[row.index]) >= 0, f"{row.label} has no UV set to sample it at"
    # And the object's rows are the only ones that point at a *map*: a UV set is what the importer loads for a visual
    # mesh now, but a texture id is a row some draw has to write, and only this object's material binds one.
    others = [index for index, row in enumerate(shape_rows(appearance)) if row not in rows]
    assert all(int(texture_ids[index]) == -1 for index in others), (
        "a shape nobody bound a map to points at the object's texture"
    )


def test_the_object_stands_on_the_table(scene) -> None:
    """It rests where the config put it rather than falling through: the wrapper's collider is what makes it a body."""
    env, _appearance, _sensor, entity = scene
    pose = entity.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)
    origins = env.scene.env_origins.tolist()
    for world in range(NUM_ENVS):
        x, y, z = (float(value) for value in pose[world, 0, :3])
        assert abs(z - TABLE_HEIGHT) < 0.002, f"world {world}'s object is at z {z:.4f} m, not on the table"
        assert abs(x - (origins[world][0] + VASE_POSITION[0])) < 0.002
        assert abs(y - VASE_POSITION[1]) < 0.002


def test_the_object_is_in_the_frame_and_the_map_modulates_its_colour(object_view, scene) -> None:
    """Two facts about the pixels: the object is really in the frame, and its colour row is still its colour.

    The tracer multiplies the sampled map into the shape's colour row (``render.py``:
    ``albedo_color = wp.cw_mul(albedo_color, tex_color)``) rather than replacing it, so the object's rendered colour
    keeps its row's **ratios** — a map is a pattern, and the paint draw's row is the hue. That is why the appearance
    tier's two draws compose, and it is asserted as ratios rather than as absolute values because the light is in them.
    """
    _env, appearance, _sensor, _entity = scene
    mask, with_object, _without = object_view
    assert int(mask.sum()) > FOOTPRINT_PIXELS, (
        f"the object is {int(mask.sum())} px of the frame, below the {FOOTPRINT_PIXELS} px this file requires"
    )

    rows = [row for row in _object_rows(appearance) if row.label.endswith("_visual")]
    assert rows, "the object has no visual mesh row"
    row = rows[0]
    painted = with_object[0][mask].mean(axis=0)
    reference = np.asarray(row.colour, dtype=float)
    painted_ratios = painted / painted.max()
    reference_ratios = reference / reference.max()
    assert np.abs(painted_ratios - reference_ratios).max() < 0.08, (
        f"the object's pixels read {painted.round(1).tolist()}, whose ratios "
        f"{painted_ratios.round(3).tolist()} are not its colour row's {reference_ratios.round(3).tolist()}"
    )


def test_the_configs_texture_draw_is_what_reaches_the_tracer(scene, object_view) -> None:
    """The wiring, end to end: a stated config, the reset's draw, and the table the tracer then samples.

    The reset path is driven directly rather than through a second scene build — the same call ``_reset_idx`` makes — so
    what is checked is that a *config* becomes a map on the object's own rows. The environments of one flight share one
    drawn image and one tiling, so the table grows by **one** entry, and the object's pixels are what move.
    """
    from hardware.sensors.appearance import map_rows, read_texture, shape_rows, texture_table
    from tasks.appearance import AppearanceCfg, TextureCfg, texture_targets

    env, appearance, sensor, _entity = scene
    mask, _with_object, _without = object_view
    rows = _object_rows(appearance)

    cfg = AppearanceCfg(texture={"Vase": TextureCfg(pattern="checker", squares=4, repeat=(2.0, 2.0))})
    cfg.verify()
    env._appearance_cfg = cfg
    env._texture_targets = texture_targets(cfg, shape_rows(appearance), samplable=map_rows(appearance))

    before = _frames(env, sensor)
    torch.manual_seed(4)
    env._draw_appearance(torch.arange(NUM_ENVS, dtype=torch.int64, device=env.device))
    after = _frames(env, sensor)

    ids = read_texture(appearance)
    drawn = {int(ids[row.index]) for row in rows}
    assert len(drawn) == 1 and -1 not in drawn, f"the object's rows do not share one drawn entry: {sorted(drawn)}"
    index = drawn.pop()
    assert texture_table(appearance)[index] == (2.0, 2.0), "the stated tiling is what the table holds"
    assert all(int(ids[row.index]) == -1 for row in shape_rows(appearance) if row not in rows), (
        "a flat shape was given a map it cannot sample"
    )

    changed = np.abs(after[0].astype(int) - before[0].astype(int)).max(axis=-1) > 32
    assert changed[mask].mean() > 0.3, (
        f"only {changed[mask].mean() * 100:.1f}% of the object's own pixels moved under the drawn map"
    )
    assert _moved_share(after, before, 0) < 3.0 * mask.sum() / mask.size, (
        "a map on the object must not repaint the rest of the frame"
    )


def test_a_map_written_after_the_scene_is_built_is_what_the_frame_draws(scene, object_view) -> None:
    """The texture table is live, which is what makes the appearance tier's texture draw possible at all.

    The four arrays are public fields of the render context and are read every frame, exactly like the light arrays: a
    map written into them after the scene is built is the map the next frame samples. Measured by writing a **black**
    map onto the object's rows, which the multiply makes blackness — so the object's own pixels go dark where they were
    the albedo's colour, while the rest of the frame is untouched.
    """
    from newton._src.sensors.warp_raytrace.types import TextureData

    env, appearance, sensor, _entity = scene
    context = appearance.context
    rows = _object_rows(appearance)
    mask, with_object, _without = object_view

    floor = max(_difference(_frames(env, sensor), _frames(env, sensor), world) for world in range(NUM_ENVS))
    assert floor < FLOOR_LIMIT, f"two identical renders differ by {floor:.3f} of 255, so this scene cannot be measured"

    before = _frames(env, sensor)
    black = np.zeros((8, 8, 4), dtype=np.uint8)
    black[:, :, 3] = 255
    data = TextureData()
    data.texture = wp.Texture2D(
        black,
        filter_mode=wp.TextureFilterMode.LINEAR,
        address_mode=wp.TextureAddressMode.WRAP,
        normalized_coords=True,
        dtype=wp.uint8,
        num_channels=4,
        device=appearance.device,
    )
    data.repeat = wp.vec2f(1.0, 1.0)
    context.texture_data = wp.array([data], dtype=TextureData, device=appearance.device)
    ids = np.full(len(shape_rows(appearance)), -1, dtype=np.int32)
    for row in rows:
        ids[row.index] = 0
    context.shape_texture_ids = wp.array(ids, dtype=wp.int32, device=appearance.device)

    after = _frames(env, sensor)
    was = with_object[0][mask].mean(axis=0)
    now = after[0][mask].mean(axis=0)
    assert now.max() < 0.5 * was.max(), (
        f"the object's pixels read {now.round(1).tolist()} after a black map, against {was.round(1).tolist()} before: "
        f"the map is not what the frame samples"
    )
    assert _moved_share(after, before, 0) > 0.5 * mask.sum() / mask.size, (
        "a map that turns the object black must move the object's own pixels"
    )
