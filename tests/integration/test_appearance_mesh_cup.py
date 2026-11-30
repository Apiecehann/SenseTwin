"""The reference cup is a mesh, and what decides whether a map is drawn is whether one is bound.

`cup_spawn_mode="usd"` is the one mode in which the objects this task paints are **meshes** rather than primitives: the
thing `assets.registry.cup_rigid_usd_path` wraps, spawned as a rigid body. That matters to the appearance tier, because a
mesh is a shape the Warp tracer *does* sample a texture on — so this is the case in which a texture map could have been
drawn, and `docs/04-hardware` §9 states what decides it. This file is that statement's measurement, and it is here rather
than in `tests/integration/test_appearance_render.py` because this stack keeps one live simulation per process: a second
scene needs a second module.

Read off the built scene at two environments, the reference cup arrives as **six** shapes per environment — three
collision meshes and three visual meshes — and **every one of them carries neither UVs nor a texture** (`uvs is None`,
`texture is None`). What the declared Newton changed is the rest of the scene: its USD importer loads UVs and per-vertex
normals for a visual mesh, so the **robot's** meshes carry both, where the Newton this branch started from loaded neither.
`texture_data` still holds **0** entries and every `shape_texture_ids` is still **-1**; `mesh_data` is no longer empty,
and **44** shapes reference it.

So the map is no longer inert. Newton's checkerboard, assigned to every shape, sets texture id **0** on all of them and
the frame the tracer draws from the state the assign was made in **moves** — measured, **10.75** of 255 in world 0,
against **0.00** for two drawings of one state. The cup's own **colour** does arrive as well, and a paint draw on it is
the colour a frame of that environment draws: **0.42 %** to **0.63 %** of one world's pixels move by more than 32. A
texture on this scene is therefore held back by nothing *binding* one, which the test below measures, and no longer by
the coordinates being absent.

Every pair of frames this file compares is **two drawings of one physics state** (`_redraw`). A camera is due once per
environment step, so two reads with no step between them are one buffer under two names — while a pair one step apart
carries whatever the physics did over that step, which here is not small: an arm that is still moving takes **0.55 %** of
a frame's pixels past 32 of 255, the size of the signal this file looks for. Drawing the state again is what leaves a
difference between the two frames the appearance write's own.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.appearance import PaintState, shape_rows, write_paint  # noqa: E402
from hardware.sensors.camera import CAMERA_KIND, frame_rgb  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

pytestmark = pytest.mark.slow

NUM_ENVS = 2
"""Two environments, because a paint row belongs to one (shape, world) and the neighbour is the control."""

VIEW = "scene"
"""The fixed camera: it frames the table, so the cups are what its pixels are."""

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
"""Steps taken before any frame is read [steps].

It poses the scene — the arm holding the action it is given, the cups on the table — and every number here was measured
at that pose. It is **not** what makes two frames comparable: `_redraw` is, by drawing one state twice.
"""

FLOOR_LIMIT = 2.0
"""The most two drawings of one physics state may differ by, on the mean absolute difference of 255. Measured at 0.0."""

CHANGE_SHARE = 0.0001
"""The least a real change to the appearance moves a frame by, as a share of its pixels over 32 of 255 [-].

Measured, both drawn from one state: a paint on all six of one environment's cup rows moves **0.42 %** to **0.63 %** of
it (547 to 825 pixels of the 480 x 270 view, the spread being how much of the cup that run's pose shows), where drawing
the state again moves **0.0 %**. The bound is a forty-second of the smallest paint rather than 0.0, so that one pixel of
renderer noise is not a failed measurement. A checkerboard on every shape is no longer the *floor* case it used to be:
the declared Newton loads UVs for a visual mesh, so the same assign now moves the frame by tens of units of 255 — see
``test_a_texture_on_every_shape_lands_on_the_meshes_that_carry_uvs``.
"""

BOX_POINTS = 8
"""The vertices of the box the shipped ``cup_spawn_mode="cube"`` spawns, against the reference mesh's hundreds."""

GREY = 0.4614
"""The sRGB-encoded neutral 18 % grey an unbound shape falls back to (``deps.visual``): a cup must not read as this."""


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and both asset sets the usd cup needs are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    for name in ("franka_panda", "cups"):
        spec = get_spec(name)
        status, _ = verify_asset(spec)
        if status is not CacheStatus.COMPLETE:
            pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


@pytest.fixture(scope="module")
def scene():
    """Builds the play scene on the reference cup, settles it, and hands over the environment and tracer state.

    Closed on teardown, which is load-bearing rather than tidy: one live simulation per process means a module that
    leaves its environment open makes the next scene build fail on a prim that already exists.

    Yields:
        The environment and the tracer state its cameras render through.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(cup_spawn_mode="usd", sensors=_sensors())
    assert cfg.cup_spawn_mode == "usd", "this file is about the reference cup and only means anything on it"
    if cfg.sensors.entry("scene") is None:
        pytest.skip("the task config did not carry the scene view")
    InstanceCfg(num_envs=NUM_ENVS).apply(cfg)
    env = MoveCupEnv(cfg)
    _step(env, SETTLE_STEPS)
    yield env, env._appearance
    env.close()


def _step(env, count: int = 1) -> None:
    """Steps the environment, so the next frame read is a frame of the physics just stepped."""
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, -1] = 1.0
    for _ in range(count):
        env.step(action)


def _redraw(sensor) -> np.ndarray:
    """Returns the state the scene is already in, drawn again, as ``(n, h, w, 3)`` integers.

    A camera renders only where the scene has moved on since the last read, which is what makes a read of a *stepped*
    camera a drawing (`hardware.sensors.camera.CAMERA_UPDATE_PERIOD` states no period of the kind's own), so two reads with
    no step between them are one buffer under two names: a pair of them would compare a picture with itself and prove
    nothing. Advancing the camera's own clock by its period makes it due at the state it is already in, and the frame
    counter is checked afterwards — a read that drew no frame is a stale buffer, and every claim in this file is about the
    difference between two drawings.

    Raises:
        AssertionError: If the read drew no frame, so the pair being compared is one picture twice.
    """
    counter = sensor.frame.torch
    drawn_before = int(counter[0])
    sensor.update(float(sensor.cfg.update_period))
    frame = frame_rgb(sensor)
    drawn_after = int(counter[0])
    assert drawn_after > drawn_before, (
        f"reading camera {VIEW!r} drew no frame ({drawn_before} -> {drawn_after}), so it handed back the buffer it "
        f"already had and this pair would be one frame measured twice"
    )
    array = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
    return array.astype(np.int16)


def _difference(first: np.ndarray, second: np.ndarray, world: int) -> float:
    """Returns the mean absolute difference of one world's frame, of 255."""
    return float(np.abs(first[world] - second[world]).mean())


def _moved_share(first: np.ndarray, second: np.ndarray, world: int) -> float:
    """Returns the share of one world's pixels that changed by more than 32 of 255 [-]."""
    return float((np.abs(first[world].astype(int) - second[world].astype(int)).max(axis=-1) > 32).mean())


def _centre(frame: np.ndarray, world: int) -> np.ndarray:
    """Returns the centre pixel of one world's frame."""
    return frame[world, frame.shape[1] // 2, frame.shape[2] // 2]


def _cup_rows(appearance):
    """Returns every shape row whose label is a cup's, which on this asset is a mesh per (cup, mesh role)."""
    return [row for row in shape_rows(appearance) if "Cup_" in row.label]


def test_the_reference_cup_arrives_as_meshes_and_not_boxes(scene) -> None:
    """The one mode in which the painted objects are a kind the tracer samples a texture on at all.

    The shipped default is ``cup_spawn_mode="cube"``, where a cup is a ``BOX`` — a shape the tracer's texture branch
    never reaches, so a texture cannot be drawn on it for a reason that has nothing to do with the asset. On the
    reference cup that reason is gone: every cup shape is a ``MESH``, and the mesh is the asset's own (hundreds of
    vertices, against the eight-point box), while the table stays the kit's ``BOX``.
    """
    from newton import GeoType, Mesh

    _env, appearance = scene
    model = appearance.model
    types = model.shape_type.numpy()
    rows = _cup_rows(appearance)
    assert rows, "the reference cup mode produced no cup shape to look at"
    for row in rows:
        assert GeoType(int(types[row.index])) is GeoType.MESH, (
            f"{row.label} is a {GeoType(int(types[row.index])).name}; this file is about the mesh case"
        )

    sources = model.shape_source
    points = sorted(len(sources[row.index].vertices) for row in rows if isinstance(sources[row.index], Mesh))
    assert len(points) == len(rows), (
        f"a cup shape is not a mesh source: {[type(sources[r.index]).__name__ for r in rows]}"
    )
    assert points[-1] >= 500 and points[0] > BOX_POINTS, (
        f"the cup's meshes hold {points} points; a box holds {BOX_POINTS} and this asset is not one"
    )

    table = [row for row in shape_rows(appearance) if "Table" in row.label]
    assert table and all(GeoType(int(types[row.index])) is GeoType.BOX for row in table), (
        "the table is the kit's box and this file says nothing about it"
    )


def test_no_cup_carries_uvs_or_a_texture_and_no_shape_binds_a_map(scene) -> None:
    """Why a texture has nowhere to land on a cup: not the shape *kind*, but a map that nothing binds.

    The tracer samples ``texture_data``/``shape_texture_ids`` for a mesh and bails on an empty UV set, so the question is
    what the built model holds. **The declared Newton changed half of that answer**: its USD importer loads UVs and
    per-vertex normals for a visual mesh, so the *robot's* meshes carry both and the context's ``mesh_data`` is no
    longer empty where the Newton this branch started from built it as a zero-length array. The other half did not
    change, and it is the half that matters here: ``texture_data`` is an empty array, every ``shape_texture_ids`` is
    ``-1``, and the cups — whose sources the task itself builds — carry neither a UV set nor a texture. A texture is
    held back on this scene by nothing *binding* one, and by nothing else.
    """
    from newton import Mesh

    _env, appearance = scene
    model = appearance.model
    context = appearance.context

    rows = _cup_rows(appearance)
    for row in rows:
        source = model.shape_source[row.index]
        assert isinstance(source, Mesh), f"{row.label} is not a mesh source"
        assert getattr(source, "uvs", None) is None, f"{row.label} has UVs, so this scene is not the one §9 describes"
        assert not getattr(source, "texture", None), f"{row.label} names a texture: {getattr(source, 'texture', None)!r}"

    texture_ids = context.shape_texture_ids.numpy()
    assert context.texture_data is not None and context.texture_data.shape[0] == 0, (
        f"the context holds {context.texture_data.shape[0]} textures, so something did arrive"
    )
    assert set(texture_ids.tolist()) == {-1}, f"shape_texture_ids holds {sorted(set(texture_ids.tolist()))}"

    # The half that moved, asserted rather than tolerated: a scene with a robot in it has mesh data now, and the shape
    # that samples a map is whichever of those a draw binds one to.
    assert context.mesh_data is not None and context.mesh_data.shape[0] > 0, (
        "the declared Newton loads UVs and normals for a visual mesh, so a scene with a robot in it has mesh data"
    )
    mesh_ids = context.shape_mesh_data_ids.numpy()
    assert set(mesh_ids.tolist()) != {-1}, (
        "no shape references the mesh data, so a map bound to a mesh would still have nowhere to be sampled"
    )


def test_a_texture_on_every_shape_lands_on_the_meshes_that_carry_uvs(scene) -> None:
    """End to end, on the mesh: the map is assigned to every shape and the frame moves where a mesh can sample it.

    Newton's own checkerboard is the strongest available probe, because it does not depend on this project authoring
    anything: it assigns texture id **0** to *every* shape of the model, so a shape that can sample a map has one. The
    two frames are then drawn from **one physics state**, so the assign is the only thing that differs between them.

    **The answer inverted with the Newton move, and this test is where that is measured.** The Newton this branch started
    from loaded no UVs for a visual mesh, so the assign was inert and the two frames were the same frame; the declared
    one loads them, so the checkerboard lands — measured, world 0's frame moves by **10.75** of 255 where two drawings of
    one state differ by **0.00**. What decides whether a map is *drawn* on this scene is therefore no longer the shape
    kind but whether one is bound, which the test above measures for the scene's own draws.
    """
    env, appearance = scene
    sensor = env.scene[f"camera_{VIEW}"]

    # The instrument: two drawings of one state, which have to be the same frame for any difference to mean anything.
    first, second = _redraw(sensor), _redraw(sensor)
    floor = max(_difference(first, second, world) for world in range(NUM_ENVS))
    assert floor < FLOOR_LIMIT, (
        f"two drawings of one state differ by {floor:.3f} of 255, so this scene cannot be measured by drawing it"
    )

    before = _redraw(sensor)
    newton_sensor = sensor._render_data.newton_sensor
    newton_sensor.utils.assign_checkerboard_material_to_all_shapes(resolution=64, checker_size=8)
    assert appearance.config.enable_textures is True, (
        "the tracer samples no map with texturing off, so the assign would be inert for the wrong reason"
    )
    assert set(appearance.context.shape_texture_ids.numpy().tolist()) == {0}, (
        "the checkerboard assigned no texture id, so there would be nothing to sample however the frame moved"
    )
    after = _redraw(sensor)
    for world in range(NUM_ENVS):
        moved = _difference(after, before, world)
        assert moved > 3.0 * FLOOR_LIMIT, (
            f"the checkerboard moved world {world}'s frame by {moved:.4f} of 255 where two drawings of that same frame "
            f"differ by {floor:.4f}: the scene's meshes carry UVs, so a map assigned to them is drawn"
        )


def test_the_cups_own_colour_reaches_the_tracer_and_the_paint_moves_its_frame(scene) -> None:
    """The channel that does exist on a mesh cup: its albedo, which is what the paint draw rewrites.

    Three claims in one frame. The reference asset's colour arrives by itself — the cups' rows are yellows, greens and
    blues rather than the neutral grey an unbound shape falls back to — so a paint draw has a colour to be drawn
    *about*. A paint written onto world 0's six cup rows is then the colour that world draws: its centre pixel, which is
    the blue cup, reads **magenta** afterwards where it read a deep blue before. And world 1, whose rows nobody wrote, is
    unchanged — paint is a row per (shape, *world*), which is what makes it the varying channel here.

    Both frames are drawn from **one physics state** (`_redraw`), so what the pair holds is the paint and nothing
    else: the neighbour's centre pixel is *not* allowed to move because of the arm, and the share this test calls the
    fixture's sensitivity is the paint's own.
    """
    env, appearance = scene
    model = appearance.model
    sensor = env.scene[f"camera_{VIEW}"]

    rows = _cup_rows(appearance)
    yellow = [row for row in rows if "Cup_yellow" in row.label]
    blue = [row for row in rows if "Cup_blue" in row.label]
    assert yellow and blue, f"no yellow or blue cup row in {[row.label for row in rows]}"
    for row in rows:
        high, low = max(row.colour), min(row.colour)
        assert high - low > 0.4, (
            f"{row.label} reads {tuple(round(c, 3) for c in row.colour)}, which is nearly grey: the asset's colour did "
            f"not reach the tracer, so a paint draw would have nothing to be drawn about"
        )
        assert tuple(row.colour) != pytest.approx((GREY, GREY, GREY), abs=0.02), (
            f"{row.label} reads the unbound-shape grey rather than the cup's colour"
        )
    for row in yellow:
        assert row.colour[0] > row.colour[2], f"{row.label} is not the yellow cup's own colour"
    for row in blue:
        assert row.colour[2] > row.colour[0], f"{row.label} is not the blue cup's own colour"

    authored = [PaintState(index=row.index, colour=row.colour) for row in shape_rows(appearance)]
    mine = [row for row in rows if row.world == 0]
    assert mine and {row.world for row in rows} == {0, 1}, "a cup row belongs to one environment"

    plain = _redraw(sensor)
    write_paint(appearance, [PaintState(index=row.index, colour=(1.0, 0.0, 1.0)) for row in mine])
    painted = _redraw(sensor)

    after = model.shape_color.numpy()
    for row in mine:
        assert tuple(after[row.index]) == pytest.approx((1.0, 0.0, 1.0)), f"{row.label} did not take the paint"
    for row in rows:
        if row.world == 1:
            assert tuple(after[row.index]) == row.colour, f"{row.label} is another environment's row and moved"

    # Measured: world 0's centre pixel goes (0, 13, 49) -> (48, 0, 52), i.e. no green and red and blue together.
    red, green, blue_channel = (int(channel) for channel in _centre(painted, 0))
    assert green < 10 and red > 25 and blue_channel > 25 and abs(red - blue_channel) < 20, (
        f"the painted cup reads {_centre(painted, 0).tolist()}, which is not magenta under this scene's light"
    )
    assert _moved_share(painted, plain, 0) > 2.0 * CHANGE_SHARE, (
        f"the paint moved {_moved_share(painted, plain, 0) * 100:.4f}% of world 0's pixels, so this fixture cannot see "
        f"a change on this cup"
    )
    neighbour = int(np.abs(_centre(painted, 1).astype(int) - _centre(plain, 1).astype(int)).max())
    assert neighbour < 8, f"environment 1's centre pixel moved by {neighbour} of 255 when its neighbour was painted"

    # Put the authored colours back, so a later test in this file measures the scene it was built with.
    write_paint(appearance, authored)
