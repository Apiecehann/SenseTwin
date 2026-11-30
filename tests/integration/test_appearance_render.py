"""The appearance on a real scene: the rig the tracer holds, and the frames it draws with it.

`hardware/sensors/appearance.py` writes the arrays the Warp ray tracer shades with, and there are four claims in that
module's docstring and `docs/04-hardware` §9 that only a rendered frame can settle. This file settles them, on the
shipped play scene, at **two environments** because one of them is about what one environment's lamp does to another's:

* **the renderer lights the scene from its own light.** Read back before anything is written, the context holds one
  directional light pointing from ``(-1, 1, -1)`` — the one ``create_default_light`` makes — while the scene's own
  ``DomeLightCfg`` (grey 0.75 at intensity 1500) reaches no frame at all;
* **a rig that holds that direction draws the same frame.** So the feature is a *variation*: turning it on and stating
  nothing new is a no-op down to the scene's own render-to-render floor;
* **a lamp lights the table it stands over and not its neighbour's**, which is what makes a spot writable once per
  environment — and the whole reason a spot is per environment is that the tracer's light array is scene-wide;
* **paint is per (shape, world)** where light cannot be, and **a texture map has nowhere to land on this scene**: the
  shapes this mode paints are ``BOX`` prims, the tracer samples a texture only on a ``PLANE`` or a mesh with UVs, and a
  checkerboard assigned to every shape of the scene therefore moves nothing. The reference cup's meshes — the case where
  a texture *could* have landed — are measured in ``tests/integration/test_appearance_mesh_cup.py``.

Every threshold is stated against the **render-to-render floor** measured in the same fixture, because an idle arm still
settles and two identical renders are not byte-identical (measured: 0.7 of 255 on the mean absolute difference, against
12-20 for a lamp). The scene is built once for the whole file — one live simulation per process is a rule of this stack
— and both tests skip themselves without CUDA or the robot asset.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.appearance import (  # noqa: E402
    PaintState,
    read_light_rig,
    shape_rows,
    write_light_rig,
    write_paint,
)
from hardware.sensors.camera import CAMERA_KIND, frame_rgb  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.appearance import (  # noqa: E402
    AppearanceCfg,
    LightCfg,
    LightDrawCfg,
    LightingCfg,
    PaintCfg,
    paint_targets,
    sample_lighting,
)
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

pytestmark = pytest.mark.slow

NUM_ENVS = 2
"""Two environments, 2.5 m apart. One cannot show what one environment's lamp does to another's frame."""

VIEW = "scene"
"""The fixed camera: it frames the table, so a lamp and a painted cup are what its centre pixel is."""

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

LAMP = (0.5, 0.0, 1.6)
"""The lamp's place in an environment's own frame [m]: 1.6 m over the middle of that table."""

RENDERER_LIGHT = (-0.57735026, 0.57735026, -0.57735026)
"""The renderer's own light direction, as ``create_default_light`` writes it [-]: down, back and away."""

FLOOR_LIMIT = 2.0
"""The most two identical scenes may differ by, on the mean absolute difference of 255.

Measured at **0.7** on an idle scene. It is not zero because the arm is still settling under its servo: physics runs
between the two renders, so a handful of pixels move. Anything below this is the instrument, not the scene.
"""

CHANGE_FLOOR = 8.0
"""The least a real change to the lighting or the paint moves the frame by, of 255. Measured: 12-20."""


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    status, _ = verify_asset(get_spec("franka_panda"))
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set franka_panda is {status.value}; run: python -m assets fetch franka_panda")


@pytest.fixture(scope="module")
def scene():
    """Builds the play scene once at two environments, and hands over the environment and its tracer state.

    Closed on teardown, and that is load-bearing rather than tidy: this stack keeps one live simulation per process, so
    a module that leaves its environment open makes every later scene build fail on a prim that already exists.

    Yields:
        The environment, the tracer state its cameras render through, and the scene camera's sensor.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(sensors=_sensors())
    if cfg.sensors.entry(VIEW) is None:
        pytest.skip("the task config did not carry the scene view")
    InstanceCfg(num_envs=NUM_ENVS).apply(cfg)
    env = MoveCupEnv(cfg)
    _step(env)
    yield env, env._appearance, env.scene[f"camera_{VIEW}"]
    env.close()


def _step(env, count: int = 4) -> None:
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


def _centre(frame: np.ndarray, world: int) -> np.ndarray:
    """Returns the centre pixel of one world's frame."""
    return frame[world, frame.shape[1] // 2, frame.shape[2] // 2]


def _origins(env) -> list[list[float]]:
    """Returns the world position of each environment [m], as the writer takes them."""
    return [[float(value) for value in row] for row in env.scene.env_origins.tolist()]


def test_the_renderer_lights_the_scene_from_one_light_of_its_own(scene) -> None:
    """The kit's ``DomeLightCfg`` reaches no frame: the Warp tracer makes its own single directional light.

    Nothing in this stack imports a light from the USD stage — the renderer calls Newton's ``create_default_light``
    because ``NewtonWarpRendererCfg.create_default_light`` is true — so what a rig *replaces* is read here rather than
    assumed, and the scene's own light is asserted to be a different statement entirely (a grey dome at intensity 1500,
    against a tracer light that carries no colour and no intensity at all).
    """
    env, appearance, _sensor = scene
    rig = read_light_rig(appearance)
    assert len(rig) == 1, f"the renderer's own light is one light, and the context holds {len(rig)}"
    assert rig[0].kind == "directional" and rig[0].active is True
    assert np.asarray(rig[0].direction) == pytest.approx(RENDERER_LIGHT, abs=1e-6)
    assert np.asarray(rig[0].position) == pytest.approx((0.0, 0.0, 0.0))

    declared = env.cfg.scene.light.spawn
    assert tuple(declared.color) == (0.75, 0.75, 0.75) and declared.intensity == 1500.0, (
        "the scene declares a grey dome light, which is the statement the frames above do not show"
    )


def test_a_rig_that_holds_the_renderers_own_direction_draws_the_same_frame(scene) -> None:
    """The feature is a variation and not a second scene: stating nothing new changes nothing.

    This is the property that keeps every measurement taken before this feature comparable with the ones after it: the
    default rig's key light, drawn with a zero cone and its lamp dark, is the renderer's own light — and the frame it
    draws is the frame the renderer drew, to within the render-to-render floor.
    """
    env, appearance, sensor = scene
    floor = _difference(_frames(env, sensor), _frames(env, sensor), 0)
    assert floor < FLOOR_LIMIT, f"two identical renders differ by {floor:.3f} of 255, so this scene cannot be measured"

    mine = _frames(env, sensor)
    cfg = LightingCfg(enabled=True, lights={"key": LightCfg(kind="directional")})
    # A held direction and a lamp that never comes on: the whole rig as `LightingCfg` declares it.
    write_light_rig(appearance, sample_lighting(cfg, worlds=[0, 1]), origins=_origins(env))
    held = _frames(env, sensor)
    for world in range(NUM_ENVS):
        assert _difference(held, mine, world) < FLOOR_LIMIT, (
            f"the default rig moved world {world}'s frame by {_difference(held, mine, world):.3f} of 255"
        )


def test_a_lamp_lights_its_own_table_and_leaves_the_neighbours_alone(scene) -> None:
    """A spot is written once per environment, and the cone and the falloff are what keep it to its own table.

    Two environments 2.5 m apart, one lamp 1.6 m over each table: both frames change, because each is lit by the lamp it
    stands under. Then only environment 0's lamp is left in place — and environment 0's frame is the one it was, while
    environment 1's goes back to the lamp-less one. That is the measurement that makes ``LightState.world`` a field: the
    tracer's light array is scene-wide, so a *position* is the only way a light can belong to one environment.
    """
    env, appearance, sensor = scene
    origins = _origins(env)
    # One held directional light and one lamp per environment: the key is stated with a zero cone, so the only thing
    # that differs between the three writes below is where the lamps are — the renderer's own light, as a rig.
    key_only = LightingCfg(enabled=True, lights={"key": LightCfg(kind="directional")})
    key = sample_lighting(key_only, worlds=[0, 1])
    lamp = LightCfg(kind="spot", direction=(0.0, 0.0, -1.0), position=LAMP, draw=LightDrawCfg(aim="centre"))
    rig = LightingCfg(enabled=True, lights={"key": LightCfg(kind="directional"), "lamp": lamp})

    write_light_rig(appearance, key, origins=origins)
    without = _frames(env, sensor)
    write_light_rig(appearance, sample_lighting(rig, worlds=[0, 1]), origins=origins)
    with_both = _frames(env, sensor)
    for world in range(NUM_ENVS):
        moved = _difference(with_both, without, world)
        assert moved > CHANGE_FLOOR, f"world {world}'s frame moved {moved:.3f} of 255 under its own lamp"

    write_light_rig(appearance, sample_lighting(rig, worlds=[0]), origins=origins)
    own_lamp_only = _frames(env, sensor)
    assert _difference(own_lamp_only, with_both, 0) < FLOOR_LIMIT, (
        "environment 0's frame changed when its own lamp did not"
    )
    assert _difference(own_lamp_only, with_both, 1) > CHANGE_FLOOR, (
        "environment 1's frame did not change when its lamp was removed, so its neighbour's lamp is lighting it"
    )
    assert _difference(own_lamp_only, without, 1) < FLOOR_LIMIT, "environment 1 is not back to its lamp-less frame"

    # The lit pixel is the object's own albedo under the lamp: brighter than under the key light alone. **It no longer
    # clips**, and both numbers moved with the Newton move — 142 against a clipped 240 or more on the Newton this branch
    # started from. `docs/04-hardware` section 9 states the pair and the mechanism the declared Newton adds: a visual
    # mesh arrives with per-vertex normals, and the tracer shades a hit with their interpolation.
    lit = _centre(with_both, 0)
    unlit = _centre(without, 0)
    assert int(unlit[0]) == pytest.approx(142, abs=20) and unlit[0] > unlit[1] > unlit[2], (
        f"the key-lit cup's centre pixel reads {unlit.tolist()}, which is not the paint under one light"
    )
    assert int(lit.max()) >= int(unlit.max()) + 40, (
        f"the lamp-lit cup reads {lit.tolist()} where the key alone reads {unlit.tolist()}: a second light is added, "
        f"and it is not expected to clip on the declared Newton"
    )


def test_paint_reaches_the_environment_it_was_written_for(scene) -> None:
    """A colour row belongs to a (shape, world) pair, so paint varies between environments where light cannot.

    The play scene's target cup is blue and the scene camera's centre ray lands on it, so the centre pixel *is* the
    painted object: set it to magenta in environment 0 alone and that environment's centre pixel is magenta while its
    neighbour's frame is untouched. The *frame-wide* difference is small — the cup is a few percent of a scene view — so
    the assertion is on the pixel the paint is under and on the share of pixels that moved, not on the frame's mean.
    """
    env, appearance, sensor = scene
    rows = shape_rows(appearance)
    authored = [PaintState(index=row.index, colour=row.colour) for row in rows]
    cups = [row for row in rows if "Cup_blue" in row.label]
    assert {row.world for row in cups} == {0, 1}, f"the play scene's blue cup is one shape per environment: {cups}"

    write_light_rig(appearance, sample_lighting(LightingCfg(enabled=True), worlds=[0, 1]), origins=_origins(env))
    plain = _frames(env, sensor)
    write_paint(appearance, [PaintState(index=row.index, colour=(1.0, 0.0, 1.0)) for row in cups if row.world == 0])
    painted = _frames(env, sensor)

    centre = _centre(painted, 0)
    red, green, blue = (int(channel) for channel in centre)
    assert green < 40 and red > 100 and blue > 100 and abs(red - blue) < 20, (
        f"the painted cup reads {centre.tolist()}, which is not magenta under this scene's light"
    )
    moved = float((np.abs(painted[0].astype(int) - plain[0].astype(int)).max(axis=-1) > 32).mean())
    assert moved > 0.0, "the paint changed no pixel of the environment it was written for"
    neighbour = int(np.abs(_centre(painted, 1).astype(int) - _centre(plain, 1).astype(int)).max())
    assert neighbour < 40, f"environment 1's centre pixel moved by {neighbour} of 255 when its neighbour was painted"

    # Put the authored colours back, so a later test in this file measures the scene it was built with.
    write_paint(appearance, authored)


def test_a_texture_map_is_sampled_only_where_a_mesh_carries_uvs(scene) -> None:
    """The paint is an albedo because nothing binds a map, and every shape this scene paints is a ``BOX``.

    Structurally, every shape this mode paints — the cups and the table — is a ``BOX`` primitive, and the tracer's
    texture branch takes a ``PLANE`` and a ``MESH`` with per-vertex UVs. That is still why ``docs/04-hardware`` §9 states
    the limit and ``hardware/sensors/appearance.py`` writes colours rather than ids.

    **What is no longer true is that the assign is inert.** End to end, Newton's own checkerboard
    (``assign_checkerboard_material_to_all_shapes``, which assigns texture id 0 to *every* shape of the model and turns
    ``enable_textures`` on) used to move the frame by less than the render-to-render floor, because no mesh in this scene
    carried UVs; the declared Newton's importer loads them for a **visual mesh**, so the robot's own meshes sample the
    checkerboard. Measured: **10.87** of 255 against a floor of **0.00**. What this scene *paints* is untouched by that —
    a ``BOX`` is not sampled either way — and that is the half the structural assertion above is for.
    """
    from newton import GeoType

    env, appearance, sensor = scene
    model = appearance.model
    types = model.shape_type.numpy()
    rows = [row for row in shape_rows(appearance) if "Cup_" in row.label or "Table" in row.label]
    assert rows, "the scene carries no cup or table shape to look at"
    for row in rows:
        assert GeoType(int(types[row.index])) is GeoType.BOX, (
            f"{row.label} is a {GeoType(int(types[row.index])).name}, and a texture is sampled on a PLANE or a MESH"
        )

    floor = _difference(_frames(env, sensor), _frames(env, sensor), 0)
    before = _frames(env, sensor)
    newton_sensor = sensor._render_data.newton_sensor
    newton_sensor.utils.assign_checkerboard_material_to_all_shapes(resolution=64, checker_size=8)
    assert appearance.config.enable_textures is True
    after = _frames(env, sensor)
    for world in range(NUM_ENVS):
        moved = _difference(after, before, world)
        assert moved > max(CHANGE_FLOOR, 3.0 * floor), (
            f"the checkerboard moved world {world}'s frame by {moved:.3f} of 255 against a floor of {floor:.3f}: the "
            f"scene's visual meshes carry UVs now, so a map assigned to them is drawn"
        )


def test_the_environments_own_draw_is_what_reaches_the_tracer(scene) -> None:
    """The wiring, end to end: a stated config, the reset's draw, and the arrays the tracer then holds.

    The reset path is driven directly rather than through a second scene build — the same call `_reset_idx` makes — so
    what is checked is that a *config* becomes a rig and a painted row: the rig's length follows from the spot being one
    entry per environment, and a paint entry's rows are the environment's own.
    """
    env, appearance, _sensor = scene
    cfg = AppearanceCfg(
        lighting=LightingCfg(
            enabled=True,
            mode="wave",
            lights={
                "key": LightCfg(kind="directional", draw=LightDrawCfg(direction_deg=20.0)),
                "lamp": LightCfg(
                    kind="spot",
                    position=LAMP,
                    direction=(0.0, 0.0, -1.0),
                    draw=LightDrawCfg(position=(0.1, 0.1, 0.1), aim="centre", chance=1.0),
                ),
            },
        ),
        paint={"Cup_": PaintCfg(hue_deg=120.0)},
    )
    cfg.verify()

    env._appearance_cfg = cfg
    env._paint_targets = paint_targets(cfg, shape_rows(appearance))
    env._lighting_drawn = False
    before = appearance.model.shape_color.numpy().copy()
    torch.manual_seed(4)
    env._draw_appearance(torch.arange(NUM_ENVS, dtype=torch.int64, device=env.device))

    rig = read_light_rig(appearance)
    assert len(rig) == 1 + NUM_ENVS, f"the key is one light and the lamp is one per environment, and there are {len(rig)}"
    assert [entry.kind for entry in rig] == ["directional"] + ["spot"] * NUM_ENVS
    assert all(entry.active for entry in rig)

    after = appearance.model.shape_color.numpy()
    changed = {row.index for row in shape_rows(appearance) if tuple(after[row.index]) != tuple(before[row.index])}
    wanted = {
        row.index
        for row in shape_rows(appearance)
        if "Cup_" in row.label
    }
    assert changed and changed <= wanted, f"the draw wrote rows it was not asked to paint: {sorted(changed - wanted)}"
    assert len(changed) == len(wanted), "some cup row was not painted"
    assert env._lighting_drawn is True
    # And a `wave` rig is not re-drawn by a reset that does not cover the wave's leader.
    env._draw_appearance(torch.tensor([1], dtype=torch.int64, device=env.device))
    assert len(read_light_rig(appearance)) == 1 + NUM_ENVS


def _stated_variant(env, appearance, *, paint_ranges: bool = True) -> AppearanceCfg:
    """States a config with something to draw, and points the environment at it the way a reset would.

    The ranges are non-zero on purpose: an inert entry draws nothing and consumes no randomness, so a test about *what
    a draw produces* has to state a range for it to produce anything.
    """
    cfg = AppearanceCfg(
        lighting=LightingCfg(
            enabled=True,
            lights={
                "key": LightCfg(kind="directional", draw=LightDrawCfg(direction_deg=20.0)),
                "lamp": LightCfg(
                    kind="spot",
                    position=LAMP,
                    direction=(0.0, 0.0, -1.0),
                    draw=LightDrawCfg(position=(0.1, 0.1, 0.1), aim="centre", chance=1.0),
                ),
            },
        ),
        paint={"Cup_": PaintCfg(hue_deg=120.0)} if paint_ranges else {},
    )
    cfg.verify()
    env._appearance_cfg = cfg
    env._paint_targets = paint_targets(cfg, shape_rows(appearance))
    env._lighting_drawn = False
    return cfg


def _colours(appearance) -> np.ndarray:
    """Returns the tracer's colour rows, which is what a paint draw writes."""
    return appearance.model.shape_color.numpy().copy()


def _rig(appearance) -> tuple[tuple[object, ...], ...]:
    """Returns the tracer's light rig as plain tuples, so two rigs can be compared as values."""
    return tuple(
        (entry.name, entry.kind, bool(entry.active), tuple(entry.position), tuple(entry.direction))
        for entry in read_light_rig(appearance)
    )


def test_a_drawn_variant_is_a_function_of_the_stream_it_is_given(scene) -> None:
    """What a replay rests on: the same stream draws the same look, and another stream draws another.

    The reset chain draws from the global stream the runner seeds per trial; a *replay* has no trial and no reset, so
    it states its own stream. This is the test that says stating one is enough to reproduce a variant exactly.
    """
    env, appearance, _sensor = scene
    _stated_variant(env, appearance)

    env.draw_appearance(worlds=range(NUM_ENVS), generator=torch.Generator().manual_seed(11))
    first = _colours(appearance)
    env.draw_appearance(worlds=range(NUM_ENVS), generator=torch.Generator().manual_seed(11))
    np.testing.assert_array_equal(first, _colours(appearance))

    env.draw_appearance(worlds=range(NUM_ENVS), generator=torch.Generator().manual_seed(12))
    other = _colours(appearance)
    assert not np.array_equal(first, other), "two streams drew the same paint, so the draw is not a function of one"


def test_a_draw_covers_the_worlds_it_is_given_and_leaves_the_others(scene) -> None:
    """A shape's colour row is per (shape, world), so a variant can be drawn for one world at a time."""
    env, appearance, _sensor = scene
    _stated_variant(env, appearance)
    env.draw_appearance(worlds=[0], generator=torch.Generator().manual_seed(3))
    after_first = _colours(appearance)
    env.draw_appearance(worlds=[1], generator=torch.Generator().manual_seed(4))
    after_second = _colours(appearance)

    moved = {row.index for row in shape_rows(appearance) if tuple(after_first[row.index]) != tuple(after_second[row.index])}
    assert moved, "a draw for the second world changed nothing"
    assert {row.world for row in shape_rows(appearance) if row.index in moved} == {1}


def test_the_rig_is_redrawn_only_when_it_is_asked_for(scene) -> None:
    """The rig is scene-wide, so redrawing it is a decision about the flight and not a side effect of a paint draw."""
    env, appearance, _sensor = scene
    _stated_variant(env, appearance)
    env.draw_appearance(worlds=[0], generator=torch.Generator().manual_seed(5), redraw_lighting=True)
    held = _rig(appearance)
    assert len(held) == 1 + NUM_ENVS

    env.draw_appearance(worlds=[0], generator=torch.Generator().manual_seed(6))
    assert _rig(appearance) == held, "a draw that did not ask for the rig rewrote the scene's lighting"

    env.draw_appearance(worlds=[0], generator=torch.Generator().manual_seed(6), redraw_lighting=True)
    assert _rig(appearance) != held, "a stated rig draw left the lighting as it was"


def test_a_world_the_scene_does_not_have_is_refused(scene) -> None:
    """A write to a row that does not exist would land in another environment's paint rather than nowhere."""
    env, appearance, _sensor = scene
    _stated_variant(env, appearance)
    with pytest.raises(ValueError, match="are not among this scene's"):
        env.draw_appearance(worlds=[NUM_ENVS], generator=torch.Generator().manual_seed(7))
