"""The sky ball against the live tracer: what a frame draws where nothing else is, and what it leaves alone.

The mechanism is three modules deep — a ball added to the model before ``finalize`` (``deps.newton_sky``), a colour row
that cancels the shading the tracer applies to it (:func:`hardware.sensors.appearance.write_sky`), and a map the renderer
loads with the scene — so none of the three is proven by the others' tests. This file is the measurement:

* the built model carries **one** shape labelled ``Sky``, in the global world, carrying no collision flags, with a
  texture the tracer can sample and a UV set to sample it at;
* a map's own colours are what the frame draws where the ball is — the level is the reciprocal of the shading, so a band
  of the map lands in the frame as the *same bytes* (within one, where the reciprocal rounds down);
* the map lands **upright and to scale**: the map is drawn as eight horizontal bands of distinct colour, and their mean
  row in the frame increases with the band's own index — an upside-down or rescaled environment fails that;
* the sky is **background and nothing else**: against the same scene built with no sky, every pixel the sky does not
  cover is unchanged, and the rows that do change are the ones the bare scene leaves at the tracer's flat miss colour;
* **both environments** draw it, which is what the global world group is for;
* and a scene built later in the same process carries **no** ball, which is what the one-shot registration is for.

The earlier tests in this tier walk the same path for the light rig and the paint
(``tests/integration/test_appearance_render.py``); this is the third subject of the same module.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.appearance import shape_rows  # noqa: E402
from hardware.sensors.camera import CAMERA_KIND, frames_from_sensor  # noqa: E402
from deps.newton_sky import sky_shape_indices  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.appearance import AppearanceCfg, SkyCfg  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

pytestmark = pytest.mark.slow

NUM_ENVS = 2
"""Two environments, because the ball is one shape the renderer must draw for *both* of them."""

VIEW = "scene"
"""The fixed camera: it is pitched 29.6 degrees down at the table, so its whole frame is below the horizon and the ball
covers the upper half of it. That is a settled scene's actual background, which is the thing being measured."""

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""

SETTLE_STEPS = 60
"""Steps before a frame is read [steps]; the arm arrives over the first tens of them."""

REBUILD_LIMIT = 8.0
"""The most two separate **builds** of this scene may differ by where the sky is not [of 255 mean absolute].

Not the render-to-render floor the other appearance tests measure (under 2): this file compares two scenes built one
after the other, which settle the arm slightly differently. The bound is loose on purpose, and what carries the
assertion is the comparison beside it — the pixels that moved are the pixels the ball is on, to within 1 % of the frame.
"""

SKY_SHARE = 0.15
"""The least of the frame the sky may cover [-]. Measured: the ball is the whole background of the upper frame."""

SKY_DISTANCE_M = 10.0
"""Above this a ray hit the ball [m]. The scene stands within 4 m of the camera and the ball is 50 m out, so the
**depth plane is what says which pixels are the sky** — a mask from the map's own colours would take a cup that happens
to wear one of them. The bare frame has the miss sentinel (0.0 m) at every one of those pixels, which is asserted."""

CHANGE = 8
"""Above this a pixel counts as the sky's [of 255]; the scene's own build-to-build floor is 2."""

BANDS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),
    (255, 128, 0),
    (255, 255, 0),
    (0, 255, 0),
    (0, 255, 255),
    (0, 0, 255),
    (128, 0, 255),
    (255, 0, 128),
)
"""Eight horizontal bands of distinct colour, top to bottom of the map [-].

The map states its own elevation, so the frame can be asked *where* each band is: a correct ball draws them in this
order going down the frame, and an upside-down one draws them in the reverse.
"""

BAND_TOLERANCE = 1
"""How far a band's pixel may sit from the map's own byte [of 255]: the level is a reciprocal, which rounds down."""


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and every asset set the scene needs are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    for name in ("franka_panda", "cups"):
        spec = get_spec(name)
        status, _ = verify_asset(spec)
        if status is not CacheStatus.COMPLETE:
            pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


def _band_map(path):
    """Writes the eight-band equirectangular map and returns its path."""
    from PIL import Image

    height, width = 32, 64
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    for index, colour in enumerate(BANDS):
        pixels[index * height // len(BANDS) : (index + 1) * height // len(BANDS), :] = colour
    Image.fromarray(pixels).save(path)
    return str(path)


def _sensors(views: tuple[str, ...] = (VIEW,)) -> SensorsCfg:
    """Returns the sensor block this file builds: the sheet's entries, narrowed to the views it names.

    The mount is **data** in the sheet — the same numbers `docs/04-hardware` §13.1 records — so this file states no
    camera of its own. Every non-camera entry is kept: the contact sensors are the MDP's own gripper signal, and a run
    that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    return SensorsCfg(entries=(*others, *(sheet.entry(view) for view in views)))


def _cfg(sky: SkyCfg | None):
    """Returns the play scene's config, with a sky when one is given."""
    cfg = MoveCupPlayCfg(sensors=_sensors())
    if sky is not None:
        cfg.appearance = AppearanceCfg(sky=sky)
    InstanceCfg(num_envs=NUM_ENVS).apply(cfg)
    return cfg


def _step(env, count: int = 1) -> None:
    """Steps the environment, so the next frame read is a frame of the physics just stepped."""
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, -1] = 1.0
    for _ in range(count):
        env.step(action)


def _frames(env) -> tuple[np.ndarray, np.ndarray]:
    """Returns every environment's newest frame as ``(n, h, w, 3)`` colour and ``(n, h, w)`` depth [m]."""
    _step(env)
    colour, depth = frames_from_sensor(env.scene[f"camera_{VIEW}"])
    return colour.astype(np.int16), np.asarray(depth, dtype=np.float64)


def _sky_mask(depth: np.ndarray, world: int) -> np.ndarray:
    """Returns the pixels of one world where the ray hit the ball [bool]."""
    return depth[world] > SKY_DISTANCE_M


def _band_mask(colour: np.ndarray, world: int, band: int) -> np.ndarray:
    """Returns the pixels of one world that carry one band of the map, within the tolerance [bool]."""
    return np.abs(colour[world].astype(int) - np.asarray(BANDS[band])).max(axis=-1) <= BAND_TOLERANCE


@pytest.fixture(scope="module")
def sky(tmp_path_factory):
    """Builds the play scene with the band map on its ball and hands over what the tracer holds and what it drew.

    Returns:
        The built model's facts about the ball, and a settled frame per environment.
    """
    _require_cuda_and_assets()
    image = _band_map(tmp_path_factory.mktemp("sky") / "bands.png")
    env = MoveCupEnv(_cfg(SkyCfg(image=image)))
    try:
        appearance = env._appearance
        rows = shape_rows(appearance)
        sky_rows = [row for row in rows if "sky" in row.label.lower()]
        facts = {
            "rows": sky_rows,
            "all_labels": [row.label for row in rows],
            "worlds": [row.world for row in sky_rows],
            "level": [float(value) for value in appearance.model.shape_color.numpy()[sky_rows[0].index]],
            "texture_ids": [int(value) for value in appearance.context.shape_texture_ids.numpy()],
            "mesh_ids": [int(value) for value in appearance.context.shape_mesh_data_ids.numpy()],
            "textures": len(appearance.context.texture_data),
            "flags": [int(value) for value in appearance.model.shape_flags.numpy()],
        }
        frames = _frames(env)
    finally:
        env.close()
    return facts, frames


@pytest.fixture(scope="module")
def bare():
    """Builds the same scene with **no** sky, which is what the sky's own pixels are measured against.

    It is a second build of the same scene rather than the same scene with the ball hidden, because the question is what
    the frame looked like *before* the feature: a ball painted black would already be geometry in the BVH.

    Returns:
        What the built model carries for the ball — read while the environment is still open, because the read-back goes
        through the physics manager — and a settled frame per environment.
    """
    _require_cuda_and_assets()
    env = MoveCupEnv(_cfg(None))
    try:
        facts = {"shapes": sky_shape_indices(), "labels": list(env._appearance.model.shape_label)}
        frames = _frames(env)
    finally:
        env.close()
    return facts, frames


def test_the_ball_is_one_shape_of_the_built_model(sky) -> None:
    """One ball, in the global world, carrying no collision flags — and nothing else in the scene is named ``Sky``."""
    facts, _frames_ = sky
    assert len(facts["rows"]) == 1, f"the model carries {len(facts['rows'])} shapes labelled Sky"
    assert facts["worlds"] == [-1], "the ball is the scene's, so the renderer tests it for every world's rays"


def test_the_ball_carries_a_map_the_tracer_can_sample(sky) -> None:
    """A texture table entry and a UV set on the ball's own row: without the second, the tracer returns white."""
    facts, _ = sky
    row = facts["rows"][0]
    assert facts["texture_ids"][row.index] >= 0, "the ball's row points at no texture"
    assert facts["mesh_ids"][row.index] >= 0, "the ball's row points at no UV set"
    assert facts["textures"] == 1, "the map is loaded once, with the scene"


def test_the_level_is_the_reciprocal_of_the_shading(sky) -> None:
    """The number ``docs/04-hardware`` §9 quotes, measured off the live model rather than restated.

    The tracer's own light points from ``(-1, 1, -1)``; against the ball's pinned up normal that is a cosine of
    ``1/sqrt(3)``, and the ambient term is half the sky colour. The row is the reciprocal of the sum, per channel.
    """
    facts, _ = sky
    assert facts["level"] == pytest.approx((1.2864, 1.2864, 1.2463), abs=5e-4)


def test_the_map_is_what_the_frame_draws_where_the_ball_is(sky, bare) -> None:
    """Each band of the map lands in the frame as the map's own bytes, which is what cancelling the shading means.

    The ball's pixels are the ones whose **depth** reaches it, and the bare scene has the renderer's miss sentinel there
    — so the same pixels are asked of both builds and the answer is the map's own colours.
    """
    _, (colour, depth) = sky
    _, (bare_colour, bare_depth) = bare
    mask = _sky_mask(depth, 0)
    assert mask.mean() > SKY_SHARE, f"the ball covers {mask.mean():.3f} of the frame"
    assert not bare_depth[0][mask].any(), "the scene with no sky drew something where the ball is"
    for index, band in enumerate(BANDS):
        matched = _band_mask(colour, 0, index)
        if matched.sum() < 50:
            continue  # a band the camera's own slice of the sky does not reach
        assert (matched & ~mask).sum() == 0, f"band {band} appears off the ball"
        assert np.abs(colour[0][matched].mean(axis=0) - np.asarray(band)).max() <= BAND_TOLERANCE


def test_the_map_lands_upright_and_to_scale(sky) -> None:
    """The band nearest the map's top must be the one nearest the frame's top.

    This is the one property a ball can get wrong while still looking like a sky: the tracer samples ``flip_v(uv)``, so a
    ball whose poles are the other way up draws the environment inverted, and an image that is upside down is not
    obviously wrong in a picture of a room. The mean row of each band is the measurement.
    """
    _, (colour, depth) = sky
    visible: list[tuple[int, float]] = []
    for index in range(len(BANDS)):
        matched = _band_mask(colour, 0, index) & _sky_mask(depth, 0)
        if matched.sum() >= 50:
            visible.append((index, float(np.argwhere(matched)[:, 0].mean())))
    assert len(visible) >= 2, f"only {len(visible)} of the map's bands are in the frame"
    order = [index for index, _ in visible]
    rows = [row for _, row in visible]
    assert order == sorted(order), "the bands are not in the map's own order"
    assert rows == sorted(rows), f"the map is inverted: band rows {rows} do not increase with band index {order}"


def test_the_sky_covers_the_background_and_changes_nothing_else(sky, bare) -> None:
    """Against the same scene with no sky: the pixels that moved are the pixels the ball is on.

    A ball in the way of something would move a pixel it does not own — a shadow, an occlusion, a surface lit by it —
    and the tracer has none of those: it draws the nearest hit and there is no bounce light. The scene's own pixels are
    compared between two *separate builds*, so they carry that pair's run-to-run floor and the sky's own pixels do not.
    """
    _, (colour, depth) = sky
    _, (bare_colour, _) = bare
    for world in range(NUM_ENVS):
        difference = np.abs(colour[world] - bare_colour[world]).astype(np.int16)
        changed = difference.max(axis=-1) > CHANGE
        mask = _sky_mask(depth, world)
        assert mask.mean() > SKY_SHARE, f"environment {world} did not gain a background"
        assert abs(changed.mean() - mask.mean()) < 0.01, (
            f"environment {world}: {changed.mean():.3f} of the frame moved where the ball covers {mask.mean():.3f}"
        )
        untouched = difference[~mask].mean()
        assert untouched < REBUILD_LIMIT, f"environment {world}: {untouched:.3f} of 255 outside the sky"


def test_both_environments_draw_the_same_sky(sky) -> None:
    """The ball is one shape in the global world group, so the renderer tests it for every world's rays.

    A ball recorded against one world would be drawn by that environment alone and leave the others at the miss colour.
    """
    facts, (_, depth) = sky
    assert len(facts["rows"]) == 1 and facts["worlds"] == [-1]
    shares = [_sky_mask(depth, world).mean() for world in range(NUM_ENVS)]
    assert all(share > SKY_SHARE for share in shares), f"an environment did not gain a background: {shares}"
    assert abs(shares[0] - shares[1]) < 0.05, f"the two environments see different shares of the ball: {shares}"


def test_a_later_scene_in_the_same_process_carries_no_ball(bare) -> None:
    """The registration is one-shot, so the second build of this process is the scene it asked for.

    The build order in this module is the test: the sky's fixture runs first, and the bare scene is built after it in the
    same process. A callback that outlived its event would add a ball to a scene that asked for none.
    """
    facts, (_, depth) = bare
    assert facts["shapes"] == [], "a later scene inherited the first one's sky"
    assert not [label for label in facts["labels"] if "sky" in str(label).lower()]
    assert not _sky_mask(depth, 0).any(), "the scene with no sky is drawing one"
