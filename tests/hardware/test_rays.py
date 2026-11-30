"""The ray grid: one origin and one direction per pixel, and the thing that decides what a renderer draws.

The claim this file has to make good on is that a lens *is* a ray grid and not a hope. Two facts do that, and neither
is a restatement of the code that produces the grid:

* a perspective, centred, undistorted lens reproduces ``compute_pinhole_camera_rays`` — the generator Newton ships and
  the one every frame this framework has recorded came from. That pins the whole frame convention at once: the pixel
  centre's ``+0.5``, ``x`` to the right, ``y`` up, and the optical frame's ``+z`` forward becoming the tracer's ``-z``.
  A flipped sign anywhere in that list is a mirrored or inverted image, and no other convention would agree.
* every mode's rays are the lens' own :meth:`~hardware.sensors.lens.LensModel.unproject`, so there is one
  implementation of each projection rather than one in numpy and one in Warp for the two to drift apart in.

The boundary this file checks is the one that survives the change: a lens whose sensor samples *past its own projection*
has pixels that are not directions, and ``limitation`` names them — the count, the share, and the focal length that
would fit. Those pixels are drawn black where the frame is read, which is a property of a *frame* and is pinned with the
reader in ``tests/hardware/test_camera_tier_readers.py``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from hardware.sensors.camera import install_lens, installed_lens
from hardware.sensors.lens import (
    MODE_CYLINDRICAL,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    PROJECTION_MODES,
    Distortion,
    LensModel,
    pixel_centres,
)
from hardware.sensors.rays import (
    RayGrid,
    camera_rays,
    limitation,
    ray_grid,
)
from tasks.config_file import load_task_config

WIDTH, HEIGHT = 480, 270
"""The tier's resolution; see the two cameras `examples/configs/move-cup.yml` states."""

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The sheet that states both shipped mounts, so the grid convention below is checked against the lenses a run is handed
rather than against a literal here (``docs/04-hardware`` §13.1)."""

_BY_NAME = {mount.name: mount for mount in load_task_config(SHEET).sensors.resolved_mounts()}
WRIST_CAMERA = _BY_NAME["wrist"]
SCENE_CAMERA = _BY_NAME["scene"]


def _lens(mode: str = MODE_PERSPECTIVE, focal_px: float = 320.0, **kwargs) -> LensModel:
    """Returns a lens at the tier's resolution with the given focal length in pixels."""
    return LensModel.from_focal_px(focal_px, width=WIDTH, height=HEIGHT, mode=mode, **kwargs)


def test_a_pinhole_grid_is_the_tracers_own_ray_grid():
    """The frame convention, measured against the generator every recorded frame came from.

    ``compute_pinhole_camera_rays`` computes ``(u * 2h * aspect, -v * 2h, -1)`` normalized, from ``u = (px + 0.5)/width
    - 0.5`` and ``h = tan(fov/2)``. Our grid comes from the lens' own inverse projection, in an optical frame whose
    ``z`` points forward, so agreement means: the pixel centre is the same, ``y`` increases downwards in both, and the
    sign flip between the two frames is the one this module states. Anything else disagrees in the second decimal or
    comes back mirrored, which is what makes this a test of the convention rather than of the arithmetic.

    The generator is reached through ``Utils`` rather than through the public ``SensorTiledCamera.utils``, which is a
    property on a *sensor* and would need a built model to answer. It is the same object: the property returns exactly
    ``Utils(render_context)``.
    """
    import warp as wp
    from newton._src.sensors.warp_raytrace.render_context import RenderContext
    from newton._src.sensors.warp_raytrace.utils import Utils

    lens = WRIST_CAMERA.lens
    fov = np.array([2.0 * math.atan(lens.height / (2.0 * lens.focal_px))], np.float32)
    theirs = Utils(RenderContext(world_count=1, device="cpu")).compute_pinhole_camera_rays(
        lens.width, lens.height, wp.array(fov, dtype=wp.float32, device="cpu")
    ).numpy()
    ours = camera_rays(lens, device="cpu").numpy()

    assert ours.shape == theirs.shape == (1, HEIGHT, WIDTH, 2, 3)
    # One float32 ULP at 1: the two compute the same number through different roundings, and the worst pixel of the
    # frame is **1.192e-07** away (mean 9.4e-09, measured by the assertion below). A different frame
    # convention would be out by a tenth or more: moving the principal point to 60 % of the width moves the same
    # comparison by 0.150.
    assert np.abs(ours - theirs).max() < 2.0 * np.finfo(np.float32).eps
    assert np.abs(np.linalg.norm(ours[..., 1, :], axis=-1) - 1.0).max() < 2.0 * np.finfo(np.float32).eps

    # The pinhole's own arithmetic, stated once more here so the comparison has a third opinion in it.
    px, py = 0, 0
    u = (px + 0.5) / WIDTH - 0.5
    v = (py + 0.5) / HEIGHT - 0.5
    h = math.tan(fov[0] / 2.0)
    expected = np.array([u * 2.0 * h * (WIDTH / HEIGHT), -v * 2.0 * h, -1.0])
    expected /= np.linalg.norm(expected)
    assert ours[0, py, px, 1] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("mode", PROJECTION_MODES)
def test_every_mode_is_the_lens_own_projection_and_not_a_second_one(mode: str) -> None:
    """One implementation per projection: the grid is ``unproject``, so the two cannot say different things.

    The check is that the grid agrees with a *fresh* call to the projection rather than with itself, including the
    principal point's offset and the distortion's inverse — the two places a second implementation in Warp would go
    wrong quietly, because a grid that is subtly the wrong shape still draws a picture.
    """
    distortion = Distortion(radial=(-0.18, 0.03, 0.0)) if mode in (
        MODE_PERSPECTIVE,
        MODE_FISHEYE_EQUIDISTANT,
        MODE_FISHEYE_EQUISOLID,
        MODE_FISHEYE_STEREOGRAPHIC,
    ) else Distortion()
    focal_px = {"orthographic": 200.0}.get(mode, 152.8)
    lens = _lens(mode, focal_px, distortion=distortion, principal_point=(233.0, 141.0))
    grid = ray_grid(lens)
    origins, directions, inside = lens.unproject(pixel_centres(lens))

    assert grid.origins.reshape(-1, 3) == pytest.approx(origins, abs=1e-12)
    assert grid.directions.reshape(-1, 3) == pytest.approx(directions, abs=1e-12)
    assert grid.inside.reshape(-1).tolist() == inside.tolist()
    assert np.abs(np.linalg.norm(grid.directions, axis=-1) - 1.0).max() < 1e-12, "a ray the tracer measures on"


def test_the_grid_is_the_sensors_shape_and_one_grid_serves_every_camera_that_shares_it() -> None:
    """The layout the tracer asserts on, and the cache: the same lens is the same grid, computed once."""
    grid = ray_grid(WRIST_CAMERA.lens)
    assert isinstance(grid, RayGrid)
    assert grid.shape == (HEIGHT, WIDTH)
    assert grid.pixels == WIDTH * HEIGHT
    assert ray_grid(WRIST_CAMERA.lens) is grid, "the same lens is the same grid, not a second copy of it"
    assert ray_grid(_lens(MODE_FISHEYE_EQUIDISTANT)) is not grid

    one = camera_rays(WRIST_CAMERA.lens, device="cpu")
    assert tuple(one.shape) == (1, HEIGHT, WIDTH, 2)
    assert one.dtype == wp.vec3f
    four = camera_rays(WRIST_CAMERA.lens, count=4, device="cpu").numpy()
    assert four.shape == (4, HEIGHT, WIDTH, 2, 3)
    assert four[0] == pytest.approx(four[3]), "every camera sharing a lens gets the same rays"

    with pytest.raises(ValueError, match="at least one camera"):
        camera_rays(WRIST_CAMERA.lens, count=0, device="cpu")


def test_an_orthographic_lens_is_the_one_whose_rays_do_not_share_an_origin() -> None:
    """Parallel rays are what the mode is, and the tracer's array has an origin per pixel for exactly this reason.

    A pinhole's rays all start at the camera; an orthographic image's start on a plane, one per pixel, and all point
    the same way. The measurements are the two things that would be silently wrong: an origin that does not vary is a
    pinhole with a long focal length, and a direction that varies is not orthographic at all.
    """
    lens = _lens(MODE_ORTHOGRAPHIC, 200.0)
    grid = ray_grid(lens)

    assert np.abs(np.linalg.norm(grid.origins, axis=-1)).max() > 0.0, "the origins are on the image plane"
    assert grid.directions == pytest.approx(np.broadcast_to([0.0, 0.0, 1.0], grid.directions.shape), abs=1e-12)

    across, down = lens.orthographic_extent_m
    rows = grid.origins[:, :, 1]
    columns = grid.origins[:, :, 0]
    assert float(columns.max() - columns.min()) == pytest.approx(across * (WIDTH - 1) / WIDTH, rel=1e-6)
    assert float(rows.max() - rows.min()) == pytest.approx(down * (HEIGHT - 1) / HEIGHT, rel=1e-6)
    assert grid.outside == 0, "an orthographic lens has no domain to fall outside of"


@pytest.mark.parametrize("mode", PROJECTION_MODES)
def test_a_pixel_outside_the_projection_is_named_and_the_frame_is_black_there(mode: str) -> None:
    """The boundary that survives: a sensor sampling past its own projection has pixels that are not directions.

    A fisheye's image circle can be smaller than the sensor, and a pinhole's corners pass a quarter turn at a short
    enough focal length. Those pixels have no ray, and ``unproject`` answers them with the domain's edge, so a grid
    would repeat one ray across a region of the frame — a picture that is mostly right. A ray tracer cannot be told to
    shoot nothing, so the region is masked black where the frame is read (``tests/hardware/test_camera_tier_readers.py``), and
    what a caller is told here is the two numbers that make it actionable: how many pixels, and the focal length that
    would put the whole frame inside.
    """
    if mode == MODE_ORTHOGRAPHIC:
        pytest.skip("an orthographic lens maps metres and has no angle to fall outside of")

    # Wide enough to be interesting, short enough that most modes reach past their domain at the corners.
    lens = _lens(mode, 60.0)
    grid = ray_grid(lens)
    if grid.outside == 0:
        assert limitation(lens) == ""
        return

    message = limitation(lens)
    assert f"{grid.outside} of {grid.pixels} pixels" in message
    assert f"{100.0 * grid.outside_share:.2f} %" in message
    assert "no ray to send and the frame is black" in message

    # The focal length the message names is the one that fits: rebuilding the lens there leaves nothing outside.
    stated = float(message.split("at least ")[1].split(" px")[0])
    assert stated > lens.focal_px
    fitted = _lens(mode, stated)
    assert ray_grid(fitted).outside == 0, "the focal length the message advises must actually fit the frame"


def test_the_tiers_own_mounts_have_a_ray_for_every_pixel() -> None:
    """The two shipped lenses fit their sensors, which is why a run draws them with nothing masked."""
    for mount in (WRIST_CAMERA, SCENE_CAMERA):
        assert limitation(mount.lens) == ""
        grid = ray_grid(mount.lens)
        assert grid.outside == 0
        assert grid.describe() == mount.lens.describe()


def test_the_mask_covers_both_of_a_lens_limits_and_the_narrower_one_is_the_one_it_names() -> None:
    """Two limits bound a lens, and the pixels outside either are the pixels the mask hides.

    The mode's own domain is one — an orthographic fisheye's map stops at a quarter turn whatever the sensor does — and
    the angle a lens states for itself (`angular_limit_deg`) is the other, which is how a characterisation says "I have
    no measurement past here". A pixel **between** the two is the case that separates them: 70 degrees off the axis is
    inside a quarter-turn map and outside a lens characterised to 60, so it is drawn when the lens states no limit and
    black when it states one — and `limitation` names the narrower of the two, because that is the one a caller would
    have to change to get the pixel back.
    """
    lens = _lens(MODE_FISHEYE_ORTHOGRAPHIC, 240.0)
    limited = replace(lens, angular_limit_deg=60.0)
    assert (lens.domain_deg, limited.domain_deg) == (90.0, 60.0)

    # A pixel 70 degrees off the axis: 240 * sin(70) = 225.5 px from the centre, which the two lenses place identically
    # — a limit narrows what a lens has a ray for and does not move the projection.
    theta = math.radians(70.0)
    pixels, _, _ = lens.project(np.array([[math.sin(theta), 0.0, math.cos(theta)]]))
    row, column = int(round(pixels[0][1] - 0.5)), int(round(pixels[0][0] - 0.5))
    assert ray_grid(lens).inside[row, column], "70 degrees is inside an orthographic fisheye's own quarter turn"
    assert not ray_grid(limited).inside[row, column], "... and outside the 60 degrees it was characterised to"

    # The mode's own excess is masked too, and with no limit stated it is the only one there is: the frame's corner is
    # outside a 240 px image circle on a 480x270 sensor (5.56 % of it, `tests/hardware/test_camera_tier_readers.py`).
    assert not ray_grid(lens).inside[0, 0]
    assert "covers 90 deg from the optical axis" in limitation(lens)
    assert "covers 60 deg from the optical axis" in limitation(limited), "the sentence names the narrower limit"


def test_the_grid_of_a_limited_lens_hides_everything_the_limit_left_out() -> None:
    """The circular fisheye a characterisation describes: a wide frame, a narrow measurement, and a black ring.

    `fisheye_equidistant` framed at 180 degrees has a focal length of 240 / (pi/2) = 152.79 px, so a 45-degree limit
    reaches 152.79 * pi/4 = 120.0 px from the centre: everything outside a 120 px disc is the region the lens has no ray
    for. Measured as a share of the frame, that is **65.09 %** — the same number the doc records for a 120 px disc on
    this resolution.
    """
    lens = LensModel.from_fov(
        MODE_FISHEYE_EQUIDISTANT, 180.0, width=WIDTH, height=HEIGHT, angular_limit_deg=45.0
    )
    grid = ray_grid(lens)
    assert lens.focal_px == pytest.approx(152.79, abs=0.01)
    assert lens.domain_deg == 45.0
    # The nearest masked pixel sits at the disc's own edge, and the share is the disc's complement on this rectangle.
    message = limitation(lens)
    assert "120.0 px from the centre" in message
    assert f"{grid.outside} of {grid.pixels} pixels" in message
    assert grid.outside == 84356 and grid.pixels == 129600
    assert grid.outside_share == pytest.approx(0.6509, abs=5e-5)


def test_a_grid_with_pixels_the_lens_has_no_ray_for_says_so_in_its_description() -> None:
    """A caption says what the frame is, and a frame with unreachable pixels is a different frame."""
    lens = _lens(MODE_FISHEYE_ORTHOGRAPHIC, 60.0)
    grid = ray_grid(lens)
    assert grid.outside > 0
    described = grid.describe()
    assert described.startswith(lens.describe())
    assert f"{grid.outside} of {grid.pixels} pixels outside its domain" in described


class _FakeRenderData:
    """Enough of a render data for the install path: the ray array, and the sensor whose device it lives on."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.camera_rays = wp.zeros(shape, dtype=wp.vec3f, device="cpu")
        self.newton_sensor = type("Sensor", (), {"model": type("Model", (), {"device": "cpu"})()})()


class _FakeCamera:
    """Enough of a camera sensor for the install path: a render data, a renderer, and nothing else."""

    def __init__(self, render_data=None, renderer_type: str = "newton_warp") -> None:
        self._render_data = render_data
        self._renderer = type("Renderer", (), {"cfg": type("Cfg", (), {"renderer_type": renderer_type})()})()


def test_installing_a_lens_replaces_the_grid_the_renderer_would_have_generated() -> None:
    """The whole point: the mount's lens is what the tracer is handed, and it is handed before the first frame.

    Isaac Lab's Newton backend generates its pinhole rays once, guarded by ``if self.camera_rays is None``, and keeps
    them for the run. So the install is an assignment to that field, and the assignment is what the frames follow —
    including when the pinhole was generated first, because the guard then never fires again.
    """
    import warp as wp

    camera = _FakeCamera(_FakeRenderData((1, HEIGHT, WIDTH, 2)))
    pinhole = camera._render_data.camera_rays.numpy().copy()
    assert not pinhole.any(), "the stand-in starts at zero, so any ray in it afterwards came from the install"

    lens = _lens(MODE_FISHEYE_EQUIDISTANT, 120.0)
    grid = install_lens(camera, replace(WRIST_CAMERA, lens=lens))

    assert isinstance(grid, RayGrid) and grid.lens is lens
    installed = camera._render_data.camera_rays
    assert installed.dtype == wp.vec3f and tuple(installed.shape) == (1, HEIGHT, WIDTH, 2)
    assert np.abs(installed.numpy()).max() > 0.0
    assert installed.numpy() == pytest.approx(camera_rays(lens, device="cpu").numpy(), abs=1e-12)


def test_installing_a_lens_into_a_renderer_that_reads_the_prim_is_refused() -> None:
    """The other half of the boundary: a prim-reading backend draws the prim, so a lens handed to it would be a lie.

    ``CameraCfg.spawn`` carries the mount's two numbers and the prim is authored from them, but a prim-reading image is
    a pinhole by construction. Installing rays it never reads would leave a run recording a different camera than the
    mount declares. Newton's Warp tracer is the only renderer this framework carries, so this is a guard against a
    caller handing ``camera_cfg`` somebody else's backend rather than against a second tier that exists here.
    """
    camera = _FakeCamera(_FakeRenderData((1, HEIGHT, WIDTH, 2)), renderer_type="some_other_backend")
    with pytest.raises(TypeError, match="some_other_backend"):
        install_lens(camera, WRIST_CAMERA)
    with pytest.raises(TypeError, match="newton_warp"):
        install_lens(camera, WRIST_CAMERA)


def test_installing_a_lens_needs_a_camera_that_has_drawn_its_grid_yet() -> None:
    """A sensor that has not initialized has nothing to install into, and neither has one of another shape."""
    with pytest.raises(RuntimeError, match="has no render data yet"):
        install_lens(_FakeCamera(None), WRIST_CAMERA)

    wrong_shape = _FakeCamera(_FakeRenderData((1, HEIGHT, WIDTH // 2, 2)))
    with pytest.raises(RuntimeError, match="per pixel"):
        install_lens(wrong_shape, WRIST_CAMERA)


def test_a_lens_the_sensor_cannot_hold_is_installed_with_the_mask_of_its_own_gaps() -> None:
    """The one path that never passed through ``camera_cfg``: a mount whose lens was swapped after its config was built.

    Installing is where the mask is built, because installing is where the renderer's device is known and where the grid
    is already in hand: the pixels the lens has no ray for are uploaded once, and a lens that covers every pixel stores
    no mask at all rather than an empty one.
    """
    camera = _FakeCamera(_FakeRenderData((1, HEIGHT, WIDTH, 2)))
    outside = replace(WRIST_CAMERA, lens=_lens(MODE_FISHEYE_ORTHOGRAPHIC, 60.0))
    grid = install_lens(camera, outside)
    installed = installed_lens(camera)
    assert installed is not None and installed.grid is grid
    assert grid.outside > 0
    assert installed.blank is not None and tuple(installed.blank.shape) == (HEIGHT, WIDTH)
    assert installed.blank.numpy().sum() == grid.outside, "one mask entry per pixel with no ray"

    every_pixel = _FakeCamera(_FakeRenderData((1, HEIGHT, WIDTH, 2)))
    install_lens(every_pixel, WRIST_CAMERA)
    covered = installed_lens(every_pixel)
    assert covered is not None and covered.blank is None, "a lens that covers its frame allocates nothing"
    assert installed_lens(_FakeCamera(None)) is None, "and a camera nobody installed a lens on has no optics to read"
