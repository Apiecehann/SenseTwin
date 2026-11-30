"""The camera render on a real scene: a frame, in the right place, of the right thing.

`tools/diag_camera.py` is the instrument a person runs; this is the same instrument held to a pass/fail in CI, on the
task's own scene, because there are three ways a camera "works" and only one of them is shown by a picture:

* **it can draw nothing** -- every ray misses and the frame is the renderer's clear colour, exactly and everywhere.
  That is the frame this project recorded once and read as "the renderer is broken", and it is a *correctly placed*
  camera looking at an empty BVH.
* **it can be in the wrong frame** -- the prim is authored with the mount's transform, but a camera spawned beside the
  robot rather than under the hand sits at the environment origin, and a camera whose pose is read once at
  initialization stops following the arm the moment it moves.
* **it can be right** -- and then the depth at the centre of the frame is a distance the mount's own geometry predicts
  without the renderer's help.

The scene is built once for the whole file, because a Newton scene is ~15 s and one live simulation per process is a
rule of this stack rather than a preference. Both tests are marked `slow` and skip themselves without CUDA or assets.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.camera import CAMERA_KIND, frame_rgb  # noqa: E402
from hardware.sensors.kinds import ROLE_OBSERVE  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from runtime.record import blocks_for_groups  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402
from tools.diag_camera import (  # noqa: E402
    POSE_TOLERANCE_MRAD,
    POSE_TOLERANCE_MM,
    _failures,
    _frames,
    measure,
)

pytestmark = pytest.mark.slow

_VIEWS: tuple[str, ...] = ("wrist", "scene")
"""The measured pair, in panel order: the two views the shipped sheet states (`docs/04-hardware` §13.1).

The first name is the leftmost panel of a recording and the first axis of the observation group, so the order is a
statement rather than a detail of how the sheet happens to be written.
"""

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""


def _sensors(views: tuple[str, ...], *, observe: tuple[str, ...] = ()) -> SensorsCfg:
    """Returns the sensor block this file builds: the sheet's entries, at the roles this run gives them.

    The mount is **data** in the sheet — the same numbers ``docs/04-hardware`` §13.1 records — so this file states no
    camera of its own. The sheet gives neither camera a **role**, and the observation group is derived from the entries
    whose role is ``observe``, so a view this run wants in the MDP states it here. Every non-camera entry is kept: the
    contact sensors are the MDP's own gripper signal, and a run that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    cameras = tuple(
        replace(sheet.entry(view), role=ROLE_OBSERVE) if view in observe else sheet.entry(view) for view in views
    )
    return SensorsCfg(entries=(*others, *cameras))


CLEAR_COLOUR: int = 238
"""The renderer's clear colour, as a byte: 0.9333 after the observation's ``1/255`` scale.

What a frame is made of when no ray hits anything, and therefore the value a *blank* view is full of
(`tools.diag_camera` measures the share of it as ``background_share``).
"""


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    status, _ = verify_asset(get_spec("franka_panda"))
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set franka_panda is {status.value}; run: python -m assets fetch franka_panda")


@pytest.fixture(scope="module")
def scene():
    """Builds the play scene once with both cameras, and holds the arm still at its measured pose.

    Closed on teardown, and that is load-bearing rather than tidy: this stack keeps **one live simulation per
    process**, so a module that leaves its environment open makes every later scene build fail on a prim that already
    exists.

    Yields:
        The environment, the robot articulation, its body names, and the mounts this run resolved.
    """
    _require_cuda_and_assets()
    # Both cameras *observed* as well as declared, so the one scene build also exercises the MDP side of the camera: the
    # group is built by the task config from these same entries, and a run that observes a view is the case that has to
    # work, not the one that can be assumed. Through the constructor rather than by assignment, because the observation
    # group is derived from the entries' roles when the config is built.
    cfg = MoveCupPlayCfg(sensors=_sensors(_VIEWS, observe=_VIEWS))
    if any(cfg.sensors.entry(view) is None for view in _VIEWS):
        pytest.skip("the task config did not carry both camera views")
    InstanceCfg(num_envs=1).apply(cfg)
    env = MoveCupEnv(cfg)
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, -1] = 1.0
    env.step(action)
    mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
    yield env, env.scene["robot"], list(env.scene["robot"].data.body_names), mounts
    env.close()


def test_every_declared_view_renders_the_scene_its_mount_describes(scene) -> None:
    """The whole predicate, on the live scene: a non-flat frame, placed where the mount says, of a real distance."""
    env, robot, body_names, mounts = scene
    measured = {
        name: measure(name, env.scene[f"camera_{name}"], env, robot, body_names, mounts[name]) for name in _VIEWS
    }
    assert _failures(measured, {name: entry["position_error_mm"] for name, entry in measured.items()}) == []
    for name, entry in measured.items():
        assert entry["data_types"] == ["depth", "rgb", "rgba"], f"{name} produced {entry['data_types']}"
        # Not the constant frame: a scene has many colours and some of them are not the clear colour.
        assert entry["distinct_colours"] > 8, f"{name}: {entry['distinct_colours']} colours"
        assert entry["background_share"] < 1.0, f"{name}: every pixel is the clear colour"
        # The one number the mount fixes in advance: the wrist camera looks at the arm's own workspace from ~28 cm,
        # the scene camera at the table from ~1.9 m. Both are lengths inside the room, not a sentinel.
        assert 0.05 < entry["centre_depth_m"] < 3.0, f"{name}: centre depth {entry['centre_depth_m']}"
        # Depth is ray distance, so the nearest surface in the wrist view is closer than the table under it.
        assert entry["depth_min_m"] < entry["depth_max_m"] or entry["hit_share"] == 0.0


def test_the_wrist_centre_ray_lands_where_the_mounts_geometry_says(scene) -> None:
    """The wrist camera looks down its own approach axis, so the centre pixel's distance is fixed by the mount.

    The camera sits 50 mm behind the finger midpoint — which is 58.4 mm down the hand's axis — so the ray leaves the
    hand along the axis the jaws close on, between them, and lands on whatever is under the tool. Measured on the two
    arms the task can run: **0.3444 m** on upstream's 80/4 arm, and **0.5733 m** on the stiff arm the task ships
    (`tasks.cfg.robot_high_pd`), which holds the ready pose **113 mm higher** and with **16 degrees less sag** — the
    hand's approach axis is 42 degrees off vertical there against 26 on the sagging arm — so the same ray lands further
    out along the table. The bound covers both and still excludes a camera at the environment origin, whose centre ray
    would leave the room.

    Downstream of this number: the frames a collection records, and therefore what a policy is shown (docs/04-hardware
    §4).
    """
    env, robot, body_names, mounts = scene
    entry = measure("wrist", env.scene["camera_wrist"], env, robot, body_names, mounts["wrist"])
    assert entry["position_error_mm"] < POSE_TOLERANCE_MM
    assert entry["orientation_error_mrad"] < POSE_TOLERANCE_MRAD
    assert 0.05 <= entry["centre_depth_m"] <= 0.65, (
        f"the centre of the wrist view is {entry['centre_depth_m']:.4f} m away, which is not a distance under the hand"
    )


def test_the_scene_camera_sees_the_table_at_the_distance_its_mount_implies(scene) -> None:
    """A second, independent geometry check on the other mount: the aim point is on the table 1.9-2.1 m away.

    The scene camera is 1.96 m from the workspace centre and looks 29.59 degrees down at it, so the centre ray crosses
    the table plane about 2.07 m out; a camera at the wrong pose, or a depth image in different units, lands elsewhere.
    """
    env, robot, body_names, mounts = scene
    entry = measure("scene", env.scene["camera_scene"], env, robot, body_names, mounts["scene"])
    assert 1.8 <= entry["centre_depth_m"] <= 2.2, f"centre depth {entry['centre_depth_m']:.4f} m"
    # And the frame is mostly *not* geometry: the camera looks past the table into the room's open side.
    assert 0.1 < entry["background_share"] < 0.95


def test_the_object_renders_the_colour_it_is_painted(scene) -> None:
    """The paint, measured where it shows rather than where it is configured.

    At the ready pose the scene camera's centre ray lands on the target object's top face — the same 1.9407 m the
    geometry check above pins — so that pixel is the object's own colour, and a body with no paint reads a neutral grey
    (red == green == blue), which is what this scene rendered before the paint existed.

    Declared before the test that moves the arm, because the two share one scene: once the hand has been driven over
    the workspace the centre ray is no longer on the object.
    """
    from tasks.move_cup.assets import CUBE_COLOUR

    env, robot, body_names, mounts = scene
    entry = measure("scene", env.scene["camera_scene"], env, robot, body_names, mounts["scene"])
    red, green, blue = entry["centre_pixel_rgb"]
    assert red > green > blue, f"the object renders rgb {red},{green},{blue}, which is not brown"
    assert red - blue > 30, f"the object renders rgb {red},{green},{blue}: too little colour to be a paint"
    # And the pixel is that albedo under this scene's light: one factor scales all three authored channels.
    # The authored values reach the renderer **sRGB-encoded** (`replace_newton_shape_colors`), so they are compared
    # there rather than in the linear space the paint is declared in.
    authored = [255.0 * (1.055 * channel ** (1 / 2.4) - 0.055) for channel in CUBE_COLOUR]
    lit = red / authored[0]
    assert 0.4 < lit < 1.0, f"the object is {lit:.3f} of its authored red, which is not the scene's light level"
    for channel, value in zip((green, blue), authored[1:]):
        assert channel / value == pytest.approx(lit, abs=0.08), "the channels are not scaled by one light level"


def test_the_rendered_frame_follows_the_arm(scene) -> None:
    """A frozen renderer and a working one both produce frames; only a moving scene separates them.

    The arm is commanded a joint offset and held there, so the hand ends up tens of millimetres from where it started
    and the wrist view has to change with it. The check is stated against the measured travel first, so a test that
    failed because the arm never moved says so rather than blaming the renderer. The earlier constant-frame defect
    fails this and nothing else in the file.
    """
    env, robot, _body_names, _mounts = scene
    hand = list(robot.data.body_names).index("panda_hand")
    before = _frames(env.scene["camera_wrist"])[0][0].astype(np.int16)
    start = robot.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, hand, :3].to("cpu").numpy().astype(float)
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, :7] = 0.15
    action[:, -1] = 1.0
    for _ in range(60):
        env.step(action)
    after = _frames(env.scene["camera_wrist"])[0][0].astype(np.int16)
    moved = robot.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, hand, :3].to("cpu").numpy().astype(float)
    travel = float(np.linalg.norm(moved - start))
    assert travel > 0.02, f"the hand moved {travel * 1000:.1f} mm, so the frame was never asked to change"
    difference = np.abs(after - before)
    changed = float((difference.max(axis=-1) > 0).mean())
    assert changed > 0.05, f"only {changed:.4f} of the wrist frame changed over {travel * 1000:.0f} mm of hand travel"


def _camera_row(env) -> "torch.Tensor":
    """Returns the MDP's camera group as a ``(num_envs, views * h * w * 3)`` tensor on the device."""
    return env.observation_manager.compute_group("camera")


def _frames_as_bytes(env, views) -> "torch.Tensor":
    """Returns the sensors' newest frames, view-major and flat, as the integers the observation should hold."""
    return torch.cat(
        [frame_rgb(env.scene[f"camera_{view}"]).reshape(env.num_envs, -1) for view in views], dim=-1
    ).to(torch.int16)


def test_the_observed_views_are_the_bytes_the_sensors_drew(scene) -> None:
    """The MDP group *is* the camera's frame: same pixels, same order, and the same bytes after the scale.

    Comparing the row against the sensor rather than against a shape is the whole check, because the three ways this
    plumbing can be wrong all produce a well-shaped row: a frozen buffer (the capture defect this term is written as a
    warp kernel to avoid), the views in the wrong order (a model's camera axis is a *position*, so swapping two views
    is a permutation nothing downstream can see), and a scale that is not ``1/255`` (which a model would simply learn
    around, differently in training and at run time).

    The frame is re-read after the scene has moved, so a group that was filled once — at capture, or at the reset —
    fails here rather than looking plausible. The arm is commanded an offset for that, and the wrist frame is asserted
    to have *content* first: an earlier test in this file leaves the hand 0.075 rad off its held pose, which on the
    stiff arm the task ships points the wrist camera at the background, and two blank frames are equal no matter how
    live the buffer is. So the arm is driven home first, and the view is checked to have something in it.
    """
    env, _robot, _bodies, _mounts = scene
    spec = env.spec.observations.group("camera")
    assert str(spec.kind) == "rgb" and spec.requires == ("camera.rgb",)
    assert spec.dim == len(_VIEWS) * 480 * 270 * 3
    assert spec.terms == tuple(_VIEWS), "the group's axis order is the order it observes in"

    home = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    home[:, -1] = 1.0
    for _ in range(60):
        env.step(home)
    wrist = _frames(env.scene["camera_wrist"])[0][0].astype(np.int16)
    clear = float(np.all(wrist == CLEAR_COLOUR, axis=-1).mean())
    assert clear < 1.0, f"the wrist view is {clear:.3f} clear colour, so no frame here can witness a live buffer"

    before_row = _camera_row(env).clone()
    before_bytes = _frames_as_bytes(env, _VIEWS)
    exact = torch.round(before_row * 255.0).to(torch.int16)
    assert torch.equal(exact, before_bytes), "the observation is not the frame the sensor drew"
    assert float(before_row.min()) >= 0.0 and float(before_row.max()) <= 1.0

    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, :7] = 0.15
    action[:, -1] = 1.0
    for _ in range(20):
        env.step(action)
    after_row = _camera_row(env)
    assert not torch.equal(after_row, before_row), (
        "the observation did not change while the scene did, which is a buffer filled once and never again"
    )
    assert torch.equal(torch.round(after_row * 255.0).to(torch.int16), _frames_as_bytes(env, _VIEWS))


def test_a_camera_group_cannot_be_recorded_as_state_columns(scene) -> None:
    """The refusal that keeps a 777,600-channel row out of a dataset's state vector.

    A recording's observation columns are one channel per column and one column per name; an image is none of those, and
    a group that got in would put a quarter-million unnamed columns in a dataset. The refusal names where frames *are*
    recorded instead, which is the recording's own camera channel (`tools/run_task.py --video`).
    """
    env, _robot, _bodies, _mounts = scene
    with pytest.raises(ValueError, match="recorded as frames"):
        blocks_for_groups(env, ("camera",))
    # The state groups are unaffected: this is about the group's kind and not about the recording being able to read
    # the environment's observations at all.
    assert [block.name for block in blocks_for_groups(env, ("policy",))][:2] == [
        "policy.joint_pos_rel",
        "policy.joint_vel_rel",
    ]


TICKS_PER_CONTROL_STEP: int = 20
"""Times the scene advances a sensor's clock per control step [-]: its 1/600 s physics step, twenty times."""

CADENCE_STEPS: int = 240
"""Control steps the cadence case replays [-]: past the step the run's own clock first falls short (measured: 121)."""


def test_a_camera_is_drawn_at_every_control_step_of_the_runs_own_clock(scene) -> None:
    """The run's clock, replayed on the live sensor: every control step's read must draw, whatever the float32 lands on.

    A camera is read once per control step, and the cadence handed to it used to be exactly that interval — **1/30 s** —
    which upstream keeps with a **float32** clock and a **1e-6** epsilon
    (`isaaclab.sensors.kernels.update_timestamp_kernel`). The window at a read is then the difference of two absolute
    float32 timestamps already seconds into the run, where the ulp is **4.8e-7 s**, and the twenty additions of
    **1/600 s** behind one window drift **~5 ulps**: measured, from control step **121** the window comes out
    **2.4e-6 s** short of the period (`0.033330917` against `0.033333335` at control step 122 on the shipped sheet), the
    flag stays false, and the read hands back the frame it already had — **60 of 240** reads, every second step, which is
    a recording whose pictures are one control step behind the states they are attached to (`docs/11-recording` §4), and
    invisible in every number a run logs.

    **The clock is replayed rather than a timestamp written**, because it is the *accumulation* that drifts: the sensor's
    clock is zeroed and advanced by the run's own ticks, a read is taken at every control step, and the assertion is the
    camera's own frame counter — the instrument `tests/integration/test_appearance_mesh_cup.py` uses — so a read that drew
    nothing is visible whatever the picture holds. No physics runs here, so the frame is legitimately the same picture
    twice; what this pins is that it was **drawn**, which is what makes it the state it is attached to. A camera states no
    period to be measured against (`hardware.sensors.camera.CAMERA_UPDATE_PERIOD`), so no step of this can come up short.

    **And it draws once, not once per tick.** The count is the same counter, so the other half of the same answer is
    asserted here: 240 reads of a lazy camera are 240 frames and not one per physics step, which is why stating no period
    costs a render where the frame is read and nowhere else.
    """
    env, _robot, _bodies, _mounts = scene
    sensor = env.scene["camera_wrist"]
    sensor._timestamp.zero_()
    sensor._timestamp_last_update.zero_()
    sensor._is_outdated.fill_(False)
    undrawn: list[int] = []
    drawn = 0
    for step in range(1, CADENCE_STEPS + 1):
        for _ in range(TICKS_PER_CONTROL_STEP):
            sensor.update(1.0 / 600.0)
        before = int(sensor.frame.torch[0])
        frame_rgb(sensor)
        after = int(sensor.frame.torch[0])
        drawn += after - before
        if after == before:
            undrawn.append(step)
    assert undrawn == [], (
        f"{len(undrawn)} of {CADENCE_STEPS} control steps drew nothing, the first at step {undrawn[0]}: that read handed "
        f"back the frame it already had, and `hardware.sensors.camera.CAMERA_UPDATE_PERIOD` is what says it may not — a "
        f"camera whose reader comes once per control step is a camera with no period of its own"
    )
    assert drawn == CADENCE_STEPS, (
        f"{drawn} frame(s) drawn for {CADENCE_STEPS} reads: a lazy camera draws where its frame is read and nowhere "
        f"else, so a period of 0.0 costs one render per read and not one per physics step"
    )
