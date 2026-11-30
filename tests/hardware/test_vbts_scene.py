"""The other surface a pad's rays are cast at: the model's own shapes, and where a cast at them has to begin.

`docs/04-hardware` §14.9 states the design; this file pins the one thing about it a picture never shows and that no
rendered frame can be told apart from a working sensor by: **a ray has to start in front of the body the gel is glued
to**. The grid's own rays cross ``z = ray_start_level`` — 10 mm, which on the pad this repository ships is **4.075 mm
past the mounting face** — so a cast from there begins *inside* the body the gel is glued to, and the first surface it
meets is that body. The plane comes back full, at the depth clip, and it is the finger.

The scene here is built rather than simulated — two boxes and a pad asset read off disk — because the claim is a
*geometric* one and a solved scene would only add noise to it: a **finger** box that covers the mounting face and
extends past the grid's own ray origins, and an **object** box tilted 10 degrees, whose own face normal is then a
number rather than a measurement. What the cast answers is checkable in closed form, which no gel's deformation ever is.

Cost, and the real scene's own numbers, are not here: ``tools/diag_tactile.py --cast-at shapes`` is the tool that
measures both, and `docs/04-hardware` §14.9 states them.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

import newton

from hardware.sensors.pad import PadGrid, read_pad
from hardware.sensors.vbts import PadState, VbtsRenderer, depth_to_normal, load_mlp, read_reference
from hardware.sensors.vbts_scene import ShapesSight

pytestmark = pytest.mark.slow
"""Every case here casts rays on a GPU, which is what the tier's renderer is; `tools/diag_tactile.py` is its tool."""

PAD = "franka_pad_lattice"
"""The pad the colour sheet ships, at the resolution §14.9's numbers were measured at."""

ROOT = Path(__file__).resolve().parents[2]
"""The repository, for the one checkout below that is not tracked."""

TACCEL_WEIGHTS = ROOT / "thrid-party" / "Taccel" / "taccel" / "data" / "n2rgb.pth"
TACCEL_REFERENCE = ROOT / "thrid-party" / "Taccel" / "taccel" / "data" / "6k_ref.png"

needs_the_checkpoint = pytest.mark.skipif(
    not TACCEL_WEIGHTS.is_file() or not TACCEL_REFERENCE.is_file(),
    reason="Taccel's checkout is not present, so the weights are not either",
)

FINGER_HALF_M: float = 0.05
"""Half-width of the box that stands for the body a gel is glued to [m]: 100 mm square, wider than the picture."""

FINGER_BEHIND_M: float = 0.01
"""How thick that box is [m], standing on the mounting face and extending back from it.

Its near face is at the pad's own ``+thickness`` and it reaches ``2 * FINGER_BEHIND_M`` past it, so it covers the
grid's own ray origins — ``ray_start_level`` is **4.075 mm** past the mounting face on this pad — and stands in front
of nothing.
"""

OBJECT_HALF_M: float = 0.006
"""Half-width of the object standing in the gel [m]: the 12 mm square `tools/diag_tactile.py` presses with."""

OBJECT_HALF_THICKNESS_M: float = 0.001
"""The object box's own half-thickness [m], which is what its top face is tilted about."""

OBJECT_TILT_DEG: float = 10.0
"""How far the object's own face is turned from the pad's [deg], which is the slope a picture is made of.

A face square on the pad is the one deformation this sensor cannot see at all — its plane is a plateau and its normal
is the one the pad has at rest (§14.6) — so the scene has to state a tilt for there to be a slope to measure. Ten
degrees is **0.1763** of a unit normal: past the shipped weights' rest floor (4.61 of 255 on average, §14.6) and small
enough that the object's own top face stays inside the 3 mm depth clip.
"""


@pytest.fixture(autouse=True, scope="module")
def _release_the_gpu():
    """Releases what this module leaves on the device, which is load-bearing rather than tidy (``test_vbts.py``)."""
    yield
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def rig():
    """The pad the colour sheet ships, read once, so every case below is about one asset's thickness and grid."""
    return read_pad(PAD)


@pytest.fixture(scope="module")
def scene(rig):
    """Returns ``(model, state, finger_shape, object_shape)`` [-]: the two-box scene every case casts at.

    Built and finalised here rather than solved: a box's face is where it was built, so the answer a cast has to give
    is arithmetic rather than a simulation.
    """
    thickness = float(rig.mesh.thickness)
    builder = newton.ModelBuilder()
    finger = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, thickness + FINGER_BEHIND_M), wp.quat_identity()))
    finger_shape = builder.add_shape_box(body=finger, hx=FINGER_HALF_M, hy=FINGER_HALF_M, hz=FINGER_BEHIND_M)
    object_body = builder.add_body(
        xform=wp.transform(
            wp.vec3(0.0, 0.0, 0.0),
            wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.radians(OBJECT_TILT_DEG))),
        )
    )
    object_shape = builder.add_shape_box(
        body=object_body, hx=OBJECT_HALF_M, hy=OBJECT_HALF_M, hz=OBJECT_HALF_THICKNESS_M
    )
    builder.color()
    model = builder.finalize()
    return model, model.state(), int(finger_shape), int(object_shape)


def _sight(scene) -> ShapesSight:
    """Returns a sight over the built scene, with its state held rather than re-read from a manager."""
    model, state, _, _ = scene
    return ShapesSight(model, lambda: state, device="cuda:0")


class _CountingGrid(PadGrid):
    """The rig's own grid, counting how often its rays are read [-].

    A cast that recomputes the grid is the mistake this pins, and it is invisible in a picture: the same rays come back
    either way, at 10.5 ms a frame. The count is the *class*'s rather than the instance's because a
    :class:`~hardware.sensors.pad.PadGrid` is a frozen dataclass and refuses an attribute it did not declare.
    """

    reads = 0

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns the grid's rays, counting the read."""
        type(self).reads += 1
        return super().rays()


def _eroded(mask: np.ndarray) -> np.ndarray:
    """Returns a mask with its boundary taken off, so a statistic over it is not a statistic about the edge."""
    inside = np.array(mask, dtype=bool, copy=True)
    inside[1:, :] &= mask[:-1, :]
    inside[:-1, :] &= mask[1:, :]
    inside[:, 1:] &= mask[:, :-1]
    inside[:, :-1] &= mask[:, 1:]
    return inside


def test_the_grid_is_read_once_and_the_pose_is_what_changes(scene, rig) -> None:
    """**The cast's cost is the query and nothing else**: the rays are asset state and only the pose is per frame.

    A grid is the same 160,000 rays every frame of a run, so a sight that reads them per cast pays
    :meth:`hardware.sensors.pad.PadGrid.rays` — **10.5 ms** of the 19.6 a cast used to cost — for an answer it already
    had. The grid here counts its own reads, which is the only way a test can see that: casting the same grid five times
    has to read it once.

    **And a cached ray is only correct while the pose still arrives.** The two frames below differ by a 3 mm slide, so
    the object lands on a different part of the picture: a sight that uploaded the rays once and then answered the same
    plane forever would pass a read-count and fail this. Both halves are the same claim — the grid is asset state, the
    pose is not — and they fail in opposite directions.
    """
    grid = _CountingGrid(
        width=rig.grid.width,
        height=rig.grid.height,
        pixel_size=rig.grid.pixel_size,
        ray_start_level=rig.grid.ray_start_level,
        depth_clip=rig.grid.depth_clip,
        camera_level=rig.grid.camera_level,
    )
    _CountingGrid.reads = 0
    sight = _sight(scene)
    rested = sight.heights(np.eye(4), grid, float(rig.mesh.thickness), world=0)
    slid = np.eye(4)
    slid[0, 3] = 0.003
    for _ in range(4):
        moved = sight.heights(slid, grid, float(rig.mesh.thickness), world=0)
    assert grid.reads == 1, (
        f"the grid is asset state and this sight read its own rays {grid.reads} times over 5 casts; a cast pays "
        f"PadGrid.rays again for an answer it already had"
    )
    assert not np.array_equal(rested, moved), (
        "the two poses put the object on different parts of the picture, so a plane that did not move is a cast "
        "answering from the rays it uploaded the first time"
    )
    assert rested.max() > 0.0 and moved.max() > 0.0, "the object is in front of the sensor in both poses"


def test_the_grid_s_own_rays_meet_the_body_the_gel_is_glued_to(scene, rig) -> None:
    """The failure this cast exists to avoid, measured rather than argued: the finger stands in the grid's own way.

    :func:`newton.intersect_ray` is called with the grid's **own** origins — where ``ray_start_level`` puts them, which
    is what a cast that did not move them would use. The answer is the finger box, over the whole picture.
    """
    model, _, finger_shape, _ = scene
    origins, directions = rig.grid.rays()
    count = int(rig.grid.n_pixels)
    shape = wp.zeros(count, dtype=wp.int32, device="cuda:0")
    newton.intersect_ray(
        model,
        ray_origins=wp.array(origins, dtype=wp.vec3, device="cuda:0"),
        ray_directions=wp.array(directions, dtype=wp.vec3, device="cuda:0"),
        ray_worlds=wp.zeros(count, dtype=wp.int32, device="cuda:0"),
        out_shape_id=shape,
    )
    share = float((shape.numpy() == finger_shape).mean())
    assert share > 0.9, (
        f"the grid's own rays start {(rig.grid.ray_start_level - rig.mesh.thickness) * 1e3:.4f} mm past the mounting "
        f"face, inside the body the gel is glued to, and {share:.3f} of them meet it — a cast that leaves the origins "
        f"where the grid puts them reads that body and not the object"
    )


def test_a_cast_from_the_mounting_face_reads_the_object_and_not_the_body_behind_it(scene, rig) -> None:
    """What §14.9's cast answers: the object's own height, with the body behind the mounting face out of the picture.

    Three numbers, and each fails for a different mistake. The **peak** is the object's top face in closed form, so a
    cast that read the finger answers the depth clip instead — the finger's nearer face is at ``+thickness``, past the
    clip, and a picture full of it is a picture at exactly 3 mm. The **share** of the picture off the rest plane is the
    object's own footprint rather than the whole frame, which is the same statement in area. And the **normal** over
    the object's interior is the object's own face normal, which is what a colour frame is made of: a plateau would
    have none, and the body behind would have the pad's own.
    """
    sight = _sight(scene)
    grid = rig.grid
    plane = sight.heights(np.eye(4), grid, float(rig.mesh.thickness), world=0)
    expected = OBJECT_HALF_THICKNESS_M * float(np.cos(np.radians(OBJECT_TILT_DEG))) + OBJECT_HALF_M * float(
        np.sin(np.radians(OBJECT_TILT_DEG))
    )
    peak = float(plane.max())
    assert plane.shape == (grid.height, grid.width) and plane.dtype == np.float32
    assert 0.5 * expected < peak < 1.5 * expected, (
        f"the object's own top face stands at {expected * 1e3:.4f} mm and the cast answers {peak * 1e3:.4f} mm; a "
        f"plane at the {grid.depth_clip * 1e3:.0f} mm clip is the body behind the mounting face"
    )
    assert peak < grid.depth_clip, "a saturated plane is a surface at or past the clip, which the object is not"
    share = float((plane > 0.0).mean())
    footprint = (2.0 * OBJECT_HALF_M) ** 2 / (grid.extent[0] * grid.extent[1])
    assert 0.5 * footprint < share < 2.0 * footprint, (
        f"the object covers {100.0 * footprint:.2f} % of the picture and the plane is off the rest plane over "
        f"{100.0 * share:.2f} % of it"
    )
    normal = depth_to_normal(torch.from_numpy(plane), grid.pixel_size).numpy()
    interior = _eroded(plane > 0.5 * peak)
    assert int(interior.sum()) > 100, "the object's own top face is a region of the picture, not a line of it"
    slope = float((-normal[..., 0] / normal[..., 2])[interior].mean())
    # **And it is the object's slope seen through the pad's own lens**, which is not the same number: a pixel's side
    # *on the elastomer at rest* is `pixel_size`, and the object's face stands above the contact face, where the fan is
    # narrower by ``(camera_level - z) / camera_level``. So the slope a plane read in pixel space implies is the
    # object's own, magnified by that factor — 0.1763 at 1.5 mm against the grid's 0.079375 mm pixel (see `PadGrid`).
    seen = float(plane[interior].mean())
    expected = -float(np.tan(np.radians(OBJECT_TILT_DEG))) * (grid.camera_level - seen) / grid.camera_level
    assert abs(slope - expected) < 0.01, (
        f"the object's face is turned {OBJECT_TILT_DEG:.1f} deg from the pad's, which is {expected:.4f} of slope as "
        f"the pad's own lens sees it at {seen * 1e3:.3f} mm; this picture reads {slope:.4f}"
    )


def test_a_cast_from_the_mounting_face_reads_nothing_with_nothing_in_front(scene, rig) -> None:
    """The miss, in the scene's own terms: the object is moved out and the plane is a pad at rest.

    The finger box is still there, in the same place, so a plane that is **not** zero here is the finger being read —
    the failure above, caught from the other side and with the object gone.
    """
    model, state, _, _ = scene
    grid = rig.grid
    moved = state.body_q.numpy().copy()
    moved[1][:3] = np.array([0.0, 0.0, -0.02], dtype=np.float32)
    state.body_q.assign(moved)
    try:
        plane = _sight(scene).heights(np.eye(4), grid, float(rig.mesh.thickness), world=0)
    finally:
        moved[1][:3] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        state.body_q.assign(moved)
    assert float(plane.max()) == 0.0, (
        f"nothing is inside the gel and the plane reads {float(plane.max()) * 1e3:.4f} mm; the only other surface in "
        f"front of the mounting face stands behind it"
    )


def test_the_markers_are_the_gel_s_on_either_cast(scene, rig) -> None:
    """**The split the two casts are for**: the RGB comes from the object and the dots come from the elastomer.

    A pad's 64 markers are printed on its coat, so they are a read of the *gel's* deformation whatever the colour frame
    beside them is a picture of — and that is not a property of the cast at all: `VbtsRenderer.markers` interpolates
    each dot on the coat mesh the solver deformed, and neither :meth:`VbtsRenderer._cast` path is reached by it. Both
    renderers are handed one deformed state here and their **depth planes differ** while their markers are the same
    points, which is exactly the statement that the two reads are independent.
    """
    rest = rig.rest_vertices().astype(np.float64)
    centre = rest[rig.fabrication.coat].mean(axis=0)
    dome = np.clip(1.0 - np.linalg.norm(rest - centre, axis=1) / 0.01, 0.0, 1.0)
    pressed = rest.copy()
    pressed[:, 2] += 5.0e-4 * dome
    pad = PadState(pad_frame=np.eye(4), vertices=pressed.astype(np.float32))
    shapes = VbtsRenderer(rig, sight=_sight(scene), device="cuda:0")
    coat = VbtsRenderer(rig, device="cuda:0")
    assert not np.allclose(shapes.depth(pad), coat.depth(pad)), (
        "the two casts read two different surfaces, which is the whole of what `cast_at` selects"
    )
    assert np.array_equal(shapes.markers(pad), coat.markers(pad)), (
        "a marker is a point on the gel's own coat, so it is the same point on both casts"
    )
    still = PadState.at_rest(rig)
    assert not np.allclose(shapes.markers(pad), shapes.markers(still)), (
        "and it is a *read* of the deformation: a half-millimetre dome on the coat has to move the dots"
    )


def test_a_half_turn_about_the_pad_s_own_axis_mirrors_the_picture(scene, rig) -> None:
    """**The pose reaches the rays, and the grid's own index convention with it.**

    The rotation of a cast used to be a host matrix multiply and is a kernel's now
    (:func:`hardware.sensors.vbts_scene.pad_rays_to_world_kernel`), so it is the half of the cast that no *cost* can
    check. This is a pose whose answer is arithmetic: a pad turned a half turn about its own ``z`` sees the object
    mirrored in ``x``, because a box tilted 10 degrees about ``y`` turned 180 degrees about ``z`` is the same box
    mirrored there, and the lens stands on the axis the turn leaves where it was. So pixel ``w`` of the turned cast is
    pixel ``width - 1 - w`` of the rested one — exactly, on a grid whose columns are symmetric about its midpoint.

    A cast that had dropped the rotation, or applied it to the rays' *origins* and not their directions, reads the
    rested picture twice and fails here.
    """
    grid = rig.grid
    sight = _sight(scene)
    rested = sight.heights(np.eye(4), grid, float(rig.mesh.thickness), world=0)
    half_turn = np.eye(4)
    half_turn[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    turned = sight.heights(half_turn, grid, float(rig.mesh.thickness), world=0)
    assert rested.max() > 0.0, "the object is in front of the sensor, so the mirror is not two empty planes"
    assert np.allclose(turned, rested[:, ::-1], atol=1e-6), (
        f"a half turn about the pad's own axis has to mirror the object across the columns, and the two planes differ "
        f"by at most {np.abs(turned - rested[:, ::-1]).max() * 1e3:.6f} mm"
    )


@needs_the_checkpoint
def test_the_object_s_own_slope_is_what_the_colour_frame_is_made_of(scene, rig) -> None:
    """The point of casting at the object: its own face is a slope, and a colour frame is made of slopes.

    Two renderers over one pad, the same network and the same reference picture, differing in one field: one casts at
    the model's shapes and the other at the coat — which in this scene is the pad **at rest**, because no gel body was
    built beside the two boxes. The claim is a ratio rather than a number on the 0-255 scale: over the object's own
    footprint the shapes' picture moves from the reference picture by more than the coat's does, and the coat's own
    figure there is the shipped weights' rest floor (§14.6).
    """
    grid = rig.grid
    mlp = load_mlp(TACCEL_WEIGHTS, device="cuda:0")
    reference = read_reference(TACCEL_REFERENCE, height=grid.height, width=grid.width)
    rest = (np.clip(reference, 0.0, 1.0) * 255.0).round().astype(np.int16)
    pad = PadState.at_rest(rig)
    shapes = VbtsRenderer(rig, mlp=mlp, reference=reference, sight=_sight(scene), device="cuda:0")
    coat = VbtsRenderer(rig, mlp=mlp, reference=reference, device="cuda:0")
    footprint = shapes.depth(pad) > 0.0
    assert footprint.any(), "the object is in front of the sensor, so its own plane is off the rest plane"
    moved_shapes = float(np.abs(shapes.render(pad).astype(np.int16) - rest).max(-1)[footprint].mean())
    moved_coat = float(np.abs(coat.render(pad).astype(np.int16) - rest).max(-1)[footprint].mean())
    print(
        f"\nthe object's own footprint is {100.0 * footprint.mean():.2f} % of the picture; over it the colour frame "
        f"moves {moved_shapes:.2f} of 255 from the reference where the coat's own frame moves {moved_coat:.2f}"
    )
    assert moved_shapes > 2.0 * moved_coat, (
        f"the object's face is a {np.tan(np.radians(OBJECT_TILT_DEG)):.4f} slope and the coat beside it is the pad at "
        f"rest, so the frame made of the object has to move more: {moved_shapes:.2f} against {moved_coat:.2f} of 255"
    )
