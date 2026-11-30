"""The pad renderer: a depth plane cast at a deformed coat, and the network that turns it into a colour.

`docs/04-hardware` §14 states the design; this file pins the three things a *port* has to get right and a picture never
shows:

* **the pixel convention.** A pad's grid is centred, its columns run along the pad's ``x`` and its rows along ``y``, and
  a ray starts at ``ray_start_level`` and travels along ``-z``. Taccel puts the *row* first — its ray grid builds
  ``(row, col)`` and so does its positional encoding — and this tier puts the column first, in the rays, in the projection
  and in the encoding alike, so a port that inherited either one silently would draw the *transpose* of a study's
  deformation. The pad is square, which is exactly why that is invisible in Taccel's own results, so the axis is pinned
  here by pressing one corner and asserting which pixels move — and the one place the transposition is *not* a
  relabelling, the pairing of a normal's two components with the coordinate beside it, is measured against the shipped
  checkpoint below.
* **the depth's arithmetic, and where the normal comes from.** ``ray_start_level - t``, clipped, gives the plane; the
  normal is the *coat's own*, blended across the triangle each ray hit, because a normal read off the plane is one value
  over every flat facet and steps where two meet — a 59-triangle coat would photograph as a mosaic. The depth's
  arithmetic is checked against a deformation whose answer is known in closed form rather than against a previous run,
  and the two normals are measured against each other below.
* **what a picture is made of.** The network answers a *residual* in ``[-1, 1]`` and the picture is the reference plus
  it. A network that answers zero therefore draws the reference image exactly, which is the one case where the whole
  pipeline's arithmetic is checkable without a trained checkpoint.

Cost is measured rather than asserted, and it is the number that decides a pad's grid: `docs/04-hardware` §14.4 states
what one frame of this costs, and `tools/diag_tactile.py` is the committed tool that measured it. The cost this file's
own design rests on is the transform's: turning the 160,000 rays of a 400 x 400 grid on the host rather than in the
kernel is the difference between a pad costing one camera and ten (`docs/04-hardware` §14.3).

**What this file holds after the split.** The three claims above are now stated across three files: the depth plane,
the pixel convention and the two normals are `tests/hardware/test_vbts_cast.py`; the encoding, the checkpoint and the
reference picture are `tests/hardware/test_vbts_mlp.py`; and this file is the renderer, the picture the trained network
draws and the pairing it is handed. The press the files share is `_press` in `tests/hardware/_vbts_scene.py`.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import torch

from hardware.sensors.pad import PadGrid, read_pad
from hardware.sensors.vbts import (
    RAY_MAX_DISTANCE,
    PadState,
    VbtsMlp,
    VbtsRenderer,
    depth_to_normal,
    load_mlp,
    pixel_encoding,
    read_reference,
    vertex_normals,
)

from _vbts_scene import _press

pytestmark = pytest.mark.slow
"""Every case here casts rays on a GPU, which is what the tier's renderer is; `tools/diag_tactile.py` is its tool."""

PAD = "franka_pad_1e-05"
"""The pad this repository ships, at the resolution a soft body can be run at."""

ROOT = Path(__file__).resolve().parents[2]
"""The repository, for the one checkout below that is not tracked."""

TACCEL_WEIGHTS = ROOT / "thrid-party" / "Taccel" / "taccel" / "data" / "n2rgb.pth"
"""Taccel's trained colour network [-], which is **not tracked** and cannot be: the whole checkout is gitignored."""

TACCEL_REFERENCE = ROOT / "thrid-party" / "Taccel" / "taccel" / "data" / "6k_ref.png"
"""The rest-state photograph the network's answer is a residual against [-], untracked for the same reason."""

needs_the_checkpoint = pytest.mark.skipif(
    not TACCEL_WEIGHTS.is_file() or not TACCEL_REFERENCE.is_file(),
    reason="Taccel's checkout is not present, so the weights are not either",
)
"""Two cases below measure what the *trained* network answers, which is the only place the normal's scaling is decided.

Skipped rather than duplicated by a fixture the way ``tests/hardware/test_pad_asset.py`` skips its conversion: a
synthetic network cannot stand in, because the claim is about the weights Taccel shipped.
"""


@pytest.fixture(autouse=True, scope="module")
def _release_the_gpu():
    """Releases what this module leaves on the device, which is load-bearing rather than tidy.

    A renderer holds a ``wp.Mesh`` and its BVH and four ``wp.array``s for as long as it is referenced, and this module
    runs *before* the integration tests that build a Newton scene in the same process — so a module that kept its
    device memory resident would make their outcome depend on which tests ran before them. That is the caution
    ``tests/hardware/test_curobo_planner.py`` records for the same reason, and the one ``tests/integration/*`` state as
    why a scene is closed on teardown.
    """
    yield
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def rig():
    """The shipped pad, read once, so every case below is about this asset rather than one built here."""
    return read_pad(PAD)


def test_a_network_that_answers_nothing_draws_the_reference_picture(tmp_path: Path, rig) -> None:
    """The pipeline's own arithmetic, checked on the one case with an answer: a zero residual is the reference image."""
    mlp = VbtsMlp(in_len=9, out_len=3, n_pe=2)
    for parameter in mlp.parameters():
        with torch.no_grad():
            parameter.zero_()
    reference = np.zeros((400, 400, 3), dtype=np.float32)
    reference[100:300, 50:150] = [0.25, 0.5, 0.75]
    renderer = VbtsRenderer(rig, mlp=mlp.to("cuda:0"), reference=reference, device="cuda:0")
    image = renderer.render(PadState.at_rest(rig))
    assert image.shape == (400, 400, 3) and image.dtype == np.uint8
    assert np.array_equal(image[100:300, 50:150], np.full((200, 100, 3), [64, 128, 191], dtype=np.uint8))
    assert np.array_equal(image[:100], np.zeros((100, 400, 3), dtype=np.uint8))
    rounded = (reference * 255.0).round().astype(np.uint8)
    assert np.array_equal(image, rounded), "the reference is what is drawn, to the rounding"


def test_a_press_moves_the_picture_and_the_same_state_twice_is_the_same_bytes(rig) -> None:
    """Determinism, and *what* the network is a function of: a frame is the state and nothing else.

    The second claim is the one worth stating: a uniform press of the whole coat changes the depth plane everywhere and
    the picture **not at all**, because a flat plane's normal is ``+z`` either way and the network is handed the normal
    and the pixel rather than the depth (``input_depth=False``, which is the shipped checkpoint's architecture). A gel
    that is uniformly compressed over its whole face is a gel whose picture is the one taken at rest — which is what a
    residual against a reference photograph means.
    """
    mlp = VbtsMlp(in_len=9, out_len=3, n_pe=2)
    generator = torch.Generator().manual_seed(0)
    for parameter in mlp.parameters():
        with torch.no_grad():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    reference = np.full((400, 400, 3), 0.5, dtype=np.float32)
    renderer = VbtsRenderer(rig, mlp=mlp.to("cuda:0"), reference=reference, device="cuda:0")
    rest = PadState.at_rest(rig)
    first = renderer.render(rest)
    assert np.array_equal(first, renderer.render(rest)), "a frame is a function of the state and nothing else"

    uniform = renderer.render(_press(rig, 1.0e-3))
    assert np.array_equal(first, uniform), "a flat plane's normal is +z, pressed or at rest"


def test_reading_a_normal_off_a_depth_plane_is_a_slope_and_not_a_difference_per_pixel(rig) -> None:
    """The two ways of writing a plane's own normal are one *surface*, whichever grid sampled it.

    This is the reading a caller with a plane and no mesh has — a recorded depth signal, or Taccel's own renderer — and
    the picture does *not* use it (:func:`hardware.sensors.vbts.vertex_normals` is what the network is handed); what it
    states is why the plane's own reading needs a scale to be a tilt at all. A coat vertex is raised 1 mm and its
    neighbours are not, so the surface between them is a ramp. A normal is a property of the surface: on the shipped pad
    a 1 mm half-press tilts it by **0.178527** at the shipped 400 x 400 grid, **0.182727** at 64 x 64, **0.175843** at
    32 x 32 and **0.162036** at 16 x 16 — four samplings of the same millimetre, within twelve percent of each other.
    What is *not* a property of the surface is the depth's difference per *pixel*, which is that tilt multiplied by the
    pixel's size: **1.4171e-5**, **1.1420e-4**, **1.7584e-4** and **3.2407e-4** on the same four grids, a spread of
    twenty-three times, and the coarser the grid the *steeper* it reads. The case after this one measures what the
    trained network does with either.
    """
    from dataclasses import replace

    grids = {
        "400 x 400": rig.grid,
        "64 x 64": PadGrid(width=64, height=64, pixel_size=6.25e-4),
        "32 x 32": PadGrid(width=32, height=32, pixel_size=1.0e-3),
        "16 x 16": PadGrid(width=16, height=16, pixel_size=2.0e-3),
    }
    press = _press(rig, 1.0e-3, x=(0.0, 0.02))
    slopes, per_pixel = {}, {}
    for name, grid in grids.items():
        renderer = VbtsRenderer(replace(rig, grid=grid), device="cuda:0")
        plane = renderer.depth(press)
        assert plane.max() == pytest.approx(1.0e-3, abs=2e-6), "the deformation itself is a whole millimetre"
        normal = depth_to_normal(torch.from_numpy(plane).to("cuda:0"), grid.pixel_size)
        slopes[name] = float(normal[..., 0].abs().max())
        per_pixel[name] = slopes[name] * grid.pixel_size

    assert [round(slopes[name], 6) for name in grids] == pytest.approx(
        [0.178527, 0.182727, 0.175843, 0.162036], rel=0.02
    ), "the same ramp seen by four grids is one slope, which is what makes a slope a property of the surface"
    assert [round(per_pixel[name], 10) for name in grids] == pytest.approx(
        [1.4171e-5, 1.1420e-4, 1.7584e-4, 3.2407e-4], rel=0.02
    ), "and the difference per pixel is that slope times the pixel's size, so it is a property of the grid"
    assert max(slopes.values()) / min(slopes.values()) < 1.2, "the slopes agree to within a fifth"
    assert max(per_pixel.values()) / min(per_pixel.values()) > 20, "the per-pixel values do not agree at all"
    assert max(per_pixel.values()) < 1e-3, "no grid makes a coarse gel's ramp a step"


def _tilt_network() -> VbtsMlp:
    """A network whose red channel *is* the coat's x-tilt, so a picture's dependence on a state is hand-computable.

    Every weight is zero except the one path from the input's first term — the normal's ``x`` — through the second stack's
    first unit to the red channel, negated and scaled: the red channel is ``2 * relu(-normal_x)``, clamped to
    ``[-1, 1]``. The gain is a small number rather than a large one because the signal is a *slope*: the test above
    measures the tilt at **0.187**, so a gain of two puts the deepest pixel of the band at a residual of **0.374** —
    inside the clamp, which is what makes the value a number rather than a saturation.
    """
    mlp = VbtsMlp(in_len=9, out_len=3, n_pe=2)
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.zero_()
        mlp.fc2[0].weight[0, 0] = -1.0
        mlp.fc2[2].weight[0, 0] = 1.0
        mlp.fc2[4].weight[0, 0] = 1.0
        mlp.fc2[6].weight[0, 0] = 2.0
    return mlp


@needs_the_checkpoint
def test_the_shipped_weights_answer_a_slope_and_are_deaf_to_a_difference_per_pixel(rig) -> None:
    """The measurement the scaling rests on, taken with Taccel's own weights: which of the two inputs the network reads.

    A normal is a surface's property and a pixel's size is the grid's, so the same two presses can be handed over either
    way: as the slope the surface makes, or as the depth's difference between adjacent *pixels*. The port's claim is that
    the trained network reads the first, and a claim about a trained network has no proof but its answer — so this puts
    both in front of it and states what comes back.

    Measured on the shipped pad and Taccel's checkpoint, for a 0.2 mm half-press and a 2.0 mm one (their depth planes
    peak at 0.2000 mm and 2.0000 mm): the slope is a tilt of **0.037127** and **0.330490** and moves the answer by
    **130.945 of 255**, while the per-pixel difference is a tilt of **0.000003** and **0.000028** and moves it by
    **0.039 of 255** — and taking the pad from rest to the 2.0 mm press moves it by **89.112** against **0.044**. A
    network handed the second input cannot draw a moving picture at all, which is what a still frame of a pressed pad
    looks like and why the shape of this test is two presses rather than a picture.
    """
    mlp = load_mlp(TACCEL_WEIGHTS, device="cuda:0")
    depth_only = VbtsRenderer(rig, device="cuda:0")
    coordinates = torch.from_numpy(rig.grid.pixel_coordinates()).to("cuda:0")
    shallow, deep = _press(rig, 0.2e-3, x=(0.0, 0.02)), _press(rig, 2.0e-3, x=(0.0, 0.02))

    moved = {}
    for label, scale in (("slope", rig.grid.pixel_size), ("per-pixel", 1.0)):
        answers = []
        for state in (shallow, deep):
            plane = torch.from_numpy(depth_only.depth(state)).to("cuda:0")
            normal = depth_to_normal(plane, scale).reshape(-1, 3)
            with torch.no_grad():
                answers.append(mlp(normal, coordinates).cpu().numpy())
        moved[label] = float(np.abs(answers[1] - answers[0]).max() * 255.0)

    assert moved["slope"] == pytest.approx(130.9, rel=0.1), "four orders of magnitude of tilt is a picture that moves"
    assert moved["per-pixel"] < 1.0, "and the same presses as a difference per pixel are an input the network ignores"


@needs_the_checkpoint
def test_a_normal_can_be_paired_with_the_frame_two_ways_and_this_tier_sends_one_of_them() -> None:
    """The one place the tier's transposition of Taccel is not a relabelling: which slope goes with which coordinate.

    The tier's array has ``x`` on its **columns** and Taccel's has ``x`` on its **rows**, so the two arrays are transposes
    of one another — and the coordinate each hands the network at a given *physical* point is therefore the same one.
    What is not the same is the normal: both call ``(-d_dx, -d_dy, 1)`` over their own array, so on transposed arrays the
    result is this tier's normal with its first two components **swapped**. Emulated here on one physical deformation — a
    1 mm Gaussian dimple of 3 mm sigma, which is the shape a press makes — the two frames differ by up to **136.56 of
    255**, a mean of **7.04**, with **25.99 %** of pixels moving by more than 8.

    This tier sends the consistent pair, and that is a decision rather than an oversight: its coordinate is
    ``(column, row)`` and its first normal component is the slope along the columns, and the panel's rays, its markers and
    its picture are all drawn from that same grid. Following Taccel would mean the shading sits a quarter turn away from
    the press a reader can see, which is a *worse* picture even if it is the one the weights were fitted to — and its own
    results cannot arbitrate, because the pad is square and its rest state symmetric.
    """
    mlp = load_mlp(TACCEL_WEIGHTS, device="cuda:0")
    grid = PadGrid()
    coordinates = torch.from_numpy(grid.pixel_coordinates()).to("cuda:0")
    rows, columns = np.meshgrid(np.arange(grid.height), np.arange(grid.width), indexing="ij")
    x = (columns - (grid.width - 1) / 2.0) * grid.pixel_size
    y = (rows - (grid.height - 1) / 2.0) * grid.pixel_size
    dimple = 1.0e-3 * np.exp(-(x**2 + y**2) / (2 * (3.0e-3) ** 2))
    plane = torch.from_numpy(dimple.astype(np.float32)).to("cuda:0")

    ours = depth_to_normal(plane, grid.pixel_size)
    theirs = ours[..., [1, 0, 2]]
    assert not torch.allclose(ours, theirs), "the two pairings are not the same function of the same plane"

    answers = []
    for normal in (ours, theirs):
        with torch.no_grad():
            answers.append(mlp(normal.reshape(-1, 3), coordinates).reshape(grid.height, grid.width, 3).cpu().numpy())
    moved = np.abs(answers[0] - answers[1]) * 255.0
    assert float(moved.max()) == pytest.approx(136.56, rel=0.02)
    assert float(moved.mean()) == pytest.approx(7.04, rel=0.05)
    assert float((moved.max(-1) > 8).mean()) == pytest.approx(0.2599, rel=0.05)


def test_the_colour_frame_is_the_prints_edge_and_not_its_depth(rig) -> None:
    """**What the shipped weights' picture is a function of**, which decides what a colour frame can show at all.

    A flat face pressed into the gel makes a **plateau**: the depth plane is the print, filled, and the surface is tilted
    only where the gel bends into it — the print's rim. The checkpoint's input is the *normal* and the pixel's index and
    **no depth** (``in_len`` 9, ``input_depth`` False, read off ``n2rgb``'s own weights), so a picture drawn from it is a
    picture of the **tilt**: it shows the rim, and a print's interior — flat, and therefore at exactly the normal the pad
    has at rest — is invisible to it. Measured here on the shipped pad at the tier's own 400 x 400 grid, for a 0.5 mm
    half-press: the answer's magnitude correlates with the depth's **slope** at **r = +0.639** and with the depth itself
    at **r = -0.046**; the band where the depth runs between 5 % and 95 % of its peak is **20.87 %** of the view and
    carries **89.93 %** of the plane's slope.

    **And the rest state is not the reference photograph either.** A residual is a difference, so zero is the answer a
    picture at rest would ideally get: the shipped weights answer **4.61 of 255** on average and **29.7** at worst, which
    is why an untouched pad's frame is not the photograph it is drawn on. Both numbers are what a reader of a colour
    panel has to know before reading a picture as a contact: the *depth* plane is the read that shows a print, and a
    colour frame shows where the gel is bending.
    """
    mlp = load_mlp(TACCEL_WEIGHTS, device="cuda:0")
    reference = read_reference(TACCEL_REFERENCE, height=rig.grid.height, width=rig.grid.width)
    renderer = VbtsRenderer(rig, mlp=mlp, reference=reference, device="cuda:0")
    coordinates = torch.from_numpy(rig.grid.pixel_coordinates()).to("cuda:0")

    def painted(state) -> np.ndarray:
        """The answer's magnitude per pixel [-], the same read `VbtsRenderer.render` adds to the reference."""
        normal = torch.from_numpy(renderer.normals(state)).to("cuda:0")
        with torch.no_grad():
            answer = mlp(normal.reshape(-1, 3), coordinates)
        return answer.reshape(rig.grid.height, rig.grid.width, 3).abs().amax(-1).cpu().numpy()

    press = _press(rig, 0.5e-3, x=(0.0, 0.02))
    depth = renderer.depth(press)
    magnitude = painted(press)
    slope = np.hypot(*np.gradient(depth))
    assert 0.05 < (depth > 0.05 * depth.max()).mean() < 0.95, "the press is neither nothing nor the whole pad"
    assert float(np.corrcoef(magnitude.ravel(), slope.ravel())[0, 1]) == pytest.approx(0.639, abs=0.05), (
        "the picture follows the depth's slope"
    )
    assert abs(float(np.corrcoef(magnitude.ravel(), depth.ravel())[0, 1])) < 0.2, (
        "and it does not follow the depth, which is the read a depth plane is"
    )
    band = (depth > 0.05 * depth.max()) & (depth < 0.95 * depth.max())
    assert (band.mean()) == pytest.approx(0.2087, rel=0.05), "the rim is a fifth of the view"
    assert float(slope[band].sum() / slope.sum()) == pytest.approx(0.8993, rel=0.02), "and it is where the gel bends"

    rest = np.abs(renderer.render(PadState.at_rest(rig)).astype(np.float64) - reference * 255.0)
    assert float(rest.mean()) == pytest.approx(4.61, rel=0.1), "a picture at rest is not the reference photograph"
    assert float(rest.max()) == pytest.approx(29.7, rel=0.1)


def test_the_picture_follows_the_states_own_tilt(rig) -> None:
    """A tilted coat draws a different picture, and exactly where the tilt is: the band between the two halves.

    This is the end-to-end claim a *port* has to make and a depth plane alone does not: the frame is the reference
    photograph plus a residual that is a function of the deformations the ray cast found. The network's gain is two and
    the tilt the case above measured is 0.187, so the band's deepest residual is 0.374 — under the clamp, which the last
    assertion checks rather than assumes, and the reference is a flat 0.5 so a red channel of 128 is a residual of zero.

    **The band is as wide as the coat's own triangles and not a pixel.** A pixel's normal is now the blend of the three
    vertices of the triangle it hit, so a step in the coat's own vertices tilts every triangle that touches one of them —
    28 of this grid's 32 columns, where reading the tilt off the depth plane put it in a two-pixel gradient. That width
    is the mesh, and it is the same property that makes a coarse coat photograph smoothly
    (:func:`test_a_coarse_coat_photographs_smoothly_because_the_normal_is_the_coats_own`).
    """
    from dataclasses import replace

    grid = PadGrid(width=32, height=32, pixel_size=1.0e-3)
    reference = np.full((32, 32, 3), 0.5, dtype=np.float32)
    renderer = VbtsRenderer(replace(rig, grid=grid), mlp=_tilt_network(), reference=reference, device="cuda:0")
    rest = renderer.render(PadState.at_rest(rig))
    assert np.array_equal(rest, np.full((32, 32, 3), 128, dtype=np.uint8)), "a flat coat has no x-tilt at all"

    tilted = renderer.render(_press(rig, 1.0e-3, x=(0.0, 0.02)))
    changed = np.argwhere(tilted[..., 0] != 128)
    assert changed.size, "the band between the raised half and the rest is a tilt, so a non-zero residual"
    columns = np.unique(changed[:, 1])
    assert columns.min() <= 15 <= columns.max(), "the band straddles the pad's middle, where the press starts"
    assert abs(float(columns.mean()) - 15.5) <= 3.0, "and it is centred there, rather than spilling to one side"
    assert 128 < int(tilted[..., 0].max()) < 255, "the band is a residual and not a clamp, so the gain is the stated one"
    assert (tilted[..., 1] == 128).all() and (tilted[..., 2] == 128).all(), "only the channel the network was given"


def _bump(rig, *, depth: float, sigma: float) -> PadState:
    """Returns the coat raised by a smooth Gaussian — a press with a closed form and no solver in it."""
    state = PadState.at_rest(rig)
    vertices = np.asarray(state.vertices, dtype=np.float64).copy()
    local = rig.mesh.vertices
    coat = rig.fabrication.coat
    vertices[coat, 2] += depth * np.exp(-(local[coat, 0] ** 2 + local[coat, 1] ** 2) / (2.0 * sigma**2))
    return PadState(pad_frame=state.pad_frame, vertices=vertices.astype(np.float32))


@needs_the_checkpoint
def test_a_coarse_coat_photographs_smoothly_because_the_normal_is_the_coats_own(rig) -> None:
    """The measurement behind drawing a picture from the coat's own normals instead of the depth plane's.

    The shipped coat is 43 vertices and 59 triangles whose median edge is 7.967 mm across a 31.671 mm picture, so a
    normal read off the depth plane is one value over each flat facet and jumps where two meet — a picture drawn from it
    is a mosaic with one colour per facet. The surface's own normal is the mesh's, blended across the triangle a ray hit.
    This measures the difference on one smooth press — a 0.5 mm Gaussian bump of 9 mm sigma, which needs no solver
    because the case is about the renderer and not the elastomer — on the shipped checkpoint and reference.

    Measured: the largest step between neighbouring pixels' normals falls from **0.01876** of a unit normal to
    **0.00031**, and the picture's pixels whose colour steps by more than 4 of 255 from **0.286 %** to **0.021 %**. That
    is the same order as replacing the gel with Taccel's finest — **53** times the particles and a **58** times larger
    asset, with every measured number in `docs/04-hardware` §14 re-fitted — bought instead with a gather over the coat's
    43 vertices. The wider tilt band in `test_the_picture_follows_the_states_own_tilt` is the other side of it.
    """
    mlp = load_mlp(TACCEL_WEIGHTS, device="cuda:0")
    reference = read_reference(TACCEL_REFERENCE, height=rig.grid.height, width=rig.grid.width)
    renderer = VbtsRenderer(rig, mlp=mlp, reference=reference, device="cuda:0")
    state = _bump(rig, depth=0.5e-3, sigma=9.0e-3)
    plane_depth = renderer.depth(state)
    coat = renderer.normals(state)
    plane = depth_to_normal(torch.from_numpy(plane_depth).to("cuda:0"), rig.grid.pixel_size).cpu().numpy()
    coordinates = torch.from_numpy(rig.grid.pixel_coordinates()).to("cuda:0")

    def step(field: np.ndarray) -> float:
        """The largest jump one pixel's normal makes to its neighbour's, over both axes."""
        return max(
            float(np.abs(np.diff(field[..., 0], axis=1)).max()),
            float(np.abs(np.diff(field[..., 1], axis=0)).max()),
        )

    def painted(normal: np.ndarray) -> np.ndarray:
        """The picture this renderer's own network draws from a normal field, on the shipped reference."""
        with torch.no_grad():
            answer = mlp(
                torch.from_numpy(normal).to("cuda:0").reshape(-1, 3),
                coordinates,
                torch.from_numpy(plane_depth).to("cuda:0").reshape(-1),
            )
        inside = np.clip(reference + answer.reshape(rig.grid.height, rig.grid.width, 3).cpu().numpy(), 0.0, 1.0)
        return (inside * 255.0).round()

    def stepped(image: np.ndarray) -> float:
        """The share of the picture's pixels [%] whose colour steps by more than 4 of 255 from a neighbour's."""
        return 100.0 * float((np.hypot(*np.gradient(image.mean(axis=-1))) > 4.0).mean())

    assert np.array_equal(painted(coat).astype(np.uint8), renderer.render(state)), (
        "this is the normal the renderer draws from, not a second reading of the same press"
    )
    assert step(plane) == pytest.approx(0.01876, rel=0.05)
    assert step(coat) == pytest.approx(0.00031, rel=0.05)
    assert stepped(painted(plane)) == pytest.approx(0.286, rel=0.1)
    assert stepped(painted(coat)) == pytest.approx(0.021, rel=0.3)


def test_the_markers_are_recovered_in_the_pads_own_frame(rig) -> None:
    """A marker is a point on the coat, so a rendered overlay needs it back in the frame the grid is stated in."""
    renderer = VbtsRenderer(rig, device="cuda:0")
    markers = renderer.markers(PadState.at_rest(rig))
    assert markers.shape == (64, 3)
    assert markers[:, 2] == pytest.approx(np.zeros(64), abs=1e-6), "the rest grid is printed on the contact face"
    assert np.abs(markers[:, :2]).max() == pytest.approx(0.0133, rel=1e-6)
    moved = renderer.markers(_press(rig, 1.0e-3))
    assert (moved[:, 2] > 0).any()


def test_a_renderer_with_half_a_pipeline_is_refused(rig) -> None:
    """A network with no reference picture has nothing to add its residual to, and that is said where it is built."""
    with pytest.raises(ValueError) as refused:
        VbtsRenderer(rig, mlp=VbtsMlp(in_len=9), device="cuda:0")
    assert "residual against" in str(refused.value)
    with pytest.raises(ValueError):
        VbtsRenderer(rig, reference=np.zeros((400, 400, 3), dtype=np.float32), device="cuda:0")

    depth_only = VbtsRenderer(rig, device="cuda:0")
    with pytest.raises(ValueError) as refused:
        depth_only.render(PadState.at_rest(rig))
    assert "depth plane and nothing else" in str(refused.value)
