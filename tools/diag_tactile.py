"""Press a gel pad in Newton and draw it: the depth plane a pad's press produces, and what one costs to draw.

This is the tool that measures a tactile sensor's two numbers. A pad is a *soft body*, so its picture cannot be taken by
the tracer — the tracer's BVH is built over rigid shapes and a gel's surface is a function of an integrated particle
state — and this runs the whole path instead: a Newton model with one pad and one kinematic indenter, a VBD solve, the
particles gathered into a :class:`~hardware.sensors.vbts.PadState`, and a ray cast at the deformed coat. What it writes
is that sensor's own output, the **depth plane**, which is what a study reads and what a colour network is a function of.

::

    python tools/diag_tactile.py --pad franka_pad_lattice --out runs/tactile --push-mm 2.0 --frames 30

What it reports, and why each number is here rather than in a document:

* **the indentation a push produces.** A 2 mm push indents the coat **0.0562 mm** at the defaults, because the contact
  spring carries all but a twentieth of the **0.5 mm** overlap the closed standoff makes before the elastomer does — so a
  study fits ``GEL_CONTACT_PRESSURE`` against a real sensor rather than reading anything into an indentation.
* **what one frame costs.** The ray cast is a kernel over the grid and the network is a host-side forward pass; the two
  are timed apart, because the grid is chosen against the first and the second is what makes a pad expensive. A pad must
  land in the tracer's own order — **0.6-0.7 ms per camera per environment per step** (`docs/04-hardware` §4) — or its
  grid has to shrink. **A cast at the shapes is a multiple of that and not a few percent above it**, and the line
  :func:`_query_report` prints is why: `newton.intersect_ray` costs the same for **one** ray as for 160,000, so what a
  `shapes` cast pays is newton's own Python a call rather than anything the grid can be resized out of.
* **the depth plane it drew**, as a PNG on the grid's own ``depth_clip``, so a press can be *looked at* rather than only
  summarized.
* **what the plane reads at a contact boundary.** The indenter is a flat square press with no tilt
  (:data:`INDENTER_HALF`), so its own edge is the only boundary in the plane: the step the plane makes across that
  column, against the step it makes anywhere and against the press's own peak, is this sensor's resolution of a *shape*.
  It is the number an object's size cannot move, and the reason a pad's picture carries *where* and *how hard* it is
  pressed rather than the silhouette of what pressed it (`docs/04-hardware` §14.4).
* **the tilt the network is handed, and what the picture did with it.** A colour frame is a residual against a reference
  photograph, so the number that decides whether a press moves it is the *normal* — and which normal is a decision the
  tier makes: the coat's own, blended across the triangle each ray hit, or the depth plane's, which is one value over
  every flat facet and steps at its edges. This prints the tilt the picture was drawn from beside the plane's own
  reading and the step between the two — **on the mesh alone**, because that field is the mesh's and needs no network.
* **what the other surface the same press is reads.** ``--cast-at`` selects what the rays meet — the pad's **coat**, the
  tier's own, or the model's **shapes**, which is the object a camera standing inside the gel would see
  (`docs/04-hardware` §14.9) — and the two planes are then printed beside each other, because the number that says
  whether casting at the object bought anything is their *difference* and neither alone shows it. **The indenter has to
  travel past the contact face for the object to be inside the gel at all**: the press below reaches it at
  ``--push-mm 3.0``, and a push of 2.0 leaves the object's own face exactly on the contact face, where a plane cast at
  it is the same zeros a pad at rest reads. A cast at the model's shapes is also the one that has to *park* the indenter
  before the rest reading means anything: the object is a body of the same model and is still where the press left it.
  Both casts are built whichever one is asked for, because both planes are reported and a sight built for one of them
  prints the other one's plane under its name.

The pad's asset is the one this repository ships, or any other in its format; ``--mlp`` and ``--reference`` add the colour
network on top, which is what turns the depth plane into the picture a policy would read.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import newton  # noqa: E402
from deps.newton_pad import VBD_ITERATIONS, particle_contact_buffer  # noqa: E402
from hardware.sensors.gel import GelMaterial, add_gel_pad, apply_gel_contacts  # noqa: E402
from hardware.sensors.pad import PadGrid, read_pad  # noqa: E402
from hardware.sensors.tactile_constants import PAD_CAST_COAT, PAD_CAST_SHAPES, PAD_CASTS  # noqa: E402
from hardware.sensors.vbts import PadState, VbtsRenderer, depth_to_normal, load_mlp, read_reference  # noqa: E402
from hardware.sensors.vbts_scene import ShapesSight  # noqa: E402

HALF_TURN: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
"""The pose the pad is simulated at [-], as a quaternion ``(x, y, z, w)``: a half turn about ``x``.

Which puts the pad's contact face at the origin **facing up**, so an indenter descending from above presses the coat
rather than the mounting face. A literal rather than a call, because this module is imported by a test that only wants
its parser (`tests/test_examples.py`) and an import that runs the device is an import that costs every process.
"""

INDENTER_HALF: float = 0.008
"""Half-width of the flat indenter the press is made with [m]: a **16 mm** square, square on the coat.

It is the simplest press this sensor can be given — one flat face, normal to the pad's own axis, no tilt and no second
contact — so the *only* boundary in the plane it makes is the indenter's own edge, at ``+/-`` 16 mm / 2 from the pad's
axis. That is what makes this press the one to read the sensor's resolution off: whatever the indentation is at 8 mm to
either side of the axis **is** the contact boundary, and the plane's step across those two columns is the sharpest edge
this sensor can be shown.
"""


def _frame() -> np.ndarray:
    """Returns the pad-to-world transform the body is added with [-], which is what places the ray grid too."""
    frame = np.eye(4)
    frame[:3, :3] = np.asarray(wp.quat_to_matrix(wp.quat(*HALF_TURN))).reshape(3, 3)
    return frame


def _press(rig, *, push_mm: float, frames: int, dt: float) -> tuple[PadState, float, Any, Any]:
    """Builds one pad and one kinematic indenter, drives the indenter into the coat, and returns the solved state.

    Returns:
        ``(state, seconds, model, newton_state)``: the pad's render state after the press, how long the solve took [s],
        and the built model with the state it was left in — which is what a cast at the *object* is handed, because the
        indenter is a shape of that model and the gel is not.
    """
    material = GelMaterial.from_young()
    spacing = rig.contact_spacing()
    builder = newton.ModelBuilder()
    pad = add_gel_pad(
        builder, rig, rot=HALF_TURN, material=material
    )
    finger = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.006), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(
        body=finger,
        hx=INDENTER_HALF,
        hy=INDENTER_HALF,
        hz=0.004,
        cfg=newton.ModelBuilder.ShapeConfig(
            mu=1.0,
            ke=material.contact_ke(spacing),
            kd=material.contact_ke(spacing) * material.soft_contact_kd,
        ),
    )
    builder.color()
    model = builder.finalize()
    apply_gel_contacts(model, material, spacing)
    solver = newton.solvers.SolverVBD(
        model=model,
        iterations=VBD_ITERATIONS,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=particle_contact_buffer(model),
    )
    states = [model.state(), model.state()]
    rest = states[0].particle_q.numpy().copy()
    control, contacts = model.control(), model.contacts()
    started = time.perf_counter()
    for frame in range(frames):
        bottom = 0.002 - min(frame, frames - 5) / (frames - 5) * push_mm * 1e-3
        states[0].body_q.assign(np.array([[0.0, 0.0, bottom + 0.004, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        for _ in range(10):
            states[0].clear_forces()
            model.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, dt)
            states[0], states[1] = states[1], states[0]
    wp.synchronize()
    seconds = time.perf_counter() - started
    moved = np.linalg.norm(states[0].particle_q.numpy() - rest, axis=1)
    return pad.pad_state(states[0].particle_q, _frame()), float(moved[rig.fabrication.coat].max()), model, states[0]


def _timed(call, repeats: int) -> float:
    """Returns the mean wall time of one call [ms], with the device synchronized around the loop."""
    import torch

    call()
    wp.synchronize()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        call()
    wp.synchronize()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / repeats * 1e3


def main(argv: list[str] | None = None) -> int:
    """Presses a pad, draws its depth plane, and reports what the press and the frame cost.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` when a frame was drawn, ``1`` when the pad asset could not be read.
    """
    parser = argparse.ArgumentParser(prog="python tools/diag_tactile.py", description=__doc__.splitlines()[0])
    parser.add_argument("--pad", default="franka_pad_lattice", help="a pad asset, by name or by path")
    parser.add_argument(
        "--cast-at",
        default=PAD_CAST_COAT,
        choices=list(PAD_CASTS),
        help="what the pad's rays are cast at: its own coat, or the model's shapes",
    )
    parser.add_argument("--out", default="runs/tactile", help="where the frames are written")
    parser.add_argument("--push-mm", type=float, default=2.0, help="how far the indenter travels into the coat [mm]")
    parser.add_argument("--frames", type=int, default=30, help="control steps the press is applied over")
    parser.add_argument("--dt", type=float, default=1.0 / 2400.0, help="one substep [s]")
    parser.add_argument("--cost-repeats", type=int, default=20, help="frames timed for the cost report")
    parser.add_argument("--device", default="cuda:0", help="the warp device to cast on")
    parser.add_argument("--mlp", default="", help="the colour network's checkpoint, or empty for the depth plane alone")
    parser.add_argument("--reference", default="", help="the rest-state picture the network is a residual against")
    args = parser.parse_args(argv)

    try:
        rig = read_pad(args.pad)
    except (OSError, ValueError) as refused:
        print(f"not a pad asset: {refused}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    state, indentation, model, newton_state = _press(rig, push_mm=args.push_mm, frames=args.frames, dt=args.dt)
    print(
        f"pad {rig.name}: {rig.mesh.n_vertices} particles, {rig.mesh.n_tets} tets, "
        f"{rig.coat_faces.shape[0]} coat triangles, grid {rig.grid.width}x{rig.grid.height} "
        f"at {rig.grid.pixel_size * 1e6:.4f} um/px over {rig.grid.extent[0] * 1e3:.2f} mm"
    )
    print(f"press {args.push_mm:.3f} mm over {args.frames} steps at {args.dt:.6g} s: coat moved {indentation * 1e3:.4f} mm")

    # **The other surface the same press is**, which is the whole subject of a cast: the two planes are one grid, one
    # lens and one instant, and they differ only in what the rays met. A reader gets both or neither — the number that
    # says whether casting at the object bought anything is the *difference*, and it is not visible in either alone.
    renderer, beside_renderer, other = _renderers(
        rig, model, lambda: newton_state, cast_at=args.cast_at, device=args.device
    )
    depth = renderer.depth(state)
    _write_depth(depth, rig.grid.depth_clip, out / f"{rig.name}_depth.png")
    inside = depth > 1e-6
    print(
        f"{args.cast_at} plane: max {depth.max() * 1e3:.4f} mm, mean {depth.mean() * 1e3:.4f} mm, "
        f"{int(inside.sum())} of {rig.grid.n_pixels} pixels off the rest plane "
        f"({100.0 * inside.sum() / rig.grid.n_pixels:.2f}%)"
    )
    print(_boundary_report(depth, rig.grid, INDENTER_HALF))

    beside = beside_renderer.depth(state)
    print(
        f"  the same press cast at the {other}: max {beside.max() * 1e3:.4f} mm, mean {beside.mean() * 1e3:.4f} mm, "
        f"{100.0 * (beside > 1e-6).mean():.2f}% off the rest plane; the two differ by "
        f"{np.abs(depth - beside).mean() * 1e3:.4f} mm on average"
    )

    raycast = _timed(lambda: renderer.depth(state), args.cost_repeats)
    beside_cost = _timed(lambda: beside_renderer.depth(state), args.cost_repeats)
    # **A pad at rest is a pad with nothing in it**, and a cast at the model's shapes makes that a statement about the
    # *scene*: the indenter is a body of the same model and is still where the press left it, so it is parked where the
    # press began before the rest reading is taken. A coat cast has nothing to park — the gel's own rest shape is what
    # it casts, and the model does not enter into it.
    if args.cast_at == PAD_CAST_SHAPES:
        parked = newton_state.body_q.numpy().copy()
        parked[0] = np.array([[0.0, 0.0, 0.006, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)[0]
        newton_state.body_q.assign(parked)
    rest_depth = renderer.depth(PadState.at_rest(rig, _frame()))
    print(
        f"at rest: max {rest_depth.max() * 1e3:.6f} mm (float32 rounding); {raycast:.3f} ms per ray cast, "
        f"{beside_cost:.3f} ms for the {other} one"
    )
    print(_query_report(model, rig.grid, repeats=args.cost_repeats, device=args.device))
    print(_normal_report(renderer, depth, state, peak=float(depth.max())))

    if args.mlp and args.reference:
        import torch

        mlp = load_mlp(args.mlp, device=args.device)
        reference = read_reference(args.reference, height=rig.grid.height, width=rig.grid.width)
        coloured = VbtsRenderer(rig, mlp=mlp, reference=reference, sight=sight, device=args.device)
        image = coloured.render(state)
        _write_rgb(image, out / f"{rig.name}_vbts.png")
        drawn = image.astype(np.int16)
        rest_image = (np.clip(reference, 0.0, 1.0) * 255.0).round().astype(np.int16)
        moved = np.abs(drawn - rest_image)
        print(
            f"picture: mean {moved.mean():.2f} of 255, at most {moved.max()} of 255 from the reference photograph, "
            f"{100.0 * (moved.max(axis=-1) > 8).mean():.2f}% of pixels changed by more than 8"
        )
        frame = _timed(lambda: coloured.render(state), args.cost_repeats)
        print(
            f"colour: {frame:.3f} ms per frame, of which {raycast:.3f} ms is the ray cast and "
            f"{frame - raycast:.3f} ms the network and the plane; wrote {rig.name}_vbts.png"
        )
        print(f"  the tracer draws a camera frame in 0.6-0.7 ms per environment per step (docs/04-hardware §4)")

    print(f"wrote {out / f'{rig.name}_depth.png'}")
    return 0


def _renderers(
    rig, model: Any, state_of: Any, *, cast_at: str, device: str
) -> tuple[VbtsRenderer, VbtsRenderer, str]:
    """Returns the two casts of one press — the one asked for, the other one, and the other one's name.

    **Both planes are reported whichever one was asked for**, so both casts have to be built whichever one was asked
    for: a sight is a handle over the model and allocates nothing until it is cast at, and building one only for
    ``shapes`` is what made the default ``coat`` run print the coat's own plane twice under the shapes' name — measured,
    two identical maxima and a difference of **0.0000 mm** on average.

    Args:
        rig: The pad.
        model: The built model, which is what a cast at the shapes is handed.
        state_of: A callable returning the state the sight refits its BVH against.
        cast_at: Which of :data:`hardware.sensors.tactile_constants.PAD_CASTS` was asked for.
        device: The warp device to cast on.

    Returns:
        ``(renderer, beside, other)``: the cast asked for, the other one, and the name of the other one.
    """
    shapes = ShapesSight(model, state_of, device=device)
    other = PAD_CAST_SHAPES if cast_at == PAD_CAST_COAT else PAD_CAST_COAT
    return (
        VbtsRenderer(rig, sight=shapes if cast_at == PAD_CAST_SHAPES else None, device=device),
        VbtsRenderer(rig, sight=shapes if other == PAD_CAST_SHAPES else None, device=device),
        other,
    )


def _query_report(model: Any, grid: PadGrid, *, repeats: int, device: str) -> str:
    """Returns what :func:`newton.intersect_ray` costs **on its own**, at this grid and at one ray, as one line.

    This is the number that says what a cast at the shapes is left with, and it is not the query. The two calls below
    differ by **160,000 rays** and cost the same — measured **4.101 ms** for the grid against **4.002 ms** for a single
    ray — so what a cast pays is newton's own Python per call, which is the reason a `shapes` cast is a multiple of a
    coat cast rather than a few percent above it. The coat's own cast is a kernel this repository launches itself
    (:func:`hardware.sensors.vbts_cast.raycast_depth_kernel`) and pays nothing of the kind.

    Args:
        model: The built model whose shapes are cast.
        grid: The grid whose rays are cast, which is the count the two calls differ by.
        repeats: How many calls each one is timed over.
        device: The warp device the rays are held on.

    Returns:
        The line to print.
    """
    origins, directions = grid.rays()
    costs: list[float] = []
    for count in (int(grid.n_pixels), 1):
        held = {
            "origins": wp.array(np.ascontiguousarray(origins[:count]), dtype=wp.vec3, device=device),
            "directions": wp.array(np.ascontiguousarray(directions[:count]), dtype=wp.vec3, device=device),
            "worlds": wp.zeros(count, dtype=wp.int32, device=device),
            "distance": wp.zeros(count, dtype=wp.float32, device=device),
        }
        costs.append(
            _timed(
                lambda held=held: newton.intersect_ray(
                    model,
                    ray_origins=held["origins"],
                    ray_directions=held["directions"],
                    ray_worlds=held["worlds"],
                    out_dist=held["distance"],
                ),
                repeats,
            )
        )
    return (
        f"newton.intersect_ray on its own: {costs[0]:.3f} ms for {int(grid.n_pixels)} rays against {costs[1]:.3f} ms "
        f"for 1 — its own Python a call, which is what a shapes cast costs and what a coat cast does not"
    )


def _normal_report(renderer: VbtsRenderer, depth: np.ndarray, state: PadState, *, peak: float) -> str:
    """Returns what the coat's own normals read beside the depth plane's, as the line this tool prints.

    **The coat's normal field is the mesh's, not the network's**, so it is measured here rather than behind the
    checkpoint a colour frame needs: the renderer blends the normals at the three vertices of the triangle a ray hit, and
    a normal read off the *plane* is one value over each flat facet. Read beside each other on the same press, the two
    steps are this sensor's resolution of a *slope* — and the facet the blend spans is the coat's own triangle.

    Args:
        renderer: A renderer for the rig being pressed, with or without a colour network.
        depth: The depth plane the same state cast [m].
        state: The pad's render state, which is what the coat's normals are read from.
        peak: The plane's own deepest reading [m], which is what a tilt is read against.

    Returns:
        The line to print.
    """
    import torch

    # On the host: the plane is already a host array, and the difference this reads is a step between neighbours.
    plane = depth_to_normal(torch.from_numpy(depth), renderer.grid.pixel_size).numpy()
    if renderer.sight is not None:
        # **A cast at the model's shapes has no mesh here to blend over**, so the plane's own reading *is* the normal a
        # picture is handed — and printing the two side by side would show one number twice (`vbts_render._cast`).
        return (
            f"plane normals: the largest tilt is {np.abs(plane[..., :2]).max():.5f} of a unit normal on a "
            f"{peak * 1e3:.4f} mm press, and it steps {np.abs(np.diff(plane[..., 0], axis=1)).max():.5f} of a unit "
            f"normal between neighbours — the object's own edge, on a cast that has no coat to blend at "
            f"({renderer.grid.extent[0] * 1e3:.2f} mm of picture)"
        )
    normal = renderer.normals(state)
    coated = int(renderer.rig.fabrication.coat.sum()) if hasattr(renderer, "rig") else 0
    return (
        f"coat normals: the largest tilt is {np.abs(normal[..., :2]).max():.5f} of a unit normal on a "
        f"{peak * 1e3:.4f} mm press; the coat's own normals step {np.abs(np.diff(normal[..., 0], axis=1)).max():.5f} "
        f"of a unit normal between neighbours, where the depth plane's step "
        f"{np.abs(np.diff(plane[..., 0], axis=1)).max():.5f} — a gather over {coated} coated vertices and "
        f"{renderer.grid.extent[0] * 1e3:.2f} mm of picture"
    )


def _write_depth(depth: np.ndarray, clip: float, path: Path) -> None:
    """Writes a depth plane as an 8-bit grey image on the grid's own clip [m], so a press can be looked at."""
    from PIL import Image

    scaled = np.clip(depth / clip, 0.0, 1.0)
    Image.fromarray((scaled * 255.0).round().astype(np.uint8)).save(path)


def _boundary_report(depth: np.ndarray, grid: PadGrid, half: float) -> str:
    """Returns what one press's own contact boundary reads as, as the line this tool prints.

    The step is taken at the **indenter's own** edge column rather than at the plane's largest step, because the largest
    step is wherever the deformation happens to be steepest and says nothing about an object. Read beside the press's
    own peak, the number is this sensor's resolution of a *shape*: the boundary the object owns, against the field the
    gel makes of it. The two shares are the same statement in area — what the object covers of the picture, against what
    reads above half the press.

    Args:
        depth: The depth plane, ``(height, width)`` [m].
        grid: The grid it was cast at, which is what turns the indenter's half-width into a column.
        half: The indenter's half-width [m].

    Returns:
        The line to print.
    """
    width = depth.shape[1]
    edge = (width - 1) / 2.0 + half / grid.pixel_size
    column = min(max(int(np.floor(edge)), 0), width - 2)
    across = float(np.abs(np.diff(depth[:, column : column + 2], axis=1)).max())
    anywhere = float(max(np.abs(np.diff(depth, axis=1)).max(), np.abs(np.diff(depth, axis=0)).max()))
    peak = float(depth.max())
    above = int((depth > 0.5 * peak).sum())
    footprint = (2.0 * half) ** 2 / (grid.extent[0] * grid.extent[1])
    return (
        f"contact boundary: the {2.0 * half * 1e3:.1f} mm indenter's own edge falls between columns {column} and "
        f"{column + 1} of {width}, where the plane steps {across * 1e3:.4f} mm against the {anywhere * 1e3:.4f} mm it "
        f"steps anywhere and a {peak * 1e3:.4f} mm peak; {above} of {depth.size} pixels read above half the peak "
        f"({100.0 * above / depth.size:.2f}%) for an object that is {100.0 * footprint:.2f}% of the picture"
    )


def _write_rgb(image: np.ndarray, path: Path) -> None:
    """Writes a rendered colour frame, which is already 8-bit RGB."""
    from PIL import Image

    Image.fromarray(image).save(path)


if __name__ == "__main__":
    raise SystemExit(main())
