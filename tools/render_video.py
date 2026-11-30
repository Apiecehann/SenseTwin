"""Render a video of a run: what the scripted expert actually does, frame by frame.

**Why this is a software renderer.** The camera tier renders too (`tools/diag_camera.py`, `docs/04-hardware` §4),
and this draws something the camera cannot: the simulation **state** — the collision meshes the physics uses,
placed by the live body poses, with the forces annotated. For diagnosing a grasp that is the more useful picture: a
photograph shows you a cup, this shows you a *pose and a force*. It also needs no renderer, no camera sensor and no
scene prims, so it works on a state-only task and on a run recorded before any camera existed. What it draws is the
*physics* rather than a picture, while the sensor's frames are what the task's own cameras saw and become a video
(`docs/07-visualization` §8).

**What this renderer will not tell you.** Its meshes come from the USD, its poses from the simulator, and the two are
joined by a prim path. When that path is wrong the renderer does not raise, it draws something else, and the picture
still looks like a plausible scene — which is the worst possible failure mode for a diagnostic. That has happened once,
and it cost several rounds: the cup was read from the *cached layer*, whose default prim is `cup_yellow`, so the `/cup`
lookup found nothing, and the fallback proxy cylinder was drawn centred on its origin at a reference cup's base-origin
pose. The recorded videos showed a cup whose lower 43 mm were below the table top, and it was reported as the cup being
stuck in the ground. It was never in the ground. The cup is now read from the same wrapper the simulator spawns, the
fallback is loud, and `tests/tools/test_render_video.py` pins the frame.

It runs the scripted controller and writes an `.mp4` (and the individual frames, so a still can be pulled without a video
tool). Non-finite states are drawn rather than skipped, because "the physics left the representable range" is an outcome
worth seeing.

**And `--frames` is an upper bound rather than a promise.** A scripted cycle can command a pose its own arm cannot solve,
and the step it does that on moves between runs, so the recording stops where its picture does and keeps the frames it
drew: a traceback there would throw away a whole video for the sake of a frame number. `--episodes` is the other end of
the same rule, and the two together are what makes a recording exactly one run.

Usage::

    python tools/render_video.py                                   # the scripted expert, on the task's own object
    python tools/render_video.py --horizon 8.0                     # the same run, cut where the registered task cuts it
    python tools/render_video.py --grasp-z 0.0700 --frames 200     # a specific grasp height
    python tools/render_video.py --controller teleport --out runs/videos/teleport.mp4
    python tools/render_video.py --stride 2 --fps 15               # a shorter, faster video
    python tools/render_video.py --freeze-after-close              # the arm pinned at the end of the close
    python tools/render_video.py --freeze-after-steps 115          # ... or at a control step, for a sheet with gel pads
    python tools/render_video.py --cup-spawn-mode usd --episodes 1 # the reference truncated-cone cup instead
    python tools/render_video.py --views wrist --frames 300        # only the eye-in-hand view
    python tools/render_video.py --views scene --frames 300        # only the fixed view of the table
    python tools/render_video.py --views wrist,scene               # both, which is what the task config ships
    python tools/render_video.py --horizon 22 --episodes 1 --physics-preset approximate
                                                                   # the task's own episode, its own views

**What lives where.** This file is the tool's face: ``main`` keeps the stages of a recording in their order and calls
each one, ``build_parser`` keeps the flags, and the siblings beside it hold the work by subject --
``tools/render_video_assets`` the meshes and the object the scene spawned, ``tools/render_video_pads`` the pad gels and
panels, ``tools/render_video_annotations`` the banner, the captions and the notice, ``tools/render_video_panels``
which panels are drawn and through which lens, ``tools/render_video_run`` the config, the environment and the freeze,
and ``tools/render_video_loop`` the frame loop itself. Every name that was importable from here before the split still
is: the tool's own imports are kept, and everything that moved is re-exported below.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assets.registry import cup_rigid_usd_path, franka_usd_path  # noqa: E402
from hardware.kinematics import quat_to_matrix, rotation_vector  # noqa: E402
from hardware.sensors.camera import (  # noqa: E402
    FRAME_ABSOLUTE,
    ROBOT_PRIM_NAME,
    CameraMount,
    CameraPose,
    bind_segments,
    camera_mounts,
)
from hardware.sensors.lens import MODE_ORTHOGRAPHIC, LensModel  # noqa: E402
from hardware.sensors.pad import outward_faces  # noqa: E402
from hardware.sensors.tactile import pad_colour, pad_depth, pad_flow, pad_markers, tactile_entity_name  # noqa: E402
from runtime.cfg import PHYSICS_PRESETS, InstanceCfg, InstanceSpecError  # noqa: E402
from tools.lens_options import add_lens_arguments  # noqa: E402
from visualization.software import (
    BACKGROUND,
    Camera,
    Mesh,
    Placed,
    Scene,
    render_frame,
    side_by_side,
)

from tools.render_video_annotations import (  # noqa: E402
    decompose_in_hand,
    hold_the_control_rate,
    renderer_notice,
    rigid_solver_cfg,
    solver_banner,
    view_caption,
)
from tools.render_video_assets import (  # noqa: E402
    COLOURS,
    MAX_TRIANGLES,
    ROBOT_BODIES,
    TABLE_POSITION,
    TABLE_SIZE,
    bounds_box,
    box_mesh,
    cylinder_mesh,
    load_assets,
    load_scene,
    mesh_from_usd,
)
from tools.render_video_loop import output_paths, render_frames  # noqa: E402
from tools.render_video_pads import (  # noqa: E402
    PAD_DEPTH_COLOUR,
    PAD_GEL_COLOUR,
    PAD_MARGIN,
    PAD_MARKER_COLOUR,
    PAD_MARKER_SPAN,
    PAD_SCALE_MM,
    pad_gel_mesh,
    pad_panel,
)
from tools.render_video_panels import (  # noqa: E402
    _mount_pose,
    _rigid_body,
    coefficients,
    pad_names,
    panel_lens,
    resolve_panels,
    video_overrides,
    view_names,
)
from tools.render_video_run import (  # noqa: E402
    FrozenArm,
    build_config,
    build_run,
    resolve_instruments,
)


def build_parser() -> argparse.ArgumentParser:
    """Returns the tool's argument parser.

    Separate from :func:`main` so the *defaults* are testable without building a simulator: the two that matter are the
    object and the horizon, and both of them default to "whatever the task config says" rather than to a value of this
    tool's own. A recording that silently picks a different object than the run it claims to show is the same class of
    error as the mesh-read-from-the-wrong-layer artefact this file's tests exist for.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Derived from the enum rather than listed: a hand-written pair of choices leaves a new spawn mode unusable by this
    # tool while every other consumer already knows about it.
    from tasks.move_cup.assets import CupSpawnMode

    parser.add_argument("--controller", default="scripted", choices=("scripted", "teleport", "zero"))
    parser.add_argument(
        "--cup-spawn-mode",
        default=None,
        choices=[str(mode) for mode in CupSpawnMode],
        help="what to put on the table; the default is whatever the task config itself ships, so a recording cannot "
        "disagree with the task about which object is being moved: the sheet's own `cup_spawn_mode` when "
        "--task-config names one, and the play config's otherwise",
    )
    parser.add_argument("--approach", default="top", choices=("top", "side"))
    parser.add_argument(
        "--freeze-after-close",
        default=False, action=argparse.BooleanOptionalAction,
        help="pin the arm the instant the close ends and hold the width it reached, so the object's only remaining "
        "influences are gravity and the two pads (the control case); scripted controller only",
    )
    parser.add_argument(
        "--freeze-after-steps",
        type=int,
        default=None,
        help="pin the arm and the gripper at this control step (1-based), which is the trigger a sheet carrying gel pads "
             "needs: what touches the object is a pad, no contact sensor reports it, so such a sheet's close phase never "
             "ends and --freeze-after-close never fires. On the shipped tactile sheet 115 is 11-17 control steps after "
             "the pads meet the benchmark cube; scripted controller only",
    )
    parser.add_argument("--grasp-z", type=float, default=None, help="grasp height above the cup's origin [m]")
    parser.add_argument(
        "--condim",
        type=int,
        default=None,
        help="contact dimension for the objects' colliders; 3 = MuJoCo's default (no torsional or rolling moment)",
    )
    parser.add_argument(
        "--mu-rolling",
        type=float,
        default=None,
        help="rolling friction lever arm [m]; inert below condim 6",
    )
    parser.add_argument(
        "--mu-torsional",
        type=float,
        default=None,
        help="torsional friction lever arm [m]; inert below condim 4. This is the term that opposes rotation **about** "
        "the jaws' closing axis — the free axis, where the pads constrain nothing — and it ships at Newton's own 5 mm "
        "default rather than at a value this task measured",
    )
    parser.add_argument(
        "--physics-preset",
        default=None,
        choices=sorted(PHYSICS_PRESETS),
        help="named resolution to record at: how often the collision pipeline rebuilds its contact manifold. The "
        "default is whatever the task config ships, so a recording cannot disagree with the task about how finely the "
        "contact is integrated; passing one applies `runtime.cfg.InstanceCfg` and checks it against the task's own "
        "`physics_requirement`, exactly as `tools/run_task.py --physics-preset` does",
    )
    parser.add_argument(
        "--physics-dt",
        type=float,
        default=None,
        help="physics timestep [s], with the **control rate held**: decimation is rescaled so dt * decimation is "
        "unchanged. This refines the solver *and* the collision pipeline together — the pipeline runs once per physics "
        "step, so it is what the collision pitch is — where --num-substeps is the half that leaves the pitch alone",
    )
    parser.add_argument(
        "--num-substeps",
        type=int,
        default=None,
        help="Newton solver sub-steps per physics step; the default is whatever the task config ships, so a recording "
        "cannot disagree with the task about how finely the contact is integrated",
    )
    parser.add_argument(
        "--newton-reference",
        default=False, action=argparse.BooleanOptionalAction,
        help="copy Newton's own hydroelastic manipulation example (example_robot_panda_hydro.py): sim_substeps=10, "
        "impratio=1000, iterations=15, ls_iterations=100, ccd_iterations=35, condim=3, mu_torsional=0, mu_rolling=0",
    )
    parser.add_argument("--impratio", type=float, default=None, help="frictional-to-normal constraint impedance ratio")
    parser.add_argument("--iterations", type=int, default=None, help="Newton solver iterations per solver step")
    parser.add_argument("--ls-iterations", type=int, default=None, help="line-search iterations per solver iteration")
    parser.add_argument("--ccd-iterations", type=int, default=None, help="max GJK/EPA iterations for convex collision")
    parser.add_argument("--frames", type=int, default=240, help="frames to record")
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="stop after this many finished episodes, so the video is that many *runs* and no ghost ones",
    )
    parser.add_argument("--stride", type=int, default=1, help="control steps between recorded frames")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--horizon",
        type=float,
        default=None,
        help="episode length [s]; the default is unbounded (1000 s), which is right for watching one cycle to its own "
        "end and wrong for asking whether the registered task can finish one — pass its own 8.0 to record it as it ships",
    )
    parser.add_argument("--width", type=int, default=960, help="panel width [px]")
    parser.add_argument("--height", type=int, default=540, help="panel height [px]")
    add_lens_arguments(parser)
    parser.add_argument(
        "--task-config",
        default=None,
        help="task config file whose `sensors:` block states the cameras to draw, e.g. "
        "examples/configs/move-cup.yml; the task carries no camera of its own, so with no sheet there is nothing to "
        "draw (docs/02-tasks section 13)",
    )
    parser.add_argument(
        "--views",
        default=None,
        help="comma-separated cameras of the task config's sensor block to draw, e.g. 'wrist,scene'; the default is "
        "every camera the config declares, so a recording cannot disagree with the task about which cameras it "
        "carries. One name draws one panel, two draw them side by side in the order given, and each panel is drawn at "
        "this video's panel size through that entry's own optics (a camera is an entry of the task sheet, "
        "`examples/configs/move-cup.yml` states the measured pair)",
    )
    parser.add_argument(
        "--pads",
        default=None,
        help="comma-separated tactile sensors of the task config's sensor block to draw, e.g. 'pad_left,pad_right'; "
        "the default is every pad the config declares. A pad panel is the *sensor's own* depth plane, cast at the "
        "deformed coat by hardware.sensors.vbts and painted by this tool (`docs/04-hardware` section 14.6), so it is "
        "the one panel here that is a sensor's output rather than this rasteriser's opinion of the scene",
    )
    parser.add_argument(
        "--pad-scale-mm",
        type=float,
        default=PAD_SCALE_MM,
        help=f"indentation a pad panel paints at full brightness [mm]; deeper pixels are painted saturated "
        f"(default {PAD_SCALE_MM}). Not the grid's own `depth_clip`: the benchmark cube's carry casts a plane 0.57-0.60 mm "
        f"deep against a 3 mm clip, so a tactile sheet states the scale its own object needs — a millimetre for a grip, "
        f"and below it for the gel's own flow (`docs/04-hardware` section 14.4). Read only for a pad whose "
        f"sheet states no network: a colour frame is the network's own output and is painted as it comes",
    )
    parser.add_argument("--out", default=None, help="output .mp4 path")
    parser.add_argument("--frames-dir", default=None, help="also write the frames as PNGs here")
    return parser


def main() -> int:
    """Runs the renderer.

    Returns:
        ``0`` when a video was written.
    """
    args = build_parser().parse_args()
    built = build_config(args)
    if isinstance(built, int):
        return built
    cfg, resolution, contact = built
    robot_meshes, cup_mesh, table_mesh, mode = load_scene(cfg)
    env, controller = build_run(cfg, args)
    target, names, finger_ids, finger_rows, hand_row = resolve_instruments(env)
    resolved = resolve_panels(cfg, args, names)
    if isinstance(resolved, int):
        return resolved
    panels, full_panel, drawn_pads = resolved
    out_path, frames_dir = output_paths(args, mode)
    images, episodes, grip, free_peak, blocked_peak, total_peak = render_frames(
        args, controller, env, target, hand_row, finger_rows, robot_meshes, names, cup_mesh, table_mesh,
        finger_ids, resolution, contact, panels, full_panel, drawn_pads, frames_dir,
    )

    # What the frames annotate, in the log as well. This is the line that lets a viewer's verdict and the instrument
    # be checked against each other, and the reason it is a maximum over every *control* step rather than over the
    # recorded ones is that the probe reports a maximum over every control step: at `--stride 2` half of them are not
    # drawn, and a recording that sampled its own metric would understate it.
    if grip is None:
        print("[video] the grip was never taken: no hand-frame rotation was measured")
    else:
        print(
            f"[video] in the hand, from the instant the close ended: free axis (about the closing axis, friction's "
            f"alone) max {free_peak:.2f} deg; blocked (across it, the wedge) max {blocked_peak:.2f} deg; "
            f"whole rotation max {total_peak:.2f} deg"
        )

    if not images:
        print("[video] nothing was recorded", file=sys.stderr)
        return 1

    if episodes == 0:
        # No episode record exists, so nothing above states the outcome, and a video that merely stops is read as
        # "the recording ended" rather than "the task failed". The task's own predicate is still readable on the live
        # state — success *terminates* the episode, so a predicate satisfied without termination is a real case and
        # not a hypothetical one.
        result = env.evaluate_task()
        print(
            f"[video] no episode ended inside the recording: the task's live verdict is {result.outcomes[0]}, "
            f"first_success_step {result.first_success_step[0]} (-1 = the predicate was never satisfied)"
        )

    import imageio.v2 as imageio

    # `macro_block_size=1`: imageio's ffmpeg writer otherwise takes the frames up to a multiple of 16, and it
    # **resamples** them rather than padding — measured, a 960x540 render is written as 960x544 and the composite's seam
    # moves from column 777 to 782, which is 0.6 % of the picture width and a different picture. Both dimensions are
    # even, which is all the pixel format needs.
    imageio.mimsave(out_path, [np.asarray(image) for image in images], fps=args.fps, macro_block_size=1)
    size = out_path.stat().st_size
    print(f"[video] wrote {out_path} ({len(images)} frames, {size / 1e6:.2f} MB)")
    if frames_dir is not None:
        print(f"[video] stills in {frames_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
