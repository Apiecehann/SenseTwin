"""The video renderer's frame: the mesh it draws must be the mesh the simulator spawns.

**Why this file exists.** The renderer joins a USD mesh to a simulated pose by a *prim path*, and when that path is
wrong it does not raise — it draws a fallback and the frame still looks like a plausible scene. That happened, and the
picture was believed over the physics for several rounds: the cup was read from the **cached layer**, whose default prim
is ``cup_yellow`` rather than ``cup``, so ``/cup`` resolved to nothing, and the fallback proxy cylinder — which is
*centred* on its origin, where a reference cup's origin is at its **base** — was drawn at a reference cup's pose. The
recorded video showed a cup whose lower 43 mm were below the table top, and it was reported as *the cup is stuck in the
ground*.

The cup in the simulator was never in the ground. ``tools/diag_cup.py`` measures the spawned body; the geometry from the
wrapper spans ``z 0.00000 .. 0.09250`` in the body frame and the cup settles 1.85 mm into the table, upright and steady.
What was wrong was the frame the renderer read the mesh in.

So these tests pin the three things that made the artefact possible:

* the mesh is read from the **wrapper**, at the prim the spawner makes the rigid-body root;
* that mesh has its **base on the body origin**, so it cannot be confused with a centred primitive;
* the fallback, if it is ever reached, follows the **mode's own origin convention** instead of silently drawing the
  other one.

**And a second artefact, of a different kind: the proxy cylinder was wound inside out.** The proxy cup is the one object
in the frame whose mesh this project authors rather than reads, so it is the one that can be wound the wrong way — and
it was, on every face: measured, **0 of 96** triangles had a normal pointing away from the axis, and the two cap-centre
vertices were referenced by nothing (the caps were fanned from a rim vertex). The renderer culls by the sign of
``normal . to_camera``, so that mesh drew the *far wall's interior* and no caps at all. Its silhouette barely moves —
48 pixel rows against 49 — while **1150 of the object's ~1259 pixels change**, which is why it was reported as the
cylinder being rendered wrong rather than as a missing object.

**What lives where.** This file keeps the meshes and the flags that decide the scene — the parser's own defaults, and
the two freeze controls a run is pinned with. The pad panels are in ``tests/tools/test_render_video_pads.py``, and
which panels a recording draws, through which lens, with what each frame says about itself, is in
``tests/tools/test_render_video_panels.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from visualization.software import Camera, Mesh, Placed, Scene, render_frame


CUP_PRIM = "/cup"
"""Prim the renderer reads, and the prim ``assets/wrappers/cup_*.usda`` makes the rigid-body root."""


def _require_cached_assets():
    """Skips when the cups or the robot are not in the local cache."""
    import assets.registry

    for name, resolver in (("cups", assets.registry.cup_rigid_usd_path), ("robot", assets.registry.franka_usd_path)):
        try:
            resolver("yellow") if name == "cups" else resolver()
        except Exception as exc:  # assets.AssetCacheError when the set is not fetched
            pytest.skip(f"the {name} are not in the local cache: {exc}")


def _face_normals(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Returns ``(unit face normals, face centroids)`` for a mesh in its own frame."""
    corners = mesh.points[mesh.faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(lengths < 1e-12, 1.0, lengths), corners.mean(axis=1)


def _outward(mesh: Mesh) -> np.ndarray:
    """Returns, per face, whether its normal points away from the object's own interior.

    A side face of a cylinder points away when its normal agrees with its own radius; a cap face, when its normal's
    ``z`` sign matches the cap's. Classifying a cap by the *centroid's* radius would file it as a side, since a cap
    triangle's centroid sits two thirds of the radius off the axis.
    """
    normals, centroids = _face_normals(mesh)
    cap = np.abs(normals[:, 2]) > 0.5
    radial = centroids.copy()
    radial[:, 2] = 0.0
    agree = np.zeros(len(mesh.faces), dtype=bool)
    agree[~cap] = np.einsum("ij,ij->i", normals[~cap], radial[~cap]) > 0.0
    agree[cap] = np.sign(normals[cap, 2]) == np.sign(centroids[cap, 2])
    return agree


def test_the_cached_layer_has_no_cup_prim_which_is_why_the_wrapper_is_read():
    """Documents the trap rather than the fix: the layer the *spawner* composes is not the layer that has ``/cup``.

    Its default prim is ``cup_yellow``, so ``mesh_from_usd(cup_usd_path(...), "/cup")`` answers ``None`` — a silent
    empty result that a caller can only notice by checking it, which is exactly what the renderer did not do.
    """
    from pxr import Usd

    from assets.registry import cup_usd_path

    _require_cached_assets()
    stage = Usd.Stage.Open(cup_usd_path("yellow"))
    assert stage is not None
    assert str(stage.GetRootLayer().defaultPrim) != "cup"
    assert not stage.GetPrimAtPath(CUP_PRIM).IsValid(), (
        "the cached layer now has a /cup prim; the renderer's reason for reading the wrapper has changed"
    )


def test_the_wrapper_has_the_prim_and_the_mesh_the_renderer_reads():
    """The wrapper is what the simulator spawns, so it is what the picture has to be built from."""
    from pxr import Usd

    from assets.registry import cup_rigid_usd_path
    from tools.render_video import mesh_from_usd

    _require_cached_assets()
    wrapper = cup_rigid_usd_path("yellow")
    stage = Usd.Stage.Open(wrapper)
    assert stage is not None and stage.GetPrimAtPath(CUP_PRIM).IsValid()
    mesh = mesh_from_usd(wrapper, CUP_PRIM, (255, 255, 255))
    assert mesh is not None, "the wrapper's rigid-body root has no collision mesh under it"


def test_the_drawn_cup_puts_its_base_on_the_body_origin():
    """The property that separates the real cup from the fallback, and the one the artefact got wrong.

    A reference cup's origin is at its base, so its geometry spans ``0 .. 92.5 mm`` in the body frame. A centred
    cylinder spans ``-45 .. +45 mm``, which at a base-origin pose hangs half of itself below the table.
    """
    from tasks.move_cup.assets import REFERENCE_CUP_HEIGHT
    from tools.render_video import load_assets

    _require_cached_assets()
    _, cup, _ = load_assets("usd", None)
    low = float(cup.points[:, 2].min())
    high = float(cup.points[:, 2].max())
    assert low == pytest.approx(0.0, abs=1.0e-6), f"the drawn cup starts at {low * 1000:+.2f} mm, not at the origin"
    assert high == pytest.approx(REFERENCE_CUP_HEIGHT, abs=1.0e-6), (
        f"the drawn cup is {high * 1000:.2f} mm tall; the reference cup is {REFERENCE_CUP_HEIGHT * 1000:.2f} mm"
    )


def test_the_fallback_cylinder_follows_the_origin_convention_it_is_drawn_in():
    """The fallback is allowed to be crude; it is not allowed to be in the wrong place.

    Proxy cups are centred on their origin and reference cups are not, so one cylinder geometry cannot serve both — and
    the version that served both is the one that produced a cup 43 mm into the table.
    """
    from tasks.move_cup.assets import CUP_HEIGHT, CUP_RADIUS
    from tools.render_video import cylinder_mesh, load_assets

    centred = cylinder_mesh(CUP_RADIUS, CUP_HEIGHT, (0, 0, 0))
    assert float(centred.points[:, 2].min()) == pytest.approx(-CUP_HEIGHT / 2.0)

    based = cylinder_mesh(CUP_RADIUS, CUP_HEIGHT, (0, 0, 0), base_at_origin=True)
    assert float(based.points[:, 2].min()) == pytest.approx(0.0)
    assert float(based.points[:, 2].max()) == pytest.approx(CUP_HEIGHT)

    _, proxy_cup, _ = load_assets("proxy", None)
    assert float(proxy_cup.points[:, 2].min()) == pytest.approx(-CUP_HEIGHT / 2.0), (
        "a proxy cup is spawned centred on its origin, so the fallback for proxy mode must be centred too"
    )


def test_the_renderer_defaults_to_the_object_and_the_horizon_the_task_ships():
    """A recording that picks its own object is the same class of error as reading the mesh from the wrong layer.

    This tool defaulted to the reference **USD cup** while the task shipped something else, so the frames a person was
    asked to watch had a different object in them than the run they were said to show — the artefact this file exists
    for, one layer up. Both gaps are now "whatever the task config says": with a sheet the object resolves from that
    sheet's own ``cup_spawn_mode`` (`video_overrides`, pinned by the test below this one) and without one from
    ``MoveCupPlayCfg.cup_spawn_mode``, which is what this test holds; the horizon defaults to unbounded so a cycle is
    watched to its own end. Passing either explicitly still overrides it, and ``--horizon 8.0`` records the registered
    task's own verdict.
    """
    from tasks.move_cup.assets import CUBE_SIDE, CUP_HEIGHT
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tools.render_video import build_parser, load_assets

    args = build_parser().parse_args([])
    assert args.cup_spawn_mode is None, "the renderer is choosing an object of its own again"
    assert args.horizon is None, "the renderer is choosing a horizon of its own again"

    # The mesh that gets drawn for the mode the *task* ships has to be that object, not another one.
    mode = str(MoveCupPlayCfg().cup_spawn_mode)
    _, cup, _ = load_assets(mode, MoveCupPlayCfg())
    extent = np.ptp(cup.points, axis=0)
    if mode == "cube":
        assert extent == pytest.approx([CUBE_SIDE] * 3), f"the task ships a cube and the frame drew {extent}"
    elif mode == "proxy":
        assert extent[2] == pytest.approx(CUP_HEIGHT), f"the task ships a cylinder and the frame drew {extent}"
    else:
        pytest.fail(f"the task now ships {mode!r}; this test does not know what that object looks like")


def test_a_die_or_a_bar_is_drawn_at_its_own_size_and_not_the_benchmark_cube_s():
    """The frame has to contain the object the scene spawned, and the three boxes are three objects.

    ``load_assets`` drew the 60 mm benchmark box for any box-like mode, which is the same failure its own warning is
    about one object over: a plausible picture of an object the run does not contain. A die is a 25 mm cube and a bar is
    25 x 25 x 60 mm, so each has to be drawn as itself.
    """
    from tasks.kit import BAR_SIZE, DIE_SIDE
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tools.render_video import load_assets

    for mode, size in (("die", (DIE_SIDE,) * 3), ("bar", BAR_SIZE)):
        _, cup, _ = load_assets(mode, MoveCupPlayCfg())
        extent = np.ptp(cup.points, axis=0)
        assert extent == pytest.approx(size), f"the scene spawns a {mode} and the frame drew {extent}"


def test_a_rod_is_drawn_as_the_rod_and_not_as_the_benchmark_cup():
    """A cylinder mode is the boxes' rule one object over, and it was the branch that was missing.

    ``load_assets`` had two branches — the box modes and everything else — so ``--cup-spawn-mode rod`` fell through to the
    *proxy cup*: 60 mm across and 90 mm tall, where the scene spawns a 25 mm rod 60 mm tall. The close ends with the gel's
    faces on the spawned 12.5 mm radius, which leaves each finger's metal face 6.9 mm clear of the rod and 10.6 mm inside
    that drawing, so the recording showed the jaws buried in an object the run does not contain and a viewer read it as
    the jaws crashing into the rod. Size and origin convention are both checked, because the mode states both
    (:func:`~tasks.move_cup.assets.cup_rod_size`, :func:`~tasks.move_cup.assets.cup_origin_to_top`) and a rod's origin is
    its middle — a correct 25 mm rod drawn base-at-origin would sit 30 mm high.
    """
    from tasks.move_cup.assets import CupSpawnMode, ROD_HEIGHT, ROD_RADIUS, cup_origin_to_top
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tools.render_video import load_assets

    _, rod, _ = load_assets(CupSpawnMode.ROD.value, MoveCupPlayCfg())
    extent = np.ptp(rod.points, axis=0)
    assert extent == pytest.approx((2 * ROD_RADIUS, 2 * ROD_RADIUS, ROD_HEIGHT)), (
        f"the scene spawns a {2 * ROD_RADIUS * 1e3:.1f} x {ROD_HEIGHT * 1e3:.1f} mm rod and the frame drew {extent}"
    )
    top = float(rod.points[:, 2].max())
    assert top == pytest.approx(cup_origin_to_top(CupSpawnMode.ROD)), (
        "the rod is spawned with its origin at its middle, so the drawing's top is half its height above that origin"
    )


def test_the_frozen_arm_control_is_opt_in_and_pins_the_articulation_not_the_controller():
    """The control that separates "the object cannot" from "the arm does" has to be off by default and has to work.

    ``--freeze-after-close`` pins the arm and holds the width the close reached, so the object's only remaining
    influences are gravity and the two pads. Two ways it can lie, both of which cost a round: pinning the arm **before**
    the close leaves nothing grasped at all, and reading the arm's joint indices from ``controller.joint_ids`` pins nothing
    on a run's first cycle, because the controller resolves that list on its first ``act()``. The second one recorded a live
    arm as a frozen one. The gripper is checked too, because leaving it to the phase machine walks it on to ``release``,
    which opens the jaws on purpose.

    **And the close is not the only trigger a run can need.** A sheet carrying gel pads never leaves its close — the pad
    is what touches the object and no contact sensor reports a pad (§14.5), so the phase is still ``close`` at control
    step 300 and ``--freeze-after-close`` pins nothing while the arm keeps closing. ``--freeze-after-steps`` is the
    trigger that pins there, and it is checked here on the same fake controller: a step before it, nothing is pinned.
    """
    import torch

    from tools.render_video import FrozenArm, build_parser

    assert build_parser().parse_args([]).freeze_after_close is False, "the control is on by default"
    assert build_parser().parse_args(["--freeze-after-close"]).freeze_after_close is True
    assert build_parser().parse_args([]).freeze_after_steps is None, "a step trigger is not a default"
    assert build_parser().parse_args(["--freeze-after-steps", "115"]).freeze_after_steps == 115

    class _Articulation:
        """The attributes the freeze reads, in the layout the articulation exposes them."""

        def __init__(self) -> None:
            live = type("_Joint", (), {"torch": torch.full((1, 9), 0.25)})
            home = type("_Joint", (), {"torch": torch.zeros(1, 9)})
            self.data = type("_Data", (), {"joint_pos": live(), "default_joint_pos": home()})()

        def find_joints(self, patterns, preserve_order=True):
            assert list(patterns) == ["panda_joint.*"], "the freeze must resolve the arm's joints by name"
            return [0, 1, 2, 3, 4, 5, 6], [f"panda_joint{i + 1}" for i in range(7)]

    class _Term:
        def width_to_action(self, width: float) -> float:
            return width

    class _Env:
        def __init__(self) -> None:
            self.scene = {"robot": _Articulation()}
            self.action_manager = type("_Manager", (), {"get_term": lambda _self, name: _Term()})()

    class _Controller:
        """Reports the phases the freeze keys on, and flags any read of ``joint_ids``."""

        def __init__(self) -> None:
            self.last_phase = "approach"
            self._gripper_width = [0.031]
            self._ids: tuple[int, ...] = ()
            self.consulted = False
            self._action = torch.zeros(1, 8)

        @property
        def joint_ids(self) -> tuple[int, ...]:
            self.consulted = True
            return self._ids

        def _arm_scale(self, env) -> float:
            return 0.5

        def reset(self, env_ids=None) -> None:
            self.last_phase = "approach"

        def act(self, env):
            return self._action.clone()

    controller, env = _Controller(), _Env()
    wrapped = FrozenArm(controller, env)

    controller.last_phase = "descend"
    wrapped.act(env)
    assert not wrapped.frozen, "the arm was pinned before the close"

    controller.last_phase = "close"
    wrapped.act(env)
    assert not wrapped.frozen, "the arm was pinned at the *start* of the close, so nothing is grasped"

    controller.last_phase = "lift"
    action = wrapped.act(env)
    assert wrapped.frozen, "the arm was never pinned after the close"
    assert float(action[0, -1]) == pytest.approx(0.031), "the jaws were left to the phase machine, which opens them"
    assert float(action[0, 0]) == pytest.approx(0.5), "the pinned command is not the pose it was pinned at"
    assert not controller.consulted, "the freeze read controller.joint_ids, which is empty on a run's first cycle"

    # The second trigger, on a controller whose phase never leaves the close — which is every run carrying gel pads.
    stepped = FrozenArm(_Controller(), _Env(), after_steps=2)
    stepped.act(env)
    assert not stepped.frozen, "the step trigger pinned before its own step"
    stepped.act(env)
    assert stepped.frozen, "the step trigger never pinned, so a sheet whose close never ends records a live arm"


def test_the_proxy_cylinder_is_wound_so_its_whole_outside_faces_out():
    """Every face, not most of them: one inverted face is a hole the size of that face.

    The shipped mesh had **none** of them right. It is also the only mesh in the frame this project authors, which is
    why the invariant is asserted here rather than left to a viewer.
    """
    from tasks.move_cup.assets import CUP_HEIGHT, CUP_RADIUS
    from tools.render_video import cylinder_mesh

    mesh = cylinder_mesh(CUP_RADIUS, CUP_HEIGHT, (200, 200, 200))
    agree = _outward(mesh)
    assert agree.all(), f"{int((~agree).sum())} of {len(mesh.faces)} faces point at the cylinder's own axis"

    # The cap centres have to be *used*: the broken version fanned each cap from a vertex on the rim, which tiles the
    # same disc but leaves the centre vertex untouched and puts two degenerate triangles in every cap.
    assert len(np.unique(mesh.faces)) == len(mesh.points), (
        "some vertices are referenced by no face, so a cap is not fanned from its own centre"
    )


def test_the_renderer_draws_the_outside_of_the_proxy_cylinder_and_not_its_bore():
    """The end-to-end statement, in the renderer's own terms: which faces survive its cull.

    ``render_frame`` keeps a face when ``normal . (eye - centroid) > 0``. Applied to an inward-wound mesh that keeps the
    *interior* of the far wall — the object is drawn from inside — so a test that only counts the pixels it covers would
    pass on the broken mesh. This asks what those pixels are.
    """
    from tasks.move_cup.assets import CUP_HEIGHT, CUP_RADIUS
    from tools.render_video import cylinder_mesh

    position = np.array([0.60, 0.0, 0.5 * CUP_HEIGHT])
    eye = np.array([1.62, -1.34, 1.02])
    mesh = cylinder_mesh(CUP_RADIUS, CUP_HEIGHT, (232, 228, 214))
    normals, centroids = _face_normals(mesh)
    corners = mesh.points[mesh.faces] + position
    kept = np.einsum("ij,ij->i", normals, eye - corners.mean(axis=1)) > 0.0
    assert kept.sum() > 0, "nothing survives the cull, so this test would assert nothing"
    assert _outward(mesh)[kept].all(), (
        f"{int((~_outward(mesh)[kept]).sum())} of the {int(kept.sum())} drawn faces are the inside of the object"
    )

    # And the picture does depend on it: reversing the winding leaves the geometry, the pose and the silhouette in
    # place while changing essentially every pixel the object covers.
    flipped = Mesh(mesh.points.copy(), mesh.faces[:, ::-1].copy(), mesh.colour)
    camera = Camera(eye=(1.62, -1.34, 1.02), lookat=(0.56, 0.0, 0.05), width=480, height=270, focal=0.9 * 480)
    upright = np.asarray(render_frame(Scene(placed=[Placed(mesh, position, np.eye(3))], camera=camera)))
    inside_out = np.asarray(render_frame(Scene(placed=[Placed(flipped, position, np.eye(3))], camera=camera)))
    changed = np.abs(upright.astype(int) - inside_out.astype(int)).max(axis=2) > 6
    assert changed.sum() > 100, "an inside-out copy of the same cylinder drew the same picture"
    rows_upright = np.nonzero((upright != np.array([28, 30, 34])).any(axis=2).any(axis=1))[0]
    rows_flipped = np.nonzero((inside_out != np.array([28, 30, 34])).any(axis=2).any(axis=1))[0]
    assert abs(len(rows_upright) - len(rows_flipped)) < 8, (
        "the two are meant to differ in what is drawn, not in where: the silhouette is the same object"
    )
