"""The pads on the task's own model: where each lands, what seats it, and the grid the entry is read at.

`tests/integration/test_tactile_pad.py` and the files beside it build the *play* scene; this file is the task's
own — `tasks.move_cup.env.MoveCupEnv` on `MoveCupTactileCfg`, which is what a registered run resets — read in one
build and one episode, with the sensor entry that builds beside the sheet's cameras in the same file.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from deps import NewtonManager  # noqa: E402
from deps.newton_pad import pads  # noqa: E402
from hardware.sensors.tactile import pad_depth, pad_rgb  # noqa: E402
from tasks.move_cup.cfg import MoveCupTactileCfg  # noqa: E402

from _tactile_pad_scene import STANDOFF, _build, _entry  # noqa: E402


pytestmark = pytest.mark.slow

EPISODE_STEPS = 60
"""Control steps the scripted episode runs for [-] — long enough for the jaws to move and the gel to settle."""

FINITE_TOLERANCE_MM = 2.0
"""How far a pad's vertex may be from where its jaw carries it and still be a glued pad rather than a thrown one [mm].

The gel is a soft body, so this is not zero: it deforms under gravity and under whatever it touches, and a measured 2 mm
push indents its coat **0.0562 mm** (`tools/diag_tactile.py`). What this bound separates is that deformation from a pad
that is not attached at all — the failure it exists for measured **82.29 mm**, which is the gel left where the builder
put it while its jaw stood somewhere else.
"""


def test_the_pads_are_seated_on_their_jaws_read_the_entrys_grid_and_stay_glued_through_an_episode() -> None:
    """The pads on the task's own model, read in one scene and one episode: what carries them and where they sit.

    Four claims, one build and one episode, because they are four readings of the same run and each of them otherwise
    pays a scene's construction to make one: the model's own layout, the placement on the jaw's face and on the frame
    the rays are stated in, the seating a *run's* first pose needs, and the grid a read is cast at.

    * **The model carries one pad per jaw, and the sensors read them.** A pad is its gel, plus its anchors at the
      tier's own attachment (`hardware.sensors.gel_attachment.pad_attachment`, `docs/04-hardware` §14.8): the shipping
      glue holds the mounting face with one massless particle per stick vertex, so a pad's *slice* is still the gel's
      675 vertices, and the second pad's offset is 675 plus the first pad's anchors rather than 675.
    * **Each pad lands on its jaw's own face, and on the frame its own rays are stated in.** The face is ``y = 0`` of
      the finger's link frame, which is a measured fact of this asset rather than a convention: the finger's collision
      meshes span ``-0.13 .. +26.4`` mm on that axis, so the plane they start at is the surface a pad is glued to. What
      is asserted is that the pad's mounting face is within a millimetre of it and on the gap side, and that no vertex
      drifts more than :data:`FINITE_TOLERANCE_MM` from where the jaw carries it -- read off the gel *as it was read*
      and not off the placement's own arithmetic, because a pad whose particles are somewhere else entirely satisfies
      ``mounting = placement @ rest`` by construction, which is how a right-hand gel standing **82.29 mm** from its frame
      once passed.
    * **A pad is seated where the run starts, and not where the builder left it** -- the claim this file was missing,
      and the reason a black panel got through a green suite. A gel is seated on the pose the body it is glued to *has*,
      and the pose a run steps from is not the pose the builder was handed: the base constructor's own reset is what
      writes the robot's joints, and the two are far apart -- measured here, the run's first control step has the finger
      joints at **0.00 mm** where the run's own ``default_joint_pos`` is **40.00 mm**. Nothing re-seated the gel
      afterwards, so the stick vertices were pinned to the new pose on the next sub-step and the rest of the pad was
      dragged after them: **16.34 mm** from the frame its rays are stated in on the left and **82.29 mm** on the right,
      against the **10 mm** a ray travels. **What is asserted is the geometry, and it has to be**, because the picture
      cannot tell the two cases apart: a ray that hits nothing comes back as ``ray_start_level - RAY_MAX_DISTANCE``
      clipped to zero, which is exactly what a pad at rest reads -- and that is why this was a black panel rather than a
      failure. The numbers, measured on the shipped sheet by disabling ``place_pads`` for this case and reading the two
      pads back, are the state the bug shipped in: the left gel stands **16.66 mm** from its frame with **1,644 of its
      4,096 rays** missing and a plane that saturates the 3 mm clip, and the right gel stands **82.84 mm** from its
      frame with **every one of its 4,096 rays** missing and a plane of exactly zero. One panel yellow, one panel
      black, both of them a picture of nothing. The grid is read beside it, because a 5.001 mm window on a 40 mm pad is
      where the miss above comes back as a narrower window rather than as a mis-seated pad
      (`tests/hardware/test_tactile.py`).
    * **And a read is the depth plane the coat casts at the entry's own grid**, not the asset file's. A rig read from a
      pad file carries ``PadGrid``'s own 400 x 400, so a sensor that did not write its entry's grid onto it would cast
      at a resolution no config states -- a plane of the right *shape* and the wrong number of pixels, which nothing
      downstream can see. The colour read is refused by name: the weights and the photograph they are a residual
      against are not in this repository, and a frame nothing fitted is a picture of nothing that looks like one. **A
      settled pad reads a fraction of a millimetre.** The first read is taken one control step after the build and the
      gel is still ringing from the one-shot placement the attach needs (`deps.newton_pad.follow_pads`) -- measured at
      1.63 mm there. Thirty steps of a moving gripper leaves it at **0.22 mm**, and a *press* reads **1.7 mm and then
      2.7 mm** as the jaws close on the cup (`examples/render-video-tactile/run.sh`, read back frame by frame). So half
      a millimetre is the line between the two, and it is where this tier's rest state has to be to be worth reading at
      all.
    """
    env, entries = _build()
    try:
        model = NewtonManager.get_model()
        sim = NewtonManager.get_state_0()

        # **A pad is its gel, plus its anchors at the tier's own attachment.** The shipping glue is the anchored one
        # (`hardware.sensors.gel_attachment.pad_attachment`, `docs/04-hardware` §14.8), which holds the mounting face with
        # one massless particle per stick vertex, so a pad's *slice* is still the gel's 675 vertices and the model carries
        # the anchors after it -- which is what makes the second pad's offset 675 plus the first pad's anchors rather
        # than 675.
        registry = pads()
        assert sorted(registry) == ["pad_left", "pad_right"]
        sensor = env.scene["tactile_pad_left"]
        gel = int(sensor.pad_rig().mesh.n_vertices)
        anchors = int(np.count_nonzero(sensor.pad_rig().fabrication.stick))
        assert model.particle_count == 2 * (gel + anchors), "one gel per jaw, and its glue's anchors after it"
        assert [pad.offset for pad in registry["pad_left"]] == [0]
        assert [pad.offset for pad in registry["pad_right"]] == [gel + anchors]
        assert [pad.body_row for pad in registry["pad_left"]] == [
            [i for i, label in enumerate(model.body_label) if label.endswith("panda_leftfinger")][0]
        ]

        for name, entry in entries.items():
            sensor = env.scene[f"tactile_{name}"]
            assert sensor.cfg.name == name
            assert sensor.pad_rig().mesh.n_vertices == 675
            assert sensor.num_instances == env.num_envs == 1
            assert entry.stated() == ("bind", "pad", "pos", "rot", "width", "height", "pixel_size")

        pad_state = sensor.pad_state(0)[0]
        assert pad_state.vertices.shape == (675, 3)
        assert np.allclose(pad_state.pad_frame[:3, :3] @ pad_state.pad_frame[:3, :3].T, np.eye(3), atol=1e-5)

        # **Where the pad is: the jaw's own face, and the frame its rays are stated in.** The jaw's own face is
        # ``y = 0`` of the finger's link frame, which is a measured fact of this asset rather than a convention: the
        # finger's collision meshes span ``-0.13 .. +26.4`` mm on that axis, so the plane they start at is the surface a
        # pad is glued to.
        rows = {
            name: [i for i, label in enumerate(model.body_label) if label.endswith(name)][0]
            for name in ("panda_leftfinger", "panda_rightfinger")
        }
        for name, row in (("pad_left", rows["panda_leftfinger"]), ("pad_right", rows["panda_rightfinger"])):
            sensor = env.scene[f"tactile_{name}"]
            body = sim.body_q.numpy()[row]
            matrix = np.asarray(wp.quat_to_matrix(wp.quat(*body[3:7])), dtype=np.float64).reshape(3, 3)
            local = (sensor.data.coat_points[0].detach().cpu().numpy() - body[:3]) @ matrix
            gap_side = -1.0 if name == "pad_left" else 1.0
            near = float(np.abs(local[:, 1]).min())
            far = float(np.abs(local[:, 1]).max())
            assert near == pytest.approx(STANDOFF - 0.0059253, abs=1e-4), (
                f"{name}: the mounting face is {near * 1e3:.2f} mm off the jaw's own face plane; the clearance is what "
                f"keeps the gel's particle radius out of the jaw's hull"
            )
            assert far == pytest.approx(STANDOFF, abs=1e-4), "the contact face stands the whole pad off the jaw"
            assert np.all(np.sign(local[:, 1]) == gap_side), (
                f"{name}: a vertex is on the wrong side of its jaw's face plane — the gel would be inside the hand"
            )

        # **And the run's own first pose, which is not the builder's.** The gel is seated on the pose its body *has*,
        # and the pose a run steps from is the one the base constructor's reset writes.
        for name in ("pad_left", "pad_right"):
            sensor = env.scene[f"tactile_{name}"]
            seated, pad = sensor.pad_state(0)
            frame = np.asarray(seated.pad_frame, dtype=np.float64)
            rest = pad.rig.mesh.vertices
            expected = rest @ frame[:3, :3].T + frame[:3, 3]
            error = np.linalg.norm(np.asarray(seated.vertices, dtype=np.float64) - expected, axis=1)
            assert float(error.max()) * 1e3 < FINITE_TOLERANCE_MM, (
                f"{name}: the gel is {float(error.max()) * 1e3:.2f} mm from where its own frame puts it, and a ray "
                f"travels 10 mm, so its cast lands past the coat"
            )

            # Read through the entry's grid, which is where a 5.001 mm window on a 40 mm pad becomes visible: the gel's
            # own 40 mm face has to fit inside what the grid samples, or the miss above comes back with a narrower
            # window rather than a mis-seated pad (`tests/hardware/test_tactile.py`).
            grid = sensor.cfg.grid()
            assert grid.width * grid.pixel_size >= 0.040 - 1e-9, (
                f"{name}: {grid.width} px of {grid.pixel_size * 1e3:.4f} mm sample "
                f"{grid.width * grid.pixel_size * 1e3:.3f} mm of a 40 mm gel"
            )

        # **The read itself, at the entry's grid rather than the asset file's 400 x 400.**
        sensor = env.scene["tactile_pad_left"]
        grid = sensor.cfg.grid()
        assert (grid.width, grid.height) == (32, 32), "the entry's grid, not the asset's own 400 x 400"

        plane = pad_depth(sensor)
        assert plane.shape == (grid.height, grid.width)
        assert plane.dtype == np.float32
        assert 0.0 <= float(plane.min()) and float(plane.max()) <= grid.depth_clip + 1e-6

        with pytest.raises(ValueError) as refused:
            pad_rgb(sensor)
        assert "mlp" in str(refused.value) and "reference" in str(refused.value)

        # **The episode the glue and the settled read are both read over.** One action for both halves, which is why
        # they share the run: the gripper held open, which is where the gripper channel resets anyway.
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = 1.0
        for _ in range(30):
            env.step(action)
        settled = pad_depth(sensor)
        assert float(settled.max()) < 5.0e-4, (
            f"a pad nothing is pressing reads {float(settled.max()) * 1e3:.4f} mm, which is a press's own order"
        )
        for _ in range(EPISODE_STEPS - 30):
            env.step(action)
        values = sim.particle_q.numpy()
        assert np.isfinite(values).all(), "the pad fought the hand it is glued to and the run diverged"

        for name in ("pad_left", "pad_right"):
            sensor = env.scene[f"tactile_{name}"]
            pad = pads()[name][0]
            body = sim.body_q.numpy()[pad.body_row]
            matrix = np.asarray(wp.quat_to_matrix(wp.quat(*body[3:7])), dtype=np.float64).reshape(3, 3)
            expected = (pad.rig.mesh.vertices @ pad.placement[:3, :3].T + pad.placement[:3, 3]) @ matrix.T + body[:3]
            drift = np.linalg.norm(sensor.data.coat_points[0].detach().cpu().numpy() - expected, axis=1)
            assert float(drift.max()) * 1e3 < FINITE_TOLERANCE_MM, (
                f"{name} drifted {drift.max() * 1e3:.1f} mm from where its jaw carries it"
            )
    finally:
        env.close()


def test_a_pad_entry_beside_the_sheet_cameras_builds_one_scene_with_both() -> None:
    """A tactile entry is a third kind in the same block, and the cameras the sheet states still build beside it."""
    from tasks.config_file import load_task_config

    sheet = load_task_config("examples/configs/move-cup.yml")
    entries = (
        *sheet.sensors.entries,
        _entry("pad_left", "panda_leftfinger", -1.0),
    )
    cfg = MoveCupTactileCfg(sensors=type(sheet.sensors)(entries=entries, renderer=sheet.sensors.renderer))
    assert cfg.sensors.views == sheet.sensors.views, "the sheet's cameras are still the run's"
    assert [spec.name for spec in cfg.sensors.pads()] == ["pad_left"]
    built = getattr(cfg.scene, "tactile_pad_left", None)
    assert built is not None and built.prim_path.endswith("panda_leftfinger"), (
        "a pad's prim path is the body it is glued to, which is what gives the sensor its environment count"
    )
    assert getattr(cfg.scene, "camera_wrist", None) is not None
