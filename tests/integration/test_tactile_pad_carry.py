"""The coupled arm's whole close on the play scene: free space, the press, the angle, and what the grip carries.

`tests/integration/test_tactile_pad.py` holds the other coupling and its control arm; this file is the shipped
route's own close, one case over one scene, with the carry that follows it and the route the solve took.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from deps import NewtonManager  # noqa: E402
from deps.newton_pad import PAD_COUPLING_COUPLED, pads  # noqa: E402
from hardware.sensors.tactile import pad_depth, pad_flow, pad_markers  # noqa: E402

from _tactile_pad_read import _face_angle, _flow_mm, _in_hand_slide, _object_contacts, _worst_tet_volume  # noqa: E402
from _tactile_pad_scene import (  # noqa: E402
    APPROACH_STEPS,
    CLOSE_HANDOVER_STEPS,
    FACE_ANGLE_MRAD,
    FREE_SPACE_FLOW_MM,
    FREE_SPACE_PLANE_MM,
    GRASP_VISCOSITY,
    PRESS_DEPTH_MM,
    PRESS_FLOW_MM,
    PRESS_STEPS,
    _launches_at_capture,
)


pytestmark = pytest.mark.slow


def test_the_pads_read_nothing_until_the_close_meets_the_cube_and_the_grip_carries_it() -> None:
    """The pads on the closing grasp: nothing in free space, the press when it arrives, and what the grip carries.

    Six claims on one run of the play scene, because they are six readings of the same close and the close is what costs
    a scene to make: the free-space reading asserted at every step of the approach, the press a touched pad reads over
    its window, the three things the close itself cannot see -- the angle the pads arrive on, that its own criterion ends
    the phase at all, and what the press is finally able to *carry* -- and the route the solve took, counted while the
    build captured its graph.

    **A tactile sensor is for a reading of the contact, and one that moves when the contact arrives.** A pad is glued to
    its jaw, so the rigid part of its motion is the glue's and the gel's shape is the contact's. What the markers add is
    the same statement read back in pixels: they are drawn where the pad's own frame says the gel is, so a gel the arm
    has left behind is a marker grid walking off the panel. Measured on the shipped sheet at 64 px and 0.625 mm/px, with
    the gel pinned and not carried, the approach's fastest step put **up to 52 of the 64** markers outside the grid, one
    pad's plane saturated the grid's 3 mm clip and the other's read exactly zero -- the pads did not stop sensing, they
    stopped sensing anything but the arm. **And a sensor that reads nothing until it is touched has to read something
    when it is.** Measured on this file's own cycle at the tier's own attachment: the plane's deepest pixel goes from
    **0.0003 mm** in free space to **0.4880 mm** at the press -- inside the grid's own 3 mm clip, which is the reading the
    video sheet's panel is painted on a millimetre for -- and the furthest marker from **0.0006 mm** of motion to
    **0.2611 mm**. The press's own floor is :data:`PRESS_DEPTH_MM` rather than a fraction of the press, because where
    the run ends is the chaos's. Both ends are asserted, because a pad whose picture never changes is a pad that passes
    the free-space half of this measurement by being dead -- which is what a depth ramp painted under a fixed grid of
    dots looks like.

    The three bounds of that half are three faces of one measurement: the deepest pixel of either pad while nothing
    touches it, whether every marker is still on the grid it is drawn on, and how far the gel itself deforms. The
    **free-space** half is asserted at every step rather than at the end, because the reading is what a *policy* sees,
    and a pad that is wrong for the fastest tenth of a second is a pad a training run ingests; the **press** half is
    asserted over its window, which is the same statement with the run's own end left out of it.

    **The drag is what a pad that is not carried looks like, and not the solve's.** **10 and 60 VBD iterations give the
    same 28.68 mm**, and the damping is not it either -- at the `0.1` the field then stated the gel's own relaxation time
    is **6e-7 s** (`docs/04-hardware` §14.2), so a pinned coat left 28.68 mm behind its frame is a coat that was never
    carried: at `k_damp = 0` and carried, the coat follows the pin to **0.47 mm**.

    **And a jaw with a gel in front of it is not a jaw.** The pad is what touches the object, so the numbers that decide
    a padded grasp are the pad's *angle* to the object's face, the pad's *press*, and what the press is finally able to
    *carry* -- and none of the three is visible to anything the close was reading.

    * **The angle.** The free spin of a top-down grasp arrives 4.5 deg off the cube's face (see :data:`FACE_ANGLE_MRAD`);
      aimed at the object's own face it is the IK's residual. This case measures it at the pads' first contact and
      asserts the bound.
    * **The close's own end.** Both pads reading over ``PAD_GRASP_PRESS`` is what the criterion asks for, and the phase
      then hands over on its budget rather than never. That is the difference between a cycle that lifts an object and
      one that stands over it for as long as the horizon allows.
    * **The carry.** The gel is on the cube -- **270** particles of it at the deepest press, **0.3061 mm** deep, which
      the model's own contact law puts at **1.64 N** against the cube's **2.12 N** weight. **The stiffness is the
      material's on *both* halves, and the friction is
      not**: `apply_gel_contacts` writes the gel's `ke` and `kd` onto the shapes, because those mix as an arithmetic mean,
      so the solve's own coefficient buffer reads back **242.2 N/m** where a shape left on Newton's rigid **2.5e3 N/m**
      reads **5.66x** it (`tests/hardware/test_gel_material.py`) -- the **19.6-22.1 N** this case used to state is that half and
      not this one -- while `mu` mixes as a **geometric mean** and is the *object's* own, **1.2247** on this cube against
      the **0.5** the gel-against-gel pair was while the write covered every shape.
      **And what the carry turns on is the viscosity, and not the coefficient.** This scene is built at
      :data:`GRASP_VISCOSITY` -- a coat whose tet damping does not dominate its own elasticity -- and over the first 60
      steps of the lift the object rises **+141.5 mm** of the **150 mm** the tool climbs while sliding **+0.71-0.75 mm**
      inside the hand over two runs of this case — **-0.06 .. -0.07 mm** of that along the jaws' closing axis, so all of
      it across — with each pad still reading **0.78 mm** of press and the hand itself rising **142.1 mm** and turning
      **0.05-0.08 deg**. The scene is not bit-reproducible and that is the run's own spread, which is why the bound below
      is stated at **1.5 mm** rather than at the reading. At the material's own **1.7857e4 Pa s**
      the same window slides **+6.363 .. +6.449 mm** -- **6.509 mm** at a gel `mu` of 0.7071, a **19 %** wider cone for a
      **2 %** wider slide -- and the height then decides how much the coat has to transmit: the same 60 steps at the 48 mm
      the grasp used to close at slide **10.626 .. 10.731 mm** against **6.363 .. 6.449 mm** with the pads' window wholly
      above the object's mass, while the pads' rotation of the object over that window is **5.31 deg about the free axis
      and 1.40 deg across it** at 48 mm against **4.51** and **0.10 deg** with the window clearing the mass -- the
      recording tool prints both (`tasks.kit.CUBE_GRASP_CLEARANCE`). Those two arms are the same penalty read twice, and
      fixing it is what makes the height a *geometry* again: the same 48 mm arm rebuilt at :data:`GRASP_VISCOSITY` slides
      **0.735 mm** over the same window, against the **0.749 mm** above. It did **not** carry at all before the carry was
      written as a velocity per sub-step: with the gel teleported into place the contact's relative translation was zero,
      the friction force with it, and the object rose **0.009-0.155 mm**.
    * **The route.** The coupled route is the one whose body force is a second evaluation of the contact law: its kernel
      is in the captured graph once per sub-step, and it is the route that harvests nothing (`deps/newton_reaction.py`
      states the seam). The count is taken while the build captures, which is the only moment a Python-level counter sees
      inside a graph (``_launches_at_capture``).

    The finger is still not where a grip would show: the same press puts **0.0005-0.0014 N** on the finger's own spring,
    because the gel's reaction reaches it through the glue's own write and not as a constraint on the body
    (``hardware.sensors.gel_body.GelPad.hold``). This case prints all of it -- where the object is at the handover, what
    the lift does with it in the world **and inside the hand**, and the two forces -- and ``docs/04-hardware`` §14.7
    carries the mechanism.
    """
    from control.scripted import PAD_GRASP_PRESS, PickPlaceScriptedController
    from hardware.sensors.tactile import pad_press

    counts, env = _launches_at_capture(PAD_COUPLING_COUPLED)
    try:
        # **Which route computes the body's force, counted at the one moment a counter can see a graph**: the coupled
        # route's kernel is in the captured graph once per sub-step, and the proxy's harvest is nowhere in it. The
        # counters are installed for the build alone, so what is stepped below is the shipped route.
        substeps = int(env.cfg.sim.physics.num_substeps)
        assert counts["apply"] == substeps and counts["reaction"] == substeps, (
            f"a build that captures {substeps} sub-steps launched the coupled reaction {counts} times: the kernel is in "
            f"the graph once per sub-step, and that is what every coupled number in this file rests on"
        )
        assert counts["harvest"] == 0, (
            "the coupled route harvested a proxy wrench, which belongs to the other coupling's solve and not to this one"
        )

        controller = PickPlaceScriptedController()
        controller.reset()
        model = NewtonManager.get_model()
        state = NewtonManager.get_state_0()
        rows = [index for index, label in enumerate(model.body_label) if label.endswith("Cup_blue")]
        assert len(rows) == 1, "the play variant grasps the blue cube, and this case reads where it is"
        row = rows[0]
        sensors = {name: env.scene[f"tactile_{name}"] for name in ("pad_left", "pad_right")}

        # The grip's own frame, for the lift below: the hand the pads are mounted on, and the two finger bodies that span
        # the jaws' closing axis (`_in_hand_slide`). The model's labels are paths, so the body is named by its last
        # segment — the same way the carried body above is.
        hand_row = next(index for index, label in enumerate(model.body_label) if label.endswith("panda_hand"))
        finger_rows = [
            next(index for index, label in enumerate(model.body_label) if label.endswith(name))
            for name in ("panda_leftfinger", "panda_rightfinger")
        ]

        entered: int | None = None
        handover: int | None = None
        verified: int | None = None
        died: int | None = None
        first_contact: int | None = None
        angle_at_first = 0.0
        press_at_first = 0.0
        worst_angle = 0.0
        angle_at_deepest = 0.0
        deepest_press = 0.0
        load_at_deepest: float | None = None
        touching = 0
        overlap_at_deepest = 0.0
        force_at_deepest = 0.0
        weight = 0.0
        presses: dict[str, float] = {"pad_left": 0.0, "pad_right": 0.0}
        at_handover = np.zeros(3)
        worst_tet = float("inf")
        worst_tet_step = 0
        worst_tet_press = 0.0
        inverted_peak = 0
        inverted_end = 0
        tets_total = 1
        # The reading's own two halves, over the same run: the flight the press is read against, and the press.
        deepest = {"pad_left": 0.0, "pad_right": 0.0}
        carried = {name: [0.0, 0.0] for name in ("pad_left", "pad_right")}
        widest = 0.0
        pressed = 0.0
        deepest_each = {"pad_left": 0.0, "pad_right": 0.0}
        medians = {"pad_left": 0.0, "pad_right": 0.0}
        reached = APPROACH_STEPS

        for step in range(1, CLOSE_HANDOVER_STEPS + 200):
            phase_before = controller.last_phase
            try:
                action = controller.act(env)
                env.step(action)
            except Exception:  # noqa: BLE001 - the arm's own state is the report, and the solve names it
                # **The scene can still leave the representable range, and this case does not claim otherwise**: the
                # coupled solve is a chaotic one (the narrow case's own runs end anywhere from 140 to 182), so a run that
                # dies before the handover is a run this case cannot read the handover off. What it can read off it is
                # the two claims below, and both are measured on the way there.
                died = step
                break

            # **The read is of *this* step, at every step and not only the ones a clock happens to land on.** A pad's
            # snapshot is a copy of its own slice of the state, so "the read is current" is an identity and not a
            # tolerance — and it is the whole of what a frame is entitled to: the camera panel beside this pad is drawn
            # from the articulation *and* from these vertices, so a snapshot a step behind is a gel drawn a step behind
            # its own arm. It is a claim with a cost attached, because a sensor that is *scheduled* can miss its turn:
            # measured on this sheet, a period equal to the interval between reads left **60 of 240** reads one control
            # step stale — the first at control step **121**, up to **9.325 mm** apart
            # (`hardware.sensors.tactile.PAD_UPDATE_PERIOD`) — and this loop runs a hundred and sixty steps.
            live = np.asarray(state.particle_q.numpy(), dtype=np.float64)
            for name, sensor in sensors.items():
                pad = pads()[name][0]
                read = np.asarray(sensor.pad_state(0)[0].vertices, dtype=np.float64)
                behind = float(np.abs(read - live[pad.slice]).max())
                assert behind == 0.0, (
                    f"{name} was read {behind * 1e3:.4f} mm from the state the read was taken in: a pad's read is its "
                    f"own vertices out of the solver's buffer, so a read that is not this step's is a frame drawn a step "
                    f"behind itself (`hardware.sensors.tactile.PAD_UPDATE_PERIOD`)"
                )

            if step <= APPROACH_STEPS:
                # **The free-space half, at every step of the approach**: the arm is fastest here, and a reading that
                # changes with it is a reading of the arm.
                for name, sensor in sensors.items():
                    grid = sensor.cfg.grid()
                    plane = pad_depth(sensor)
                    deepest[name] = max(deepest[name], float(plane.max()))
                    assert float(plane.max()) < FREE_SPACE_PLANE_MM * 1e-3, (
                        f"{name} reads {float(plane.max()) * 1e3:.4f} mm while nothing is touching it, which is a reading of "
                        f"how the arm is moving (bound {FREE_SPACE_PLANE_MM} mm)"
                    )
                    # And the transport it no longer carries, measured the way the renderer takes it off: the vertices that
                    # are *glued* are written on their frame and nothing integrates them, so their mean displacement is the
                    # pad's rigid motion and none of the elastomer's. Its own span is what the free-space bound above is set
                    # against — a pad the arm is carrying rigidly is not a pad being pressed — so it is printed rather than
                    # bounded: its size is a statement about how fast the arm moves, and bounding that here would be the
                    # mistake this read used to make.
                    pad_state, pad = sensor.pad_state(0)
                    frame = np.asarray(pad_state.pad_frame, dtype=np.float64)
                    glued = pad.rig.fabrication.stick
                    rest = np.asarray(pad.rig.rest_vertices(), dtype=np.float64)
                    local = (np.asarray(pad_state.vertices, dtype=np.float64) - frame[:3, 3]) @ frame[:3, :3]
                    transport = float((local[glued].mean(axis=0) - rest[glued].mean(axis=0))[2])
                    carried[name] = [min(carried[name][0], transport), max(carried[name][1], transport)]
                    markers = pad_markers(sensor)
                    inside = (
                        (markers[:, 0] >= 0.0)
                        & (markers[:, 0] <= grid.width - 1)
                        & (markers[:, 1] >= 0.0)
                        & (markers[:, 1] <= grid.height - 1)
                    )
                    assert bool(inside.all()), (
                        f"{name}: {int((~inside).sum())} of {len(markers)} markers are off a {grid.width}x{grid.height} "
                        f"grid whose field of view is +/-{(grid.width - 1) / 2 * grid.pixel_size * 1e3:.3f} mm, so the gel is "
                        f"not on the frame its own rays are cast in"
                    )
                    # The markers' own half of the same claim, and it is the half that has to be *corrected* rather than
                    # bounded: the pad's rigid transport is taken off in `pad_flow`, or this reads the arm by 0.73 px.
                    flow = _flow_mm(pad_flow(sensor), grid)
                    widest = max(widest, float(flow.max()))
                    assert float(flow.max()) < FREE_SPACE_FLOW_MM, (
                        f"{name}'s markers moved {float(flow.max()):.4f} mm while nothing is touching the pad, which is the "
                        f"gel being dragged by its frame rather than deformed by a contact (bound {FREE_SPACE_FLOW_MM} mm)"
                    )
            elif step <= PRESS_STEPS:
                # **The press half, read over its steps and not off its last one**, because a padded cube's coupled solve
                # can end inside the window: the same chaos the narrow case pins, measured as a press case that is cut
                # short at control step ~110 on one run and runs to 160 on another. A bound read off the last step would
                # then be a bound on which run happened.
                for name, sensor in sensors.items():
                    grid = sensor.cfg.grid()
                    flow = _flow_mm(pad_flow(sensor), grid)
                    pressed = max(pressed, float(flow.max()))
                    if float(pad_depth(sensor).max()) >= deepest_each[name]:
                        medians[name] = float(np.median(flow))
                    deepest_each[name] = max(deepest_each[name], float(pad_depth(sensor).max()))
                reached = step

            here, inverted, tets = _worst_tet_volume(state, sensors)
            if here < worst_tet:
                worst_tet, worst_tet_step = here, step
                worst_tet_press = max(float(pad_press(sensor)[0]) for sensor in sensors.values())
            inverted_peak = max(inverted_peak, inverted)
            if phase_before == "close" and entered is None:
                entered = step
            if phase_before == "close" and controller.last_phase != "close":
                handover = step
                at_handover = np.asarray(state.body_q.numpy()[row][:3], dtype=np.float64).copy()
                # **The grip's reference, kept for the lift**: the object's own pose, the hand's, and where the two
                # finger bodies were when the close handed it over. Read here and not later because a frame read after
                # sixty steps of carrying is a *different* frame (`_in_hand_slide`).
                at_handover_pose = np.asarray(state.body_q.numpy()[row], dtype=np.float64).copy()
                hand_at_handover = np.asarray(state.body_q.numpy()[hand_row], dtype=np.float64).copy()
                fingers_at_handover = np.asarray(state.body_q.numpy(), dtype=np.float64)[finger_rows][:, :3].copy()
                break
            if controller._grasped is not None and bool(controller._grasped.all()) and verified is None:
                verified = step

            cube = np.asarray(state.body_q.numpy()[row], dtype=np.float64)
            face = np.asarray(wp.quat_to_matrix(wp.quat(*cube[3:7])), dtype=np.float64).reshape(3, 3)[:, 1]
            press = max(float(pad_press(sensor)[0]) for sensor in sensors.values())
            if press > 5e-5:
                angles = {name: _face_angle(sensor, face) for name, sensor in sensors.items()}
                worst_angle = max(worst_angle, max(angles.values()))
                if first_contact is None:
                    first_contact, press_at_first = step, press
                    angle_at_first = max(angles.values())
                if press > deepest_press:
                    deepest_press, angle_at_deepest = press, max(angles.values())
                    # **The instrument the criterion used to read, beside the one it reads now.** A finger's own
                    # spring is where the force would show: measured here, the two are three orders apart, which is
                    # why a jaw sensor cannot decide a padded grasp and why a pad can only ever *push* an object.
                    load_at_deepest = (
                        None
                        if controller._jaw_load is None or controller._pad_press is None
                        else float(controller._jaw_load.abs().max())
                    )
                    touching, overlap_at_deepest, force_at_deepest, weight = _object_contacts(state, row)
            for name, sensor in sensors.items():
                presses[name] = max(presses[name], float(pad_press(sensor)[0]))

        # **Both readings are printed before either bound is asserted**, so a run that fails still says where it got and
        # what it read.
        print(
            f"[free space] deepest of either pad over {APPROACH_STEPS} steps: {max(deepest.values()) * 1e3:.4f} mm "
            f"(left {deepest['pad_left'] * 1e3:.4f}, right {deepest['pad_right'] * 1e3:.4f} mm); the transport the plane "
            f"no longer carries, over the same window: left {carried['pad_left'][0] * 1e3:+.4f}..{carried['pad_left'][1] * 1e3:+.4f}, "
            f"right {carried['pad_right'][0] * 1e3:+.4f}..{carried['pad_right'][1] * 1e3:+.4f} mm; "
            f"furthest marker: {widest:.4f} mm"
        )
        print(
            f"[pressed] over control steps {APPROACH_STEPS + 1}-{reached} of {PRESS_STEPS}: deepest pixel "
            f"{max(deepest_each.values()) * 1e3:.4f} mm (left {deepest_each['pad_left'] * 1e3:.4f}, "
            f"right {deepest_each['pad_right'] * 1e3:.4f} mm), furthest marker {pressed:.4f} mm, median one "
            f"{min(medians.values()):.4f}-{max(medians.values()):.4f} mm"
        )

        assert entered is not None, f"the cycle was never in its close in {CLOSE_HANDOVER_STEPS + 200} control steps"
        # **Asserted at the pads' first contact and not where the press is deepest.** The angle this case is about is a
        # *geometry*: the plane the two faces make when the jaws arrive. What happens after that is the object's own
        # business — loaded by a grip that now works, the cube tilts, and the aimed close drifts to 32.2 mrad by its
        # deepest press of which most is the cube's tilt. The first contact is one moment, it is the one the *approach* is
        # read at, and it is the same moment the control arm reads its own wedge at.
        assert first_contact is not None, (
            f"neither pad ever read over {5e-5 * 1e3:.3f} mm, so the pads never met the object at all and the close's "
            f"criterion could only ever be met by something else"
        )
        assert angle_at_first * 1000.0 < FACE_ANGLE_MRAD, (
            f"a pad's face sat {angle_at_first * 1e3:.1f} mrad off the cube's own face when the pads first met it "
            f"(control step {first_contact}, press {press_at_first * 1e3:.4f} mm), against a bound of {FACE_ANGLE_MRAD} "
            f"mrad: on a 40 mm pad that is a {40.0 * math.sin(angle_at_first):.2f} mm wedge against the "
            f"{env.cfg.grasp_press * 1e3:.1f} mm press this object commands; by the deepest press the grip has taken the "
            f"faces to {angle_at_deepest * 1e3:.1f} mrad, of which most is the cube's own tilt under the load"
        )
        assert verified is not None, (
            f"neither pad ever read over {PAD_GRASP_PRESS * 1e3:.3f} mm, so the close's criterion never came true and "
            f"the phase could only ever end on its budget: the pads read at most "
            f"{max(presses.values()) * 1e3:.4f} mm and the phase was {controller.last_phase!r}"
            + (f" when the run left the representable range at control step {died}" if died else "")
        )
        # **And the *object's* end of the same press, which is what the lift below works with.** What is asserted is that
        # the gel is on the object at all — a press with no contact is the gel against something else — and the force the
        # model's own contact law puts on it is printed beside what it has to hold, because that ratio is the friction the
        # carry spends: see this case's own print.
        assert touching > 0, (
            f"no gel particle is in contact with the object at the deepest press ({deepest_press * 1e3:.3f} mm), so that "
            f"press is the gel pressing something other than the object"
        )
        if handover is not None:
            assert handover - entered <= CLOSE_HANDOVER_STEPS + 65, (
                f"the close entered at control step {entered} and handed over at {handover}: "
                f"{handover - entered} steps against the 65 its own ramp needs"
            )
        for name, deepest_value in deepest_each.items():
            assert deepest_value > PRESS_DEPTH_MM * 1e-3, (
                f"{name} reads at most {deepest_value * 1e3:.4f} mm over the whole press, against the "
                f"{PRESS_DEPTH_MM} mm a touched pad reads and the {FREE_SPACE_PLANE_MM} mm bound this file asserts while "
                f"nothing touches it: the panel is saying nothing about the contact"
            )
        assert pressed > PRESS_FLOW_MM, (
            f"the most any marker moved over the press is {pressed:.4f} mm, and a press on this gel moves one by tenths "
            f"of a millimetre (bound {PRESS_FLOW_MM} mm)"
        )

        cube_at_end = np.asarray(state.body_q.numpy()[row], dtype=np.float64)
        drift = (
            float(np.linalg.norm(cube_at_end[:3] - at_handover)) * 1e3
            if handover is not None and np.isfinite(cube_at_end).all()
            else float("nan")
        )
        print(
            f"[face] the close entered at {entered} and "
            + (f"handed over at {handover} ({handover - entered} steps)" if handover else f"did not hand over: the run "
               f"left the representable range at control step {died}")
            + f"; both pads reach {presses['pad_left'] * 1e3:.4f} / {presses['pad_right'] * 1e3:.4f} mm and the grip "
            f"verifies at {verified}; the pad-to-face angle is {angle_at_first * 1e3:.2f} mrad when the pads first meet "
            f"the cube (control step {first_contact}, press {press_at_first * 1e3:.4f} mm) and {angle_at_deepest * 1e3:.2f} "
            f"at the deepest press ({deepest_press * 1e3:.3f} mm), at worst {worst_angle * 1e3:.2f} over the press"
            + (f", and the object is {drift:.3f} mm from where the close found it" if np.isfinite(drift) else "")
            + (
                f"; at that deepest press the finger's own spring reads {load_at_deepest:.4f} N, three orders below what "
                f"a bare finger would need"
                if load_at_deepest is not None
                else ""
            )
            + (
                f"; the gel meets the object on {touching} particles, {overlap_at_deepest * 1e3:.4f} mm deep, which the "
                f"model's own contact law puts at {force_at_deepest:.2f} N against the object's own {weight:.2f} N weight"
            )
        )

        # **And what the lift does with it, which is the claim the carry is for.** The *lowest* point is printed beside
        # the net motion because a slide and a release are the same net number and not the same event: an object that is
        # let go halfway and an object that is dragged the whole way both end above where they started.
        if handover is not None:
            height = float(at_handover[2])
            lowest = height
            for lift_step in range(1, 61):
                try:
                    env.step(controller.act(env))
                except Exception:  # noqa: BLE001 - the same chaotic solve, and the number below is what it left
                    break
                now = float(np.asarray(state.body_q.numpy()[row][2], dtype=np.float64))
                if not np.isfinite(now):
                    break
                lowest = min(lowest, now)
                # **The gel's own end of the same load, read every step of the carry.** A hanging object is held by
                # friction, and the friction Newton applies is `mu * f_n` in magnitude rather than whatever a static
                # balance needs — so this is the step where the gel is asked for more than a press, and the step a mesh
                # that cannot take it turns inside out. See `TET_VOLUME_FLOOR`.
                here, inverted, tets = _worst_tet_volume(state, sensors)
                inverted_peak = max(inverted_peak, inverted)
                inverted_end, tets_total = inverted, tets
                if here < worst_tet:
                    worst_tet, worst_tet_step = here, lift_step
                    worst_tet_press = max(float(pad_press(sensor)[0]) for sensor in sensors.values())
            carried_vertically = float(np.asarray(state.body_q.numpy()[row][2], dtype=np.float64)) - height
            # **And the same window in the hand's own frame, which is where a slip lives.** The world number above is the
            # tool's motion less the arm's own tracking, and the two cannot be told apart from it: measured, the hand
            # itself rises **142.2 mm** of the 150 mm the command states. What the *grip* is asked is the object's motion
            # relative to the hand, and each pad's press is read beside it, because an object sliding under a press that
            # is still there is a different event from a grip that has unloaded. The contact buffer is deliberately not
            # read here: it is rewritten every sub-step, so a step in the middle of a 2 mm-per-step lift is not a step a
            # contact list describes.
            slid, along, hand_turn, hand_rise = _in_hand_slide(
                state, row, hand_row, fingers_at_handover, at_handover_pose, hand_at_handover
            )
            press_end = {name: float(pad_press(sensor)[0]) for name, sensor in sensors.items()}
            # **Where the load is *not*, which is the reading that says the pads are the only thing holding it.** Neither
            # the palm nor the jaws touch the object while the gel does: the hand's own contact sensor is the only channel
            # that could see a palm, and it reads exactly zero over the whole carry, so the object hangs from the gel's
            # friction and not from anything the hand is wedged against. Measured alongside it, the jaws read 0.00 N for
            # the reason §14.5 gives -- a pad in front of a jaw is what touches the object.
            print(
                f"[hold] over the same 60 steps: the palm's own contact sensor reads "
                f"{float(env.hand_forces()[0]):.3f} N and the jaws "
                f"{[round(float(value), 2) for value in env.jaw_forces()[0]]} N, so the gel is the only thing touching it"
            )
            print(
                f"[grip] over the same 60 steps and in the hand's frame: the object slides {slid * 1e3:+.3f} mm from "
                f"where the grip left it, {along * 1e3:+.3f} mm of that along the jaws' closing axis, while the hand "
                f"itself rises {hand_rise * 1e3:+.3f} mm of the same {0.15 * 1e3:.0f} mm and turns {hand_turn:.2f} deg; "
                f"each pad still reads {press_end['pad_left'] * 1e3:.4f} / {press_end['pad_right'] * 1e3:.4f} mm of press "
                f"at the end of it"
            )
            print(
                f"[face] over the first 60 steps of the lift the object moves {carried_vertically * 1e3:+.3f} mm vertically, "
                f"against the {0.15 * 1e3:.0f} mm the tool climbs, and its lowest point is {(lowest - height) * 1e3:+.3f} "
                f"mm from where the handover left it; the gel's worst tet is {worst_tet:+.4f} of its rest volume on "
                f"control step {worst_tet_step} of the lift at a {worst_tet_press * 1e3:.4f} mm press, with at most "
                f"{inverted_peak} tets inverted and {inverted_end} of the pad's {tets_total} still inverted at the end of it"
            )
            # The bound is a **carry** and not a trace: the tool climbs 150 mm over this window and an object that was
            # being dragged with it was measured at 0.009-0.155 mm before the gel's velocity was written at all. Half the
            # window is deliberately above the measured value so a slower lift is still a lift, and the number is printed
            # because "how much of the tool's own motion the object takes" is the measurement.
            assert lowest >= height - 1.0e-3, (
                f"the object fell {(height - lowest) * 1e3:.3f} mm below where the handover left it, so the pads let it "
                f"go rather than carrying it"
            )
            assert carried_vertically > 0.075, (
                f"the object rose {carried_vertically * 1e3:+.3f} mm over the first 60 steps of a lift whose tool climbs "
                f"{0.15 * 1e3:.0f} mm, against the 0.009-0.155 mm a teleported gel left it at: the gel is pressing the "
                f"object and not holding it, and `docs/04-hardware` §14.7 is what says which half is missing"
            )
            # **And the slip in the hand, because "carried" and "scraped along the pads" are the same world number.** The
            # grip measures **0.749 mm** over this window at :data:`GRASP_VISCOSITY`, against **6.36-6.45 mm** for the
            # same scene at the material's own viscosity -- which is the number this bound is a regression for, and the
            # only one of the two a video shows. Twice the measured value is the bound: a coat that loses its frame
            # again, or a grasp that goes back to crossing the mass at a height that cannot clear it, both cross it.
            assert slid < 0.0015, (
                f"the object slid {slid * 1e3:+.3f} mm inside the hand over the first 60 steps of the lift "
                f"({along * 1e3:+.3f} mm of it along the jaws' closing axis) while the hand itself rose "
                f"{hand_rise * 1e3:+.3f} mm, against the 0.749 mm this window measures at "
                f"`GRASP_VISCOSITY` and the 6.36-6.45 mm the same scene reads at the material's own: the coat is not "
                f"following its own frame again"
            )
    finally:
        env.close()
