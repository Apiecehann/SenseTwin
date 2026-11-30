"""A task's own scene with two gel pads on the jaws: where they land, that they stay glued, and that they read.

`tests/deps/test_newton_pad.py` holds the builder writes and the two kernels without a scene.
`tests/hardware/test_gel.py` holds one pad in a model of its own. This file is the whole thing on the task's own scene,
which is the only place the four claims below can be made at once:

* the model carries one body per pad per environment, at the particle offsets the solver's own layout gives them;
* each pad **lands on its jaw's face and on the frame its own rays are stated in**, measured against the jaw's collision
  geometry and against the read particles rather than against the config — the frame half is what a mis-seated pad fails,
  and it fails *silently*, because a ray that misses the coat is reported as a pad at rest;
* the gel stays glued and undeformed while the jaws move — which is what the placement is for, and what a pad left where
  the builder put it would fail;
* **a pad reads nothing while the arm moves and reads the contact when it arrives** — the gel is carried by the frame it
  is glued to, so its picture is a function of what it touches and not of how fast the arm is going, *and* the markers
  that picture is drawn with move when the gel is deformed; and
* and the run is finite over a scripted episode, which is the assertion that the pad does not fight the hand it is glued
  to (``deps.newton_pad.clear_particle_collision``).

Two pads because that is the pair the tier is for: one pad per jaw is what a grasp reads with, and a single-pad run is a
different measurement (the other jaw still collides with the gel).

**This file is the coupling and the closing axis; the subject is split across the files beside it.** The coupled
arm's own close — free space, the press, the angle, the carry and the route — is `test_tactile_pad_carry.py`, the
task's own model is `test_tactile_pad_model.py`, and the narrow object's contact is `test_tactile_pad_narrow.py`;
the entry every one of them states a pad with, the builders they call and the values they are stated at are
`_tactile_pad_scene.py`, and the readers off the solve's own buffers are `_tactile_pad_read.py`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from deps import NewtonManager  # noqa: E402
from deps.newton_pad import PAD_COUPLING_PROXY  # noqa: E402

# ``GRASP_VISCOSITY`` and ``_worst_tet_volume`` are attributes of this module on purpose: the two
# ``examples/render-video-tactile-cube*/pads.yml`` sheets and `tests/hardware/test_gel_shear.py` cite them on
# this path, so they are re-exported from the sibling that owns them rather than left pointing at nothing.
from _tactile_pad_read import _face_angle, _live_contact, _object_contacts, _worst_tet_volume  # noqa: E402
from _tactile_pad_scene import (  # noqa: E402
    CLOSE_HANDOVER_STEPS,
    FACE_ANGLE_MRAD,
    GRASP_VISCOSITY,
    _build_play,
    _launches_at_capture,
)


pytestmark = pytest.mark.slow

PROXY_PRESS_CEILING = 2.0e-3
"""The most press a pad on this coat may read while a close is *carrying* rather than crushing the object [m].

A gel 5.93 mm thick pressed by a **60 mm** cube: measured on a scene whose shapes carry the gel's own contact material,
the two pads read **0.7475 / 0.7552 mm**. The ceiling is set 2.6x above the widest of those and is what separates a press
from the crush the same case read when the law the solve
integrated was a mean of the gel's spring with a rigid shape's own number — **3.8680 / 10.1726 mm**
(`docs/04-hardware` §14.2).
"""

PROXY_PRESS_AGREEMENT = 2.5e-4
"""How far apart the two pads' presses may be while both are on one object [m].

Two jaws closing on one cube meet it with the same press: measured, **0.0077 mm** apart. A quarter of a millimetre is
thirty times that and still more than an order of magnitude inside the
**6.30 mm** the crushed scene read, so the bound separates agreement from two jaws measuring different scenes.
"""

PROXY_CARRY = 2.0e-3
"""How far the object must move with the tool over the first 60 steps of the lift [m].

The tool climbs **150 mm** and the coupled arm — the route this one reproduces — lifts **141.5 mm** at the gel this scene
is built with (:data:`GRASP_VISCOSITY`) and **133.3-133.5 mm** at the material's own. The **proxy** route's grip is the
gel's and not the couple's: at :data:`GRASP_VISCOSITY` it moves the object
**+141.570 mm**, and at the material's own **1.7857e4 Pa s** the same case and the same pads read **+6.880**, **+28.463**
and **+31.843 mm** over three runs — **held** (its lowest point stays within **-0.010 mm** of the handover, inside
:data:`PROXY_SLIP`) and *shearing through the jaws*. So the bound is where "goes up with the tool" separates from "does
not" — **-9.042 mm** when the coat was crushed — rather than a number to hit, and **2 mm** is what that is: a seventieth
of what the coupled route makes, and three times the lowest rise the material's own viscosity has shown.
**Stated in metres, because that is the unit the report is converted from**: the case prints its rise in millimetres, so
the bound is compared in the unit it states, and a comparison that took the report as it stands asserted **0.002 mm**
here.
"""

PROXY_SLIP = -5.0e-3
"""How far the object may fall from where the handover left it while the jaws hold it [m].

The jaws grip the cube through friction, so a grip that is only touching lets it slide: measured, the held object's
lowest point over the first 60 steps is **+0.000 mm** from the handover, against **-9.042 mm** when the coat was crushed
and the cube squirted out. Five millimetres is half the object and well outside the held reading — and the unit is what
makes it five: taken against the case's own millimetre report, this bound is **5 um**, which a gel settling under its own
weight is enough to cross. Measured, the run that exposed that reads **-0.019 mm** (with the material at the gel's own
viscosity, where the same case slides — see :data:`PROXY_CARRY`).
"""


def test_the_proxy_coupling_resolves_the_coupled_ones_own_close() -> None:
    """**The second coupling, on the same scene**: the contact resolved by a solver that holds both bodies.

    `docs/04-hardware` §14.7 names two couplings and this is the other one: Newton's virtual-proxy coupler, built by
    ``deps.newton_proxy``, partitions the model into a rigid entry and a soft one and hands the palm and the jaws to the
    soft entry as virtual bodies — so the gel's contact with the cube is resolved inside the particle solve, once, with
    the reaction harvested rather than injected.

    It is one scene with one field changed, which is the only way the two numbers are comparable at all: the same rigid
    solver block, the same sub-step count and the same collision pipeline, so what differs is where the contact is
    resolved and nothing else.

    **And it now resolves the coupled arm's own close, which took the material being written onto both halves of the
    pair.** Until it was, this route's outcome was not reproducible at all: over five runs of this one case the pads read
    **0.0022 mm** (no contact at all), **2.9916 / 7.5144 mm**, **3.2703 / 2.4893 mm**, **4.2010 / 14.9492 mm** and
    **12.3576 / 5.3929 mm**, the close handed over at **162**, **184** and **188** and once never, and the object slipped
    **-9.659 mm** of the tool's 150 or was carried **+147.035 mm**. The cause was not the solve: the law a particle and a
    shape are given is the **mean** of the two materials, and the shape half was Newton's own rigid-contact
    ``ShapeConfig.ke`` = **2.5e3 N/m**, which on this coat's own **242.2 N/m** puts the contact at **5.66x** the
    material and the damping at **21.15x** it — a gel 5.93 mm thick being pressed with nearly six times the force it
    states (`docs/04-hardware` §14.2, `tests/hardware/test_gel_material.py`). Measured with the gel on both halves and the
    material at **1 Pa s**, the same case reads **0.7623 / 0.7744 mm** and **0.7561 / 0.7668 mm** over two runs, hands
    over at **162** both times, and carries the object **+141.556** and **+141.568 mm** of the **150 mm** the tool climbs.
    So what this file printed while the spread was wider than the claim is asserted, at the bounds
    :data:`PROXY_PRESS_CEILING`, :data:`PROXY_PRESS_AGREEMENT`, :data:`PROXY_CARRY` and :data:`PROXY_SLIP` state.

    **And this is the route with no second evaluation of the law anywhere in its graph.** The coupled close's kernel sits
    in the captured graph once per sub-step; this route's does not, and harvests a proxy wrench per sub-step instead
    (``SolverVBD.coupling_harvest_proxy_wrenches``). Both counts are taken while the build captures, which is the only
    moment a Python-level counter sees inside a graph, and each case reads the count of the coupling it builds
    (``_launches_at_capture``). They are read against the same sub-step number because the two scenes are one field
    apart and ``pad_solver`` states the sub-step count either way (`tests/deps/test_newton_pad.py`,
    `tests/deps/test_newton_proxy.py`).

    **And the carry is the gel's, which is the one reading here the material's own viscosity moves.** At **1.7857e4 Pa s**
    the same pads read the same press — **0.7975-0.8009 / 0.7947-0.7985 mm** over three runs — and hand over at **162**
    every time, and the object rises only **+6.880 .. +31.843 mm**: held, and shearing through the jaws. So what this
    route reproduces is the *close* and not the *grip*, and :data:`PROXY_CARRY` is the floor that states it
    (`docs/04-hardware` §14.7).

    **And the coefficient the particles meet on that close is the material's own.** The law VBD integrates for a
    body-particle pair is the pair's **mean** — arithmetic for ``ke``/``kd``, geometric for ``mu`` — so writing the gel
    onto both halves is what makes it one number rather than a compromise, and this case reads the live coefficients off
    the solve's own contact buffer at the first step a contact exists and holds them to that mean (``np.allclose``,
    against the model's scalar and every live contact shape's own ``ke``). *Which* route evaluates that law at all is the
    count this case and the coupled close above take at capture; this is the value the coupled route hands across
    (`docs/04-hardware` §14.2).
    """
    from control.scripted import PAD_GRASP_PRESS, PickPlaceScriptedController
    from deps import newton_proxy
    from hardware.sensors.tactile import pad_press

    counts, env = _launches_at_capture(PAD_COUPLING_PROXY)
    try:
        controller = PickPlaceScriptedController()
        controller.reset()
        model = NewtonManager.get_model()
        state = NewtonManager.get_state_0()
        rows = [index for index, label in enumerate(model.body_label) if label.endswith("Cup_blue")]
        assert len(rows) == 1, "the play variant grasps the blue cube, and this case reads where it is"
        row = rows[0]
        sensors = {name: env.scene[f"tactile_{name}"] for name in ("pad_left", "pad_right")}
        manager = newton_proxy.manager_class()

        # **The same count on the other route**: no second evaluation of the contact law is in this graph at all, and the
        # wrench the destination solve applied is harvested once per sub-step instead.
        substeps = int(env.cfg.sim.physics.num_substeps)
        assert counts["reaction"] == 0 and counts["apply"] == 0, (
            f"the proxy route launched the coupled reaction ({counts}): the route that resolves the contact inside the "
            f"particle solve is the route that has no second evaluation of the law to hand across"
        )
        assert counts["harvest"] == substeps, (
            f"the proxy route harvested nothing ({counts}) on a build that captures {substeps} sub-steps, so the wrench "
            f"the destination solve applied is not what the body is handed"
        )

        entered: int | None = None
        handover: int | None = None
        died: int | None = None
        contact: tuple[np.ndarray, np.ndarray] | None = None
        presses: dict[str, float] = {"pad_left": 0.0, "pad_right": 0.0}
        for step in range(1, CLOSE_HANDOVER_STEPS + 200):
            phase_before = controller.last_phase
            try:
                env.step(controller.act(env))
            except Exception:  # noqa: BLE001 - the same chaotic solve, and what it left is what is reported
                died = step
                break
            if contact is None:
                contact = _live_contact(manager)
            if phase_before == "close" and entered is None:
                entered = step
            if phase_before == "close" and controller.last_phase != "close":
                handover = step
                break
            for name, sensor in sensors.items():
                presses[name] = max(presses[name], float(pad_press(sensor)[0]))

        assert entered is not None, "the cycle was never in its close, so this scene is not the one the coupled arm runs"
        assert died is None, (
            f"this route left the representable range at control step {died} on the shipped lattice: its *outcome* is "
            f"what this case reports, but a solve that does not finish is a different statement"
        )
        assert contact is not None, (
            "the proxy route never put a body-particle contact in front of the solve to be read, so this close met the "
            "object without the coefficient below ever being stated"
        )
        penalty, shapes = contact
        shape_ke = np.asarray(model.shape_material_ke.numpy(), dtype=np.float64)
        live = penalty > 0.0
        assert live.any(), "the contact buffer carried no live contact"
        pair = 0.5 * (float(model.soft_contact_ke) + shape_ke[shapes[live]])
        assert np.allclose(penalty[live], pair), (
            f"the particle's own coefficient is {penalty[live].min():.6g}..{penalty[live].max():.6g} N/m where the "
            f"pair's arithmetic mean is {pair.min():.6g}..{pair.max():.6g}, so the law VBD integrates is not the one "
            f"this model's own soft-contact numbers describe"
        )
        assert np.allclose(float(model.soft_contact_ke), pair), (
            f"the model's own soft_contact_ke ({float(model.soft_contact_ke):.6g} N/m) is not the pair's mean "
            f"({pair.min():.6g} N/m) on this scene, so the gel a particle meets is not the material the model states: "
            f"the shapes a pad can touch have to carry the gel's own contact numbers, because the law is a mean of the "
            f"two (`hardware.sensors.gel.apply_gel_contacts`, §14.2)"
        )
        # **The gel is the material on this scene, and that is what made this route reproducible.** With the shapes a pad
        # can touch left on Newton's own ``ShapeConfig.ke`` the law the solve integrates is a *mean* of the gel's spring
        # with a rigid contact's, i.e. **5.66x** the material on this coat (§14.2): measured, the pads then read
        # **3.8680 / 10.1726 mm** — a crush, on a gel 5.93 mm thick — and the object **slipped -9.042 mm**. With the
        # material written onto both halves of every pair the same scene reads **0.7623 / 0.7744 mm** and
        # **0.7561 / 0.7668 mm** over two runs, carries the object **+141.556** and **+141.568 mm** of the tool's
        # **150 mm**, and hands over at **162** both times. So what used to be printed is asserted: the two pads are a
        # press apart and not a crush. Its **carry** is the one reading the material's own viscosity moves — the object
        # shears through the jaws at **1.7857e4 Pa s** — and :data:`PROXY_CARRY` is where that floor is stated.
        assert handover is not None, (
            f"the close never handed over inside the {CLOSE_HANDOVER_STEPS + 200} steps allowed, which on a scene whose "
            f"pads read {presses['pad_left'] * 1e3:.4f} / {presses['pad_right'] * 1e3:.4f} mm is a criterion that never "
            f"came true"
        )
        for name, value in presses.items():
            assert PAD_GRASP_PRESS <= value <= PROXY_PRESS_CEILING, (
                f"{name} read {value * 1e3:.4f} mm of press against the {PAD_GRASP_PRESS * 1e3:.3f} mm the close's own "
                f"criterion asks for and the {PROXY_PRESS_CEILING * 1e3:.3f} mm a gel 5.93 mm thick can carry: past the "
                f"ceiling is the coat being crushed by a contact stiff against a rigid shape's own number rather than "
                f"the material's (§14.2)"
            )
        assert abs(presses["pad_left"] - presses["pad_right"]) < PROXY_PRESS_AGREEMENT, (
            f"the pads read {presses['pad_left'] * 1e3:.4f} and {presses['pad_right'] * 1e3:.4f} mm, which is "
            f"{abs(presses['pad_left'] - presses['pad_right']) * 1e3:.4f} mm apart: two jaws closing on one object meet "
            f"it with the same press"
        )
        height = float(np.asarray(state.body_q.numpy()[row][2], dtype=np.float64))
        lowest = height
        if handover is not None:
            for _ in range(60):
                try:
                    env.step(controller.act(env))
                except Exception:  # noqa: BLE001
                    break
                now = float(np.asarray(state.body_q.numpy()[row][2], dtype=np.float64))
                if not np.isfinite(now):
                    break
                lowest = min(lowest, now)
        carried = float(np.asarray(state.body_q.numpy()[row][2], dtype=np.float64)) - height
        record = (
            f"[proxy] the close entered at {entered}, "
            + (f"handed over at {handover}" if handover is not None else "never handed over")
            + f"; the pads reach {presses['pad_left'] * 1e3:.4f} / {presses['pad_right'] * 1e3:.4f} mm"
        )
        if handover is not None:
            record += (
                f"; over the first 60 steps of the lift the object moves {carried * 1e3:+.3f} mm of the "
                f"{0.15 * 1e3:.0f} mm the tool climbs, its lowest point {(lowest - height) * 1e3:+.3f} mm from where "
                f"the handover left it"
            )
        if died:
            record += f"; the run left the representable range at {died}"
        # **Printed before either bound is asserted**, so a run that crosses one still reports what it read: these are the
        # two readings the bounds below are stated against, and a failure that swallowed them is a failure with no number
        # in it (which is how the unit slip below went unnoticed).
        print(record)
        assert carried > PROXY_CARRY, (
            f"the object moved {carried * 1e3:+.3f} mm of the {0.15 * 1e3:.0f} mm the tool climbs over the first 60 "
            f"steps of the lift, so the grip this close took is not carrying it"
        )
        assert lowest - height > PROXY_SLIP, (
            f"the object's lowest point fell {(lowest - height) * 1e3:+.3f} mm from where the handover left it, so it "
            f"slipped in the jaws rather than being held"
        )
    finally:
        env.close()


FREE_SPIN_FLOOR_MRAD = 20.0
"""How far off the object's own face the pads land when nothing aims the closing axis [mrad].

**The control arm of :data:`FACE_ANGLE_MRAD`**, and it is measured rather than quoted because the fix's whole claim is
the *difference*: a free spin about a vertical approach is harmless for a surface of revolution and several degrees wrong
for a flat face, and over the pad's own 40 mm several degrees is a wedge wider than the press. Measured at the pads' first
contact, the free arm reads **78.8 mrad**, against the **under 1.5 mrad** the aimed arm reads at the same moment: the floor is
set an order of magnitude above the aimed reading and half of the free one, so it separates the two without being a number
the spin has to hit.
"""

FREE_SPIN_STEPS = 140
"""Control steps the free-spin case runs for at most [-]: the pads' first press is at **99** and the arm is still running
at 140, where its press reads **0.638 mm** against the aimed close's **1.34 mm**. The bound is where the *first contact*
is read rather than where the run ends, so this only has to reach past it."""


def test_a_free_closing_axis_meets_the_cube_on_an_edge() -> None:
    """**The control arm**: the same sheet with nothing aiming the jaws, which is what a padded run did before.

    One number, and it is the one the fix is about: the pad's face against the cube's own face at the deepest press this
    run reaches. With the axis free the two are several degrees apart, and the two faces therefore meet along the cube's
    *edge*: the press is a wedge whose deepest point is a single corner of the panel and which runs to zero across it,
    against the **0.769-0.774 mm** that same close puts into the gel once the faces are parallel. This is the defect
    :data:`~control.scripted.CLOSING_AXIS_OBJECT` removes, kept as a case so the number it removes stays measured.

    Read at the first contact rather than at the deepest press, which is the change the carry made (see
    :data:`FREE_SPIN_FLOOR_MRAD`): a gel that grips slides its own pads flat within forty steps, so a later read is the
    relaxation and not the wedge.
    """
    from control.scripted import PickPlaceScriptedController
    from hardware.sensors.tactile import pad_press

    env = _build_play(closing_axis="free")
    try:
        assert env.cfg.grasp_closing_axis == "free", "the control arm is the sheet that states it"
        controller = PickPlaceScriptedController()
        controller.reset()
        model = NewtonManager.get_model()
        state = NewtonManager.get_state_0()
        rows = [index for index, label in enumerate(model.body_label) if label.endswith("Cup_blue")]
        assert len(rows) == 1, "the play variant grasps the blue cube, and this case reads where it is"
        row = rows[0]
        sensors = {name: env.scene[f"tactile_{name}"] for name in ("pad_left", "pad_right")}

        first_step: int | None = None
        first_press = 0.0
        angle_at_first = 0.0
        touching_at_first = 0
        deepest_press = 0.0
        angle_at_deepest = 0.0
        for step in range(1, FREE_SPIN_STEPS + 1):
            try:
                env.step(controller.act(env))
            except Exception:  # noqa: BLE001 - the wedge is what ends this run, and the angle is read at its start
                break
            cube = np.asarray(state.body_q.numpy()[row], dtype=np.float64)
            if not np.isfinite(cube).all():
                break
            face = np.asarray(wp.quat_to_matrix(wp.quat(*cube[3:7])), dtype=np.float64).reshape(3, 3)[:, 1]
            press = max(float(pad_press(sensor)[0]) for sensor in sensors.values())
            if press <= 5e-5:
                continue
            angle = max(_face_angle(sensor, face) for sensor in sensors.values())
            if first_step is None:
                first_step, first_press, angle_at_first = step, press, angle
                touching_at_first, _, _, _ = _object_contacts(state, row)
            if press > deepest_press:
                deepest_press, angle_at_deepest = press, angle

        assert first_step is not None, (
            f"neither pad read a press in {FREE_SPIN_STEPS} control steps, so there was no face for the jaws to be off"
        )
        assert angle_at_first * 1000.0 > FREE_SPIN_FLOOR_MRAD, (
            f"a free closing axis met the cube {angle_at_first * 1e3:.1f} mrad off its own face at the pads' first "
            f"contact (control step {first_step}, press {first_press * 1e3:.4f} mm), where this case's floor is "
            f"{FREE_SPIN_FLOOR_MRAD} mrad and the aimed axis reads 1.5: the two faces are meeting along the cube's edge, "
            f"and the wedge that makes is {40.0 * math.sin(angle_at_first):.2f} mm across the pad's own 40 mm"
        )
        print(
            f"[spin] with the closing axis free the pads meet the cube at {angle_at_first * 1e3:.1f} mrad "
            f"({math.degrees(angle_at_first):.2f} deg, a {40.0 * math.sin(angle_at_first):.2f} mm wedge) on control step "
            f"{first_step} at {first_press * 1e3:.4f} mm of press, against 1.5 mrad when the task aims them; the gel "
            f"meets the object on {touching_at_first} particles there and the close has relaxed the angle to "
            f"{angle_at_deepest * 1e3:.1f} mrad by its deepest press ({deepest_press * 1e3:.4f} mm)"
        )
    finally:
        env.close()
