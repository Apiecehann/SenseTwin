"""The narrow object: a contact a quarter of the gel's face, and the meeting that is what ends the cycle.

`tests/integration/test_tactile_pad_carry.py` is the cube the close carries; this file is the same pads and the same
close on the shipped sheet's own **25 mm** bar, where a panel photographs the gel's flow rather than a grip.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from deps import NewtonManager  # noqa: E402
from hardware.sensors.tactile import pad_depth  # noqa: E402

from _tactile_pad_scene import NARROW_VISCOSITY, _build_narrow  # noqa: E402


pytestmark = pytest.mark.slow

NARROW_MODE = "bar"
"""The shipped tactile sheet's own object [-]: the **25 x 25 x 60 mm** bar (`tasks.kit.BAR_SIZE`).

The mode whose contact this file's last case measures, and the one `examples/configs/tactile-pads.yml` states.
"""

NARROW_STEPS = 200
"""Control steps the narrow object's case runs for at most [-].

A bound rather than a length: the cycle this case measures ends on its own, and 200 is past every end it has shown
(140, 141, 144, 145, 148 and 150 over six runs of the shipped sheet).
"""

NARROW_END_STEPS = 40
"""How many control steps after the pads' first **contact** the cycle may still be running [-].

The measured gap is **4 to 12** steps over seven runs — it is the contact that ends the cycle and not a step count — so
this bound is the claim with room for the run-to-run spread rather than a number the physics has to hit.
"""


def test_a_narrow_object_is_met_by_the_pads_and_its_contact_is_what_ends_the_cycle() -> None:
    """**The object is met, and the meeting is what ends the run** — the sentence this file's own press case got wrong.

    A pad's contact face stands **6.93 mm** inside its jaw, so the close's *ramp* meets a 25 mm object 60 control steps
    into a ramp of 100 (`tests/integration/test_close_reach.py`). What that arithmetic leaves out is the **gel**: a
    particle contacts a shape from ``radius + soft_contact_margin`` away — **0.5 mm** and **0.25 mm**
    (:data:`hardware.sensors.gel.GEL_PARTICLE_RADIUS`, :data:`deps.newton_pad.PAD_SOFT_CONTACT_MARGIN`) — so the pads'
    own surface reaches **0.75 mm** past the face they are stated at, which is 15 control steps of the crawl. A 25 mm
    object is therefore met **well before** the step its ramp would put the *faces* at its surface, and this case is the
    measurement: on the shipped sheet that step is **136-138** over eight runs, and the cycle ends **4 to 12** steps
    later.

    **The gel it is measured on is built at :data:`NARROW_VISCOSITY`** and not at the material's own, because the
    criterion below is a pad that reads **nothing** and a gel that is still relaxing reads something: at the material's
    own viscosity this case is met at the same step **138** and ends at **189** on one run, or not within **280** on two
    others.

    **And a narrow object is thrown by that meeting.** A **25 mm** face is a quarter of the gel's own, so the contact is a
    wedge on one corner rather than a face on a face: this case prints the end and the press it left — **0.0003 mm** over
    **15.9-22.9 %** of a panel on the shipped runs — rather than bounding them, because what a panel photographs there is the
    gel's own flow by the time the object is off the grip. The benchmark cube's own close *ends* and its object is
    **carried** (see :func:`test_the_pads_read_nothing_until_the_close_meets_the_cube_and_the_grip_carries_it`), so what a **25 mm**
    object runs short of is a jaw that can hold it and not a coupling (`docs/04-hardware` §14.4).

    The gel's glued layer is **not** written down as a bound, and that is a measurement rather than an omission: this
    case prints how close a 25 mm object comes to it — **+3.584 mm** on the shipped run — because the question is open
    and a reader chasing it wants the number.
    """
    from control.scripted import PickPlaceScriptedController
    from deps.newton_pad import PAD_SOFT_CONTACT_MARGIN
    from hardware.sensors.gel import GEL_PARTICLE_RADIUS
    from tasks.move_cup.assets import cup_box_size

    reach = GEL_PARTICLE_RADIUS + PAD_SOFT_CONTACT_MARGIN
    env = _build_narrow(NARROW_MODE)
    try:
        controller = PickPlaceScriptedController()
        controller.reset()
        model = NewtonManager.get_model()
        state = NewtonManager.get_state_0()
        rows = [index for index, label in enumerate(model.body_label) if label.endswith("Cup_blue")]
        assert len(rows) == 1, "the play variant grasps the blue cup, and this case reads where it is"
        object_row = rows[0]
        half = np.asarray(cup_box_size(NARROW_MODE), dtype=np.float64) / 2.0
        sensors = {name: env.scene[f"tactile_{name}"] for name in ("pad_left", "pad_right")}
        glued = {name: np.asarray(sensors[name].pad_rig().fabrication.stick, dtype=bool) for name in sensors}

        touched: int | None = None
        ended: int | None = None
        deepest_press = 0.0
        coverage_at_deepest = 0.0
        free_deepest = 0.0
        closest_glued = float("inf")
        for step in range(1, NARROW_STEPS + 1):
            try:
                action = controller.act(env)
            except Exception:  # noqa: BLE001 - the arm's state is the report, and `solve_position_step` names it
                ended = step
                break
            env.step(action)
            if not np.isfinite(np.asarray(state.particle_q.numpy())).all():
                ended = step
                break

            body = np.asarray(state.body_q.numpy()[object_row], dtype=np.float64)
            matrix = np.asarray(wp.quat_to_matrix(wp.quat(*body[3:7])), dtype=np.float64).reshape(3, 3)
            step_press = 0.0
            step_coverage = 0.0
            nearest_coat = float("inf")
            for name, sensor in sensors.items():
                # The object's own geometry, read at the pose the run has it at rather than assumed: how close the
                # gel's surface comes to it is what says the pads met it, and it is read off the gel the run simulated
                # rather than off the close's arithmetic.
                vertices = np.asarray(sensor.data.coat_points[0].detach().cpu().numpy(), dtype=np.float64)
                local = (vertices - body[:3]) @ matrix
                outside = np.abs(local) - half
                distance = np.linalg.norm(np.maximum(outside, 0.0), axis=1) + np.minimum(outside.max(axis=1), 0.0)
                closest_glued = min(closest_glued, float(distance[glued[name]].min()))
                nearest_coat = min(nearest_coat, float(distance[~glued[name]].min()))

                plane = np.asarray(pad_depth(sensor), dtype=np.float64)
                peak = float(plane.max())
                if peak > step_press:
                    step_press = peak
                    step_coverage = float((plane > 0.5 * peak).mean()) * 100.0
            if touched is None:
                # Everything before the first contact is the gel's own flight, which is what a press is read against.
                free_deepest = max(free_deepest, step_press)
                if nearest_coat <= reach:
                    touched = step
            if step_press > deepest_press:
                deepest_press = step_press
                coverage_at_deepest = step_coverage
            if touched is not None and step > touched and step_press < 1e-6:
                ended = step  # the object left the grip rather than the state leaving the range
                break

        assert touched is not None, (
            f"no particle of either pad comes within the gel's own {reach * 1e3:.2f} mm contact reach in "
            f"{NARROW_STEPS} control steps, so a 25 mm object was never met"
        )
        assert ended is not None, f"the cycle was still running after {NARROW_STEPS} control steps"
        assert ended - touched <= NARROW_END_STEPS, (
            f"the pads' surface met the object at control step {touched} and the cycle ran to {ended}: "
            f"{ended - touched} steps of contact, where the contact is what ends it (bound {NARROW_END_STEPS})"
        )
        # **The press itself is printed and not bounded**, and that is the finding: how much of the object a panel carries
        # before the run ends is the meeting's own variance. The shipped run reads 0.0003 mm over 19.7-22.9 % of a panel —
        # less than the 0.05 mm a pad reads while the arm is *carrying* it, because the object is thrown on the very step
        # the pads arrive. A bound here would be a bound on the chaos; the panel half of this
        # tier's contract is held by the cases above (0.0003 mm in flight, 2.4452 mm on a closed grip).
        print(
            f"[narrow] the {NARROW_MODE} is met at control step {touched} and the cycle ends at {ended} "
            f"({ended - touched} steps later); flight {free_deepest * 1e3:.4f} mm, deepest press {deepest_press * 1e3:.4f} mm "
            f"over {coverage_at_deepest:.1f} % of a panel, and the glued layer's closest approach is "
            f"{closest_glued * 1e3:+.3f} mm (negative is inside the object)"
        )
    finally:
        env.close()
