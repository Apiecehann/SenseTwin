"""The readers every tactile pad case shares, off the solver's own buffers and off the gel it simulated.

`tests/integration/test_tactile_pad.py` and the files beside it read the same five things twice over — the tet
volumes a carry leaves, the angle a pad's face sits at, the marker flow a press makes, the contact buffer the model's
own law is read from, and the slide of a carried body inside the hand — so they live here rather than in the first
file that needed them, and a case imports the reading it makes rather than restating it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from deps import NewtonManager  # noqa: E402
from hardware.kinematics import rotation_vector  # noqa: E402

# Cited by ``TET_INVERTED_REPORT``'s own docstring, which is the statement the two readings are taken against.
from _tactile_pad_scene import GRASP_VISCOSITY  # noqa: E402


TET_INVERTED_REPORT = True
"""Whether this case reads the gel's own tets and prints what a carried lift did to them [-].

**A tet with a negative volume is not a deformation, it is a mesh that has turned inside out**, and VBD's own element has
no positive-restoring-force answer for one — so it is worth reading. It is *printed* rather than bounded, because what
drives it is the wedge and the wedge is chaotic: four runs of this same case, all on the shipped body **before the gel was
written onto both halves of its contact pair**, left **0, 1, 1 and 278** of the two pads' 3,920 tets inverted at the end
of the carry, at worst excursions of **-0.12 .. -1.08** of a rest volume, against presses of **2.07-3.70 mm**. With the
contact the material states the case reads **0** tets inverted and a worst tet of **+0.7417** of a rest volume at a
**0.7851 mm** press, and at the viscosity a *carrying* sheet states (`GRASP_VISCOSITY`) the reading is **0** as well. A
bound there would be a bound on which run happened, which is the same finding this file's narrow case acts on.

**The deterministic half of the same claim is `tests/hardware/test_gel_shear.py`**: one pad, no scene, its glued face pinned
and a stated tangential load through its coat, where the shipped body's shear is converged at
:data:`~deps.newton_pad.VBD_ITERATIONS` and the 27-cell body's is not — **0.3949 mm** against its own converged
**0.1178 mm** at the tier's count, and **1.1138 mm** at the solver's own default of ten, i.e. **3.4x** and **9.5x** off
its own modulus. What the resolution is chosen against is *that*, and this is what a scene does with it.
"""


def _live_contact(manager: object) -> tuple[np.ndarray, np.ndarray] | None:
    """Returns the first **live** body-particle contact's penalty coefficients and shape indices, or ``None``.

    Read *at* a step rather than after a run, because the solve's own buffers are rewritten every sub-step: what a
    coefficient is on the step after the first contact is a different scene. ``None`` is a step whose contact buffer
    holds no pair with a coefficient yet, which is every step before the jaws meet the object.
    """
    contacts, soft = manager._contacts, manager._soft_solver  # noqa: SLF001  # the solve's own buffers, which is what is read
    count = int(np.asarray(contacts.soft_contact_count.numpy()).ravel()[0])
    if not count:
        return None
    penalty = np.asarray(soft.body_particle_contact_penalty_k.numpy(), dtype=np.float64)[:count]
    if not penalty.size or float(penalty.max()) <= 0.0:
        return None
    return penalty, np.asarray(contacts.soft_contact_shape.numpy(), dtype=np.int64)[:count]


def _worst_tet_volume(state: object, sensors: dict) -> tuple[float, int, int]:
    """Returns the gel's own state of health ``(smallest tet volume as a share of its rest, tets inverted, tets)``.

    A mesh's own answer to "is this body still a body": a tet's volume is what its four particles' own positions make of
    it, so a share at or below zero is an element turned inside out — a state VBD's elastic kernel has no restoring
    answer for, and one a *linear* measure of the deformation cannot see. The share is a ratio of two signed volumes
    taken in the same tet order, so it needs no rotation: the pad's own frame is wherever its body carried it.
    """
    from deps.newton_pad import pads

    worst = float("inf")
    inverted = 0
    total = 0
    particles = np.asarray(state.particle_q.numpy(), dtype=np.float64)  # type: ignore[attr-defined]
    for name in sensors:
        pad = pads()[name][0]
        tets = np.asarray(pad.rig.mesh.tets, dtype=np.int64)

        def volumes(points: np.ndarray) -> np.ndarray:
            a, b, c, d = (points[tets[:, i]] for i in range(4))
            return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0

        ratio = volumes(particles[pad.slice]) / volumes(np.asarray(pad.rig.mesh.vertices, dtype=np.float64))
        worst = min(worst, float(ratio.min()))
        inverted += int((ratio <= 0.0).sum())
        total += int(ratio.size)
    return worst, inverted, total


def _face_angle(sensor: object, face: np.ndarray) -> float:
    """Returns the acute angle between one pad's contact face and a world direction [rad].

    A pad's face normal is the ``z`` axis of the frame its own rays are stated in — the frame its gel is glued in — so
    measured against the *object's* own face normal this is the only statement of whether the two meet flat. Folded to
    the acute angle because a jaw is symmetric: a pad square on the face either way is square on it.
    """
    normal = np.asarray(sensor.pad_state(0)[0].pad_frame, dtype=np.float64)[:3, 2]
    cosine = abs(float(np.dot(normal, face))) / max(float(np.linalg.norm(normal)), 1e-9)
    return math.acos(min(1.0, cosine))


def _flow_mm(flow: np.ndarray, grid) -> np.ndarray:
    """Returns a pixel flow as the distance each marker moved on the elastomer [mm].

    The grid-independent form, and the one a bound belongs on: a flow in *pixels* is the same motion over a different
    pixel size, so a bound stated in pixels is a bound that changes when a sheet changes its grid.
    """
    return np.linalg.norm(flow, axis=1) * grid.pixel_size * 1e3


def _object_contacts(state: object, row: int) -> tuple[int, float, float, float]:
    """How the gel meets one body, read from Newton's own soft-contact buffer [-, m, N, N].

    **A contact is a pair of numbers the solver already computed**, so what a pad's *line* or *face* means is here rather
    than in the picture: every reported contact names one gel particle and one shape, and the distance from that
    particle's centre to the closest point of that shape is the overlap the model's own ``soft_contact_ke`` law turns
    into a normal force. Two faces meeting flat load every particle of the coat; a corner loads a few of them, which is
    what a wedge press *is*.

    The overlap is clamped at the particle's own radius, which is the measured behaviour rather than a convenience: a
    particle's centre comes to rest **on** the surface and no further, so ``ke`` times the radius is the most one contact
    can carry and the gel's whole force on an object is bounded by ``ke`` times the radius times the number in contact.

    Args:
        state: The solver state the contacts, particles and bodies of the last step are read from.
        row: The body row to count the contacts of [-].

    Returns:
        ``(particles in contact, deepest overlap [m], normal force the model's law implies [N], the bodies' own weight
        [N])`` — the last from the body's mass and the model's gravity, so the force can be read against what it has to
        hold. Zeroes when the model carries no particle-contact buffer at all.
    """
    import deps.newton_pad as pad_mod

    manager = getattr(pad_mod, pad_mod.MANAGER_CLASS_NAME, None)
    contacts = getattr(manager, "_contacts", None)
    model = NewtonManager.get_model()
    mass = float(np.asarray(model.body_mass.numpy())[row])
    gravity = abs(float(np.asarray(model.gravity.numpy()).reshape(-1)[2]))
    if contacts is None:
        return 0, 0.0, 0.0, mass * gravity
    count = int(np.asarray(contacts.soft_contact_count.numpy()).reshape(-1).sum())
    particle = np.asarray(contacts.soft_contact_particle.numpy())[:count]
    shape = np.asarray(contacts.soft_contact_shape.numpy())[:count]
    body_pos = np.asarray(contacts.soft_contact_body_pos.numpy())[:count]
    shape_body = np.asarray(model.shape_body.numpy())
    radius = np.asarray(model.particle_radius.numpy())
    ke = float(model.soft_contact_ke)
    points = np.asarray(state.particle_q.numpy())
    bodies = np.asarray(state.body_q.numpy())
    touching = 0
    deepest = 0.0
    force = 0.0
    for index in range(count):
        if int(shape_body[int(shape[index])]) != row:
            continue
        body = bodies[row]
        matrix = np.asarray(wp.quat_to_matrix(wp.quat(*body[3:7])), dtype=np.float64).reshape(3, 3)
        closest = body_pos[index] @ matrix.T + body[:3]
        reach = float(radius[int(particle[index])])
        overlap = min(reach, max(0.0, reach - float(np.linalg.norm(points[int(particle[index])] - closest))))
        touching += 1
        deepest = max(deepest, overlap)
        force += ke * overlap
    return touching, deepest, force, mass * gravity


def _in_hand_slide(
    state: object,
    row: int,
    hand_row: int,
    fingers_at_grip: np.ndarray,
    at_grip: np.ndarray,
    hand_at_grip: np.ndarray,
) -> tuple[float, float, float, float]:
    """How far a carried body has moved **inside the hand** since the grip [m, m, deg, m].

    **A world-frame carry is not this number, and the difference is the whole of a slip.** "The object rose 133.5 mm of the
    150 mm the tool climbs" is the body's motion in the world, which is the hand's own motion plus whatever the grip let
    go: the hand itself does not climb the 150 the command states — measured, it climbs **142.2 mm** — so the world number
    mixes the arm's own tracking with the grip's, and the object can be perfectly held at 142 mm of world motion. What the
    grip is asked is read here instead: the body's centre expressed in the hand's frame **at the grip**, so the hand's own
    rotation is not charged to the object, less the same vector at the grip. Its component along the jaws' closing axis is
    the part the jaws cannot see at all — the object sinking between them.

    Args:
        state: The solver state both poses are read from.
        row: The carried body's row.
        hand_row: The hand body's row.
        fingers_at_grip: ``(2, 3)`` positions of the two finger bodies at the grip, in closing-axis order [m].
        at_grip: The carried body's ``(7,)`` pose at the grip.
        hand_at_grip: The hand's ``(7,)`` pose at the same step.

    Returns:
        ``(slid, along, hand_turn, hand_rise)`` — the centre's displacement relative to the hand [m], its component along
        the closing axis [m], the hand's own rotation since the grip [deg], and how far the hand itself rose [m].
    """
    bodies = np.asarray(state.body_q.numpy(), dtype=np.float64)
    hand_now, body_now = bodies[hand_row], bodies[row]
    grip = np.asarray(wp.quat_to_matrix(wp.quat(*hand_at_grip[3:7])), dtype=np.float64).reshape(3, 3)
    now = np.asarray(wp.quat_to_matrix(wp.quat(*hand_now[3:7])), dtype=np.float64).reshape(3, 3)
    axis = fingers_at_grip[1] - fingers_at_grip[0]
    axis = grip.T @ (axis / max(float(np.linalg.norm(axis)), 1e-9))
    vector = grip.T @ (body_now[:3] - hand_now[:3]) - grip.T @ (at_grip[:3] - hand_at_grip[:3])
    turn = np.asarray(rotation_vector(grip.T @ now), dtype=float)
    return (
        float(np.linalg.norm(vector)),
        float(np.dot(vector, axis)),
        float(np.degrees(np.linalg.norm(turn))),
        float(hand_now[2] - hand_at_grip[2]),
    )
