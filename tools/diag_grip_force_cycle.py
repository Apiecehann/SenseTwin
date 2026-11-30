"""One press's records, and the numbers a trace reduces to.

``Sample`` is one step of the ramp, ``CloseEntry`` where the jaws found the object, and ``Press`` the summary the
verdict uses; ``_contact_start``, ``_window_fit`` and ``summarise`` are the pure measurements over a trace. Nothing
here touches the simulator, so a reduction can be read without building a scene.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from control.scripted import GRIPPER_GRASP_FORCE, GRIPPER_PRESS_STEP


RAMP_STEP = GRIPPER_PRESS_STEP
"""Width given up per control step while ramping [m] — the controller's own press rate, 0.05 mm."""


TARGET_FORCE = GRIPPER_GRASP_FORCE
"""The grip force the scripted close stops on [N] — imported from the controller rather than restated, so the check and the
close cannot disagree about what a grip is.

The verdict is whether **this** force is reachable by choosing an interference, and whether the rate the controller presses
at can resolve it. A peak-force threshold cannot answer either question: a ramp that goes far past the surface always
ends in hundreds of newtons, and that says nothing about whether 15 N is a place a controller can stop.
"""


@dataclass
class Sample:
    """One step of the ramp.

    Attributes:
        target: The finger joint position the channel asked for [m].
        position: The finger joint position the simulation reached [m].
        force: Largest jaw contact force magnitude [N].
    """

    target: float
    position: float
    force: float


@dataclass
class CloseEntry:
    """Where the jaws found the object at the instant the close began.

    Measured, not assumed: the jaws' closing axis is the direction between the two finger **link origins**, so no hand
    frame convention is involved. ``axis_offset`` is the cup's displacement along that axis, signed towards the second
    finger; ``lateral_offset`` is the perpendicular offset; ``height`` is the cup origin's height below the tool point;
    ``tilt`` is how far the closing axis is from horizontal.

    **Both offsets are horizontal projections, and that is not a detail.** The first version of this dataclass projected
    the full three-dimensional ``cup - tool`` vector onto the full three-dimensional closing axis, and the object sits
    about 56-118 mm *below* the jaw midpoint — so a hand tilted by ``θ`` contributed ``height · sin θ`` to the
    "misalignment". Measured on the reference cup, a tilt of -17 mrad and a height of -103 mm contribute **+1.75 mm**
    against a total measured projection of +1.33 mm: the contamination was larger than the quantity. It also flipped the
    sign, which is what exposed it — first contact should happen *earlier* the further off-centre the object is, and the
    contaminated number moved the other way. The report prints the tilt term as its own column so the size of that
    mistake stays visible.

    A cup centred on the jaws needs the *least* closure to touch: first contact is at ``(R − |axis_offset|) / cos tilt``,
    so ``axis_offset`` is the one entry number that should *predict* the onset, with a slope of about -1.

    Attributes:
        axis_offset: Cup axis minus jaw midpoint, projected on the **horizontal** closing direction [m]. Signed towards
            the second finger.
        lateral_offset: The same vector's component perpendicular to that direction, in the horizontal plane [m].
        height: Cup origin minus tool point, along world +z [m]; negative when the object is below the jaws.
        tilt: Angle of the closing axis out of the horizontal plane [rad]; positive when the second finger origin is
            higher.
        jaw_gap: Distance between the two finger link origins at close-entry [m].
        axis_world: The closing axis itself, as a world-frame unit vector.
        tilt_term: ``height · sin(tilt)`` [m] — what a three-dimensional projection would add to
            :attr:`axis_offset`. Kept as a field rather than a printed column because ``height`` and ``tilt`` are both
            in the table already and the product is what exposed the original mistake.
        cup_tilt: Total angle of the object's own axis from vertical [rad].
        cup_lean: The component of that axis's tilt **along the closing direction** [-]; positive when the object
            leans towards the second finger.

            This is the quantity the offset cannot see. The object is a cone that widens upward, so the two pads meet
            it at whichever height has ``radius == jaw gap / 2``. A cup displaced sideways reaches both pads at the
            same radius; a cup *leaning* towards one of them presents a surface ``R · sin(lean)`` closer on that side, so
            the pads contact at **different heights and therefore different radii** — one loads, the other has not
            arrived yet. A pure offset of 0.5 mm and a lean of 20 mrad are indistinguishable in :attr:`axis_offset`
            and completely different here.
    """

    axis_offset: float
    lateral_offset: float
    height: float
    tilt: float
    jaw_gap: float
    axis_world: tuple[float, float, float]
    tilt_term: float
    cup_tilt: float = 0.0
    cup_lean: float = 0.0

    @property
    def misalignment(self) -> float:
        """How far off the jaws' centre line the object sits, in the plane the pads close in [m]."""
        return abs(self.axis_offset)


def _contact_start(samples: list[Sample], threshold: float = 0.05) -> int | None:
    """Returns the index of the first sample whose force exceeds a threshold.

    Args:
        samples: The ramp.
        threshold: Force that counts as touching [N].

    Returns:
        The index, or ``None`` if the jaws never loaded.
    """
    for index, sample in enumerate(samples):
        if sample.force > threshold:
            return index
    return None


def _window_fit(
    samples: list[Sample], contact_position: float, low: float, high: float
) -> tuple[float, float, float, float, int] | None:
    """Fits force against interference over the samples whose force lies in a window.

    Fitting in a *force* window rather than hunting for the monotone run is deliberate: the trace's tail is noisy enough
    that a run detector either stops inside the toe or swallows the plateau, and a window states the range it describes.

    Args:
        samples: The ramp.
        contact_position: Finger position at first contact [m].
        low: Lower force bound of the window [N].
        high: Upper force bound of the window [N].

    Returns:
        ``(slope, intercept, interference_low, interference_high, count)``, or ``None`` if the window is too sparse.
    """
    inside = [sample for sample in samples if low <= sample.force <= high]
    if len(inside) < 4:
        return None
    interference = np.array([contact_position - sample.position for sample in inside])
    forces = np.array([sample.force for sample in inside])
    slope, intercept = np.polyfit(interference, forces, 1)
    return float(slope), float(intercept), float(interference.min()), float(interference.max()), len(inside)


@dataclass
class Press:
    """One repeat of the press, reduced to the numbers the verdict uses.

    Attributes:
        contact_position: Finger position at first contact [m].
        slope: Contact stiffness fitted through the force window a grip uses [N/m].
        intercept: The same fit's intercept, for locating the target force [N].
        low_x: Lowest interference in the fitted window [m].
        high_x: Highest interference in the fitted window [m].
        peak: Largest force seen [N].
        drift: How far the cup moved despite being held [m].
        entry: Where the jaws found the object when the close began.
    """

    contact_position: float
    slope: float
    intercept: float
    low_x: float
    high_x: float
    peak: float
    drift: float
    entry: CloseEntry

    @property
    def corrected_contact(self) -> float:
        """Onset with the entry misalignment divided out [m].

        First contact is at ``R − d₀ − |δ|``, so adding ``|δ|`` back removes the one entry quantity that should move the
        onset. If the branch is the approach arriving somewhere different, this is flat while :attr:`contact_position`
        is not — that comparison is the whole point of measuring the entry geometry.
        """
        return self.contact_position + self.entry.misalignment

    @property
    def target_interference(self) -> float:
        """Interference at which the fit crosses :data:`TARGET_FORCE` [m]."""
        return max(0.0, (TARGET_FORCE - self.intercept) / self.slope)

    @property
    def per_step(self) -> float:
        """Force one press step moves at this stiffness [N]."""
        return self.slope * RAMP_STEP


def summarise(samples: list[Sample], drift: float, entry: CloseEntry) -> Press | None:
    """Reduces one press trace to the numbers the verdict uses.

    Interference is measured from the trace rather than derived from a nominal radius: the sample where the force first
    rises *is* the contact point, so ``interference = contact position - current position`` needs no assumption about
    where the pads' faces are.

    The trace has structure, and reading a single point off it misreads it. Measured: the force reaches its target
    within a millimetre or two of first contact (a stiff *toe*), sits on a plateau, and then rises on a straighter
    spring. The plateau is why "the stiffness at the first crossing of the target" came out at 500 kN/m — a real number
    about the toe and a meaningless one about the spring, which is what the close actually has to invert.

    Args:
        samples: The ramp.
        drift: How far the cup moved despite being held [m].
        entry: Where the jaws found the object when the close began.

    Returns:
        The summary, or ``None`` if the trace never passed through the range a grip uses.
    """
    start = _contact_start(samples)
    if start is None:
        return None
    contact_position = samples[start].position
    fit = _window_fit(samples[start:], contact_position, 0.5 * TARGET_FORCE, 3.0 * TARGET_FORCE)
    if fit is None:
        return None
    slope, intercept, low_x, high_x, _ = fit
    return Press(
        contact_position=contact_position,
        slope=slope,
        intercept=intercept,
        low_x=low_x,
        high_x=high_x,
        peak=max(sample.force for sample in samples[start:]),
        drift=drift,
        entry=entry,
    )
