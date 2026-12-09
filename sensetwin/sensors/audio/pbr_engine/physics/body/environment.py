"""Which environment a compiled face radiates into.

The body compiler knows the role of every face it builds: a panel that
encloses the body's own cavity radiates outward only, while a panel that rests
on a bench or a bench that rests on the floor is imaged by the surface behind
it. That role *is* the environment, so it is stated where the face is built
rather than inferred afterwards from geometry.

Only the enclosed case is stated today. A resting face needs the scene to say
what holds it up, because the two candidates are level steps the observation
cannot choose between: a bench top loses 17 dB to the free dipole at its
lowest mode and gains 6 dB against a rigid plane, and it carries about a
quarter of an impact's radiated energy, so either statement moves a rendered
canary by a decibel or three. Assigning one without that statement would
replace a measured level with a guess.
"""
from __future__ import annotations

from ..sided_kernel import CAVITY, BackSide


def enclosed_face(thickness_m: float) -> BackSide:
    """A face whose back is the body's own cavity, so only the front radiates."""
    return BackSide(float(thickness_m), CAVITY)
