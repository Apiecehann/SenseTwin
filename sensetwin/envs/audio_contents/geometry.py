"""Shared stationary outlet surfaces (m, xyzw); tasks §17.7."""

import math


def funnel_panels():
    """Four overlapping inclined floors and four rim walls.

    Each floor descends from the 180 mm mouth to a nominal 24 mm square
    outlet; panel thickness leaves about 20 mm of clear opening.
    Overlap at the corners leaves continuous downhill paths, without closing
    the outlet. Boxes carry centre, half extents and xyzw orientation.
    """
    angle = math.atan2(0.08, 0.078)
    s, c = math.sin(angle / 2), math.cos(angle / 2)
    length = math.hypot(0.08, 0.078) / 2
    identity = (0.0, 0.0, 0.0, 1.0)
    return (
        ((0.449, 0.1, 0.21), (length, 0.09, 0.003), (0.0, s, 0.0, c)),
        ((0.551, 0.1, 0.21), (length, 0.09, 0.003), (0.0, -s, 0.0, c)),
        ((0.5, 0.049, 0.21), (0.09, length, 0.003), (-s, 0.0, 0.0, c)),
        ((0.5, 0.151, 0.21), (0.09, length, 0.003), (s, 0.0, 0.0, c)),
        ((0.407, 0.1, 0.25), (0.003, 0.096, 0.01), identity),
        ((0.593, 0.1, 0.25), (0.003, 0.096, 0.01), identity),
        ((0.5, 0.007, 0.25), (0.09, 0.003, 0.01), identity),
        ((0.5, 0.193, 0.25), (0.09, 0.003, 0.01), identity),
    )
