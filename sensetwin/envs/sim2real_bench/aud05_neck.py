"""Build the A05 neck, fretboard and string supports."""

import numpy as np
from .aud01_props import convex, lettering, surface
from .sim26_common import add_vis_cylinder


BRIDGE = ((0, -0.178, 0.0595), (0.071, 0.021, 0.005))
SADDLE = ((0, -0.176, 0.063), (0.052, 0.0027, 0.004))


def neck(a, wood, rose, ivory):
    def plank(name, outline, zlo, zhi, material):
        a.add_extruded_polygon(
            name, outline, zlo, zhi, material, bevel=0.0006,
        )
        convex(
            a, "col_" + name, [(*p, z) for p in outline for z in (zlo, zhi)]
        )

    # Round the neck underside to clear the cradle shoulders.
    neck_pts = []
    for y, half in ((-0.027, 0.020), (0.178, 0.015)):
        neck_pts.extend(
            (half * s, y, 0.035 + 0.016 * s * s)
            for s in np.linspace(-1, 1, 17)
        )
        neck_pts.extend(((half, y, 0.057), (-half, y, 0.057)))
    count = len(neck_pts) // 2
    faces = [
        (i, (i + 1) % count, (i + 1) % count + count, i + count)
        for i in range(count)
    ]
    faces.extend(
        [tuple(reversed(range(count))), tuple(range(count, 2 * count))]
    )
    surface(a, "neck", neck_pts, faces, wood, double_sided=True)
    convex(a, "col_neck", neck_pts)
    plank(
        "fingerboard",
        [
            (-0.020, -0.048),
            (0, -0.041),
            (0.020, -0.048),
            (0.016, 0.161),
            (-0.016, 0.161),
        ],
        0.056,
        0.061,
        rose,
    )
    head = [
        (-0.015, 0.160),
        (0.015, 0.160),
        (0.025, 0.192),
        (0.026, 0.253),
        (0.018, 0.265),
        (-0.021, 0.263),
        (-0.026, 0.250),
        (-0.024, 0.191),
    ]
    plank("headstock", head, 0.042, 0.058, wood)
    lettering(
        a,
        "headstock_script",
        "AODSK",
        0.038,
        lambda u, v: (u, 0.249 + v, 0.0581),
        ivory,
        italic=True,
    )


def frets(a, steel, rose, ivory):
    for i in range(1, 16):
        y = 0.161 - 0.337 * (1 - 2 ** (-i / 12))
        half = 0.016 + (0.161 - y) * 0.021
        a.add_tube_sweep(
            f"fret_{i}",
            [(-half, y, 0.0618), (half, y, 0.0618)],
            0.00092,
            steel,
            segments=10,
        )
        if i in (5, 7, 10, 12):
            add_vis_cylinder(
                a, f"dot_{i}", (0, y + 0.005, 0.06115), 0.0018, 0.0004, ivory
            )
    bridge(a, rose, ivory)


def bridge(a, rose, ivory):
    for name, pos, size, mat in [
        ("bridge", *BRIDGE, rose),
        ("saddle", *SADDLE, ivory),
        ("nut", (0, 0.161, 0.063), (0.034, 0.003, 0.004), ivory),
    ]:
        a.add_beveled_box(name, pos, size, mat, bevel=0.0005)
        a.add_col_box("col_" + name, pos, size)
