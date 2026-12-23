"""Build the dished mahogany body around the open soundhole."""

import math
import numpy as np
from pxr import UsdGeom
from scipy.interpolate import PchipInterpolator
from .aud01_props import convex, lettering, surface

HOLE_Y = -0.072
TOP = 0.057
HOLE_RADIUS = 0.026
SOUNDBOARD = 0.0022
BACK = 0.0025
WALL = 0.002


def polar_body():
    """Intersect rays from the soundhole with a symmetric outline."""
    levels = np.array(
        [
            -0.265,
            -0.261,
            -0.248,
            -0.227,
            -0.199,
            -0.175,
            -0.148,
            -0.119,
            -0.096,
            -0.079,
            -0.057,
            -0.034,
            -0.013,
            0.006,
            0.017,
            0.022,
        ]
    )
    widths = [
        0,
        0.034,
        0.061,
        0.079,
        0.087,
        0.085,
        0.073,
        0.056,
        0.050,
        0.052,
        0.062,
        0.065,
        0.059,
        0.043,
        0.021,
        0,
    ]
    width = PchipInterpolator(levels, widths)
    from scipy.optimize import brentq

    rows = []
    for theta in np.linspace(0, 2 * np.pi, 256, endpoint=False):
        cs, sn = np.cos(theta), np.sin(theta)
        limit = extent(levels, sn)

        def boundary(r):
            return abs(r * cs) - float(
                width(np.clip(HOLE_Y + r * sn, levels[0], levels[-1]))
            )

        r = (
            brentq(boundary, 0, min(0.30, limit))
            if boundary(min(0.30, limit)) > 1e-10
            else limit
        )
        rows.append((cs * r, HOLE_Y + sn * r))
    return np.asarray(rows)


def body(a, wood, etch):
    outline = polar_body()
    theta = np.linspace(0, 2 * np.pi, len(outline), endpoint=False)
    hole = np.stack(
        (HOLE_RADIUS * np.cos(theta), HOLE_Y + HOLE_RADIUS * np.sin(theta)),
        axis=1,
    )
    n = len(outline)

    def ring(xy, z):
        return np.column_stack([xy, np.full(n, z)])

    def skin(name, loops, mat):
        pts = np.vstack(loops)
        faces = [
            (
                j * n + i,
                j * n + (i + 1) % n,
                (j + 1) * n + (i + 1) % n,
                (j + 1) * n + i,
            )
            for j in range(len(loops) - 1)
            for i in range(n)
        ]
        uv = [(x / 0.18 + 0.5, (y + 0.265) / 0.30) for x, y, z in pts]
        return surface(a, name, pts, faces, mat, uvs=uv, double_sided=True)

    ribs = skin(
        "bent_mahogany_sides",
        [ring(outline, 0.0015), ring(outline, TOP - 0.0015)],
        wood,
    )
    tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0], np.zeros(n)))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    ribs.CreateNormalsAttr(np.tile(normal, (2, 1)).astype(np.float32))
    ribs.SetNormalsInterpolation("vertex")
    lengths = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
    u = np.r_[0, np.cumsum(lengths)] / lengths.sum()
    uv = [
        (h * 0.35, t * 2)
        for i in range(n)
        for h, t in [(0, u[i]), (0, u[i + 1]), (1, u[i + 1]), (1, u[i])]
    ]
    st = UsdGeom.PrimvarsAPI(ribs).GetPrimvar("st")
    st.SetInterpolation("faceVarying")
    st.Set(uv)
    skin(
        "soundboard_and_open_hole",
        [
            ring(outline, TOP - 0.0015),
            ring(outline, TOP),
            ring(hole, TOP),
            ring(hole, TOP - SOUNDBOARD),
        ],
        wood,
    )
    a.add_extruded_polygon("back", outline, 0, BACK, wood, bevel=0.0005)
    a.add_col_cylinder("internal_back", (0, HOLE_Y, BACK / 2), 0.029, BACK)

    label(a, etch)
    walls(a, n, outline, hole, theta)
    rosette(a, etch)


def label(a, etch):
    paper = a.mat("label_paper", (0.87, 0.76, 0.56), roughness=0.92)
    label_y = HOLE_Y - 0.001
    # Offset the label to keep it visible through the aperture.
    theta_label = np.linspace(0, 2 * math.pi, 80, endpoint=False)
    center_x = 0.031
    disc = [(center_x, label_y, 0.0028)] + [
        (center_x + 0.019 * math.cos(t),
         label_y + 0.026 * math.sin(t), 0.0028)
        for t in theta_label
    ]
    surface(
        a,
        "oval_paper_label",
        disc,
        [(0, j + 1, (j + 1) % 80 + 1) for j in range(80)],
        paper,
    )
    for word, width, dx in [
        ("AODSK", 0.032, 0.001),
        ("ukulele", 0.021, -0.006),
    ]:
        lettering(
            a,
            "label_" + word,
            word,
            width,
            lambda u, v: (center_x + dx + v, label_y - u, 0.0031),
            etch,
        )


def walls(a, n, outline, hole, theta):
    # Separate soundboard, back and bent ribs enclose air at both bouts.
    for i in range(0, n, 4):
        inds = np.arange(i, i + 5) % n
        for name, lo, hi in (
            ("soundboard", TOP - SOUNDBOARD, TOP),
            ("back", 0, BACK),
        ):
            convex(
                a,
                f"{name}_{i}",
                [
                    (*xy, z)
                    for j in inds
                    for xy in (outline[j], hole[j])
                    for z in (lo, hi)
                ],
            )
        convex(
            a,
            f"rib_{i}",
            [
                (
                    *(
                        outline[j]
                        + d
                        * np.array([math.cos(theta[j]), math.sin(theta[j])])
                    ),
                    z,
                )
                for j in inds
                for d in (-WALL, 0)
                for z in (0.002, TOP - 0.002)
            ],
        )


def rosette(a, etch):
    for i, (r, amp, freq) in enumerate(
        (
            (0.0284, 0, 1),
            (0.0325, 0, 1),
            (0.0303, 0.00155, 16),
            (0.0303, -0.00155, 16),
        )
    ):
        t = np.linspace(0, 2 * np.pi, 384, endpoint=False)
        radius = r + amp * np.sin(freq * t)
        pts = np.column_stack(
            (
                radius * np.cos(t),
                HOLE_Y + radius * np.sin(t),
                np.full(len(t), TOP + 0.00015),
            )
        )
        a.add_tube_sweep(
            f"rosette_{i}", pts, 0.00046, etch, segments=6, closed_loop=True
        )

    # Five-lobed flowers between two dark engraved rings.
    angles = np.linspace(0, 2 * math.pi, 14, endpoint=False)
    for i, angle in enumerate(angles):
        t = np.linspace(0, 2 * math.pi, 65, endpoint=False)
        petals = 0.00135 + 0.00053 * np.cos(5 * t)
        xy = np.column_stack(
            (
                0.0305 * np.cos(angle) + petals * np.cos(t),
                HOLE_Y + 0.0305 * np.sin(angle) + petals * np.sin(t),
            )
        )
        a.add_tube_sweep(
            f"rosette_flower_{i}",
            np.c_[xy, np.full(len(t), TOP + 0.00021)],
            0.00027,
            etch,
            segments=6,
            closed_loop=True,
        )


def extent(levels, sn):
    if abs(sn) <= 1e-8:
        return 0.2
    edge = levels[-1] if sn > 0 else levels[0]
    return (edge - HOLE_Y) / sn
