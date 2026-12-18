"""Rebuild the paired double-ended marker USDs and wrap artwork."""

import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .d06_geometry import HERE, box_points, hull, loft, make_stage, material, mesh, rigid, save

COLORS = {"red": (0.62, 0.009, 0.014), "blue": (0.008, 0.031, 0.47), "black": (0.021, 0.020, 0.022)}
TIP_Y = 56
MOUTH_Y = -21
SOCKET_RADIUS = 8.4
SECTORS = 16


def font(size, cjk=False):
    names = (
        ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "C:/Windows/Fonts/simhei.ttf"]
        if cjk
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-BoldOblique.ttf",
            "C:/Windows/Fonts/arialbi.ttf",
        ]
    )
    return ImageFont.truetype(str(next(Path(f) for f in names if Path(f).is_file())), size)


def artwork():
    im = Image.new("RGB", (2048, 1536), (24, 24, 26))
    d = ImageDraw.Draw(im)
    for y in (384, 1152):
        d.text(
            (1024, y - 40),
            "MARKER",
            font=font(330),
            anchor="mm",
            fill=(32, 32, 34),
            stroke_width=22,
            stroke_fill=(246, 245, 242),
        )
        d.text((1024, y + 152), "大双头·记号笔", font=font(90, True), anchor="mm", fill=(228, 227, 224))
        for x, direction, name in [(185, -1, "细"), (1863, 1, "粗")]:
            d.polygon(
                [
                    (x + 94 * direction, y),
                    (x + 32 * direction, y - 73),
                    (x - 95 * direction, y - 73),
                    (x - 95 * direction, y + 73),
                    (x + 32 * direction, y + 73),
                ],
                fill=(242, 241, 237),
            )
            d.text((x - 12 * direction, y), name, font=font(78, True), anchor="mm", fill=(30, 30, 31))
    im.save(HERE / "d06_marker_wrap.png")


def ring(y, radius, n=64):
    a = np.arange(n) * (2 * math.pi / n)
    return np.column_stack((radius * np.cos(a), np.full(n, y), radius * np.sin(a)))


def shell(stage, path, profile, mat):
    return loft(stage, path, [ring(y, r) for y, r in profile], mat, ends=True)


def drum(stage, path, y0, y1, radius, r1=None):
    hull(
        stage,
        path,
        np.vstack((ring(y0, radius, 32), ring(y1, radius if r1 is None else r1, 32))),
        collision=True,
    )


def molded_cap(stage, path, mat, direction=1, offset=0):
    def at(y):
        return offset + y * direction

    profile = [
        (-21, 8.4),
        (-21, 9.4),
        (-20.5, 9.86),
        (18.8, 9.86),
        (20.6, 9.65),
        (21, 8.8),
        (21, 6.5),
        (19.5, 5.9),
        (19.5, 0.15),
    ]
    # Keep the lip open. The inner surface terminates at the bottom of the socket.
    loft(stage, path + "/Cup", [ring(at(y), r) for y, r in [(13, 0.15), (13, 8.4)] + profile], mat)
    for i in range(SECTORS):
        a = 2 * math.pi * i / SECTORS
        sections = []
        for y, shrink in [(-19.7, 0.35), (-18.8, 1), (17.9, 1), (19.7, 0.35)]:
            t = np.linspace(-0.092, 0.092, 9)
            r = 9.77 + 0.48 * np.cos(t / 0.092 * math.pi / 2) * shrink
            sections.append(np.column_stack((r * np.cos(a + t), np.full(9, at(y)), r * np.sin(a + t))))
        loft(stage, path + f"/GripRib_{i:02}", sections, mat, ends=True)
    clip = box_points((0, at(2.5), -9.85), (5.6, 31, 1.4))
    hull(stage, path + "/AntiRollFlat", clip, mat)
    return clip


def build(tag):
    stage, root = make_stage("PenBody_" + tag)
    rigid(stage, root, 22)
    vis, col = root + "/Visual", root + "/Collision"
    black = material(stage, "BlackABS", (0.020, 0.020, 0.022), 0.34)
    lettering = material(stage, "BarrelPrint", (0.025, 0.025, 0.026), 0.38, texture="d06_marker_wrap.png")
    white = material(stage, "WhiteBands", (0.92, 0.92, 0.90), 0.42)
    color = material(stage, "ColorCode", COLORS[tag], 0.36)
    felt = material(stage, "Felt", (0.024, 0.021, 0.023), 0.94)
    # Duplicate the UV seam along a barrel generatrix; U runs lengthwise, V around the barrel.
    n = 96
    pts, uv = [], []
    for j, y in enumerate((-47, 24)):
        for k in range(n + 1):
            a = 2 * math.pi * k / n
            pts.append((9.25 * math.cos(a), y, 9.25 * math.sin(a)))
            # Put the print broadside to the oblique product camera while the rear flat rests on felt.
            uv.append((float(j), k / n + 0.135))
    mesh(stage, vis + "/Barrel", pts, [(k, k + n + 1, k + n + 2, k + 1) for k in range(n)], lettering, uv)
    drum(stage, col + "/Barrel", -47, 24, 9.25)
    for side, y in enumerate((-45.4, 22.3)):
        shell(
            stage,
            vis + f"/WhiteBand{side}",
            [(y - 1.1, 9.25), (y - 0.9, 9.36), (y + 0.9, 9.36), (y + 1.1, 9.25)],
            white,
        )
    for i, (y0, y1, r0, r1) in enumerate(
        [(24, 31, 7.75, 7.75), (31, 37, 7.6, 7.1), (37, 43, 7.0, 4.5), (43, 47, 4.5, 4.1)]
    ):
        shell(stage, vis + f"/Grip_{i}", [(y0, r0), (y1, r1)], black)
        drum(stage, col + f"/Grip_{i}", y0, y1, r0, r1)
    for j, y in enumerate([26, 29, 32]):
        shell(stage, vis + f"/GripGroove{j}", [(y - 0.23, 7.62), (y, 7.81), (y + 0.23, 7.62)], black)
    chisel = [(x, y, z) for x in (-3.7, 3.7) for y in (46, 54 + x * 2 / 3.7) for z in (-2, 2)]
    hull(stage, vis + "/ObliqueChisel", chisel, felt)
    hull(stage, col + "/ObliqueChisel", chisel, collision=True)
    shell(stage, vis + "/FineGrip", [(-53, 3), (-47, 7.3)], black)
    shell(stage, vis + "/FineNib", [(-56, 0.3), (-53, 2.1)], felt)
    rear_clip = molded_cap(stage, vis + "/FineEndCap", color, -1, -68)
    drum(stage, col + "/FineEndCap", -89, -47, 10.0)
    hull(stage, col + "/RearFlat", rear_clip, collision=True)
    save(stage, "d06_body_" + tag)
    stage, root = make_stage("PenCap_" + tag)
    rigid(stage, root, 6)
    color = material(stage, "ColorCode", COLORS[tag], 0.36)
    clip = molded_cap(stage, root + "/Visual", color)
    # Tangent inner faces give an inscribed diameter of 16.8 mm, including at sector midpoints.
    ri = SOCKET_RADIUS / math.cos(math.pi / SECTORS)
    for i in range(SECTORS):
        pts = [
            (r * math.cos(a), y, r * math.sin(a))
            for r in (ri, 10.25)
            for y in (MOUTH_Y, 13)
            for a in (i * 2 * math.pi / SECTORS, (i + 1) * 2 * math.pi / SECTORS)
        ]
        hull(stage, root + f"/Collision/Wall_{i:02}", pts, collision=True)
    drum(stage, root + "/Collision/EndDisc", 13, 21, 10)
    hull(stage, root + "/Collision/AntiRollFlat", clip, collision=True)
    save(stage, "d06_cap_" + tag)


if __name__ == "__main__":
    artwork()
    for color_name in COLORS:
        build(color_name)
