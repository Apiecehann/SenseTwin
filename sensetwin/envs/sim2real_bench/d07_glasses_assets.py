"""TR81012 clear-lens front, two passive hinged temples, and the detented linen case."""

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, UsdPhysics, UsdShade
from .d06_geometry import HERE, box_points, hull, loft, make_stage, material, mesh, rigid, save

HINGES = {"Right": (-16.5, -71, 7.5), "Left": (-18.5, 71, 12)}
CASE_ANGLE = math.radians(120)


def textiles():
    size = 512
    y, x = np.mgrid[:size, :size]
    rng = np.random.default_rng(2020)
    warp = np.cos(x * 2 * np.pi / 8 + 0.22 * np.sin(y * 2 * np.pi / 64))
    weft = np.cos(y * 2 * np.pi / 8 + 0.22 * np.sin(x * 2 * np.pi / 64))
    over = ((x // 8 + y // 8) % 2).astype(float)
    relief = (0.6 + 0.4 * over) * warp + (1 - 0.4 * over) * weft
    grain = rng.normal(0, 3, (size, size)) + rng.normal(0, 4, (1, size)) + rng.normal(0, 4, (size, 1))
    color = np.clip(np.array([129, 127, 119]) + (relief * 10 + grain)[:, :, None], 0, 255).astype("uint8")
    Image.fromarray(color).save(HERE / "d07_linen.png")
    normal = np.stack(
        [
            -0.35 * (np.roll(relief, -1, 1) - np.roll(relief, 1, 1)),
            -0.35 * (np.roll(relief, -1, 0) - np.roll(relief, 1, 0)),
            np.ones_like(relief),
        ],
        axis=-1,
    )
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    Image.fromarray(((normal * 0.5 + 0.5) * 255).astype("uint8")).save(HERE / "d07_linen_normal.png")
    im = Image.new("RGB", (1536, 640), (20, 20, 22))
    d = ImageDraw.Draw(im)
    gold = (200, 181, 126)

    # The small raised 2s nest against the round 0s, as on the real 2020 foil stamp.
    def xy(x, y):
        return (int(566 + 3 * x), int(180 + 3 * y))

    for x, y in ((0, 0), (66, 28)):
        curve = []
        for t in np.linspace(0, 1, 28):
            a = (1 - t) ** 2
            b = 2 * t * (1 - t)
            c = t * t
            curve.append(xy(x + a * 2 + b * 13 + c * 22, y + a * 8 + b * (-3) + c * 5))
        for t in np.linspace(0, 1, 40):
            a = (1 - t) ** 2
            b = 2 * t * (1 - t)
            c = t * t
            curve.append(xy(x + a * 22 + b * 31 + c * 2, y + a * 5 + b * 16 + c * 39))
        curve.append(xy(x + 25, y + 40))
        d.line(curve, fill=gold, width=8, joint="curve")
    for x, y in ((24, 18), (89, 22)):
        d.ellipse([xy(x, y), xy(x + 42, y + 41)], outline=gold, width=8)
    d.text((759, 433), "twenty·twenty", font=ImageFont.truetype("DejaVuSans.ttf", 33), anchor="mm", fill=gold)
    im.save(HERE / "d07_lid_emblem.png")


def rr(w, h, r, n):
    """Rounded rectangle, counterclockwise. Four samples per corner also partition the 16 wall sectors."""
    out = []
    for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        for a in np.linspace(i * math.pi / 2, (i + 1) * math.pi / 2, n, endpoint=True):
            out.append((sx * (w / 2 - r) + r * math.cos(a), sy * (h / 2 - r) + r * math.sin(a)))
    return np.asarray(out)


def ring3(w, h, r, z, n=12):
    xy = rr(w, h, r, n)
    return np.column_stack((xy, np.full(len(xy), z)))


def case():
    stage, root = make_stage("GlassesCase")
    rigid(stage, root, static=True)
    vis, col = root + "/Visual", root + "/Collision"
    fabric = material(
        stage, "Flax", (0.24, 0.23, 0.21), 0.87, texture="d07_linen.png", normal="d07_linen_normal.png"
    )
    velvet = material(stage, "Velvet", (0.007, 0.007, 0.008), 0.95)
    emblem = material(stage, "FoilOnVelvet", (0.007, 0.007, 0.008), 0.95, texture="d07_lid_emblem.png")
    seam = material(stage, "Binding", (0.065, 0.061, 0.054), 0.87)

    def sheet(name, loops, mat, tiling=None, ends=False):
        uv = None
        if tiling:
            uv = []
            for j, loop in enumerate(loops):
                edge = np.linalg.norm(np.diff(loop, axis=0), axis=1)
                uv.extend(zip(np.r_[0, np.cumsum(edge)] / 20, np.full(len(loop), j * 0.35)))
        return loft(stage, vis + "/" + name, loops, mat, uv, ends)

    outer = [
        ring3(*params)
        for params in [
            (100.4, 159.6, 11, 0),
            (107.4, 166.6, 13, 2),
            (111.4, 170.6, 15, 8),
            (111.4, 170.6, 15, 34.8),
            (111.0, 170.2, 14.8, 36),
        ]
    ]
    sheet("WovenBase", outer, fabric, True)
    # Only the exterior skin is capped at its underside. A rim-height face would close the tray.
    mesh(
        stage,
        vis + "/Underside",
        outer[0],
        [tuple(reversed(range(len(outer[0]))))],
        fabric,
        outer[0][:, :2] / 20,
    )
    inner = [ring3(106.0, 165.2, 12.0, z) for z in (36, 4)]
    sheet("BoundRim", [outer[-1], inner[0]], seam)
    sheet("VelvetWalls", inner, velvet)
    mesh(stage, vis + "/VelvetBed", inner[-1], [tuple(range(len(inner[-1])))], velvet)
    bottom = np.vstack([ring3(109.0, 168.2, 13, z, 5) for z in (-12, 4)])
    hull(stage, col + "/Floor", bottom, collision=True)
    outside = ring3(111.4, 170.6, 15, 0, 4)
    inside = ring3(106.0, 165.2, 12.0, 0, 4)
    for i in range(16):
        j = (i + 1) % 16
        quad = np.array([outside[i], outside[j], inside[j], inside[i]])
        hull(stage, col + f"/Wall_{i:02}", np.vstack([quad + [0, 0, 4], quad + [0, 0, 36]]), collision=True)

    # Lid coordinates are measured in the closed pose. Rotation about the rear long edge opens it.
    def opened(pts):
        pts = np.asarray(pts)
        u, y, z = pts.T
        u = u + 55.7
        c, s = math.cos(CASE_ANGLE), math.sin(CASE_ANGLE)
        return np.column_stack((-55.7 + c * u - s * z, y, 36 + s * u + c * z))

    lip = [ring3(111.4, 170.6, 15, 0), ring3(111.4, 170.6, 15, 3), ring3(108.4, 167.6, 13, 5.2), ring3(101.4, 160.6, 11, 6)]
    sheet("LidFlax", [opened(t) for t in lip], fabric, True)
    mesh(
        stage,
        vis + "/LidOuterPanel",
        opened(lip[-1]),
        [tuple(range(len(lip[-1])))],
        fabric,
        lip[-1][:, :2] / 20,
    )
    lid_front = ring3(109.2, 168.4, 14.1, -0.24)
    lid_bed = ring3(101.4, 160.6, 11, 2.9)
    sheet("LidPiping", [opened(lip[0]), opened(lid_front)], seam)
    sheet("LidLining", [opened(lid_front), opened(lid_bed)], velvet)
    uv = np.column_stack((lid_bed[:, 1] / 160 + 0.5, lid_bed[:, 0] / 96 + 0.5))
    mesh(stage, vis + "/LidVelvetFoil", opened(lid_bed), [tuple(reversed(range(len(lid_bed))))], emblem, uv)
    metal = material(stage, "HingeSteel", (0.08, 0.075, 0.069), 0.52, 0.64)
    for i, y in enumerate((-53, 53)):
        a = np.linspace(0, 2 * math.pi, 20, endpoint=False)
        loops = [
            np.column_stack((-54.7 + 2.5 * np.cos(a), np.full(len(a), y + d), 35 + 2.5 * np.sin(a)))
            for d in (-9, 9)
        ]
        loft(stage, vis + f"/HingePin{i}", loops, metal, ends=True)
    hull(stage, col + "/OpenLid", np.vstack([opened(lip[0]), opened(lip[-1])]), collision=True)
    save(stage, "d07_case")


def rim_loop(side, inset, z):
    a = np.arange(64) * 2 * math.pi / 64
    # Gently tapered Wellington silhouette with a straighter brow and a soft lower corner.
    x = np.sign(np.cos(a)) * abs(np.cos(a)) ** 0.59
    y = np.sign(np.sin(a)) * abs(np.sin(a)) ** 0.55
    rim_x = (23.5 - inset) * x
    rim_y = side * (38.178 + (34 - inset) * y * (0.965 - 0.035 * x) - 1.2 * x)
    return np.column_stack((rim_x, rim_y, np.full(64, z)))


def glasses():
    stage, root = make_stage("Glasses")
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetDefaultPrim())
    stage.GetDefaultPrim().CreateAttribute("newton:selfCollisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
    frame = root + "/Frame"
    rigid(stage, frame, 19)
    black = material(stage, "MatteTR90", (0.016, 0.016, 0.018), 0.59)
    paddle = material(stage, "TempleGrain", (0.027, 0.026, 0.029), 0.73)
    silver = material(stage, "Silver", (0.82, 0.84, 0.87), 0.22, 0.9)
    # High-visibility AR-coated optical prescription/anti-blue-light lens material (never alpha-cutout discarded!)
    path = root + "/Materials/ClearDemoLens"
    lens = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.36, 0.58, 0.74))
    surf.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.88, 0.96, 1.00))
    surf.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.035)
    surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.31)
    surf.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.52)
    surf.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(1.0)
    surf.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.02)
    lens.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")

    for side, label in [(-1, "R"), (1, "L")]:
        loops = [
            rim_loop(side, i, z)
            for i, z in [
                (1.1, -2.7),
                (0, -1.7),
                (0, 1.65),
                (1.0, 2.7),
                (3.65, 2.7),
                (4.8, 1.65),
                (4.8, -1.65),
                (3.7, -2.7),
                (1.1, -2.7),
            ]
        ]
        loft(stage, frame + "/Visual/Rim" + label, loops, black)
        # Watertight double-sided 1.8 mm curved meniscus optical lens + physical collision hull (blocks fingers from entering lens!).
        outline = rim_loop(side, 4.45, 0)
        center = outline.mean(axis=0)
        front_rings = [center + (outline - center) * t + [0, 0, -0.55 - 1.55 * (1 - t*t)] for t in (1.0, 0.78, 0.52, 0.24)]
        back_rings = [center + (outline - center) * t + [0, 0, 0.95 - 1.15 * (1 - t*t)] for t in (1.0, 0.78, 0.52, 0.24)]
        count = len(outline)
        f_front = [(j*count+i, (j+1)*count+i, (j+1)*count+(i+1)%count, j*count+(i+1)%count)
                   for j in range(3) for i in range(count)]
        f_front.append(tuple(reversed(range(3*count, 4*count))))
        off = 4 * count
        f_back = [(off + j*count+i, off + j*count+(i+1)%count, off + (j+1)*count+(i+1)%count, off + (j+1)*count+i)
                  for j in range(3) for i in range(count)]
        f_back.append(tuple(range(off + 3*count, off + 4*count)))
        f_edge = [(i, (i+1)%count, off + (i+1)%count, off + i) for i in range(count)]
        faces = f_front + f_back + f_edge
        if side < 0:
            faces = [face[::-1] for face in faces]
        lens_verts = np.vstack(front_rings + back_rings)
        mesh(stage, frame + "/Visual/Lens" + label, lens_verts, faces, lens)


        inner, outer = loops[5], loops[2]
        for k in range(16):
            ix = np.arange(4 * k, 4 * k + 5) % 64
            xy = np.vstack((inner[ix, :2], outer[ix, :2]))
            pts = [(*p, z) for p in xy for z in (-2.65, 2.65)]
            hull(stage, frame + f"/Collision/Rim{label}_{k:02}", pts, collision=True)
        tip = box_points((-16.5, side * 71.6, 0), (8.5, 8.8, 5.5))
        hull(stage, frame + "/Visual/End" + label, tip, black)
        hull(stage, frame + "/Collision/End" + label, tip, collision=True)
        for f in (-1, 1):
            rivet = box_points((-13.4, side * 73.0, f * 2.91), (2.0, 5.6, 0.45))
            hull(stage, frame + f"/Visual/Rivet{label}{'A' if f>0 else 'B'}", rivet, silver)
    # Raised arches crown the 20 mm lens-to-lens nasal opening.
    bridge = []
    for y in np.linspace(-11, 11, 9):
        x = -6.5 - 3.0 * (1 - (y / 11) ** 2)
        bridge.append(np.array([(x + dx, y, z) for dx, z in [(-2.6, -2), (-2.6, 2), (2.6, 2), (2.6, -2)]]))
    loft(stage, frame + "/Visual/Bridge", bridge, black, ends=True)
    for i in range(4):
        hull(stage, frame + f"/Collision/Bridge{i}", np.vstack(bridge[2 * i : 2 * i + 3]), collision=True)
    for label, hinge in HINGES.items():
        sign = 1 if label == "Left" else -1
        body = root + "/" + label + "Temple"
        link = rigid(stage, body, 4.7)
        link.AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(hinge) * 0.001)))
        # Centreline arc length is 150 mm. The downturned ear hook shortens projected folded span.
        path = [
            (0, 0, 0),
            (0, 0, 45),
            (1, 0, 81),
            (3, 0, 104),
            (7, -sign, 121),
            (13, -sign * 2, 135),
            (19, -sign * 3, 143),
        ]
        path = np.asarray(path, dtype=float)
        path *= 150 / np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        widths = [5, 5.3, 6.2, 8.3, 9.1, 7.5, 4.5]
        loops = []
        for p, w in zip(path, widths):
            section = rr(w, 3.0, 1.15, 4)
            loops.append(p + np.column_stack((section, np.zeros(len(section)))))
        loft(stage, body + "/Visual/Paddle", loops, black, ends=True)
        for k in range(len(loops) - 1):
            hull(stage, body + f"/Collision/Bar{k}", np.vstack(loops[k : k + 2]), collision=True)
        for k in range(14):
            t = k / 14
            center = (1 - t) * path[3] + t * path[5] + [0, -sign * 1.45, 0]
            hull(stage, body + f"/Visual/Knurl{k}", box_points(center, (4.8, 0.28, 0.5)), paddle)
        # A hinge knuckle joins the staggered leaves to the rear face.
        bracket = box_points((hinge[0], hinge[1], (2 + hinge[2]) / 2), (5.4, 3.3, hinge[2] - 2))
        hull(stage, frame + "/Visual/Knuckle" + label, bracket, black)
        hull(stage, frame + "/Collision/Knuckle" + label, bracket, collision=True)
        joint = UsdPhysics.RevoluteJoint.Define(stage, root + "/Hinge" + label)
        joint.CreateBody0Rel().SetTargets([frame])
        joint.CreateBody1Rel().SetTargets([body])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(np.asarray(hinge) * 0.001)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateAxisAttr("X")
        joint.GetPrim().CreateAttribute("newton:friction", Sdf.ValueTypeNames.Float).Set(0.0042)
        joint.CreateLowerLimitAttr(0 if sign == 1 else -91)
        joint.CreateUpperLimitAttr(91 if sign == 1 else 0)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateStiffnessAttr(0)
        drive.CreateDampingAttr(0.000012)
        drive.CreateTargetVelocityAttr(0)
    save(stage, "d07_glasses")


if __name__ == "__main__":
    textiles()
    case()
    glasses()
