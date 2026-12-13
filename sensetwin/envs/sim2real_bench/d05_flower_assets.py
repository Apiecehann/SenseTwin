"""Scanned and lathed metric USD assets for the three-headed Taman rose and bisque vase."""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import ConvexHull, cKDTree

from .mesh_kit import ASSET_OUT_DIR, MeshAsset, bind_pbr_material

TAU = 2 * np.pi
MM = 0.001


def unit(v):
    return v / np.linalg.norm(v)


def mesh(asset, name, points, faces, material=None, uv=None, collision=False):
    p = np.asarray(points, dtype=np.float32)
    tri = np.asarray(faces, dtype=np.int32)
    branch = "Collision" if collision else "Visual"
    g = UsdGeom.Mesh.Define(asset.stage, f"{asset.root_path}/{branch}/{name}")
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p)))
    g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32)))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri.flatten()))
    g.CreateSubdivisionSchemeAttr("none")
    if collision:
        g.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr(
            "convexHull"
        )
        asset._bind_phys(g.GetPrim())
    else:
        normals = np.zeros_like(p)
        cross = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        for idx in tri.T:
            np.add.at(normals, idx, cross)
        normals /= np.maximum(1e-15, np.linalg.norm(normals, axis=1, keepdims=True))
        g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        g.SetNormalsInterpolation("vertex")
        g.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material)
        if uv is not None:
            UsdGeom.PrimvarsAPI(g).CreatePrimvar(
                "st",
                Sdf.ValueTypeNames.TexCoord2fArray,
                "vertex" if len(uv) == len(p) else "faceVarying",
            ).Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    return g


def hull(asset, name, points):
    points = np.unique(np.round(points, 8), axis=0)
    poly = ConvexHull(points)
    tris = poly.simplices.copy()
    a, b, c = points[tris].transpose(1, 0, 2)
    inward = (np.cross(b - a, c - a) * poly.equations[:, :3]).sum(axis=1) < 0
    tris[inward] = tris[inward, ::-1]
    vertices, ids = np.unique(tris, return_inverse=True)
    return mesh(asset, name, points[vertices], ids.reshape(-1, 3), collision=True)


def grid(rows, cols):
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = (x.ravel() for x in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    return np.concatenate((np.stack((a, b, c), axis=1), np.stack((a, c, d), axis=1)))


def textures(folder):
    rng = np.random.default_rng(214)
    n = 1024
    u, v = np.meshgrid((np.arange(n) + 0.5) / n, 1 - (np.arange(n) + 0.5) / n)
    grain = rng.normal(0, 1, (n, n))

    def save(name, channels):
        Image.fromarray(np.uint8(np.clip(channels, 0, 255))).save(folder / name)

    bisque = 1.35 * grain + 0.55 * np.sin(43 * u + 13 * v) * np.sin(31 * v - 19 * u)
    save("bisque.png", np.array([248, 247, 245]) + bisque[:, :, None])
    dy, dx = np.gradient(grain)
    # Fade the tangent perturbation into the two chart borders before mip filtering.
    fade = np.clip((np.minimum(u, 1 - u) - 0.015) / 0.025, 0, 1)
    save(
        "grain.png",
        np.stack(
            (128 + dx * 8 * fade, 128 + dy * 8 * fade, np.full_like(u, 255)), axis=-1
        ),
    )


def vase(folder):
    a = MeshAsset("BisqueVase", kinematic=True)
    a.set_friction(0.72, 0.58, 0)
    mat = bind_pbr_material(
        a.stage,
        a.mat_root + "/FrostedBisque",
        (0.94, 0.93, 0.91),
        roughness=0.68,
        texture_file=folder / "bisque.png",
    )
    path = str(mat.GetPath())
    normal = UsdShade.Shader.Define(a.stage, path + "/Micropores")
    normal.CreateIdAttr("UsdUVTexture")
    normal.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(folder / "grain.png"))
    normal.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    for name in ("wrapS", "wrapT"):
        normal.CreateInput(name, Sdf.ValueTypeNames.Token).Set("repeat")
    normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.8, 0.8, 1, 1))
    normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(-0.8 * 128 / 255, -0.8 * 128 / 255, 0, 0)
    )
    normal.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        UsdShade.Shader.Get(a.stage, path + "/UV").ConnectableAPI(), "result"
    )
    UsdShade.Shader.Get(a.stage, path + "/Surface").CreateInput(
        "normal", Sdf.ValueTypeNames.Normal3f
    ).ConnectToSource(normal.ConnectableAPI(), "rgb")
    h = [0, 1.5, 6, 18, 40, 61, 74, 92, 114, 140, 162, 176, 179.4]
    r = [29, 30.8, 33.5, 37.8, 42, 43.8, 44, 43.4, 41.2, 36.7, 30.5, 25.6, 25]
    zs = np.unique(np.r_[h, np.arange(0, 179.4, 1)])
    ro = PchipInterpolator(h, r)(zs)
    lip = [(22.4 + 2.6*np.cos(t), 179.4 + 2.6*np.sin(t))
           for t in np.linspace(0, np.pi, 33)]
    inner_z = np.unique(np.r_[10., zs[zs > 10.]])
    bore = PchipInterpolator(h, r)(inner_z) - 5.2
    profile = [(0.001, 0), *zip(ro, zs), *lip[1:],
               *zip(bore[-2::-1], inner_z[-2::-1]), (0.001, 10)]
    # Weld the periodic meridian. Only the UVs split at 0/1, so the ceramic
    # has continuous normals and ambient occlusion all the way around the belly.
    sides = 192
    angle = TAU * np.arange(sides) / sides
    pts = [(r * np.cos(t), r * np.sin(t), z) for r, z in profile for t in angle]
    chart = grid(len(profile), sides + 1)
    row, col = np.divmod(chart, sides + 1)
    faces = row * sides + col % sides
    arc = np.r_[0, np.linalg.norm(np.diff(profile, axis=0), axis=1).cumsum()]
    uv = np.column_stack((col.ravel() / sides, arc[row.ravel()] / arc[-1]))
    mesh(a, "Porcelain", np.array(pts) * MM, faces, mat, 0.01 + 0.98 * uv)
    for i in range(24):
        ends = TAU * np.array([i, i + 1]) / 24
        # A convex sector uses the supporting chord of the internal meridian.
        # Keep the aperture open at every height and follow the rolled crown.
        boundary = [*zip(ro, zs), *lip[1:17],
                    *((rad / np.cos(np.pi / 24), z) for rad, z in lip[17:]),
                    (bore[0], 10)]
        pts = [
            (rad * np.cos(t), rad * np.sin(t), z) for rad, z in boundary for t in ends
        ]
        hull(a, f"Wall{i:02}", np.array(pts) * MM)
    a.add_col_cylinder("Foot", (0, 0, 0.005), 29 * MM, 0.010)

    a.stage.GetRootLayer().Export(str(folder / "vase.usdc"))


# Scan coordinates in mm. The local Z axis is the fitted cut shaft.
SCAN_DIR = ASSET_OUT_DIR / "d05_scanned_rose"
MOUTH_Z = 0.182
EXTENSION = 0.088
SCAN_OFFSET = np.array([0., 0., EXTENSION])
PICK_Z = 0.066
GRASP_LOCAL = np.array([.003*np.sin(np.pi*PICK_Z/EXTENSION)**2, 0., PICK_Z])
CARRY_LOCAL = np.array([-.006, 0., .123])
# Markers along botanical features, expressed in the fitted frame. Each vertex
# is assigned by shortest path on the surface so neighboring leaves stay apart.
FEATURES = {
    "StemCut": [(0, 0, 0), (0, 0, 27), (0, 0, 38)],
    "StemFork": [(0, 0, 42), (1, -4, 56), (2, -10, 66)],
    "StemShaft": [(3, -13, 70), (4, -16, 77), (5, -16, 88), (6, -16, 94)],
    "StemPedicelHigh": [(15, -17, 83), (25, -18, 100), (47, -24, 116), (58, -24, 130)],
    "StemPedicelMid": [(11, -23, 98), (20, -33, 118), (31, -53, 133)],
    "StemPedicelLow": [(2, -25, 104), (2, -36, 130), (7, -43, 157)],
    "TwigBuds": [(0, 2, 47), (0, 8, 73), (0, 11, 116), (7, 6, 144), (18, 4, 157)],
    "TwigLeafFan": [(0, 4, 44), (2, 16, 60), (2, 24, 78), (1, 32, 102)],
    "LeafNear": [(34, 33, 43), (24, 28, 56), (14, 24, 65)],
    "LeafSide": [(38, 62, 88), (25, 50, 83), (13, 42, 79)],
    "LeafLong": [(0, 33, 112), (2, 33, 130), (0, 33, 152)],
    "LeafReverse": [(39, -32, 64), (25, -40, 81), (7, -42, 94)],
    "LeafOuter": [(11, -68, 100), (5, -89, 106), (1, -107, 111)],
    "LeafLower": [(0, -55, 126), (0, -75, 129), (0, -102, 132)],
    "Bloom0": [(73, -62, 118), (82, -60, 133), (68, -44, 145), (65, -73, 112)],
    "Bloom1": [(40, -54, 143), (39, -66, 151), (33, -42, 157), (44, -76, 134)],
    "Bloom2": [(14, -64, 169), (12, -91, 162), (8, -83, 149), (12, -49, 178)],
}


def read_scan(path):
    """Triangulate polygons while carrying their independent UV corner indices."""
    points, texcoords, indices, corners = [], [], [], []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            points.append(tuple(map(float, fields[1:4])))
        elif fields[0] == "vt":
            texcoords.append(tuple(map(float, fields[1:3])))
        elif fields[0] == "f":
            face = [tuple(int(i) - 1 for i in s.split("/")[:2]) for s in fields[1:]]
            for j in range(1, len(face) - 1):
                v, uv = zip(face[0], face[j], face[j + 1])
                indices.append(v)
                corners.append(uv)
    p, uv = np.asarray(points), np.asarray(texcoords)
    f, ft = np.asarray(indices), np.asarray(corners)
    i, j, k = f.T
    rows, cols = np.r_[i, j, k], np.r_[j, k, i]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(p), len(p)))
    _, labels = connected_components(graph, directed=False)
    keep = labels == np.bincount(labels).argmax()
    select = keep[i]
    remap = keep.cumsum() - 1
    return p[keep], remap[f[select]], uv[ft[select]]


def local_frame(raw):
    end = raw[raw[:, 0] > -4122].mean(axis=0)
    shaft = raw[(raw[:, 0] < -4130) & (raw[:, 0] > -4154)]
    axis = np.linalg.svd(shaft - shaft.mean(axis=0), full_matrices=False)[2][0]
    axis *= np.sign(-axis[0])
    base = end + axis * ((raw - end) @ axis).min()
    x = unit(np.array([0.0, 1.0, 0.0]) - axis * axis[1])
    return (raw - base) @ np.column_stack((x, np.cross(axis, x), axis))


@lru_cache(maxsize=1)
def grasp_section():
    angle = np.linspace(0., TAU, 64, endpoint=False)
    radius = .0019 + .0002*PICK_Z/EXTENSION
    return GRASP_LOCAL + np.c_[radius*np.cos(angle),radius*np.sin(angle),angle*0]


def clean_photo(folder):
    rgb = np.array(Image.open(SCAN_DIR / "rose_albedo.jpg").convert("RGB"))
    r, g, b = rgb.transpose(2, 0, 1)
    mask = ((g > 1.22*r) & (b > 1.18*r) & (g > 95)) | (rgb.max(2) < 28)
    donors = distance_transform_edt(mask, return_distances=False, return_indices=True)
    rgb[mask] = rgb[donors[0][mask], donors[1][mask]]
    Image.fromarray(rgb).save(folder / "rose_albedo_clean.png")
    return rgb


def stem_extension(a, folder, p, f, uv, photo):
    # Sample the photographed shaft around its circumference and along its length.
    # Each radial ray intersects a scan triangle at the source texture coordinate.
    tri = p[f]
    sel = tri[:, :, 2].min(1) < .032
    tri, charts = tri[sel], uv[sel]
    angle = TAU * np.arange(128)/128
    directions = np.c_[np.cos(angle), np.sin(angle), angle*0]
    radial = []
    strips = []
    for z in np.linspace(.003, .027, 180):
        origin = np.array([0., 0., z])
        cells = (tri[:, :, 2].min(1) <= z) & (tri[:, :, 2].max(1) >= z)
        t = tri[cells]
        edge1, edge2 = t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]
        cross = np.cross(directions[:, None, :], edge2)
        det = np.einsum('ijk,jk->ij', cross, edge1)
        inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det)>1e-13)
        delta = origin-t[:, 0]
        u = inv*np.einsum('ijk,jk->ij', cross, delta)
        v = inv*(directions @ np.cross(delta, edge1).T)
        dist = inv*np.sum(edge2*np.cross(delta, edge1), axis=1)
        ok = (u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)&(dist>0)
        best = np.argmax(np.where(ok,dist,-1.), axis=1)
        valid = np.where(ok.any(1))[0]
        us, vs = u[valid,best[valid],None], v[valid,best[valid],None]
        tex = charts[cells][best[valid]]
        st = (1-us-vs)*tex[:,0]+us*tex[:,1]+vs*tex[:,2]
        yx = [(1-st[:,1])*(len(photo)-1), st[:,0]*(photo.shape[1]-1)]
        colors = np.stack([map_coordinates(ch,yx,order=1) for ch in photo.transpose(2,0,1)],axis=1)
        strips.append(np.stack([np.interp(np.arange(128), valid, channel, period=128)
                                for channel in colors.T],axis=1))
        radial.append(np.interp(np.arange(128),valid,dist[valid,best[valid]],period=128))
    # Mirror along Z so the photographed grain repeats without a hard seam.
    strip = np.uint8(np.concatenate([strips, strips[::-1]]))
    # The back of the photographed shaft contains baked-in studio shadows.
    # Reuse adjacent green epidermis on the new tube, wrapping across its seam.
    tiled = np.tile(strip, (1, 3, 1))
    red, green, blue = tiled.transpose(2, 0, 1)
    epidermis = (green > 1.05*red) & (green > 1.4*blue) & (green > 55)
    donors = distance_transform_edt(~epidermis, return_distances=False, return_indices=True)
    repaired = tiled[tuple(donors)][:, len(angle):2*len(angle)]
    Image.fromarray(repaired[::-1]).save(folder / "stem.png")
    mat = bind_pbr_material(a.stage, a.mat_root+"/CutStem", texture_file=folder/"stem.png",
                            roughness=0.55)
    # Axial ridges from the sampled epidermis perturb the tangent-space normal.
    dy, dx = np.gradient(repaired[::-1].astype(float).mean(axis=2))
    normal_rgb = np.dstack((128-.35*dx, 128-.35*dy, np.full_like(dx,255)))
    Image.fromarray(np.uint8(np.clip(normal_rgb,0,255))).save(folder / "stem_normal.png")
    path = str(mat.GetPath())
    normal_tex = UsdShade.Shader.Define(a.stage, path+"/StemNormal")
    normal_tex.CreateIdAttr("UsdUVTexture")
    normal_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(folder/"stem_normal.png"))
    normal_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    normal_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1))
    normal_tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
    normal_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        UsdShade.Shader.Get(a.stage, path+"/UV").ConnectableAPI(), "result")
    UsdShade.Shader.Get(a.stage,path+"/Surface").CreateInput(
        "normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal_tex.ConnectableAPI(),"rgb")
    z = np.linspace(0., EXTENSION+.003, 61)
    t = np.minimum(z/EXTENSION,1.)
    center = .003*np.sin(np.pi*t)**2
    radius = (.0019+.0002*t)[:,None]*np.ones((1,len(angle)))
    blend = np.clip((z-EXTENSION+.004)/.007,0,1)[:,None]
    radius = (1-blend)*radius+blend*np.asarray(radial[0])*.995
    rings = np.stack([center[:,None]+radius*np.cos(angle),radius*np.sin(angle),
                      np.broadcast_to(z[:,None],radius.shape)],axis=-1)
    rows, cols = np.divmod(grid(len(z),len(angle)+1),len(angle)+1)
    faces = rows*len(angle)+cols%len(angle)
    st = np.c_[(cols.ravel()+.5)/len(angle), (z[rows.ravel()]-z[-1])/.048]
    mesh(a, "BareStem", rings.reshape(-1,3),faces,mat,st)
    disk = [[0,i+1,i] for i in range(1,len(angle)-1)]
    mesh(a,"CutFace",rings[0],disk,mat,np.c_[.5+.45*np.cos(angle),.5+.45*np.sin(angle)])
    for i,(lo,hi) in enumerate(((0,20),(20,40),(40,60))):
        hull(a,f"StemExtension{i}",rings[lo:hi+1:2,::8].reshape(-1,3))


def rose(folder):
    a = MeshAsset("TamanRose", mass_kg=0.014)
    a.set_friction(1.05, 0.90, 0)
    p, f, uv = read_scan(SCAN_DIR / "rose_scan.obj")
    p = local_frame(p) * MM
    photo = clean_photo(folder)
    stem_extension(a, folder, p, f, uv, photo)
    mat = bind_pbr_material(
        a.stage,
        a.mat_root + "/ScanPhoto",
        roughness=0.50,
        clearcoat=0.06,
        clearcoat_roughness=0.35,
        texture_file=folder / "rose_albedo_clean.png",
    )
    path = str(mat.GetPath())
    tex = UsdShade.Shader.Get(a.stage, path + "/ColorTex")
    bounce = UsdShade.Shader.Define(a.stage, path + "/PetalBounce")
    bounce.CreateIdAttr("UsdUVTexture")
    for field in ("file", "sourceColorSpace", "wrapS", "wrapT"):
        inp = tex.GetInput(field)
        bounce.CreateInput(field, inp.GetTypeName()).Set(inp.Get())
    bounce.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        UsdShade.Shader.Get(a.stage, path + "/UV").ConnectableAPI(), "result"
    )
    bounce.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(0.07, 0.0679, 0.0637, 1)
    )
    UsdShade.Shader.Get(a.stage, path + "/Surface").CreateInput(
        "emissiveColor", Sdf.ValueTypeNames.Color3f
    ).ConnectToSource(bounce.ConnectableAPI(), "rgb")
    mesh(a, "RoseScan", p + SCAN_OFFSET, f, mat, uv.reshape(-1, 2))
    edges = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
    )
    graph = coo_matrix(
        (np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1), edges.T),
        shape=(len(p), len(p)),
    ).tocsr()
    tree = cKDTree(p)
    distances = [
        dijkstra(
            graph,
            directed=False,
            indices=np.unique(tree.query(np.asarray(markers) * MM)[1]),
            min_only=True,
        )
        for markers in FEATURES.values()
    ]
    labels = np.argmin(distances, axis=0)
    stem_surface = np.zeros(len(p), dtype=bool)
    for i, (name, markers) in enumerate(FEATURES.items()):
        vertices = np.unique(f[(labels[f] == i).any(axis=1)])
        if name.startswith(("Stem", "Twig")):
            # The scan has fused sheets between neighboring stalks. Limit a
            # stalk hull to its own cross section; a hull over a whole junction
            # otherwise fills the space between the jaws and the branch.
            path = np.asarray(markers) * MM
            distance = np.full(len(p), np.inf)
            for start, end in zip(path, path[1:]):
                segment = end - start
                t = np.clip((p - start) @ segment / np.dot(segment, segment), 0, 1)
                distance = np.minimum(
                    distance, np.linalg.norm(p - start - t[:, None] * segment, axis=1)
                )
            vertices = np.flatnonzero(
                distance <= (0.0033 if name.startswith("Stem") else 0.0038)
            )
            stem_surface[vertices] = True
        hull(a, name, p[vertices] + SCAN_OFFSET)
    tri = p[f]
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    centers = tri.mean(axis=1) + SCAN_OFFSET
    # Fresh stalks carry more mass per unit surface than petals and leaf blades.
    # Model the solid cylindrical stalks with a 1.8 mm mean radius, the folded
    # corollas as several petal layers, and the leaf blade as one thin sheet.
    blossom = np.isin(
        labels[f], [i for i, n in enumerate(FEATURES) if n.startswith("Bloom")]
    ).any(axis=1)
    thickness = np.where(
        stem_surface[f].any(axis=1), 0.0009, np.where(blossom, 0.00013, 0.00016)
    )
    weights = area * thickness
    stem_mass = np.pi * .002**2 * EXTENSION * 980.
    weights *= (0.014 - stem_mass) / weights.sum()
    z = np.linspace(0., EXTENSION, 64)
    centers = np.vstack((centers, np.c_[.003*np.sin(np.pi*z/EXTENSION)**2,z*0,z]))
    weights = np.r_[weights,np.full(len(z),stem_mass/len(z))]
    com = weights @ centers / weights.sum()
    rel = centers - com
    second = (rel.T * weights) @ rel
    inertia, axes = np.linalg.eigh(np.eye(3) * np.trace(second) - second)
    axes[:, 0] *= np.linalg.det(axes)
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    mass = UsdPhysics.MassAPI(a.root.GetPrim())
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))

    a.stage.GetRootLayer().Export(str(folder / "rose.usdc"))


@lru_cache(maxsize=1)
def assets():
    digest = sha256(Path(__file__).read_bytes())
    for name in ("rose_scan.obj", "rose_albedo.jpg"):
        digest.update((SCAN_DIR / name).read_bytes())
    key = digest.hexdigest()[:12]
    folder = ASSET_OUT_DIR / "d05_rose" / key
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "build.lock").open("a") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / "rose.usdc").is_file() or not (folder / "vase.usdc").is_file():
            textures(folder)
            vase(folder)
            rose(folder)
    return str(folder / "rose.usdc"), str(folder / "vase.usdc")
