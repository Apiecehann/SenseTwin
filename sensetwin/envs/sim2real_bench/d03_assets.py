"""The purchased 300 x 200 x 600 mm ash cubby and TLXT 3D vector-printed display books."""

import numpy as np
from PIL import Image
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
import shapely.geometry as sg
from shapely import contains_xy
from scipy.spatial import Delaunay
from .d01_wood import HERE, finish, panel
from .mesh_kit import MeshAsset, _write_mesh

FLOOR = (0.016, 0.308)
SLOTS = (-0.072, -0.024, 0.024, 0.072)
TITLES = (
    "paris",
    "prada",
    "union9",
    "dior",
    "monocle",
    "rocky",
    "vogue",
    "christian",
    "minimalist",
    "union6",
    "unconditional",
    "beauty",
)
HEIGHTS = (0.225, 0.223, 0.216, 0.214, 0.205, 0.215, 0.214, 0.225, 0.220, 0.216, 0.215, 0.205)
WIDTHS = (0.042, 0.040, 0.039, 0.038, 0.040, 0.038, 0.041, 0.042, 0.040, 0.039, 0.040, 0.040)
VARIANTS = ((0, 1), (1, 2), (0, 2), (1, 1))

COVER_TITLES = ("PARIS", "PRADA", "Union", "DIOR", "The Monocle", "ROCKY", "VOGUE",
                "Christian Dior", "MINIMALIST", "Union", "UNCONDITIONAL", "The beauty")
SUBTITLES = ("CITY OF FASHION", "MILANO", "SPRING & SUMMER", "NEW LOOK",
             "BOOK OF HOMES", "ARCHIVES", "EDITION", "ASSOULINE", "BROWN · WARM", "AUTUMN & WINTER",
             "ISSUE 9", "AND YOUTH")

_GLYPH_CACHE = {}


def _triangulate_text_2d(text: str, family: str, weight: str, target_max_w: float, target_max_h: float):
    """Return centered 2D (verts [N,2], faces [M,3]) in metres for crisp 3D vector print."""
    key = (text, family, weight, round(target_max_w, 5), round(target_max_h, 5))
    if key in _GLYPH_CACHE:
        return _GLYPH_CACHE[key]
    if not text:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=int)
    fp = FontProperties(family=family, weight=weight)
    tp = TextPath((0, 0), text, size=20.0, prop=fp)
    raw_polys = [np.asarray(p, dtype=np.float64) for p in tp.to_polygons() if len(p) >= 4]
    if not raw_polys:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=int)

    all_pts = np.vstack(raw_polys)
    mn, mx = all_pts.min(axis=0), all_pts.max(axis=0)
    span = np.maximum(mx - mn, 1e-6)
    scale = min(target_max_w / span[0], target_max_h / span[1])
    center = 0.5 * (mn + mx)

    rings = []
    sampled = []
    step_pt = 0.45  # sub-millimetre curve smoothness
    for p in raw_polys:
        poly = sg.Polygon(p)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        for g in geoms:
            if isinstance(g, sg.Polygon) and not g.is_empty:
                rings.append(g)
                coords = np.asarray(g.exterior.coords[:-1], dtype=np.float64)
                for k in range(len(coords)):
                    a, b = coords[k], coords[(k + 1) % len(coords)]
                    n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_pt)))
                    for s in range(n):
                        sampled.append(a + (b - a) * (s / n))

    pts = np.unique(np.round(np.asarray(sampled), 4), axis=0)
    tri = Delaunay(pts)
    cxy = pts[tri.simplices].mean(axis=1)
    parity = np.zeros(len(cxy), dtype=int)
    for r in rings:
        parity += contains_xy(r, cxy[:, 0], cxy[:, 1]).astype(int)
    faces = tri.simplices[parity % 2 == 1]
    verts_m = (pts - center) * scale
    _GLYPH_CACHE[key] = (verts_m, faces)
    return verts_m, faces


def _rect_strip_2d(cx, cy, w, h):
    x0, x1 = cx - w / 2, cx + w / 2
    y0, y1 = cy - h / 2, cy + h / 2
    v = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return v, f


def _frame_border_2d(w, h, t):
    parts = [
        _rect_strip_2d(0.0, +h / 2 - t / 2, w, t),
        _rect_strip_2d(0.0, -h / 2 + t / 2, w, t),
        _rect_strip_2d(-w / 2 + t / 2, 0.0, t, h - 2 * t),
        _rect_strip_2d(+w / 2 - t / 2, 0.0, t, h - 2 * t),
    ]
    return _merge_2d(parts)


def _merge_2d(parts):
    vs, fs = [], []
    off = 0
    for v, f in parts:
        if len(v) == 0 or len(f) == 0:
            continue
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    if not vs:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=int)
    return np.vstack(vs), np.vstack(fs)


def _build_cover_ink_2d(idx, d, h):
    title = TITLES[idx]
    serif = title not in ("paris", "rocky", "minimalist", "unconditional")
    fam = "DejaVu Serif" if serif else "DejaVu Sans"
    wt = "bold" if title in ("prada", "paris", "rocky", "dior", "vogue") else "normal"
    parts = [_frame_border_2d(d - 0.016, h - 0.016, 0.0011)]
    tv, tf = _triangulate_text_2d(COVER_TITLES[idx], fam, wt, d - 0.032, 0.028)
    parts.append((tv + np.array([0.0, 0.012]), tf))
    parts.append(_rect_strip_2d(0.0, -0.008, 0.034, 0.0008))
    if SUBTITLES[idx]:
        sv, sf = _triangulate_text_2d(SUBTITLES[idx], "DejaVu Sans", "bold", d - 0.040, 0.0065)
        parts.append((sv + np.array([0.0, -0.020]), sf))
    return _merge_2d(parts)


def _build_spine_ink_2d(idx, w, h):
    """2D spine layout in (horizontal_along_spine_height, vertical_across_spine_width) rotated -90 deg onto (u_width, v_height)."""
    title = TITLES[idx]
    serif = title not in ("paris", "rocky", "minimalist", "unconditional")
    fam = "DejaVu Serif" if serif else "DejaVu Sans"
    wt = "bold" if title in ("prada", "paris", "rocky", "dior", "vogue") else "normal"
    parts = [
        _rect_strip_2d(0.0, +h / 2 - 0.010, w - 0.008, 0.0010),
        _rect_strip_2d(0.0, +h / 2 - 0.013, w - 0.008, 0.0005),
        _rect_strip_2d(0.0, -h / 2 + 0.010, w - 0.008, 0.0010),
    ]
    # Draw title horizontally then rotate -90 deg so text reads cleanly top-to-bottom along spine!
    has_sub = bool(SUBTITLES[idx])
    tv, tf = _triangulate_text_2d(COVER_TITLES[idx], fam, wt, h * (0.58 if has_sub else 0.72), w * (0.50 if has_sub else 0.62))
    # Rotate -90 deg: (x_text, y_text) -> (u = y_text, v = -x_text)
    if len(tv):
        u_shift = -w * 0.10 if has_sub else 0.0
        tv_rot = np.column_stack((tv[:, 1] + u_shift, -tv[:, 0] + (0.010 if has_sub else 0.0)))
        parts.append((tv_rot, tf[:, [0, 2, 1]] if False else tf))  # rotation preserves +det (+1)!
    if has_sub:
        sv, sf = _triangulate_text_2d(SUBTITLES[idx], "DejaVu Sans", "bold", h * 0.36, w * 0.16)
        if len(sv):
            sv_rot = np.column_stack((sv[:, 1] + w * 0.26, -sv[:, 0] + 0.010))
            parts.append((sv_rot, sf))
    return _merge_2d(parts)


def book(a, label, title, at, collider=True):
    idx = TITLES.index(title)
    h, w = HEIGHTS[idx], WIDTHS[idx]
    d = 0.158
    x, y, z = at
    image = HERE / f"d03_spine_{title}.png"
    pixels = np.asarray(Image.open(image).convert("RGB")) / 255.0
    rgb = np.median(pixels[3:-3, 2:7], axis=(0, 1))
    linear = tuple(np.clip(((rgb + 0.055) / 1.055) ** 2.4, 0, 1))
    ink_srgb = np.array([0.965, 0.950, 0.910]) if np.mean(rgb) < 0.58 else np.array([0.085, 0.078, 0.075])
    ink_lin = tuple(np.clip(((ink_srgb + 0.055) / 1.055) ** 2.4, 0, 1))

    cloth = a.mat(label + "_cloth", linear, roughness=0.79)
    ink_mat = a.mat(label + "_ink", ink_lin, roughness=0.42)

    xa, xb = x - d / 2, x + d / 2
    ya, yb = y - w / 2, y + w / 2
    corners = np.array([(xx, yy, zz) for zz in (z, z + h) for yy in (ya, yb) for xx in (xa, xb)])
    # All 6 solid cardstock faces
    _write_mesh(
        a.stage,
        a.root_path + "/Visual/" + label + "_cardstock",
        corners,
        [(0, 2, 3, 1), (4, 5, 7, 6), (1, 3, 7, 5), (0, 1, 5, 4), (3, 2, 6, 7), (2, 0, 4, 6)],
        cloth,
    )

    eps = 0.00018  # 0.18 mm crisp foil/ink print relief above cover & spine planes (zero z-fighting!)
    cv2d, cf = _build_cover_ink_2d(idx, d, h)
    if len(cv2d):
        # Front cover (-Y face: normal -Y, u along +X, v along +Z)
        v_front = np.column_stack((x + cv2d[:, 0], np.full(len(cv2d), ya - eps), z + h / 2 + cv2d[:, 1]))
        _write_mesh(a.stage, a.root_path + "/Visual/" + label + "_ink_cover0", v_front, cf.tolist(), ink_mat)
        # Back cover (+Y face: normal +Y, u along -X, v along +Z)
        v_back = np.column_stack((x - cv2d[:, 0], np.full(len(cv2d), yb + eps), z + h / 2 + cv2d[:, 1]))
        _write_mesh(a.stage, a.root_path + "/Visual/" + label + "_ink_cover1", v_back, cf.tolist(), ink_mat)

    sv2d, sf = _build_spine_ink_2d(idx, w, h)
    if len(sv2d):
        # Spine (-X face: normal -X, u along -Y so left-to-right faces viewer at -X!, v along +Z)
        v_spine = np.column_stack((np.full(len(sv2d), xa - eps), y - sv2d[:, 0], z + h / 2 + sv2d[:, 1]))
        _write_mesh(a.stage, a.root_path + "/Visual/" + label + "_ink_spine", v_spine, sf.tolist(), ink_mat)

    if collider:
        a.add_col_box("book_" + label, (x, y, z + h / 2), (d, w, h))


def generate():
    for v, (tier, slot) in enumerate(VARIANTS):
        a = MeshAsset("RoofedBookshelf", kinematic=True)
        wood = finish(a, "ash")
        for label, z in (("bottom", 0.008), ("middle", 0.300), ("roof", 0.592)):
            panel(a, label, (0, 0, z), (0.200, 0.268, 0.016), wood)
        for label, y in (("left", 0.142), ("right", -0.142)):
            panel(a, label, (0, y, 0.300), (0.200, 0.016, 0.600), wood)
        panel(a, "back", (0.092, 0, 0.300), (0.016, 0.268, 0.568), wood)
        for t in range(2):
            for j, y in enumerate(SLOTS):
                if (t, j) == (tier, slot):
                    continue
                title = TITLES[(t * 4 + j + v * 2) % len(TITLES)]
                book(a, f"fixed_{t}_{j}", title, (0.002, y, FLOOR[t]))
        a.stage.GetRootLayer().Export(str(HERE / f"d03_shelf_{v}.usdc"))
        b = MeshAsset("TargetBook", mass_kg=0.165)
        book(b, "target", TITLES[(tier * 4 + slot + v * 2) % len(TITLES)], (0, 0, 0))
        b.stage.GetRootLayer().Export(str(HERE / f"d03_book_{v}.usdc"))


if __name__ == "__main__":
    generate()
