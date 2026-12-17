"""Visual-only asset contract. The task and expert source lock remains independent."""

from ..current import LOCK, digest, read

SUBJECTS = {"D05", "D07", "D08"}
FIDELITY = "review3d_mesh_materials_v1"


def visual_hash(code):
    if code not in SUBJECTS:
        raise ValueError("Unsupported visual replay")
    name = f"geometry/visuals/{code}.mesh.gz"
    return read(LOCK.with_name("visuals.lock.json"))[name][1]


def visual_asset(root, code):
    asset = root / "geometry/visuals" / f"{code}.mesh.gz"
    if not asset.is_file() or digest(asset) != visual_hash(code):
        raise ValueError(f"Missing or changed {code} visual asset: {asset}. Run prepare_twin26.py --group geometry")
    return asset


def check_visual(code, render):
    if (
        render.get("fidelity") != FIDELITY
        or render.get("visual_sha256") != visual_hash(code)
        or render.get("depth_samples") != 1
        or any(render.get(k, 0) <= 0 for k in ("meshes", "triangles", "maps"))
        or (code == "D05" and render.get("colored_vertices", 0) <= 0)
    ):
        raise ValueError(f"Incomplete or unverified {code} RGB-D meshes")
