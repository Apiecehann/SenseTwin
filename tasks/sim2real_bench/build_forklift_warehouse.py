"""Build and render a photorealistic dual-forklift industrial warehouse operation scene
using the user's downloaded 3D66 assets (Hyster 60 + Operator + Daewoo Pallet, Toyota + FedEx Pallet).

Usage:
  LD_LIBRARY_PATH=/opt/blender/lib /opt/blender/blender -b --python build_forklift_warehouse.py -- --mode preview
  LD_LIBRARY_PATH=/opt/blender/lib /opt/blender/blender -b --python build_forklift_warehouse.py -- --mode render
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils

RAW_ROOT = Path("/root/gpufree-data/dzh/assets/models/sim2real_bench/forklift_raw")
USD_OUT = Path("/root/gpufree-data/dzh/assets/models/sim2real_bench/forklift_usd")
RENDER_OUT = Path("/root/gpufree-data/dzh/outputs/sim2real_bench/forklift_warehouse_op")
AMBIENTCG = Path("/root/gpufree-data/assets/ambientcg")


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["preview", "render"], default="preview")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def world_bbox(objs):
    bmin = mathutils.Vector((1e9, 1e9, 1e9))
    bmax = mathutils.Vector((-1e9, -1e9, -1e9))
    found = False
    for o in objs:
        if o.type != "MESH" or not o.data.vertices:
            continue
        found = True
        mw = o.matrix_world
        for v in o.data.vertices:
            wc = mw @ v.co
            if wc.x < bmin.x: bmin.x = wc.x
            if wc.y < bmin.y: bmin.y = wc.y
            if wc.z < bmin.z: bmin.z = wc.z
            if wc.x > bmax.x: bmax.x = wc.x
            if wc.y > bmax.y: bmax.y = wc.y
            if wc.z > bmax.z: bmax.z = wc.z
    if not found:
        return mathutils.Vector((0, 0, 0)), mathutils.Vector((0, 0, 0))
    return bmin, bmax


def bake_transform(obj, mat: mathutils.Matrix):
    """Apply a 4x4 matrix directly to mesh vertex coordinates and reset object transform."""
    if obj.type == "MESH":
        obj.data.transform(mat)
        obj.data.update()
    obj.matrix_world = mathutils.Matrix.Identity(4)


def make_empty(name: str, loc=(0.0, 0.0, 0.0), parent=None, col=None):
    e = bpy.data.objects.new(name, None)
    e.location = loc
    (col or bpy.context.scene.collection).objects.link(e)
    if parent is not None:
        e.parent = parent
    return e


def parent_keep_world(objs, parent):
    bpy.context.view_layer.update()
    p_inv = parent.matrix_world.inverted()
    for o in objs:
        mw = o.matrix_world.copy()
        o.parent = parent
        o.matrix_parent_inverse = p_inv
        o.matrix_world = mw


def set_origin_to_point(obj, world_pt: mathutils.Vector):
    """Move mesh object's origin to world_pt without moving geometry in world space."""
    if obj.type != "MESH":
        return
    inv = obj.matrix_world.inverted()
    local_pt = inv @ world_pt
    obj.data.transform(mathutils.Matrix.Translation(-local_pt))
    obj.data.update()
    obj.matrix_world = obj.matrix_world @ mathutils.Matrix.Translation(local_pt)


def make_pbr_mat(
    name: str,
    color=(0.5, 0.5, 0.5),
    roughness=0.5,
    metallic=0.0,
    clearcoat=0.0,
    emission=None,
    emission_strength=0.0,
    tex_folder: Path | None = None,
    uv_scale=(1.0, 1.0),
    tint=None,
):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs and clearcoat > 0.0:
        bsdf.inputs["Coat Weight"].default_value = clearcoat
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if tex_folder is not None and tex_folder.is_dir():
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

        for pat, role in (("*Color*.png", "color"), ("*Color*.jpg", "color"), ("*Roughness*.png", "rough"), ("*NormalGL*.png", "norm")):
            matches = sorted(tex_folder.glob(pat))
            if not matches:
                continue
            img = bpy.data.images.load(str(matches[0]), check_existing=True)
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
            if role == "color":
                img.colorspace_settings.name = "sRGB"
                if tint is not None:
                    mix = nt.nodes.new("ShaderNodeMix")
                    mix.data_type = "RGBA"
                    mix.blend_type = "MULTIPLY"
                    mix.inputs["Factor"].default_value = 1.0
                    mix.inputs["B"].default_value = (*tint, 1.0)
                    nt.links.new(tex.outputs["Color"], mix.inputs["A"])
                    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
                else:
                    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            elif role == "rough":
                img.colorspace_settings.name = "Non-Color"
                mr = nt.nodes.new("ShaderNodeMapRange")
                mr.inputs["To Min"].default_value = max(0.15, roughness - 0.18)
                mr.inputs["To Max"].default_value = min(0.95, roughness + 0.18)
                nt.links.new(tex.outputs["Color"], mr.inputs["Value"])
                nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
            elif role == "norm":
                img.colorspace_settings.name = "Non-Color"
                nrm = nt.nodes.new("ShaderNodeNormalMap")
                nrm.inputs["Strength"].default_value = 0.55
                nt.links.new(tex.outputs["Color"], nrm.inputs["Color"])
                nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_box(name: str, center, size, mat, col=None, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    # Box-project UVs in real meters so PBR textures tile cleanly
    me = o.data
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            co = o.matrix_world @ lp.vert.co
            if ax[2] >= ax[0] and ax[2] >= ax[1]:
                lp[uv_layer].uv = (co.x * 0.25, co.y * 0.25)
            elif ax[0] >= ax[1]:
                lp[uv_layer].uv = (co.y * 0.25, co.z * 0.25)
            else:
                lp[uv_layer].uv = (co.x * 0.25, co.z * 0.25)
    bm.to_mesh(me)
    bm.free()
    if bevel > 0.0:
        mod = o.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        bpy.ops.object.modifier_apply(modifier=mod.name)
    o.data.materials.append(mat)
    if col is not None and col not in o.users_collection:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    return o


def split_mesh_by_predicate(src_obj, name_true: str, name_false: str, pred_fn):
    """Split a mesh object into two clean objects based on face centroid predicate(cx, cy, cz)."""
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    mw = src_obj.matrix_world

    bm_t = bm.copy()
    bm_f = bm.copy()

    del_t = [f for f in bm_t.faces if not pred_fn(mw @ f.calc_center_median())]
    del_f = [f for f in bm_f.faces if pred_fn(mw @ f.calc_center_median())]
    if del_t:
        bmesh.ops.delete(bm_t, geom=del_t, context="FACES")
    if del_f:
        bmesh.ops.delete(bm_f, geom=del_f, context="FACES")
    bm.free()

    objs = []
    for nm, b in ((name_true, bm_t), (name_false, bm_f)):
        if len(b.faces) == 0:
            b.free()
            objs.append(None)
            continue
        me = bpy.data.meshes.new(nm)
        b.to_mesh(me)
        b.free()
        for m in src_obj.data.materials:
            me.materials.append(m)
        o = bpy.data.objects.new(nm, me)
        o.matrix_world = src_obj.matrix_world.copy()
        bpy.context.scene.collection.objects.link(o)
        objs.append(o)

    bpy.data.objects.remove(src_obj, do_unlink=True)
    return objs[0], objs[1]


# ---------------------------------------------------------------------------
# 1. Load & Rig HYSTER 60 (Yellow Forklift + Real Human Operator + Daewoo Pallet)
# ---------------------------------------------------------------------------
def build_hyster_rig():
    col = bpy.data.collections.new("Hyster60")
    bpy.context.scene.collection.children.link(col)

    before = set(bpy.data.objects)
    fbx_path = RAW_ROOT / "JJI54557151259_fbx/3d66.com_JJI54557151259.fbx"
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    src = imported[0]

    # Un-rotate exact measured yaw (+5.082 deg) -> forward is -Y; then rotate +90 deg so forward is +X!
    # Scale 0.26 -> exact 2.16 m tall real Hyster 60!
    scale = 0.26
    rot_unyaw = mathutils.Matrix.Rotation(math.radians(5.082), 4, "Z")
    rot_fwd_x = mathutils.Matrix.Rotation(math.radians(90.0), 4, "Z")
    norm_mat = mathutils.Matrix.Scale(scale, 4) @ rot_fwd_x @ rot_unyaw @ src.matrix_world
    bake_transform(src, norm_mat)

    # Separate by material slot cleanly
    bpy.ops.object.select_all(action="DESELECT")
    src.select_set(True)
    bpy.context.view_layer.objects.active = src
    bpy.ops.mesh.separate(type="MATERIAL")
    parts = list(bpy.context.selected_objects)

    # Ground everything so min_z of tires/pallet sits cleanly at z = 0.0
    # First remove the giant flat concrete ground patch (.018 -> size > 6m)
    keep = []
    for o in parts:
        bmn, bmx = world_bbox([o])
        sz = bmx - bmn
        if sz.x > 6.0 or sz.y > 6.0:
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        keep.append(o)

    bmn_all, bmx_all = world_bbox(keep)
    # Shift Z so lowest point is exactly z = 0.0, and center Y around the vehicle centerline!
    # Check pallet & body X/Y after forward=+X rotation:
    # Old -Y (forks/pallet) -> now +X!
    z_shift = -bmn_all.z
    # Compute axle centerline Y from the body/tires
    chassis_like = [o for o in keep if len(o.data.polygons) > 1000]
    cmn, cmx = world_bbox(chassis_like)
    y_shift = -0.5 * (cmn.y + cmx.y)
    # Shift X so Hyster front-axle/body center sits cleanly near X = 0
    x_shift = 0.0
    shift_m = mathutils.Matrix.Translation((x_shift, y_shift, z_shift))
    for o in keep:
        bake_transform(o, shift_m)

    # Classify every material-separated mesh!
    # After forward=+X and scale=0.26:
    # - Pallet: image ends with -001
    # - Daewoo Box: image ends with -004
    # - Body+Mast+Forks: image ends with -006 (14463 polys) + -011 (604 polys)
    # - Tires+small yellow bits: 1514 polys, no image, yellow col [0.88, 0.78, 0.34]
    # - Operator parts: everything else (-002, -003, -005, -007, -008, -009, yellow helmet .011, small accents .002..008)!
    pallet_objs = []
    body_objs = []
    carriage_objs = []
    wheel_objs = []
    driver_objs = []

    mat_tire = make_pbr_mat("Hyster_TireRubber", color=(0.032, 0.034, 0.038), roughness=0.80, metallic=0.02)

    # First locate mast/fork split X in new +X forward frame:
    # Old unrotated y = -3.20 -> new x = +3.20 * 0.26 = +0.832 m!
    # Old unrotated z = +0.72 -> new z = (0.72 + 4.16) * 0.26 = 1.269 m!
    fork_split_x = 0.832
    fork_max_z = 1.27

    for o in keep:
        imgs = []
        m = o.data.materials[0] if o.data.materials else None
        if m and m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    imgs.append(n.image.name)
        img_str = " ".join(imgs)
        npoly = len(o.data.polygons)

        if "-001" in img_str or "-004" in img_str:
            pallet_objs.append(o)
        elif "-006" in img_str or "-011" in img_str:
            # Split forks + yellow backrest (x > fork_split_x and z < fork_max_z) from stationary body+mast!
            o_fork, o_body = split_mesh_by_predicate(
                o, f"{o.name}_fork", f"{o.name}_body",
                lambda c: (c.x > fork_split_x) and (c.z < fork_max_z),
            )
            if o_fork:
                carriage_objs.append(o_fork)
            if o_body:
                body_objs.append(o_body)
        elif npoly == 1514 and not imgs:
            # Split the 4 tires (z < 0.56 m) from upper body trim!
            o_tires, o_trim = split_mesh_by_predicate(
                o, "Hyster_AllTires", "Hyster_UpperTrim",
                lambda c: c.z < 0.56,
            )
            if o_trim:
                body_objs.append(o_trim)
            if o_tires:
                o_tires.data.materials.clear()
                o_tires.data.materials.append(mat_tire)
                # Split into 4 individual wheels (Front x > 0.0 vs Rear x <= 0.0; Left y > 0 vs Right y <= 0)
                tmn, tmx = world_bbox([o_tires])
                xm = 0.5 * (tmn.x + tmx.x)
                ym = 0.5 * (tmn.y + tmx.y)
                wf, wr = split_mesh_by_predicate(o_tires, "H_WF", "H_WR", lambda c: c.x > xm)
                for tag, wpair in (("F", wf), ("R", wr)):
                    if not wpair:
                        continue
                    wl, wr_ = split_mesh_by_predicate(wpair, f"Hyster_Wheel_{tag}L", f"Hyster_Wheel_{tag}R", lambda c: c.y > ym)
                    for w in (wl, wr_):
                        if w:
                            wmn, wmx = world_bbox([w])
                            wc = 0.5 * (wmn + wmx)
                            set_origin_to_point(w, wc)
                            wheel_objs.append((w, 0.5 * (wmx.z - wmn.z)))
        else:
            # Human driver parts! Boost roughness slightly so clothing/skin look natural, hard hat glossy
            if m and m.node_tree:
                for n in m.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        if npoly == 824:  # yellow hard hat
                            n.inputs["Roughness"].default_value = 0.22
                            if "Coat Weight" in n.inputs:
                                n.inputs["Coat Weight"].default_value = 0.6
                        else:
                            n.inputs["Roughness"].default_value = 0.72
            driver_objs.append(o)

    # Polish Hyster body paint & mast roughness slightly
    for o in body_objs + carriage_objs:
        for m in o.data.materials:
            if m and m.node_tree:
                for n in m.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        n.inputs["Roughness"].default_value = 0.36
                        n.inputs["Metallic"].default_value = 0.18
                        if "Coat Weight" in n.inputs:
                            n.inputs["Coat Weight"].default_value = 0.35

    # Compute exact pallet position relative to Hyster origin
    pmn, pmx = world_bbox(pallet_objs)
    p_center = mathutils.Vector((0.5 * (pmn.x + pmx.x), 0.5 * (pmn.y + pmx.y), 0.0))

    # Build clean rig hierarchy
    root_e = make_empty("Hyster_Root", (0.0, 0.0, 0.0), col=col)
    carr_e = make_empty("Hyster_Carriage", (0.0, 0.0, 0.0), parent=root_e, col=col)
    drv_e = make_empty("Hyster_Driver", (0.0, 0.0, 0.0), parent=root_e, col=col)
    pal_e = make_empty("Daewoo_Pallet_Root", p_center, col=col)

    all_linked = body_objs + carriage_objs + [w for w, _ in wheel_objs] + driver_objs + pallet_objs
    for o in all_linked:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)

    parent_keep_world(body_objs, root_e)
    parent_keep_world([w for w, _ in wheel_objs], root_e)
    parent_keep_world(carriage_objs, carr_e)
    parent_keep_world(driver_objs, drv_e)
    parent_keep_world(pallet_objs, pal_e)

    # Ensure pallet bottom sits exactly at z = 0.0
    if abs(pmn.z) > 1e-4:
        pal_e.location.z -= pmn.z

    dmn, dmx = world_bbox(driver_objs)
    fmn, fmx = world_bbox(carriage_objs)
    cmn2, cmx2 = world_bbox(body_objs)
    print(
        f"[HYSTER RIG] body={tuple(round(v,2) for v in (cmx2-cmn2))} "
        f"forks_x=[{fmn.x:.2f},{fmx.x:.2f}] z=[{fmn.z:.2f},{fmx.z:.2f}] "
        f"pallet_c=({p_center.x:.2f},{p_center.y:.2f}) pallet_sz={tuple(round(v,2) for v in (pmx-pmn))} "
        f"driver_c=({0.5*(dmn.x+dmx.x):.2f},{0.5*(dmn.y+dmx.y):.2f},{0.5*(dmn.z+dmx.z):.2f}) wheels={len(wheel_objs)}"
    )
    return {
        "col": col,
        "root": root_e,
        "carriage": carr_e,
        "driver": drv_e,
        "driver_objs": driver_objs,
        "wheels": wheel_objs,
        "pallet_root": pal_e,
        "pallet_objs": pallet_objs,
        "pallet_rel_x": float(p_center.x),
        "pallet_rel_y": float(p_center.y),
        "pallet_size": (pmx - pmn),
    }


# ---------------------------------------------------------------------------
# 2. Load & Rig TOYOTA Orange Forklift + Cloned 2nd Human Operator + FedEx Pallet
# ---------------------------------------------------------------------------
def build_toyota_rig(hyster_info: dict):
    col = bpy.data.collections.new("ToyotaForklift")
    bpy.context.scene.collection.children.link(col)

    obj_path = RAW_ROOT / "JDH5455006578_obj/JDH5455006578_obj/source/3d66.com_JDH5455006578.obj"
    tex_dir = RAW_ROOT / "JDH5455006578_obj/JDH5455006578_obj/textures"

    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=str(obj_path))
    meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]

    # Fix Toyota material textures cleanly (diffuse 002, bump 003, reflection/roughness 004)
    mat_toyo = bpy.data.materials.new("Toyota_PBR")
    mat_toyo.use_nodes = True
    nt = mat_toyo.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.14
    bsdf.inputs["Roughness"].default_value = 0.42
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.25
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    img_col = bpy.data.images.load(str(tex_dir / "3d66-export-JDH5455006578-002.jpg"), check_existing=True)
    img_col.colorspace_settings.name = "sRGB"
    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = img_col
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

    img_bmp = bpy.data.images.load(str(tex_dir / "3d66-export-JDH5455006578-003.jpg"), check_existing=True)
    img_bmp.colorspace_settings.name = "Non-Color"
    t_bmp = nt.nodes.new("ShaderNodeTexImage")
    t_bmp.image = img_bmp
    bmp_n = nt.nodes.new("ShaderNodeBump")
    bmp_n.inputs["Strength"].default_value = 0.20
    nt.links.new(t_bmp.outputs["Color"], bmp_n.inputs["Height"])
    nt.links.new(bmp_n.outputs["Normal"], bsdf.inputs["Normal"])

    img_ref = bpy.data.images.load(str(tex_dir / "3d66-export-JDH5455006578-004.jpg"), check_existing=True)
    img_ref.colorspace_settings.name = "Non-Color"
    t_ref = nt.nodes.new("ShaderNodeTexImage")
    t_ref.image = img_ref
    inv_r = nt.nodes.new("ShaderNodeMapRange")
    inv_r.inputs["To Min"].default_value = 0.65
    inv_r.inputs["To Max"].default_value = 0.22
    nt.links.new(t_ref.outputs["Color"], inv_r.inputs["Value"])
    nt.links.new(inv_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Normalize raw coords: inches -> meters (0.0254), translate bmin to origin, then rotate +90 deg so -Y forward -> +X forward!
    bmin, bmax = world_bbox(meshes)
    center_x = 0.5 * (bmin.x + bmax.x)
    # Place origin near forklift front-middle (raw y = bmin.y + 100 in -> 0 in local X)
    t_shift = mathutils.Matrix.Translation((-center_x, -(bmin.y + 100.0), -bmin.z))
    rot_x = mathutils.Matrix.Rotation(math.radians(90.0), 4, "Z")
    norm_m = mathutils.Matrix.Scale(0.0254, 4) @ rot_x @ t_shift

    # Exact part classification using raw relative coordinates BEFORE baking transform!
    wheel_ids = {
        "FL": ("db1cfd6f", "c87fd936"),
        "FR": ("d397882e", "06f9d5d0"),
        "RL": ("311a2b29", "de61cf33"),
        "RR": ("285eda62", "abdc7378"),
    }
    fork_prefixes = ("c2568c91", "e5021467", "6d31e577", "cd76a874", "77e93728", "d2210bd3", "8da66c74")

    pallet_objs = []
    carriage_objs = []
    body_objs = []
    wheel_groups = {k: [] for k in wheel_ids}
    seat_objs = []

    for o in meshes:
        # Compute raw relative bbox
        rc = [o.matrix_world @ mathutils.Vector(c) - bmin for c in o.bound_box]
        rmn_y = min(p.y for p in rc)
        rmx_y = max(p.y for p in rc)

        o.data.materials.clear()
        o.data.materials.append(mat_toyo)
        bake_transform(o, norm_m @ o.matrix_world)

        nm = o.name
        matched_w = None
        for wk, prefs in wheel_ids.items():
            if any(nm.startswith(pf) for pf in prefs):
                matched_w = wk
                break
        if matched_w:
            wheel_groups[matched_w].append(o)
        elif any(nm.startswith(pf) for pf in fork_prefixes):
            carriage_objs.append(o)
        elif rmx_y <= 56.0:  # wooden pallet + 18 FedEx cardboard boxes!
            pallet_objs.append(o)
        else:
            body_objs.append(o)
            if nm.startswith("07e1a749") or nm.startswith("55074a63"):
                seat_objs.append(o)

    # Create wheel pivot empties at exact axle centers
    root_e = make_empty("Toyota_Root", (0.0, 0.0, 0.0), col=col)
    carr_e = make_empty("Toyota_Carriage", (0.0, 0.0, 0.0), parent=root_e, col=col)

    wheel_pivots = []
    for wk, wobjs in wheel_groups.items():
        if not wobjs:
            continue
        wmn, wmx = world_bbox(wobjs)
        wc = 0.5 * (wmn + wmx)
        we = make_empty(f"Toyota_Wheel_{wk}", wc, parent=root_e, col=col)
        parent_keep_world(wobjs, we)
        wheel_pivots.append((we, 0.5 * (wmx.z - wmn.z)))

    # Clone Hyster's realistic human driver into Toyota's driver seat with distinct white hard hat & safety-orange vest!
    smn, smx = world_bbox(seat_objs)
    h_drv_objs = hyster_info["driver_objs"]
    dmn, dmx = world_bbox(h_drv_objs)
    drv2_e = make_empty("Toyota_Driver", (0.0, 0.0, 0.0), parent=root_e, col=col)
    mat_hat_white = make_pbr_mat("Driver2_WhiteHat", color=(0.92, 0.93, 0.95), roughness=0.20, clearcoat=0.7)
    mat_vest_orange = make_pbr_mat("Driver2_OrangeVest", color=(0.94, 0.34, 0.04), roughness=0.68)

    drv2_objs = []
    # Align cloned driver snugly onto Toyota seat with left hand right on steering wheel & right hand on levers
    dx_drv = (0.5 * (smn.x + smx.x) + 0.31) - (0.5 * (dmn.x + dmx.x))
    dy_drv = (0.5 * (smn.y + smx.y)) - (0.5 * (dmn.y + dmx.y))
    dz_drv = (smn.z - 0.03) - (dmn.z + 0.32)
    drv_shift = mathutils.Matrix.Translation((dx_drv, dy_drv, dz_drv))

    for src_d in h_drv_objs:
        dup = src_d.copy()
        dup.data = src_d.data.copy()
        dup.name = f"Toyota_{src_d.name}"
        dup.parent = None
        col.objects.link(dup)
        dup.matrix_world = drv_shift @ src_d.matrix_world
        # Distinct helmet (white) & vest (safety orange) so the two workers look like two different people!
        imgs_d = []
        if dup.data.materials and dup.data.materials[0] and dup.data.materials[0].node_tree:
            for n in dup.data.materials[0].node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    imgs_d.append(n.image.name)
        if len(dup.data.polygons) == 824:
            dup.data.materials.clear()
            dup.data.materials.append(mat_hat_white)
        elif any("-002" in im for im in imgs_d):
            m_orig = dup.data.materials[0].copy()
            if m_orig.node_tree:
                bsdf_d = next((n for n in m_orig.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf_d and bsdf_d.inputs["Base Color"].is_linked:
                    src_sock = bsdf_d.inputs["Base Color"].links[0].from_socket
                    hue = m_orig.node_tree.nodes.new("ShaderNodeHueSaturation")
                    hue.inputs["Hue"].default_value = 0.42  # shift hi-vis yellow-green -> safety orange!
                    hue.inputs["Saturation"].default_value = 1.30
                    m_orig.node_tree.links.new(src_sock, hue.inputs["Color"])
                    m_orig.node_tree.links.new(hue.outputs["Color"], bsdf_d.inputs["Base Color"])
            dup.data.materials.clear()
            dup.data.materials.append(m_orig)
        drv2_objs.append(dup)

    # Pallet + 18 FedEx boxes root (ground bottom at z = 0.0; note raw pallet z starts at 3.9 in = 0.099 m lifted!)
    pmn, pmx = world_bbox(pallet_objs)
    pal_lift0 = float(pmn.z)  # ~0.099 m already lifted on forks in raw OBJ!
    p_center = mathutils.Vector((0.5 * (pmn.x + pmx.x), 0.5 * (pmn.y + pmx.y), 0.0))
    pal_e = make_empty("FedEx_Pallet_Root", p_center, col=col)

    for o in body_objs + carriage_objs + pallet_objs + [w for wg in wheel_groups.values() for w in wg]:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)

    # Drop pallet_objs & Toyota forks by pal_lift0 BEFORE parenting so pal_e.z = 0 sits squarely on floor z = 0!
    for po in pallet_objs:
        bake_transform(po, mathutils.Matrix.Translation((0.0, 0.0, -pal_lift0)) @ po.matrix_world)
    for fo in carriage_objs:
        bake_transform(fo, mathutils.Matrix.Translation((0.0, 0.0, -pal_lift0)) @ fo.matrix_world)

    parent_keep_world(body_objs, root_e)
    parent_keep_world(carriage_objs, carr_e)
    parent_keep_world(drv2_objs, drv2_e)
    parent_keep_world(pallet_objs, pal_e)
    bpy.context.view_layer.update()

    bmn2, bmx2 = world_bbox(body_objs)
    print(
        f"[TOYOTA RIG] body={tuple(round(v,2) for v in (bmx2-bmn2))} "
        f"pallet_c=({p_center.x:.2f},{p_center.y:.2f}) pal_lift0={pal_lift0:.3f}m "
        f"pallet_sz={tuple(round(v,2) for v in (pmx-pmn))} wheels={len(wheel_pivots)}"
    )
    return {
        "col": col,
        "root": root_e,
        "carriage": carr_e,
        "driver": drv2_e,
        "wheels": wheel_pivots,
        "pallet_root": pal_e,
        "pallet_objs": pallet_objs,
        "pallet_rel_x": float(p_center.x),
        "pallet_rel_y": float(p_center.y),
        "pallet_size": (pmx - pmn),
    }


def clone_pallet_stack(src_root, src_objs, name: str, loc, yaw_deg: float, col):
    """Clone a pallet+cargo load cleanly anywhere in the warehouse (racks, staging bays)."""
    bpy.context.view_layer.update()
    e = make_empty(name, loc, col=col)
    e.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
    inv = src_root.matrix_world.inverted()
    for o in src_objs:
        dup = o.copy()
        dup.data = o.data  # instanced geometry -> zero extra VRAM!
        dup.name = f"{name}_{o.name[:12]}"
        col.objects.link(dup)
        dup.parent = e
        dup.matrix_basis = inv @ o.matrix_world
    return e


def export_clean_usdc_assets(hyster_info: dict, toyota_info: dict):
    """Export standalone .usdc copies of the separated hero forklift & cargo assets for IsaacLab/Newton."""
    USD_OUT.mkdir(parents=True, exist_ok=True)
    # Export individual pallets & forklifts cleanly
    for tag, objs in (
        ("pallet_daewoo", hyster_info["pallet_objs"]),
        ("pallet_fedex", toyota_info["pallet_objs"]),
    ):
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.ops.wm.usd_export(
            filepath=str(USD_OUT / f"{tag}.usdc"),
            selected_objects_only=True,
            export_materials=True,
            generate_preview_surface=True,
        )
    print(f"[USD] Exported clean cargo .usdc assets to {USD_OUT}")


# ---------------------------------------------------------------------------
# 3. Photorealistic Modern Industrial Logistics Warehouse Environment
# ---------------------------------------------------------------------------
def build_warehouse(hyster_info: dict, toyota_info: dict):
    col = bpy.data.collections.new("WarehouseEnv")
    bpy.context.scene.collection.children.link(col)

    mat_floor = make_pbr_mat(
        "WH_ConcreteFloor", color=(0.24, 0.26, 0.28), roughness=0.44, metallic=0.04,
        tex_folder=AMBIENTCG / "p1-render/materials/Concrete014", uv_scale=(1.0, 1.0), tint=(0.52, 0.54, 0.57),
    )
    mat_wall = make_pbr_mat("WH_WallPanel", color=(0.30, 0.33, 0.37), roughness=0.65, metallic=0.20)
    mat_wall_low = make_pbr_mat("WH_WallConcrete", color=(0.15, 0.17, 0.19), roughness=0.80)
    mat_steel_dk = make_pbr_mat("WH_SteelDark", color=(0.10, 0.12, 0.15), roughness=0.38, metallic=0.84)
    mat_rack_blue = make_pbr_mat("WH_RackBlue", color=(0.02, 0.14, 0.44), roughness=0.34, metallic=0.58, clearcoat=0.25)
    mat_rack_orange = make_pbr_mat("WH_RackOrange", color=(0.86, 0.22, 0.02), roughness=0.32, metallic=0.45, clearcoat=0.30)
    mat_deck = make_pbr_mat("WH_WireDeck", color=(0.34, 0.36, 0.40), roughness=0.42, metallic=0.80)
    mat_yellow = make_pbr_mat("WH_SafetyYellow", color=(0.90, 0.64, 0.02), roughness=0.38, metallic=0.05)
    mat_black = make_pbr_mat("WH_HazardBlack", color=(0.03, 0.03, 0.04), roughness=0.55)
    mat_led = make_pbr_mat("WH_HighBayLED", color=(1.0, 0.98, 0.94), roughness=0.2, emission=(1.0, 0.97, 0.92), emission_strength=10.0)
    mat_dock = make_pbr_mat("WH_RollupDoor", color=(0.45, 0.48, 0.52), roughness=0.45, metallic=0.68)
    mat_cone = make_pbr_mat("WH_TrafficCone", color=(0.94, 0.20, 0.02), roughness=0.35, clearcoat=0.3)

    # Industrial Epoxy-Concrete Floor (34 x 26 m)
    make_box("WH_Floor", (2.0, 0.0, -0.05), (34.0, 26.0, 0.10), mat_floor, col=col)

    # Warehouse Walls & Ceiling (enclosed modern logistics hall)
    make_box("WH_WallBack", (12.5, 0.0, 3.8), (0.35, 26.0, 7.6), mat_wall, col=col)
    make_box("WH_WallBackBase", (12.28, 0.0, 0.8), (0.12, 26.0, 1.6), mat_wall_low, col=col)
    make_box("WH_WallLeft", (2.0, 9.2, 3.8), (34.0, 0.35, 7.6), mat_wall, col=col)
    make_box("WH_WallLeftBase", (2.0, 8.98, 0.8), (34.0, 0.12, 1.6), mat_wall_low, col=col)
    make_box("WH_WallRear", (-11.0, 0.0, 3.8), (0.35, 26.0, 7.6), mat_wall, col=col)
    make_box("WH_WallRight", (2.0, -11.5, 3.8), (34.0, 0.35, 7.6), mat_wall, col=col)
    make_box("WH_Ceiling", (2.0, 0.0, 7.6), (34.0, 26.0, 0.25), mat_steel_dk, col=col)

    # Steel I-Beam Columns & Roof Trusses
    for cx in (-4.5, 1.5, 7.5, 12.1):
        make_box(f"WH_ColL_{cx}", (cx, 8.75, 3.7), (0.32, 0.32, 7.4), mat_steel_dk, col=col)
        make_box(f"WH_ColGuard_{cx}", (cx, 8.75, 0.55), (0.38, 0.38, 1.1), mat_yellow, col=col)
        make_box(f"WH_Truss_{cx}", (cx, 0.0, 7.15), (0.28, 20.5, 0.48), mat_steel_dk, col=col)

    # Industrial Roll-Up Loading Dock Door on Back Wall (+X)
    for k in range(11):
        make_box(f"WH_DockSlat_{k}", (12.22, -4.6, 0.22 + k * 0.36), (0.08, 3.6, 0.33), mat_dock, col=col, bevel=0.006)
    make_box("WH_DockFrameT", (12.20, -4.6, 4.18), (0.18, 3.9, 0.22), mat_yellow, col=col)
    make_box("WH_DockFrameL", (12.20, -2.72, 2.05), (0.18, 0.18, 4.1), mat_yellow, col=col)
    make_box("WH_DockFrameR", (12.20, -6.48, 2.05), (0.18, 0.18, 4.1), mat_yellow, col=col)

    # Overhead High-Bay LED Light Fixtures + Balanced Industrial Area Lights
    for lx in (-2.5, 2.2, 6.8):
        for ly in (-3.2, 1.2, 5.4):
            make_box(f"WH_Fixture_{lx}_{ly}", (lx, ly, 6.72), (1.35, 0.42, 0.10), mat_steel_dk, col=col)
            make_box(f"WH_LED_{lx}_{ly}", (lx, ly, 6.66), (1.22, 0.32, 0.03), mat_led, col=col)
            ld = bpy.data.lights.new(f"WH_Area_{lx}_{ly}", type="AREA")
            ld.shape = "RECTANGLE"
            ld.size = 1.6
            ld.size_y = 0.7
            ld.energy = 380.0
            ld.color = (1.0, 0.96, 0.90)
            lo = bpy.data.objects.new(f"WH_Area_{lx}_{ly}", ld)
            lo.location = (lx, ly, 6.55)
            col.objects.link(lo)

    # Crisp cool-daylight key streaming from loading bay side to sculpt 3D depth & ground shadows
    sun_d = bpy.data.lights.new("WH_DaylightKey", type="AREA")
    sun_d.shape = "RECTANGLE"
    sun_d.size = 4.5
    sun_d.size_y = 2.5
    sun_d.energy = 950.0
    sun_d.color = (0.90, 0.95, 1.0)
    sun_o = bpy.data.objects.new("WH_DaylightKey", sun_d)
    sun_o.location = (-6.5, -7.8, 5.2)
    sun_o.rotation_euler = (mathutils.Vector((2.5, 0.0, 1.2)) - sun_o.location).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(sun_o)

    # Painted OSHA Safety-Yellow Floor Lane Lines & Staging Bays (z = 0.003)
    make_box("Lane_North", (0.5, 3.2, 0.002), (14.0, 0.12, 0.004), mat_yellow, col=col)
    make_box("Lane_Mid", (-0.5, -1.05, 0.002), (11.0, 0.10, 0.004), mat_yellow, col=col)
    make_box("Lane_South", (0.5, -4.75, 0.002), (14.0, 0.12, 0.004), mat_yellow, col=col)
    # Bay A (Daewoo pickup staging rectangle around x=0.85, y=0.50)
    for tag, cx, cy, sx, sy in (
        ("BayA_N", 0.85, 1.35, 1.85, 0.08), ("BayA_S", 0.85, -0.35, 1.85, 0.08),
        ("BayA_W", -0.05, 0.50, 0.08, 1.78), ("BayA_E", 1.75, 0.50, 0.08, 1.78),
        # Bay B (FedEx delivery staging rectangle around x=2.35, y=-2.75)
        ("BayB_N", 2.35, -1.78, 1.95, 0.08), ("BayB_S", 2.35, -3.72, 1.95, 0.08),
        ("BayB_W", 1.40, -2.75, 0.08, 2.02), ("BayB_E", 3.30, -2.75, 0.08, 2.02),
    ):
        make_box(tag, (cx, cy, 0.0025), (sx, sy, 0.005), mat_yellow, col=col)

    # Heavy-Duty Industrial Selective Pallet Rack Builder (build at origin, then translate & rotate r_root cleanly!)
    def build_pallet_rack(prefix: str, loc_xy: tuple[float, float], y_bays: list[float], bay_w: float, depth: float, tier_zs: list[float], yaw_deg: float = 0.0):
        r_root = make_empty(prefix, (0.0, 0.0, 0.0), col=col)
        h_total = tier_zs[-1] + 1.15
        frame_ys = [y_bays[0] - bay_w * 0.5] + [y + bay_w * 0.5 for y in y_bays]
        rack_parts = []
        for fi, fy in enumerate(frame_ys):
            for ix, fx in enumerate((0.06, depth - 0.06)):
                rack_parts.append(make_box(f"{prefix}_Post_{fi}_{ix}", (fx, fy, h_total * 0.5), (0.09, 0.09, h_total), mat_rack_blue, col=col, bevel=0.006))
                if ix == 0:
                    rack_parts.append(make_box(f"{prefix}_Guard_{fi}", (fx - 0.02, fy, 0.22), (0.14, 0.14, 0.44), mat_yellow, col=col, bevel=0.008))
            for bz in (0.45, 1.45, 2.45, 3.45):
                if bz < h_total - 0.1:
                    rack_parts.append(make_box(f"{prefix}_Brace_{fi}_{bz:.1f}", (depth * 0.5, fy, bz), (depth - 0.12, 0.045, 0.055), mat_rack_blue, col=col))

        beam_h = 0.13
        for bi, by in enumerate(y_bays):
            for ti, tz in enumerate(tier_zs):
                for ix, fx in enumerate((0.08, depth - 0.08)):
                    rack_parts.append(make_box(f"{prefix}_Beam_{bi}_{ti}_{ix}", (fx, by, tz - beam_h * 0.5), (0.075, bay_w - 0.08, beam_h), mat_rack_orange, col=col, bevel=0.005))
                for sx in (-0.32, 0.0, 0.32):
                    rack_parts.append(make_box(f"{prefix}_Slat_{bi}_{ti}_{sx:.1f}", (depth * 0.5 + sx, by, tz - 0.015), (0.18, bay_w - 0.14, 0.024), mat_deck, col=col))

        for o in rack_parts:
            o.parent = r_root
        r_root.location = (loc_xy[0], loc_xy[1], 0.0)
        r_root.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
        bpy.context.view_layer.update()
        return r_root

    # 1. HERO RACK ROW along x = +4.45 m (depth 1.35 m -> pallet center x = 5.12 m), 2 tiers: Ground (0.0) + Top Tier 2 (1.55 m, open above for tall appliances!)
    #    Bay 0: y = -2.20 m | Bay 1 (HYSTER TARGET!): y = +0.50 m | Bay 2: y = +3.20 m
    hero_tier_z = 1.55
    build_pallet_rack("HeroRack", (4.45, 0.0), [-2.20, 0.50, 3.20], bay_w=2.70, depth=1.35, tier_zs=[hero_tier_z])

    # 2. SIDE BACKGROUND RACK ROW along y = +5.60 m (rotated +90 deg so front faces -Y, depth extends to +Y = 6.95 m, pallet center y = 6.28 m!)
    build_pallet_rack("SideRack", (0.0, 5.60), [-3.0, -0.3, 2.4, 5.1], bay_w=2.70, depth=1.35, tier_zs=[hero_tier_z], yaw_deg=90.0)

    # Stock racks accurately on Ground (0.0) & Top Tier 2 (1.55 m) — ZERO floating boxes, ZERO beam clipping!
    # Ground bays hold 0.96m-tall FedEx cartons (59cm clean headroom under 1.55m orange beam!); Top Tier 2 holds FedEx & tall Daewoo boxes!
    # Leave HeroRack Bay 1 Tier 2 (x=5.12, y=0.50, z=1.55) COMPLETELY OPEN for Hyster 60's live placement!
    stock_col = bpy.data.collections.new("WarehouseCargoStock")
    bpy.context.scene.collection.children.link(stock_col)

    fedex_spots = [
        (5.12, -2.20, 0.0, 0.0),
        (5.12, -2.20, hero_tier_z, 0.0),
        (5.12, 0.50, 0.0, 0.0),            # Ground tier directly below Hyster's target Tier 2 bay!
        (5.12, 3.20, 0.0, 0.0),
        # SideRack bays (yaw=+90 -> local (0.68, by) -> world (-by, 5.60 + 0.68 = 6.28)!)
        (3.00, 6.28, 0.0, 90.0),
        (0.30, 6.28, 0.0, 90.0),
        (-2.40, 6.28, 0.0, 90.0),
        (-2.40, 6.28, hero_tier_z, 90.0),
        (0.30, 6.28, hero_tier_z, 90.0),
    ]
    for i, (px, py, pz, yaw) in enumerate(fedex_spots):
        clone_pallet_stack(toyota_info["pallet_root"], toyota_info["pallet_objs"], f"Stock_FedEx_{i}", (px, py, pz), yaw, stock_col)

    daewoo_spots = [
        (5.12, 3.20, hero_tier_z, 0.0),    # Tall Daewoo appliance box on Top Tier 2 (Bay 2)!
        (3.00, 6.28, hero_tier_z, 90.0),   # Tall Daewoo box on SideRack Top Tier 2!
        (-5.10, 6.28, hero_tier_z, 90.0),
    ]
    for i, (px, py, pz, yaw) in enumerate(daewoo_spots):
        clone_pallet_stack(hyster_info["pallet_root"], hyster_info["pallet_objs"], f"Stock_Daewoo_{i}", (px, py, pz), yaw, stock_col)

    # Safety Steel Bollards & Traffic Cones along aisle edges for authentic industrial detail
    for idx, (bx, by) in enumerate(((4.25, -3.72), (4.25, 4.72), (1.35, -4.55), (4.25, -4.55))):
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.075, depth=0.95, location=(bx, by, 0.475))
        bol = bpy.context.active_object
        bol.name = f"WH_Bollard_{idx}"
        bol.data.materials.append(mat_yellow)
        for c in list(bol.users_collection):
            c.objects.unlink(bol)
        col.objects.link(bol)
        # Black hazard band
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.078, depth=0.14, location=(bx, by, 0.72))
        bnd = bpy.context.active_object
        bnd.name = f"WH_BollardBand_{idx}"
        bnd.data.materials.append(mat_black)
        for c in list(bnd.users_collection):
            c.objects.unlink(bnd)
        col.objects.link(bnd)

    for idx, (cx, cy) in enumerate(((3.95, -1.05), (-1.40, 3.45))):
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.16, radius2=0.035, depth=0.58, location=(cx, cy, 0.29))
        cn = bpy.context.active_object
        cn.name = f"WH_Cone_{idx}"
        cn.data.materials.append(mat_cone)
        for c in list(cn.users_collection):
            c.objects.unlink(cn)
        col.objects.link(cn)
        make_box(f"WH_ConeBase_{idx}", (cx, cy, 0.018), (0.34, 0.34, 0.036), mat_black, col=col)

    return hero_tier_z


# ---------------------------------------------------------------------------
# 4. Choreograph Smooth 12s (360-frame @ 30fps) Dual-Forklift Operation!
# ---------------------------------------------------------------------------
def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def eval_piecewise(frame: int, segs: list[tuple[int, int, float, float]]) -> float:
    """Evaluate smoothstep piecewise curve [(f0, f1, v0, v1), ...]."""
    val = segs[0][2]
    for f0, f1, v0, v1 in segs:
        if frame <= f0:
            return val
        if frame < f1:
            return v0 + (v1 - v0) * smoothstep((frame - f0) / float(f1 - f0))
        val = v1
    return val


def animate_scene(hyster: dict, toyota: dict, hero_tier_z: float):
    fps = 30
    total_frames = 360  # 12.0 seconds!
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = total_frames
    scene.render.fps = fps

    # --- HERO 1: HYSTER 60 (Yellow + Human Driver #1) in Lane Y = +0.50 m ---
    h_lane_y = 0.50
    h_pal_dx = hyster["pallet_rel_x"]  # exact distance from Hyster origin to Daewoo pallet center when forks fully seated!
    h_pal_dy = hyster["pallet_rel_y"]

    # Pallet starts squarely in painted Bay A at x = +0.85 m, y = +0.50 m, z = 0.0!
    pal_start_x = 0.85
    # Hyster fully-engaged X for pickup:
    h_pick_x = pal_start_x - h_pal_dx
    # Hyster starting X (1.70 m behind pickup so forks smoothly approach & slide into pallet slots!):
    h_start_x = h_pick_x - 1.75
    # Hero Rack Bay 1 Tier 2 center is at x = 5.05 m, z = hero_tier_z (1.60 m):
    rack_target_x = 5.02
    h_place_x = rack_target_x - h_pal_dx
    # Hyster reverse-out X (backs cleanly 2.15 m out of pallet slots so racked Daewoo box shines!):
    h_retreat_x = h_place_x - 2.15

    # Lift height: raise to hero_tier_z + 0.10 m (1.70 m) to clear orange rack beam cleanly, then lower to 1.56 m!
    h_lift_high = hero_tier_z + 0.10
    h_lift_clear = hero_tier_z - 0.04  # 4 cm below beam top -> pallet sits on beam while forks slip out underneath!

    h_x_segs = [
        (1, 78, h_start_x, h_pick_x),          # 0.0 - 2.6s: approach & insert forks into Daewoo pallet!
        (78, 152, h_pick_x, h_pick_x),         # 2.6 - 5.1s: hydraulic lift up to Tier 2 clearance!
        (152, 232, h_pick_x, h_place_x),       # 5.1 - 7.7s: drive forward to HeroRack Bay 1!
        (232, 274, h_place_x, h_place_x),      # 7.7 - 9.1s: lower pallet squarely onto orange steel rack beams!
        (274, 345, h_place_x, h_retreat_x),    # 9.1 - 11.5s: reverse cleanly out of pallet!
        (345, 360, h_retreat_x, h_retreat_x),
    ]
    h_z_segs = [
        (1, 78, 0.0, 0.0),
        (78, 152, 0.0, h_lift_high),           # hydraulic lift!
        (152, 232, h_lift_high, h_lift_high),
        (232, 274, h_lift_high, h_lift_clear), # gentle touchdown onto rack beam at z=hero_tier_z!
        (274, 305, h_lift_clear, h_lift_clear),
        (305, 358, h_lift_clear, 0.14),        # lower empty forks while backing away!
    ]

    # --- HERO 2: TOYOTA ORANGE FORKLIFT (+ Human Driver #2) in Adjacent Lane Y = -2.75 m ---
    t_lane_y = -2.75
    t_pal_dx = toyota["pallet_rel_x"]
    t_pal_dy = toyota["pallet_rel_y"]
    fedex_bay_x = 2.35  # painted yellow Staging Bay B center!
    t_place_x = fedex_bay_x - t_pal_dx
    t_start_x = t_place_x - 3.60  # enters smoothly from left!
    t_retreat_x = t_place_x - 2.05

    t_x_segs = [
        (1, 165, t_start_x, t_place_x),        # 0.0 - 5.5s: drives smoothly into Staging Bay B with FedEx pallet!
        (165, 242, t_place_x, t_place_x),      # 5.5 - 8.1s: lowers FedEx pallet cleanly onto Bay B floor!
        (242, 342, t_place_x, t_retreat_x),    # 8.1 - 11.4s: reverses smoothly out of FedEx pallet!
        (342, 360, t_retreat_x, t_retreat_x),
    ]
    t_z_segs = [
        (1, 165, 0.16, 0.16),                  # carries FedEx pallet at 16 cm safe travel height
        (165, 242, 0.16, -0.02),               # lowers pallet to floor z = 0.0 + 2 cm fork clearance
        (242, 360, -0.02, 0.05),               # slight lift once backed clear
    ]

    # Bake exact frame-by-frame keyframes (linear interp between 1-frame samples = zero overshoot + exact wheel spin!)
    h_root, h_carr, h_pal = hyster["root"], hyster["carriage"], hyster["pallet_root"]
    t_root, t_carr, t_pal = toyota["root"], toyota["carriage"], toyota["pallet_root"]

    h_x_prev = h_start_x
    t_x_prev = t_start_x
    h_wheel_ang = [0.0] * len(hyster["wheels"])
    t_wheel_ang = [0.0] * len(toyota["wheels"])

    h_speeds = []
    t_speeds = []
    h_lift_vels = []

    for f in range(1, total_frames + 1):
        hx = eval_piecewise(f, h_x_segs)
        hz = eval_piecewise(f, h_z_segs)
        dhx = hx - h_x_prev
        h_x_prev = hx
        h_speeds.append(abs(dhx) * fps)
        hz_prev = eval_piecewise(max(1, f - 1), h_z_segs)
        h_lift_vels.append((hz - hz_prev) * fps)

        h_root.location = (hx, h_lane_y - h_pal_dy, 0.0)
        h_root.keyframe_insert(data_path="location", frame=f)

        h_carr.location = (0.0, 0.0, hz)
        h_carr.keyframe_insert(data_path="location", frame=f)

        # Hyster wheel rotation around local Y axis (forward +X -> positive rotation around +Y!)
        for wi, (wobj, wrad) in enumerate(hyster["wheels"]):
            h_wheel_ang[wi] += dhx / max(wrad, 0.15)
            wobj.rotation_euler = (0.0, h_wheel_ang[wi], 0.0)
            wobj.keyframe_insert(data_path="rotation_euler", frame=f)

        # Daewoo Pallet exact physical coupling:
        #   f < 78: resting on floor at Bay A (pal_start_x, h_lane_y, 0.0)
        #   78 <= f <= 262: carried firmly on Hyster's steel forks (hx + h_pal_dx, h_lane_y, max(0.0, hz))
        #   f > 262 (once hz drops below hero_tier_z): seated solidly on orange rack beams (rack_target_x, h_lane_y, hero_tier_z)!
        if f < 78:
            px, py, pz = pal_start_x, h_lane_y, 0.0
        elif f <= 258:
            px, py, pz = hx + h_pal_dx, h_lane_y, max(0.0, hz)
            if f >= 232 and pz < hero_tier_z:
                pz = hero_tier_z
        else:
            px, py, pz = rack_target_x, h_lane_y, hero_tier_z
        h_pal.location = (px, py, pz)
        h_pal.keyframe_insert(data_path="location", frame=f)

        # Toyota motion
        tx = eval_piecewise(f, t_x_segs)
        tz = eval_piecewise(f, t_z_segs)
        dtx = tx - t_x_prev
        t_x_prev = tx
        t_speeds.append(abs(dtx) * fps)

        t_root.location = (tx, t_lane_y - t_pal_dy, 0.0)
        t_root.keyframe_insert(data_path="location", frame=f)
        t_carr.location = (0.0, 0.0, tz)
        t_carr.keyframe_insert(data_path="location", frame=f)

        for wi, (wobj, wrad) in enumerate(toyota["wheels"]):
            t_wheel_ang[wi] += dtx / max(wrad, 0.15)
            wobj.rotation_euler = (0.0, t_wheel_ang[wi], 0.0)
            wobj.keyframe_insert(data_path="rotation_euler", frame=f)

        # FedEx Pallet exact physical coupling:
        #   f <= 232: rides cleanly on Toyota forks at max(0.0, tz)
        #   f > 232: rests solidly on Bay B floor at (fedex_bay_x, t_lane_y, 0.0) as Toyota backs out!
        if f <= 232:
            fpx, fpy, fpz = tx + t_pal_dx, t_lane_y, max(0.0, tz)
        else:
            fpx, fpy, fpz = fedex_bay_x, t_lane_y, 0.0
        t_pal.location = (fpx, fpy, fpz)
        t_pal.keyframe_insert(data_path="location", frame=f)

    # --- CINEMATIC TRACKING CRANE CAMERA ---
    cam_data = bpy.data.cameras.new("WarehouseCam")
    cam_data.lens = 28.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("WarehouseCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    for f in range(1, total_frames + 1):
        u = smoothstep((f - 1) / float(total_frames - 1))
        # Wide elevated 3/4 industrial crane shot framing BOTH active forklifts, BOTH human drivers, Staging Bays A/B & HeroRack!
        eye = mathutils.Vector((
            -4.75 + 2.85 * u,
            -9.10 + 0.55 * math.sin(math.pi * u),
            3.65 + 0.30 * u,
        ))
        target = mathutils.Vector((
            1.45 + 1.65 * u,
            -0.35 + 0.30 * u,
            1.35 + 0.25 * math.sin(math.pi * u),
        ))
        cam_obj.location = eye
        cam_obj.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)

    # Export exact acoustic timeline metadata for synchronized 48 kHz industrial forklift audio!
    RENDER_OUT.mkdir(parents=True, exist_ok=True)
    audio_meta = {
        "fps": fps,
        "total_frames": total_frames,
        "duration_s": total_frames / float(fps),
        "events": [
            {"time_s": 2.35, "kind": "fork_insert_pallet", "energy_j": 0.035},
            {"time_s": 2.60, "kind": "hydraulic_lift_start", "energy_j": 0.018},
            {"time_s": 7.73, "kind": "fedex_pallet_floor_thud", "energy_j": 0.055},
            {"time_s": 8.53, "kind": "daewoo_pallet_rack_thud", "energy_j": 0.068},
            {"time_s": 9.15, "kind": "fork_slide_out_clink", "energy_j": 0.025},
        ],
        "windows": {
            "hydraulic_lift": [2.60, 5.07],
            "hydraulic_lower": [7.73, 9.13],
            "reverse_beep": [8.20, 11.50],
            "hyster_drive_1": [0.0, 2.60],
            "hyster_drive_2": [5.07, 7.73],
            "hyster_reverse": [9.13, 11.50],
            "toyota_drive": [0.0, 5.50],
            "toyota_reverse": [8.07, 11.40],
        },
        "hyster_speeds": [round(v, 3) for v in h_speeds],
        "toyota_speeds": [round(v, 3) for v in t_speeds],
        "hyster_lift_vels": [round(v, 3) for v in h_lift_vels],
    }
    (RENDER_OUT / "audio_timeline.json").write_text(json.dumps(audio_meta, indent=2), encoding="utf-8")
    print(f"[ANIM] Keyframed 360 frames (12.0s @ 30fps); hyster x: {h_start_x:.2f} -> {h_pick_x:.2f} -> {h_place_x:.2f} -> {h_retreat_x:.2f}")


def configure_cycles_gpu(samples: int, width: int, height: int):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.render.use_persistent_data = True
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.35

    world = bpy.data.worlds.new("WarehouseWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.08, 0.10, 0.12, 1.0)
        bg.inputs[1].default_value = 0.35


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    hyster = build_hyster_rig()
    toyota = build_toyota_rig(hyster)
    export_clean_usdc_assets(hyster, toyota)
    hero_tier_z = build_warehouse(hyster, toyota)
    animate_scene(hyster, toyota, hero_tier_z)
    configure_cycles_gpu(args.samples, args.width, args.height)

    RENDER_OUT.mkdir(parents=True, exist_ok=True)
    blend_path = RENDER_OUT / "forklift_warehouse.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[BLEND] Saved {blend_path}")

    scene = bpy.context.scene
    if args.mode == "preview":
        prev_dir = RENDER_OUT / "previews"
        prev_dir.mkdir(parents=True, exist_ok=True)
        for f in (1, 115, 220, 340):
            scene.frame_set(f)
            scene.render.filepath = str(prev_dir / f"frame_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            print(f"[PREVIEW] Rendered frame {f}")
    else:
        frames_dir = RENDER_OUT / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(frames_dir / "frame_")
        bpy.ops.render.render(animation=True)
        print("[RENDER] All 360 frames complete!")


if __name__ == "__main__":
    main()
