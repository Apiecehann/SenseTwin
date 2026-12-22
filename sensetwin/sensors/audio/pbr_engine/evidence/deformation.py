"""Physical dimensions of deforming stock and the cutting contact frame."""
from .numbers import converted, scaled
from pathlib import Path

import numpy as np

from .materials import config_document

_HALF_OCTAVE = 1.4142135623730951


def surface_properties(row, scene, setup, state):
    """Resolve numeric geometry, then qualitative changes from the stock description.

    Mesh dimensions refer to the archived visual asset family. Explicit
    measurements from other scenes take precedence.
    """
    text = " ".join(str(x or "") for x in (row.get("variant_desc"), scene.get("description"),
                    (scene.get("scene") or {}).get("description"), row.get("surface_description"))).casefold()
    subject = " ".join(str(x or "") for x in (row.get("material_description"), scene.get("title"))).casefold()
    archive = scene.get("source_sha256") or {}
    registered = isinstance(archive, dict) and "p45_geometry.py" in archive
    coarse = any(word in text for word in ("coarse", "rougher", "pronounced", "roughness",
                 "surface texture", "wood-grain", "粗纹", "粗糙", "针织纹理", "木纹",
                 "较粗纹理", "纹理更明显", "表面纹理"))
    thick = any(word in text for word in ("thicker", "较厚", "更粗编织绳"))
    # Archived solidify modifiers scale by 1.7, relief by 1.6 and braid by 1.3.
    # For unspecified stock an uncalibrated comparative is a half-octave step.
    stock = (1.7 if registered else _HALF_OCTAVE) if thick else 1.
    if registered and thick and ("rope" in subject or "绳" in subject):
        stock = 1.3
    relief = 1.6 if registered else _HALF_OCTAVE
    props = {"texture_scale": relief if coarse else 1.,
             "stock_scale": stock}
    if registered:
        if "jaw_gap" in state and "squeeze" in state:
            # Visual sphere diameter and loaded area of one Panda finger pad.
            props.update(sphere_diameter_m=.05, pad_area_m2=.00017)
        if "compression" in state and "jaw_gap" in state:
            props["thickness_m"] = scaled(stock, .00035)
        if "crumple" in state:
            props["thickness_m"] = scaled(stock, .00030)
        elif "crack_front_m" in state:
            props["thickness_m"] = scaled(stock, .00011)
        if "cut1" in state or ("cut" in state and "sweep" in state):
            props.update(board_top_m=.015, grip_to_edge_m=.031, edge_clearance_m=.0002)
        if "cucumber" in subject or "黄瓜" in subject:
            # Transverse mesh extents at the two authored cut planes, measured
            # relative to the board. A larger section scales around that plane.
            props["board_dims_m"] = (.41,.30,.015)
            scale = 1.14 if "larger" in text or "较大直径" in text else 1.
            props["cut_sections_m"] = [
                converted((.00225939, .05966357), scale),
                converted((.00173843, .06006015), scale)]
        elif "banana" in subject or "香蕉" in subject:
            # Accepted visual USD at the first seam, after rigid settling.
            props["board_dims_m"] = (.44,.32,.015)
            props["cut_sections_m"] = [(.013458005,.045085401)]
        if "front_m" in state and ("velcro" in subject or "魔术贴" in subject):
            props["fastener_intervals_m"] = ((.030,.087),(.112,.169),(.194,.249))
        if "split_angle_rad" in state:
            props["fragment_dims_m"] = (.034,.078,.119)
    if ("hard" in text and "board" in text) or "硬质" in text:
        if registered and "cut" in state and "sweep" in state:
            props["board_material"] = "plastic_hard_1"
        props["board_modulus_scale"] = _HALF_OCTAVE
    # Explicit measurements take precedence over stock priors and proxies.
    for source in (setup, scene.get("scene") or {}, row.get("surface_properties") or {}):
        for key in ("thickness_m", "board_top_m", "produce_diameter_m", "cut_sections_m",
                    "grip_to_edge_m", "texture_scale", "stock_scale", "board_modulus_scale",
                    "board_material", "board_dims_m", "fragment_dims_m", "edge_clearance_m",
                    "fastener_intervals_m", "sphere_diameter_m", "pad_area_m2"):
            if key in source:
                props[key] = source[key]
    if "produce_diameter_m" in props:
        props["cut_sections_m"] = [(0., props["produce_diameter_m"])]
    return props


def stock_scene(root, row, source):
    scene = row.get("scene")
    if isinstance(scene, dict):
        return scene
    path = Path(root)/str(row.get("id", ""))/(str(row.get("variant",""))+".json")
    candidates = [path]
    if source and source.get("_resolved_path"):
        trajectory = Path(source["_resolved_path"])
        if trajectory.parent.name == "evidence":
            candidates.append(trajectory.parents[1]/(trajectory.stem.split("_")[0]+".json"))
    for candidate in candidates:
        if candidate.is_file():
            doc = config_document(candidate)
            if not row.get("video_sha256") or doc.get("video_sha256") == row.get("video_sha256"):
                return doc
    return {}


def cutting_contact(progress, samples, inhibited, props, setup, section):
    """Intersect a descending blade with flesh and separately with the board."""
    from ..core.numeric import numeric

    state = samples[0]["state"]
    keys = ("knife_bottom_m", "tool_bottom_m", "blade_z_m")
    key = next((k for k in keys if k in state), None)
    board = props.get("board_top_m", setup.get("board_top", 0.))
    z, offset = _blade_trace(key, props, samples)
    sections = props.get("cut_sections_m") or [
        (0., scaled(setup.get("flesh_radius", .025), 2.))]
    lo, hi = sections[min(section, len(sections)-1)]
    tolerance = 1.e-7 if key else setup.get("grasp_press", .001)
    params = [offset, board, lo, hi, props.get("edge_clearance_m", 0.),
              tolerance, z is not None]
    rows = np.column_stack((progress, inhibited, progress if z is None else z))
    result = numeric(621, params, rows, 2*len(progress))
    return tuple(result.reshape(-1, 2).astype(bool).T)


def _blade_trace(key, props, samples):
    if key:
        return [sample["state"][key] for sample in samples], 0.
    if "grip_to_edge_m" in props and all("contact" in s for s in samples):
        return [s["contact"][2] for s in samples], props["grip_to_edge_m"]
    return None, 0.
