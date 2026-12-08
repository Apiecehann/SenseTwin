"""Physical dimensions of deforming stock and the cutting contact frame."""
import math
from pathlib import Path

import numpy as np

from ..evidence_geometry import config_document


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
    stock = (1.7 if registered else math.sqrt(2.)) if thick else 1.
    if registered and thick and ("rope" in subject or "绳" in subject):
        stock = 1.3
    props = {"texture_scale": (1.6 if registered else math.sqrt(2.)) if coarse else 1.,
             "stock_scale": stock}
    if registered:
        if "jaw_gap" in state and "squeeze" in state:
            # Visual sphere diameter and loaded area of one Panda finger pad.
            props.update(sphere_diameter_m=.05, pad_area_m2=.00017)
        if "compression" in state and "jaw_gap" in state:
            props["thickness_m"] = .00035*stock
        if "crumple" in state:
            props["thickness_m"] = .00030*stock
        elif "crack_front_m" in state:
            props["thickness_m"] = .00011*stock
        if "cut1" in state or ("cut" in state and "sweep" in state):
            props.update(board_top_m=.015, grip_to_edge_m=.031, edge_clearance_m=.0002)
        if "cucumber" in subject or "黄瓜" in subject:
            # Transverse mesh extents at the two authored cut planes, measured
            # relative to the board. A larger section scales around that plane.
            props["board_dims_m"] = (.41,.30,.015)
            scale = 1.14 if "larger" in text or "较大直径" in text else 1.
            props["cut_sections_m"] = [(lo*scale, hi*scale) for lo,hi in
                                      ((.00225939,.05966357),(.00173843,.06006015))]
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
        props["board_modulus_scale"] = math.sqrt(2.)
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
    advance = np.diff(progress, prepend=progress[0]) > 0.
    state = samples[0]["state"]
    key = next((k for k in ("knife_bottom_m", "tool_bottom_m", "blade_z_m") if k in state), None)
    board = props.get("board_top_m", setup.get("board_top", 0.))
    if key:
        z = np.array([sample["state"][key] for sample in samples])
    elif "grip_to_edge_m" in props and all("contact" in sample for sample in samples):
        z = np.array([sample["contact"][2]-props["grip_to_edge_m"] for sample in samples])
    else:
        # Legacy traces only supply normalized depth. Their terminal stroke
        # still carries an independent board impulse.
        return advance & ~inhibited, advance & ~inhibited & (progress >= .99)
    sections = props.get("cut_sections_m") or [(0., 2.*setup.get("flesh_radius", .025))]
    lo, hi = sections[min(section, len(sections)-1)]
    clearance = z-board
    cutting = advance & ~inhibited & (clearance >= max(0.,lo)) & (clearance <= hi)
    # A resolved edge has an authored stand-off. Grip-only poses have a
    # larger contact uncertainty at the blade (normal compliance of the grip).
    tolerance = props.get("edge_clearance_m", 0.) + (1.e-7 if key else setup.get("grasp_press", .001))
    seated = clearance <= tolerance
    touchdown = advance & ~inhibited & seated & ~np.r_[False, seated[:-1]]
    return cutting, touchdown
