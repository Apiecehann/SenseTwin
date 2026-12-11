"""Shared Sim-26 mechanical primitives: matte-blue scissor jack, hinged rigid helpers, and USD-aware rigid_cfg."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.mesh_kit import MeshAsset
from sensetwin.envs.sim2real_bench.task_kit import euler_quat, rigid_cfg as _base_rigid_cfg
from sensetwin.envs.sim2real_bench.usd_override import resolve_prop_usd


def sim26_rigid_cfg(
    prim_name: str,
    usd_path: str,
    pos: tuple[float, float, float],
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    *,
    task_id: str | None = None,
    slot: str | None = None,
    anchor: str = "bottom",
    kinematic: bool = False,
    linear_damping: float = 0.2,
    angular_damping: float = 0.3,
):
    """Drop-in replacement for `rigid_cfg` with automatic `configs/sim2real_usd_overrides.yaml` hot-swap."""
    resolved = resolve_prop_usd(
        task_id,
        slot,
        usd_path,
        prim_name=prim_name,
        anchor=anchor,
        kinematic=kinematic,
    )
    return _base_rigid_cfg(
        prim_name,
        resolved,
        pos,
        rot,
        kinematic=kinematic,
        linear_damping=linear_damping,
        angular_damping=angular_damping,
    )


_JACK_CACHE: dict[tuple[int, int], str] = {}


def add_vis_cylinder(
    asset: MeshAsset,
    name: str,
    center: tuple[float, float, float],
    radius: float,
    height: float,
    mat: Any,
    *,
    bevel: float = 0.0008,
    segments: int = 36,
    euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    """Smooth capped beveled cylinder visual mesh via `MeshAsset.add_lathe`."""
    h2 = float(height) * 0.5
    r = float(radius)
    b = min(float(bevel), r * 0.35, h2 * 0.35)
    prof = [
        (0.0, -h2),
        (max(1e-5, r - b), -h2),
        (r, -h2 + b),
        (r, h2 - b),
        (max(1e-5, r - b), h2),
        (0.0, h2),
    ]
    return asset.add_lathe(name, prof, mat, center=center, segments=segments, euler_deg=euler_deg)


def make_blue_scissor_jack_usd(
    height_mm: float = 90.0,
    tilt_deg: float = 0.0,
    *,
    name: str = "BlueScissorJack",
) -> str:
    """Build 150x150 mm matte-blue anodized laboratory scissor jack (+ optional wedge top) in `.usda`.

    Local origin is at bottom center `(0, 0, 0)`. Top platform center sits at `(0, 0, height_m)`
    with surface normal tilted around +Y by `tilt_deg` (sloping down toward +X if positive).
    """
    h_key = int(round(height_mm))
    t_key = int(round(tilt_deg * 10))
    key = (h_key, t_key)
    if key in _JACK_CACHE:
        return _JACK_CACHE[key]

    h = max(0.055, float(height_mm) / 1000.0)
    tilt_rad = math.radians(float(tilt_deg))

    j = MeshAsset(name, kinematic=True)
    m_blue = j.mat("anodized_blue", (0.11, 0.29, 0.56), roughness=0.46, metallic=0.58)
    m_steel = j.mat("steel_scissor", (0.72, 0.75, 0.78), roughness=0.30, metallic=0.86)
    m_knob = j.mat("black_knob", (0.10, 0.11, 0.13), roughness=0.58, metallic=0.05)
    m_rubber = j.mat("rubber_pad", (0.13, 0.14, 0.15), roughness=0.90)

    # Bottom plate (150x150x8 mm) + rubber feet
    j.add_beveled_box("base_plate", (0.0, 0.0, 0.005), (0.150, 0.150, 0.008), m_blue, bevel=0.0015)
    j.add_col_box("col_base", (0.0, 0.0, 0.005), (0.150, 0.150, 0.008))

    # Scissor arms (4 crossed brushed-steel bars)
    z_mid = 0.009 + 0.5 * (h - 0.017)
    span_z = max(0.025, h - 0.017)
    bar_len = math.hypot(0.112, span_z)
    bar_ang = math.degrees(math.atan2(span_z, 0.112))
    for sy in (-0.052, 0.052):
        j.add_beveled_box(
            f"arm_a_{sy:+.3f}".replace(".", "p").replace("-", "n").replace("+", "p"),
            (0.0, sy, z_mid),
            (bar_len, 0.007, 0.012),
            m_steel,
            bevel=0.001,
            euler_deg=(0.0, -bar_ang, 0.0),
        )
        j.add_beveled_box(
            f"arm_b_{sy:+.3f}".replace(".", "p").replace("-", "n").replace("+", "p"),
            (0.0, sy, z_mid),
            (bar_len, 0.007, 0.012),
            m_steel,
            bevel=0.001,
            euler_deg=(0.0, bar_ang, 0.0),
        )

    # Leadscrew + black hand knob protruding along -Y
    add_vis_cylinder(j, "leadscrew", (0.0, -0.072, z_mid), 0.0045, 0.055, m_steel, euler_deg=(90.0, 0.0, 0.0))
    add_vis_cylinder(j, "hand_knob", (0.0, -0.106, z_mid), 0.017, 0.022, m_knob, bevel=0.002, euler_deg=(90.0, 0.0, 0.0))

    # Top plate (150x150x8 mm)
    j.add_beveled_box("top_plate", (0.0, 0.0, h - 0.004), (0.150, 0.150, 0.008), m_blue, bevel=0.0015)
    j.add_col_box("col_top", (0.0, 0.0, h - 0.004), (0.150, 0.150, 0.008))
    j.add_col_box("col_core", (0.0, 0.0, z_mid), (0.120, 0.116, span_z))

    # Optional matte anti-slip inclined wedge on top of the blue deck
    if abs(tilt_deg) > 0.2:
        wedge_h = 0.012 + 0.068 * abs(math.sin(tilt_rad))
        j.add_beveled_box(
            "wedge_deck",
            (0.0, 0.0, h + wedge_h * 0.5),
            (0.138, 0.138, wedge_h),
            m_rubber,
            bevel=0.002,
            euler_deg=(0.0, tilt_deg, 0.0),
        )
        j.add_col_box(
            "col_wedge",
            (0.0, 0.0, h + wedge_h * 0.5),
            (0.138, 0.138, wedge_h),
            euler_deg=(0.0, tilt_deg, 0.0),
        )

    usd = j.export(f"shared_blue_jack_h{h_key}_t{t_key}")
    _JACK_CACHE[key] = usd
    return usd


def set_kinematic_pose(ctx: Any, entity_name: str, pos_xyz: np.ndarray | tuple[float, float, float], quat_xyzw: tuple[float, float, float, float]) -> None:
    """Write world pose `(x, y, z, qx, qy, qz, qw)` cleanly to a kinematic/hinged rigid entity in Newton-Warp."""
    pose = torch.tensor(
        [[
            float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2]),
            float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3]),
        ]],
        device=ctx.device,
        dtype=torch.float32,
    )
    zero_vel = torch.zeros((1, 6), device=ctx.device, dtype=torch.float32)
    ent = ctx.scene[entity_name]
    ent.write_root_link_pose_to_sim(pose)
    ent.write_root_com_velocity_to_sim(zero_vel)


def quat_mul_xyzw(q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Hamilton product of two `(x, y, z, w)` quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def hinge_child_pose(
    pivot_w: np.ndarray,
    base_quat_xyzw: tuple[float, float, float, float],
    axis_local: str,
    angle_rad: float,
    local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Compute world `(pos, quat_xyzw)` for a hinged rigid part rotating about `pivot_w`."""
    from sensetwin.envs.sim2real_bench.task_kit import quat_rotate_vec

    if axis_local == "x":
        q_rot = euler_quat(rx=angle_rad)
    elif axis_local == "y":
        q_rot = euler_quat(ry=angle_rad)
    else:
        q_rot = euler_quat(rz=angle_rad)
    q_world = quat_mul_xyzw(base_quat_xyzw, q_rot)
    pos_w = np.asarray(pivot_w, dtype=np.float64) + quat_rotate_vec(np.asarray(q_world), local_offset)
    return pos_w, q_world
