"""Renderer core: construction, dispatch and public entry point."""
from __future__ import annotations

import ctypes as C
import numpy as np
import os
import sys
from typing import Any
from ..core.observation import CausalSceneObservation
from ..material.preset.library import PBRAcousticLibrary
from pathlib import Path
from ..core.calibration import SDTFluidControls
from .container_contact import ContainerContactMixin
from .assembly import AssemblyMixin
from .fluid.mixin import FluidMixin
from .geometry import GeometryMixin
from .granular import GranularMixin
from .group import GroupRenderMixin
from .joint.mixin import JointMixin
from .pressure_budget import PressureBudgetMixin
from .rigid.mixin import RigidMixin
from .slide.mixin import SlideMixin
from .spatial import render_spatial_48k
from .soft import SoftMixin


class PBRPhysicalRenderer(
    RigidMixin,
    SlideMixin,
    JointMixin,
    GroupRenderMixin,
    SoftMixin,
    FluidMixin,
    GranularMixin,
    PressureBudgetMixin,
    ContainerContactMixin,
    GeometryMixin,
    AssemblyMixin,
    SDTFluidControls,
):
    """Renders 48 kHz physical audio from an observation and a library."""

    def __init__(
        self,
        library: PBRAcousticLibrary,
        sdt_fluid_so_path: Path,
        worldsonus_repo_root: Path | None = None,
    ) -> None:
        self.lib = library
        ws_root = worldsonus_repo_root
        if ws_root is None:
            env_ws = os.environ.get("WORLDSONUS_ROOT")
            ws_root = Path(env_ws) if env_ws else None
        if ws_root is not None and str(ws_root) not in sys.path:
            sys.path.insert(0, str(ws_root))

        self.sdt_so = C.CDLL(str(sdt_fluid_so_path))
        fluid = getattr(self.sdt_so, "sdt_pbr_render_fluid_stir", None)
        if fluid is not None:
            fluid.argtypes = [
                C.POINTER(C.c_double),  # power_w
                C.POINTER(C.c_double),  # aux_power_w
                C.POINTER(C.c_double),  # flow_mod
                C.POINTER(C.c_double),  # bubble_rate_hz
                C.POINTER(C.c_double),  # fill_fraction
                C.c_double,             # min_radius_m
                C.c_double,             # max_radius_m
                C.c_double,             # exp_radius
                C.c_double,             # rise_factor
                C.c_double,             # viscosity_cst
                C.c_double,             # shear_gain
                C.c_double,             # bubble_gain
                C.c_double,             # cup_height_m
                C.c_double,             # cup_radius_m
                C.c_double,             # cup_q
                C.c_double,             # cup_mix
                C.POINTER(C.c_double),  # drop_times_s
                C.POINTER(C.c_double),  # drop_radii_m
                C.POINTER(C.c_double),  # drop_amps
                C.c_int,                # n_drops
                C.c_uint64,              # seed
                C.c_double,             # sample_rate
                C.POINTER(C.c_double),  # out_audio
                C.c_int,                # n_samples
            ]
            fluid.restype = C.c_int

        friction = getattr(self.sdt_so, "sdt_pbr_render_lugre_friction", None)
        if friction is not None:
            friction.argtypes = [
                C.POINTER(C.c_double),
                C.POINTER(C.c_double),
                C.POINTER(C.c_double),
                C.POINTER(C.c_double),
                C.c_int,
                C.c_double,
                C.c_double,
                C.c_double,
                C.c_double,
                C.c_double,
                C.c_double,
                C.c_double,
                C.c_double,
                C.c_uint64,
                C.c_double,
                C.POINTER(C.c_double),
                C.POINTER(C.c_double),
                C.POINTER(C.c_double),
                C.c_int,
            ]
            friction.restype = C.c_int

        _bind_impact_exports(self.sdt_so)

    def render_spatial_48k(self, obs: CausalSceneObservation):
        """Render ordered channels with per-channel pressure budgets."""
        return render_spatial_48k(self, obs)

    def render_mono_48k(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        if obs.verified_non_contact:
            return np.zeros(n, dtype=np.float32), {"active": False, "mechanism": obs.mechanism_kind}

        dispatch = {
            "curved_track_roll": self._render_principled_rigid_contact,
            "solid_block_slide_impact": self._render_principled_rigid_contact,
            "hollow_vessel_nesting": self._render_principled_rigid_contact,
            "elastic_bounce": self._render_principled_rigid_contact,
            "open_vessel_chime": self._render_principled_rigid_contact,
            "hollow_box_lid_tap": self._render_principled_rigid_contact,
            "solid_sphere_roll_collide": self._render_principled_rigid_contact,
            "heavy_disc_precession": self._render_principled_rigid_contact,
            "planar_guided_slide": self._render_principled_rigid_contact,
            "joint_lugre_and_seal": self._render_joint_lugre_and_seal,
            "soft_deform_fracture": self._render_soft_deform_fracture,
            "fluid_basin_stir": self._render_fluid_basin_stir,
            "granular_flow": self._render_granular_flow,
            "assembly_impact": self._render_assembly_impact,
            "group_impact": self._render_group_impact,
        }
        fn = dispatch.get(obs.mechanism_kind)
        if fn is None:
            raise ValueError(f"Unsupported mechanism_kind: {obs.mechanism_kind}")
        if fn in (self._render_principled_rigid_contact, self._render_joint_lugre_and_seal):
            for name in ("load_n_48k", "slip_speed_48k", "travel_speed_48k", "rail_load_n_48k",
                         "power_w_48k", "seam_fraction_48k"):
                channel = np.asarray(getattr(obs, name))
                if channel.shape not in {(0,), (n,)} or not np.isfinite(channel).all():
                    raise ValueError(f"{name} must be finite and sample-aligned")
        return fn(obs)


def _bind_impact_exports(sdt_so) -> None:
    """Bind the mandatory scalar ABI and optional direct-listener ABI."""
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    dptr = C.POINTER(C.c_double)
    if not hasattr(sdt_so, "sdt_pbr_render_principled_impacts_quad"):
        raise RuntimeError(
            "PBRPhysicalRenderer requires the native principled impact "
            "kernel (sdt_pbr_render_principled_impacts_quad)"
        )
    fn_q = sdt_so.sdt_pbr_render_principled_impacts_quad
    fn_q.argtypes = [arr, C.c_int, dptr, arr, arr, C.c_int, dptr, arr,
                     arr, C.c_int, arr, C.c_double, arr, arr, arr, arr,
                     arr, C.c_int, C.c_int]
    fn_q.restype = C.c_int
    listener = getattr(
        sdt_so, "sdt_pbr_render_principled_impacts_quad_listener", None)
    if listener is None:
        return
    listener.argtypes = [
        arr, C.c_int, dptr, dptr, dptr, C.c_int, arr,
        arr, C.c_int, dptr, dptr, dptr, arr,
        arr, C.c_int, arr, C.c_double, arr, arr, arr, arr,
        arr, C.c_int, C.c_int,
    ]
    listener.restype = C.c_int
