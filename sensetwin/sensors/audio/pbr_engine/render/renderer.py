"""Renderer core: construction, dispatch and public entry point."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
import sys

import numpy as np

from ..core.calibration import SDTFluidControls
from ..core.observation import CausalSceneObservation
from ..material.preset.library import PBRAcousticLibrary
from .assembly import AssemblyMixin
from .container_contact import ContainerContactMixin
from .fluid.mixin import FluidMixin
from .friction import FrictionMixin
from .geometry import GeometryMixin
from .granular import GranularMixin
from .group import GroupRenderMixin
from .joint.mixin import JointMixin
from .pressure_budget import PressureBudgetMixin
from .prepared import _uses_friction_prepared
from .rigid.mixin import RigidMixin
from .slide.mixin import SlideMixin
from .soft import SoftMixin
from .spatial import render_spatial_48k


class PBRPhysicalRenderer(
    RigidMixin,
    SlideMixin,
    JointMixin,
    GroupRenderMixin,
    FrictionMixin,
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
        ws_root = _worldsonus_root(worldsonus_repo_root)
        if ws_root is not None and str(ws_root) not in sys.path:
            sys.path.insert(0, str(ws_root))
        self.sdt_so = C.CDLL(str(sdt_fluid_so_path))
        _bind_fluid_export(self.sdt_so)
        _bind_friction_export(self.sdt_so)
        _bind_impact_exports(self.sdt_so)

    def render_spatial_48k(self, obs: CausalSceneObservation):
        """Render ordered channels with per-channel pressure budgets."""
        return render_spatial_48k(self, obs)

    def render_mono_48k(self, obs: CausalSceneObservation):
        n = obs.n_samples
        if obs.verified_non_contact:
            return np.zeros(n, dtype=np.float32), {
                "active": False, "mechanism": obs.mechanism_kind}
        fn = _friction_function(self, obs)
        if fn is None:
            fn = _mechanism_dispatch(self).get(obs.mechanism_kind)
        _require_function(fn, obs)
        _validate_track_channels(self, obs, n, fn)
        return fn(obs)


def _friction_function(renderer, obs):
    if _uses_friction_prepared(obs):
        return renderer._render_friction_impact
    return None


def _require_function(fn, obs) -> None:
    if fn is None:
        raise ValueError(
            f"Unsupported mechanism_kind: {obs.mechanism_kind}")


def _worldsonus_root(explicit):
    if explicit is not None:
        return explicit
    env_ws = os.environ.get("WORLDSONUS_ROOT")
    return Path(env_ws) if env_ws else None


def _mechanism_dispatch(renderer):
    return {
        "curved_track_roll": renderer._render_principled_rigid_contact,
        "solid_block_slide_impact": renderer._render_principled_rigid_contact,
        "hollow_vessel_nesting": renderer._render_principled_rigid_contact,
        "elastic_bounce": renderer._render_principled_rigid_contact,
        "open_vessel_chime": renderer._render_principled_rigid_contact,
        "hollow_box_lid_tap": renderer._render_principled_rigid_contact,
        "solid_sphere_roll_collide": renderer._render_principled_rigid_contact,
        "heavy_disc_precession": renderer._render_principled_rigid_contact,
        "planar_guided_slide": renderer._render_principled_rigid_contact,
        "joint_lugre_and_seal": renderer._render_joint_lugre_and_seal,
        "soft_deform_fracture": renderer._render_soft_deform_fracture,
        "fluid_basin_stir": renderer._render_fluid_basin_stir,
        "granular_flow": renderer._render_granular_flow,
        "assembly_impact": renderer._render_assembly_impact,
        "group_impact": renderer._render_group_impact,
    }


def _validate_track_channels(renderer, obs, n, fn) -> None:
    tracked = (renderer._render_principled_rigid_contact,
               renderer._render_joint_lugre_and_seal)
    if fn not in tracked:
        return
    names = ("load_n_48k", "slip_speed_48k", "travel_speed_48k",
             "rail_load_n_48k", "power_w_48k", "seam_fraction_48k")
    for name in names:
        _validate_channel(name, np.asarray(getattr(obs, name)), n)


def _validate_channel(name, channel, n) -> None:
    valid = channel.shape in {(0,), (n,)} and np.isfinite(channel).all()
    if not valid:
        raise ValueError(f"{name} must be finite and sample-aligned")


def _bind_impact_exports(sdt_so) -> None:
    """Bind the mandatory scalar ABI and optional additive/listener ABIs."""
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    dptr = C.POINTER(C.c_double)
    if not hasattr(sdt_so, "sdt_pbr_render_principled_impacts_quad"):
        raise RuntimeError(
            "PBRPhysicalRenderer requires the native principled impact "
            "kernel (sdt_pbr_render_principled_impacts_quad)")
    fn_q = sdt_so.sdt_pbr_render_principled_impacts_quad
    fn_q.argtypes = [arr, C.c_int, dptr, arr, arr, C.c_int, dptr, arr,
                     arr, C.c_int, arr, C.c_double, arr, arr, arr, arr,
                     arr, C.c_int, C.c_int]
    fn_q.restype = C.c_int
    _bind_additive_export(sdt_so, arr, dptr)
    _bind_continuous_export(sdt_so, arr, dptr)
    _bind_modal_energy_export(sdt_so, arr, dptr)
    _bind_forced_bank_export(sdt_so, arr, dptr)
    _bind_listener_export(sdt_so, arr, dptr)


def _bind_additive_export(sdt_so, arr, dptr) -> None:
    fn = getattr(sdt_so, "sdt_pbr_render_principled_bank_from_pulses", None)
    if fn is None:
        return
    fn.argtypes = [
        arr, C.c_int, dptr, dptr, dptr, C.c_int, arr,
        arr, C.c_int, arr, C.c_double, arr, arr, C.c_int, C.c_int,
    ]
    fn.restype = C.c_int


def _bind_continuous_export(sdt_so, arr, dptr) -> None:
    fn = getattr(sdt_so, "sdt_pbr_render_principled_bank_from_tracks", None)
    if fn is None:
        return
    fn.argtypes = [
        arr, C.c_int, dptr, dptr, dptr, C.c_int, arr,
        C.c_double, arr, C.c_int,
    ]
    fn.restype = C.c_int


def _bind_modal_energy_export(sdt_so, arr, dptr) -> None:
    fn = getattr(sdt_so, "sdt_pbr_render_principled_modal_energy_forced",
                 None)
    if fn is None:
        return
    fn.argtypes = [
        arr, C.c_int, dptr, dptr, dptr, dptr, arr, C.c_double,
        dptr, dptr, dptr, dptr, dptr, C.c_int,
    ]
    fn.restype = C.c_int


def _bind_forced_bank_export(sdt_so, arr, dptr) -> None:
    fn = getattr(sdt_so, "sdt_pbr_render_principled_bank_from_forcing", None)
    if fn is None:
        return
    fn.argtypes = [
        arr, C.c_int, dptr, dptr, dptr, dptr, dptr, C.c_int,
        arr, C.c_double, arr, C.c_int,
    ]
    fn.restype = C.c_int


def _bind_listener_export(sdt_so, arr, dptr) -> None:
    fn = getattr(
        sdt_so, "sdt_pbr_render_principled_impacts_quad_listener", None)
    if fn is None:
        return
    fn.argtypes = [
        arr, C.c_int, dptr, dptr, dptr, C.c_int, arr,
        arr, C.c_int, dptr, dptr, dptr, arr,
        arr, C.c_int, arr, C.c_double, arr, arr, arr, arr,
        arr, C.c_int, C.c_int,
    ]
    fn.restype = C.c_int


def _bind_fluid_export(sdt_so) -> None:
    fluid = getattr(sdt_so, "sdt_pbr_render_fluid_stir", None)
    if fluid is None:
        return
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
        C.c_uint64,             # seed
        C.c_double,             # sample_rate
        C.POINTER(C.c_double),  # out_audio
        C.c_int,                # n_samples
    ]
    fluid.restype = C.c_int


def _bind_friction_export(sdt_so) -> None:
    friction = getattr(sdt_so, "sdt_pbr_render_lugre_friction", None)
    if friction is None:
        return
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
