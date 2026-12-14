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
from ..physics.radiation_moving_geometry_warp import native_batch_scope
from .assembly import AssemblyMixin
from .container_contact import ContainerContactMixin
from .fluid.mixin import FluidMixin
from .friction import FrictionMixin
from .geometry import GeometryMixin
from .granular import GranularMixin
from .group import GroupRenderMixin
from .joint.mixin import JointMixin
from .native_batch import NativeBatch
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
        self.native_batch = NativeBatch(self.sdt_so)

    def render_spatial_48k(self, obs: CausalSceneObservation):
        """Render ordered channels with per-channel pressure budgets."""
        with native_batch_scope(getattr(self, "native_batch", None)):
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
        with native_batch_scope(getattr(self, "native_batch", None)):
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
