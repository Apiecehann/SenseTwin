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
from ..physics.graph.component_cache import ComponentBuildCache
from .assembly import AssemblyMixin
from .container_contact import ContainerContactMixin
from .fluid.mixin import FluidMixin
from .friction import FrictionMixin
from .geometry import GeometryMixin
from .granular import GranularMixin
from .group import GroupRenderMixin
from .joint.mixin import JointMixin
from .modal_energy import energy_contribution_totals, modal_energy_totals
from .native_batch import NativeBatch
from .pressure_budget import PressureBudgetMixin
from .prepared import _uses_friction_prepared
from .rigid.mixin import RigidMixin
from .slide.mixin import SlideMixin
from .soft import SoftMixin
from .spatial import render_spatial_48k


_ENERGY_NAMES = ("input_work_j", "radiated_energy_j", "loss_energy_j",
                 "unradiated_energy_j", "energy_balance_residual_j")
_CONTRIBUTION_NAMES = tuple(
    f"{source}_{name}" for source in ("friction", "impact")
    for name in _ENERGY_NAMES[:-1])


def _empty_energy_totals() -> dict:
    return dict.fromkeys(_ENERGY_NAMES + _CONTRIBUTION_NAMES, 0.0)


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
        self._derived_cache = {}
        self._component_build_cache = ComponentBuildCache(
            cache_assemblies=True)
        self.modal_state = {}
        self._stream_batch_count = 0
        self._stream_fallback_count = 0
        self._stream_metadata = {}
        self._stream_energy = _empty_energy_totals()
        self._stream_cache_stats = {}

    def render_stream_window(self, obs: CausalSceneObservation):
        """Render one bounded window; full-episode arrays are not accepted."""
        self._ensure_stream_state()
        self._prepare_window(obs)
        audio, meta = self._render_spatial_window(obs)
        self._stream_batch_count += 1
        self._stream_metadata = {
            "device": "cpu", "fallback": self._stream_fallback_count,
            "derived_cache_entries": len(self._derived_cache),
            "fallback_count": self._stream_fallback_count,
            **_scalar_metadata(meta),
        }
        self._accumulate_energy(meta)
        self._accumulate_cache(meta)
        audio = _mono_audio(obs, audio)
        return audio, meta

    def _prepare_window(self, obs) -> None:
        group = obs.mechanism_kind in {"assembly_impact", "group_impact"}
        if not obs.verified_non_contact and not group:
            from ..evidence.friction_validation import (
                resolve_observation_contact,
            )
            resolve_observation_contact(obs)
        if not hasattr(obs, "_stream_core_count"):
            self.modal_state = {}
            self._stream_energy = dict.fromkeys(self._stream_energy, 0.0)
        if obs.n_samples > 8 * 48000:
            raise ValueError("render_stream_window accepts bounded windows")

    def _ensure_stream_state(self) -> None:
        if not hasattr(self, "_stream_batch_count"):
            self._stream_batch_count = 0
            self._stream_fallback_count = 0
            self._stream_metadata = {}
            self._derived_cache = {}
            self.modal_state = {}
            self._stream_energy = _empty_energy_totals()
            self._stream_cache_stats = {}

    def _accumulate_energy(self, meta) -> None:
        rows = meta.get("modal_energy")
        if rows:
            self._accumulate_modal_energy(meta)
            return
        energy = meta.get("energy", meta)
        if "impact_allowance_shared" in energy:
            self._accumulate_statistical_energy(energy)
            return
        self._accumulate_pair_energy(energy)

    def _accumulate_statistical_energy(self, energy) -> None:
        impact = {
            name: self._stream_energy[name]
            for name in _CONTRIBUTION_NAMES
            if name.startswith("impact_")}
        totals = _energy_totals(energy)
        totals.update(impact)
        for name in _ENERGY_NAMES[:-1]:
            totals[name] = (totals[f"friction_{name}"]
                            + totals[f"impact_{name}"])
        totals["energy_balance_residual_j"] = (
            totals["input_work_j"] - totals["radiated_energy_j"]
            - totals["loss_energy_j"] - totals["unradiated_energy_j"])
        self._stream_energy = totals

    def _accumulate_modal_energy(self, meta) -> None:
        self._add_energy(modal_energy_totals(meta))
        for source in ("friction", "impact"):
            contribution = {
                f"{source}_{name}": float(meta.get(f"{source}_{name}", 0.0))
                for name in _ENERGY_NAMES[:-1]}
            self._add_energy(contribution)

    def _accumulate_pair_energy(self, energy) -> None:
        for row in energy.get("pair_energy", ()):
            values = _energy_values(row)
            self._add_energy(values)
            self._add_energy(energy_contribution_totals("friction", values))

    def _add_energy(self, row) -> None:
        _add_energy_values(self._stream_energy, row)

    def _render_spatial_window(self, obs):
        from .native_batch_guard import locked_batch
        from .friction_batch import render_span
        token = render_span.set(getattr(obs, "_stream_span", None))
        with native_batch_scope(getattr(self, "native_batch", None)):
            with locked_batch(self):
                try:
                    return render_spatial_48k(self, obs)
                finally:
                    render_span.reset(token)

    def _accumulate_cache(self, meta) -> None:
        stats = meta.get("cache")
        if isinstance(stats, dict):
            self._stream_cache_stats = dict(stats)

    def _clear_compilation_cache(self) -> None:
        self._component_build_cache.clear()

    def _render_window_mono(self, obs: CausalSceneObservation):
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


def _scalar_metadata(meta) -> dict:
    result = {key: value for key, value in meta.items()
              if isinstance(value, (str, int, float, bool))
              and key not in ("device", "fallback")}
    rows = meta.get("modal_energy", {})
    if rows:
        totals = modal_energy_totals(meta)
        result["modal_energy_summary"] = {
            "input_work_j": totals["input_work_j"],
            "radiated_energy_j": totals["radiated_energy_j"],
            "nonradiative_loss_j": totals["loss_energy_j"],
            "vibration_energy_j": totals["unradiated_energy_j"]}
    return result


def _mono_audio(obs, audio):
    if not obs.microphones and audio.ndim == 2 and audio.shape[0] == 1:
        return audio[0]
    return audio


def _energy_values(row) -> dict:
    radiated = float(row.get("R_tex", 0.0)) + float(row.get("R_mod", 0.0))
    loss = float(row.get("L_mod", 0.0)) + float(row.get("V_mod", 0.0))
    unradiated = float(row.get("W_unradiated", 0.0))
    input_work = float(row.get("W_allowance", 0.0))
    residual = input_work - radiated - loss - unradiated
    return {"input_work_j": input_work,
            "radiated_energy_j": radiated, "loss_energy_j": loss,
            "unradiated_energy_j": unradiated,
            "energy_balance_residual_j": residual}


def _energy_totals(energy) -> dict:
    totals = _empty_energy_totals()
    for row in energy.get("pair_energy", ()):
        values = _energy_values(row)
        _add_energy_values(totals, values)
        _add_energy_values(totals, energy_contribution_totals(
            "friction", values))
    return totals


def _add_energy_values(totals, values) -> None:
    for name, value in values.items():
        totals[name] += value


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
