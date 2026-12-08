"""Compatibility facade for the layer1 extraction package."""
from __future__ import annotations

from .layer1.constants import SR, _MM_COLLIDER_RE, _SLIDE_PROFILE_RE
from .layer1.observation import DiscreteStrikeEvent, CausalSceneObservation
from .layer1.dsp import (
    _causal_zoh_at,
    _causal_hold_to_48k,
    _causal_one_pole_lp,
)
from .layer1.contact_meter import (
    _release_contact_work,
    _partition_contact_meter,
    _deterministic_physical_seed,
    _compress_heavy_load,
)
from .layer1.debounce import causal_debounce_sliding_load
from .layer1.evidence_paths import (
    _extract_usda_span_m,
    _find_evidence_files,
    _measured_contact_loads,
    _resolve_verified_driver_path,
    _contact_mechanisms_root,
    _default_asset_root,
)
from .layer1.evidence_index import (
    _ADAPTER_CACHE,
    _FLUID_SHA_CACHE,
    _SOURCE_SHA_CACHE,
    _ELASTIC_SHA_CACHE,
    _ARRIVAL_SHA_CACHE,
    _lookup_source_json_by_sha,
    _lookup_elastic_release_by_sha,
    _lookup_arrival_proxy_by_sha,
    _lookup_fluid_sim_trace,
)
from .layer1.channels import (
    compile_generic_channels,
    _resolve_sidecar_paths,
    _sidecar_metadata,
    _matching_window,
)
from .layer1.kinematics import (
    _joint_linear_velocity,
    _keyway_kinematics,
    _drawer_stops,
    _native_articulation,
    _motion_coordinate,
    _beam_parameters,
)
from .layer1.materials import _deep_merge_contact_materials
from .layer1.strike import resolve_strike_kinematics
from .layer1.extract import extract_scene_observation
from .layer1.pipeline import _extract_scene


