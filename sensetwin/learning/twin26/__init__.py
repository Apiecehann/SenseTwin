"""Public Twin26 API. Load training and simulator dependencies only on request."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "adapter": (
        "UnifiedTwin26PolicyAdapter",
        "build_twin26_torch_model",
    ),
    "contracts": (
        "ActionContract",
        "ActionDecodeError",
        "ActionLayout",
        "CANONICAL_CHUNK_SIZE",
        "CANONICAL_CONTROL_HZ",
        "CANONICAL_EXECUTE_STEPS",
        "DatasetContractError",
        "EmbodimentCodec",
        "FRANKA_CODEC",
        "FrankaFR3Codec",
        "ImageContract",
        "MIN_RESOLUTION_PX",
        "PIPER_BIMANUAL_CODEC",
        "PiperBimanualCodec",
        "ResolutionContractError",
        "StrictFASTDecoder",
        "TimingContractError",
        "codec_for_robot_mode",
    ),
    "dataset_protocol": (
        "DatasetVersionManifest",
        "Twin26WindowDataset",
        "build_decoupled_splits",
        "reconstruct_causal_2s_ast200",
        "reconstruct_causal_mel_columns",
        "verify_twin26_dataset",
    ),
    "evaluator": (
        "HandoffFingerprint",
        "LiveBenchmarkEnvAdapter",
        "SyntheticBenchEnv",
        "TaskPhysicsMonitor",
        "Twin26ClosedLoopEvaluator",
        "extract_episode_causal_stratum",
        "validate_donor_strata_coverage",
    ),
    "event_memory": (
        "CAUSAL_INTERVENTIONS",
        "DecoupledSoftAlignHeads",
        "EVENT_MODES",
        "EventMemoryAggregator",
        "EventMemoryFMConfig",
        "EventMemoryFMPolicy",
        "StreamingEventBank",
        "apply_batch_intervention",
        "intervene_raw_sensor_window",
    ),
    "external_bridges": (
        "ExternalFoundationBridge",
        "FoundationWorkerClient",
        "concat_fastwam_full224_views",
        "serve_foundation_worker_once_or_loop",
    ),
    "foundations.registry": (
        "EXTERNAL_FOUNDATION_SPECS",
        "ExternalFoundationSpec",
        "audit_external_foundation",
    ),
    "pretrained_encoders": (
        "PretrainedPointCloud3DEncoder",
        "PretrainedSpatial2DEncoder",
        "PretrainedSpectrogram2DEncoder",
        "SpatialSoftmax2D",
        "collect_pretrained_encoder_manifest",
    ),
    "registry": (
        "PolicyDescriptor",
        "TWIN26_POLICIES",
    ),
    "scheduler": (
        "acquire_exclusive_lockfile",
    ),
    "training_config": ("Twin26TrainConfig",),
    "trainer": (
        "collate_twin26_batch",
        "load_twin26_checkpoint",
        "save_twin26_checkpoint",
        "train_twin26_policy",
    ),
}

_MODULES = {key: module for module, names in _EXPORTS.items() for key in names}
# Keep the historical star-import surface while accepting extra direct imports.
__all__ = sorted(set(_MODULES) - {
    "PretrainedPointCloud3DEncoder",
    "PretrainedSpatial2DEncoder",
    "PretrainedSpectrogram2DEncoder",
    "SpatialSoftmax2D",
    "collect_pretrained_encoder_manifest",
    "extract_episode_causal_stratum",
    "validate_donor_strata_coverage",
})


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("." + _MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_MODULES))
