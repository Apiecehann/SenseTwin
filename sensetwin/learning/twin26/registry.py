"""Policy descriptions and input requirements used by the CLI and scheduler."""

from __future__ import annotations

from dataclasses import dataclass

from sensetwin.learning.twin26.foundations.registry import (
    EXTERNAL_FOUNDATION_SPECS,
)


@dataclass(frozen=True, slots=True)
class PolicyDescriptor:
    """Metadata & capability declaration for every policy in the Twin26 benchmark matrix."""

    policy_id: str
    display_name: str
    category: str          # "general_small" | "general_large" | "3d_small" | "3d_large" | "tactile_small" | ...
    scale: str             # "small" | "large"
    execution_tier: str    # "in_process" | "external_worker"
    modalities: tuple[str, ...]
    tracks: tuple[str, ...]
    gpu_pool: str          # "rtx4090_24gb" | "pro5000_48gb"
    event_mode: str | None = None
    soft_align: bool = False
    external_spec_id: str | None = None

    @property
    def supports_geometry_only(self) -> bool:
        # Upstream track affinity describes supported tasks, not required sensors.
        if self.external_spec_id is not None:
            return "geometric" in self.tracks and self.event_mode is None
        return not {"audio", "tactile"}.intersection(self.modalities)


def _build_registry() -> dict[str, PolicyDescriptor]:
    specs: list[PolicyDescriptor] = [
        # --- Generalist Small & Large ---
        PolicyDescriptor("act", "ACT (CVAE Transformer, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "geometric", "tactile", "acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("dp_unet", "Diffusion Policy (1D U-Net DDIM, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "geometric", "tactile", "acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("dp_vit", "Diffusion Policy (Horizon ViT DDIM, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("scratch_fm", "Scratch-FM (Conditional Flow-Matching ODE, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "geometric", "tactile", "acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("vla_wam", "Dual-Rate Multisensory WAM (Flamingo Gated FM, H=8)", "general_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        # --- 3D Geometric Small & Ported Large ---
        PolicyDescriptor("dp3", "DP3 (3D Diffusion Policy PointNet + U-Net, H=8)", "3d_small", "small", "in_process", ("pointcloud",), ("geometric", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("idp3", "iDP3 (Improved 3D DP, MultiStagePointNet Ego To=2, H=16->[1:9])", "3d_small", "small", "in_process", ("pointcloud",), ("geometric", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("point_fm", "Point-FM (3D PointNet + RGB Flow-Matching, H=8)", "3d_small", "small", "in_process", ("rgb", "pointcloud"), ("geometric", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("lift3d_fm", "Lift3D-FM (Lift3dCLIP Point-Patch ViT-B/32 + FM Joint8)", "3d_large", "large", "in_process", ("rgb", "pointcloud"), ("geometric", "omni"), "rtx4090_24gb"),
        # --- Tactile Small ---
        PolicyDescriptor("vt_act", "VT-ACT (Visuo-Tactile ACT, >=224x224 Pads, H=8)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("vt_dp", "VT-DP (Visuo-Tactile Diffusion Policy, >=224x224 Pads, H=8)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("rdp_joint8", "RDP-Joint8 (Reactive Diffusion Policy, Asymmetric VAE + Latent DP, H=8/E=4)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("temp_tac4_fm", "TempTac4-FM (4-Frame [-3,-2,-1,0] @ 30Hz Visuo-Tactile FM, H=8)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        # --- Audio Small ---
        PolicyDescriptor("pibe_joint8", "PlayItByEar-Joint8 (9-ch 3-Frame ResNet + 57-col Conv1d + LSTM, H=8)", "audio_small", "small", "in_process", ("rgb", "audio"), ("acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("maniwav_joint8", "ManiWAV-Joint8 (224 ViT + 2.0s AST + 1D U-Net + ConstantJawGuard, H=8)", "audio_small", "small", "in_process", ("rgb", "audio"), ("acoustic", "omni"), "rtx4090_24gb"),
        # --- Omni Small ---
        PolicyDescriptor("full_act", "Full-ACT (Vision + 3D + Tactile + Audio ACT, H=8)", "omni_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        PolicyDescriptor("full_dp", "Full-DP (Vision + 3D + Tactile + Audio Diffusion Policy, H=8)", "omni_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        PolicyDescriptor("full_fm", "Full-FM (Vision + 3D + Tactile + Audio Flow-Matching, H=8)", "omni_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        # --- Proposed EventMemory + Decoupled SoftAlign (4 Event Modes x {False, True} = 8 variants + canonical alias) ---
        PolicyDescriptor("event_memory_fm", "Ours: EventMemory-FM + Decoupled SoftAlign (72-step EventQuery, H=8)", "ours_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni", "tactile", "acoustic"), "rtx4090_24gb", event_mode="cross_attn_event_query", soft_align=True),
        PolicyDescriptor("ours_short_67ms", "Ours Ablation: EventMemory (short_67ms, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="short_67ms", soft_align=False),
        PolicyDescriptor("ours_short_67ms_sa", "Ours Ablation: EventMemory (short_67ms + Decoupled SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="short_67ms", soft_align=True),
        PolicyDescriptor("ours_full_pool", "Ours Ablation: EventMemory (full_pool 2.4s, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="full_pool", soft_align=False),
        PolicyDescriptor("ours_full_pool_sa", "Ours Ablation: EventMemory (full_pool 2.4s + Decoupled SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="full_pool", soft_align=True),
        PolicyDescriptor("ours_energy_peak", "Ours Ablation: EventMemory (energy_peak 2.4s, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="energy_peak", soft_align=False),
        PolicyDescriptor("ours_energy_peak_sa", "Ours Ablation: EventMemory (energy_peak 2.4s + Decoupled SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="energy_peak", soft_align=True),
        PolicyDescriptor("ours_event_query", "Ours Ablation: EventMemory (cross_attn_event_query, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="cross_attn_event_query", soft_align=False),
        PolicyDescriptor("ours_event_query_sa", "Ours Main (Scratch-FM): EventMemory (cross_attn_event_query + SoftAlign)", "ours_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni", "tactile", "acoustic"), "rtx4090_24gb", event_mode="cross_attn_event_query", soft_align=True),
    ]
    # Append all 14 External Foundation VLA/WAM entries
    for ext_id, ext_spec in EXTERNAL_FOUNDATION_SPECS.items():
        mods: list[str] = ["rgb"]
        if "geometric" in ext_spec.track_affinity:
            mods.append("pointcloud")
        if "tactile" in ext_spec.track_affinity:
            mods.append("tactile")
        if "acoustic" in ext_spec.track_affinity:
            mods.append("audio")
        specs.append(
            PolicyDescriptor(
                policy_id=ext_id,
                display_name=ext_spec.display_name,
                category=ext_spec.family,
                scale="large",
                execution_tier="external_worker",
                modalities=tuple(dict.fromkeys(mods)),
                tracks=ext_spec.track_affinity,
                gpu_pool=ext_spec.gpu_pool,
                event_mode="cross_attn_event_query" if ext_spec.supports_event_memory else None,
                soft_align=ext_spec.supports_soft_align,
                external_spec_id=ext_id,
            )
        )
    return {s.policy_id: s for s in specs}


TWIN26_POLICIES: dict[str, PolicyDescriptor] = _build_registry()
