"""Observation Scaling Law & Multimodal Encoder Representation Probing Suite."""
from __future__ import annotations

from sensetwin.learning.scaling.metrics import (
    ajive_decomposition,
    cca_shared_unique,
    cross_modal_probe_r2,
    effective_rank,
    evaluate_scaling_ladder,
    linear_cka,
    mutual_knn,
    ridge_probe_r2,
    spatiotemporal_leakage_ratio,
    subspace_svd,
    top_pcs,
)
from sensetwin.learning.scaling.encoders import (
    AnyTouchViT,
    SparshFourierPosEmbed,
    SparshViTBase,
    TimmViTGrid,
    analyze_embedding_archive,
)

__all__ = [
    "effective_rank",
    "subspace_svd",
    "top_pcs",
    "linear_cka",
    "mutual_knn",
    "ridge_probe_r2",
    "cross_modal_probe_r2",
    "cca_shared_unique",
    "ajive_decomposition",
    "evaluate_scaling_ladder",
    "spatiotemporal_leakage_ratio",
    "SparshFourierPosEmbed",
    "SparshViTBase",
    "AnyTouchViT",
    "TimmViTGrid",
    "analyze_embedding_archive",
]
