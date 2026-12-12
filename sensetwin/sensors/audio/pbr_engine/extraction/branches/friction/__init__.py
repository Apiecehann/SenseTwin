"""Additive continuous-friction extraction and causal resampling."""
from .errors import FrictionCapabilityError
from .resample import extract_friction_sources, resample_friction_source

__all__ = (
    "FrictionCapabilityError",
    "extract_friction_sources",
    "resample_friction_source",
)
