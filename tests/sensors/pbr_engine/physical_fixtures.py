"""Shared entry point for the production-plan physical test fixtures."""
from audio_metrics import (
    active_rms_and_peak,
    centroid,
    high_fraction,
    listen_metrics,
    spectral,
)
from fixtures import (
    ENGINE_DIR,
    MECHANISMS,
    ROOT,
    canary_observations as _canary_observations,
    compile_obs,
)
from metadata_fixtures import observation, renderer


def canary_observations():
    """Canaries with the physical fixture's resolved observation contacts."""
    return _canary_observations(observation_factory=observation)
