"""Validate automatic-contact artifact inputs in their historical order."""
from .automatic_contact_io import AutomaticContactArtifact


def require_artifact(artifact) -> None:
    """Reject values that are not automatic-contact artifacts."""
    if not isinstance(artifact, AutomaticContactArtifact):
        raise TypeError("artifact must be an AutomaticContactArtifact")


def require_captures(artifact) -> None:
    """Require capture identity maps before registry resolution."""
    if not artifact.batches:
        raise ValueError("automatic application needs capture identity maps")
