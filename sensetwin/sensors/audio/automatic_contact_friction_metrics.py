"""Share measured activity and work accounting with the render session."""
from .pbr_engine.render.statistical_friction_activity import (
    row_activity_metrics as activity_metrics,
)

__all__ = ["activity_metrics"]
