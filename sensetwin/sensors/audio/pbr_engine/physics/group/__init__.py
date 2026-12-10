"""Contact groups: several objects solved together."""
from .model import BoundaryLoad, GroupObject, GroupObjectError, ObjectPose
from .namespace import merge, namespaced
from .statics import (
    AppliedLoad,
    BodyLoad,
    ContactLoad,
    ContactPoint,
    GroupStaticsError,
    StaticSolution,
    solve_statics,
)

__all__ = [
    "AppliedLoad",
    "BodyLoad",
    "BoundaryLoad",
    "ContactLoad",
    "ContactPoint",
    "GroupObject",
    "GroupObjectError",
    "GroupStaticsError",
    "ObjectPose",
    "StaticSolution",
    "merge",
    "namespaced",
    "solve_statics",
]
