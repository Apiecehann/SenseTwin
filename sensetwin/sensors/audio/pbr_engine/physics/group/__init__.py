"""Contact groups: several objects solved as one assembly."""
from .model import GroupObject, GroupObjectError, ObjectPose
from .namespace import merge, namespaced

__all__ = [
    "GroupObject",
    "GroupObjectError",
    "ObjectPose",
    "merge",
    "namespaced",
]
