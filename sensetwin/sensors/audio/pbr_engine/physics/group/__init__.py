"""Contact groups: several objects solved together."""
from .components import (
    ContactComponent,
    components,
    local_ref,
    object_of,
    shared_members,
)
from .compose import ContactPair, boundary_load, compose_group, contacts
from .model import (
    BoundaryLoad,
    Group,
    GroupContact,
    GroupObject,
    GroupObjectError,
    ObjectPose,
)
from .namespace import (
    decode_display_name,
    display_id,
    display_name,
    merge,
    namespaced,
)
from .plan import (
    CompiledGroup,
    CompiledGroupPlan,
    GroupDiagnostics,
    compile_group_plan,
)
from .rail import rail_binding
from .routing import RoutedStrike, route_strikes, strike_record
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
    "CompiledGroup",
    "CompiledGroupPlan",
    "ContactComponent",
    "ContactLoad",
    "ContactPair",
    "ContactPoint",
    "Group",
    "GroupContact",
    "GroupDiagnostics",
    "GroupObject",
    "GroupObjectError",
    "GroupStaticsError",
    "ObjectPose",
    "RoutedStrike",
    "StaticSolution",
    "boundary_load",
    "compile_group_plan",
    "components",
    "compose_group",
    "contacts",
    "decode_display_name",
    "display_id",
    "display_name",
    "local_ref",
    "merge",
    "namespaced",
    "object_of",
    "rail_binding",
    "route_strikes",
    "shared_members",
    "solve_statics",
    "strike_record",
]
