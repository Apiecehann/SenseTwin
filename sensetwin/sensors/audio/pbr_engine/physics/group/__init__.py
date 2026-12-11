"""Contact groups: several objects solved together."""
from .components import (
    ContactComponent,
    components,
    local_ref,
    object_of,
    shared_members,
)
from .compose import ContactPair, boundary_load, compose_group, contacts
from .contact_law import (
    GroupContactBody,
    compile_group_contact_law,
    resolve_contact_body,
    series_radius,
)
from .external import ActiveSupport, ExternalSupportRecord
from .frames import GroupObjectFrame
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
from .timeline import (
    CompiledGroupInterval,
    CompiledGroupTimeline,
    GroupTimelineDiagnostics,
    compile_group_timeline,
)

__all__ = [
    "ActiveSupport",
    "AppliedLoad",
    "BodyLoad",
    "BoundaryLoad",
    "CompiledGroup",
    "CompiledGroupInterval",
    "CompiledGroupPlan",
    "CompiledGroupTimeline",
    "ContactComponent",
    "ContactLoad",
    "ContactPair",
    "ContactPoint",
    "ExternalSupportRecord",
    "Group",
    "GroupContact",
    "GroupContactBody",
    "GroupDiagnostics",
    "GroupObject",
    "GroupObjectError",
    "GroupObjectFrame",
    "GroupStaticsError",
    "GroupTimelineDiagnostics",
    "ObjectPose",
    "RoutedStrike",
    "StaticSolution",
    "boundary_load",
    "compile_group_contact_law",
    "compile_group_plan",
    "compile_group_timeline",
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
    "resolve_contact_body",
    "route_strikes",
    "series_radius",
    "shared_members",
    "solve_statics",
    "strike_record",
]
