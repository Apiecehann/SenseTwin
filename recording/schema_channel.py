"""One entity path's meaning: :class:`ChannelSpec`, what its columns are and in what order.

A channel is a path, a role, a width, an optional tuple of column names, a layout and a scope, and it refuses to
exist in a shape the recorder could not write. It is the unit a run composes its schema out of, one per state,
action, observation, diagnostic and scene channel, and ``recording/schema.py`` re-exports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from recording.schema_names import (
    LAYOUT_FLAT,
    LAYOUT_POSE,
    ROLE_ACTION,
    ROLE_DIAGNOSTIC,
    ROLE_OBSERVATION,
    ROLE_SCENE,
    ROLE_SCENE_JOINT,
    ROLE_STATE,
    ROLE_SENSOR,
    SCOPE_ENVIRONMENT,
    SCOPE_RECORDED,
)


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """One entity path's meaning: what its columns are, in order.

    Attributes:
        path: Entity path it is logged under.
        name: The block it came from — an arm's joints, one observation term, or a diagnostic's own name.
        role: One of :data:`ROLE_STATE`, :data:`ROLE_ACTION`, :data:`ROLE_OBSERVATION`, :data:`ROLE_DIAGNOSTIC`.
        width: Columns per environment [-], or per row for a diagnostic of the recorded environment.
        names: One name per column, or empty when the columns are named by their layout instead.
        layout: :data:`LAYOUT_FLAT` or :data:`LAYOUT_POSE`.
        scope: :data:`SCOPE_ENVIRONMENT` or :data:`SCOPE_RECORDED`; only a diagnostic may be the narrow one.
    """

    path: str
    name: str
    role: str
    width: int
    names: tuple[str, ...] = ()
    layout: str = LAYOUT_FLAT
    scope: str = SCOPE_ENVIRONMENT

    def __post_init__(self) -> None:
        if self.width < 1:
            raise ValueError(f"channel {self.path!r} is {self.width} column(s) wide")
        if self.names and len(self.names) != self.width:
            raise ValueError(
                f"channel {self.path!r} is {self.width} column(s) wide and names {len(self.names)} of them"
            )
        if self.layout not in (LAYOUT_FLAT, LAYOUT_POSE):
            raise ValueError(f"channel {self.path!r} has layout {self.layout!r}, which is neither flat nor a pose")
        if self.role not in (ROLE_STATE, ROLE_ACTION, ROLE_OBSERVATION, ROLE_DIAGNOSTIC, ROLE_SCENE, ROLE_SCENE_JOINT, ROLE_SENSOR):
            raise ValueError(
                f"channel {self.path!r} has role {self.role!r}, which is not a state, action, observation, diagnostic "
                f"or scene channel"
            )
        if self.scope not in (SCOPE_ENVIRONMENT, SCOPE_RECORDED):
            raise ValueError(f"channel {self.path!r} has scope {self.scope!r}, which is neither of {SCOPE_ENVIRONMENT!r} "
                             f"and {SCOPE_RECORDED!r}")
        if self.scope == SCOPE_RECORDED and self.role != ROLE_DIAGNOSTIC:
            raise ValueError(
                f"channel {self.path!r} is a {self.role} of the recorded environment only; the robot's own channels and "
                f"the task's observation are of every environment, because a dataset is built from all of them"
            )

    @property
    def per_environment(self) -> bool:
        """Whether a row of this channel carries a value for every environment [-]. """
        return self.scope == SCOPE_ENVIRONMENT

    def to_dict(self) -> dict[str, Any]:
        """Returns this channel as JSON-serializable data."""
        return {
            "path": self.path,
            "name": self.name,
            "role": self.role,
            "width": int(self.width),
            "names": list(self.names),
            "layout": self.layout,
            "scope": self.scope,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChannelSpec:
        """Rebuilds a channel from :meth:`to_dict` output."""
        return cls(
            path=str(data["path"]),
            name=str(data["name"]),
            role=str(data["role"]),
            width=int(data["width"]),
            names=tuple(str(name) for name in data.get("names", ())),
            layout=str(data.get("layout", LAYOUT_FLAT)),
            scope=str(data.get("scope", SCOPE_ENVIRONMENT)),
        )
