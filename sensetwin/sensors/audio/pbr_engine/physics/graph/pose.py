"""Accessors for optional group-frame coordinates on local graph records.

Modal shapes, port maps and junction geometry are authored in each element's
local frame. A group pose has a separate derived coordinate statement so those
local calculations stay unchanged while contacts and radiation use group space.
"""
from __future__ import annotations

from .spec import ElementSpec, PortSpec


def port_group_position(port: PortSpec) -> tuple[float, float, float]:
    """The port position in the group frame, or its local fallback."""
    return (port.group_position if port.group_position is not None
            else port.position)


def port_group_normal(port: PortSpec) -> tuple[float, float, float]:
    """The port normal in the group frame, or its local fallback."""
    return (port.group_normal if port.group_normal is not None
            else port.normal)


def port_group_direction(port: PortSpec) -> tuple[float, float, float]:
    """The port direction in the group frame, or its local fallback."""
    return (port.group_direction if port.group_direction is not None
            else port.direction)


def face_group_position(element: ElementSpec) -> tuple[float, float, float]:
    """The radiating face centre in the group frame, or its local fallback."""
    return (element.group_face_position
            if element.group_face_position is not None
            else element.face_position)


def face_group_normal(element: ElementSpec) -> tuple[float, float, float]:
    """The radiating face normal in the group frame, or its local fallback."""
    return (element.group_face_normal
            if element.group_face_normal is not None
            else element.face_normal)


def face_group_receiver(element: ElementSpec):
    """The fixed group-frame receiver, or the element's local fallback."""
    return (element.group_face_receiver
            if element.group_face_receiver is not None
            else element.face_receiver)
