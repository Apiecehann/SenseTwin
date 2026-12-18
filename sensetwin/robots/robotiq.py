"""Robotiq 2F-85 four-bar geometry in metres/radians (docs/04-hardware §2)."""

import math
import torch

# Derived from the pinned Menagerie spring-link and follower hinge offsets.
ARM_Y, ARM_Z, OFFSET = 0.037, 0.044, 0.0057
RADIUS = math.hypot(ARM_Y, ARM_Z)
PHASE = math.atan2(ARM_Z, ARM_Y)


def angle_for_width(width):
    if isinstance(width, torch.Tensor):
        return (torch.acos(((width - OFFSET) / RADIUS).clamp(-1.0, 1.0)) - PHASE).clamp(
            0.0, 0.8
        )
    return min(
        0.8,
        max(
            0.0,
            math.acos(max(-1.0, min(1.0, (float(width) - OFFSET) / RADIUS))) - PHASE,
        ),
    )


def width_for_angle(angle):
    if isinstance(angle, torch.Tensor):
        return OFFSET + ARM_Y * torch.cos(angle) - ARM_Z * torch.sin(angle)
    return OFFSET + ARM_Y * math.cos(float(angle)) - ARM_Z * math.sin(float(angle))


def width_derivative(angle):
    return -ARM_Y * torch.sin(angle) - ARM_Z * torch.cos(angle)


def joint_pose(half_width=0.04):
    q = angle_for_width(half_width)
    return {
        ".*_driver_joint": q,
        ".*_spring_link_joint": q,
        ".*_coupler_joint": -q,
        ".*_follower_joint": -q,
    }
