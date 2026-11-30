"""Cutting poses that preserve the live plane and board clearance (docs/06-control §7)."""

import math

import torch


def blade_frame(normal):
    """Align blade normal to a slice and retain a 28.2-degree edge pitch."""
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    up = torch.zeros_like(normal)
    up[:, 2] = 1.0
    up -= (up * normal).sum(dim=-1, keepdim=True) * normal
    up /= up.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    tangent = torch.cross(up, normal, dim=-1)
    c, s = math.cos(math.radians(28.2)), math.sin(math.radians(28.2))
    return torch.stack((c * tangent + s * up, -s * tangent + c * up, normal), dim=-1)


def edge_target(aim, rotation, edge, height):
    """Place the lowest blade sample in the cut plane at a requested height."""
    offsets = torch.einsum("nij,kj->nki", rotation, edge)
    lowest = offsets[:, :, 2].argmin(dim=-1)
    offset = offsets[torch.arange(len(aim), device=aim.device), lowest]
    normal = rotation[:, :, 2]
    up = torch.zeros_like(normal)
    up[:, 2] = 1.0
    direction = up - normal * normal[:, 2:]
    direction /= direction[:, 2:].clamp(min=0.02)
    return aim + direction * height[:, None] - offset
