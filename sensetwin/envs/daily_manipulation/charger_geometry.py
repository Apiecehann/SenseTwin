"""Shared socket-frame geometry for the expert and the online and recorded scorers."""
import math
import torch
from sensetwin.robots.kinematics import quat_to_matrix


def yaw_quaternion(degrees):
    angle = math.radians(degrees) / 2
    return (0., 0., math.sin(angle), math.cos(angle))


def socket_frame(support, plug_rotation, world_offset):
    inverse = quat_to_matrix(support[:, 3:7]).transpose(1, 2)
    return inverse @ plug_rotation, (inverse @ world_offset.unsqueeze(-1)).squeeze(-1)
