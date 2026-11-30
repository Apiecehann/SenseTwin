"""Check socket-relative scoring against independent world poses and legacy geometry."""
import math

import torch

from deps.charger_assets import PIN_CORNER_RADIUS
from hardware.kinematics import quat_to_matrix
from tasks.daily_manipulation.charger_geometry import socket_frame, yaw_quaternion
from tasks.daily_manipulation.rigid_mdp import charger_pins_fit


def test_rotated_socket_accepts_matching_prongs_and_rejects_world_aligned_prongs():
    support=torch.tensor([[.435,.125,0.,*yaw_quaternion(12.)]])
    for yaw,expected in ((12.,True),(0.,False)):
        rotation=quat_to_matrix(torch.tensor([yaw_quaternion(yaw)]))
        relative,displacement=socket_frame(support,rotation,torch.zeros(1,3))
        assert charger_pins_fit(relative,displacement,corner_radius=PIN_CORNER_RADIUS).item()==expected
    centre=torch.tensor([[.001*math.cos(math.radians(12)),.001*math.sin(math.radians(12)),0.]])
    _,local=socket_frame(support,rotation,centre)
    torch.testing.assert_close(local,torch.tensor([[.001,0.,0.]]),rtol=0,atol=1e-9)


def test_identity_socket_preserves_angle_and_displacement_bits():
    n=200
    torch.manual_seed(4)
    quat=torch.nn.functional.normalize(torch.randn(n,4),dim=-1)
    rotation=quat_to_matrix(quat)
    displacement=torch.randn(n,3)*.001
    support=torch.tensor([[.42,.14,0.,0.,0.,0.,1.]]).repeat(n,1)
    relative,offset=socket_frame(support,rotation,displacement)
    assert torch.equal(relative,rotation) and torch.equal(displacement,offset)
